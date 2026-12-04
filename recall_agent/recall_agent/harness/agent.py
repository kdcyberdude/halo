"""Agent loop against an OpenAI-compatible endpoint, with snapshot compaction and per-episode stats."""
from __future__ import annotations

import re
import asyncio
import json
import time
from collections import Counter

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError

from . import config
from .tools import BROWSER_TOOLS, TOOLS, ToolEnv

SYSTEM_PROMPT = """You are a web agent. You work in a browser that is already logged in to a local web app.
Tools: browser_* drive the page by element refs from snapshots; recall_lookup / recall_replay reuse backend requests
recorded on earlier visits; python runs code; done ends the episode.
How to work:
1. First call recall_lookup(site, intent). If a card clearly matches the needed action, call recall_replay with this
   task's values for its params, and check `check_passed`. Several actions may need several replays. Params marked
   req must be given; optional params you leave out are not sent (never copy a card's example values you do not
   mean to set). A GET card also accepts extra query params (e.g. page=2 or a filter).
2. If no card matches, or a replay fails, do the task in the browser (snapshot, click, type, select).
3. Never invent card ids, endpoints or facts. Use exact values from the task.
4. Turns are limited. Batch independent actions: one turn may hold several tool calls (for example one
   recall_replay per target item, or several browser_open calls to read list pages).
5. `check_passed: True` means the action succeeded: do not open pages to verify it. Call done right after the last
   replay batch, as soon as every target is handled.
6. Never re-open a page you already read. Old snapshots are shortened to a one-line digest (title, url, ids)
   marked "already read"; use what you learned from them.
7. When finished, call done. For a question, put only the final answer in done's `answer`.
8. If the task cannot be done as stated (for example the item or user it names does not exist), change nothing and
   call done with an `answer` that says it is not possible and why."""

_DIGEST_IDS = re.compile(r"-> (/\S*\d\S*)|(?<![\w])#([\w-]*\d[\w-]*)")


def digest(content: str, max_ids: int = 300) -> str:
    """One line for an elided snapshot: title, url and the id-bearing links/element ids it showed."""
    content = content or ""
    head = " | ".join(content.splitlines()[:2])
    if not content.startswith("title:"):  # an error, not a page
        return f"[old snapshot elided] {head}"
    elements = content.split("\ntext:\n", 1)[0]
    ids = list(dict.fromkeys(m.group(1) or "#" + m.group(2) for m in _DIGEST_IDS.finditer(elements)))
    out = f"[old snapshot elided] already read, do not reopen: {head}"
    if ids:
        s = " ".join(ids)
        out += " | ids: " + (s if len(s) <= max_ids else s[:max_ids].rsplit(" ", 1)[0] + " …")
    n = config.CFG.digest_text_chars
    if n and "\ntext:\n" in content:
        text = content.split("\ntext:\n", 1)[1].strip()
        out += " | text: " + (text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …")
    return out


def compact(messages: list[dict], snap_idx: list[int], max_chars: int | None = None) -> list[dict]:
    """Once the conversation grows past max_chars, replace all but the newest snapshots by a one-line digest."""
    max_chars = config.CFG.max_context_chars if max_chars is None else max_chars
    if sum(len(str(m.get("content") or "")) for m in messages) <= max_chars:
        return messages
    keep = config.CFG.keep_snapshots
    old = set(snap_idx[:-keep] if keep else snap_idx)
    out = []
    for i, m in enumerate(messages):
        if i in old:
            m = {**m, "content": digest(m["content"])}
        out.append(m)
    return out


MAX_NUDGES = 3
TEXT_DONE = re.compile(r'\bdone\s*(?:\(\s*)?(\{.*?\})?\s*\)?\s*\.?\s*$', re.S)


async def run_episode(client: AsyncOpenAI, model: str, env: ToolEnv, user_prompt: str, *, temperature: float = 0.0,
                      seed: int | None = None, max_turns: int = 30, max_tokens: int | None = None,
                      max_context_chars: int | None = None, extra_body: dict | None = None) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    snap_idx: list[int] = []
    by_name: Counter = Counter()
    st = {"prompt_tokens": 0, "completion_tokens": 0, "model_time_s": 0.0, "n_turns": 0, "error": None}
    kw = {"temperature": temperature, **({"seed": seed} if seed is not None else {}),
          **({"max_tokens": max_tokens} if max_tokens else {}), **({"extra_body": extra_body} if extra_body else {})}
    nudges = 0
    for _ in range(max_turns):
        st["n_turns"] += 1
        resp = None
        for attempt in range(3):
            t0 = time.monotonic()
            try:
                resp = await client.chat.completions.create(model=model, messages=compact(messages, snap_idx, max_context_chars),
                                                            tools=TOOLS, tool_choice="auto", **kw)
                break
            except Exception as e:
                st["error"] = f"model call failed: {type(e).__name__}: {str(e)[:300]}"
                if not isinstance(e, (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)):
                    break
                await asyncio.sleep(2 * (attempt + 1))
            finally:
                st["model_time_s"] += time.monotonic() - t0
        if resp is None or not resp.choices:
            st["error"] = st["error"] or "model returned no choices"
            break
        st["error"] = None
        if resp.usage:
            st["prompt_tokens"] += resp.usage.prompt_tokens or 0
            st["completion_tokens"] += resp.usage.completion_tokens or 0
        msg = resp.choices[0].message
        am = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            am["tool_calls"] = [{"id": tc.id, "type": "function",
                                 "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                                for tc in msg.tool_calls]
        messages.append(am)
        if not msg.tool_calls:
            m = TEXT_DONE.search(am["content"])
            if m:  # a done call written as text (some servers' tool parsers miss it): accept it, same rule for every model
                try:
                    args = json.loads(m.group(1)) if m.group(1) else {}
                except json.JSONDecodeError:
                    args = {}
                by_name["done"] += 1
                st["text_done"] = True
                await env.call("done", args if isinstance(args, dict) else {})
                break
            nudges += 1
            if nudges >= MAX_NUDGES:
                st["error"] = f"no tool call in {MAX_NUDGES} consecutive turns"
                break
            messages.append({"role": "user", "content": "Continue: call a tool, or call done when the task is finished."})
            continue
        nudges = 0
        for tc in am["tool_calls"]:
            name = tc["function"]["name"]
            if env.done:  # every tool call still gets a reply so the trajectory stays well-formed
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "skipped: episode already finished"})
                continue
            by_name[name] += 1
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
                out = await env.call(name, args if isinstance(args, dict) else {})
            except json.JSONDecodeError as e:
                out = f"error: arguments are not valid JSON ({e})"
            if name in BROWSER_TOOLS:
                snap_idx.append(len(messages))
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
        if env.done:
            break
    else:
        st["error"] = st["error"] or f"max turns ({max_turns}) reached"
    return {
        "answer": env.answer, "finished": env.done, **st,
        "n_tool_calls": sum(by_name.values()), "tool_calls_by_name": dict(by_name),
        "n_browser_actions": sum(v for k, v in by_name.items() if k in BROWSER_TOOLS),
        "n_replays": env.n_replays, "n_replay_failures": env.n_replay_failures,
        "trajectory": messages,
    }
