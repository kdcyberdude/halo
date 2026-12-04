"""Training-data generation (train split only): collect teacher episodes, build SFT rows and offline-GRPO groups.

Shared helpers: the train-split guard, data paths, trajectory cleaning and Inkling token counting.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from ..harness.agent import TEXT_DONE, compact
from ..harness.tools import BROWSER_TOOLS, TOOLS
from ..tasks import TEMPLATES

DATA_DIR = Path(os.environ.get("RECALL_DATA_DIR") or Path(__file__).resolve().parents[3] / "data")
TOKENIZER = "thinkingmachines/Inkling-2-Mini"
NUDGE = "Continue: call a tool, or call done when the task is finished."
TRAIN_TEMPLATES = frozenset(k for k, t in TEMPLATES.items() if t.split == "train")
TEST_TEMPLATES = frozenset(k for k, t in TEMPLATES.items() if t.split == "test")
assert TRAIN_TEMPLATES and not TRAIN_TEMPLATES & TEST_TEMPLATES


def assert_train(template_id: str, split: str = "train") -> None:
    """Hard guard: training data never touches a test template or the test split."""
    if split != "train" or template_id in TEST_TEMPLATES or template_id not in TRAIN_TEMPLATES:
        raise AssertionError(f"refusing non-train data: template={template_id!r} split={split!r}")


def read_jsonl(paths) -> list[dict]:
    return [json.loads(line) for p in paths for line in open(p) if line.strip()]


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


_THINK = re.compile(r"<think>.*?(</think>|$)", re.S)
MAX_CONTENT = 400  # longer assistant text is treated as a reasoning dump and dropped


def _text(s: str | None) -> str:
    s = _THINK.sub("", s or "").strip()
    return "" if len(s) > MAX_CONTENT else s


def clean_trajectory(traj: list[dict], repair: bool = True) -> list[dict] | None:
    """Teacher trajectory -> Inkling-renderable messages, or None if unusable.

    - tool-call arguments become dicts (Inkling's template raises on JSON strings); invalid JSON -> None
    - provider reasoning (<think> blocks, long text) is dropped; short assistant text is kept
    - a final `done {...}` written as text (accepted by the harness) becomes a real done tool call
    - repair=True (SFT) also drops nudge turns and tool-less assistant turns, and requires the episode to end with done
    """
    out: list[dict] = []
    for m in traj:
        m = dict(m)
        if m["role"] == "assistant":
            m["content"] = _text(m.get("content"))
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    a = tc["function"]["arguments"]
                    try:
                        a = json.loads(a or "{}") if isinstance(a, str) else a
                    except json.JSONDecodeError:
                        return None
                    if not isinstance(a, dict):
                        return None
                    tcs.append({"id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": a}})
                m["tool_calls"] = tcs
        out.append(m)
    last = out[-1] if out else None
    if last and last["role"] == "assistant" and not last.get("tool_calls"):
        mt = TEXT_DONE.search(next(x for x in reversed(traj) if x["role"] == "assistant").get("content") or "")
        if mt:
            try:
                a = json.loads(mt.group(1)) if mt.group(1) else {}
            except json.JSONDecodeError:
                a = {}
            out[-1] = {"role": "assistant", "content": "",
                       "tool_calls": [{"id": "call_done", "type": "function",
                                       "function": {"name": "done", "arguments": a if isinstance(a, dict) else {}}}]}
            out.append({"role": "tool", "tool_call_id": "call_done", "content": "episode finished"})
    if repair:
        kept, carry = [], ""
        for m in out:
            if m["role"] == "user" and m["content"] == NUDGE:
                continue
            if m["role"] == "assistant" and not m.get("tool_calls"):
                carry = carry or m["content"]  # e.g. the answer sentence before a text done: keep it on the done turn
                continue
            if m["role"] == "assistant" and carry and not m["content"]:
                m = {**m, "content": carry}
            if m["role"] == "assistant":
                carry = ""
            kept.append(m)
        out = kept
        calls = [tc["function"]["name"] for m in out if m["role"] == "assistant" for tc in m["tool_calls"]]
        if not calls or calls[-1] != "done":
            return None
    return out


def pi_segments(row: dict) -> list[dict] | None:
    """pi rows (eval --harness pi): what the model saw, per compaction segment (row["model_calls"], see
    harness.pi_agent.model_call_segments), as Inkling-renderable messages: only tool-call arguments become dicts,
    nothing else changes (reasoning, nudges and text are kept as sent). Each item is {"prompt", "completion", "calls",
    "first_call", "images"}. None when the row has no usable record (older rows, a request/reply mismatch, bad JSON)."""
    mc = row.get("model_calls") or {}
    if mc.get("error") or not mc.get("segments"):
        return None
    out = []
    for seg in mc["segments"]:
        msgs = []
        for m in seg["prompt"] + seg["completion"]:
            m = dict(m)
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    a = tc["function"]["arguments"]
                    try:
                        a = json.loads(a or "{}") if isinstance(a, str) else a
                    except json.JSONDecodeError:
                        return None
                    if not isinstance(a, dict):
                        return None
                    tcs.append({"id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": a}})
                m["tool_calls"] = tcs
            msgs.append(m)
        n = len(seg["prompt"])
        out.append({**seg, "prompt": msgs[:n], "completion": msgs[n:]})
    return out


def compact_like_harness(messages: list[dict]) -> list[dict]:
    """The context the harness would send at the end of this trajectory (same compact() and snapshot indices)."""
    names = {tc["id"]: tc["function"]["name"] for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []}
    snaps = [i for i, m in enumerate(messages) if m["role"] == "tool" and names.get(m.get("tool_call_id")) in BROWSER_TOOLS]
    return compact(messages, snaps)  # the trigger and what is kept come from harness.config (RECALL_HARNESS)


@lru_cache(1)
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER)


def n_tokens(messages: list[dict], tools: list[dict] = TOOLS) -> int:
    ids = tokenizer().apply_chat_template(messages, tools=tools, tokenize=True)
    return len(ids["input_ids"] if hasattr(ids, "keys") else ids)


def load_env(path: Path = DATA_DIR.parent / ".env") -> None:
    """Load KEY=VALUE lines into os.environ (values are never printed)."""
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and not k.startswith("#") and k not in os.environ:
                os.environ[k] = v.strip().strip("'\"")
