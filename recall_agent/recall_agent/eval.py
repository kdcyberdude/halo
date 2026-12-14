"""RecallBench eval: `python -m recall_agent.eval --base-url URL --model NAME --seed S --split test`.

Runs each generated task in a fresh site DB with an empty Browser Recall store. The store learns from requests the
browser makes during that task. The task grader checks the site state and the final reply. Results include task
success, termination reason, browser and recall usage, tokens, and the benchmark and harness revisions.
`--mode chain` runs two-step chores instead (chain.py): one instance browsed with an empty store while its traffic is
recorded, then another instance of the same template with only those recordings; one row per step (chain_id, step).
`python -m recall_agent.eval summarize results*.jsonl` aggregates mean ± std over seeds.
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import itertools
import json
import os
import re
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

from openai import AsyncOpenAI

import hashlib

from .harness import agent as harness_agent
from .harness import config as harness_config
from .harness.agent import run_episode, text_tokens
from .harness.browser import BrowserPool
from .harness.recall_client import LIVE_RECALL_VERSION
from .harness.recorder import RecallStore, Recorder
from .harness.tools import ToolEnv
from .tasks import bench_rev

METRICS = {"success_rate": "success", "fast_success_rate": "fast_success", "turns": "n_turns", "tool_calls": "n_tool_calls", "browser_actions": "n_browser_actions",
           "replays": "n_replays", "replay_failures": "n_replay_failures", "prompt_tokens": "prompt_tokens",
           "completion_tokens": "completion_tokens", "total_tokens": None, "wall_time_s": "wall_time_s",
           "model_time_s": "model_time_s"}


def harness_rev(harness: str = "python", screenshots: bool = False, provider: str | None = None,
                browser: str | None = None, *, live_recall: bool = False) -> str:
    """The harness revision a row ran under: a hash of what shapes the policy's context, the system prompt, the tool
    schemas, the harness settings (harness.config) and harness.agent.HARNESS_VERSION if the harness defines one. Rows
    of different revisions never share a collect resume key or a GRPO group; rows written before it existed read as ""
    (their own bucket). harness "pi" (--harness pi): pi's prompt, tools, settings and version (pi_agent), and whether the
    screenshot tool is on (--pi-screenshots), the browser layer (--pi-browser; default Playwright MCP), and with
    --provider openai-codex that provider's pi settings."""
    from .harness.tools import TOOLS

    if harness == "pi":
        from .harness import pi_agent
        config = {**harness_config.as_dict(), "finish": "assistant-reply-v1"}
        if live_recall:
            config = {**config, "live_recall": LIVE_RECALL_VERSION, "task_setup": "single",
                      "recall_prompt_note": pi_agent.RECALL_PROMPT_NOTE}
        blob = json.dumps(["pi", pi_agent.pi_settings_dict(screenshots, provider, browser or pi_agent.DEFAULT_BROWSER),
                           config], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    config = {**harness_config.as_dict(), "finish": "assistant-reply-v1"}
    if live_recall:
        config = {**config, "live_recall": LIVE_RECALL_VERSION, "task_setup": "single"}
    blob = json.dumps([harness_agent.SYSTEM_PROMPT, TOOLS, config, getattr(harness_agent, "HARNESS_VERSION", "")],
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


class TimedToolEnv(ToolEnv):
    """ToolEnv that adds up the wall time spent inside tool calls (browser, replay, python): a row's tool_time_s."""
    tool_time_s = 0.0

    async def call(self, name: str, args: dict) -> str:
        t = time.monotonic()
        try:
            return await super().call(name, args)
        finally:
            self.tool_time_s += time.monotonic() - t


async def _maybe(x):
    return await x if inspect.isawaitable(x) else x


_STORE_N = itertools.count()  # daemon card stores are named per process: rec:N:<task id>, ep:N:<task id>


def _store_name(kind: str, task) -> str:
    return f"{kind}:{next(_STORE_N)}:{task.task_id}"


def par_turns(task) -> int:
    """Turns a clean warm replay run needs plus one. v2/v3: the template's ideal plan (tasks.v2.V2 / V3) + 1, set
    independently of budget_turns; v0/v1: half the budget plus one."""
    from .tasks.v2 import par_turns as v2_par

    return v2_par(task.template_id) or getattr(task, "budget_turns", 30) // 2 + 1


NO_LIMIT_CAP = 400
END_CLASSES = ("success", "collateral", "infeasible_missed", "turn_limit", "loop", "wrong_answer", "no_answer", "error")


_AGENT_ENDS = ("max turns", "no tool call", "episode timeout", "no progress")  # the agent's own stops (no progress: pi's loop
# guard, pi_agent.looping); any other error is infrastructure


def episode_end(row: dict) -> str:
    """Explain a failed grade using the harness stop, collateral changes, and whether a final reply arrived."""
    if row.get("success"):
        return "success"
    err = row.get("error") or ""
    if err and not err.startswith(_AGENT_ENDS):
        return "error"
    detail = row.get("grade_detail") or ""
    m = re.search(r"collateral=\[(.*?)\] ", detail + " ")
    if m and m.group(1):
        return "collateral"
    infeasible = row["infeasible"] if "infeasible" in row else bool(re.search(r"infeasible; (?:reported|finished)=|expected='infeasible'", detail))
    if infeasible:
        return "infeasible_missed"
    if err.startswith(("max turns", "episode timeout")):  # pi: out of wall time, partial episode kept and graded
        return "turn_limit"
    if err.startswith("no progress"):  # pi stopped a looping agent (pi_agent.looping)
        return "loop"
    if row.get("answer") is not None or (row.get("tool_calls_by_name") or {}).get("done"):
        return "wrong_answer"
    return "no_answer"


async def run_task(task, condition: str, pool: BrowserPool, client: AsyncOpenAI, args, *,
                   store: RecallStore | list[str] | None = None, recorded: list | str | None = None) -> dict:
    """One episode, graded. Chain steps (chain.py, conditions chain1/chain2) pass `store`, what the agent starts with
    as is, and `recorded`, where the cards recorded from this episode's own traffic go (also when it failed or timed
    out), noted only with what a recorder sees (chain.recorder_note), never the task. With the pool's recall_backend
    "python" these are a RecallStore and a list that receives the cards; with "browser_recall" (the daemon records
    the episode's page and serves the recall tools over MCP) the names of the card stores to read and of the store
    to write (row n_cards_recorded counts its cards)."""
    from .tasks import grade, make_episode

    t0 = time.monotonic()
    live_recall = condition == "task" and bool(getattr(args, "live_recall", True))
    row = {"task_id": task.task_id, "bench_rev": bench_rev(task.version), "template_id": task.template_id, "site": task.site, "split": task.split, "tier": task.params.get("tier"),
           "condition": condition, "model": args.model, "seed": task.seed, "success": False, "fast_success": False,
           "par_turns": par_turns(task), "end": "error", "grade_detail": "",
           "infeasible": not task.params.get("_g", {}).get("feasible", True),
           "answer": None, "n_turns": 0, "n_tool_calls": 0, "tool_calls_by_name": {}, "n_browser_actions": 0,
           "n_replays": 0, "n_replay_failures": 0, "prompt_tokens": 0, "completion_tokens": 0, "wall_time_s": 0.0,
           "model_time_s": 0.0, "tool_time_s": 0.0, "reasoning_tokens": 0, "n_cards_preloaded": 0, "error": None, "harness": harness_config.as_dict(),
           "harness_rev": harness_rev(getattr(args, "harness", "python"), bool(getattr(args, "pi_screenshots", False)),
                                      getattr(args, "provider", None), getattr(args, "pi_browser", None),
                                      live_recall=live_recall),
           "provider": getattr(args, "provider", None) or "openai-compatible",
           "reasoning_effort": getattr(args, "reasoning_effort", None), "trajectory": []}
    ep = s = rec = env = recall = None
    chain = condition in {"chain1", "chain2"}
    if condition != "task" and not chain:
        raise ValueError("Use the single task setup")
    daemon = pool.recall_backend == "browser_recall"
    row["harness"].update(recall_backend=pool.recall_backend, no_done=True)
    use_pi = getattr(args, "harness", "python") == "pi"
    if use_pi:  # the agent loop is pi (harness/pi_agent.py); everything around the episode is shared
        from .harness import pi_agent
        row["harness"].update(loop="pi", pi=pi_agent.pi_settings_dict()["settings"], pi_version=pi_agent.pi_version(),
                              screenshots=bool(getattr(args, "pi_screenshots", False)), sandbox=pi_agent.sandbox_mode(),
                              browser=pi_agent.browser_layer(getattr(args, "pi_browser", None) or pi_agent.DEFAULT_BROWSER))
    try:
        if live_recall and not daemon:
            raise RuntimeError("Live recall requires the browser-recall daemon")
        if daemon:
            stores = list(store or [])
        else:
            store = RecallStore() if store is None else store
            row["n_cards_preloaded"] = len(store.all())
        t0 = time.monotonic()
        ep = await asyncio.to_thread(make_episode, task)
        hs, h = ep.handles, ep.handle
        sites = {k: v.base_url for k, v in hs.items()}
        s = await pool.new_session(h.login_cookies())
        if daemon:
            write = recorded if isinstance(recorded, str) else _store_name("ep", task)
            recall = await pool.recall_session(s, sites=sites, stores=stores, write_store=write,
                                               live=True if live_recall else None)
            row["harness"]["live_recall"] = live_recall
            row["n_cards_preloaded"] = len(await recall.cards())
        if not daemon or (recorded is not None and (chain or not live_recall)):
            rec = Recorder(sites).attach(s.context)
        start = h.base_url + task.start_path
        await s.page.goto(start)
        # Older templates need time to discover the UI. V3 uses Pi's loop guard and compaction, with a high backstop.
        no_limit = use_pi and task.version >= 3 and args.max_turns <= 0
        mt = NO_LIMIT_CAP if no_limit else (getattr(task, "budget_turns", 30) * 3) if args.max_turns <= 0 else args.max_turns
        others = "".join(f" Also open in this task: {k} ({v.base_url})." for k, v in hs.items() if k != task.site)
        prompt = (f"Site: {task.site} ({h.base_url}). The browser is open at {start} and you are logged in.{others}\n"
                  f"Task: {task.intent}\nYou have at most {mt} turns.")
        env = TimedToolEnv(s, recall if daemon else store, sites)
        if use_pi:  # neutral user message (research/mcp-tool-design.md §5); the limit is in model steps
            recall_note = f"\n{pi_agent.RECALL_PROMPT_NOTE}" if live_recall else ""
            prompt = (f"Site: {task.site} ({h.base_url}). The browser is open at {start}.{others}\nTask: {task.intent}{recall_note}"
                      + ("" if no_limit else f"\nLimit: {mt} steps. A step is one reply from you; a reply may contain several tool calls."))
            keep = getattr(args, "pi_keep_dir", None)
            r = await asyncio.wait_for(
                pi_agent.run_pi_episode(env, prompt, base_url=args.base_url, model=args.model,
                                        temperature=args.temperature, seed=getattr(args, 'sample_seed', args.seed),
                                        max_turns=mt, max_tokens=getattr(args, 'max_tokens', None),
                                        api_key_env=getattr(args, "api_key_env", None) or "OPENAI_API_KEY",
                                        screenshots=bool(getattr(args, "pi_screenshots", False)),
                                        keep_dir=os.path.join(keep, f"{condition}_{task.task_id.replace(':', '_')}") if keep else None,
                                        extra_body=getattr(args, "extra_body", None) or None, timeout_s=args.episode_timeout,
                                        provider=getattr(args, "provider", None),
                                        reasoning_effort=getattr(args, "reasoning_effort", None),
                                        browser=getattr(args, "pi_browser", None) or pi_agent.DEFAULT_BROWSER),
                timeout=args.episode_timeout + 120)  # pi stops itself at episode_timeout and keeps the partial run; a backstop
            env.tool_time_s = r["tool_time_s"]  # pi's tool wall time (tools of one step run in parallel), bash included
            r.pop("trailing_no_tool_turns", None)
        else:
            r = await asyncio.wait_for(  # one stuck model or browser call must not hang the whole run
                run_episode(client, args.model, env, prompt,
                            temperature=args.temperature, seed=getattr(args, 'sample_seed', args.seed), max_turns=mt,
                            max_tokens=getattr(args, 'max_tokens', None), extra_body=getattr(args, 'extra_body', None)),
                timeout=args.episode_timeout)
        finished = r.pop("finished")
        row.update(r)
        if not use_pi:  # pi rows carry the server-reported reasoning tokens
            row["reasoning_tokens"] = sum(text_tokens(m.get("reasoning_content") or "") for m in r["trajectory"] if m.get("role") == "assistant")
        if daemon and live_recall and not chain:
            await recall.record()
            row["n_cards_recorded"] = len(await recall.cards())
        elif recorded is None:
            if daemon:
                await recall.record(note=task.intent)
            else:
                store.add(await rec.build_cards(note=task.intent))
        g = await _maybe(grade(task, hs, r["answer"], finished))
        row["success"], row["grade_detail"] = bool(g.success), g.detail
        if task.version == 5:
            row["components"] = g.components
        row["fast_success"] = row["success"] and row["n_turns"] <= row["par_turns"]
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:500]
        traceback.print_exc()
    finally:
        if recorded is not None and rec is not None:
            try:
                from .chain import recorder_note
                note = recorder_note(rec, row["trajectory"])
                if daemon:
                    row["n_cards_recorded"] = len((await recall.record(note=note))["cards"])
                else:
                    recorded += await rec.build_cards(note=note)
            except Exception:
                traceback.print_exc()
        if recall is not None:
            await recall.close()
        if env is not None:
            row["tool_time_s"] = round(env.tool_time_s, 3)
        if s is not None:
            await s.close()
        if ep is not None:
            await asyncio.to_thread(ep.close)
        row["wall_time_s"] = round(time.monotonic() - t0, 3)
        row["model_time_s"] = round(row["model_time_s"], 3)
        row["end"] = episode_end(row)
    return row


def _agg(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for m, key in METRICS.items():
        if m == "fast_success_rate" and any(r["condition"] != "warm" for r in rows):
            out[m] = None  # par is a warm-replay target; cold runs (3x budget, no cards) are not scored on it
            continue
        vals = [r["prompt_tokens"] + r["completion_tokens"] if key is None else float(r.get(key) or 0) for r in rows]
        out[m] = round(statistics.fmean(vals), 4) if vals else None
    out["n_errors"] = sum(1 for r in rows if r.get("error"))
    return out


def summarize(rows: list[dict]) -> dict:
    """Per condition and per condition×site (and ×tier, keys "tier1".."tier3") metrics; mean ± std over seeds."""
    groups: dict[tuple, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for key in ((r["condition"], "all"), (r["condition"], r["site"])) + (((r["condition"], f"tier{r['tier']}"),) if r.get("tier") else ()):
            groups[key][r["seed"]].append(r)
    seeds = sorted({r["seed"] for r in rows})
    res = {"models": sorted({r["model"] for r in rows}), "splits": sorted({r["split"] for r in rows}),
           "bench_revs": sorted({r.get("bench_rev", "") for r in rows}), "seeds": seeds, "n_episodes": len(rows),
           "sandbox": sorted({(r.get("harness") or {}).get("sandbox") or "n/a" for r in rows}),  # pi's bash sandbox modes
           "browser": sorted({(r.get("harness") or {}).get("browser") or "n/a" for r in rows}),  # pi's browser layers
           "by_condition": {}}
    for (cond, site), by_seed in sorted(groups.items()):
        per_seed = [_agg(v) for _, v in sorted(by_seed.items())]
        stats = {"n": sum(p["n"] for p in per_seed), "n_errors": sum(p["n_errors"] for p in per_seed),
                 "ends": dict(Counter(r.get("end") or episode_end(r) for v in by_seed.values() for r in v))}
        for m in METRICS:
            vals = [p[m] for p in per_seed if p[m] is not None]
            stats[m] = {"mean": round(statistics.fmean(vals), 4) if vals else None,
                        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0}
        if res["bench_revs"] == [bench_rev(5)]:
            # The challenge assigns different numbers of cases to each world.
            # Every case gets one vote, while std still describes the per-seed rates.
            wins = sum(bool(r["success"]) for items in by_seed.values() for r in items)
            stats["success_rate"]["mean"] = round(wins / stats["n"], 4)
        res["by_condition"].setdefault(cond, {})[site] = stats
    task = res["by_condition"].get("task", {}).get("all")
    warm = res["by_condition"].get("warm", {}).get("all")
    if task:
        res["headline"] = {"condition": "task", "success_rate": task["success_rate"]}
        if {"v5.0", bench_rev(5)}.intersection(res["bench_revs"]):
            if len(res["bench_revs"]) > 1:
                raise ValueError("Summarize v5 and earlier benchmark revisions separately")
            res["headline"]["passed"] = {
                key: sum(bool((r.get("components") or {}).get(key)) for r in rows)
                for key in ("primary", "handoff", "clean")
            }
            res["headline"]["passed"]["joint"] = sum(bool(r["success"]) for r in rows)
    elif warm:  # Preserve the headline when summarizing archived rows.
        res["headline"] = {"condition": "warm", "success_rate": warm["success_rate"], "fast_success_rate": warm["fast_success_rate"]}
    if any(r.get("chain_id") for r in rows):  # two-step chores: per-step rows are under by_condition chain1 / chain2
        from .chain import chain_summary
        res["chain"] = chain_summary(rows)
    return res


def print_summary(s: dict):
    print(f"models={s['models']} seeds={s['seeds']} episodes={s['n_episodes']}")
    if "passed" in s.get("headline", {}):
        print("passed", s["headline"]["passed"])
    cols = ["success_rate", "fast_success_rate", "turns", "tool_calls", "total_tokens", "wall_time_s"]
    print(f"{'condition':9} {'site':8} {'n':>4} " + " ".join(f"{c:>18}" for c in cols))
    for cond, sites in s["by_condition"].items():
        for site, st in sorted(sites.items(), key=lambda kv: kv[0] != "all"):
            print(f"{cond:9} {site:8} {st['n']:>4} " + " ".join(
                f"{st[c]['mean']:>10.3f}±{st[c]['std']:<7.3f}" if st[c]["mean"] is not None else f"{'-':>18}" for c in cols))
    for cond, sites in s["by_condition"].items():
        print(f"{cond} episode ends: " + ", ".join(f"{k}={sites['all']['ends'].get(k, 0)}" for k in END_CLASSES))
    if s.get("chain"):
        from .chain import print_chain_summary
        print_chain_summary(s["chain"])


async def run(args) -> dict:
    from . import chain
    from .tasks.generate import generate_with_shortfalls

    chain_mode = getattr(args, "mode", "single") == "chain"
    codex = getattr(args, "provider", None) == "openai-codex"
    if codex and getattr(args, "pi_screenshots", None) is None:
        args.pi_screenshots = True  # the Codex models take images
    if getattr(args, "harness", "python") == "pi" and getattr(args, "pi_screenshots", None) is None:
        from .harness import pi_agent  # default: offer the screenshot tool when the server takes images
        args.pi_screenshots = await pi_agent.server_takes_images(args.base_url, args.model,
                                                                getattr(args, "api_key_env", None) or "OPENAI_API_KEY")
        print(f"pi screenshot tool: {'on' if args.pi_screenshots else 'off (the server takes no images)'}", flush=True)
    version = getattr(args, "version", None)
    version = (2 if chain_mode else 3) if version is None else version
    if getattr(args, "harness", "python") == "pi" and version >= 3 and not getattr(args, "allow_unsandboxed", False):
        from .harness import pi_agent
        if pi_agent.sandbox_mode() == "none":  # pi's bash could read the sites' DBs, the repo and the Codex login
            raise SystemExit("pi's bash has no sandbox here (bin/sandbox --probe: none; Landlock or root needed): "
                             "RecallBench v3 refuses to run unsandboxed; pass --allow-unsandboxed to run anyway")
    if chain_mode and version != 2:
        raise SystemExit("--mode chain runs RecallBench v2 templates only (--version 2)")
    tasks, shortfalls = generate_with_shortfalls(args.split, args.seed, args.n_per_template,
                                                 version=None if version < 0 else version)
    if getattr(args, "templates", ""):
        keep = tuple(p for p in args.templates.split(",") if p)
        if version == 5:
            keep = tuple(p.replace(".v3.", ".v5.") for p in keep)

        def selected(tid):
            return tid.startswith(keep) or any(f".{p}" in tid for p in keep)

        tasks = [t for t in tasks if selected(t.template_id)]
        if version == 5:
            shortfalls = {tid: n for tid, n in shortfalls.items() if selected(tid)}
    if version == 5 and (shortfalls or not tasks):
        raise SystemExit(f"Incomplete v5 evaluation at seed {args.seed}: {shortfalls or 'no matching templates'}")
    if shortfalls:
        print(f"warning: fewer than {args.n_per_template} distinct instances at seed {args.seed}: {shortfalls}", flush=True)
    if chain_mode:
        tasks = chain.chain_tasks(tasks)  # step 2 of every chain is a feasible instance
    if args.limit:
        tasks = tasks[: args.limit]
    suffix = "_chain" if chain_mode else "_v5" if version == 5 else ""
    out = Path(args.out or f"runs/eval_{args.model.replace('/', '_')}_{args.split}_s{args.seed}" + suffix)
    out.mkdir(parents=True, exist_ok=True)
    kept = chain.complete_rows(out / "results.jsonl") if chain_mode and getattr(args, "resume", False) else []
    if kept:  # resume: keep the complete chains, rerun the rest (a half-done chain restarts at step 1)
        done = {chain.chain_key(r) for r in kept}
        tasks = [t for t in tasks if chain.chain_key(t) not in done]
        tmp = out / "results.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in kept))
        os.replace(tmp, out / "results.jsonl")
        print(f"resume: kept {len(done)} complete chains, {len(tasks)} to run", flush=True)
    if codex:  # fail before any episode if there is no Codex login
        from .harness.codex_auth import codex_proxy
        await codex_proxy()
    client = AsyncOpenAI(base_url=args.base_url or "http://unused.invalid/v1", api_key=os.environ.get(args.api_key_env) or "EMPTY", timeout=120, max_retries=1)
    pool = await BrowserPool().start()
    sem = asyncio.Semaphore(args.concurrency)
    rows: list[dict] = list(kept)
    fh = open(out / "results.jsonl", "a" if kept else "w")

    async def one(task):
        async with sem:
            row = await run_task(task, "task", pool, client, args)
        rows.append(row)
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print(f"[{len(rows)}/{len(tasks)}] {task.task_id:40} success={row['success']} "
              f"calls={row['n_tool_calls']} browser={row['n_browser_actions']} replays={row['n_replays']} "
              f"tok={row['prompt_tokens'] + row['completion_tokens']} t={row['wall_time_s']:.1f}s"
              + (f" error={row['error'][:80]}" if row["error"] else ""), flush=True)

    async def one_chain(task):
        async with sem:
            pair = await chain.run_chain(task, pool, client, args)
        for row in pair:
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            print(f"[{len(rows) - len(kept)}/{2 * len(tasks)}] step{row['step']} {row['task_id']:48} success={row['success']} "
                  f"calls={row['n_tool_calls']} browser={row['n_browser_actions']} replays={row['n_replays']}/{row['n_replay_failures']}fail "
                  f"cards={row.get('n_cards_recorded', row['n_cards_preloaded'])} tok={row['prompt_tokens'] + row['completion_tokens']} "
                  f"t={row['wall_time_s']:.1f}s end={row['end']}" + (f" error={row['error'][:80]}" if row["error"] else ""), flush=True)
        fh.flush()

    try:
        if chain_mode:
            await asyncio.gather(*(one_chain(t) for t in tasks))
        else:
            await asyncio.gather(*(one(t) for t in tasks))
    finally:
        fh.close()
        await pool.stop()
        if getattr(args, "harness", "python") == "pi":
            from .harness import pi_agent
            await pi_agent.stop_episode_server()
        if codex:
            from .harness import codex_auth
            proxy = await codex_auth.codex_proxy()
            codex_usage = {"requests": proxy.n_requests, "http_429": proxy.n_429, "rate_limits": proxy.rate_limits}
            await codex_auth.stop_codex_proxy()
    summary = summarize(rows)
    if codex:
        summary["codex"] = codex_usage  # the subscription's newest rate-limit headers (x-codex-*)
        print(f"codex: {codex_usage}")
    summary["shortfalls"] = shortfalls  # {template id: instances missing} when a template has fewer than n distinct goals
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"wrote {out / 'results.jsonl'} and {out / 'summary.json'}")
    return summary


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["summarize"]:
        p = argparse.ArgumentParser(prog="python -m recall_agent.eval summarize")
        p.add_argument("results", nargs="+", help="results.jsonl files (e.g. one per seed)")
        p.add_argument("--out", help="write the summary JSON here")
        a = p.parse_args(argv[1:])
        rows = [json.loads(line) for f in a.results for line in open(f) if line.strip()]
        s = summarize(rows)
        if a.out:
            Path(a.out).write_text(json.dumps(s, indent=2))
        print_summary(s)
        return
    p = argparse.ArgumentParser(prog="python -m recall_agent.eval")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://host:8000/v1 (required unless --provider openai-codex)")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--live-recall", action=argparse.BooleanOptionalAction, default=True,
                   help="browser-recall daemon only: each recall_lookup first turns the episode's own traffic so far into "
                        "cards (real use), so a request made in the browser can be looked up and replayed in the same episode")
    p.add_argument("--mode", default="single", choices=["single", "chain"],
                   help="single: each task once; chain: historical two-step chores (v2)")
    p.add_argument("--resume", action="store_true", help="chain mode: keep the complete chains already in results.jsonl")
    p.add_argument("--n-per-template", type=int, help="instances per template (default 1 for v5, otherwise 5)")
    p.add_argument("--limit", type=int, default=0, help="only the first N tasks")
    p.add_argument("--templates", default="", help="comma-separated template id prefixes or parts (e.g. chore,wca)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out", help="output directory (default runs/eval_<model>_<split>_s<seed>)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-turns", type=int, default=0, help="0 = each task's own turn budget (task.budget_turns)")
    p.add_argument("--version", type=int, default=None, help="RecallBench version (default 3; 5 for the 31 handoffs; chain mode: 2)")
    p.add_argument("--episode-timeout", type=float, default=600, help="seconds per episode before it is scored as failed")
    p.add_argument("--harness", default="pi", choices=["python", "pi"],
                   help="agent loop: python (harness/agent.py) or pi (harness/pi_agent.py: pi + our MCP tools)")
    p.add_argument("--pi-keep-dir", default=None, help="pi harness: keep each episode's pi dir (agent config, stderr, "
                   "provider requests) under this folder")
    p.add_argument("--pi-screenshots", action=argparse.BooleanOptionalAction, default=None,
                   help="pi harness: offer the on-demand browser_take_screenshot tool (1280x800 PNG; only the newest "
                   "image stays in context). Default: on when the server takes images (SGLang --enable-multimodal), "
                   "checked once at start")
    p.add_argument("--pi-browser", default="playwright", choices=["playwright", "halo"],
                   help="pi harness: browser layer. playwright (default): the official Playwright MCP server "
                   "(@playwright/mcp, pinned in pi_agent.PLAYWRIGHT_MCP_VERSION) on the episode's signed-in tab; halo: "
                   "our own browser tools (rows before harness 8)")
    p.add_argument("--allow-unsandboxed", action="store_true",
                   help="pi harness: run --version 3 even when bin/sandbox has no mode here (macOS; rows say sandbox none)")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key (vLLM: any value)")
    p.add_argument("--provider", default=None, choices=["openai-codex"],
                   help="pi harness: openai-codex = OpenAI models (e.g. gpt-6.2-sol) through the ChatGPT subscription "
                   "login of the Codex CLI (~/.codex/auth.json; harness/codex_auth.py), no --base-url. Default: the "
                   "OpenAI-compatible server at --base-url")
    p.add_argument("--reasoning-effort", default=None,
                   choices=["off", "minimal", "low", "medium", "high", "xhigh", "max"],
                   help="pi harness: pi's thinking level (--provider openai-codex default: medium; otherwise not sent)")
    a = p.parse_args(argv)
    if a.n_per_template is None:
        a.n_per_template = 1 if a.version == 5 else 5
    if a.provider == "openai-codex":
        if a.harness != "pi":
            p.error("--provider openai-codex needs --harness pi")
        a.reasoning_effort = a.reasoning_effort or "medium"
    elif not a.base_url:
        p.error("--base-url is required")
    if a.reasoning_effort and a.harness != "pi":
        p.error("--reasoning-effort needs --harness pi")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
