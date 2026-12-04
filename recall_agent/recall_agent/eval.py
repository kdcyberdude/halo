"""RecallBench eval: `python -m recall_agent.eval --base-url URL --model NAME --seed S --split test`.

Runs each generated task in a fresh site DB, cold (empty recall store) and/or warm (store preloaded with cards
recorded from an oracle UI run of a sibling instance), grades it, and writes results.jsonl + summary.json.
v2 warm stores are "lived-in": they also hold the cards of every other template of the same split (as a store that
has seen earlier work would), so the agent has to pick the right card. Each row also carries `par_turns` and
`fast_success` (solved within par = half the turn budget plus one): the speed-first headline number.
`python -m recall_agent.eval summarize results*.jsonl` aggregates mean ± std over seeds.
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import statistics
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

from openai import AsyncOpenAI

from .harness import config as harness_config
from .harness.agent import run_episode
from .harness.browser import BrowserPool
from .harness.recorder import RecallStore, Recorder
from .harness.tools import ToolEnv

METRICS = {"success_rate": "success", "fast_success_rate": "fast_success", "turns": "n_turns", "tool_calls": "n_tool_calls", "browser_actions": "n_browser_actions",
           "replays": "n_replays", "replay_failures": "n_replay_failures", "prompt_tokens": "prompt_tokens",
           "completion_tokens": "completion_tokens", "total_tokens": None, "wall_time_s": "wall_time_s",
           "model_time_s": "model_time_s"}


async def _maybe(x):
    return await x if inspect.isawaitable(x) else x


async def record_sibling(task, pool: BrowserPool) -> list[dict]:
    """Warm mode: oracle-run the sibling instance on its own fresh DB and turn its traffic into cards."""
    from .tasks import make_episode, oracle, sibling

    sib = sibling(task)
    ep = await asyncio.to_thread(make_episode, sib)
    try:
        s = await pool.new_session(ep.handle.login_cookies())
        rec = Recorder({k: v.base_url for k, v in ep.handles.items()}).attach(s.context)
        await _maybe(oracle.run(sib, s.page, base_url=ep.handle.base_url))
        cards = await rec.build_cards(note=sib.intent)  # slot-less inference, as in real use
        await s.close()
        return cards
    finally:
        await asyncio.to_thread(ep.close)


_LIBRARY: dict[str, asyncio.Future] = {}  # task_id of a template's first instance -> its recorded cards


async def record_library(task, pool: BrowserPool) -> list[dict]:
    """v2 warm mode: cards from one recorded run of every other template of the task's split and version at this
    seed (each recorded once per process), i.e. what a store that has seen earlier work on these sites holds."""
    from .tasks import generate

    out = []
    for t in generate(task.split, task.seed, 1, version=task.version):
        if t.template_id != task.template_id:
            if t.task_id not in _LIBRARY:
                _LIBRARY[t.task_id] = asyncio.ensure_future(record_sibling(t, pool))
            out += await _LIBRARY[t.task_id]
    return out


def par_turns(task) -> int:
    """Turns a clean replay run needs plus one: lookup, read the targets, one replay batch, done."""
    return getattr(task, "budget_turns", 30) // 2 + 1


async def run_task(task, condition: str, pool: BrowserPool, client: AsyncOpenAI, args) -> dict:
    from .tasks import grade, make_episode

    t0 = time.monotonic()
    row = {"task_id": task.task_id, "template_id": task.template_id, "site": task.site, "split": task.split,
           "condition": condition, "model": args.model, "seed": task.seed, "success": False, "fast_success": False,
           "par_turns": par_turns(task), "grade_detail": "",
           "answer": None, "n_turns": 0, "n_tool_calls": 0, "tool_calls_by_name": {}, "n_browser_actions": 0,
           "n_replays": 0, "n_replay_failures": 0, "prompt_tokens": 0, "completion_tokens": 0, "wall_time_s": 0.0,
           "model_time_s": 0.0, "n_cards_preloaded": 0, "error": None, "harness": harness_config.as_dict(),
           "trajectory": []}
    ep = s = None
    try:
        store = RecallStore()
        if condition == "warm":
            if task.version >= 2:
                store.add(await record_library(task, pool))
            store.add(await record_sibling(task, pool))  # last: its cards replace the library's for the same endpoint
            row["n_cards_preloaded"] = len(store.all())
        t0 = time.monotonic()  # the episode clock starts after the (offline) warm recording
        ep = await asyncio.to_thread(make_episode, task)
        hs, h = ep.handles, ep.handle
        s = await pool.new_session(h.login_cookies())
        rec = Recorder({k: v.base_url for k, v in hs.items()}).attach(s.context)
        start = h.base_url + task.start_path
        await s.page.goto(start)
        # Turn budget: warm gets the task's budget; cold (first visit, no recordings) gets 3x, enough to do the task
        # by browsing once while it is recorded. --max-turns N overrides both.
        mt = (getattr(task, "budget_turns", 30) * (3 if condition == "cold" else 1)) if args.max_turns <= 0 else args.max_turns
        others = "".join(f" Also open in this task: {k} ({v.base_url})." for k, v in hs.items() if k != task.site)
        prompt = (f"Site: {task.site} ({h.base_url}). The browser is open at {start} and you are logged in.{others}\n"
                  f"Task: {task.intent}\nYou have at most {mt} turns.")
        r = await asyncio.wait_for(  # one stuck model or browser call must not hang the whole run
            run_episode(client, args.model, ToolEnv(s, store, {k: v.base_url for k, v in hs.items()}), prompt,
                        temperature=args.temperature, seed=getattr(args, 'sample_seed', args.seed), max_turns=mt,
                        max_tokens=getattr(args, 'max_tokens', None), extra_body=getattr(args, 'extra_body', None)),
            timeout=args.episode_timeout)
        r.pop("finished")
        row.update(r)
        store.add(await rec.build_cards(note=task.intent))  # recording is always on; no task slots, as in real use
        g = await _maybe(grade(task, hs, r["answer"]))
        row["success"], row["grade_detail"] = bool(g.success), g.detail
        row["fast_success"] = row["success"] and row["n_turns"] <= row["par_turns"]
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:500]
        traceback.print_exc()
    finally:
        if s is not None:
            await s.close()
        if ep is not None:
            await asyncio.to_thread(ep.close)
        row["wall_time_s"] = round(time.monotonic() - t0, 3)
        row["model_time_s"] = round(row["model_time_s"], 3)
    return row


def _agg(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for m, key in METRICS.items():
        vals = [r["prompt_tokens"] + r["completion_tokens"] if key is None else float(r.get(key) or 0) for r in rows]
        out[m] = round(statistics.fmean(vals), 4) if vals else None
    out["n_errors"] = sum(1 for r in rows if r.get("error"))
    return out


def summarize(rows: list[dict]) -> dict:
    """Per condition and per condition×site metrics; mean ± std over seeds."""
    groups: dict[tuple, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for key in ((r["condition"], "all"), (r["condition"], r["site"])):
            groups[key][r["seed"]].append(r)
    seeds = sorted({r["seed"] for r in rows})
    res = {"models": sorted({r["model"] for r in rows}), "splits": sorted({r["split"] for r in rows}),
           "seeds": seeds, "n_episodes": len(rows), "by_condition": {}}
    for (cond, site), by_seed in sorted(groups.items()):
        per_seed = [_agg(v) for _, v in sorted(by_seed.items())]
        stats = {"n": sum(p["n"] for p in per_seed), "n_errors": sum(p["n_errors"] for p in per_seed)}
        for m in METRICS:
            vals = [p[m] for p in per_seed if p[m] is not None]
            stats[m] = {"mean": round(statistics.fmean(vals), 4) if vals else None,
                        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0}
        res["by_condition"].setdefault(cond, {})[site] = stats
    return res


def print_summary(s: dict):
    print(f"models={s['models']} seeds={s['seeds']} episodes={s['n_episodes']}")
    cols = ["success_rate", "fast_success_rate", "turns", "tool_calls", "total_tokens", "wall_time_s"]
    print(f"{'condition':9} {'site':8} {'n':>4} " + " ".join(f"{c:>18}" for c in cols))
    for cond, sites in s["by_condition"].items():
        for site, st in sorted(sites.items(), key=lambda kv: kv[0] != "all"):
            print(f"{cond:9} {site:8} {st['n']:>4} " + " ".join(
                f"{st[c]['mean']:>10.3f}±{st[c]['std']:<7.3f}" if st[c]["mean"] is not None else f"{'-':>18}" for c in cols))


async def run(args) -> dict:
    from .tasks import generate

    tasks = generate(args.split, args.seed, args.n_per_template, version=None if args.version < 0 else args.version)
    if getattr(args, "templates", ""):
        keep = tuple(p for p in args.templates.split(",") if p)
        tasks = [t for t in tasks if t.template_id.startswith(keep) or any(f".{p}" in t.template_id for p in keep)]
    if args.limit:
        tasks = tasks[: args.limit]
    conds = ["cold", "warm"] if args.condition == "both" else [args.condition]
    out = Path(args.out or f"runs/eval_{args.model.replace('/', '_')}_{args.split}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env) or "EMPTY", timeout=120, max_retries=1)
    pool = await BrowserPool().start()
    sem = asyncio.Semaphore(args.concurrency)
    rows: list[dict] = []
    fh = open(out / "results.jsonl", "w")

    async def one(task, cond):
        async with sem:
            row = await run_task(task, cond, pool, client, args)
        rows.append(row)
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print(f"[{len(rows)}/{len(tasks) * len(conds)}] {cond:4} {task.task_id:40} success={row['success']} "
              f"calls={row['n_tool_calls']} browser={row['n_browser_actions']} replays={row['n_replays']} "
              f"tok={row['prompt_tokens'] + row['completion_tokens']} t={row['wall_time_s']:.1f}s"
              + (f" error={row['error'][:80]}" if row["error"] else ""), flush=True)

    try:
        await asyncio.gather(*(one(t, c) for t in tasks for c in conds))
    finally:
        fh.close()
        await pool.stop()
    summary = summarize(rows)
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
    p.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://host:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--condition", default="both", choices=["cold", "warm", "both"])
    p.add_argument("--n-per-template", type=int, default=5, help="task instances per template (fresh items per seed)")
    p.add_argument("--limit", type=int, default=0, help="only the first N tasks")
    p.add_argument("--templates", default="", help="comma-separated template id prefixes or parts (e.g. chore,wca)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out", help="output directory (default runs/eval_<model>_<split>_s<seed>)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-turns", type=int, default=0, help="0 = each task's own turn budget (task.budget_turns)")
    p.add_argument("--version", type=int, default=1, help="RecallBench task version: 0, 1, or -1 for all")
    p.add_argument("--episode-timeout", type=float, default=600, help="seconds per episode before it is scored as failed")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key (vLLM: any value)")
    asyncio.run(run(p.parse_args(argv)))


if __name__ == "__main__":
    main()
