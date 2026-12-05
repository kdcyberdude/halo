"""RecallBench eval: `python -m recall_agent.eval --base-url URL --model NAME --seed S --split test`.

Runs each generated task in a fresh site DB, cold (empty recall store) and/or warm (store preloaded with cards
recorded from an oracle UI run of a sibling instance), grades it, and writes results.jsonl + summary.json.
v2 warm stores are "lived-in": they also hold the cards of every other template of the same split (as a store that
has seen earlier work would), so the agent has to pick the right card. Each row also carries `par_turns` and
`fast_success` (solved within par turns): the speed-first headline number. Par is the template's ideal warm plan plus
one turn for v2 (tasks.v2.IDEAL_TURNS), half the turn budget plus one for v0/v1. fast_success is a warm metric: cold
rows keep the field, but the summary reports fast_success_rate for warm only. Each row also gets `end`, how the
episode ended (END_CLASSES), and the summary counts them, and `bench_rev`, the benchmark revision of its task
(tasks.BENCH_REV; the summary lists the revisions it covers), and `harness_rev`, the harness revision it ran under
(harness_rev(): system prompt, tools, harness settings).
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
from .harness.recorder import RecallStore, Recorder
from .harness.tools import ToolEnv

METRICS = {"success_rate": "success", "fast_success_rate": "fast_success", "turns": "n_turns", "tool_calls": "n_tool_calls", "browser_actions": "n_browser_actions",
           "replays": "n_replays", "replay_failures": "n_replay_failures", "prompt_tokens": "prompt_tokens",
           "completion_tokens": "completion_tokens", "total_tokens": None, "wall_time_s": "wall_time_s",
           "model_time_s": "model_time_s"}


def harness_rev(harness: str = "python", screenshots: bool = False) -> str:
    """The harness revision a row ran under: a hash of what shapes the policy's context, the system prompt, the tool
    schemas, the harness settings (harness.config) and harness.agent.HARNESS_VERSION if the harness defines one. Rows
    of different revisions never share a collect resume key or a GRPO group; rows written before it existed read as ""
    (their own bucket). harness "pi" (--harness pi): pi's prompt, tools, settings and version (pi_agent), and whether the
    screenshot tool is on (--pi-screenshots)."""
    from .harness.tools import TOOLS

    if harness == "pi":
        from .harness import pi_agent
        blob = json.dumps(["pi", pi_agent.pi_settings_dict(screenshots), harness_config.as_dict()], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    blob = json.dumps([harness_agent.SYSTEM_PROMPT, TOOLS, harness_config.as_dict(), getattr(harness_agent, "HARNESS_VERSION", "")],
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


async def record_sibling(task, pool: BrowserPool) -> list:
    """Warm mode: oracle-run the sibling instance on its own fresh DB and turn its traffic into cards. Returns the cards
    (recall_backend "python") or [the browser-recall card store the daemon wrote them to] ("browser_recall")."""
    from .tasks import make_episode, oracle, sibling

    sib = sibling(task)
    ep = await asyncio.to_thread(make_episode, sib)
    try:
        sites = {k: v.base_url for k, v in ep.handles.items()}
        s = await pool.new_session(ep.handle.login_cookies())
        if pool.recall_backend == "browser_recall":
            name = _store_name("rec", sib)
            m = await pool.recall_session(s, sites=sites, stores=[name], write_store=name)
            try:
                await _maybe(oracle.run(sib, s.page, base_url=ep.handle.base_url))
                await m.record(note=sib.intent)
            finally:
                await m.close()
            out = [name]
        else:
            rec = Recorder(sites).attach(s.context)
            await _maybe(oracle.run(sib, s.page, base_url=ep.handle.base_url))
            out = await rec.build_cards(note=sib.intent)  # slot-less inference, as in real use
        await s.close()
        return out
    finally:
        await asyncio.to_thread(ep.close)


_LIBRARY: dict[tuple, asyncio.Future] = {}  # (daemon dir or "", task_id of a template's first instance) -> its recording


LIBRARY_SEED_OFFSET = 7919  # any fixed offset; seeds in use are < 2000


async def record_library(task, pool: BrowserPool) -> list[dict]:
    """v2 warm mode: cards from one recorded run of every other template of the task's split and version, recorded
    on another seed (LIBRARY_SEED_OFFSET; each recorded once per process), i.e. what a store that has seen earlier work
    on these sites holds. Another seed, so a related template's run never performs this task's targets (at the same
    seed real_otp.verify / otp_batch and wa999 / assign_to_author shared targets in 36 of 350 test tasks)."""
    from .tasks import generate

    scope = (await pool.recall_daemon()).dir if pool.recall_backend == "browser_recall" else ""  # stores live per daemon
    out = []
    for t in generate(task.split, task.seed + LIBRARY_SEED_OFFSET, 1, version=task.version):
        if t.template_id != task.template_id:
            if (scope, t.task_id) not in _LIBRARY:
                _LIBRARY[scope, t.task_id] = asyncio.ensure_future(record_sibling(t, pool))
            out += await _LIBRARY[scope, t.task_id]
    return out


def par_turns(task) -> int:
    """Turns a clean warm replay run needs plus one. v2: the template's ideal plan (tasks.v2.IDEAL_TURNS) + 1, set
    independently of budget_turns; v0/v1: half the budget plus one."""
    from .tasks.v2 import par_turns as v2_par

    return v2_par(task.template_id) or getattr(task, "budget_turns", 30) // 2 + 1


END_CLASSES = ("success", "collateral", "infeasible_missed", "turn_limit", "wrong_done", "no_done", "error")


_AGENT_ENDS = ("max turns", "no tool call", "episode timeout")  # the agent's own stops; any other error is infrastructure


def episode_end(row: dict) -> str:
    """How an episode ended, first match wins: success; error (infrastructure: a failed model call, a timeout or a
    harness exception, whatever the DB shows); collateral (a write outside the task, v2); infeasible_missed (an infeasible
    instance not reported, without collateral); turn_limit (out of turns, or pi out of time, without done); wrong_done (done was called, the
    result is wrong or incomplete); no_done (stopped without done: no tool call for several turns). success stays first
    so `end` agrees with the success metric (the grader passed it although the run broke off later)."""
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
    if (row.get("tool_calls_by_name") or {}).get("done"):
        return "wrong_done"
    return "no_done"


async def run_task(task, condition: str, pool: BrowserPool, client: AsyncOpenAI, args, *,
                   store: RecallStore | list[str] | None = None, recorded: list | str | None = None) -> dict:
    """One episode, graded. Chain steps (chain.py, conditions chain1/chain2) pass `store`, what the agent starts with
    as is, and `recorded`, where the cards recorded from this episode's own traffic go (also when it failed or timed
    out), noted only with what a recorder sees (chain.recorder_note), never the task. With the pool's recall_backend
    "python" these are a RecallStore and a list that receives the cards; with "browser_recall" (the daemon records
    the episode's page and serves the recall tools over MCP) the names of the card stores to read and of the store
    to write (row n_cards_recorded counts its cards)."""
    from .tasks import bench_rev, grade, make_episode

    t0 = time.monotonic()
    row = {"task_id": task.task_id, "bench_rev": bench_rev(task.version), "template_id": task.template_id, "site": task.site, "split": task.split, "tier": task.params.get("tier"),
           "condition": condition, "model": args.model, "seed": task.seed, "success": False, "fast_success": False,
           "par_turns": par_turns(task), "end": "error", "grade_detail": "",
           "infeasible": not task.params.get("_g", {}).get("feasible", True),
           "answer": None, "n_turns": 0, "n_tool_calls": 0, "tool_calls_by_name": {}, "n_browser_actions": 0,
           "n_replays": 0, "n_replay_failures": 0, "prompt_tokens": 0, "completion_tokens": 0, "wall_time_s": 0.0,
           "model_time_s": 0.0, "tool_time_s": 0.0, "reasoning_tokens": 0, "n_cards_preloaded": 0, "error": None, "harness": harness_config.as_dict(),
           "harness_rev": harness_rev(getattr(args, "harness", "python"), bool(getattr(args, "pi_screenshots", False))),
           "trajectory": []}
    ep = s = rec = env = recall = None
    chain = condition.startswith("chain")
    daemon = pool.recall_backend == "browser_recall"
    row["harness"]["recall_backend"] = pool.recall_backend
    use_pi = getattr(args, "harness", "python") == "pi"
    if use_pi:  # the agent loop is pi (harness/pi_agent.py); everything around the episode is shared
        from .harness import pi_agent
        row["harness"].update(loop="pi", pi=pi_agent.pi_settings_dict()["settings"], pi_version=pi_agent.pi_version(),
                              screenshots=bool(getattr(args, "pi_screenshots", False)))
    try:
        if daemon:
            stores = list(store or [])
            if condition == "warm":  # the sibling last: the latest recording of an endpoint wins
                stores += (await record_library(task, pool) if task.version >= 2 else []) + await record_sibling(task, pool)
        else:
            if store is not None:
                row["n_cards_preloaded"] = len(store.all())
            store = RecallStore() if store is None else store
            if condition == "warm":
                if task.version >= 2:
                    store.add(await record_library(task, pool))
                store.add(await record_sibling(task, pool))  # last: its cards replace the library's for the same endpoint
                row["n_cards_preloaded"] = len(store.all())
        t0 = time.monotonic()  # the episode clock starts after the (offline) warm recording
        ep = await asyncio.to_thread(make_episode, task)
        hs, h = ep.handles, ep.handle
        sites = {k: v.base_url for k, v in hs.items()}
        s = await pool.new_session(h.login_cookies())
        if daemon:
            write = recorded if isinstance(recorded, str) else _store_name("ep", task)
            recall = await pool.recall_session(s, sites=sites, stores=stores, write_store=write)
            row["n_cards_preloaded"] = len(await recall.cards())
        if not daemon or recorded is not None:  # the daemon path keeps a Recorder only for chain.recorder_note
            rec = Recorder(sites).attach(s.context)
        start = h.base_url + task.start_path
        await s.page.goto(start)
        # Turn budget: warm gets the task's budget; cold (first visit, no recordings) gets 3x, enough to do the task
        # by browsing once while it is recorded; both chain steps get the cold budget, so the prompt does not tell
        # them apart. --max-turns N overrides all.
        mt = (getattr(task, "budget_turns", 30) * 3) if args.max_turns <= 0 else args.max_turns  # same budget with or without recordings (owner: no artificial cold/warm split)
        others = "".join(f" Also open in this task: {k} ({v.base_url})." for k, v in hs.items() if k != task.site)
        prompt = (f"Site: {task.site} ({h.base_url}). The browser is open at {start} and you are logged in.{others}\n"
                  f"Task: {task.intent}\nYou have at most {mt} turns.")
        env = TimedToolEnv(s, recall if daemon else store, sites)
        if use_pi:  # neutral user message (research/mcp-tool-design.md §5); the limit is in model steps
            prompt = (f"Site: {task.site} ({h.base_url}). The browser is open at {start}.{others}\nTask: {task.intent}\n"
                      f"Limit: {mt} steps. A step is one reply from you; a reply may contain several tool calls.")
            keep = getattr(args, "pi_keep_dir", None)
            r = await asyncio.wait_for(
                pi_agent.run_pi_episode(env, prompt, base_url=args.base_url, model=args.model,
                                        temperature=args.temperature, seed=getattr(args, 'sample_seed', args.seed),
                                        max_turns=mt, max_tokens=getattr(args, 'max_tokens', None),
                                        api_key_env=getattr(args, "api_key_env", None) or "OPENAI_API_KEY",
                                        screenshots=bool(getattr(args, "pi_screenshots", False)),
                                        keep_dir=os.path.join(keep, f"{condition}_{task.task_id.replace(':', '_')}") if keep else None,
                                        extra_body=getattr(args, "extra_body", None) or None, timeout_s=args.episode_timeout),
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
        if recorded is None:  # recording is always on; no task slots, as in real use
            if daemon:
                await recall.record(note=task.intent)
            else:
                store.add(await rec.build_cards(note=task.intent))
        g = await _maybe(grade(task, hs, r["answer"], finished))
        row["success"], row["grade_detail"] = bool(g.success), g.detail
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
           "by_condition": {}}
    for (cond, site), by_seed in sorted(groups.items()):
        per_seed = [_agg(v) for _, v in sorted(by_seed.items())]
        stats = {"n": sum(p["n"] for p in per_seed), "n_errors": sum(p["n_errors"] for p in per_seed),
                 "ends": dict(Counter(r.get("end") or episode_end(r) for v in by_seed.values() for r in v))}
        for m in METRICS:
            vals = [p[m] for p in per_seed if p[m] is not None]
            stats[m] = {"mean": round(statistics.fmean(vals), 4) if vals else None,
                        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0}
        res["by_condition"].setdefault(cond, {})[site] = stats
    warm = res["by_condition"].get("warm", {}).get("all")
    if warm:  # the speed-first headline: warm only, never blended with cold
        res["headline"] = {"condition": "warm", "success_rate": warm["success_rate"], "fast_success_rate": warm["fast_success_rate"]}
    if any(r.get("chain_id") for r in rows):  # two-step chores: per-step rows are under by_condition chain1 / chain2
        from .chain import chain_summary
        res["chain"] = chain_summary(rows)
    return res


def print_summary(s: dict):
    print(f"models={s['models']} seeds={s['seeds']} episodes={s['n_episodes']}")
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
    if getattr(args, "harness", "python") == "pi" and getattr(args, "pi_screenshots", None) is None:
        from .harness import pi_agent  # default: offer the screenshot tool when the server takes images
        args.pi_screenshots = await pi_agent.server_takes_images(args.base_url, args.model,
                                                                getattr(args, "api_key_env", None) or "OPENAI_API_KEY")
        print(f"pi screenshot tool: {'on' if args.pi_screenshots else 'off (the server takes no images)'}", flush=True)
    version = getattr(args, "version", None)
    version = (2 if chain_mode else 1) if version is None else version
    if chain_mode and version != 2:
        raise SystemExit("--mode chain runs RecallBench v2 templates only (--version 2)")
    tasks, shortfalls = generate_with_shortfalls(args.split, args.seed, args.n_per_template,
                                                 version=None if version < 0 else version)
    if shortfalls:
        print(f"warning: fewer than {args.n_per_template} distinct instances at seed {args.seed}: {shortfalls}", flush=True)
    if getattr(args, "templates", ""):
        keep = tuple(p for p in args.templates.split(",") if p)
        tasks = [t for t in tasks if t.template_id.startswith(keep) or any(f".{p}" in t.template_id for p in keep)]
    if chain_mode:
        tasks = chain.chain_tasks(tasks)  # step 2 of every chain is a feasible instance
    if args.limit:
        tasks = tasks[: args.limit]
    conds = ["cold", "warm"] if args.condition == "both" else [args.condition]
    out = Path(args.out or f"runs/eval_{args.model.replace('/', '_')}_{args.split}_s{args.seed}" + ("_chain" if chain_mode else ""))
    out.mkdir(parents=True, exist_ok=True)
    kept = chain.complete_rows(out / "results.jsonl") if chain_mode and getattr(args, "resume", False) else []
    if kept:  # resume: keep the complete chains, rerun the rest (a half-done chain restarts at step 1)
        done = {chain.chain_key(r) for r in kept}
        tasks = [t for t in tasks if chain.chain_key(t) not in done]
        tmp = out / "results.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in kept))
        os.replace(tmp, out / "results.jsonl")
        print(f"resume: kept {len(done)} complete chains, {len(tasks)} to run", flush=True)
    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env) or "EMPTY", timeout=120, max_retries=1)
    pool = await BrowserPool().start()
    sem = asyncio.Semaphore(args.concurrency)
    rows: list[dict] = list(kept)
    fh = open(out / "results.jsonl", "a" if kept else "w")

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
            await asyncio.gather(*(one(t, c) for t in tasks for c in conds))
    finally:
        fh.close()
        await pool.stop()
        if getattr(args, "harness", "python") == "pi":
            from .harness import pi_agent
            await pi_agent.stop_episode_server()
    summary = summarize(rows)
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
    p.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://host:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--condition", default="both", choices=["cold", "warm", "both"])
    p.add_argument("--mode", default="single", choices=["single", "chain"],
                   help="single: each task once per --condition; chain: two-step chores (chain.py; v2; --condition unused)")
    p.add_argument("--resume", action="store_true", help="chain mode: keep the complete chains already in results.jsonl")
    p.add_argument("--n-per-template", type=int, default=5, help="task instances per template (fresh items per seed)")
    p.add_argument("--limit", type=int, default=0, help="only the first N tasks")
    p.add_argument("--templates", default="", help="comma-separated template id prefixes or parts (e.g. chore,wca)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out", help="output directory (default runs/eval_<model>_<split>_s<seed>)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-turns", type=int, default=0, help="0 = each task's own turn budget (task.budget_turns)")
    p.add_argument("--version", type=int, default=None, help="RecallBench task version: 0, 1, or -1 for all "
                   "(default 1; chain mode: 2)")
    p.add_argument("--episode-timeout", type=float, default=600, help="seconds per episode before it is scored as failed")
    p.add_argument("--harness", default="python", choices=["python", "pi"],
                   help="agent loop: python (harness/agent.py) or pi (harness/pi_agent.py: pi + our MCP tools)")
    p.add_argument("--pi-keep-dir", default=None, help="pi harness: keep each episode's pi dir (agent config, stderr, "
                   "provider requests) under this folder")
    p.add_argument("--pi-screenshots", action=argparse.BooleanOptionalAction, default=None,
                   help="pi harness: offer the on-demand browser_take_screenshot tool (1280x800 PNG; only the newest "
                   "image stays in context). Default: on when the server takes images (SGLang --enable-multimodal), "
                   "checked once at start")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key (vLLM: any value)")
    asyncio.run(run(p.parse_args(argv)))


if __name__ == "__main__":
    main()
