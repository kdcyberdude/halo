"""Two-step chores (eval --mode chain): the project's claim measured end to end.

A chain is two instances of one v2 template, run back to back by the same agent:
  step 1: the task's sibling (always feasible, sampled and run on another seed's fresh DB: tasks.generate.sibling_seed),
          with an EMPTY recall store; the agent browses, and the harness recorder turns the agent's own traffic into
          cards, as real recording would;
  step 2: the task itself on its own fresh DB, with a store that holds exactly the cards recorded in step 1.
Each step is graded by its own grader (its own params). Both steps get the same prompt form and turn budget (the cold
budget), so only the store tells them apart. Card notes carry what a browser recorder sees (page titles, labels of
clicked elements), never the task text: a recorder does not know the user's task.

Step 2 is always a feasible instance: an infeasible generated task is replaced by a feasible one of the same template
and seed (chain_tasks). Retrieve templates need nothing extra: the sibling asks about other entities (its canonical
goal, slot values and answer differ) on another DB.
"""
from __future__ import annotations

import html
import json
import re
import statistics
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from .harness.recorder import RecallStore

RATIO_METRICS = {"tool_calls": "n_tool_calls", "turns": "n_turns", "total_tokens": None, "prompt_tokens": "prompt_tokens",
                 "completion_tokens": "completion_tokens", "reasoning_tokens": "reasoning_tokens",
                 "wall_time_s": "wall_time_s", "model_time_s": "model_time_s", "tool_time_s": "tool_time_s"}
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
NOTE_CHARS = 400


def recorder_note(rec, trajectory: list[dict]) -> str:
    """What a browser recorder saw of a session, for its cards' note: the titles of the pages loaded and the labels of
    the elements clicked (resolved from the snapshot that showed the clicked ref), in order, without repeats."""
    titles = [html.unescape(m.group(1)).strip() for p in rec.pages if (m := _TITLE.search(p or ""))]
    clicks, outputs = [], []
    for m in trajectory:
        if m.get("role") == "tool":
            outputs.append(m.get("content") or "")
            continue
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            if (f.get("name") or "").rsplit("__", 1)[-1] != "browser_click":  # pi: mcp__browser__browser_click
                continue
            try:
                ref = json.loads(f.get("arguments") or "{}").get("ref")
            except (json.JSONDecodeError, AttributeError):
                continue
            for out in reversed(outputs):
                line = re.search(rf"^\[{re.escape(str(ref))}\] (.*)$", out, re.M)
                if line:
                    label = re.search(r'"([^"]+)"', line.group(1))
                    clicks.append((label.group(1) if label else line.group(1)[:40]).strip())
                    break
    parts = []
    for name, xs in (("pages", titles), ("clicked", clicks)):
        xs = [x for x in dict.fromkeys(xs) if x]
        if xs:
            parts.append(f"{name}: " + " | ".join(xs))
    return "; ".join(parts)[:NOTE_CHARS]


def chain_tasks(tasks: list) -> list:
    """The step-2 tasks of the chains: the generated v2 tasks, each infeasible one replaced by a feasible instance of
    the same template and seed (task id ...:{i}f) whose goal no other instance of the run has; its sibling (step 1) is
    sampled for it as usual."""
    from .tasks import TEMPLATES
    from .tasks.generate import _sample, _sibling_params, canonical_goal, intent_fields

    goals = defaultdict(set)
    for t in tasks:
        goals[t.template_id].add(canonical_goal(t.params, intent_fields(TEMPLATES[t.template_id])))
    out = []
    for t in tasks:
        if t.version < 2:
            raise ValueError(f"chain mode needs v2 tasks, got {t.task_id} (version {t.version})")
        if t.params["_g"]["feasible"]:
            out.append(t)
            continue
        tt, i = TEMPLATES[t.template_id], int(t.task_id.split(":")[2])
        for k in range(20):
            p = _sample(tt, t.seed, f"{i}:chain:{k}", tt.sample_sibling)
            g = canonical_goal(p, intent_fields(tt))
            if g not in goals[t.template_id]:
                break
        else:
            continue  # no other feasible goal at this seed (has not happened); the template gets one chain fewer
        goals[t.template_id].add(g)
        out.append(replace(t, task_id=f"{tt.id}:{t.seed}:{i}f", params=p, intent=tt.intent.format(**p),
                           sibling_params=_sibling_params(tt, t.seed, i, p)))
    return out


def used_recall(row: dict) -> bool:
    """At least one recall_replay passed its success check."""
    return (row.get("n_replays") or 0) - (row.get("n_replay_failures") or 0) > 0


async def run_chain(task, pool, client, args) -> list[dict]:
    """Run one chain (step 1 = sibling(task) with an empty store, step 2 = task with step 1's recordings); two rows."""
    from . import eval as ev
    from .tasks import sibling

    first = sibling(task)
    if pool.recall_backend == "browser_recall":  # step 1 writes the daemon card store chain:N:<id>, step 2 reads it
        name = ev._store_name("chain", task)
        r1 = await ev.run_task(first, "chain1", pool, client, args, store=[], recorded=name)
        r2 = await ev.run_task(task, "chain2", pool, client, args, store=[name])
        r1.setdefault("n_cards_recorded", 0)
    else:
        cards = []
        r1 = await ev.run_task(first, "chain1", pool, client, args, store=RecallStore(), recorded=cards)
        store = RecallStore()
        store.add(cards)
        r2 = await ev.run_task(task, "chain2", pool, client, args, store=store, recorded=[])
        r1["n_cards_recorded"] = len(store.all())
    for step, r in ((1, r1), (2, r2)):  # seed = the chain's (eval) seed; data_seed = the DB the step ran on
        r.update(chain_id=task.task_id, step=step, data_seed=r["seed"], seed=task.seed, used_recall=used_recall(r))
    return [r1, r2]


# ------------------------------------------------------------------------------------------------ summary
def _v(r: dict, key) -> float:
    return float(r.get("prompt_tokens") or 0) + float(r.get("completion_tokens") or 0) if key is None else float(r.get(key) or 0)


def pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    """(step-1 row, step-2 row) of every complete chain in rows."""
    by = defaultdict(dict)
    for r in rows:
        if r.get("chain_id"):
            by[(r["chain_id"], r.get("model"), r.get("bench_rev", ""))][r["step"]] = r
    return [(c[1], c[2]) for _, c in sorted(by.items(), key=lambda kv: str(kv[0])) if 1 in c and 2 in c]


def _mean(xs) -> float | None:
    xs = list(xs)
    return round(statistics.fmean(xs), 4) if xs else None


def chain_stats(ps: list[tuple[dict, dict]]) -> dict:
    """Success of each step over all chains; step means and step-2/step-1 ratios over the chains where both steps
    succeeded: ratio = mean(step 2) / mean(step 1), median_ratio = median of the per-chain ratios."""
    both = [(a, b) for a, b in ps if a["success"] and b["success"]]
    out = {"n_chains": len(ps), "step1_success_rate": _mean(a["success"] for a, _ in ps),
           "step2_success_rate": _mean(b["success"] for _, b in ps), "n_both_success": len(both),
           "n_error_chains": sum(any(r.get("end") == "error" for r in p) for p in ps),
           "step2_used_recall_rate": _mean(used_recall(b) for _, b in ps),
           "step2_fast_success_rate": _mean(bool(b.get("fast_success")) for _, b in ps),
           "step1": {}, "step2": {}, "ratio": {}, "median_ratio": {}}
    for m, key in RATIO_METRICS.items():
        m1, m2 = _mean(_v(a, key) for a, _ in both), _mean(_v(b, key) for _, b in both)
        out["step1"][m], out["step2"][m] = m1, m2
        out["ratio"][m] = round(m2 / m1, 4) if m1 else None
        per = [_v(b, key) / _v(a, key) for a, b in both if _v(a, key)]
        out["median_ratio"][m] = round(statistics.median(per), 4) if per else None
    return out


def chain_summary(rows: list[dict]) -> dict:
    """The chain headline (all chains, then by site) and whether recall helped: the same stats for the chains whose
    step 2 used recall (a replay passed its check) and for those whose step 2 did not."""
    ps = pairs(rows)
    used = [p for p in ps if used_recall(p[1])]
    res = {"headline": chain_stats(ps),
           "by_recall_use": {"used": chain_stats(used), "not_used": chain_stats([p for p in ps if not used_recall(p[1])])},
           "by_site": {}}
    for site in sorted({b["site"] for _, b in ps}):
        res["by_site"][site] = chain_stats([p for p in ps if p[1]["site"] == site])
    return res


def print_chain_summary(cs: dict) -> None:
    h = cs["headline"]
    print(f"chains={h['n_chains']} step1_success={h['step1_success_rate']} step2_success={h['step2_success_rate']} "
          f"both={h['n_both_success']} step2_used_recall={h['step2_used_recall_rate']} errors={h['n_error_chains']}")
    for m in ("tool_calls", "turns", "total_tokens", "reasoning_tokens", "wall_time_s", "model_time_s", "tool_time_s"):
        print(f"  {m:17} step1={h['step1'][m]} step2={h['step2'][m]} ratio={h['ratio'][m]} median_ratio={h['median_ratio'][m]}")
    for k, st in cs["by_recall_use"].items():
        print(f"  step 2 recall {k:8}: chains={st['n_chains']} step2_success={st['step2_success_rate']} "
              f"ratio tool_calls={st['ratio']['tool_calls']} tokens={st['ratio']['total_tokens']} time={st['ratio']['wall_time_s']}")


# ------------------------------------------------------------------------------------------------ resume
def complete_rows(path: Path) -> list[dict]:
    """Rows of the chains in `path` that are complete (both steps) and not cut short by a model/API error; a resumed
    run keeps these and reruns every other chain from step 1 (step 2 needs step 1's recordings)."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in open(path) if line.strip()]
    ok = [(a, b) for a, b in pairs(rows)
          if not any((r.get("error") or "").startswith("model call failed") for r in (a, b))]
    return [r for p in ok for r in p]


def chain_key(row_or_task) -> tuple:
    from .tasks import bench_rev

    if isinstance(row_or_task, dict):
        return row_or_task["chain_id"], row_or_task.get("bench_rev", "")
    return row_or_task.task_id, bench_rev(row_or_task.version)
