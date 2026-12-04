"""Raw teacher episodes -> offline-GRPO groups {"prompt", "completions", "rewards", "tools"} (data/grpo/train.jsonl).

  uv run python -m recall_agent.datagen.build_grpo data/raw/*.jsonl

A group is all samples of one (task_id, condition): same task, same seeded site DB, same warm recall store, so the
episodes differ only by the policy's sampling. Cold and warm are separate groups (different environments).
prompt = [system, user]; a completion = the cleaned (dict args, no provider reasoning, text-done repaired; nudges
kept, since not calling tools is behaviour to penalise) and harness-compacted continuation. Each episode has its own
random site port; the group's completions are rewritten to the first episode's port so they share one prompt.

Reward (success dominates; the penalty is capped below the success gap):
  R = success - min(CAP, A*tool_calls + B*completion_tokens/1000 + C*tool_errors)
  A=0.02, B=0.02 (Inkling tokens of the compacted completion), C=0.05 (tool outputs starting "error:", e.g. an unknown
  card id or a bad ref), CAP=0.4. E.g. a 4-call replay success ~0.88, a 10-call browser success ~0.70, a failure <= 0.
Groups with < 2 usable completions or a reward spread (max-min) under --min-spread are dropped;
completions over --max-tokens are dropped.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from ..harness.tools import TOOLS
from . import DATA_DIR, assert_train, clean_trajectory, compact_like_harness, n_tokens, read_jsonl, write_jsonl

A, B, C, CAP = 0.02, 0.02, 0.05, 0.4
_PORT = re.compile(r"127\.0\.0\.1:\d+")


def reward(success: bool, n_calls: int, completion_tokens: int, n_tool_errors: int) -> float:
    return round(float(success) - min(CAP, A * n_calls + B * completion_tokens / 1000 + C * n_tool_errors), 4)


def _rehost(msgs: list[dict], host: str) -> list[dict]:
    return json.loads(_PORT.sub(host, json.dumps(msgs)))


def build(paths, out_dir: Path, max_tokens: int = 8000, min_group: int = 2, min_spread: float = 0.02) -> dict:
    rows = read_jsonl(paths)
    groups, why = defaultdict(list), Counter()
    for r in rows:
        assert_train(r["template_id"], r["split"])
        if (r.get("error") or "").startswith("model call failed"):
            why["api_error"] += 1  # not the policy's fault: no reward signal
            continue
        groups[r["task_id"], r["condition"]].append(r)
    out, sizes, rewards_all = [], [], []
    for (task_id, cond), eps in sorted(groups.items()):
        host, prompt, comps, rews = None, None, [], []
        for r in eps:
            msgs = clean_trajectory(r["trajectory"], repair=False)
            if msgs is None or len(msgs) < 3:
                why["bad_trajectory"] += 1
                continue
            m = _PORT.search(msgs[1]["content"])
            host = host or (m.group(0) if m else "127.0.0.1:8000")
            msgs = compact_like_harness(_rehost(msgs, host))
            comp = msgs[2:]
            ntok = n_tokens(msgs)
            if ntok > max_tokens:
                why["over_max_tokens"] += 1
                continue
            prompt = prompt or msgs[:2]
            ctok = ntok - n_tokens(msgs[:2])
            errs = sum(1 for x in comp if x["role"] == "tool" and str(x["content"]).startswith("error:"))
            comps.append(comp)
            rews.append(reward(r["success"], r["n_tool_calls"], ctok, errs))
        if len(comps) < min_group:
            why["group_too_small"] += 1
            continue
        if max(rews) - min(rews) < min_spread:  # near-ties would get large normalized advantages from noise
            why["reward_spread_too_small"] += 1
            continue
        out.append({"prompt": prompt, "completions": comps, "rewards": rews, "tools": TOOLS})
        sizes.append(len(comps))
        rewards_all += rews
    write_jsonl(out_dir / "train.jsonl", out)
    stats = {"raw_episodes": len(rows), "candidate_groups": len(groups), "groups": len(out),
             "completions": sum(sizes), "group_sizes": dict(Counter(sizes)), "dropped": dict(why),
             "reward_mean": round(statistics.fmean(rewards_all), 4) if rewards_all else None,
             "formula": f"R = success - min({CAP}, {A}*tool_calls + {B}*completion_tokens/1k + {C}*tool_errors)"}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m recall_agent.datagen.build_grpo")
    p.add_argument("raw", nargs="+", help="raw episode JSONL files from collect (use --samples >= 2 there)")
    p.add_argument("--out", default=str(DATA_DIR / "grpo"))
    p.add_argument("--max-tokens", type=int, default=8000, help="drop completions whose prompt+completion is longer")
    p.add_argument("--min-group", type=int, default=2)
    p.add_argument("--min-spread", type=float, default=0.02, help="drop groups whose max-min reward is below this")
    a = p.parse_args(argv)
    print(json.dumps(build(a.raw, Path(a.out), a.max_tokens, a.min_group, a.min_spread), indent=2))


if __name__ == "__main__":
    main()
