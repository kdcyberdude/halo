"""Raw teacher episodes -> offline-GRPO groups {"prompt", "completions", "rewards", "tools"} (data/grpo/train.jsonl).

  uv run python -m recall_agent.datagen.build_grpo data/raw/*.jsonl

A group is all samples of one (task_id, condition): same task, same seeded site DB, same warm recall store, so the
episodes differ only by the policy's sampling. Cold and warm are separate groups (different environments).
prompt = [system, user]; a completion = the cleaned (dict args, no provider reasoning, text-done repaired; nudges
kept, since not calling tools is behaviour to penalise) and harness-compacted continuation. Each episode has its own
random site port; the group's completions are rewritten to the first episode's port so they share one prompt.

Reward (success dominates; the penalty is capped below the success gap):
  R = success + FAST*fast_success - min(CAP, A_TURN*assistant_turns + B*completion_tokens/1000 + C*tool_errors)
  FAST (default 0, --fast) rewards solving within par turns (budget // 2 + 1, the eval's fast_success), so finishing
    fast is worth a step change, not just a few cents per turn.
  A_TURN=0.03 per assistant turn (model call). Speed is the number of sequential turns, so the penalty is per turn,
    not per tool call: five replays batched in one turn cost the same as one.
  B=0.02 per 1k generated tokens: Inkling tokens of the completion's assistant messages (text + tool calls) only;
    tool outputs are context the policy did not write.
  C=0.05 per tool output starting "error:" (an unknown card id, a bad ref, a missing required param).
  CAP=0.4. E.g. a 3-turn replay success ~0.90, a 10-turn browser success ~0.68, a failure <= 0.
  All four are CLI flags (--a-turn, --b, --c, --cap).
Groups with < 2 usable completions or a reward spread (max-min) under --min-spread are dropped. Completions whose
compacted prompt+completion exceeds --max-tokens are dropped; the default (32k) keeps long cold episodes, and
stats.json reports the token distribution (and how many episodes each smaller limit would drop).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from ..harness.tools import TOOLS
from . import DATA_DIR, assert_train, clean_trajectory, compact_like_harness, n_tokens, read_jsonl, tokenizer, write_jsonl

A_TURN, B, C, CAP, FAST = 0.03, 0.02, 0.05, 0.4, 0.0
MAX_TOKENS = 32768
_PORT = re.compile(r"127\.0\.0\.1:\d+")


def reward(success: bool, n_turns: int, completion_tokens: int, n_tool_errors: int, *, a_turn: float = A_TURN,
           b: float = B, c: float = C, cap: float = CAP, fast: float = FAST, par: int | None = None) -> float:
    bonus = fast if (fast and success and par is not None and n_turns <= par) else 0.0
    return round(float(success) + bonus - min(cap, a_turn * n_turns + b * completion_tokens / 1000 + c * n_tool_errors), 4)


def generated_tokens(comp: list[dict]) -> int:
    """Inkling tokens the policy generated in this completion: assistant text plus tool-call names and arguments."""
    tok, n = tokenizer(), 0
    for m in comp:
        if m["role"] == "assistant":
            calls = [{"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]} for tc in m.get("tool_calls") or []]
            n += len(tok.encode((m.get("content") or "") + (json.dumps(calls, ensure_ascii=False) if calls else ""),
                                add_special_tokens=False))
    return n


def _dist(xs: list[int]) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]
    return {"n": len(xs), "min": xs[0], "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": xs[-1],
            "over": {str(k): sum(x > k for x in xs) for k in (8000, 16000, 24000, 32768)}}


def _rehost(msgs: list[dict], host: str) -> list[dict]:
    return json.loads(_PORT.sub(host, json.dumps(msgs)))


def build(paths, out_dir: Path, max_tokens: int = MAX_TOKENS, min_group: int = 2, min_spread: float = 0.02, *,
          a_turn: float = A_TURN, b: float = B, c: float = C, cap: float = CAP, fast: float = FAST) -> dict:
    from ..tasks import TEMPLATES
    rows = read_jsonl(paths)
    groups, why = defaultdict(list), Counter()
    for r in rows:
        assert_train(r["template_id"], r["split"])
        if (r.get("error") or "").startswith("model call failed"):
            why["api_error"] += 1  # not the policy's fault: no reward signal
            continue
        groups[r["task_id"], r["condition"]].append(r)
    out, sizes, rewards_all, kept = [], [], [], Counter()
    seq_tok, gen_tok = defaultdict(list), defaultdict(list)  # per condition, before the --max-tokens filter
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
            gtok = generated_tokens(comp)
            seq_tok[cond].append(ntok)
            gen_tok[cond].append(gtok)
            if ntok > max_tokens:
                why["over_max_tokens"] += 1
                continue
            prompt = prompt or msgs[:2]
            turns = sum(1 for x in comp if x["role"] == "assistant")
            errs = sum(1 for x in comp if x["role"] == "tool" and str(x["content"]).startswith("error:"))
            comps.append(comp)
            par = r.get("par_turns") or TEMPLATES[r["template_id"]].budget_turns // 2 + 1
            rews.append(reward(r["success"], turns, gtok, errs, a_turn=a_turn, b=b, c=c, cap=cap, fast=fast, par=par))
        if len(comps) < min_group:
            why["group_too_small"] += 1
            continue
        if max(rews) - min(rews) < min_spread:  # near-ties would get large normalized advantages from noise
            why["reward_spread_too_small"] += 1
            continue
        out.append({"prompt": prompt, "completions": comps, "rewards": rews, "tools": TOOLS})
        kept[cond] += 1
        sizes.append(len(comps))
        rewards_all += rews
    write_jsonl(out_dir / "train.jsonl", out)
    stats = {"raw_episodes": len(rows), "candidate_groups": len(groups), "groups": len(out),
             "groups_by_condition": {k: f"{kept[k]}/{n}" for k, n in sorted(Counter(c for _, c in groups).items())},
             "completions": sum(sizes), "group_sizes": dict(Counter(sizes)), "dropped": dict(why),
             "reward_mean": round(statistics.fmean(rewards_all), 4) if rewards_all else None,
             "max_tokens": max_tokens,
             "seq_tokens": {k: _dist(v) for k, v in sorted(seq_tok.items())},  # compacted prompt+completion
             "generated_tokens": {k: _dist(v) for k, v in sorted(gen_tok.items())},
             "formula": f"R = success + {fast}*fast_success - min({cap}, {a_turn}*assistant_turns + {b}*generated_tokens/1k + {c}*tool_errors)"}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m recall_agent.datagen.build_grpo")
    p.add_argument("raw", nargs="+", help="raw episode JSONL files from collect (use --samples >= 2 there)")
    p.add_argument("--out", default=str(DATA_DIR / "grpo"))
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                   help="drop completions whose compacted prompt+completion is longer (see seq_tokens in stats.json)")
    p.add_argument("--min-group", type=int, default=2)
    p.add_argument("--min-spread", type=float, default=0.02, help="drop groups whose max-min reward is below this")
    p.add_argument("--a-turn", type=float, default=A_TURN, help="penalty per assistant turn")
    p.add_argument("--b", type=float, default=B, help="penalty per 1k generated tokens")
    p.add_argument("--c", type=float, default=C, help="penalty per tool error")
    p.add_argument("--cap", type=float, default=CAP, help="cap on the total penalty")
    p.add_argument("--fast", type=float, default=FAST, help="bonus for success within par turns (budget // 2 + 1)")
    a = p.parse_args(argv)
    print(json.dumps(build(a.raw, Path(a.out), a.max_tokens, a.min_group, a.min_spread,
                           a_turn=a.a_turn, b=a.b, c=a.c, cap=a.cap, fast=a.fast), indent=2))


if __name__ == "__main__":
    main()
