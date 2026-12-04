"""Raw teacher episodes -> offline-GRPO groups {"prompt", "completions", "rewards", "tools"} (data/grpo/train.jsonl).

  uv run python -m recall_agent.datagen.build_grpo data/raw/*.jsonl

A group is all samples of one (task_id, condition, bench_rev, harness_rev): same task, same seeded site DB, same warm
recall store, same system prompt and harness, so the episodes differ only by the policy's sampling. Cold and warm are
separate groups (different environments), and so are rollouts of different benchmark revisions of a task
(tasks.BENCH_REV) or of different harness revisions (eval.harness_rev); "" for rows written before either existed.
prompt = [system, user]; a completion = the cleaned (dict args, no provider reasoning, text-done repaired; nudges
kept, since not calling tools is behaviour to penalise) and harness-compacted continuation. Each episode has its own
random site port; the group's completions are rewritten to the first episode's port so they share one prompt.

Reward (success dominates; the penalty is capped below the success gap):
  R = success + FAST*fast_success - min(CAP, A_TURN*assistant_turns + B*completion_tokens/1000 + C*tool_errors)
  FAST (default 0, --fast) rewards a warm episode solved within par turns (the eval's fast_success: the template's
    ideal warm plan + 1 for v2, budget // 2 + 1 for v0/v1), so finishing fast is worth a step change, not just a few
    cents per turn. Cold episodes never get it (the eval's headline is warm only).
  A_TURN=0.03 per assistant turn (model call). Speed is the number of sequential turns, so the penalty is per turn,
    not per tool call: five replays batched in one turn cost the same as one.
  B=0.02 per 1k generated tokens: the completion tokens the server reported for the episode's model calls (the row's
    completion_tokens: reasoning + text + tool calls of every call, before compaction drops old reasoning); rows
    without it fall back to Inkling tokens of the uncompacted trajectory's assistant messages. Tool outputs are
    context the policy did not write.
  C=0.05 per tool output starting "error:" (an unknown card id, a bad ref, a missing required param).
  CAP=0.4. E.g. a 3-turn replay success ~0.90, a 10-turn browser success ~0.68, a failure <= 0.
  All four are CLI flags (--a-turn, --b, --c, --cap).
  A failure scores FAIL (default 0.0) flat, with no speed term (--fail-speed restores the old behaviour, used for the
    v2-r1 and v2-r2 builds): otherwise in all-fail groups the fastest wrong `done` ranks first and RL rewards committing
    early to a wrong answer (ops/audit/behaviour.md). All-fail groups then have no spread and are dropped.
pi rows (eval --harness pi) are taken from what the model saw (row["model_calls"], datagen.pi_segments), not from the
trajectory: the completion is the episode's first compaction segment, every request as sent (reasoning, nudges, text
unchanged; only tool-call arguments become dicts), with pi's tool schemas as sent. A later segment starts from pi's
compaction summary, a prompt no other sample shares, so it cannot form a group (a singleton gets advantage 0): a
compacted episode contributes its first segment with the episode's reward (turns, tokens and tool errors counted over
the whole episode); stats.json reports the share of model calls covered (pi_model_calls). Rows without the record, with
an image in that segment (offline GRPO is text-only) or whose first request is not [system, user] are dropped.
Groups with < 2 usable completions or a reward spread (max-min) under --min-spread are dropped. Completions whose
compacted prompt+completion exceeds --max-tokens are dropped; the default (32k) keeps long cold episodes, and
stats.json reports the token distribution (and how many episodes each smaller limit would drop).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from types import SimpleNamespace
from collections import Counter, defaultdict
from pathlib import Path

from ..harness.tools import TOOLS
from . import (DATA_DIR, assert_train, clean_trajectory, compact_like_harness, n_tokens, pi_segments, read_jsonl, tokenizer,
               write_jsonl)

A_TURN, B, C, CAP, FAST = 0.03, 0.02, 0.05, 0.4, 0.0
MAX_TOKENS = 32768
_PORT = re.compile(r"127\.0\.0\.1:\d+")
_PI_CWD = re.compile(r"/[^\s\"<>]*pi_ep_\w+/work")  # pi rows: the episode's working folder, named in pi's system prompt


def reward(success: bool, n_turns: int, completion_tokens: int, n_tool_errors: int, *, a_turn: float = A_TURN,
           b: float = B, c: float = C, cap: float = CAP, fast: float = FAST, par: int | None = None,
           fail: float | None = None) -> float:
    if not success and fail is not None:
        return fail
    bonus = fast if (fast and success and par is not None and n_turns <= par) else 0.0
    return round(float(success) + bonus - min(cap, a_turn * n_turns + b * completion_tokens / 1000 + c * n_tool_errors), 4)


def generated_tokens(comp: list[dict]) -> int:
    """Inkling tokens the policy generated in this completion: assistant reasoning (reasoning_content, or vLLM's
    `reasoning`; the chat template renders it back), text, and tool-call names and arguments. Count it on messages as
    generated, before compaction (which drops old reasoning)."""
    tok, n = tokenizer(), 0
    for m in comp:
        if m["role"] == "assistant":
            calls = [{"name": tc["function"]["name"], "arguments": _args(tc["function"]["arguments"])} for tc in m.get("tool_calls") or []]
            reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
            n += len(tok.encode(reasoning + (m.get("content") or "") + (json.dumps(calls, ensure_ascii=False) if calls else ""),
                                add_special_tokens=False))
    return n


def _args(a):
    try:
        return json.loads(a) if isinstance(a, str) else a
    except json.JSONDecodeError:
        return a


def episode_generated_tokens(row: dict) -> int:
    """Tokens the policy generated in the episode: the server-reported completion tokens summed over its model calls
    (reasoning included, nothing compacted away), else generated_tokens of the raw trajectory."""
    return row.get("completion_tokens") or generated_tokens(row["trajectory"])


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
          a_turn: float = A_TURN, b: float = B, c: float = C, cap: float = CAP, fast: float = FAST,
          fail: float | None = 0.0) -> dict:
    from ..eval import par_turns
    from ..tasks import TEMPLATES
    rows = read_jsonl(paths)
    groups, why = defaultdict(list), Counter()
    for r in rows:
        assert_train(r["template_id"], r["split"])
        if (r.get("error") or "").startswith("model call failed"):
            why["api_error"] += 1  # not the policy's fault: no reward signal
            continue
        groups[r["task_id"], r["condition"], r.get("bench_rev", ""), r.get("harness_rev", "")].append(r)
    out, sizes, rewards_all, kept = [], [], [], Counter()
    seq_tok, gen_tok = defaultdict(list), defaultdict(list)  # per condition, before the --max-tokens filter
    pi_calls = Counter()
    for (task_id, cond, _rev, _hrev), eps in sorted(groups.items()):
        host, prompt, comps, rews, tools, cwd = None, None, [], [], None, None
        for r in eps:
            pi = (r.get("harness") or {}).get("loop") == "pi"
            if pi:
                segs = pi_segments(r)
                if segs is None:
                    why["pi_no_model_calls"] += 1
                    continue
                if segs[0]["images"]:
                    why["pi_images"] += 1
                    continue
                if len(segs[0]["prompt"]) != 2:
                    why["bad_trajectory"] += 1
                    continue
                msgs = segs[0]["prompt"] + segs[0]["completion"]
            else:
                msgs = clean_trajectory(r["trajectory"], repair=False)
            if msgs is None or len(msgs) < 3:
                why["bad_trajectory"] += 1
                continue
            m = _PORT.search(msgs[1]["content"])
            host = host or (m.group(0) if m else "127.0.0.1:8000")
            if pi:
                # the working folder in pi's system prompt (a temp dir) is rewritten to the group's first, as the port is
                mc = _PI_CWD.search(msgs[0]["content"])
                cwd = cwd or (mc.group(0) if mc else None)
                msgs = json.loads(_PI_CWD.sub(cwd, json.dumps(_rehost(msgs, host)))) if cwd else _rehost(msgs, host)
                tools = tools or r.get("tools") or TOOLS
            else:
                msgs = compact_like_harness(_rehost(msgs, host))
                tools = tools or TOOLS
            comp = msgs[2:]
            ntok = n_tokens(msgs, tools)
            gtok = episode_generated_tokens(r)
            seq_tok[cond].append(ntok)
            gen_tok[cond].append(gtok)
            if ntok > max_tokens:
                why["over_max_tokens"] += 1
                continue
            prompt = prompt or msgs[:2]
            whole = r["trajectory"] if pi else comp  # pi: the episode's cost, also when only its first segment is trained
            turns = sum(1 for x in whole if x["role"] == "assistant")
            errs = sum(1 for x in whole if x["role"] == "tool" and str(x["content"]).startswith("error:"))
            if pi:
                pi_calls["in_rows"] += len(segs[0]["calls"])
                pi_calls["total"] += sum(len(sg["calls"]) for sg in segs)
                pi_calls["episodes_compacted"] += len(segs) > 1
            comps.append(comp)
            par = par_turns(SimpleNamespace(template_id=r["template_id"], budget_turns=TEMPLATES[r["template_id"]].budget_turns)) \
                if cond == "warm" else None  # the eval's current par, not the one stored in old rows; no fast bonus cold
            rews.append(reward(r["success"], turns, gtok, errs, a_turn=a_turn, b=b, c=c, cap=cap, fast=fast, par=par, fail=fail))
        if len(comps) < min_group:
            why["group_too_small"] += 1
            continue
        if max(rews) - min(rews) < min_spread:  # near-ties would get large normalized advantages from noise
            why["reward_spread_too_small"] += 1
            continue
        out.append({"prompt": prompt, "completions": comps, "rewards": rews, "tools": tools or TOOLS})
        kept[cond] += 1
        sizes.append(len(comps))
        rewards_all += rews
    write_jsonl(out_dir / "train.jsonl", out)
    stats = {"raw_episodes": len(rows), "candidate_groups": len(groups), "groups": len(out),
             "groups_by_condition": {k: f"{kept[k]}/{n}" for k, n in sorted(Counter(k[1] for k in groups).items())},
             "bench_revs": dict(Counter(k[2] for k in groups)), "harness_revs": dict(Counter(k[3] for k in groups)),
             "completions": sum(sizes), "group_sizes": dict(Counter(sizes)), "dropped": dict(why),
             "reward_mean": round(statistics.fmean(rewards_all), 4) if rewards_all else None,
             "max_tokens": max_tokens,
             "seq_tokens": {k: _dist(v) for k, v in sorted(seq_tok.items())},  # compacted prompt+completion
             "generated_tokens": {k: _dist(v) for k, v in sorted(gen_tok.items())},
             "failure_reward": "success-style penalties" if fail is None else fail,
             "pi_model_calls": dict(pi_calls),  # pi rows: model calls trained (first segment) / all, before group filters
             "formula": f"R = success + {fast}*warm_fast_success - min({cap}, {a_turn}*assistant_turns + {b}*generated_tokens/1k + {c}*tool_errors)"}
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
    p.add_argument("--fail", type=float, default=0.0, help="flat reward of a failed episode (no speed term)")
    p.add_argument("--fail-speed", action="store_true", help="old behaviour: failures also get the speed penalties")
    p.add_argument("--fast", type=float, default=FAST, help="bonus for a warm success within par turns (the eval's fast_success)")
    a = p.parse_args(argv)
    print(json.dumps(build(a.raw, Path(a.out), a.max_tokens, a.min_group, a.min_spread,
                           a_turn=a.a_turn, b=a.b, c=a.c, cap=a.cap, fast=a.fast,
                           fail=None if a.fail_speed else a.fail), indent=2))


if __name__ == "__main__":
    main()
