"""Raw teacher episodes -> Inkling SFT rows {"messages": [...], "tools": [...]} (data/sft/train.jsonl).

  uv run python -m recall_agent.datagen.build_sft data/raw/*.jsonl

Filter: graded success, no harness error left after cleaning, ends with a done call, at most --max-redundant redundant
actions (an exact repeat of the previous call, or a browser_snapshot right after a browser action, which already
returned one), and at most `best + --slack` tool calls within its (template, condition). In warm mode, when some
episode of the template succeeded by replay, browser-only warm episodes are dropped.
Row: clean_trajectory (dict args, no provider reasoning, text-done repaired) then compact_like_harness (the context
the harness sends at the last turn; a no-op for episodes under 40k chars, so every turn matches inference). Rows over
--max-tokens Inkling tokens are dropped.
pi rows (eval --harness pi) give one row per compaction segment, exactly what the model saw (row["model_calls"],
datagen.pi_segments: the segment's first request + every later message of it, pi's tool schemas as sent; no
batch_replays or compaction of ours). pi episodes with a nudge or an image are dropped (an exact row cannot drop the
nudge turn; SFT is text-only). pi prompts are longer (about 2.6k tokens of system prompt and tools): use --max-tokens
around 17000 for them. Dedupe on (template, params, condition, action sequence); cap per
(template, condition); shuffle; write train.jsonl and a --review-n row sample.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from ..harness.tools import BROWSER_TOOLS, TOOLS
from . import NUDGE, DATA_DIR, assert_train, clean_trajectory, compact_like_harness, n_tokens, pi_segments, read_jsonl, write_jsonl

_PORT = re.compile(r"127\.0\.0\.1:\d+")


def batch_replays(messages: list[dict]) -> list[dict]:
    """Merge runs of consecutive single-call turns that replay the SAME card (independent targets) into one turn with
    several tool calls followed by their results, as the harness allows. Teaches batching within the turn budget;
    turns with text, other tools or a different card are left alone."""
    def single_replay(m):
        tc = m.get("tool_calls") or []
        return (m["role"] == "assistant" and len(tc) == 1 and tc[0]["function"]["name"] == "recall_replay"
                and not (m.get("content") or "").strip())

    def card(m):
        a = m["tool_calls"][0]["function"]["arguments"]
        return (a if isinstance(a, dict) else json.loads(a or "{}")).get("card_id")

    out, i = [], 0
    while i < len(messages):
        m = messages[i]
        if single_replay(m) and i + 1 < len(messages) and messages[i + 1]["role"] == "tool":
            group, results, j = [m], [messages[i + 1]], i + 2
            while (j + 1 < len(messages) and single_replay(messages[j]) and card(messages[j]) == card(m)
                   and messages[j + 1]["role"] == "tool"):
                group.append(messages[j]); results.append(messages[j + 1]); j += 2
            if len(group) > 1:
                out.append({**m, "tool_calls": [g["tool_calls"][0] for g in group]})
                out.extend(results)
                i = j
                continue
        out.append(m)
        i += 1
    return out


def calls(messages: list[dict]) -> list[tuple[str, str]]:
    return [(tc["function"]["name"].rsplit("__", 1)[-1], json.dumps(tc["function"]["arguments"], sort_keys=True))  # pi: mcp__<server>__<tool>
            for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []]


def n_redundant(messages: list[dict]) -> int:
    cs, n = calls(messages), 0
    for prev, cur in zip(cs, cs[1:]):
        n += cur == prev or (cur[0] == "browser_snapshot" and prev[0] in BROWSER_TOOLS)
    return n


def select(rows: list[dict], max_redundant: int, slack: int) -> tuple[list[tuple[dict, list]], Counter]:
    """(row, cleaned messages) for the efficient successes, plus drop reasons."""
    why, ok = Counter(), []
    for r in rows:
        assert_train(r["template_id"], r["split"])
        if not r["success"]:
            why["failed"] += 1
            continue
        msgs = clean_trajectory(r["trajectory"], repair=True)
        if msgs is None:
            why["no_done_or_bad_args"] += 1
        elif n_redundant(msgs) > max_redundant:
            why["redundant_actions"] += 1
        else:
            ok.append((r, msgs))
    best = defaultdict(lambda: 10**9)
    replay_ok = set()
    for r, m in ok:
        best[r["template_id"], r["condition"]] = min(best[r["template_id"], r["condition"]], len(calls(m)))
        if r["condition"] == "warm" and r["n_replays"] > 0:
            replay_ok.add(r["template_id"])
    keep = []
    for r, m in ok:
        if len(calls(m)) > best[r["template_id"], r["condition"]] + slack:
            why["inefficient"] += 1
        elif r["condition"] == "warm" and r["template_id"] in replay_ok and r["n_replays"] == 0:
            why["warm_no_replay"] += 1
        else:
            keep.append((r, m))
    return keep, why


def pct(xs: list[int]) -> dict:
    if not xs:
        return {"n": 0}
    xs = sorted(xs)
    p50, p90 = (xs[min(len(xs) - 1, int(q * len(xs)))] for q in (0.5, 0.9))
    return {"n": len(xs), "min": xs[0], "p50": p50, "p90": p90, "max": xs[-1], "mean": round(statistics.fmean(xs))}


def build(paths, out_dir, max_tokens=7000, max_redundant=1, slack=3, per_template=200, review_n=100, seed=0) -> dict:
    rows = read_jsonl(paths)
    keep, why = select(rows, max_redundant, slack)
    seen, by_group = set(), defaultdict(list)
    for r, m in keep:
        key = (r["template_id"], json.dumps(r.get("params") or r["task_id"], sort_keys=True), r["condition"],
               _PORT.sub("H", json.dumps(calls(m))))
        if key in seen:
            why["duplicate"] += 1
            continue
        seen.add(key)
        meta = {k: r.get(k) for k in ("task_id", "template_id", "condition", "teacher", "sample")}
        if (r.get("harness") or {}).get("loop") == "pi":
            segs = pi_segments(r)
            if segs is None:
                why["pi_no_model_calls"] += 1
            elif any(x["role"] == "user" and x["content"] == NUDGE for x in r["trajectory"]):
                why["pi_nudged"] += 1
            elif any(sg["images"] for sg in segs):
                why["pi_images"] += 1
            else:
                for i, sg in enumerate(segs):
                    msgs = sg["prompt"] + sg["completion"]
                    ntok = n_tokens(msgs, r["tools"])
                    if ntok > max_tokens:
                        why["over_max_tokens"] += 1
                        continue
                    by_group[r["template_id"], r["condition"]].append(
                        ({"messages": msgs, "tools": r["tools"]}, {**meta, "tokens": ntok, "segment": i}))
            continue
        msgs = compact_like_harness(batch_replays(m))
        ntok = n_tokens(msgs)
        if ntok > max_tokens:
            why["over_max_tokens"] += 1
            continue
        by_group[r["template_id"], r["condition"]].append(({"messages": msgs, "tools": TOOLS}, {**meta, "tokens": ntok}))
    rng = random.Random(seed)
    pairs = []
    for g in sorted(by_group):
        items = by_group[g]
        rng.shuffle(items)
        if len(items) > per_template:
            why["template_cap"] += len(items) - per_template
        pairs += items[:per_template]
    rng.shuffle(pairs)
    out, metas = [p[0] for p in pairs], [p[1] for p in pairs]
    write_jsonl(out_dir / "train.jsonl", out)
    write_jsonl(out_dir / "meta.jsonl", metas)  # line-aligned provenance (teacher, task, condition, tokens)
    write_jsonl(out_dir / "review_sample.jsonl", rng.sample(out, min(review_n, len(out))))

    def count(k):
        return dict(sorted(Counter(m[k] for m in metas).items()))

    stats = {"raw_episodes": len(rows), "rows": len(out), "dropped": dict(why), "by_condition": count("condition"),
             "by_teacher": count("teacher"), "templates": len(count("template_id")),
             "rows_per_template": count("template_id"), "tokens": pct([m["tokens"] for m in metas])}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m recall_agent.datagen.build_sft")
    p.add_argument("raw", nargs="+", help="raw episode JSONL files from collect")
    p.add_argument("--out", default=str(DATA_DIR / "sft"))
    p.add_argument("--max-tokens", type=int, default=7000)
    p.add_argument("--max-redundant", type=int, default=1)
    p.add_argument("--slack", type=int, default=3, help="allowed tool calls above the best success of the template")
    p.add_argument("--per-template", type=int, default=200, help="cap rows per (template, condition)")
    p.add_argument("--review-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    print(json.dumps(build(a.raw, Path(a.out), a.max_tokens, a.max_redundant, a.slack, a.per_template, a.review_n, a.seed), indent=2))


if __name__ == "__main__":
    main()
