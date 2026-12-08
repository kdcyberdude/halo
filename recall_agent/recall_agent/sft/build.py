"""Expert episodes -> SFT rows.

  python -m recall_agent.sft.build RESULTS.jsonl... --out DIR [--tokenizer ID] [--max-tokens 18000]

Input: results.jsonl files of `recall_agent.sft.dev` runs (eval rows with model_calls). A row is kept only if the
episode was graded solved, had no error, nudge or compaction (one segment), each intermediate assistant turn is a
thought plus tool calls, and a plain reply ends the conversation within --max-tokens Inkling tokens. Duplicates (same task and
conversation) are dropped. Output: DIR/train.jsonl with {"messages", "tools", "reasoning_effort": "none"} (what the model saw, in order; tool-call
arguments as dicts; the thought in reasoning_content), DIR/meta.jsonl line-aligned (task, template, seed, condition,
turns, tokens, trained tokens, harness and bench revisions) and DIR/summary.json (counts per template and condition,
drop reasons, token statistics). Refuses evaluation seeds (1001-1003, 7400) and anything that is not a train template."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..datagen import pi_segments

EVAL_SEEDS = {1001, 1002, 1003, 7400}


def row_of(r: dict) -> tuple[dict | None, str]:
    if r.get("split") != "train":
        return None, "not_train_split"
    if int(r.get("seed", -1)) in EVAL_SEEDS:
        return None, "eval_seed"
    if not r.get("success"):
        return None, "not_solved"
    if r.get("error"):
        return None, "error"
    if r.get("compactions"):
        return None, "compaction"
    segs = pi_segments(r)
    if not segs or len(segs) != 1:
        return None, "not_one_segment"
    msgs = segs[0]["prompt"] + segs[0]["completion"]
    if [m["role"] for m in msgs[:2]] != ["system", "user"] or any(m["role"] == "user" for m in msgs[2:]):
        return None, "nudge_or_odd_start"
    for m in msgs[:-1]:
        if m["role"] == "assistant" and (not m.get("tool_calls") or not (m.get("reasoning_content") or "").strip()):
            return None, "turn_without_thought_or_call"
    last = msgs[-1]
    if last["role"] != "assistant" or last.get("tool_calls") or not (last.get("content") or "").strip():
        return None, "no_final_reply"
    if any(t.get("function", {}).get("name") == "done" for t in r.get("tools", [])):
        return None, "legacy_completion_tool"
    return {"messages": msgs, "tools": r["tools"], "reasoning_effort": "none"}, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--max-tokens", type=int, default=18000)
    ap.add_argument("--browser-first", action=argparse.BooleanOptionalAction, default=True,
                    help="Keep only verified browser-first experts from live-recall runs")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def ntok(msgs, tools):  # as Halo renders a row (reasoning_effort_field: reasoning_effort)
        ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True, reasoning_effort="none")
        return len(ids["input_ids"] if hasattr(ids, "keys") else ids)

    why, seen, out, metas = Counter(), set(), [], []
    for path in a.results:
        for line in open(path):
            r = json.loads(line)
            if a.browser_first and not (r.get("synthetic_browser_first") is True
                                         and (r.get("harness") or {}).get("live_recall") is True
                                         and (r.get("harness") or {}).get("no_done") is True
                                         and r.get("n_cards_preloaded") == 0
                                         and r.get("harness_rev")):
                why["not_verified_browser_first"] += 1
                continue
            if r.get("condition") != "task":
                why["not_single_task"] += 1
                continue
            row, bad = row_of(r)
            if row is None:
                why[bad] += 1
                continue
            key = (r["task_id"], r["condition"]) if a.browser_first else hashlib.sha256(
                json.dumps([r["task_id"], r["condition"], row["messages"][2:]], sort_keys=True).encode()).hexdigest()
            if key in seen:
                why["duplicate"] += 1
                continue
            n = ntok(row["messages"], row["tools"])
            if n > a.max_tokens:
                why["too_long"] += 1
                continue
            seen.add(key)
            trained = sum(ntok(row["messages"][:i + 1], row["tools"]) - ntok(row["messages"][:i], row["tools"])
                          for i, m in enumerate(row["messages"]) if m["role"] == "assistant")
            out.append(row)
            metas.append({"task_id": r["task_id"], "template_id": r["template_id"], "seed": r["seed"], "condition": r["condition"],
                          "turns": r["n_turns"], "tokens": n, "trained_tokens": trained, "replays": r.get("n_replays"),
                          "bench_rev": r.get("bench_rev"), "harness_rev": r.get("harness_rev"), "source": path})
    if a.browser_first and (not metas or len({m["harness_rev"] for m in metas}) != 1):
        raise SystemExit("Expected browser-first traces from one live-recall harness revision")
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(out)), key=lambda i: (metas[i]["template_id"], metas[i]["seed"], metas[i]["condition"]))
    (d / "train.jsonl").write_text("".join(json.dumps(out[i], ensure_ascii=False) + "\n" for i in order))
    (d / "meta.jsonl").write_text("".join(json.dumps(metas[i]) + "\n" for i in order))
    per = defaultdict(Counter)
    for m in metas:
        per[m["template_id"]][m["condition"]] += 1
    toks = sorted(m["tokens"] for m in metas)
    summary = {"rows": len(out), "templates": len(per), "dropped": dict(why),
               "per_template": {k: dict(v) for k, v in sorted(per.items())},
               "tokens": {"max": toks[-1], "median": toks[len(toks) // 2], "sum": sum(toks)} if toks else {},
               "trained_tokens": sum(m["trained_tokens"] for m in metas),
               "turns_mean": round(sum(m["turns"] for m in metas) / len(metas), 2) if metas else None}
    if a.browser_first:
        summary.update(live_recall=True, task_setup="single", harness_rev=metas[0]["harness_rev"])
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_template"}))


if __name__ == "__main__":
    main()
