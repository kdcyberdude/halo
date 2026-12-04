"""Compare harness-setting runs against the base run, paired by task (same tasks, same seed, temperature 0).
  cd recall_agent && uv run python ../runs/harness_sweep_table.py base late diff ...   (reads runs/modal_hs-<name>_train_s900)"""
import json
import statistics
import sys

from recall_agent.tasks import TEMPLATES


def load(name):
    rows = {}
    for l in open(f"../runs/modal_hs-{name}_train_s900/results.jsonl"):
        r = json.loads(l)
        par = TEMPLATES[r["template_id"]].budget_turns // 2 + 1
        r["fast"] = bool(r["success"]) and r["n_turns"] <= par
        r["tok"] = r["prompt_tokens"] + r["completion_tokens"]
        r["peak"] = max([0] + [len(str(m.get("content") or "")) for m in r["trajectory"]])
        rows[r["task_id"], r["condition"]] = r
    return rows


names = sys.argv[1:]
base = load(names[0])
print(f"{'setting':12} {'cond':4} {'n':>3} {'success':>8} {'fast':>6} {'turns':>6} {'time s':>7} {'tok k':>6} | vs base on the same tasks: "
      f"{'won':>4} {'lost':>5} {'d turns':>8} {'d tok k':>8} {'errors':>7}")
for n in names:
    rows = load(n)
    for c in ("cold", "warm"):
        v = [r for k, r in rows.items() if k[1] == c]
        pairs = [(base[k], r) for k, r in rows.items() if k[1] == c and k in base]
        won = sum(r["success"] and not b["success"] for b, r in pairs)
        lost = sum(b["success"] and not r["success"] for b, r in pairs)
        both = [(b, r) for b, r in pairs if b["n_turns"] and r["n_turns"]]
        dt = statistics.fmean(r["n_turns"] - b["n_turns"] for b, r in both) if both else 0
        dk = statistics.fmean(r["tok"] - b["tok"] for b, r in both) / 1e3 if both else 0
        errs = sum(1 for r in v if r["error"] and "max turns" not in r["error"])
        print(f"{n:12} {c:4} {len(v):>3} {100 * sum(r['success'] for r in v) / len(v):>7.0f}% "
              f"{100 * sum(r['fast'] for r in v) / len(v):>5.0f}% {statistics.fmean(r['n_turns'] for r in v):>6.1f} "
              f"{statistics.median(r['wall_time_s'] for r in v):>7.0f} {statistics.fmean(r['tok'] for r in v) / 1e3:>6.0f} | "
              f"{'':27}{won:>4} {lost:>5} {dt:>+8.1f} {dk:>+8.1f} {errs:>7}")
