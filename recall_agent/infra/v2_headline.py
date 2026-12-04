"""Headline numbers per result dir: success, fast success (within par = budget // 2 + 1 turns), turns, time, tokens.
Works on rows written before `fast_success` existed (par from the template's budget). --regrade re-scores retrieve
rows of forge.wa298 with the answer rule fixed on 2026-12-04 (own username in an aside is ignored).
  cd recall_agent && uv run python ../runs/v2_headline.py DIR [DIR ...]"""
import json
import statistics
import sys

from recall_agent.tasks import TEMPLATES

dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
print(f"{'run':38} {'cond':4} {'n':>3} {'success':>8} {'fast':>6} {'turns':>6} {'time s':>7} {'tok k':>6}")
for d in dirs:
    rows = [json.loads(l) for l in open(f"{d}/results.jsonl") if l.strip()]
    for r in rows:
        if "--regrade" in sys.argv and r["template_id"] == "forge.wa298.members_of_my_repo" and not r["success"]:
            exp = eval(r["grade_detail"].split("expected=")[1].split(" answer=")[0])
            ans = str(r.get("answer") or "")
            r["success"] = all(e in ans for e in exp) and "collateral=[]" in r["grade_detail"]
        r["par"] = TEMPLATES[r["template_id"]].budget_turns // 2 + 1
        r["fast"] = r["success"] and r["n_turns"] <= r["par"]
    for c in ("cold", "warm"):
        v = [r for r in rows if r["condition"] == c]
        if v:
            print(f"{d.rstrip('/').split('/')[-1]:38} {c:4} {len(v):>3} {100 * sum(r['success'] for r in v) / len(v):>7.0f}% "
                  f"{100 * sum(r['fast'] for r in v) / len(v):>5.0f}% {statistics.fmean(r['n_turns'] for r in v):>6.1f} "
                  f"{statistics.median(r['wall_time_s'] for r in v):>7.0f} "
                  f"{statistics.fmean(r['prompt_tokens'] + r['completion_tokens'] for r in v) / 1e3:>6.0f}")
