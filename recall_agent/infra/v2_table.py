"""Per-template table for one or more eval result dirs: success, turns, time and tokens by condition.
  python3 runs/v2_table.py runs/v2cal_deepseek_train_s900 [more dirs]"""
import collections
import json
import sys

for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"{d}/results.jsonl") if l.strip()]
    print(f"== {d}: {len(rows)} episodes")
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[r["template_id"]][r["condition"]].append(r)
        by["ALL"][r["condition"]].append(r)
    m = lambda v, k: sum(x.get(k) or 0 for x in v) / len(v)
    for t, c in sorted(by.items()):
        print(f"  {t:44}" + " | ".join(
            f"{k} {sum(x['success'] for x in v)}/{len(v)} turns {m(v, 'n_turns'):4.1f} calls {m(v, 'n_tool_calls'):4.1f} "
            f"{m(v, 'wall_time_s'):4.0f}s {(m(v, 'prompt_tokens') + m(v, 'completion_tokens')) / 1e3:4.0f}k" for k, v in sorted(c.items())))
    fails = collections.Counter((r["condition"], (r.get("error") or "wrong result")[:45]) for r in rows if not r["success"])
    print("  failures:", dict(fails))
