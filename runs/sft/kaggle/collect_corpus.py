"""Choose one passing expert episode for each training template and seed."""
import argparse
from collections import Counter
import json
from pathlib import Path

from recall_agent.sft.build import row_of

SEEDS = {31000, 31001, 31002}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--train-templates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    templates = {line.split()[0] for line in args.train_templates.read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith("#")}
    chosen = {}
    dropped = Counter()
    for path in args.results:
        for line in path.read_text().splitlines():
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                dropped["partial_jsonl_line"] += 1
                continue
            template, seed, condition = (raw.get(k) for k in ("template_id", "seed", "condition"))
            if template not in templates or seed not in SEEDS or condition != "task":
                dropped["outside_training_plan"] += 1
                continue
            row, reason = row_of(raw)
            if row is None:
                dropped[reason] += 1
                continue
            if any(m["role"] == "assistant" and m["reasoning_content"].strip().lower() in {"x", "todo"}
                   for m in row["messages"]):
                dropped["placeholder"] += 1
                continue
            chosen[template, seed] = raw
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as output:
        for key in sorted(chosen):
            print(json.dumps(chosen[key]), file=output)
    print(json.dumps({"retained": len(chosen), "templates": len({k[0] for k in chosen}),
                      "target": len(templates) * len(SEEDS), "dropped": dict(dropped)}), flush=True)


if __name__ == "__main__":
    main()
