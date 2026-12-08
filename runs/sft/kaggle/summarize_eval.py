"""Summarize matched browser results with bootstrap intervals clustered by template."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keyed = {(r["template_id"], r["task_id"], r["condition"]): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate evaluation instances in {path}")
    return keyed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = defaultdict(list)
    for root in args.roots:
        for policy in (root / "evaluation").glob("checkpoint-*"):
            for path in policy.glob("*/results.jsonl"):
                seed = int(path.parent.name)
                base = read(root / "evaluation" / "base" / str(seed) / "results.jsonl")
                tuned = read(path)
                if base.keys() != tuned.keys():
                    raise ValueError(f"Unmatched task IDs for {policy.name}, seed {seed}")
                for key in base:
                    if base[key]["end"] == "error" or tuned[key]["end"] == "error":
                        raise ValueError(f"Infrastructure error for {key}; review the matched run before reporting")
                    results[policy.name].append((seed, key[0], key[2], bool(base[key]["success"]), bool(tuned[key]["success"])))
    if not results:
        raise ValueError("No matched evaluation results")
    summary = {}
    for policy, rows in results.items():
        clusters = defaultdict(list)
        per_seed = defaultdict(list)
        for seed, template, condition, base_win, tuned_win in rows:
            clusters[template].append(int(tuned_win) - int(base_win))
            per_seed[seed].append((base_win, tuned_win))
        g = np.random.default_rng(42)
        totals = np.array([sum(outcomes) for outcomes in clusters.values()])
        sizes = np.array([len(outcomes) for outcomes in clusters.values()])
        sampled = g.integers(0, len(totals), size=(10_000, len(totals)))
        deltas = totals[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
        summary[policy] = {
            "paired": len(rows),
            "templates": len(totals),
            "base_solved": sum(row[3] for row in rows),
            "adapter_solved": sum(row[4] for row in rows),
            "gain_pp": round(100 * totals.sum() / sizes.sum(), 2),
            "clustered_95_ci_pp": (100 * np.quantile(deltas, [0.025, 0.975])).round(2).tolist(),
            "by_seed": {seed: {"paired": len(episodes), "base_solved": sum(x for x, _ in episodes),
                               "adapter_solved": sum(y for _, y in episodes)} for seed, episodes in sorted(per_seed.items())},
        }
    text = json.dumps(summary, indent=2)
    args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
