"""Validate released offline v2 rows, groups and schedule against provenance."""
import json
from pathlib import Path

from datasets import load_from_disk
from grpo_local_7gpu_core import build_group_aligned_schedule, row_signature

from halo.log import info_logger

logger = info_logger(__name__)

data = Path("dataset")
records = list(map(json.loads, (data / "provenance.jsonl").read_text().splitlines()))
rows = load_from_disk(str(data / "halo-dataset"))["train"]
meta = json.loads((data / "grpo_meta.json").read_text())
groups = json.loads((data / "grpo_groups.json").read_text())
test = set(Path(__file__).with_name("recallbench-v31-test-31.txt").read_text().splitlines())
assert len(test) == 31 and not test.intersection(p["task"] for p in records)
assert len({p["episode"] for p in records}) == 284
assert len(rows) == len(records) == len(meta) == 1010
assert len(groups) == 56 and sum(g["neg_count"] == 0 for g in groups) == 19
assert sorted(i for g in groups for i in g["row_indices"]) == list(range(len(rows)))
for i, (p, row) in enumerate(zip(records, rows, strict=True)):
    ids, labels = row["input_ids"], row["labels"]
    assert len(ids) == len(labels) == p["total_tokens"] <= 65536
    assert ids[-1] == 200006 and labels[0] == -100
    assert all(0 <= x < 200058 for x in ids)
    assert sum(y != -100 for y in labels) == p["completion_tokens"] > 0
    assert all(y == -100 or y == x for x, y in zip(ids, labels, strict=False))
    key = row_signature(ids, labels)
    assert key == p["row_key"] and i == p["row_idx"]
    assert all(p[k] == v for k, v in meta[key].items())
for g in groups:
    group = [records[i] for i in g["row_indices"]]
    assert all(x["task"] == g["task"] for x in group)
    assert sum(e["success"] for e in g["episodes"]) == g["pos_count"]
    assert g["group_size"] == g["pos_count"] + g["neg_count"]
    assert abs(sum(x["row_weight"] for x in group) - 1) < 1e-9
    assert abs(sum(x["row_weight"] * x["advantage"] for x in group)) < 1e-6
plans = build_group_aligned_schedule(groups, groups_per_step=2, num_epochs=3, seed=2042, drop_last=False)
assert [s.step_idx + 1 for s in plans if s.is_epoch_end] == [28, 56, 84]
for start in range(0, 84, 28):
    assert sorted(i for step in plans[start:start + 28] for i in step.row_indices) == list(range(1010))
logger.info("Verified all 1,010 masked examples, 56 balanced groups and 84 scheduled updates.")
