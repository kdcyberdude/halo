"""Rebuild the offline GRPO dataset from captured RecallBench episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from datasets import Dataset, DatasetDict

from halo.log import info_logger
from halo.trainers.grpo.objective.advantages import compute_group_advantages

logger = info_logger(__name__)

ROOT = Path.cwd()
EPISODES_DIR = ROOT / "episodes"
REF_META_SRC = Path(__file__).with_name("metadata.json")
TEST31_PATH = Path(__file__).with_name("recallbench-v31-test-31.txt")
DEFAULT_OUT = ROOT / "dataset-inkling-grpo-official"

EOS_TOKEN_ID = 200006
UNPADDED_VOCAB_SIZE = 200058
MAX_LEN = 65536

ADV_CLIP = 3.0


def row_signature(input_ids: list[int], labels: list[int]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{len(input_ids)}:".encode())
    h.update(",".join(map(str, input_ids[:64])).encode())
    h.update(b"|")
    h.update(",".join(map(str, input_ids[-64:])).encode())
    h.update(b"|")
    sup_idx = [i for i, x in enumerate(labels) if x != -100]
    h.update(f"{len(sup_idx)}:{sup_idx[0] if sup_idx else -1}:{sup_idx[-1] if sup_idx else -1}".encode())
    return h.hexdigest()


def episode_reward(r: dict) -> float:
    if not r.get("success"):
        return 0.0
    cost = 0.0006 * r["n_turns"] + 0.0003 * r["n_tool_calls"] + 0.0016 * (r["completion_tokens"] / 1000)
    return round(1.0 - min(0.2, cost), 4)


def extract_segments_from_turns(
    turns: list[dict],
    compactions: set[int] | None = None,
    max_len: int = MAX_LEN,
) -> tuple[list[dict], int]:
    """Strict verbatim Case-1 prefix-merged multi-turn segments with exact conditioning invariants.

    Merges consecutive EOS-terminated turns ONLY when `prompt_ids` extends `cur_ids` verbatim.
    Any compaction, in-place tool-output trim (`[older tool output removed]`), or length overflow
    starts a fresh segment so 100% of supervised turns keep their EXACT original `prompt_ids`.

    Returns `(valid_segments, total_raw_valid_completion_tokens)`.
    """
    compactions = compactions or set()
    cur_ids: list[int] | None = None
    sup_spans: list[tuple[int, int, int]] = []  # (start_idx, len_c, turn_idx)
    segs: list[dict] = []
    total_raw_comp_tokens = 0

    def emit() -> dict:
        assert cur_ids is not None
        labels = [-100] * len(cur_ids)
        for st, ln, ti in sup_spans:
            orig_p = turns[ti]["prompt_ids"]
            orig_c = turns[ti]["output_ids"]
            assert cur_ids[:st] == orig_p, f"Prefix conditioning mismatch on turn {ti}!"
            assert cur_ids[st : st + ln] == orig_c, f"Completion mismatch on turn {ti}!"
            labels[st : st + ln] = cur_ids[st : st + ln]
        comp_tok = sum(1 for x in labels if x != -100)
        return {
            "input_ids": cur_ids,
            "labels": labels,
            "turns": [ti for _, _, ti in sup_spans],
            "spans": [(st, ln, ti) for st, ln, ti in sup_spans],
            "total_tokens": len(cur_ids),
            "completion_tokens": comp_tok,
        }

    for idx, turn in enumerate(turns):
        if idx in compactions or turn.get("status") != "complete":
            continue
        p = turn.get("prompt_ids") or []
        c = turn.get("output_ids") or []
        if not p or not c:
            continue
        if turn.get("finish_reason") == "length" or c[-1] != EOS_TOKEN_ID:
            continue
        if len(p) + len(c) > max_len:
            continue

        total_raw_comp_tokens += len(c)

        # STRICT Case 1 ONLY: exact verbatim prefix extension (zero retroactive prompt mutation!)
        if cur_ids is not None and len(p) >= len(cur_ids) and p[: len(cur_ids)] == cur_ids:
            cur_ids = list(p) + list(c)
            sup_spans.append((len(p), len(c), idx))
            continue

        if cur_ids is not None:
            segs.append(emit())
        cur_ids = list(p) + list(c)
        sup_spans = [(len(p), len(c), idx)]

    if cur_ids is not None:
        segs.append(emit())

    valid = []
    for s in segs:
        sup = [x for x in s["labels"] if x != -100]
        if (
            s["completion_tokens"] > 0
            and s["labels"][0] == -100
            and s["input_ids"][-1] == EOS_TOKEN_ID
            and max(sup) < UNPADDED_VOCAB_SIZE
            and all(s["labels"][i] == s["input_ids"][i] for i in range(len(s["labels"])) if s["labels"][i] != -100)
        ):
            valid.append(s)
    return valid, total_raw_comp_tokens


def extract_segments(ep_dir: Path, r: dict, max_len: int = MAX_LEN) -> tuple[list[dict], int]:
    """Read `tokens.jsonl` for an episode and extract strict verbatim prefix-merged segments."""
    tf = ep_dir / "tokens.jsonl"
    if not tf.is_file():
        return [], 0
    turns = []
    with tf.open() as f:
        for line in f:
            if line.strip():
                turns.append(json.loads(line))
    if not turns:
        return [], 0

    compactions = set()
    for event in r.get("compactions") or []:
        usage = event.get("usage") or {}
        matches = [
            i
            for i, t in enumerate(turns)
            if len(t.get("prompt_ids") or []) == usage.get("input")
            and len(t.get("output_ids") or []) == usage.get("output")
        ]
        if len(matches) == 1:
            compactions.add(matches[0])

    return extract_segments_from_turns(turns, compactions=compactions, max_len=max_len)


def select_episode_segments(segs: list[dict], max_segs: int) -> list[dict]:
    if len(segs) <= max_segs:
        return segs
    picked = {0, len(segs) - 1}
    while len(picked) < max_segs:
        rem = [i for i in range(len(segs)) if i not in picked]
        picked.add(max(rem, key=lambda i: segs[i]["completion_tokens"]))
    return [segs[i] for i in sorted(picked)]


def pick_balanced_negatives(negs: list[tuple[str, Path, dict]], k: int) -> list[tuple[str, Path, dict]]:
    by_end = defaultdict(list)
    for item in negs:
        by_end[item[2].get("end") or "unknown"].append(item)
    for end_k in by_end:
        by_end[end_k].sort(key=lambda x: x[0])
    picked = []
    order = ["collateral", "loop", "wrong_answer", "turn_limit", "no_answer", "infeasible_missed"]
    extra = [e for e in sorted(by_end) if e not in order]
    round_idx = 0
    while len(picked) < k:
        added = False
        for e in order + extra:
            if round_idx < len(by_end.get(e, [])):
                picked.append(by_end[e][round_idx])
                added = True
                if len(picked) >= k:
                    break
        if not added:
            break
        round_idx += 1
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-dir", type=Path, default=EPISODES_DIR,
                        help="Directory containing per-episode folders with result.json + tokens.jsonl.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-pos", type=int, default=4)
    parser.add_argument("--max-neg", type=int, default=4)
    parser.add_argument("--max-pos-per-neg", type=int, default=2,
                        help="Cap pos:neg ratio per group (default 2 -> at most 2:1, preventing 4:1 lone-fail adv spikes).")
    parser.add_argument("--max-segs-per-ep", type=int, default=6)
    parser.add_argument("--include-unhinted-repairs", action="store_true",
                        help="Also include unhinted format-only repair_win episodes (still zero prompt_hint mismatch).")
    parser.add_argument("--include-all-pass", action="store_true",
                        help="Also include high-contrast all-pass tasks using efficiency reward (Halo keep_all_pass + adv_std_floor).")
    parser.add_argument("--all-pass-min-call-ratio", type=float, default=1.5,
                        help="Minimum max_calls/min_calls ratio required to include an all-pass efficiency group.")
    parser.add_argument("--all-pass-min-reward-spread", type=float, default=0.06,
                        help="Alternative reward spread (max_r - min_r) to include an all-pass group (e.g. recall vs UI).")
    parser.add_argument("--all-pass-std-floor", type=float, default=0.15,
                        help="Reward std floor for all-pass efficiency groups (matches Halo box-rollout.yaml adv_std_floor=0.15).")
    args = parser.parse_args()

    test31 = {t.strip() for t in TEST31_PATH.read_text().splitlines() if t.strip()}
    assert len(test31) == 31, f"Expected 31 test templates, got {len(test31)}"

    by_task_pos: dict[str, list[tuple[str, Path, dict]]] = defaultdict(list)
    by_task_neg: dict[str, list[tuple[str, Path, dict]]] = defaultdict(list)

    for d in sorted(args.episodes_dir.iterdir()):
        rf = d / "result.json"
        if not rf.is_file():
            continue
        r = json.loads(rf.read_text())
        if r.get("split") != "train":
            continue
        task = r.get("template_id") or ".".join(d.name.split(".")[:3])
        if task.replace(".v5.", ".v3.") in test31 or r.get("world_seed", r.get("seed")) != 7400:
            continue
        if r.get("collection_status") == "repair_superseded_leak":
            continue
        if r.get("reasoning_effort") != "off":
            continue
        end = r.get("end") or ""
        if end in ("infra_error", "error"):
            continue
        has_hint = bool(r.get("prompt_hint"))
        is_repair = (".repair-" in d.name) or bool(r.get("applied_repairs")) or has_hint
        if r.get("success"):
            if not is_repair or args.include_unhinted_repairs and (not has_hint) and r.get("collection_status") == "repair_win":
                by_task_pos[task].append((d.name, d, r))
        else:
            if not is_repair:
                by_task_neg[task].append((d.name, d, r))

    mixed_tasks = sorted(t for t in by_task_pos if by_task_pos[t] and by_task_neg[t])
    all_pass_tasks = (
        sorted(t for t in by_task_pos if len(by_task_pos[t]) >= 2 and not by_task_neg[t])
        if args.include_all_pass
        else []
    )
    logger.info(
        f"Candidate tasks (effort='off'): mixed={len(mixed_tasks)}, all_pass={len(all_pass_tasks)}",
    )

    raw_rows: list[dict] = []
    prov: list[dict] = []
    groups_out: list[dict] = []
    task_stats: dict[str, dict] = {}
    end_counts: Counter = Counter()
    seen_sigs: set[str] = set()

    raw_comp_total = 0
    raw_comp_win = 0
    raw_comp_fail = 0
    kept_comp_win = 0
    kept_comp_fail = 0

    candidate_tasks = [(t, False) for t in mixed_tasks] + [(t, True) for t in all_pass_tasks]
    for task, is_all_pass in candidate_tasks:
        group_idx = len(groups_out)
        group_seen_sigs: set[str] = set()

        def _try_accept_ep(segs: list[dict], seen=group_seen_sigs) -> list[str] | None:
            kept_preview = select_episode_segments(segs, args.max_segs_per_ep)
            ep_sigs = [row_signature(s["input_ids"], s["labels"]) for s in kept_preview]
            if len(set(ep_sigs)) != len(ep_sigs):
                return None
            if any(sig in seen_sigs or sig in seen for sig in ep_sigs):
                return None
            return ep_sigs

        if not is_all_pass:
            neg_pool = pick_balanced_negatives(by_task_neg[task], args.max_neg * 2)
            neg_cands = []
            for ep, d, r in neg_pool:
                segs, raw_tok = extract_segments(d, r)
                if not segs:
                    continue
                ep_sigs = _try_accept_ep(segs)
                if ep_sigs is None:
                    continue
                group_seen_sigs.update(ep_sigs)
                neg_cands.append((ep, d, r, segs, raw_tok))
                if len(neg_cands) >= args.max_neg:
                    break

            if not neg_cands:
                continue

            eff_max_pos = min(args.max_pos, max(2, args.max_pos_per_neg * len(neg_cands)))
            pos_cands = []
            pos_sorted = sorted(
                by_task_pos[task],
                key=lambda x: x[0],
            )
            for ep, d, r in pos_sorted:
                segs, raw_tok = extract_segments(d, r)
                if not segs:
                    continue
                ep_sigs = _try_accept_ep(segs)
                if ep_sigs is None:
                    continue
                group_seen_sigs.update(ep_sigs)
                pos_cands.append((ep, d, r, segs, raw_tok))
                if len(pos_cands) >= eff_max_pos:
                    break

            if not pos_cands:
                continue

            group = pos_cands + neg_cands
            rewards = [
                episode_reward(r)
                for _, _, r, _, _ in group
            ]
            raw_advs = compute_group_advantages(rewards, method="z_norm", best_completion_emphasis=0.0)
            advs = [max(-ADV_CLIP, min(ADV_CLIP, float(a))) for a in raw_advs]
            group_size = len(group)

            for (_, _, r, _, _), a in zip(group, advs, strict=False):
                if r.get("success"):
                    assert a > 0.0, f"Positive episode got non-positive advantage {a} in {task}"
                else:
                    assert a < 0.0, f"Negative episode got non-negative advantage {a} in {task}"
            assert abs(sum(advs)) < 1e-6, f"Group advantage sum non-zero in {task}: {sum(advs)}"
        else:
            neg_cands = []
            pos_cands = []
            pos_sorted = sorted(
                by_task_pos[task],
                key=lambda x: (x[2]["n_tool_calls"], x[0]),
            )
            for ep, d, r in pos_sorted:
                segs, raw_tok = extract_segments(d, r)
                if not segs:
                    continue
                ep_sigs = _try_accept_ep(segs)
                if ep_sigs is None:
                    continue
                group_seen_sigs.update(ep_sigs)
                pos_cands.append((ep, d, r, segs, raw_tok))
            if len(pos_cands) < 2:
                continue
            # Keep best + worst (up to max_pos) so efficiency contrast is clean and balanced
            if len(pos_cands) > args.max_pos:
                half = args.max_pos // 2
                pos_cands = pos_cands[:half] + pos_cands[-(args.max_pos - half) :]
            calls = [int(r.get("n_tool_calls") or 0) for _, _, r, _, _ in pos_cands]
            group = pos_cands
            rewards = [
                episode_reward(r)
                for _, _, r, _, _ in group
            ]
            call_ratio = max(calls) / max(1, min(calls))
            rew_spread = max(rewards) - min(rewards)
            if call_ratio < args.all_pass_min_call_ratio and rew_spread < args.all_pass_min_reward_spread:
                continue
            mean_r = sum(rewards) / len(rewards)
            var_r = sum((x - mean_r) ** 2 for x in rewards) / max(1, len(rewards) - 1)
            denom = max(var_r ** 0.5, float(args.all_pass_std_floor))
            advs = [max(-0.8, min(0.8, (x - mean_r) / denom)) for x in rewards]
            # Exact zero-mean after clipping
            m_a = sum(advs) / len(advs)
            advs = [a - m_a for a in advs]
            if max(abs(a) for a in advs) < 0.05:
                continue
            group_size = len(group)
            assert abs(sum(advs)) < 1e-6, f"All-pass group advantage sum non-zero in {task}: {sum(advs)}"

        group_row_indices: list[int] = []
        group_episodes_meta: list[dict] = []

        for (ep, _, r, segs, raw_tok), rew, adv in zip(group, rewards, advs, strict=False):
            kept = select_episode_segments(segs, args.max_segs_per_ep)
            ep_target_tokens = sum(s["completion_tokens"] for s in kept)
            raw_comp_total += raw_tok
            if r.get("success"):
                raw_comp_win += raw_tok
                kept_comp_win += ep_target_tokens
            else:
                raw_comp_fail += raw_tok
                kept_comp_fail += ep_target_tokens

            ep_weight = 1.0 / float(group_size)
            per_token_weight = ep_weight / float(ep_target_tokens)
            end_counts[r.get("end") or "unknown"] += 1

            ep_row_indices: list[int] = []
            for seg_i, s in enumerate(kept):
                sig = row_signature(s["input_ids"], s["labels"])
                assert sig not in seen_sigs, f"Duplicate row signature {sig} in {ep} seg {seg_i}"
                seen_sigs.add(sig)
                row_idx = len(raw_rows)
                raw_rows.append({"input_ids": s["input_ids"], "labels": s["labels"]})
                ep_row_indices.append(row_idx)
                group_row_indices.append(row_idx)
                prov.append({
                    "row_idx": row_idx,
                    "row_key": sig,
                    "group_idx": group_idx,
                    "task": task,
                    "episode": ep,
                    "seg": seg_i,
                    "num_segs_in_ep": len(kept),
                    "total_segs_raw": len(segs),
                    "turns": s["turns"],
                    "success": bool(r.get("success")),
                    "end": r.get("end"),
                    "reward": rew,
                    "advantage": float(adv),
                    "group_size": group_size,
                    "total_tokens": s["total_tokens"],
                    "completion_tokens": s["completion_tokens"],
                    "ep_target_tokens": ep_target_tokens,
                    "ep_raw_target_tokens": raw_tok,
                    "ep_weight": ep_weight,
                    "per_token_weight": per_token_weight,
                    "row_weight": per_token_weight * s["completion_tokens"],
                })
            group_episodes_meta.append({
                "episode": ep,
                "success": bool(r.get("success")),
                "end": r.get("end"),
                "reward": rew,
                "advantage": float(adv),
                "ep_weight": ep_weight,
                "ep_target_tokens": ep_target_tokens,
                "ep_raw_target_tokens": raw_tok,
                "row_indices": ep_row_indices,
            })

        w_sum = sum(prov[i]["row_weight"] for i in group_row_indices)
        adv_bal = sum(prov[i]["row_weight"] * prov[i]["advantage"] for i in group_row_indices)
        assert abs(w_sum - 1.0) < 1e-9, f"Group {task} weight sum {w_sum} != 1.0"
        assert abs(adv_bal) < 1e-6, f"Group {task} weighted adv balance {adv_bal} != 0.0"

        groups_out.append({
            "group_idx": group_idx,
            "task": task,
            "group_size": group_size,
            "pos_count": len(pos_cands),
            "neg_count": len(neg_cands),
            "row_indices": group_row_indices,
            "max_row_tokens": max(prov[i]["total_tokens"] for i in group_row_indices),
            "total_row_tokens": sum(prov[i]["total_tokens"] for i in group_row_indices),
            "episodes": group_episodes_meta,
        })
        task_stats[task] = {
            "pos": len(pos_cands),
            "neg": len(neg_cands),
            "rows": len(group_row_indices),
            "rewards": rewards,
            "advs": [round(a, 4) for a in advs],
        }

    assert len(raw_rows) == len(prov)
    total_w = sum(p["row_weight"] for p in prov)
    assert abs(total_w - len(groups_out)) < 1e-6, f"Total weight {total_w} != num_groups {len(groups_out)}"
    net_bal = sum(p["row_weight"] * p["advantage"] for p in prov)
    assert abs(net_bal) < 1e-5, f"Global net weighted advantage {net_bal} != 0"

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=False)

    ds = Dataset.from_list(raw_rows)
    DatasetDict({"train": ds}).save_to_disk(str(out_dir / "halo-dataset"))

    ref_meta = json.loads(REF_META_SRC.read_text())
    ref_meta["total_train_examples"] = len(raw_rows)
    ref_meta["max_length"] = MAX_LEN
    (out_dir / "halo-dataset" / "metadata.json").write_text(json.dumps(ref_meta, indent=2))

    grpo_meta = {}
    for p in prov:
        grpo_meta[p["row_key"]] = {
            "row_idx": p["row_idx"],
            "group_idx": p["group_idx"],
            "task": p["task"],
            "episode": p["episode"],
            "seg": p["seg"],
            "success": p["success"],
            "end": p["end"],
            "reward": p["reward"],
            "advantage": p["advantage"],
            "group_size": p["group_size"],
            "per_token_weight": p["per_token_weight"],
            "row_weight": p["row_weight"],
            "completion_tokens": p["completion_tokens"],
            "total_tokens": p["total_tokens"],
        }

    (out_dir / "grpo_meta.json").write_text(json.dumps(grpo_meta, indent=2))
    (out_dir / "grpo_groups.json").write_text(json.dumps(groups_out, indent=2))
    (out_dir / "task_stats.json").write_text(json.dumps(task_stats, indent=2))
    with (out_dir / "provenance.jsonl").open("w") as f:
        for p in prov:
            f.write(json.dumps(p) + "\n")

    lens = [p["total_tokens"] for p in prov]
    ctoks = [p["completion_tokens"] for p in prov]
    adv_vals = [p["advantage"] for p in prov]
    kept_total = kept_comp_win + kept_comp_fail
    summary = {
        "mode": "offline_grpo",
        "tasks": len(groups_out),
        "episodes": sum(g["group_size"] for g in groups_out),
        "pos_episodes": sum(g["pos_count"] for g in groups_out),
        "neg_episodes": sum(g["neg_count"] for g in groups_out),
        "rows": len(raw_rows),
        "pos_rows": sum(1 for p in prov if p["success"]),
        "neg_rows": sum(1 for p in prov if not p["success"]),
        "total_tokens": sum(lens),
        "target_tokens": sum(ctoks),
        "raw_valid_target_tokens": raw_comp_total,
        "token_retention_pct": round(100.0 * kept_total / max(1, raw_comp_total), 2),
        "win_token_retention_pct": round(100.0 * kept_comp_win / max(1, raw_comp_win), 2),
        "fail_token_retention_pct": round(100.0 * kept_comp_fail / max(1, raw_comp_fail), 2),
        "max_row_tokens": max(lens, default=0),
        "avg_row_tokens": round(sum(lens) / max(1, len(lens)), 1),
        "rows_gt_36k": sum(1 for x in lens if x > 36000),
        "rows_le_36k": sum(1 for x in lens if x <= 36000),
        "min_adv": round(min(adv_vals, default=0.0), 4),
        "max_adv": round(max(adv_vals, default=0.0), 4),
        "net_weighted_adv_balance": round(net_bal, 8),
        "end_counts": dict(end_counts),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
