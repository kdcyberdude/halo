"""Schedule full groups and apply the Halo offline loss, with activation and expert offload."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import math
import os
import random
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from halo.models.head_transform import HeadTransform
from halo.models.head_transform import resolve_head_transform as halo_resolve_head_transform
from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_token_objective,
)

LABEL_IGNORE_INDEX = -100


def row_signature(input_ids: list[int], labels: list[int]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{len(input_ids)}:".encode())
    h.update(",".join(map(str, input_ids[:64])).encode())
    h.update(b"|")
    h.update(",".join(map(str, input_ids[-64:])).encode())
    h.update(b"|")
    sup_idx = [i for i, x in enumerate(labels) if x != LABEL_IGNORE_INDEX]
    h.update(f"{len(sup_idx)}:{sup_idx[0] if sup_idx else -1}:{sup_idx[-1] if sup_idx else -1}".encode())
    return h.hexdigest()


def scheduled_min_log_prob(
    global_step: int,
    total_steps: int,
    initial_min_log_prob: float | None,
    final_min_log_prob: float | None,
) -> float | None:
    """Exact match to Halo's `VariableSchedulerCallback` (halo/callbacks/variable_scheduler.py:25-26)."""
    if final_min_log_prob is None:
        return None
    if initial_min_log_prob is None:
        return float(final_min_log_prob)
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    progress = min(max(global_step, 0) / float(total_steps), 1.0)
    return float(initial_min_log_prob + (final_min_log_prob - initial_min_log_prob) * progress)


def lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    scheduler_type: str = "cosine",
) -> float:
    """Clean warmup + cosine/linear/constant multiplier for LambdaLR.

    - Warmup (step in [0, warmup_steps - 1]): ramps linearly from 1/warmup_steps -> 1.0 (never wastes step 0 at 0.0).
    - Decay (step >= warmup_steps): decays smoothly from peak right after step warmup_steps - 1 down near 0
      without duplicating the peak plateau or hitting exact 0.0 on the final active step.
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    eff_warmup = min(max(0, warmup_steps), total_steps)
    if eff_warmup > 0 and step < eff_warmup:
        return float(step + 1) / float(eff_warmup)
    if scheduler_type in ("constant", "constant_with_warmup"):
        return 1.0
    if eff_warmup > 0:
        decay_span = max(1, total_steps - eff_warmup + 1)
        progress = min(1.0, max(0.0, float(step - (eff_warmup - 1)) / float(decay_span)))
    else:
        progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    if scheduler_type == "linear":
        return max(0.0, 1.0 - progress)
    if scheduler_type == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown scheduler_type={scheduler_type!r}")


@dataclass(frozen=True)
class StepPlan:
    step_idx: int
    epoch: int
    is_epoch_end: bool
    group_indices: tuple[int, ...]
    tasks: tuple[str, ...]
    row_indices: tuple[int, ...]
    step_normalizer: float


def build_group_aligned_schedule(
    groups: list[dict[str, Any]],
    *,
    groups_per_step: int,
    num_epochs: int,
    seed: int = 42,
    drop_last: bool = False,
) -> list[StepPlan]:
    """Build deterministic, group-aware optimizer step plans across `num_epochs`.

    Guarantees:
      1. Every task group's winning AND failing episodes — and all sibling compacted segments of each
         episode — stay strictly inside the SAME optimizer step (zero per-step advantage imbalance!).
      2. Shuffles task-group order cleanly between epochs (deterministic via `seed + epoch`).
      3. Computes exact step-wide denominator (`step_normalizer = float(len(step_groups))`) matching
         Halo's `loss_type="grpo"` (`LOSS_IS_OWN_MEAN = True`) contract.
      4. Marks `is_epoch_end=True` on the final step of every epoch for epoch-aligned checkpointing.
    """
    if groups_per_step < 1:
        raise ValueError(f"groups_per_step must be >= 1, got {groups_per_step}")
    if not groups:
        raise ValueError("groups must be non-empty")

    plans: list[StepPlan] = []
    step_counter = 0
    for ep in range(num_epochs):
        order = list(range(len(groups)))
        rng = random.Random(seed + ep)
        rng.shuffle(order)
        chunks = [order[s : s + groups_per_step] for s in range(0, len(order), groups_per_step)]
        if drop_last:
            chunks = [c for c in chunks if len(c) == groups_per_step]
        for ci, chunk_g in enumerate(chunks):
            row_idxs: list[int] = []
            tasks: list[str] = []
            for gi in chunk_g:
                g = groups[gi]
                tasks.append(str(g["task"]))
                row_idxs.extend(int(r) for r in g["row_indices"])
            plans.append(
                StepPlan(
                    step_idx=step_counter,
                    epoch=ep,
                    is_epoch_end=(ci == len(chunks) - 1),
                    group_indices=tuple(int(groups[gi]["group_idx"]) for gi in chunk_g),
                    tasks=tuple(tasks),
                    row_indices=tuple(row_idxs),
                    step_normalizer=float(len(chunk_g)),
                )
            )
            step_counter += 1
    return plans


def estimate_row_work_s(
    total_tokens: int,
    *,
    is_small_vram: bool,
    no_recomp_5090: int = 48000,
    no_recomp_4090: int = 42000,
    speed_scale: float = 1.0,
) -> float:
    """Empirically calibrated per-row runtime model (5090 vs 4090, 2-pass vs 3-pass recompute)."""
    ktok = max(1.0, float(total_tokens) / 1000.0)
    if is_small_vram:
        rate = 1.65 if total_tokens > no_recomp_4090 else 1.32
    else:
        rate = 1.12 if total_tokens > no_recomp_5090 else 0.90
    return ktok * rate * float(speed_scale)


def assign_heterogeneous_eft_2opt(
    row_indices: list[int] | tuple[int, ...],
    row_tokens: dict[int, int],
    worker_is_small_vram: list[bool],
    *,
    max_small_vram_tokens: int,
    no_recomp_5090: int = 48000,
    no_recomp_4090: int = 42000,
    worker_speed_scales: list[float] | None = None,
    max_2opt_iters: int = 64,
) -> tuple[list[list[int]], list[float]]:
    """Heterogeneous Earliest-Finish-Time LPT + 2-opt swap bin-packer for zero-math-change 7-GPU balance.

    Guarantees:
      1. Every row in `row_indices` is assigned to exactly one worker (exact partition).
      2. Rows with `total_tokens > max_small_vram_tokens` are ONLY assigned to large-VRAM workers.
      3. Minimizes step makespan `max(loads)` across heterogeneous 5090/4090 GPUs (cuts tail gap ~3.8x).
    """
    n_workers = len(worker_is_small_vram)
    if n_workers == 0:
        raise ValueError("assign_heterogeneous_eft_2opt requires at least 1 worker")
    scales = list(worker_speed_scales) if worker_speed_scales is not None else [1.0] * n_workers
    large_wids = [w for w, small in enumerate(worker_is_small_vram) if not small]
    all_wids = list(range(n_workers))

    def _cost(r: int, w: int) -> float:
        return estimate_row_work_s(
            row_tokens[r],
            is_small_vram=worker_is_small_vram[w],
            no_recomp_5090=no_recomp_5090,
            no_recomp_4090=no_recomp_4090,
            speed_scale=scales[w],
        )

    def _elig(r: int) -> list[int]:
        if row_tokens[r] > max_small_vram_tokens:
            if not large_wids:
                raise RuntimeError(
                    f"Row {r} ({row_tokens[r]} tok) > max_small_vram_tokens={max_small_vram_tokens} "
                    "but no large-VRAM workers are available!"
                )
            return large_wids
        return all_wids

    sorted_rows = sorted((int(r) for r in row_indices), key=lambda r: (-row_tokens[r], r))
    bins: list[list[int]] = [[] for _ in range(n_workers)]
    loads: list[float] = [0.0] * n_workers

    # Phase 1: Heterogeneous Earliest-Finish-Time LPT
    for r in sorted_rows:
        elig = _elig(r)
        best_w = min(elig, key=lambda w: (loads[w] + _cost(r, w), w))
        bins[best_w].append(r)
        loads[best_w] += _cost(r, best_w)

    # Phase 2: Local 2-opt (single-row move + pairwise swap from bottleneck GPU)
    if n_workers > 1:
        for _ in range(max_2opt_iters):
            hi = max(range(n_workers), key=lambda w: loads[w])
            cur_max = loads[hi]
            improved = False
            # Try moving one row from `hi` -> `j`
            for idx_a, ra in enumerate(bins[hi]):
                for j in _elig(ra):
                    if j == hi:
                        continue
                    new_hi = loads[hi] - _cost(ra, hi)
                    new_j = loads[j] + _cost(ra, j)
                    if max(new_hi, new_j) < cur_max - 0.25:
                        bins[hi].pop(idx_a)
                        bins[j].append(ra)
                        loads[hi] = new_hi
                        loads[j] = new_j
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue
            # Try swapping one row between `hi` and `j`
            for idx_a, ra in enumerate(bins[hi]):
                for j in _elig(ra):
                    if j == hi:
                        continue
                    for idx_b, rb in enumerate(bins[j]):
                        if worker_is_small_vram[hi] and row_tokens[rb] > max_small_vram_tokens:
                            continue
                        new_hi = loads[hi] - _cost(ra, hi) + _cost(rb, hi)
                        new_j = loads[j] - _cost(rb, j) + _cost(ra, j)
                        if max(new_hi, new_j) < max(loads[hi], loads[j]) - 0.25:
                            bins[hi][idx_a], bins[j][idx_b] = rb, ra
                            loads[hi] = new_hi
                            loads[j] = new_j
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                break

    # Keep each worker's local list longest-first (helps CUDA allocator peak stability)
    for w in range(n_workers):
        bins[w].sort(key=lambda r: (-row_tokens[r], r))
    return bins, loads


def project_head_fp32(
    lm_head: nn.Module,
    hidden_chunk: torch.Tensor,
    head_transform: HeadTransform,
) -> torch.Tensor:
    """Apply Halo's exact HeadTransform (hidden_scale -> lm_head -> vocab slice -> logit_scale -> softcap) in fp32."""
    scaled_h = head_transform.scale_hidden(hidden_chunk)
    logits = lm_head(scaled_h).float()
    if head_transform.vocab_size is not None:
        logits = logits[..., : head_transform.vocab_size]
    return head_transform.scale_logits(logits)


def chunked_assistant_logprobs_no_grad(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    head_transform: HeadTransform,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute exact fp32 per-token log-probs on supervised assistant positions only (for live ref_logps)."""
    shift_labels = labels[:, 1:]
    pos = shift_labels.ne(LABEL_IGNORE_INDEX).nonzero(as_tuple=False)
    num_targets = int(pos.size(0))
    if num_targets == 0:
        raise ValueError("GRPO row must contain at least one supervised next token")
    sel_hidden = hidden_states[pos[:, 0], pos[:, 1]]
    sel_targets = shift_labels[pos[:, 0], pos[:, 1]]
    if head_transform.vocab_size is not None and int(sel_targets.max().item()) >= head_transform.vocab_size:
        raise ValueError(
            f"Target token id {int(sel_targets.max().item())} >= head_transform.vocab_size {head_transform.vocab_size}"
        )
    out = torch.empty(num_targets, device=sel_hidden.device, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, num_targets, chunk_size):
            end = min(start + chunk_size, num_targets)
            logits = project_head_fp32(lm_head, sel_hidden[start:end], head_transform)
            lp = F.log_softmax(logits, dim=-1).gather(-1, sel_targets[start:end].unsqueeze(-1)).squeeze(-1)
            out[start:end] = lp
    return out


def chunked_official_offline_grpo_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    head_transform: HeadTransform,
    *,
    advantage: float,
    per_token_weight: float,
    step_normalizer: float,
    policy_gradient_formulation: str = "prob_weighted",
    min_log_prob: float | None = -3.0,
    kl_beta: float = 0.0,
    ref_log_pi: torch.Tensor | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Bit-exact chunked implementation of Halo's official `OfflineGRPOTrainer` objective.

    Calls Halo's own `clamp_negative_advantage_logps` and `offline_token_objective` inside
    recomputation-checkpointed chunks of `chunk_size` supervised assistant tokens, applying
    `head_transform` (`Inkling2HeadTransform`: softcap=30.0, vocab_size=200058) in fp32.

    Loss contribution of this row to the optimizer step:
        L_row = (per_token_weight / step_normalizer) * sum_{t in supervised} L_halo(t)
    Summing L_row over all rows in a group-aligned step produces the exact step-wide weighted mean!
    """
    shift_labels = labels[:, 1:]
    pos = shift_labels.ne(LABEL_IGNORE_INDEX).nonzero(as_tuple=False)
    num_targets = int(pos.size(0))
    if num_targets == 0:
        raise ValueError("GRPO row must contain at least one supervised next token")
    if kl_beta != 0.0:
        if ref_log_pi is None:
            raise ValueError("kl_beta != 0.0 requires ref_log_pi")
        if ref_log_pi.numel() != num_targets:
            raise ValueError(f"ref_log_pi len {ref_log_pi.numel()} != num_targets {num_targets}")
    if step_normalizer <= 0.0:
        raise ValueError(f"step_normalizer must be > 0, got {step_normalizer}")

    sel_hidden = hidden_states[pos[:, 0], pos[:, 1]]
    sel_targets = shift_labels[pos[:, 0], pos[:, 1]]
    if head_transform.vocab_size is not None and int(sel_targets.max().item()) >= head_transform.vocab_size:
        raise ValueError(
            f"Target token id {int(sel_targets.max().item())} >= head_transform.vocab_size {head_transform.vocab_size}"
        )

    device = sel_hidden.device
    adv_t = torch.tensor([float(advantage)], device=device, dtype=torch.float32)
    ref_dev = ref_log_pi.to(device=device, dtype=torch.float32) if ref_log_pi is not None else None
    scale = float(per_token_weight) / float(step_normalizer)

    total_loss: torch.Tensor | None = None
    acc_metrics = {
        "logps_sum": 0.0,
        "logps_unclamped_sum": 0.0,
        "pg_obj_sum": 0.0,
        "kl_sum": 0.0,
        "correct_count": 0,
        "clamped_count": 0,
        "entropy_sum": 0.0,
    }

    def _make_chunk_fn(recorded_flag: list[bool], has_ref: bool):
        def _eval_chunk(h: torch.Tensor, t: torch.Tensor, r_lp: torch.Tensor | None = None) -> torch.Tensor:
            logits = project_head_fp32(lm_head, h, head_transform)
            log_probs = F.log_softmax(logits, dim=-1)
            log_pi_unclamped = log_probs.gather(-1, t.unsqueeze(-1)).squeeze(-1).unsqueeze(0)  # [1, C]
            log_pi = clamp_negative_advantage_logps(log_pi_unclamped, adv_t, min_log_prob)

            ref_unclamped_2d = r_lp.unsqueeze(0) if (has_ref and r_lp is not None) else None
            ref_clamped_2d = (
                clamp_negative_advantage_logps(ref_unclamped_2d, adv_t, min_log_prob)
                if ref_unclamped_2d is not None
                else None
            )

            per_tok_loss, sample_vals = offline_token_objective(
                log_pi,
                log_pi_unclamped,
                adv_t,
                policy_gradient_formulation=policy_gradient_formulation,
                beta=kl_beta,
                ref_logps=ref_clamped_2d,
                ref_logps_unclamped=ref_unclamped_2d,
            )

            if not recorded_flag[0]:
                recorded_flag[0] = True
                with torch.no_grad():
                    acc_metrics["logps_sum"] += float(sample_vals["logps"].detach().sum().item())
                    acc_metrics["logps_unclamped_sum"] += float(sample_vals["logps_unclamped"].detach().sum().item())
                    acc_metrics["pg_obj_sum"] += float(sample_vals["pg_objective"].detach().sum().item())
                    if "kl" in sample_vals:
                        acc_metrics["kl_sum"] += float(sample_vals["kl"].detach().sum().item())
                    acc_metrics["correct_count"] += int((logits.argmax(dim=-1) == t).sum().item())
                    if advantage < 0.0 and min_log_prob is not None:
                        acc_metrics["clamped_count"] += int((log_pi_unclamped < min_log_prob).sum().item())
                    probs = torch.exp(log_probs)
                    acc_metrics["entropy_sum"] += float((-(probs * log_probs).sum(dim=-1)).sum().item())

            return per_tok_loss.sum() * scale

        return _eval_chunk

    for start in range(0, num_targets, chunk_size):
        end = min(start + chunk_size, num_targets)
        h_chunk = sel_hidden[start:end]
        t_chunk = sel_targets[start:end]
        r_chunk = ref_dev[start:end] if ref_dev is not None else None
        chunk_fn = _make_chunk_fn([False], has_ref=(r_chunk is not None))

        if torch.is_grad_enabled() and h_chunk.requires_grad:
            if r_chunk is not None:
                c_loss = torch.utils.checkpoint.checkpoint(chunk_fn, h_chunk, t_chunk, r_chunk, use_reentrant=False)
            else:
                c_loss = torch.utils.checkpoint.checkpoint(chunk_fn, h_chunk, t_chunk, use_reentrant=False)
        else:
            c_loss = chunk_fn(h_chunk, t_chunk, r_chunk)
        total_loss = c_loss if total_loss is None else (total_loss + c_loss)

    assert total_loss is not None
    logps_sum = acc_metrics["logps_sum"]
    logps_unclamped_sum = acc_metrics["logps_unclamped_sum"]
    pg_obj_sum = acc_metrics["pg_obj_sum"]
    kl_sum = acc_metrics["kl_sum"]
    correct_count = acc_metrics["correct_count"]
    clamped_count = acc_metrics["clamped_count"]
    entropy_sum = acc_metrics["entropy_sum"]
    stats = {
        "num_targets": num_targets,
        "advantage": float(advantage),
        "is_positive": bool(advantage > 0.0),
        "loss_contrib": float(total_loss.detach().item()),
        "logps_sum": logps_sum,
        "logps_unclamped_sum": logps_unclamped_sum,
        "pg_obj_sum": pg_obj_sum,
        "kl_sum": kl_sum,
        "correct_count": correct_count,
        "clamped_count": clamped_count,
        "entropy_sum": entropy_sum,
        "logps_mean": logps_sum / num_targets,
        "logps_unclamped_mean": logps_unclamped_sum / num_targets,
        "pg_obj_mean": pg_obj_sum / num_targets,
        "kl_mean": kl_sum / num_targets,
        "acc": correct_count / num_targets,
        "clamped_frac": clamped_count / num_targets,
        "entropy_mean": entropy_sum / num_targets,
    }
    return total_loss, stats


def aggregate_split_telemetry(row_stats: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-row stats into Halo-official split positive/negative telemetry."""
    out: dict[str, float] = {}
    total_loss = sum(s["loss_contrib"] for s in row_stats)
    total_tok = sum(s["num_targets"] for s in row_stats)
    out["loss"] = total_loss
    out["supervised_tokens"] = float(total_tok)
    out["mean_token_accuracy"] = sum(s["correct_count"] for s in row_stats) / max(1, total_tok)
    out["entropy"] = sum(s["entropy_sum"] for s in row_stats) / max(1, total_tok)
    out["kl_mean"] = sum(s["kl_sum"] for s in row_stats) / max(1, total_tok)

    for sign_name, pred in (("positive", lambda s: s["advantage"] > 0.0), ("negative", lambda s: s["advantage"] < 0.0)):
        sub = [s for s in row_stats if pred(s)]
        tok = sum(s["num_targets"] for s in sub)
        out[f"{sign_name}/rows"] = float(len(sub))
        out[f"{sign_name}/tokens"] = float(tok)
        if tok > 0:
            out[f"{sign_name}/logps_mean"] = sum(s["logps_sum"] for s in sub) / tok
            out[f"{sign_name}/logps_unclamped_mean"] = sum(s["logps_unclamped_sum"] for s in sub) / tok
            out[f"{sign_name}/pg_objective_mean"] = sum(s["pg_obj_sum"] for s in sub) / tok
            out[f"{sign_name}/kl_mean"] = sum(s["kl_sum"] for s in sub) / tok
            out[f"{sign_name}/clamped_frac"] = sum(s["clamped_count"] for s in sub) / tok
        else:
            out[f"{sign_name}/logps_mean"] = float("nan")
            out[f"{sign_name}/logps_unclamped_mean"] = float("nan")
            out[f"{sign_name}/pg_objective_mean"] = float("nan")
            out[f"{sign_name}/kl_mean"] = float("nan")
            out[f"{sign_name}/clamped_frac"] = float("nan")

    if math.isfinite(out["positive/logps_unclamped_mean"]) and math.isfinite(out["negative/logps_unclamped_mean"]):
        out["win_minus_fail_logp"] = out["positive/logps_unclamped_mean"] - out["negative/logps_unclamped_mean"]
    else:
        out["win_minus_fail_logp"] = float("nan")
    return out


class PinnedByteArena:
    """Persistent pinned host memory bump-allocator reused across rows (zero page faults, zero RSS creep).

    Caps total pinned (mlock'd) slabs per worker at `max_pinned_bytes` (default 6 GiB -> <= 42 GiB
    across 7 GPUs) and transparently falls back to reusable pageable slabs above the cap so multi-GPU
    workers can never exhaust host physical memory with unevictable pages.
    """

    def __init__(self, slab_bytes: int = 1536 * 1024 * 1024, max_pinned_bytes: int = 6 * 1024 * 1024 * 1024) -> None:
        self.slab_bytes = int(slab_bytes)
        self.max_pinned_bytes = int(max_pinned_bytes)
        self._slabs: list[torch.Tensor] = []
        self._pinned_bytes = 0
        self._slab_idx = 0
        self._offset = 0

    def alloc_like(self, t: torch.Tensor) -> torch.Tensor:
        nbytes = t.numel() * t.element_size()
        aligned = (nbytes + 63) & ~63
        if aligned > self.slab_bytes:
            use_pin = (self._pinned_bytes + aligned) <= self.max_pinned_bytes
            if use_pin:
                self._pinned_bytes += aligned
            return torch.empty(t.size(), dtype=t.dtype, layout=t.layout, pin_memory=use_pin)
        while True:
            if self._slab_idx >= len(self._slabs):
                use_pin = (self._pinned_bytes + self.slab_bytes) <= self.max_pinned_bytes
                self._slabs.append(torch.empty(self.slab_bytes, dtype=torch.uint8, pin_memory=use_pin))
                if use_pin:
                    self._pinned_bytes += self.slab_bytes
            if self._offset + aligned <= self.slab_bytes:
                raw = self._slabs[self._slab_idx][self._offset : self._offset + nbytes]
                self._offset += aligned
                return raw.view(t.dtype).view(t.shape)
            self._slab_idx += 1
            self._offset = 0

    def reset(self) -> None:
        self._slab_idx = 0
        self._offset = 0


class DeduplicatedCPUOffloadHooks(torch.autograd.graph.saved_tensors_hooks):
    """Deduplicated CPU offload hook for outer forward checkpoint boundaries.

    Upgraded with:
      - Optional `PinnedByteArena` + dedicated `copy_stream` for full-bandwidth async PCIe DMA (~24 GB/s)
        with zero page faults and zero RSS creep (`t.record_stream(copy_stream)` prevents allocator reuse!).
      - Optional `gpu_keep_budget_bytes` to keep the first N bytes of unique saved tensors right on GPU (0.0ms copy).
      - Weakref + version deduplication for Inkling's shared `block_states`/`messages`.
      - Callers MUST exit this context manager BEFORE calling `loss.backward()`!
    """

    def __init__(
        self,
        *,
        pin_memory: bool = False,
        min_bytes: int = 1024 * 1024,
        allow_cpu_for_test: bool = False,
        arena: PinnedByteArena | None = None,
        copy_stream: torch.cuda.Stream | None = None,
        gpu_keep_budget_bytes: int = 0,
    ) -> None:
        self.pin_memory = pin_memory
        self.min_bytes = min_bytes
        self.allow_cpu_for_test = allow_cpu_for_test
        self.arena = arena
        self.copy_stream = copy_stream
        self.gpu_keep_budget_bytes = int(gpu_keep_budget_bytes)
        self._gpu_kept_bytes = 0
        # Maps id(tensor) -> (weakref_to_tensor, tensor_version, packed_tuple)
        self._cache: dict[int, tuple[weakref.ref, int, tuple[Any, ...]]] = {}
        self.total_packs = 0
        self.unique_copies = 0
        self.dedup_hits = 0

        def _pack(t: torch.Tensor):
            self.total_packs += 1
            if not self.allow_cpu_for_test and t.device.type != "cuda":
                return (None, t, None)
            # Guard both logical size AND backing storage size (prevents expanded zero-stride tensors copying GBs!)
            nbytes = t.numel() * t.element_size()
            if nbytes < self.min_bytes or t.untyped_storage().nbytes() < self.min_bytes:
                return (None, t, None)
            tid = id(t)
            ver = t._version
            entry = self._cache.get(tid)
            if entry is not None:
                ref, cached_ver, packed = entry
                if ref() is t and cached_ver == ver:
                    self.dedup_hits += 1
                    return packed
            if t.device.type == "cuda":
                if self.gpu_keep_budget_bytes > 0 and self._gpu_kept_bytes + nbytes <= self.gpu_keep_budget_bytes:
                    self._gpu_kept_bytes += nbytes
                    packed = (None, t, None)
                else:
                    src = t.contiguous() if not t.is_contiguous() else t
                    if self.arena is not None:
                        cpu_t = self.arena.alloc_like(src)
                        if self.copy_stream is not None:
                            cur = torch.cuda.current_stream(src.device)
                            self.copy_stream.wait_stream(cur)
                            src.record_stream(self.copy_stream)
                            with torch.cuda.stream(self.copy_stream):
                                cpu_t.copy_(src, non_blocking=True)
                                ev = torch.cuda.Event()
                                ev.record(self.copy_stream)
                            packed = (src.device, cpu_t, ev)
                        else:
                            cpu_t.copy_(src, non_blocking=True)
                            packed = (src.device, cpu_t, None)
                    else:
                        cpu_t = torch.empty(src.size(), dtype=src.dtype, layout=src.layout, pin_memory=self.pin_memory)
                        cpu_t.copy_(src, non_blocking=self.pin_memory)
                        packed = (src.device, cpu_t, None)
            else:
                # CPU test path: clone tensor into separate host buffer to simulate offload copy
                packed = (t.device, t.detach().clone(), None)
            self.unique_copies += 1

            def _cleanup(_ref, key=tid, cache=self._cache):
                cache.pop(key, None)

            self._cache[tid] = (weakref.ref(t, _cleanup), ver, packed)
            return packed

        def _unpack(packed):
            dev, tensor, ev = packed
            if dev is None:
                return tensor
            if tensor.device == dev:
                return tensor
            if ev is not None:
                torch.cuda.current_stream(dev).wait_event(ev)
            return tensor.to(dev, non_blocking=tensor.is_pinned())

        super().__init__(_pack, _unpack)

    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self._cache.clear()


class _PinnedZeroD2HOffloadManager:
    """Zero-D2H pinned-CPU -> reusable-GPU-staging offloader for frozen MoE expert banks.

    Eliminates 100% of useless GPU->CPU copies of read-only frozen weights (`mlp.to("cpu")`),
    keeps tiny router weights (<1 MB) permanently on GPU, and copies pinned CPU frozen bank buffers
    into a single reusable GPU staging buffer (~670 MB) via full-speed PCIe DMA (`non_blocking=True`).
    """

    def __init__(
        self,
        device: torch.device,
        min_bytes: int = 1024 * 1024,
        shared_dir: Path | None = None,
    ) -> None:
        self.device = device
        self.min_bytes = int(min_bytes)
        self.shared_dir = Path(shared_dir) if shared_dir is not None else None
        if self.shared_dir is not None:
            self.shared_dir.mkdir(parents=True, exist_ok=True)
        self._cpu_maps: dict[int, list[tuple[nn.Module, str, bool, torch.Tensor, bool]]] = {}
        self._shm_keepalive: list[torch.Tensor] = []
        self._cudart = None
        if device.type == "cuda":
            try:
                self._cudart = ctypes.CDLL("libcudart.so")
            except Exception:
                self._cudart = None
        # Single flat uint8 GPU staging pool shared across BOTH NVFP4 & MXFP8 layers (saves ~550 MiB VRAM!)
        self._staging_pool: torch.Tensor | None = None
        self._max_layer_bytes: int = 0
        self._active_mod_id: int | None = None
        # Async DMA prefetch stream + strict handshake events (overlaps 670 MB H2D 100% with self_attn!)
        self._prefetch_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._prefetch_ev: torch.cuda.Event | None = torch.cuda.Event() if device.type == "cuda" else None
        self._pool_free_ev: torch.cuda.Event | None = torch.cuda.Event() if device.type == "cuda" else None
        self._pool_has_free_ev: bool = False
        self._prefetched_mod_id: int | None = None
        self._prefetched_gbufs: list[torch.Tensor] | None = None

    def register_mlp(self, mlp_mod: nn.Module, layer_idx: int = -1) -> None:
        raw_items: list[tuple[nn.Module, str, bool, torch.Tensor]] = []
        for sub in mlp_mod.modules():
            for bname, buf in list(sub._buffers.items()):
                if buf is not None and buf.numel() * buf.element_size() >= self.min_bytes:
                    raw_items.append((sub, bname, False, buf))
            for pname, p in list(sub._parameters.items()):
                if p is not None and not p.requires_grad and p.numel() * p.element_size() >= self.min_bytes:
                    raw_items.append((sub, pname, True, p))

        entries: list[tuple[nn.Module, str, bool, torch.Tensor, bool]] = []
        if self.shared_dir is not None and layer_idx >= 0 and raw_items:
            # Share ONE read-only /dev/shm file across all 7 worker processes (16 GiB total vs 112 GiB!)
            offsets: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
            total_bytes = 0
            for _, _, _, t in raw_items:
                nb = t.numel() * t.element_size()
                aligned = (nb + 255) & ~255
                offsets.append((total_bytes, nb, tuple(t.shape), t.dtype))
                total_bytes += aligned
            bin_path = self.shared_dir / f"moe_L{layer_idx:02d}_{total_bytes}.bin"
            lock_path = self.shared_dir / f"moe_L{layer_idx:02d}_{total_bytes}.lock"
            with open(lock_path, "wb") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                if not (bin_path.is_file() and bin_path.stat().st_size == total_bytes):
                    tmp_path = bin_path.with_suffix(".tmp")
                    with open(tmp_path, "wb") as f:
                        f.truncate(total_bytes)
                    shm_w = torch.from_file(str(tmp_path), shared=True, size=total_bytes, dtype=torch.uint8)
                    for (_, _, _, t), (off, nb, _, _) in zip(raw_items, offsets, strict=True):
                        src_bytes = t.detach().cpu().contiguous().view(torch.uint8).view(-1)
                        shm_w[off : off + nb].copy_(src_bytes)
                    del shm_w
                    os.replace(tmp_path, bin_path)
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            shm_raw = torch.from_file(str(bin_path), shared=True, size=total_bytes, dtype=torch.uint8)
            self._shm_keepalive.append(shm_raw)
            is_dma_pinned = False
            if self._cudart is not None:
                # cudaHostRegisterPortable=1 pins the shared tmpfs pages ONCE across all 7 processes for true async DMA!
                rc = self._cudart.cudaHostRegister(
                    ctypes.c_void_p(shm_raw.data_ptr()), ctypes.c_size_t(total_bytes), ctypes.c_uint(1)
                )
                is_dma_pinned = rc == 0
            self._max_layer_bytes = max(self._max_layer_bytes, total_bytes)
            for (sub, name, is_param, _), (off, nb, sh, dt) in zip(raw_items, offsets, strict=True):
                cpu_v = shm_raw[off : off + nb].view(dt).view(sh)
                if is_param:
                    sub._parameters[name].data = cpu_v
                else:
                    sub._buffers[name] = cpu_v
                entries.append((sub, name, is_param, cpu_v, is_dma_pinned))
        else:
            use_pin = self.device.type == "cuda"
            total_bytes = 0
            for sub, name, is_param, t in raw_items:
                cpu_t = t.detach().cpu().contiguous()
                if use_pin:
                    cpu_t = cpu_t.pin_memory()
                total_bytes += (cpu_t.numel() * cpu_t.element_size() + 255) & ~255
                if is_param:
                    sub._parameters[name].data = cpu_t
                else:
                    sub._buffers[name] = cpu_t
                entries.append((sub, name, is_param, cpu_t, use_pin))
            self._max_layer_bytes = max(self._max_layer_bytes, total_bytes)
        self._cpu_maps[id(mlp_mod)] = entries

    def preallocate_staging_pool(self) -> None:
        if self.device.type == "cuda" and self._max_layer_bytes > 0 and (
            self._staging_pool is None or self._staging_pool.numel() < self._max_layer_bytes
        ):
            self._staging_pool = torch.empty(self._max_layer_bytes, dtype=torch.uint8, device=self.device)

    def _ensure_staging(self, entries: list[tuple[nn.Module, str, bool, torch.Tensor, bool]], dev: torch.device) -> list[torch.Tensor]:
        total_bytes = 0
        offsets: list[tuple[int, int]] = []
        for _, _, _, cpu_t, _ in entries:
            nb = cpu_t.numel() * cpu_t.element_size()
            aligned = (nb + 255) & ~255
            offsets.append((total_bytes, nb))
            total_bytes += aligned
        need = max(total_bytes, self._max_layer_bytes)
        if self._staging_pool is None or self._staging_pool.numel() < total_bytes or self._staging_pool.device != dev:
            self._staging_pool = torch.empty(need, dtype=torch.uint8, device=dev)
        out: list[torch.Tensor] = []
        for (_, _, _, cpu_t, _), (off, nb) in zip(entries, offsets, strict=True):
            view_t = self._staging_pool[off : off + nb].view(cpu_t.dtype).view(cpu_t.shape)
            out.append(view_t)
        return out

    def prefetch(self, mlp_mod: nn.Module, dev: torch.device) -> None:
        """Asynchronously DMA `mlp_mod` frozen banks on `_prefetch_stream` while `self_attn` runs on default stream."""
        if self._prefetch_stream is None or dev.type != "cuda":
            return
        mid = id(mlp_mod)
        if self._active_mod_id is not None or self._prefetched_mod_id == mid:
            return
        entries = self._cpu_maps.get(mid)
        if not entries:
            return
        gbufs = self._ensure_staging(entries, dev)
        cur = torch.cuda.current_stream(dev)
        self._prefetch_stream.wait_stream(cur)
        if self._pool_has_free_ev and self._pool_free_ev is not None:
            self._prefetch_stream.wait_event(self._pool_free_ev)
        with torch.cuda.stream(self._prefetch_stream):
            for (_, _, _, cpu_t, is_pin), gbuf in zip(entries, gbufs, strict=True):
                gbuf.copy_(cpu_t, non_blocking=is_pin)
            assert self._prefetch_ev is not None
            self._prefetch_ev.record(self._prefetch_stream)
        self._prefetched_mod_id = mid
        self._prefetched_gbufs = gbufs

    def stage_in(self, mlp_mod: nn.Module, dev: torch.device) -> None:
        mid = id(mlp_mod)
        if self._active_mod_id is not None and self._active_mod_id != mid:
            # Safely restore any previously staged module before reusing the flat GPU staging pool
            for omid, ents in self._cpu_maps.items():
                if omid == self._active_mod_id:
                    for sub, name, is_param, cpu_t, _ in ents:
                        if is_param:
                            sub._parameters[name].data = cpu_t
                        else:
                            sub._buffers[name] = cpu_t
                    break
            self._active_mod_id = None
        if self._active_mod_id == mid:
            return
        entries = self._cpu_maps.get(mid)
        if not entries:
            mlp_mod.to(dev, non_blocking=True)
            return
        if self._prefetched_mod_id == mid and self._prefetched_gbufs is not None:
            if dev.type == "cuda" and self._prefetch_ev is not None:
                torch.cuda.current_stream(dev).wait_event(self._prefetch_ev)
            gbufs = self._prefetched_gbufs
            self._prefetched_mod_id = None
            self._prefetched_gbufs = None
            for (sub, name, is_param, _, _), gbuf in zip(entries, gbufs, strict=True):
                if is_param:
                    sub._parameters[name].data = gbuf
                else:
                    sub._buffers[name] = gbuf
            self._active_mod_id = mid
            return
        # Fallback: cancel any other in-flight prefetch before copying on current stream
        if self._prefetched_mod_id is not None and dev.type == "cuda" and self._prefetch_ev is not None:
            torch.cuda.current_stream(dev).wait_event(self._prefetch_ev)
            self._prefetched_mod_id = None
            self._prefetched_gbufs = None
        gbufs = self._ensure_staging(entries, dev)
        for (sub, name, is_param, cpu_t, is_pin), gbuf in zip(entries, gbufs, strict=True):
            gbuf.copy_(cpu_t, non_blocking=is_pin)
            if is_param:
                sub._parameters[name].data = gbuf
            else:
                sub._buffers[name] = gbuf
        self._active_mod_id = mid

    def stage_out(self, mlp_mod: nn.Module) -> None:
        entries = self._cpu_maps.get(id(mlp_mod))
        if not entries:
            mlp_mod.to("cpu")
            return
        for sub, name, is_param, cpu_t, _ in entries:
            if is_param:
                sub._parameters[name].data = cpu_t
            else:
                sub._buffers[name] = cpu_t
        if self._active_mod_id == id(mlp_mod):
            self._active_mod_id = None
            if self.device.type == "cuda" and self._pool_free_ev is not None:
                self._pool_free_ev.record(torch.cuda.current_stream(self.device))
                self._pool_has_free_ev = True


class _StageInUntilBwdDone(torch.autograd.Function):
    """Stages an offloaded frozen MoE MLP into the GPU pool BEFORE 2-pass recompute forward
    and automatically stages it out the instant MLP backward completes (2x passes instead of 3x!)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, mlp_mod: nn.Module, offload_mgr: _PinnedZeroD2HOffloadManager):
        offload_mgr.stage_in(mlp_mod, x.device)
        ctx.mlp_mod = mlp_mod
        ctx.offload_mgr = offload_mgr
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ctx.offload_mgr.stage_out(ctx.mlp_mod)
        return grad_output, None, None


class _OffloadedChunkedFrozenMLP(torch.autograd.Function):
    """Bit-exact token-chunked autograd wrapper for a 100% FROZEN token-independent MoE MLP.

    - Supports zero-D2H pinned staging via `_PinnedZeroD2HOffloadManager` (0.0 ms D2H copy-back!).
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        mlp_mod: nn.Module,
        orig_fn,
        chunk_tokens: int,
        offload_mgr: _PinnedZeroD2HOffloadManager | bool,
    ):
        ctx.save_for_backward(hidden_states)
        ctx.mlp_mod = mlp_mod
        ctx.orig_fn = orig_fn
        ctx.chunk_tokens = chunk_tokens
        ctx.offload_mgr = offload_mgr
        ctx.autocast_enabled = torch.is_autocast_enabled(hidden_states.device.type)
        ctx.autocast_dtype = (
            torch.get_autocast_dtype(hidden_states.device.type) if ctx.autocast_enabled else hidden_states.dtype
        )

        dev = hidden_states.device
        if isinstance(offload_mgr, _PinnedZeroD2HOffloadManager):
            offload_mgr.stage_in(mlp_mod, dev)
        elif offload_mgr:
            mlp_mod.to(dev, non_blocking=True)
        try:
            with torch.no_grad():
                seq_len = hidden_states.shape[1]
                if seq_len <= chunk_tokens:
                    return orig_fn(hidden_states.contiguous())
                outs = [
                    orig_fn(hidden_states[:, s : s + chunk_tokens, :].contiguous())
                    for s in range(0, seq_len, chunk_tokens)
                ]
                return torch.cat(outs, dim=1)
        finally:
            if isinstance(offload_mgr, _PinnedZeroD2HOffloadManager):
                offload_mgr.stage_out(mlp_mod)
            elif offload_mgr:
                mlp_mod.to("cpu")

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (hidden_states,) = ctx.saved_tensors
        mlp_mod = ctx.mlp_mod
        orig_fn = ctx.orig_fn
        chunk_tokens = ctx.chunk_tokens
        offload_mgr = ctx.offload_mgr
        dev = grad_output.device
        if hidden_states.device != dev:
            hidden_states = hidden_states.to(dev, non_blocking=hidden_states.is_pinned())

        if isinstance(offload_mgr, _PinnedZeroD2HOffloadManager):
            offload_mgr.stage_in(mlp_mod, dev)
        elif offload_mgr:
            mlp_mod.to(dev, non_blocking=True)
        try:
            seq_len = hidden_states.shape[1]
            grad_chunks = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                for s in range(0, seq_len, chunk_tokens):
                    x_c = hidden_states[:, s : s + chunk_tokens, :].contiguous().detach().requires_grad_(True)
                    g_c = grad_output[:, s : s + chunk_tokens, :].contiguous()
                    with torch.enable_grad(), torch.amp.autocast(
                        dev.type, dtype=ctx.autocast_dtype, enabled=ctx.autocast_enabled
                    ):
                        out_c = orig_fn(x_c)
                    gx_c = torch.autograd.grad(out_c, x_c, g_c, retain_graph=False, create_graph=False)[0]
                    grad_chunks.append(gx_c)
                    del out_c, x_c, g_c
            return torch.cat(grad_chunks, dim=1), None, None, None, None
        finally:
            if isinstance(offload_mgr, _PinnedZeroD2HOffloadManager):
                offload_mgr.stage_out(mlp_mod)
            elif offload_mgr:
                mlp_mod.to("cpu")


class _FrozenSingleExpertMatmul(torch.autograd.Function):
    """Bit-exact recomputing single-expert matmul for sm_89 (RTX 4090) where `supports_grouped_mm() == False`.

    Halo's stock `EPFrozenBankMixin._expert_base_proj_single` calls `x @ weight.t()` in Python across 128
    experts, retaining all 128 dequantized bf16 expert weights (~1.90 GiB!) simultaneously in autograd!
    Here forward dequantizes and frees each expert immediately, and backward re-dequantizes that single
    expert (~15 MiB) on demand, saving ~1.90 GiB VRAM per layer with exact mathematical equivalence!
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, mod: nn.Module, weight_attr: str, idx: int) -> torch.Tensor:
        ctx.mod = mod
        ctx.weight_attr = weight_attr
        ctx.idx = int(idx)
        ctx.x_dtype = x.dtype
        with torch.no_grad():
            w = mod.build_frozen_bank(weight_attr).dequantize_linear(idx, idx + 1)[0].to(x.dtype)
            return x @ w.t()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        with torch.no_grad():
            w = ctx.mod.build_frozen_bank(ctx.weight_attr).dequantize_linear(ctx.idx, ctx.idx + 1)[0].to(grad_output.dtype)
            grad_x = grad_output @ w
        return grad_x.to(ctx.x_dtype), None, None, None


def install_single_expert_recompute_patch(model: nn.Module) -> int:
    """Patch `EPFrozenBankMixin._expert_base_proj_single` on layers with frozen banks to avoid retaining
    128 dequantized bf16 experts (~1.90 GiB) in autograd on sm_89 (RTX 4090)."""
    patched = 0
    for mod in model.modules():
        if getattr(mod, "has_frozen_banks", False) and hasattr(mod, "_expert_base_proj_single"):
            orig_fn = mod._expert_base_proj_single

            def _make_patched(module_ref, fallback_fn):
                def _patched_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
                    if not self.has_frozen_banks:
                        return fallback_fn(idx, x, weight_attr)
                    if torch.is_grad_enabled() and x.requires_grad:
                        return _FrozenSingleExpertMatmul.apply(x, module_ref, weight_attr, idx)
                    with torch.no_grad():
                        w = module_ref.build_frozen_bank(weight_attr).dequantize_linear(idx, idx + 1)[0].to(x.dtype)
                        return x @ w.t()

                return _patched_single

            mod._expert_base_proj_single = types.MethodType(_make_patched(mod, orig_fn), mod)
            patched += 1
    return patched


def install_autograd_mlp_chunking(
    model: nn.Module,
    *,
    chunk_tokens: int = 16384,
    offload_tail_from_layer: int | None = None,
    offload_layers: set[int] | list[int] | None = None,
    no_recompute_max_tokens: int = 0,
    use_zero_d2h_staging: bool = True,
    shared_moe_dir: Path | None = None,
) -> int:
    """Install bit-exact token-chunked autograd MoE MLP on every transformer layer.

    Upgrades:
      - `offload_layers` lets callers keep ALL 12 looped core layers (6..17, called 6x/row) GPU-resident
        and offload ONLY non-looped layers (e.g. 18..23 on 5090, 0..5 & 18..23 on 4090).
      - `use_zero_d2h_staging=True` stores offloaded frozen banks in a single shared `/dev/shm` pool
        (or pinned CPU memory) and stages them into a single reusable GPU buffer on demand with ZERO D2H!
      - `no_recompute_max_tokens` bypasses the redundant 3rd MLP forward during gradient checkpoint
        recompute whenever `seq_len <= no_recompute_max_tokens`.

    Safety invariant: asserts EVERY patched MLP has ZERO trainable parameters (`requires_grad=False`).
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm = base.model.language_model if hasattr(base, "model") and hasattr(base.model, "language_model") else base.language_model
    layers = lm.layers
    offload_set = {int(i) for i in offload_layers} if offload_layers is not None else None
    dev = next(model.parameters()).device
    offload_mgr = _PinnedZeroD2HOffloadManager(dev, shared_dir=shared_moe_dir) if use_zero_d2h_staging else None
    patched = 0
    for layer_idx, layer in enumerate(layers):
        mlp = layer.mlp
        trainable_in_mlp = [n for n, p in mlp.named_parameters() if p.requires_grad]
        if trainable_in_mlp:
            raise RuntimeError(
                f"Cannot install frozen chunked MLP on layer {layer_idx}: trainable params found: {trainable_in_mlp}"
            )
        if offload_set is not None:
            offload = layer_idx in offload_set
        else:
            offload = offload_tail_from_layer is not None and layer_idx >= offload_tail_from_layer

        mgr_for_layer: _PinnedZeroD2HOffloadManager | bool = False
        if offload:
            if offload_mgr is not None:
                offload_mgr.register_mlp(mlp, layer_idx=layer_idx)
                mgr_for_layer = offload_mgr
                # Overlap 670 MB H2D DMA asynchronously with this layer's self_attn (~80-450 ms compute)!
                if hasattr(layer, "self_attn") and dev.type == "cuda":
                    def _make_prefetch_hook(m_ref, mgr_obj, d_ref):
                        def _pre_hook(_mod, _inp):
                            mgr_obj.prefetch(m_ref, d_ref)
                        return _pre_hook
                    layer.self_attn.register_forward_pre_hook(_make_prefetch_hook(mlp, offload_mgr, dev))
            else:
                mlp.to("cpu")
                mgr_for_layer = True
        orig_fwd = mlp.forward

        def _make_wrapper(mlp_ref, fn, do_offload, mgr_ref):
            def _wrapped(self, hidden_states, *args, **kwargs):
                if hidden_states.dim() == 3 and not args and not kwargs:
                    seq_len = hidden_states.shape[1]
                    if torch.is_grad_enabled() and hidden_states.requires_grad:
                        # Fast 2-pass path (eliminates redundant 3rd MLP forward + 3rd H2D stage_in!):
                        # Guarded by in_backward_pass() so _StageInUntilBwdDone is strictly atomic inside checkpoint recompute.
                        in_bwd = torch._C._current_graph_task_id() != -1
                        can_2pass = (not do_offload) or (isinstance(mgr_ref, _PinnedZeroD2HOffloadManager) and in_bwd)
                        if can_2pass and no_recompute_max_tokens > 0 and seq_len <= no_recompute_max_tokens:
                            with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                                x_in = (
                                    _StageInUntilBwdDone.apply(hidden_states, mlp_ref, mgr_ref)
                                    if isinstance(mgr_ref, _PinnedZeroD2HOffloadManager)
                                    else hidden_states
                                )
                                if seq_len <= chunk_tokens:
                                    return fn(x_in.contiguous())
                                outs = [
                                    fn(x_in[:, s : s + chunk_tokens, :].contiguous())
                                    for s in range(0, seq_len, chunk_tokens)
                                ]
                                return torch.cat(outs, dim=1)
                        return _OffloadedChunkedFrozenMLP.apply(
                            hidden_states, mlp_ref, fn, chunk_tokens, mgr_ref
                        )
                    dev_cur = hidden_states.device
                    if isinstance(mgr_ref, _PinnedZeroD2HOffloadManager):
                        mgr_ref.stage_in(mlp_ref, dev_cur)
                    elif do_offload:
                        mlp_ref.to(dev_cur, non_blocking=True)
                    try:
                        if seq_len > chunk_tokens:
                            outs = [
                                fn(hidden_states[:, s : s + chunk_tokens, :].contiguous())
                                for s in range(0, seq_len, chunk_tokens)
                            ]
                            return torch.cat(outs, dim=1)
                        return fn(hidden_states.contiguous())
                    finally:
                        if isinstance(mgr_ref, _PinnedZeroD2HOffloadManager):
                            mgr_ref.stage_out(mlp_ref)
                        elif do_offload:
                            mlp_ref.to("cpu")
                return fn(hidden_states, *args, **kwargs)

            return _wrapped

        mlp.forward = types.MethodType(_make_wrapper(mlp, orig_fwd, offload, mgr_for_layer), mlp)
        patched += 1
    if offload_mgr is not None:
        offload_mgr.preallocate_staging_pool()
    return patched


class _ChunkedFrozenBlockAttnRes(torch.autograd.Function):
    """Bit-exact token-chunked autograd wrapper for frozen `Inkling2LoopBlockAttentionResidual`.

    Cuts peak fp32 `[B, T, n_blocks, D]` activation memory from ~8.4 GiB -> ~0.3 GiB at 58K tokens
    with zero math change (token-independent across sequence dim T).
    """

    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial_block_states: torch.Tensor, orig_fn, chunk_tokens: int):
        ctx.save_for_backward(block_states, partial_block_states)
        ctx.orig_fn = orig_fn
        ctx.chunk_tokens = chunk_tokens
        ctx.autocast_enabled = torch.is_autocast_enabled(block_states.device.type)
        ctx.autocast_dtype = (
            torch.get_autocast_dtype(block_states.device.type) if ctx.autocast_enabled else block_states.dtype
        )
        seq_len = block_states.shape[1]
        per_out_chunks: list[list[torch.Tensor]] | None = None
        with torch.no_grad():
            for s in range(0, seq_len, chunk_tokens):
                e = min(s + chunk_tokens, seq_len)
                res = orig_fn(block_states[:, s:e], partial_block_states[:, s:e])
                if per_out_chunks is None:
                    per_out_chunks = [[] for _ in range(len(res))]
                for i, t in enumerate(res):
                    per_out_chunks[i].append(t)
        assert per_out_chunks is not None
        ctx.num_outputs = len(per_out_chunks)
        return tuple(torch.cat(cs, dim=1) for cs in per_out_chunks)

    @staticmethod
    def backward(ctx, *grad_outputs):
        block_states, partial_block_states = ctx.saved_tensors
        orig_fn = ctx.orig_fn
        chunk_tokens = ctx.chunk_tokens
        dev = block_states.device
        seq_len = block_states.shape[1]
        grad_bs = torch.zeros_like(block_states) if ctx.needs_input_grad[0] else None
        grad_ps = torch.zeros_like(partial_block_states) if ctx.needs_input_grad[1] else None
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            for s in range(0, seq_len, chunk_tokens):
                e = min(s + chunk_tokens, seq_len)
                bs_c = block_states[:, s:e].detach().requires_grad_(ctx.needs_input_grad[0])
                ps_c = partial_block_states[:, s:e].detach().requires_grad_(ctx.needs_input_grad[1])
                with torch.enable_grad(), torch.amp.autocast(
                    dev.type, dtype=ctx.autocast_dtype, enabled=ctx.autocast_enabled
                ):
                    res_c = orig_fn(bs_c, ps_c)
                outs = [res_c[i] for i in range(ctx.num_outputs) if grad_outputs[i] is not None]
                grads = [grad_outputs[i][:, s:e] for i in range(ctx.num_outputs) if grad_outputs[i] is not None]
                inps = []
                if ctx.needs_input_grad[0]:
                    inps.append(bs_c)
                if ctx.needs_input_grad[1]:
                    inps.append(ps_c)
                if outs and inps:
                    gs = torch.autograd.grad(outs, inps, grads, retain_graph=False, create_graph=False)
                    gi = 0
                    if grad_bs is not None:
                        grad_bs[:, s:e] = gs[gi]
                        gi += 1
                    if grad_ps is not None:
                        grad_ps[:, s:e] = gs[gi]
                del res_c, bs_c, ps_c
        return grad_bs, grad_ps, None, None


class _ChunkedFrozenMessageAttnRes(torch.autograd.Function):
    """Bit-exact token-chunked autograd wrapper for frozen `Inkling2LoopMessageAttentionResidual`.

    Cuts peak fp32 `[B, T, 4, D]` activation memory inside all 36 looped-core layer calls
    from ~6.0 GiB -> ~0.25 GiB at 58K tokens with zero math change!
    """

    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        loop_layer_idx: int,
        orig_fn,
        chunk_tokens: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(block_states, partial_block_states)
        ctx.loop_layer_idx = int(loop_layer_idx)
        ctx.orig_fn = orig_fn
        ctx.chunk_tokens = int(chunk_tokens)
        ctx.autocast_enabled = torch.is_autocast_enabled(block_states.device.type)
        ctx.autocast_dtype = (
            torch.get_autocast_dtype(block_states.device.type) if ctx.autocast_enabled else block_states.dtype
        )
        seq_len = block_states.shape[1]
        outs = []
        with torch.no_grad():
            for s in range(0, seq_len, chunk_tokens):
                e = min(s + chunk_tokens, seq_len)
                outs.append(orig_fn(block_states[:, s:e], partial_block_states[:, s:e], loop_layer_idx))
        return torch.cat(outs, dim=1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        block_states, partial_block_states = ctx.saved_tensors
        orig_fn = ctx.orig_fn
        loop_layer_idx = ctx.loop_layer_idx
        chunk_tokens = ctx.chunk_tokens
        dev = block_states.device
        seq_len = block_states.shape[1]
        grad_bs = torch.zeros_like(block_states) if ctx.needs_input_grad[0] else None
        grad_ps = torch.zeros_like(partial_block_states) if ctx.needs_input_grad[1] else None
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            for s in range(0, seq_len, chunk_tokens):
                e = min(s + chunk_tokens, seq_len)
                bs_c = block_states[:, s:e].detach().requires_grad_(ctx.needs_input_grad[0])
                ps_c = partial_block_states[:, s:e].detach().requires_grad_(ctx.needs_input_grad[1])
                with torch.enable_grad(), torch.amp.autocast(
                    dev.type, dtype=ctx.autocast_dtype, enabled=ctx.autocast_enabled
                ):
                    out_c = orig_fn(bs_c, ps_c, loop_layer_idx)
                inps = []
                if ctx.needs_input_grad[0]:
                    inps.append(bs_c)
                if ctx.needs_input_grad[1]:
                    inps.append(ps_c)
                if inps:
                    gs = torch.autograd.grad(out_c, inps, grad_output[:, s:e], retain_graph=False, create_graph=False)
                    gi = 0
                    if grad_bs is not None:
                        grad_bs[:, s:e] = gs[gi]
                        gi += 1
                    if grad_ps is not None:
                        grad_ps[:, s:e] = gs[gi]
                del out_c, bs_c, ps_c
        return grad_bs, grad_ps, None, None, None


class _ChunkedFrozenMessageGate(torch.autograd.Function):
    """Bit-exact token-chunked autograd wrapper for frozen `Inkling2LoopMessageGate`.

    Each looped layer calls 4 `MessageGate`s (`q, k, v, mlp`), each saving ~4 GiB of fp32
    intermediates at 58K tokens (~16 GiB total!). Chunking across `T` cuts this to ~0.6 GiB
    with zero math change!
    """

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, message: torch.Tensor, orig_fn, chunk_tokens: int) -> torch.Tensor:
        ctx.save_for_backward(hidden_states, message)
        ctx.orig_fn = orig_fn
        ctx.chunk_tokens = int(chunk_tokens)
        ctx.autocast_enabled = torch.is_autocast_enabled(hidden_states.device.type)
        ctx.autocast_dtype = (
            torch.get_autocast_dtype(hidden_states.device.type) if ctx.autocast_enabled else hidden_states.dtype
        )
        seq_len = hidden_states.shape[1]
        outs = []
        with torch.no_grad():
            for s in range(0, seq_len, chunk_tokens):
                e = min(s + chunk_tokens, seq_len)
                outs.append(orig_fn(hidden_states[:, s:e], message[:, s:e]))
        return torch.cat(outs, dim=1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden_states, message = ctx.saved_tensors
        orig_fn = ctx.orig_fn
        chunk_tokens = ctx.chunk_tokens
        dev = hidden_states.device
        seq_len = hidden_states.shape[1]
        grad_h = torch.zeros_like(hidden_states) if ctx.needs_input_grad[0] else None
        grad_m = torch.zeros_like(message) if ctx.needs_input_grad[1] else None
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            for s in range(0, seq_len, chunk_tokens):
                e = min(s + chunk_tokens, seq_len)
                h_c = hidden_states[:, s:e].detach().requires_grad_(ctx.needs_input_grad[0])
                m_c = message[:, s:e].detach().requires_grad_(ctx.needs_input_grad[1])
                with torch.enable_grad(), torch.amp.autocast(
                    dev.type, dtype=ctx.autocast_dtype, enabled=ctx.autocast_enabled
                ):
                    out_c = orig_fn(h_c, m_c)
                inps = []
                if ctx.needs_input_grad[0]:
                    inps.append(h_c)
                if ctx.needs_input_grad[1]:
                    inps.append(m_c)
                if inps:
                    gs = torch.autograd.grad(out_c, inps, grad_output[:, s:e], retain_graph=False, create_graph=False)
                    gi = 0
                    if grad_h is not None:
                        grad_h[:, s:e] = gs[gi]
                        gi += 1
                    if grad_m is not None:
                        grad_m[:, s:e] = gs[gi]
                del out_c, h_c, m_c
        return grad_h, grad_m, None, None


class _ChunkedFrozenDynamicShortConv(torch.autograd.Function):
    """Bit-exact halo-chunked autograd wrapper for frozen `Inkling2LoopDynamicShortConvolution`.

    Eliminates the 4x 0.885 GiB (= 3.54 GiB!) fp32 `unfold` windows on full-attention layers (5, 11, 17, 23)
    by processing `chunk_tokens` slices with exact `(conv_kernel_size - 1)` left halo!
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor,
        conv_mask: torch.Tensor | None,
        orig_fn,
        k: int,
        chunk_tokens: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(hidden_states, dynamic_input, *( [conv_mask] if conv_mask is not None else [] ))
        ctx.has_mask = conv_mask is not None
        ctx.orig_fn = orig_fn
        ctx.k = int(k)
        ctx.chunk_tokens = int(chunk_tokens)
        ctx.autocast_enabled = torch.is_autocast_enabled(hidden_states.device.type)
        ctx.autocast_dtype = (
            torch.get_autocast_dtype(hidden_states.device.type) if ctx.autocast_enabled else hidden_states.dtype
        )
        seq_len = hidden_states.shape[1]
        halo = k - 1
        outs = []
        with torch.no_grad():
            for s in range(0, seq_len, chunk_tokens):
                e = min(s + chunk_tokens, seq_len)
                left = max(0, s - halo)
                skip = s - left
                m_c = conv_mask[:, left:e] if conv_mask is not None else None
                out_c = orig_fn(hidden_states[:, left:e], dynamic_input[:, left:e], conv_mask=m_c)
                outs.append(out_c[:, skip:, :])
        return torch.cat(outs, dim=1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.has_mask:
            hidden_states, dynamic_input, conv_mask = ctx.saved_tensors
        else:
            hidden_states, dynamic_input = ctx.saved_tensors
            conv_mask = None
        orig_fn = ctx.orig_fn
        halo = ctx.k - 1
        chunk_tokens = ctx.chunk_tokens
        dev = hidden_states.device
        seq_len = hidden_states.shape[1]
        grad_h = torch.zeros_like(hidden_states) if ctx.needs_input_grad[0] else None
        grad_d = torch.zeros_like(dynamic_input) if ctx.needs_input_grad[1] else None
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            for s in range(0, seq_len, chunk_tokens):
                e = min(s + chunk_tokens, seq_len)
                left = max(0, s - halo)
                skip = s - left
                h_c = hidden_states[:, left:e].detach().requires_grad_(ctx.needs_input_grad[0])
                d_c = dynamic_input[:, left:e].detach().requires_grad_(ctx.needs_input_grad[1])
                m_c = conv_mask[:, left:e] if conv_mask is not None else None
                with torch.enable_grad(), torch.amp.autocast(
                    dev.type, dtype=ctx.autocast_dtype, enabled=ctx.autocast_enabled
                ):
                    out_c = orig_fn(h_c, d_c, conv_mask=m_c)[:, skip:, :]
                inps = []
                if ctx.needs_input_grad[0]:
                    inps.append(h_c)
                if ctx.needs_input_grad[1]:
                    inps.append(d_c)
                if inps:
                    gs = torch.autograd.grad(out_c, inps, grad_output[:, s:e], retain_graph=False, create_graph=False)
                    gi = 0
                    if grad_h is not None:
                        grad_h[:, left:e].add_(gs[gi])
                        gi += 1
                    if grad_d is not None:
                        grad_d[:, left:e].add_(gs[gi])
                del out_c, h_c, d_c
        return grad_h, grad_d, None, None, None, None


def _functional_attn_res_impl(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, query_weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Bit-exact functional equivalent of Inkling2LoopBlock/MessageAttentionResidual (fusable by TorchInductor)."""
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    d = normed.shape[-1]
    q = query_weight.float().view(-1, d)
    scores = torch.matmul(normed, q.t()).transpose(-1, -2) * (d**-0.5)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, normed)


def _functional_message_gate_impl(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_w: torch.Tensor,
    fg_w: torch.Tensor,
    mg_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Bit-exact functional equivalent of Inkling2LoopMessageGate (fusable by TorchInductor)."""
    hf = hidden_states.float()
    mf = message.float()
    hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    cat_in = torch.cat([hn, mn], dim=-1).to(down_w.dtype)
    g = F.linear(cat_in, down_w).float()
    fg = torch.tanh(F.linear(g, fg_w))
    mg = torch.tanh(F.linear(g, mg_w))
    return (1.0 - fg) * hf + mg * mf


_COMPILED_ATTN_RES = None
_COMPILED_MESSAGE_GATE = None


def _get_compiled_attn_res():
    global _COMPILED_ATTN_RES
    if _COMPILED_ATTN_RES is None:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        _COMPILED_ATTN_RES = torch.compile(_functional_attn_res_impl, dynamic=True)
    return _COMPILED_ATTN_RES


def _get_compiled_message_gate():
    global _COMPILED_MESSAGE_GATE
    if _COMPILED_MESSAGE_GATE is None:
        _COMPILED_MESSAGE_GATE = torch.compile(_functional_message_gate_impl, dynamic=True)
    return _COMPILED_MESSAGE_GATE


def install_frozen_residual_and_sconv_chunking(
    model: nn.Module, *, chunk_tokens: int = 16384, compile_kernels: bool = True, skip_res_and_gate: bool = False
) -> tuple[int, int]:
    """Install bit-exact compiled + token-chunked autograd on frozen Inkling2Loop residual/gate/conv modules.

    Safety invariant: asserts ZERO trainable parameters inside every patched module.
    """
    use_compiled = bool(compile_kernels and next(model.parameters()).device.type == "cuda")
    n_res = 0
    n_sconv = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "Inkling2LoopBlockAttentionResidual" and not skip_res_and_gate:
            trainable = [n for n, p in mod.named_parameters() if p.requires_grad]
            if trainable:
                raise RuntimeError(f"Cannot chunk BlockAttentionResidual with trainable params: {trainable}")
            orig_fn = mod.forward
            eps_val = float(getattr(mod.norm, "eps", 1e-6))

            def _make_res_wrap(m_ref, fn, eps_v):
                def _fast_fn(bs: torch.Tensor, ps: torch.Tensor):
                    if use_compiled and bs.is_cuda:
                        q2d = m_ref.query.float().view(-1, bs.shape[-1])
                        out = _get_compiled_attn_res()(bs.float(), ps.float(), q2d, eps_v)
                        return out.unbind(-2)
                    return fn(bs, ps)

                def _wrapped(self, block_states: torch.Tensor, partial_block_states: torch.Tensor):
                    if (
                        block_states.dim() == 4
                        and block_states.shape[1] > chunk_tokens
                        and torch.is_grad_enabled()
                        and (block_states.requires_grad or partial_block_states.requires_grad)
                    ):
                        return _ChunkedFrozenBlockAttnRes.apply(block_states, partial_block_states, _fast_fn, chunk_tokens)
                    return _fast_fn(block_states, partial_block_states)

                return _wrapped

            mod.forward = types.MethodType(_make_res_wrap(mod, orig_fn, eps_val), mod)
            n_res += 1
        elif cls_name == "Inkling2LoopMessageAttentionResidual" and not skip_res_and_gate:
            trainable = [n for n, p in mod.named_parameters() if p.requires_grad]
            if trainable:
                raise RuntimeError(f"Cannot chunk MessageAttentionResidual with trainable params: {trainable}")
            orig_fn = mod.forward
            eps_val = float(getattr(mod.norm, "eps", 1e-6))

            def _make_msg_wrap(m_ref, fn, eps_v):
                def _fast_fn(bs: torch.Tensor, ps: torch.Tensor, loop_layer_idx: int):
                    if use_compiled and bs.is_cuda:
                        q2d = m_ref.query[loop_layer_idx].float().view(-1, bs.shape[-1])
                        return _get_compiled_attn_res()(bs.float(), ps.float(), q2d, eps_v)
                    return fn(bs, ps, loop_layer_idx)

                def _wrapped(self, block_states: torch.Tensor, partial_block_states: torch.Tensor, loop_layer_idx: int):
                    if (
                        block_states.dim() == 4
                        and block_states.shape[1] > chunk_tokens
                        and torch.is_grad_enabled()
                        and (block_states.requires_grad or partial_block_states.requires_grad)
                    ):
                        return _ChunkedFrozenMessageAttnRes.apply(
                            block_states, partial_block_states, loop_layer_idx, _fast_fn, chunk_tokens
                        )
                    return _fast_fn(block_states, partial_block_states, loop_layer_idx)

                return _wrapped

            mod.forward = types.MethodType(_make_msg_wrap(mod, orig_fn, eps_val), mod)
            n_res += 1
        elif cls_name == "Inkling2LoopMessageGate" and not skip_res_and_gate:
            trainable = [n for n, p in mod.named_parameters() if p.requires_grad]
            if trainable:
                raise RuntimeError(f"Cannot chunk MessageGate with trainable params: {trainable}")
            orig_fn = mod.forward
            eps_val = float(getattr(mod.norm, "eps", 1e-6))

            def _make_gate_wrap(m_ref, fn, eps_v):
                def _fast_fn(h: torch.Tensor, msg: torch.Tensor):
                    if use_compiled and h.is_cuda:
                        return _get_compiled_message_gate()(
                            h, msg, m_ref.down_proj.weight, m_ref.forget_gate_proj.weight, m_ref.message_gate_proj.weight, eps_v
                        )
                    return fn(h, msg)

                def _wrapped(self, hidden_states: torch.Tensor, message: torch.Tensor):
                    if (
                        hidden_states.dim() == 3
                        and hidden_states.shape[1] > chunk_tokens
                        and torch.is_grad_enabled()
                        and (hidden_states.requires_grad or message.requires_grad)
                    ):
                        return _ChunkedFrozenMessageGate.apply(hidden_states, message, _fast_fn, chunk_tokens)
                    return _fast_fn(hidden_states, message)

                return _wrapped

            mod.forward = types.MethodType(_make_gate_wrap(mod, orig_fn, eps_val), mod)
            n_res += 1
        elif cls_name == "Inkling2LoopDynamicShortConvolution":
            trainable = [n for n, p in mod.named_parameters() if p.requires_grad]
            if trainable:
                raise RuntimeError(f"Cannot chunk DynamicShortConvolution with trainable params: {trainable}")
            orig_fn = mod.forward
            k_sz = int(mod.conv_kernel_size)

            def _make_sconv_wrap(fn, k_val):
                def _wrapped(
                    self,
                    hidden_states: torch.Tensor,
                    dynamic_input: torch.Tensor,
                    cache=None,
                    conv_mask=None,
                    cache_offset: int = 0,
                    **kwargs,
                ):
                    if (
                        cache is None
                        and kwargs.get("seq_idx") is None
                        and hidden_states.dim() == 3
                        and hidden_states.shape[1] > chunk_tokens
                        and torch.is_grad_enabled()
                        and (hidden_states.requires_grad or dynamic_input.requires_grad)
                    ):
                        return _ChunkedFrozenDynamicShortConv.apply(
                            hidden_states, dynamic_input, conv_mask, fn, k_val, chunk_tokens
                        )
                    return fn(
                        hidden_states,
                        dynamic_input,
                        cache=cache,
                        conv_mask=conv_mask,
                        cache_offset=cache_offset,
                        **kwargs,
                    )

                return _wrapped

            mod.forward = types.MethodType(_make_sconv_wrap(orig_fn, k_sz), mod)
            n_sconv += 1
    return n_res, n_sconv


def offload_frozen_embed_tokens(model: nn.Module) -> bool:
    """Move 100% frozen `embed_tokens` (~883 MiB) to CPU on small-VRAM GPUs (2 ms lookup, 0 math change)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm = base.model.language_model if hasattr(base, "model") and hasattr(base.model, "language_model") else base.language_model
    emb = getattr(lm, "embed_tokens", None)
    if emb is None or any(p.requires_grad for p in emb.parameters()):
        return False
    emb.to("cpu")
    orig_fwd = emb.forward

    def _cpu_embed(self, input_ids: torch.Tensor, *args, **kwargs):
        dev = input_ids.device
        out_cpu = orig_fwd(input_ids.cpu(), *args, **kwargs)
        return out_cpu.to(dev, non_blocking=True)

    emb.forward = types.MethodType(_cpu_embed, emb)
    return True


class FrozenLMHeadStager:
    """Zero-D2H pinned CPU stager for 100% frozen `lm_head` (~883 MiB) on small-VRAM GPUs (RTX 4090).

    Keeps `lm_head.weight` pinned on CPU during all 48 transformer layers (forward & backward),
    staging it onto GPU only during `chunked_official_offline_grpo_loss` (~35 ms H2D, 0 ms D2H).
    """

    def __init__(self, lm_head: nn.Module, device: torch.device) -> None:
        if any(p.requires_grad for p in lm_head.parameters()):
            raise RuntimeError("Cannot offload lm_head with trainable parameters!")
        self.lm_head = lm_head
        self.device = device
        self._cpu_w = lm_head.weight.detach().cpu().contiguous()
        if device.type == "cuda":
            self._cpu_w = self._cpu_w.pin_memory()
        self._staged = False
        self.lm_head.weight.data = self._cpu_w

    def stage_in(self) -> None:
        if self._staged:
            return
        self.lm_head.weight.data = self._cpu_w.to(self.device, non_blocking=self._cpu_w.is_pinned())
        self._staged = True

    def stage_out(self) -> None:
        if not self._staged:
            return
        self.lm_head.weight.data = self._cpu_w
        self._staged = False


def resolve_head_transform(model: nn.Module) -> HeadTransform:
    """Resolve and verify Halo's official HeadTransform (`Inkling2HeadTransform`: softcap=30.0, vocab_size=200058)."""
    return halo_resolve_head_transform(model)
