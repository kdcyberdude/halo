"""Episode reward and group advantages. Success dominates: the worst success (1 - r_cap = 0.5) is above the best
failure (r_partial = 0.2). Among successes, fewer steps, tool calls, generated tokens and tool errors score higher.
A failure gets no speed term, so a fast wrong `done` never outranks a slow failure.

build_grpo's constants (0.03 per turn, cap 0.4) hit the cap at 13 turns; RecallBench v3 episodes run 60-165 turns, so
every success would score the same 0.60. The defaults in config.py spread the cap over ~150 steps instead."""
from __future__ import annotations

import math
import re

STD_EPS = 1e-4  # as Halo's z_norm (halo/trainers/grpo/objective/advantages.py)
_PARTIAL = re.compile(r"partial=([0-9.]+)")
_COLLATERAL = re.compile(r"collateral=\[(.*?)\]")


def partial_credit(detail: str) -> float:
    """The grader's partial credit in [0, 1]; 0 when it reports collateral damage or no credit."""
    m = _PARTIAL.search(detail or "")
    c = _COLLATERAL.search(detail or "")
    if not m or (c and c.group(1).strip()):
        return 0.0
    return min(1.0, max(0.0, float(m.group(1))))


def episode_reward(ep: dict, cfg) -> float:
    """ep: an index record of buffer.EpisodeStore (success, n_turns, n_tool_calls, gen_tokens, n_tool_errors,
    grade_detail, condition, par_turns)."""
    if not ep["success"]:
        return round(cfg.r_partial * partial_credit(ep.get("grade_detail", "")), 4)
    cost = (cfg.r_turn * ep["n_turns"] + cfg.r_tool_call * ep["n_tool_calls"] + cfg.r_ktok * ep["gen_tokens"] / 1000
            + cfg.r_tool_error * ep["n_tool_errors"])
    return round(1.0 + fast_bonus(ep, cfg) - min(cfg.r_cap, cost), 4)


def fast_bonus(ep: dict, cfg) -> float:
    """A solved warm episode's bonus for being near its par (the ideal replay plan's turns + 1): all of r_fast at or
    under par, falling with log(turns / par) to nothing at r_fast_span x par. A step at par paid no long-1 episode
    (0 of 123 solved warm episodes within twice par), so nothing rewarded getting closer to the replay plan."""
    par = ep.get("par_turns")
    if ep["condition"] != "warm" or not par:
        return 0.0
    span = getattr(cfg, "r_fast_span", 0) or 0
    if span <= 1:
        return cfg.r_fast if ep["n_turns"] <= par else 0.0
    over = math.log(max(1.0, ep["n_turns"] / par)) / math.log(span)
    return cfg.r_fast * max(0.0, 1.0 - over)


def z_norm(rewards: list[float], std_floor: float = 0.0) -> list[float]:
    """(r - mean) / (sample std + eps): Halo's `z_norm`, so a group built here gets the advantages Halo would give
    the same rewards (runs/train/tests/test_halo_stream.py checks it against Halo's function)."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / (n - 1)) if n > 1 else 0.0
    return [(r - mean) / (max(std, std_floor) + STD_EPS) for r in rewards]


def group_advantages(eps: list[dict], cfg) -> tuple[list[float] | None, str]:
    """Advantages for one group (rollouts of one task instance under one condition and hint state), or (None, why)
    when the group carries no usable signal."""
    if len(eps) < 2:
        return None, "too_small"
    wins = sum(bool(e["success"]) for e in eps)
    rewards = [episode_reward(e, cfg) for e in eps]
    if wins == 0 and max(rewards) - min(rewards) < cfg.min_spread:
        return None, "all_fail"
    if wins == len(eps) and not cfg.keep_all_pass:
        return None, "all_pass"
    if max(rewards) - min(rewards) < cfg.min_spread:
        return None, "no_spread"
    # extra.adv_std_floor: a group whose rewards barely differ (all solved, a few turns apart) gets small advantages,
    # not full-size ones. extra.solved_never_negative: a solved rollout is never pushed down for being slower than
    # its group (owner, Dec 7: a solve is a solve); its advantage is floored at 0.
    extra = getattr(cfg, "extra", None) or {}
    adv = [max(-cfg.adv_clip, min(cfg.adv_clip, a)) for a in z_norm(rewards, float(extra.get("adv_std_floor", 0.0)))]
    if extra.get("solved_never_negative"):
        adv = [max(0.0, a) if e["success"] else a for e, a in zip(eps, adv)]
    return adv, "ok"
