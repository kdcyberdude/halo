#!/usr/bin/env python3
"""One screen about a two-job run, read from the backed-up copy of the rollout side's run directory
(runs/train/hf_backup_loop.sh): episodes, solve rates, rewards, curriculum, throughput, both GPUs, rounds, policies.
    python3 runs/train/hf_status.py runs/long/long-1/rollout [--alerts]
--alerts prints only lines that start with ALERT (for a monitor) and nothing when all is well."""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path


def rows(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def series(path: Path) -> dict[str, list[tuple[float, float, int]]]:
    tags = defaultdict(list)
    for r in rows(path):
        tags[r["tag"]].append((r["t"], r["value"], r["step"]))
    return tags


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    run, alerts_only = Path(sys.argv[1]), "--alerts" in sys.argv
    now, out, alerts = time.time(), [], []
    last = run / ".last"
    age = now - float(last.read_text()) if last.exists() else 1e9
    if age > 1200:
        alerts.append(f"ALERT the backup copy is {age / 60:.0f} min old (job gone or ssh failing)")

    eps = rows(run / "episodes.jsonl")
    real = [e for e in eps if not e.get("error")]
    out.append(f"episodes {len(eps)} ({len(eps) - len(real)} infra errors), solved {sum(e['success'] for e in real)}")
    for cond in ("cold", "warm"):
        c = [e for e in real if e["condition"] == cond]
        recent = c[-40:]
        if c:
            out.append(f"  {cond}: {sum(e['success'] for e in c)}/{len(c)} solved; last {len(recent)}: "
                       f"{mean(e['success'] for e in recent):.2f} solve, {mean(e['n_turns'] for e in recent):.0f} turns, "
                       f"{mean(e['n_tool_calls'] for e in recent):.0f} calls, {mean(e['wall_time_s'] for e in recent):.0f} s, "
                       f"{mean(e.get('n_replays', 0) for e in recent):.1f} replays")
    for name, part in (("cloud", [e for e in real if e["seed"] < 40000]), ("box", [e for e in real if e["seed"] >= 40000])):
        hour = [e for e in part if e["t"] > now - 3600]  # box episodes carry seeds 40000+ (configs/box-rollout.yaml)
        if part:
            out.append(f"  {name}: {len(part)} episodes, {sum(e['success'] for e in part)} solved; last hour {len(hour)}, "
                       f"mean {mean(e['wall_time_s'] for e in hour):.0f} s" if hour else f"  {name}: {len(part)} episodes")
    by_v = defaultdict(list)
    for e in real:
        by_v[e["v_max"]].append(e["success"])
    out.append("  by policy version: " + ", ".join(f"v{v} {sum(s)}/{len(s)}" for v, s in sorted(by_v.items())[-8:]))
    for name, part in (("no guideline", [e for e in real if not e.get("hint")]), ("guideline", [e for e in real if e.get("hint")])):
        vs = defaultdict(list)  # the learning curve is the first line: solve rate and turns without the guideline
        for e in part:
            vs[e["v_max"]].append(e)
        out.append(f"  {name}, by version: " + ", ".join(
            f"v{v} {sum(x['success'] for x in es)}/{len(es)} ({mean(x['n_turns'] for x in es):.0f} turns)"
            for v, es in sorted(vs.items())[-6:]))
        # An episode that ran across an adapter change is a long one (mostly failures), so the newest version looks
        # worse than it is; "whole" counts only episodes that started and ended on one version.
        whole = defaultdict(list)
        for e in part:
            if e.get("v_min") == e["v_max"]:
                whole[e["v_max"]].append(e)
        out.append(f"  {name}, whole episodes on one version: " + ", ".join(
            f"v{v} {sum(x['success'] for x in es)}/{len(es)} ({mean(x['n_turns'] for x in es):.0f} turns)"
            for v, es in sorted(whole.items())[-6:]))
    ends = defaultdict(int)
    for e in real[-80:]:
        ends[e["end"]] += 1
    out.append("  last 80 endings: " + ", ".join(f"{k} {v}" for k, v in sorted(ends.items(), key=lambda kv: -kv[1])))
    hinted = [e for e in real if e.get("hint")]
    out.append(f"  hinted episodes {len(hinted)} of {len(real)}; last hour {sum(1 for e in eps if e['t'] > now - 3600)} episodes")
    if len(eps) >= 20 and mean(bool(e.get("error")) for e in eps[-20:]) > 0.3:
        alerts.append("ALERT more than 30% of the last 20 episodes are infra errors")

    loop = series(run / "tb" / "loop" / "metrics.jsonl")
    keys = ["curriculum/level", "curriculum/rolling_solve", "reward/mean", "reward/std", "throughput/episodes_per_h",
            "throughput/completion_tok_per_s", "gateway/inflight", "gateway/errors", "policy/published", "policy/serving",
            "policy/lag_versions", "policy/lag_s", "policy/stall_s", "policy/reload_failures", "episode/infra_error_share"]
    out.append("loop: " + ", ".join(f"{k.split('/', 1)[1]} {loop[k][-1][1]:.2f}" for k in keys if loop.get(k)))
    fails = loop.get("policy/reload_failures") or []
    recent = fails[-1][1] - next((v for t, v, _ in fails if t > now - 1200), fails[-1][1]) if fails else 0
    lag = loop["policy/lag_versions"][-1][1] if loop.get("policy/lag_versions") else 0
    if recent >= 4 or lag >= 2:  # a failed try costs a drain; the count is cumulative, so only its recent growth alerts
        alerts.append(f"ALERT adapter reloads: {recent:.0f} failures in the last 20 min, serving {lag:.0f} versions behind")
    if loop.get("gateway/inflight") and now - loop["gateway/inflight"][-1][0] > 1500 and age < 600:
        alerts.append("ALERT the rollout loop wrote no scalars for 25 min")

    gpu = [line.split(", ") for line in (run / "gpu.csv").read_text().splitlines()[-600:]] if (run / "gpu.csv").exists() else []
    util = [float(g[1]) for g in gpu if len(g) >= 4 and g[1].strip().isdigit()]
    if util:
        out.append(f"rollout GPU, last {len(util)} samples: util {mean(util):.0f}%, {gpu[-1][2]} MiB, {gpu[-1][3]} W")
        if mean(util) < 70:
            alerts.append(f"ALERT rollout GPU util {mean(util):.0f}% over the last {len(util)} samples")
    tgpu = series(run / "tb" / "gpu" / "metrics.jsonl")
    tu = [v for t, v, _ in tgpu.get("gpu0/utilization_pct", []) if t > now - 900]
    if tu:
        mem = tgpu["gpu0/memory_used_mib"][-1][1]
        out.append(f"trainer GPU, last 15 min: util {mean(tu):.0f}%, {mem:.0f} MiB")
        if mean(tu) < 50 and loop.get("policy/published") and loop["policy/published"][-1][1] >= 1:
            alerts.append(f"ALERT trainer GPU util {mean(tu):.0f}% over the last 15 min")
    elif tgpu and age < 600:
        alerts.append("ALERT no trainer GPU samples in the last 15 min (trainer job gone or exchange failing)")

    tr = series(run / "tb" / "trainer" / "metrics.jsonl")
    rounds = defaultdict(dict)
    for tag, vals in tr.items():
        if tag.startswith("round/"):
            for _, v, step in vals:
                rounds[step][tag[6:]] = v
    for n in sorted(rounds)[-6:]:
        out.append(f"round {n}: " + ", ".join(f"{k} {v:.3g}" for k, v in sorted(rounds[n].items())))
    steps = {tag: vals[-1][1] for tag, vals in tr.items() if not tag.startswith("round/")}
    if steps:
        out.append("trainer last step: " + ", ".join(f"{k} {v:.4g}" for k, v in sorted(steps.items())[:14]))
    for tag, vals in tr.items():
        if "grad_norm" in tag and vals and (vals[-1][1] != vals[-1][1] or vals[-1][1] > 50):
            alerts.append(f"ALERT {tag} = {vals[-1][1]}")
        if tag.endswith("loss") and vals and vals[-1][1] != vals[-1][1]:
            alerts.append(f"ALERT {tag} is NaN")
    print("\n".join(alerts if alerts_only else alerts + out))


if __name__ == "__main__":
    main()
