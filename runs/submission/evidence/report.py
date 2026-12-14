"""Rebuild the descriptive evidence from the three small exported data files."""
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
data = pd.read_csv(out / "transfer.csv")
checks = pd.read_csv(out / "checks.csv")
progress = json.loads((out / "progress.json").read_text())
titles = {
    "vllm": "Four runs · vLLM · temperature 1",
    "reference": "Single pass · mixed engines · temperature 0",
    "mixed": "Exploratory repeats · mixed engines · temperature 1",
}
metrics = {
    "solved": "Solve rate (%)", "tools": "Tool calls", "browser": "Browser calls",
    "model_s": "Model request seconds", "tool_s": "Tool seconds", "turns": "Turns",
    "clicks": "Browser clicks", "seconds": "Elapsed seconds", "input_tokens": "Input tokens",
    "output_tokens": "Output tokens", "proxy": "Fetch or replay proxy (%)",
    "fetches": "Fetch attempts", "replays": "Replay attempts", "collateral": "Collateral failures (%)",
}
data["proxy"] = (data.fetches >= 2) | (data.replays >= 1)
data["collateral"] = data.end == "collateral"
for key in ["solved", "proxy", "collateral"]:
    data[key] = data[key].astype(float) * 100


def interval(delta):
    """Resample whole workflows, preserving all cases, runs, and both sides."""
    sums = delta.groupby(level="workflow").sum()
    counts = delta.groupby(level="workflow").size().to_numpy()
    n = len(sums)
    draws = np.random.default_rng(56).integers(n, size=(50000, n))
    weights = np.column_stack([(draws == i).sum(axis=1) for i in range(n)])
    boot = (weights @ sums.to_numpy()) / (weights @ counts)[:, None]
    bounds = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame(bounds.T, index=delta.columns, columns=["low", "high"])


def section(key, sample):
    table = sample.set_index(["workflow", "case", "sample_seed", "model"])[list(metrics)].unstack()
    a, b = (table.xs(m, level="model", axis=1) for m in ("base", "offline"))
    assert len(a) == 31 * {"reference": 1, "mixed": 3, "vllm": 4}[key]
    assert not table.isna().any().any() and a.index.get_level_values("case").nunique() == 31
    d = b - a
    both = (a.solved == 100) & (b.solved == 100)
    runs = table.solved.groupby(level="sample_seed").sum().div(100).astype(int)
    runs["gap"] = (runs.offline - runs.base) * 100 / 31
    totals = runs.sum()
    stats = pd.DataFrame({"base": a.mean(), "offline": b.mean(), "gap": d.mean()}).join(interval(d))
    stats.to_csv(out / f"{key}-estimates.csv", float_format="%.6f")
    by_flow = d.solved.groupby(level="workflow").sum().astype(int)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(by_flow))))
    p = np.mean(np.abs(signs @ by_flow.to_numpy()) >= abs(by_flow.sum()))
    loo = (d.solved.sum() - by_flow) / (len(d) - d.groupby(level="workflow").size())
    lines = [f"## {titles[key]}", "",
             f"Base passed **{int(totals.base)}/{len(a)}** and epoch 2 passed **{int(totals.offline)}/{len(b)}**. "
             f"Epoch 2 gained {(d.solved > 0).sum()} attempts and lost {(d.solved < 0).sum()}. "
             f"Both passed {both.sum()} and both failed {((a.solved + b.solved) == 0).sum()}.", "",
             "| Mean per attempt | Base | Epoch 2 | Change | 95% workflow interval |",
             "|---|---:|---:|---:|---:|"]
    for name, row in stats.iterrows():
        lines.append(f"| {metrics[name]} | {row.base:,.1f} | {row.offline:,.1f} | {row.gap:+,.1f} "
                     f"| {row.low:+,.1f} to {row.high:+,.1f} |")
    lines += ["", f"The exact two-sided workflow sign-flip test for solve rate gives p = {p:.4f}. "
              f"Weighting each workflow equally gives {d.solved.groupby(level='workflow').mean().mean():+.1f} points. "
              f"Omitting one workflow at a time gives {loo.min():+.1f} to {loo.max():+.1f} points.", "",
              f"Median seconds were {a.seconds.median():.1f} vs {b.seconds.median():.1f}. "
              f"Among the {both.sum()} pairs solved by both models, mean tool calls were "
              f"{a.tools[both].mean():.1f} vs {b.tools[both].mean():.1f} and mean seconds were "
              f"{a.seconds[both].mean():.1f} vs {b.seconds[both].mean():.1f}. This subset depends on the outcomes.", ""]
    if len(runs) > 1:
        lines += ["| Requested seed | Base / 31 | Epoch 2 / 31 | Gap (points) |", "|---:|---:|---:|---:|"]
        for seed, r in runs.iterrows():
            lines.append(f"| {seed} | {int(r.base)} | {int(r.offline)} | {r.gap:+.1f} |")
        spread = runs.std()
        lines += ["", f"Across runs the solve rates were {stats.loc['solved','base']:.1f} ± {spread.base*100/31:.1f}% "
                  f"and {stats.loc['solved','offline']:.1f} ± {spread.offline*100/31:.1f}% "
                  f"(mean ± sample SD). The paired gap had SD {spread.gap:.1f} points.", ""]
    if key == "vllm":
        # Two-sided Student t critical value for 4 runs (3 degrees of freedom).
        gap = runs.gap.mean()
        radius = 3.182446305 * runs.gap.sem()
        changes = (runs.offline - runs.base).to_numpy()
        flips = np.array(list(itertools.product([-1, 1], repeat=len(changes))))
        run_p = np.mean(np.abs(flips @ changes) >= abs(changes.sum()))
        lines += [f"Across the four seeds the paired 95% t interval for the mean difference was "
                  f"{gap-radius:+.1f} to {gap+radius:+.1f} points. The exact two-sided run sign-flip test gives "
                  f"p = {run_p:.2f}. The t interval assumes independent, roughly normal run differences. "
                  "Four observations give little precision. The workflow interval in the table instead varies "
                  "the mix of workflows while retaining all four runs. We changed engine and repeat plans "
                  "while earlier grades were visible. Treat the comparison as exploratory.", ""]
        repeat = table.solved.groupby(level="case").sum().div(100).astype(int)
        repeat.to_csv(out / "repeatability.csv")
        lines += ["### How often did the same case pass?", "",
                  "| Clean solves in four attempts | Base cases | Epoch 2 cases |", "|---|---:|---:|"]
        for n in range(5):
            lines.append(f"| {n} | {(repeat.base == n).sum()} | {(repeat.offline == n).sum()} |")
        lines += ["", f"Epoch 2 solved {(repeat.offline >= 3).sum()} cases at least three times, compared with "
                  f"{(repeat.base >= 3).sum()} for Base. Both solved {((repeat.base == 4) & (repeat.offline == 4)).sum()} "
                  "of the same cases in all four runs. The counts describe these seeds only.", ""]
        slots = sample.pivot(index=["workflow", "case", "sample_seed"], columns="model", values="slot")
        matched = slots.base.str.len() == slots.offline.str.len()
        lines += ["The last 39 attempts used shared dispatch. One RTX 5090 and two RTX 4090s use different "
                  "tensor parallelism. Numerical effects and timing may differ. These subgroups were determined "
                  "by scheduling and are descriptive.", "",
                  "| GPU configuration | Pairs | Base | Epoch 2 | Mean seconds, Base | Mean seconds, epoch 2 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for label, mask in [("Same", matched), ("Different", ~matched)]:
            lines.append(f"| {label} | {mask.sum()} | {a.solved[mask].sum()/100:.0f} | {b.solved[mask].sum()/100:.0f} | "
                         f"{a.seconds[mask].mean():.1f} | {b.seconds[mask].mean():.1f} |")
        lines.append("")
    if key == "reference":
        lines += ["The four regressions were " + ", ".join(f"`{k}`" for k in d[d.solved < 0].index.get_level_values("case"))
                  + ". The 25 cases from workflows missed by Base in two historical worlds account for all five net gains. "
                  "On the other six cases, each model passed four. Epoch 2 made no explicit replays.", ""]
    if key == "mixed":
        lines += ["The run count fell from five to three while outcomes were visible. The first three runs were retained. "
                  "The 59 completed attempts in the canceled runs are excluded. SGLang ignored requested seeds. "
                  "The vLLM campaign reuses 89 attempts from the earlier queue, so these campaigns share evidence.", ""]
    return lines, stats.loc["solved"]


lines = ["# RecallBench transfer results", "",
         "Inkling 2 Mini Base and Offline GRPO v2 epoch 2 (checkpoint 56) each attempted the same 31 cases across "
         "12 workflows and five database worlds (7441–7445). Some prompts repeat across different databases. "
         "A pass requires completing the task without unrelated changes. "
         "Historical Base difficulty influenced case selection. These are exploratory comparisons on the selected tasks.", ""]
if "vllm" not in set(data.experiment):
    lines += [f"**Four-run vLLM comparison pending.** The saved progress record at {progress['time']} shows "
              f"{progress['graded']}/248 grades. Its paired results are withheld until all attempts pass the campaign audit.", ""]
estimates = {}
for key in titles:
    sample = data[data.experiment == key]
    if len(sample):
        report, estimates[key] = section(key, sample)
        lines.extend(report)
lines += ["## Checks on other tasks", "", "| Separate evaluation | Base | Epoch 2 |", "|---|---:|---:|"]
for check, label in [("native", "Calibration, worlds 7431–7433"), ("primary", "v5.1 primary objective"),
                     ("stress", "v5.1 with draft and clean state")]:
    rows = checks[checks.check == check]
    assert len(rows) == rows.case.nunique() == 31
    lines.append(f"| {label} | {rows.base.sum()}/31 | {rows.offline.sum()}/31 |")
lines += ["", "The stricter draft task shows a small reversal. The task mix and objectives both changed, so the comparison "
          "cannot isolate the effect of adding a draft. These checks do not use reserved final worlds 1001–1003.", "",
          "## Reading the estimates", "",
          "Each gap subtracts Base from epoch 2. Rate changes use percentage points. The 95% workflow intervals use 50,000 "
          "paired bootstrap draws (seed 56), sampling 12 workflows with replacement and keeping every case and repeat "
          "in each selected workflow. This preserves the original per-attempt weighting. The workflow sign-flip test exchanges "
          "model labels within whole workflows under the null, enumerating all 4,096 assignments. Both methods assume "
          "independent workflows. Only 12 were selected and some share sites and worlds. Intervals describe sensitivity "
          "to the observed workflow mix. Repeats measure sampling variability on fixed tasks. Secondary metrics are "
          "exploratory and have no multiple-testing correction.", "",
          "The Pi 1.8.0 harness (238e36c2eea1) used reasoning off, live recall, zero preloaded cards and 65,536-token "
          "context. Mixed engines used SGLang on single 5090s and vLLM on paired 4090s. Hardware was paired by case in the mixed-engine comparisons. "
          "Wall time includes scheduling and server load. Browser calls include snapshots and navigation. The proxy "
          "flags at least two live fetch attempts or one replay. It cannot establish that recall succeeded or caused "
          "a speed change. Token counts include compaction. The CSV uses 0 as a placeholder for the single greedy run.", "",
          "## Reproduction", "", "Run `python report.py` here with pandas, NumPy and Matplotlib to regenerate the report "
          "and chart from [transfer.csv](transfer.csv), [checks.csv](checks.csv) and [progress.json](progress.json). "
          "Keep the campaigns separate. See the [model comparison](frontier.csv)."]
if (out / "extract.py").exists():
    lines.extend(["", "Refresh exports with `python extract.py` first. Read the [one-pass comparison](frontier.md), "
                  "[frozen protocol](../../../serving/qwen4/recallbench-native.md) and "
                  "[campaign audit](../../../serving/qwen4/results/recallbench-transfer-paired-20261212-1728/audit.log)."])
(out / "README.md").write_text("\n".join(lines) + "\n")

fig, ax = plt.subplots(figsize=(12, 4 + len(estimates) * 0.75), facecolor="#faf9f4")
fig.subplots_adjust(left=.30, right=.76, top=.75, bottom=.23)
ax.set_facecolor("#faf9f4")
fig.text(.045, .89, "Solve rate change on 31 selected cases", fontsize=23, weight="bold", color="#132d32")
fig.text(.045, .817, "Offline GRPO epoch 2 minus Base    /    percentage points", fontsize=13, color="#416061")
ax.axvline(0, color="#536667", ls="--", lw=1)
for i, s in enumerate(estimates.values()):
    ax.plot([s.low, s.high], [i, i], lw=4, color="#0b8c79", solid_capstyle="round")
    ax.scatter(s.gap, i, color="#103b39", s=135, zorder=3)
    ax.text(1.04, i, f"{s.gap:+.1f}   [{s.low:+.1f}, {s.high:+.1f}]", transform=ax.get_yaxis_transform(), va="center", fontsize=13)
ax.set_yticks(range(len(estimates)), [titles[k].replace(" · temperature", "\nTemperature") for k in estimates])
ax.set_ylim(len(estimates)-.45, -.55)
ax.set_xlim(min(-15, min(s.low for s in estimates.values())-4), max(40, max(s.high for s in estimates.values())+4))
ax.tick_params(length=0, labelsize=12, pad=12, colors="#234548")
ax.spines[:].set_visible(False)
fig.text(.045, .055, "95% paired bootstrap intervals across 12 workflows. Repeated cases count together. Campaigns are shown separately.", fontsize=11, color="#416061")
fig.savefig(out / "solve-rate.png", dpi=160)
