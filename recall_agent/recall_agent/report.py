"""RecallBench results report: `python -m recall_agent.report DIR [DIR ...] --out REPORT_DIR [--label DIR=name ...]`.

Reads the results.jsonl of each eval output dir (eval.py) and writes REPORT_DIR/report.md (tables), report.json (every
number in the tables) and PNG figures. Rows are grouped by model × condition; `--label DIR=name` sets the model name of
a dir's rows (runs of different checkpoints often share a served model name such as "mini"). Rates and means are taken
per seed, then mean ± std over seeds (as eval.summarize). Total tokens are prompt + completion tokens: the servers
count reasoning tokens inside completion tokens, so reasoning is included once and also shown on its own.
The paired comparison matches the base model (`--base`, else the first model) and each other model on the same
(condition, task_id) and bootstraps the pairs (fixed seed: the report is deterministic). Every row must have the same
bench_rev (BenchRevMismatch otherwise; rows written before bench_rev existed count as ""); differing harness_revs only
warn. Rows of old evals without a tier go to the tier "n/a" bucket.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

COND_ORDER = ("cold", "warm", "chain1", "chain2")
TIERS = (1, 2, 3)
NA = "n/a"
# Okabe-Ito: colour-blind safe
PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000")
COND_MARKERS = {"cold": "o", "warm": "s", "chain1": "^", "chain2": "D"}
COND_LINES = {"cold": "--", "warm": "-", "chain1": ":", "chain2": "-."}
N_BOOT = 10_000
BOOT_SEED = 0


class BenchRevMismatch(ValueError):
    """The rows come from different benchmark revisions: their numbers are not comparable."""


# ------------------------------------------------------------------------------------------------ loading
def load(dirs: list[str], labels: dict[str, str] | None = None) -> list[dict]:
    """The rows of each dir's results.jsonl (trajectories dropped), model renamed per `labels` (keyed by the dir as
    given or its resolved path); each row notes its source dir in `_src`."""
    labels = {str(Path(k).resolve()): v for k, v in (labels or {}).items()}
    rows = []
    for d in dirs:
        path = Path(d) / "results.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path}: no results.jsonl")
        name = labels.get(str(Path(d).resolve()))
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r.pop("trajectory", None)
            r["_src"] = str(d)
            if name:
                r["model"] = name
            rows.append(r)
    return rows


def check_revs(rows: list[dict]) -> dict:
    """Raise BenchRevMismatch unless all rows share one bench_rev; return it and the harness_revs (with row counts per
    model × condition) so differing ones can be warned about. Also refuse two rows of one model, condition and
    task_id: they would double-count and break the pairing (give the dirs distinct --label names). A row of an older
    revision counts as the newer one when its template did not change between them (tasks.SAME_AS)."""
    from .tasks import SAME_AS
    for r in rows:
        new, changed = SAME_AS.get(r.get("bench_rev") or "", (None, ()))
        if new and r.get("template_id") not in changed:
            r["bench_rev"] = new
    benches = Counter(r.get("bench_rev") or "" for r in rows)
    if len(benches) > 1:
        by = defaultdict(set)
        for r in rows:
            by[r.get("bench_rev") or ""].add(r["_src"] if "_src" in r else r["model"])
        raise BenchRevMismatch("rows differ in bench_rev: " + "; ".join(
            f"{b or '(none)'}: {benches[b]} rows from {', '.join(sorted(by[b]))}" for b in sorted(benches)))
    seen = Counter((r["model"], r["condition"], r["task_id"]) for r in rows)
    dups = [k for k, n in seen.items() if n > 1]
    if dups:
        raise ValueError(f"{len(dups)} duplicate (model, condition, task_id) rows, e.g. {dups[0]}; "
                         "give dirs that share a model name distinct --label DIR=name")
    harness = defaultdict(Counter)
    for r in rows:
        harness[r.get("harness_rev") or ""][f"{r['model']}/{r['condition']}"] += 1
    return {"bench_rev": next(iter(benches), ""),
            "harness_revs": {h: dict(sorted(c.items())) for h, c in sorted(harness.items())},
            "harness_rev_warning": len(harness) > 1}


# ------------------------------------------------------------------------------------------------ stats
def total_tokens(r: dict) -> float:
    return float(r.get("prompt_tokens") or 0) + float(r.get("completion_tokens") or 0)


METRICS = {"success": lambda r: float(bool(r.get("success"))),
           "tool_calls": lambda r: float(r.get("n_tool_calls") or 0),
           "total_tokens": total_tokens,
           "reasoning_tokens": lambda r: float(r.get("reasoning_tokens") or 0),
           "wall_time_s": lambda r: float(r.get("wall_time_s") or 0)}


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def group_stats(rows: list[dict]) -> dict:
    """n episodes, seeds, and per metric the mean over seeds of the per-seed mean, ± the std of those means."""
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r.get("seed")].append(r)
    out = {"n": len(rows), "n_seeds": len(by_seed)}
    for m, f in METRICS.items():
        per_seed = [statistics.fmean(f(r) for r in v) for _, v in sorted(by_seed.items(), key=lambda kv: str(kv[0]))]
        out[m] = {"mean": _r(statistics.fmean(per_seed)) if per_seed else None,
                  "std": _r(statistics.stdev(per_seed)) if len(per_seed) > 1 else 0.0}
    return out


def _order(values, first=()):
    vals = list(dict.fromkeys(values))
    return [v for v in first if v in vals] + sorted((v for v in vals if v not in first), key=str)


def models_of(rows):
    return list(dict.fromkeys(r["model"] for r in rows))  # first appearance: the CLI's dir order


def conds_of(rows):
    return _order((r["condition"] for r in rows), COND_ORDER)


def tier_of(r):
    t = r.get("tier")
    return t if t in TIERS else NA


def grouped(rows, key) -> dict:
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return g


def paired(rows: list[dict], base: str, other: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Per condition: other vs base on the task_ids both ran. wins = other solved and base did not; losses the
    reverse. Bootstrap (resampling the matched pairs) 95% CIs of the success difference (other - base) and of the
    total-token ratio sum(other)/sum(base)."""
    out = {}
    idx = {(r["model"], r["condition"], r["task_id"]): r for r in rows}
    for cond in conds_of(rows):
        tids = sorted(t for (m, c, t) in idx if m == base and c == cond and (other, cond, t) in idx)
        if not tids:
            continue
        b = [idx[(base, cond, t)] for t in tids]
        o = [idx[(other, cond, t)] for t in tids]
        bs = np.array([float(bool(r.get("success"))) for r in b])
        os_ = np.array([float(bool(r.get("success"))) for r in o])
        bt = np.array([total_tokens(r) for r in b])
        ot = np.array([total_tokens(r) for r in o])
        rng = np.random.default_rng(seed)
        ix = rng.integers(0, len(tids), size=(n_boot, len(tids)))
        diffs = os_[ix].mean(1) - bs[ix].mean(1)
        bsum = bt[ix].sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = ot[ix].sum(1) / bsum
        ratios = ratios[np.isfinite(ratios)]
        out[cond] = {"n_pairs": len(tids), "wins": int(((os_ == 1) & (bs == 0)).sum()),
                     "losses": int(((os_ == 0) & (bs == 1)).sum()), "ties": int((os_ == bs).sum()),
                     "base_success": _r(bs.mean()), "other_success": _r(os_.mean()),
                     "success_diff": _r(os_.mean() - bs.mean()),
                     "success_diff_ci95": [_r(np.quantile(diffs, 0.025)), _r(np.quantile(diffs, 0.975))],
                     "token_ratio": _r(ot.sum() / bt.sum()) if bt.sum() else None,
                     "token_ratio_ci95": ([_r(np.quantile(ratios, 0.025)), _r(np.quantile(ratios, 0.975))]
                                          if len(ratios) else [None, None])}
    return out


def _end(r: dict) -> str:
    if r.get("end"):
        return r["end"]
    from .eval import episode_end  # rows written before `end` existed
    return episode_end(r)


def _err_kind(e: str) -> str:
    """The error class or message head, numbers masked: "max turns (24) reached" -> "max turns (N) reached"."""
    return re.sub(r"\d+", "N", e.split(":", 1)[0].strip() if ":" in e else e)[:60]


def build(rows: list[dict], base: str | None = None) -> dict:
    """All the report's numbers (report.json)."""
    revs = check_revs(rows)
    models, conds = models_of(rows), conds_of(rows)
    base = base or models[0]
    if base not in models:
        raise ValueError(f"--base {base!r} is not one of the models {models}")
    mc = grouped(rows, lambda r: (r["model"], r["condition"]))
    res = {"n_rows": len(rows), "models": models, "conditions": conds, "base": base,
           "sources": sorted({r["_src"] for r in rows if "_src" in r}),
           "seeds": sorted({r.get("seed") for r in rows}, key=str),
           "splits": sorted({str(r.get("split")) for r in rows}), **revs,
           "headline": [], "by_tier": [], "by_site": [], "by_template": [], "paired": {}, "ends": [], "errors": []}
    sites = sorted({r.get("site") or "?" for r in rows})
    for m in models:
        for c in conds:
            g = mc.get((m, c))
            if not g:
                continue
            res["headline"].append({"model": m, "condition": c, **group_stats(g)})
            bt = grouped(g, tier_of)
            for t in [*TIERS, NA]:
                if t in bt:
                    res["by_tier"].append({"model": m, "condition": c, "tier": t, **group_stats(bt[t])})
            bs = grouped(g, lambda r: r.get("site") or "?")
            for s in sites:
                if s in bs:
                    res["by_site"].append({"model": m, "condition": c, "site": s, **group_stats(bs[s])})
            ends = Counter(_end(r) for r in g)
            res["ends"].append({"model": m, "condition": c, "n": len(g),
                                "ends": {k: ends[k] for k in sorted(ends)}})
            errs = Counter(_err_kind(r["error"]) for r in g if r.get("error"))
            res["errors"].append({"model": m, "condition": c, "n_errors": sum(errs.values()),
                                  "kinds": dict(sorted(errs.items(), key=lambda kv: (-kv[1], kv[0])))})
    by_t = grouped(rows, lambda r: r.get("template_id") or "?")
    for t in sorted(by_t):
        g = by_t[t]
        tiers = sorted({tier_of(r) for r in g}, key=str)
        entry = {"template_id": t, "site": g[0].get("site"), "tier": tiers[0] if len(tiers) == 1 else tiers, "cells": {}}
        for (m, c), cell in sorted(grouped(g, lambda r: (r["model"], r["condition"])).items(),
                                   key=lambda kv: (models.index(kv[0][0]), conds.index(kv[0][1]))):
            st = group_stats(cell)
            entry["cells"][f"{m}/{c}"] = {"n": st["n"], "success": st["success"]["mean"],
                                         "tool_calls": st["tool_calls"]["mean"], "total_tokens": st["total_tokens"]["mean"]}
        res["by_template"].append(entry)
    for m in models:
        if m != base:
            res["paired"][m] = paired(rows, base, m)
    return res


# ------------------------------------------------------------------------------------------------ markdown
def _pm(s: dict, nd=2, pct=False):
    if s["mean"] is None:
        return "-"
    k = 100 if pct else 1
    mean, std = s["mean"] * k, s["std"] * k
    return f"{mean:.{nd}f} ± {std:.{nd}f}" if std else f"{mean:.{nd}f}"


def _tok(x):
    return "-" if x is None else (f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}")


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _stat_row(e):
    return [f"{_pm(e['success'], 1, pct=True)}", _pm(e["tool_calls"], 1),
            f"{_tok(e['total_tokens']['mean'])} ± {_tok(e['total_tokens']['std'])}" if e["total_tokens"]["std"] else _tok(e["total_tokens"]["mean"]),
            _tok(e["reasoning_tokens"]["mean"]), _pm(e["wall_time_s"], 1), e["n"], e["n_seeds"]]


STAT_HEAD = ["success %", "tool calls", "total tokens", "reasoning tok", "wall s", "n", "seeds"]


def _ci(ci, nd=3, pct=False):
    if ci[0] is None:
        return "-"
    k = 100 if pct else 1
    return f"[{ci[0] * k:+.{nd}f}, {ci[1] * k:+.{nd}f}]" if pct else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def markdown(res: dict, figures: list[str]) -> str:
    out = ["# RecallBench results", "",
           f"Models: {', '.join(res['models'])}; base for paired comparisons: **{res['base']}**.  ",
           f"Conditions: {', '.join(res['conditions'])}; splits: {', '.join(res['splits'])}; "
           f"seeds: {', '.join(map(str, res['seeds']))}; {res['n_rows']} episodes.  ",
           f"bench_rev: `{res['bench_rev'] or '(none recorded)'}` (same for every row).  ",
           "Sources: " + ", ".join(f"`{s}`" for s in res["sources"]), ""]
    if res["harness_rev_warning"]:
        out += ["> **Warning: rows differ in harness_rev**, so the harness (prompt, tools, settings) was not the same "
                "for every row:", ">"]
        out += [f"> - `{h or '(none recorded)'}`: " + ", ".join(f"{k} ({n})" for k, n in c.items())
                for h, c in res["harness_revs"].items()]
        out.append("")
    out += ["Success, tool calls, tokens and wall time are per-seed means, then mean ± std over seeds (no ± with one "
            "seed). Total tokens = prompt + completion; completion already includes reasoning tokens, which are also "
            "shown alone.", "", "## Headline (model × condition)", "",
            _table(["model", "condition", *STAT_HEAD],
                   [[e["model"], e["condition"], *_stat_row(e)] for e in res["headline"]]), ""]
    if any(f.endswith("pareto.png") for f in figures):
        out += ["![cost vs success](pareto.png)", "", "![cold vs warm](cold_warm.png)", ""]
    out += ["## By tier", "", "Tier n/a: rows written before tasks carried a tier.", "",
            _table(["model", "condition", "tier", *STAT_HEAD],
                   [[e["model"], e["condition"], e["tier"], *_stat_row(e)] for e in res["by_tier"]]), "",
            "![success by tier](success_by_tier.png)", "", "## By site", "",
            _table(["model", "condition", "site", *STAT_HEAD],
                   [[e["model"], e["condition"], e["site"], *_stat_row(e)] for e in res["by_site"]]), ""]
    cols = [f"{e['model']}/{e['condition']}" for e in res["headline"]]
    out += ["## By template", "", "Cell: success % (n episodes).", "",
            _table(["template", "site", "tier", *cols],
                   [[t["template_id"], t["site"], t["tier"] if not isinstance(t["tier"], list) else "/".join(map(str, t["tier"])),
                     *(f"{t['cells'][c]['success'] * 100:.0f} ({t['cells'][c]['n']})" if c in t["cells"] else "-" for c in cols)]
                    for t in res["by_template"]]), ""]
    out += ["## Paired comparison vs base", ""]
    prow = [[m, c, p["n_pairs"], p["wins"], p["losses"], p["ties"], f"{p['base_success'] * 100:.1f}",
             f"{p['other_success'] * 100:.1f}", f"{p['success_diff'] * 100:+.1f}", _ci(p["success_diff_ci95"], 1, pct=True),
             "-" if p["token_ratio"] is None else f"{p['token_ratio']:.3f}", _ci(p["token_ratio_ci95"])]
            for m, by_c in res["paired"].items() for c, p in by_c.items()]
    if prow:
        out += [f"Each model vs **{res['base']}** on the task_ids both ran in a condition. Win = the model solved a "
                f"task the base did not. 95% CIs: paired bootstrap over tasks ({N_BOOT} resamples, seed {BOOT_SEED}). "
                "Token ratio = model's total tokens / base's over the same tasks.", "",
                _table(["model", "condition", "pairs", "wins", "losses", "ties", "base succ %", "model succ %",
                        "diff pp", "diff 95% CI (pp)", "token ratio", "ratio 95% CI"], prow), ""]
    else:
        out += ["No other model shares task_ids with the base.", ""]
    end_keys = _order((k for e in res["ends"] for k in e["ends"]),
                      ("success", "collateral", "infeasible_missed", "turn_limit", "loop", "wrong_done", "no_done", "error"))
    out += ["## Episode ends and errors", "",
            _table(["model", "condition", *end_keys, "n"],
                   [[e["model"], e["condition"], *(e["ends"].get(k, 0) for k in end_keys), e["n"]] for e in res["ends"]]), ""]
    erows = [[e["model"], e["condition"], k, n] for e in res["errors"] for k, n in e["kinds"].items()]
    if erows:
        out += ["Rows with an `error` field (agent stops such as max turns included), by error kind:", "",
                _table(["model", "condition", "error", "count"], erows), ""]
    out += ["## Tool calls distribution", "", "![tool calls](tool_calls.png)", ""]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ figures
def figures(rows: list[dict], res: dict, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 10, "legend.frameon": False,
                         "svg.hashsalt": "recallbench"})
    models, conds = res["models"], res["conditions"]
    color = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}
    written = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, metadata={"Software": None})
        plt.close(fig)
        written.append(name)

    # 1. success by tier
    fig, ax = plt.subplots(figsize=(6.5, 4))
    any_tier = False
    series = [(m, c) for m in models for c in conds]
    for i, (m, c) in enumerate(series):
        pts = [e for e in res["by_tier"] if e["model"] == m and e["condition"] == c and e["tier"] in TIERS]
        if pts:
            any_tier = True
            dx = (i - (len(series) - 1) / 2) * 0.04  # a small dodge so overlapping series stay visible
            ax.errorbar([e["tier"] + dx for e in pts], [100 * e["success"]["mean"] for e in pts],
                        yerr=[100 * e["success"]["std"] for e in pts], color=color[m], ls=COND_LINES.get(c, "-"),
                        marker=COND_MARKERS.get(c, "o"), capsize=3, label=f"{m} / {c}")
    if not any_tier:
        ax.text(0.5, 0.5, "no tier data in these rows", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="tier (task level)", ylabel="success (%)", title="Success by tier (± std over seeds)",
           xticks=list(TIERS), ylim=(-3, 103))
    if any_tier:
        ax.legend(fontsize=8)
    save(fig, "success_by_tier.png")

    # 2. pareto: tokens vs success
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    pts = []
    for e in res["headline"]:
        x, y = e["total_tokens"]["mean"], 100 * e["success"]["mean"]
        pts.append((x, y))
        ax.errorbar(x, y, xerr=e["total_tokens"]["std"], yerr=100 * e["success"]["std"], color=color[e["model"]],
                    marker=COND_MARKERS.get(e["condition"], "o"), ms=8, capsize=3, ls="none",
                    label=f"{e['model']} / {e['condition']}")
    front, best = [], -1.0
    for x, y in sorted(pts):
        if y > best:
            front.append((x, y))
            best = y
    if len(front) > 1:
        ax.step(*zip(*front), where="post", color="grey", lw=1, ls=":", label="pareto frontier")
    ax.set(xlabel="mean total tokens per episode", ylabel="success (%)", title="Cost vs success (up-left is better)",
           ylim=(-3, 103))
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
    ax.legend(fontsize=8)
    save(fig, "pareto.png")

    # 3. condition bars (cold vs warm, chain steps if present)
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(models) + 2), 4))
    w = 0.8 / max(1, len(conds))
    hatches = {"cold": "", "warm": "//", "chain1": "..", "chain2": "xx"}
    for j, c in enumerate(conds):
        hs = {e["model"]: e for e in res["headline"] if e["condition"] == c}
        xs = [i + (j - (len(conds) - 1) / 2) * w for i, m in enumerate(models) if m in hs]
        ms = [m for m in models if m in hs]
        err = [100 * hs[m]["success"]["std"] for m in ms]
        ax.bar(xs, [100 * hs[m]["success"]["mean"] for m in ms], w, yerr=err if any(err) else None,
               color=[color[m] for m in ms], hatch=hatches.get(c, ""), edgecolor="black", lw=0.6, capsize=3,
               alpha=1.0 if j % 2 else 0.55, label=c)
    ax.set_xticks(range(len(models)), models, rotation=15 if len(models) > 3 else 0)
    ax.set(ylabel="success (%)", title="Success by condition (± std over seeds)", ylim=(0, 105))
    ax.legend(title="condition", fontsize=8)
    save(fig, "cold_warm.png")

    # 4. tool calls distribution
    groups = [(e["model"], e["condition"]) for e in res["headline"]]
    data = [[float(r.get("n_tool_calls") or 0) for r in rows if (r["model"], r["condition"]) == g] for g in groups]
    fig, ax = plt.subplots(figsize=(6.5, max(2.5, 0.45 * len(groups) + 1.2)))
    bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, showmeans=True, widths=0.6,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "ms": 5},
                    medianprops={"color": "black"})
    for patch, (m, c) in zip(bp["boxes"], groups):
        patch.set(facecolor=color[m], alpha=0.75)
    ax.set_yticks(range(1, len(groups) + 1), [f"{m} / {c}" for m, c in groups])
    ax.invert_yaxis()
    ax.set(xlabel="tool calls per episode", title="Tool calls per episode (box: quartiles, ◆ mean)")
    ax.grid(axis="y", visible=False)
    save(fig, "tool_calls.png")
    return written


# ------------------------------------------------------------------------------------------------ cli
def report(dirs: list[str], out: str | Path, labels: dict[str, str] | None = None, base: str | None = None) -> dict:
    rows = load(dirs, labels)
    res = build(rows, base)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res["figures"] = figures(rows, res, out)
    (out / "report.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    (out / "report.md").write_text(markdown(res, res["figures"]))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m recall_agent.report", description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+", help="eval output dirs (each with results.jsonl)")
    ap.add_argument("--out", required=True, help="report dir (report.md, report.json, *.png)")
    ap.add_argument("--label", action="append", default=[], metavar="DIR=name",
                    help="model name for the rows of DIR (repeatable)")
    ap.add_argument("--base", default=None, help="base model of the paired comparison (default: the first model)")
    a = ap.parse_args(argv)
    labels = {}
    for lab in a.label:
        d, sep, name = lab.rpartition("=")
        if not sep or not d or not name:
            ap.error(f"--label wants DIR=name, got {lab!r}")
        labels[d] = name
    res = report(a.dirs, a.out, labels, a.base)
    print(f"wrote {Path(a.out) / 'report.md'} ({res['n_rows']} rows, {len(res['models'])} models)"
          + ("; WARNING: harness_revs differ" if res["harness_rev_warning"] else ""))


if __name__ == "__main__":
    main()
