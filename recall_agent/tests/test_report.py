import json

import pytest

from recall_agent.report import BenchRevMismatch, build, load, main, paired, report

MODELS = ("base", "tuned")
SEEDS = (0, 1, 2)


def _row(model, cond, tier, seed, k, **kw):
    """Template t{tier} on site s{tier % 2}; 2 instances per (tier, seed). base: warm solves instance 0 only, cold
    solves nothing; tuned also solves instance 1 of warm tier 1 (seed 0 only), and uses half base's tokens."""
    tid = f"t{tier}:{seed}:{k}"
    success = cond == "warm" and (k == 0 or (model == "tuned" and tier == 1 and seed == 0))
    tokens = 1000 * tier * (1 if model == "base" else 0.5)
    r = {"task_id": tid, "template_id": f"t{tier}", "site": f"s{tier % 2}", "split": "test", "tier": tier,
         "condition": cond, "model": model, "seed": seed, "success": success, "n_tool_calls": 2 * tier + k,
         "prompt_tokens": tokens * 0.9, "completion_tokens": tokens * 0.1, "reasoning_tokens": 10,
         "wall_time_s": float(tier), "end": "success" if success else "turn_limit",
         "error": None if success else "max turns (8) reached", "bench_rev": "b1", "harness_rev": "h1",
         "n_replays": 1, "trajectory": [{"role": "user"}]}
    r.update(kw)
    return r


def _rows(**kw):
    return [_row(m, c, t, s, k, **kw) for m in MODELS for c in ("cold", "warm") for t in (1, 2, 3)
            for s in SEEDS for k in (0, 1)]


def _write(d, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "summary.json").write_text("{}")
    return d


def _get(entries, **kw):
    (e,) = [e for e in entries if all(e[k] == v for k, v in kw.items())]
    return e


def test_numbers():
    rows = _rows()
    for r in rows:
        r["_src"] = "x"
    res = build(rows)
    assert res["models"] == ["base", "tuned"] and res["conditions"] == ["cold", "warm"] and res["base"] == "base"
    assert res["bench_rev"] == "b1" and not res["harness_rev_warning"]
    h = _get(res["headline"], model="base", condition="warm")
    assert h["n"] == 18 and h["n_seeds"] == 3
    assert h["success"] == {"mean": 0.5, "std": 0.0}
    assert h["tool_calls"]["mean"] == 4.5  # mean of 2t+k over t=1..3, k=0..1
    assert h["total_tokens"] == {"mean": 2000.0, "std": 0.0}
    assert h["reasoning_tokens"]["mean"] == 10.0 and h["wall_time_s"]["mean"] == 2.0
    # tuned warm: per-seed success 4/6, 3/6, 3/6 -> mean 0.5556, std over seeds 0.0962
    t = _get(res["headline"], model="tuned", condition="warm")
    assert t["success"] == {"mean": 0.5556, "std": 0.0962}
    assert t["total_tokens"]["mean"] == 1000.0
    assert _get(res["headline"], model="tuned", condition="cold")["success"]["mean"] == 0.0
    # tier 1 of tuned warm: per seed 2/2, 1/2, 1/2
    tt = _get(res["by_tier"], model="tuned", condition="warm", tier=1)
    assert tt["n"] == 6 and tt["success"] == {"mean": 0.6667, "std": 0.2887}
    assert _get(res["by_tier"], model="base", condition="warm", tier=3)["total_tokens"]["mean"] == 3000.0
    assert len(res["by_tier"]) == 2 * 2 * 3
    s1 = _get(res["by_site"], model="base", condition="warm", site="s1")  # tiers 1 and 3
    assert s1["n"] == 12 and s1["tool_calls"]["mean"] == 4.5
    t1 = _get(res["by_template"], template_id="t1")
    assert t1["tier"] == 1 and t1["cells"]["tuned/warm"] == {"n": 6, "success": 0.6667, "tool_calls": 2.5, "total_tokens": 500.0}
    e = _get(res["ends"], model="base", condition="cold")
    assert e["ends"] == {"turn_limit": 18}
    assert _get(res["errors"], model="base", condition="warm")["kinds"] == {"max turns (N) reached": 9}


def test_paired_on_matched_task_ids():
    rows = _rows()
    # an extra tuned task the base never ran, and a dropped base row: neither may be paired
    rows.append(_row("tuned", "warm", 1, 0, 7, success=True))
    rows = [r for r in rows if not (r["model"] == "base" and r["task_id"] == "t3:2:1" and r["condition"] == "warm")]
    p = paired(rows, "base", "tuned")
    w = p["warm"]
    assert w["n_pairs"] == 17
    assert (w["wins"], w["losses"], w["ties"]) == (1, 0, 16)
    assert w["success_diff"] == round(1 / 17, 4)
    lo, hi = w["success_diff_ci95"]
    assert lo == 0.0 and 0 < hi <= 4 / 17 + 1e-9
    assert w["token_ratio"] == 0.5 and w["token_ratio_ci95"] == [0.5, 0.5]
    c = p["cold"]
    assert c["n_pairs"] == 18 and (c["wins"], c["losses"], c["ties"]) == (0, 0, 18)
    assert c["success_diff"] == 0.0 and c["success_diff_ci95"] == [0.0, 0.0]
    assert paired(rows, "base", "tuned") == p  # deterministic


def test_bench_rev_mismatch_raises(tmp_path):
    rows = _rows()
    a = _write(tmp_path / "a", [r for r in rows if r["model"] == "base"])
    b = _write(tmp_path / "b", [dict(r, bench_rev="b2") for r in rows if r["model"] == "tuned"])
    with pytest.raises(BenchRevMismatch, match="b2"):
        report([str(a), str(b)], tmp_path / "out")


def test_duplicate_model_needs_label(tmp_path):
    rows = [r for r in _rows() if r["model"] == "base"]
    a, b = _write(tmp_path / "a", rows), _write(tmp_path / "b", rows)
    with pytest.raises(ValueError, match="--label"):
        report([str(a), str(b)], tmp_path / "out")
    res = report([str(a), str(b)], tmp_path / "out", labels={str(a): "A", str(b): "B"})
    assert res["models"] == ["A", "B"] and res["paired"]["B"]["warm"]["ties"] == 18


def test_cli_writes_report_and_figures(tmp_path):
    rows = _rows(harness_rev="h1")
    for r in rows:
        if r["model"] == "tuned":
            r["harness_rev"] = "h2"
        if r["tier"] == 3:
            r["tier"] = None  # old rows: no tier
    a = _write(tmp_path / "a", [r for r in rows if r["model"] == "base"])
    b = _write(tmp_path / "b", [r for r in rows if r["model"] == "tuned"])
    out = tmp_path / "rep"
    main([str(a), str(b), "--out", str(out), "--label", f"{b}=tuned-v2"])
    for f in ("success_by_tier.png", "pareto.png", "cold_warm.png", "tool_calls.png"):
        assert (out / f).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and (out / f).stat().st_size > 5000
    res = json.loads((out / "report.json").read_text())
    assert res["models"] == ["base", "tuned-v2"] and res["harness_rev_warning"]
    assert {e["tier"] for e in res["by_tier"]} == {1, 2, "n/a"}
    md = (out / "report.md").read_text()
    for s in ("## Headline", "## By tier", "## By site", "## By template", "## Paired comparison",
              "## Episode ends", "harness_rev", "tuned-v2"):
        assert s in md
    # deterministic: a second run writes the same bytes
    out2 = tmp_path / "rep2"
    main([str(a), str(b), "--out", str(out2), "--label", f"{b}=tuned-v2"])
    for f in ("report.md", "report.json", "pareto.png", "tool_calls.png"):
        assert (out / f).read_bytes() == (out2 / f).read_bytes()
    assert load([str(a)])[0].get("trajectory") is None
