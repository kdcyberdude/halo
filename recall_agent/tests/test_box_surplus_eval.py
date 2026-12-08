"""runs/box/surplus_eval.py: GPU 2 of the box leaves the rollouts for an eval pass only when the trainer has a backlog."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("surplus_eval", Path(__file__).parents[2] / "runs/box/surplus_eval.py")
se = importlib.util.module_from_spec(spec)
spec.loader.exec_module(se)
NOW = 10_000.0


def copy(tmp, waits=(0.2, 0.3), groups=6, solved=(1, 0, 0, 1), v_min=6, t=9_500.0, error=None, n=4):
    (tmp / "tb/trainer").mkdir(parents=True)
    (tmp / "policies").mkdir()
    (tmp / "config.json").write_text(json.dumps({"samples": 4, "max_staleness": 4, "rows_per_episode": 6, "rows_per_round": 0}))
    rows = []
    for step, (w, end) in enumerate(zip(waits, (8_100.0, 9_000.0)), 1):
        rows += [{"t": end, "step": step, "tag": "round/waited_for_rows_s", "value": w},
                 {"t": end, "step": step, "tag": "round/seconds", "value": 900.0}]
    (tmp / "tb/trainer/metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp / "policies/manifest.jsonl").write_text(json.dumps({"version": 7}) + "\n")
    eps = [{"group": f"g{g}", "success": bool(solved[s]), "error": error if s == 0 else None, "v_min": v_min, "t": t}
           for g in range(groups) for s in range(n)]
    (tmp / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    return tmp


def test_backlog_says_yes(tmp_path):
    d = se.decide(copy(tmp_path), NOW)  # a round takes 64 / (4 * 6) = 2.67 groups; 6 fresh ones cover 2.25 rounds
    assert d["ok"] and d["fresh_groups"] == 6 and d["rounds_covered"] == 2.25


def test_rollouts_win(tmp_path):
    cases = {"waited": dict(waits=(0.2, 131.0)), "few": dict(groups=5), "all_pass": dict(solved=(1, 1, 1, 1)),
             "all_fail": dict(solved=(0, 0, 0, 0)), "stale": dict(v_min=2), "old": dict(t=8_000.0),
             "infra": dict(error="model call failed"), "incomplete": dict(n=3)}
    for name, kw in cases.items():
        d = se.decide(copy(tmp_path / name, **kw), NOW)
        assert not d["ok"], name
    assert se.decide(copy(tmp_path / "build", waits=(23.0, 35.0)), NOW)["ok"]  # building a round takes that long
    idle = copy(tmp_path / "idle")
    gpu = [{"t": NOW - 3000 + 5 * i, "step": i, "tag": "gpu0/utilization_pct", "value": 99 if i < 400 else 30} for i in range(600)]
    (idle / "tb/gpu").mkdir()
    (idle / "tb/gpu/metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gpu))
    assert se.decide(idle, NOW)["why"].startswith("trainer GPU")
    (idle / "tb/gpu/metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gpu[450:]))  # a 12 min old job
    assert se.decide(idle, NOW)["ok"]
    assert not se.decide(copy(tmp_path / "late"), NOW + 4000)["ok"]  # no round for over an hour: do nothing
    one = copy(tmp_path / "one")
    lines = (one / "tb/trainer/metrics.jsonl").read_text().splitlines()
    (one / "tb/trainer/metrics.jsonl").write_text("\n".join(l for l in lines if '"step": 2' in l) + "\n")
    assert not se.decide(one, NOW)["ok"]  # one finished round only


def test_dev_evals_order_and_policy_copy(tmp_path):
    import os
    spec2 = importlib.util.spec_from_file_location("dev_evals", Path(__file__).parents[2] / "runs/box/dev_evals.py")
    de = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(de)
    assert de.choose([15, 16, 17], {1, 7}, 17) == 17  # the reference version first
    assert de.choose([15, 16, 17], {1, 7, 17}, 17) is None  # nothing newer: older ones are skipped
    assert de.choose([16, 17, 18, 19, 20], {1, 7, 17}, 17) == 20  # then the newest
    assert de.choose([16, 17, 18, 19, 20, 21], {1, 7, 17, 20}, 17) == 21
    assert de.choose([16, 17, 18, 19, 20], {1, 7, 17, 20}, 17) is None  # 18 and 19 stay skipped
    copy, run = tmp_path / "copy", tmp_path / "run"
    old = time_ = 1_000_000
    for v, files in ((17, ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt")), (18, ("adapter_config.json",))):
        d = copy / "policies" / f"v{v:05d}"
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_text("x")
            os.utime(d / f, (old, time_))
    (copy / "policies/manifest.jsonl").write_text("".join(json.dumps({"version": v, "path": f"policies/v{v:05d}"}) + "\n" for v in (17, 18)))
    assert de.sync_policies(copy, run) == [17]  # v18 is not complete in the copy yet
    assert sorted(p.name for p in (run / "policies/v00017").iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    assert [json.loads(l)["version"] for l in (run / "policies/manifest.jsonl").read_text().splitlines()] == [17]
    for d in ("run/eval/v00007", "run_g0/eval/v00017"):
        (tmp_path / d).mkdir(parents=True)
    assert de.taken(tmp_path) == {7, 17}
