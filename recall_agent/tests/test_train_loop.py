"""The whole loop on CPU: real gateway, store, curriculum, round builder, policy files and watcher; a fake model
server, fake episodes and a fake trainer (recall_agent/train/fake.py). What `--dry-run` runs."""
import asyncio
import json
import socket

from recall_agent.train import buffer, serving
from recall_agent.train.config import load
from recall_agent.train.run import DRY, loop

REQUIRED_TAGS = {  # the dashboards the owner asked for (the trainer's loss/KL/grad norm/lr come from Halo's own logs)
    "reward/mean", "reward/std", "solve/all", "solve/cold", "solve/warm", "episode/tool_calls",
    "episode/gen_tokens", "episode/prompt_tokens", "episode/wall_s", "episode/compactions", "episode/replays",
    "episode/loop_stop_share", "curriculum/level", "curriculum/rolling_solve", "policy/serving", "policy/published",
    "policy/lag_versions", "policy/stall_s", "throughput/episodes_per_h", "throughput/calls_per_s",
    "throughput/completion_tok_per_s", "staleness/mean", "trainer/rows"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def dry_cfg(run_dir, **kw):
    return load(None, **{**DRY, "run_dir": str(run_dir), "upstream": f"http://127.0.0.1:{free_port()}",
                         "gateway_port": free_port(), **kw})


def tags(run_dir) -> set:
    out = set()
    for part in ("loop", "trainer"):
        out |= {json.loads(x)["tag"] for x in (run_dir / "tb" / part / "metrics.jsonl").read_text().splitlines()}
    return out


def test_the_dry_run_trains_publishes_reloads_and_resumes(tmp_path):
    cfg = dry_cfg(tmp_path, max_rounds=5)
    out = asyncio.run(loop(cfg, dry_run=True, metrics_every_s=0.1, log=lambda *_: None))

    # the trainer published five versions from rollout data, and the server ended on the newest one
    assert out["published"] == [1, 2, 3, 4, 5] and out["serving"] == 5
    assert out["swaps"] and all(s["drained"] for s in out["swaps"]) and out["swaps"][-1]["version"] == 5
    assert out["gateway"].get("upstream_errors", 0) == out["gateway"].get("gate_timeouts", 0) == 0
    # every model call went through the gateway; the difference is calls cut off when the loop stopped
    assert out["gateway"]["calls"] <= out["server_calls"] <= out["gateway"]["calls"] + out["gateway"].get("aborted_calls", 0) + cfg.n_episodes

    index = buffer.EpisodeStore(tmp_path).index()
    assert len({e["eid"] for e in index}) == len(index) > 0 and not any(e["error"] for e in index)
    assert {e["condition"] for e in index} == {"cold", "warm"}
    assert len({e["v_max"] for e in index}) > 1  # rollouts were collected under more than one policy version

    seen = set()
    for n in out["published"]:
        rows, meta = buffer.load_round(tmp_path, n)
        assert meta["latest_version"] == n - 1 and len(rows) >= cfg.min_rows
        for r in rows:
            m = r["meta"]
            # every row records the version that produced it; none is newer than the trainer or older than allowed
            assert 0 <= m["version"] <= n - 1 and m["staleness"] == n - 1 - m["version"] <= cfg.max_staleness
            assert (m["eid"], m["c"]) not in seen
            seen.add((m["eid"], m["c"]))
            assert len(r["completions"]) == len(r["advantages"]) == len(r["group_sizes"]) == 1 and r["group_sizes"][0] > 0
            assert r["completions"][0][0]["role"] == "assistant" and r["prompt"][0]["role"] == "system"
            # the reply says which policy wrote it (the fake server puts its version in the text)
            assert r["completions"][0][0]["content"].endswith(f"policy v{m['version']}")
        groups = buffer.complete_groups(index, cfg.samples)
        for g in {r["meta"]["group"] for r in rows}:  # no all-pass group trains, and every group has a reward spread
            assert not all(e["success"] for e in groups[g])
            rewards = {r["meta"]["eid"]: r["rewards"][0] for r in rows if r["meta"]["group"] == g}
            assert sum(1 for e in groups[g] if e["eid"] in rewards) >= 1 and len(groups[g]) == cfg.samples

    assert REQUIRED_TAGS <= tags(tmp_path), REQUIRED_TAGS - tags(tmp_path)
    assert {t for t in tags(tmp_path) if t.startswith("solve_site/")} <= {"solve_site/shop", "solve_site/forge", "solve_site/mail"}
    assert any(t.startswith("solve_site/") for t in tags(tmp_path))
    assert list((tmp_path / "tb" / "loop").glob("events.out.tfevents.*"))

    # ---- a crash and a restart: same directory, three more rounds
    seeds_before = {e["seed"] for e in index}
    cfg2 = dry_cfg(tmp_path, max_rounds=3)
    out2 = asyncio.run(loop(cfg2, dry_run=True, metrics_every_s=0.1, log=lambda *_: None))
    assert out2["published"] == [1, 2, 3, 4, 5, 6, 7, 8] and out2["serving"] == 8
    assert out2["swaps"][0]["version"] == 5  # the newest policy is served again before the first new episode
    index2 = buffer.EpisodeStore(tmp_path).index()
    new = index2[len(index):]
    assert new and len({e["eid"] for e in index2}) == len(index2)
    assert not {e["seed"] for e in new if not e["hint"]} & seeds_before  # no task seed is reused after the restart
    assert min(e["v_min"] for e in new) >= 5
    assert [p["version"] for p in serving.policies(tmp_path)] == list(range(1, 9))


def test_the_curriculum_moves_up_as_the_policy_improves(tmp_path):
    """The fake policy's solve odds rise with its version, so a longer run must leave level 0."""
    cfg = dry_cfg(tmp_path, max_rounds=14, window=6, promote_at=0.5, rows_per_round=12, min_rows=4, max_minutes=2.0)
    out = asyncio.run(loop(cfg, dry_run=True, metrics_every_s=0.1, log=lambda *_: None))
    index = buffer.EpisodeStore(tmp_path).index()
    assert out["level"] >= 1 and {e["level"] for e in index} >= {0, 1}
    hinted = {e["task_id"] for e in index if e["hint"]}
    assert hinted  # an all-fail group was retried with a hint ...
    plain = buffer.complete_groups([e for e in index if not e["hint"]], cfg.samples)
    for task_id in hinted:  # ... and only such a group
        assert any(not any(e["success"] for e in eps) for g, eps in plain.items() if g.startswith(task_id + "|"))


def test_the_trainer_process_is_restarted_when_it_dies_and_when_it_asks_to_be(tmp_path):
    """Exit code 75 is a planned restart (ROUNDS_PER_PROCESS), any other non-zero code a crash, 0 the end."""
    from recall_agent.train.run import supervise_trainer

    script = tmp_path / "trainer.sh"
    script.write_text('n=$(cat "$RUN_DIR/n" 2>/dev/null || echo 0); echo $((n + 1)) > "$RUN_DIR/n"\n'
                      'echo "run $n gpu=$TRAINER_GPU cfg=$LOOP_CONFIG"\n'
                      'case $n in 0) exit 75 ;; 1) exit 1 ;; 2) exit 75 ;; *) exit 0 ;; esac\n')
    cfg = dry_cfg(tmp_path, trainer_cmd=f"bash {script}", trainer_restarts=1)
    logs = []

    async def run():
        import recall_agent.train.run as mod
        real_sleep = asyncio.sleep
        mod.asyncio.sleep = lambda s: real_sleep(0)  # no backoff in the test
        try:
            await supervise_trainer(cfg, asyncio.Event(), logs.append)
        finally:
            mod.asyncio.sleep = real_sleep

    asyncio.run(run())
    assert (tmp_path / "n").read_text().strip() == "4"  # four starts: planned, crash, planned, finished
    assert sum("restart 1/1" in x for x in logs) == 1 and logs[-1] == "trainer finished"
    out = (tmp_path / "trainer.log").read_text()
    assert "run 0 gpu=b200" in out and f"cfg={tmp_path.resolve()}/config.json" in out
