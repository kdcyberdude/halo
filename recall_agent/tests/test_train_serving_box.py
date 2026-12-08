"""The box side of the training loop: folded checkpoints on disk, restarts through extra.restart_cmd (one server and
rolling), runs/train/box_serve.py and runs/train/box_eval.py. No GPU and no docker: the servers are fake.FakeServer,
docker and gq are replaced."""
import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

from recall_agent.train import fake, fold, serving
from recall_agent.train.config import Config
from recall_agent.train.gateway import Gateway
from tests.test_train_parts import CHAT, free_port, read_all

REPO = Path(__file__).resolve().parents[2]
SHARD = "model-00001-of-00001.safetensors"
KEY = "model.llm.layers.0.attn.wq_du.weight"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "runs" / "train" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


box_serve, box_eval = load("box_serve"), load("box_eval")


def zero_adapter(path) -> None:
    fake.write_fake_adapter(path, 1)
    ad = read_all(path / "adapter_model.safetensors")
    b = f"{fake.LORA_MODULE}.lora_B.weight"
    fold.write_safetensors(path / "adapter_model.safetensors", {k: ("F32", v * 0 if k == b else v) for k, v in ad.items()})


# ---------------------------------------------------------------------------------------------- folded checkpoints
def test_a_folded_checkpoint_links_what_it_does_not_change_and_never_writes_into_the_base(tmp_path):
    fake.write_fake_release(tmp_path / "base")
    fake.write_fake_adapter(tmp_path / "ad", 1)
    before = (tmp_path / "base" / SHARD).read_bytes()
    info = fold.fold(tmp_path / "base", tmp_path / "ad", tmp_path / "out")
    assert info["tensors"] == 1 and info["linked"] == info["copied"] - 1  # only the shard it writes is its own copy
    assert (tmp_path / "out" / SHARD).stat().st_ino != (tmp_path / "base" / SHARD).stat().st_ino
    assert (tmp_path / "out" / "config.json").stat().st_ino == (tmp_path / "base" / "config.json").stat().st_ino
    assert (tmp_path / "base" / SHARD).read_bytes() == before
    with pytest.raises(ValueError):
        fold.fold(tmp_path / "base", tmp_path / "ad", tmp_path / "base")


def test_a_zero_adapter_gives_the_bases_bytes_and_a_later_real_fold_into_that_directory_leaves_the_base_alone(tmp_path):
    fake.write_fake_release(tmp_path / "base")
    zero_adapter(tmp_path / "zero")
    fake.write_fake_adapter(tmp_path / "ad", 2)
    before = (tmp_path / "base" / SHARD).read_bytes()
    info = fold.fold(tmp_path / "base", tmp_path / "zero", tmp_path / "out")
    assert info["tensors"] == 0 and info["zero"] == 1
    assert (tmp_path / "out" / SHARD).read_bytes() == before
    info = fold.fold(tmp_path / "base", tmp_path / "ad", tmp_path / "out")  # the shard was a link to the base's
    assert info["tensors"] == 1 and (tmp_path / "base" / SHARD).read_bytes() == before
    assert not np.array_equal(read_all(tmp_path / "out" / SHARD)[KEY], read_all(tmp_path / "base" / SHARD)[KEY])


def test_adapters_the_fold_cannot_represent_are_refused(tmp_path):
    fake.write_fake_release(tmp_path / "base")
    for field in ({"use_dora": True}, {"use_rslora": True}, {"rank_pattern": {"q_proj": 4}}, {"modules_to_save": ["head"]}):
        fake.write_fake_adapter(tmp_path / "ad", 1)
        cfg = json.loads((tmp_path / "ad" / "adapter_config.json").read_text())
        (tmp_path / "ad" / "adapter_config.json").write_text(json.dumps({**cfg, **field}))
        with pytest.raises(ValueError):
            fold.fold(tmp_path / "base", tmp_path / "ad", tmp_path / "out")
        assert not (tmp_path / "out" / SHARD).exists()


def test_versioned_folds_are_complete_or_absent_reused_by_hash_and_pruned_to_the_newest(tmp_path):
    fake.write_fake_release(tmp_path / "base")
    root = tmp_path / "served"
    for v in (1, 2, 3):
        fake.write_fake_adapter(tmp_path / f"ad{v}", v)
        out, info = fold.fold_version(tmp_path / "base", tmp_path / f"ad{v}", root, v)
        assert out == root / f"v{v:05d}" and info["tensors"] == 1 and not list(root.glob("*.tmp"))
    mtime = (root / "v00003" / SHARD).stat().st_mtime_ns
    assert fold.fold_version(tmp_path / "base", tmp_path / "ad3", root, 3)[1].get("reused")
    assert (root / "v00003" / SHARD).stat().st_mtime_ns == mtime
    _, info = fold.fold_version(tmp_path / "base", tmp_path / "ad2", root, 3)  # other adapter under the same number
    assert not info.get("reused")
    assert np.array_equal(read_all(root / "v00003" / SHARD)[KEY], read_all(root / "v00002" / SHARD)[KEY])
    assert fold.prune(root, 1, protect=[root / "v00001"]) == [str(root / "v00002")]
    assert sorted(p.name for p in root.iterdir()) == ["v00001", "v00003"]
    assert (tmp_path / "base" / "config.json").exists()


# ---------------------------------------------------------------------------------------------- restart_cmd
def restart_script(tmp_path) -> str:
    """Stands in for box_serve.py: records the call; exits with the code in fail/<port> if that file exists."""
    (tmp_path / "fail").mkdir()
    script = tmp_path / "restart.sh"
    script.write_text(f'echo "$PORT $MODEL_PATH" >> {tmp_path}/restarts\n'
                      f'[ -f {tmp_path}/fail/$PORT ] && exit $(cat {tmp_path}/fail/$PORT)\nexit 0\n')
    return f"bash {script}"


async def box(tmp_path, n: int, body):
    servers = [fake.FakeServer(free_port()) for _ in range(n)]
    for s in servers:
        await s.start()
    ups = [f"http://127.0.0.1:{s.port}" for s in servers]
    gw = Gateway(",".join(ups), port=free_port())
    await gw.start()
    fake.write_fake_release(tmp_path / "base")
    cfg = Config(run_dir=str(tmp_path / "run"), reload="restart", base_release=str(tmp_path / "base"), upstream=",".join(ups),
                 reload_timeout_s=20, drain_timeout_s=5, start_timeout_s=10,
                 extra={"restart_cmd": restart_script(tmp_path), "keep_folded": 1})
    cfg.run.mkdir(parents=True, exist_ok=True)

    def publish(v):
        fake.write_fake_adapter(cfg.run / "policies" / f"v{v:05d}", v)
        return serving.publish(cfg.run, v, cfg.run / "policies" / f"v{v:05d}")

    def restarts():
        f = tmp_path / "restarts"
        return [(int(line.split()[0]), Path(line.split()[1]).name) for line in f.read_text().splitlines()] if f.exists() else []

    try:
        async with httpx.AsyncClient(timeout=20) as http:
            return await body(servers, ups, gw, serving.Watcher(cfg, gw, log=lambda *_: None), publish, restarts, http)
    finally:
        await gw.stop()
        for s in servers:
            await s.stop()


def test_one_server_is_restarted_through_restart_cmd_and_a_rolled_back_failure_keeps_the_old_version(tmp_path):
    async def body(servers, ups, gw, watcher, publish, restarts, http):
        port = servers[0].port
        assert await watcher.swap(publish(1))
        assert gw.version == 1 and restarts() == [(port, "v00001")] and watcher.swaps[-1]["drained"]
        (tmp_path / "fail" / str(port)).write_text("1")
        assert not await watcher.swap(publish(2))
        assert gw.version == 1 and gw._open.is_set() and watcher.failures == 1
        (tmp_path / "fail" / str(port)).unlink()
        assert await watcher.swap(publish(3))
        assert gw.version == 3 and restarts()[-1] == (port, "v00003")
        assert sorted(p.name for p in (tmp_path / "run" / "served").iterdir()) == ["v00003"]  # keep_folded 1

    asyncio.run(box(tmp_path, 1, body))


def test_several_servers_restart_one_at_a_time_and_calls_are_answered_meanwhile(tmp_path):
    async def body(servers, ups, gw, watcher, publish, restarts, http):
        seen, stop = [], asyncio.Event()

        async def traffic():  # two episodes per server, calling all the time
            while not stop.is_set():
                for eid in ("e0", "e1", "e2", "e3", "e4", "e5"):
                    r = await http.post(f"{gw.url(eid)}/chat/completions", json=CHAT)
                    seen.append((r.status_code, gw.version, list(gw.upstreams)))
                await asyncio.sleep(0.01)

        task = asyncio.create_task(traffic())
        assert await watcher.swap(publish(1))
        stop.set()
        await task
        swap = watcher.swaps[-1]
        assert [p for p, _ in restarts()] == [s.port for s in servers] and {m for _, m in restarts()} == {"v00001"}
        assert gw.version == 1 and gw.upstreams == ups and swap["out_of_rotation"] == [] and swap["drained"]
        assert swap["stall_s"] < swap["roll_s"] and all(code == 200 for code, _, _ in seen) and len(seen) > 6
        # while the version was still 0, server 0 was either in the table or its episodes ran on server 1
        assert all(route[0] in (ups[0], ups[1]) for _, version, route in seen if version == 0)

    asyncio.run(box(tmp_path, 3, body))


def test_a_rolling_restart_whose_first_server_fails_changes_nothing_and_a_later_failure_leaves_that_server_out(tmp_path):
    async def body(servers, ups, gw, watcher, publish, restarts, http):
        (tmp_path / "fail" / str(servers[0].port)).write_text("1")  # failed, old checkpoint put back
        assert not await watcher.swap(publish(1))
        assert gw.version == 0 and gw.upstreams == ups and gw._open.is_set() and len(restarts()) == 1
        (tmp_path / "fail" / str(servers[0].port)).unlink()
        (tmp_path / "fail" / str(servers[2].port)).write_text("2")  # state unknown
        assert await watcher.swap(publish(2))
        assert gw.version == 2 and gw.upstreams == [ups[0], ups[1], ups[0]]
        assert watcher.swaps[-1]["out_of_rotation"] == [ups[2]]
        assert (tmp_path / "run" / "served" / "v00001").exists()  # not pruned while a server may still read an old one
        (tmp_path / "fail" / str(servers[2].port)).unlink()
        assert await watcher.swap(publish(3))  # the next swap restarts it and takes it back
        assert gw.version == 3 and gw.upstreams == ups and watcher.swaps[-1]["out_of_rotation"] == []
        assert sorted(p.name for p in (tmp_path / "run" / "served").iterdir()) == ["v00003"]

    asyncio.run(box(tmp_path, 3, body))


def test_the_disk_reload_can_rewrite_the_one_directory_the_containers_mount_and_name_it_as_they_see_it(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "secret")

    async def run():
        server = fake.FakeServer(free_port(), admin_key="secret")
        await server.start()
        gw = Gateway(f"http://127.0.0.1:{server.port}", port=free_port())
        await gw.start()
        try:
            fake.write_fake_release(tmp_path / "base")
            slot, mount = tmp_path / "slot", tmp_path / "model"  # the container's /model
            mount.symlink_to(slot)
            cfg = Config(run_dir=str(tmp_path / "run"), reload="sglang_disk", base_release=str(tmp_path / "base"),
                         upstream=gw.upstream, reload_timeout_s=10, drain_timeout_s=5, extra={"sglang_slot": str(slot), "sglang_model_path": str(mount)})
            watcher, seen = serving.Watcher(cfg, gw, log=lambda *_: None), []
            for v in (1, 2):
                fake.write_fake_adapter(tmp_path / f"ad{v}", v)
                assert await watcher.swap(serving.publish(tmp_path / "run", v, tmp_path / f"ad{v}"))
                seen.append(read_all(slot / SHARD)[KEY])
            assert server.loaded_paths == [str(mount)] * 2 and gw.version == server.version == 2
            base = read_all(tmp_path / "base" / SHARD)[KEY]
            assert not np.array_equal(seen[0], base) and not np.array_equal(seen[1], seen[0])  # base + its own delta each time
            fold.fold(tmp_path / "base", tmp_path / "ad2", tmp_path / "fresh")
            assert np.array_equal(seen[1], read_all(tmp_path / "fresh" / SHARD)[KEY])
        finally:
            await gw.stop()
            await server.stop()

    asyncio.run(run())


# ---------------------------------------------------------------------------------------------- box_serve.py
OLD_ARGS = ["sglang", "serve", "--model-path", "/model", "--served-model-name", "mini", "--speculative-algorithm", "DSPARK",
            "--enable-multimodal", "--enable-hierarchical-cache", "--hicache-size", "40", "--chunked-prefill-size", "2048",
            "--mem-fraction-static", "0.81", "--swa-full-tokens-ratio", "0.15", "--chunked-prefill-size", "1024",
            "--context-length", "65536", "--max-running-requests", "3", "--port", "30000"]


def test_flags_are_read_as_sglang_resolves_them_and_turned_into_the_serve_scripts_environment():
    want = box_serve.flags(OLD_ARGS)
    assert want["--chunked-prefill-size"] == "1024" and want["--enable-multimodal"] is True and want["--port"] == "30000"
    assert box_serve.serve_env(want) == {"SPEC": "1", "MM": "1", "HICACHE": "1", "MEMFRAC": "0.81", "SWA": "0.15",
                                         "CTX": "65536", "MRR": "3", "EXTRA": ""}
    plain = box_serve.flags([a for a in OLD_ARGS if a not in ("--enable-multimodal", "--speculative-algorithm", "DSPARK")])
    assert box_serve.serve_env(plain)["MM"] == "0" and box_serve.serve_env(plain)["SPEC"] == "0"


class FakeDocker:
    """One container; `script(env)` gives the sglang arguments a copy of gpus_serve.sh would start it with."""

    def __init__(self, script):
        self.script, self.calls, self.policy = script, [], "unless-stopped"
        self.container = {"args": OLD_ARGS, "restart": "unless-stopped", "running": True, "restarts": 0, "model": "/models/base"}

    def inspect(self, name):
        return self.container

    def remove(self, name, timeout_s=0):
        self.calls.append("rm")
        self.container = None

    def run(self, cmd, env=None, **kw):
        if cmd[0] == "bash":
            assert self.container is None  # the old one is gone before gpus_serve.sh runs
            self.calls.append(("serve", cmd[3], {k: env[k] for k in ("MM", "SWA", "MRR", "EXTRA")}))
            self.container = {"args": self.script(env), "restart": "no", "running": True, "restarts": 0, "model": cmd[3]}
        elif cmd[:3] == ["docker", "update", "--restart"]:
            self.container["restart"] = cmd[3]
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()


def stale_script(env):  # the Mac's copy on 2026-12-07: chunked prefill 2048 hard-coded
    return ["sglang", "serve", "--model-path", "/model", "--served-model-name", "mini", "--speculative-algorithm", "DSPARK",
            *(["--enable-multimodal"] if env["MM"] == "1" else []), "--enable-hierarchical-cache", "--hicache-size", "40",
            "--chunked-prefill-size", "2048", "--mem-fraction-static", env["MEMFRAC"], "--swa-full-tokens-ratio", env["SWA"],
            *env["EXTRA"].split(), "--context-length", env["CTX"], "--max-running-requests", env["MRR"], "--port", "30000"]


def patched(monkeypatch, tmp_path, docker, healthy):
    monkeypatch.setattr(box_serve, "inspect", docker.inspect)
    monkeypatch.setattr(box_serve, "remove", docker.remove)
    monkeypatch.setattr(box_serve.subprocess, "run", docker.run)
    monkeypatch.setattr(box_serve, "gpus_serve", lambda: "gpus_serve.sh")
    monkeypatch.setattr(box_serve, "wait_healthy", lambda port, name, timeout_s: healthy(docker.container["model"]))
    monkeypatch.setattr(box_serve, "first_request", lambda port, served: 0.5)
    new = tmp_path / "v00001"
    new.mkdir()
    for f in ("config.json", "model.safetensors.index.json"):
        (new / f).write_text("{}")
    return str(new.resolve())


def test_the_new_server_gets_the_flags_and_restart_policy_of_the_one_it_replaces_even_from_a_stale_serve_script(monkeypatch, tmp_path):
    docker = FakeDocker(stale_script)
    new = patched(monkeypatch, tmp_path, docker, lambda model: True)
    out = box_serve.serve(2, new, log=lambda m: None)
    assert out["ok"] and out["previous_model"] == "/models/base" and out["first_request_s"] == 0.5
    assert box_serve.flags(docker.container["args"]) == box_serve.flags(OLD_ARGS) and docker.container["restart"] == "unless-stopped"
    serves = [c for c in docker.calls if c != "rm"]
    assert [c[2]["EXTRA"] for c in serves] == ["", "--chunked-prefill-size 1024"] and all(c[2]["MM"] == "1" for c in serves)


def test_a_checkpoint_that_does_not_come_up_is_replaced_by_the_previous_one(monkeypatch, tmp_path):
    docker = FakeDocker(stale_script)
    new = patched(monkeypatch, tmp_path, docker, lambda model: model == "/models/base")
    out = box_serve.serve(2, new, log=lambda m: None)
    assert not out["ok"] and out["rolled_back"] and docker.container["model"] == "/models/base"
    assert box_serve.flags(docker.container["args"]) == box_serve.flags(OLD_ARGS)
    with pytest.raises(SystemExit):  # not a checkpoint: the running server is not touched
        box_serve.serve(2, str(tmp_path), log=lambda m: None)
    assert docker.container["model"] == "/models/base"


# ---------------------------------------------------------------------------------------------- box_eval.py
def row(t, cond, success, end="success", calls=10, tokens=1000, wall=60.0):
    return {"template_id": t, "condition": cond, "seed": 7400, "split": "train", "success": success, "end": end, "error": None,
            "n_tool_calls": calls, "n_turns": calls, "prompt_tokens": tokens, "completion_tokens": 100, "wall_time_s": wall,
            "bench_rev": "v3.1", "harness_rev": "h", "reasoning_effort": "off", "messages": ["long"]}


def test_scores_expect_one_row_per_task_and_take_medians_over_solved_rows_only(tmp_path):
    rows = {"a.v3.x": [row("a.v3.x", "task", True, calls=10, tokens=1000, wall=50)],
            "a.v3.y": [row("a.v3.y", "task", True, calls=4, tokens=500, wall=20),
                       row("a.v3.y_longer", "task", True)],  # --templates also matches longer ids
            "a.v3.z": [row("a.v3.z", "task", False, end="turn_limit", calls=99)],
            "a.v3.err": [row("a.v3.err", "task", False, end="error")]}
    for t, rs in rows.items():
        (tmp_path / t).mkdir()
        (tmp_path / t / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    read = box_eval.read_rows(tmp_path, ["a.v3.x", "a.v3.y", "a.v3.z", "a.v3.err", "a.v3.none"])
    assert len(read) == 4 and "messages" not in read[0]
    s = box_eval.scores(read, 5)
    assert (s["n"], s["expected"], s["solved"], s["errors"]) == (4, 5, 2, 1)
    assert s["solved_median_tool_calls"] == 7 and s["solved_median_tokens"] == 850 and s["solved_median_wall_s"] == 35
    assert s["ends"] == {"success": 2, "error": 1, "turn_limit": 1}
    assert box_eval.scores([], 2)["solved_median_tool_calls"] is None


def test_the_dev_slice_is_train_pool_only_spread_over_the_sites_and_test_templates_are_refused():
    names = box_eval.slice_names((REPO / "ops/experiments/dev_slice.txt").read_text())
    train = set((REPO / "ops/experiments/pool86_train.txt").read_text().split())
    test = set((REPO / "ops/experiments/pool86_test.txt").read_text().split())
    assert 14 <= len(names) <= 16 and {n.split(".")[0] for n in names} == {"cross", "forge", "forum", "mail", "network", "shop"}
    from recall_agent.tasks import TEMPLATES
    box_eval.check_slice(names, train, test, {t: TEMPLATES[t].split for t in names})
    for bad in ([sorted(test)[0]], names[:1] * 2, [], ["nope.v3.x"]):
        with pytest.raises(SystemExit):
            box_eval.check_slice(bad, train, test, {t: "train" for t in bad})
    with pytest.raises(SystemExit):  # in the list, but the frozen benchmark says test
        box_eval.check_slice(names[:1], train, test, {names[0]: "test"})
    assert box_eval.SEED == 7400 and box_eval.SEED not in box_eval.FORBIDDEN_SEEDS


def test_eval_runs_one_live_task_with_the_current_harness():
    env = box_eval.JOB_ENV.format(project="/project")
    common = box_eval.COMMON.format(seed=7400, mode="off", keep="/keep")
    cmd = box_eval.EVAL_CMD.format(env=env, D="/bench", project="/project", common=common, split="test", t="T", out="/out")
    assert "PYTHONPATH=/project/recall_agent" in cmd
    assert "/bench/venv/bin/python -m recall_agent.eval" in cmd
    assert "--harness pi" in cmd and "--live-recall" in cmd and "--n-per-template 1" in cmd
    assert "--condition" not in cmd


def test_only_the_newest_complete_policy_without_an_eval_directory_is_picked(tmp_path, monkeypatch):
    monkeypatch.delenv("VERSION", raising=False)
    p = box_eval.Pass(str(tmp_path))
    p.root.mkdir()
    assert p.pick(serving.policies(tmp_path)) is None
    for v in (1, 2):
        fake.write_fake_adapter(tmp_path / "policies" / f"v{v:05d}", v)
        serving.publish(tmp_path, v, tmp_path / "policies" / f"v{v:05d}")
    assert p.pick(serving.policies(tmp_path))["version"] == 2
    (p.root / "v00002").mkdir()  # claimed, running, done or failed: never again
    assert p.pick(serving.policies(tmp_path)) is None
    serving.publish(tmp_path, 3, tmp_path / "policies" / "v00003")  # in the manifest, files not synced yet
    assert p.pick(serving.policies(tmp_path)) is None
    monkeypatch.setenv("VERSION", "1")
    assert p.pick(serving.policies(tmp_path))["version"] == 1


def test_workers_share_the_template_list_wait_for_go_and_stop_when_the_hold_is_released(tmp_path):
    for sub in ("todo", "claimed", "done"):
        (tmp_path / sub).mkdir()
    names = ["a.v3.x", "a.v3.y", "a.v3.z"]
    for i, t in enumerate(names):
        (tmp_path / "todo" / f"{i:03d}_{t}").touch()
    box_eval.write_json(tmp_path / "plan.json", {"hold_max_s": 60, "cmds": {t: f"echo {t} >> {tmp_path}/ran" for t in names}})
    (tmp_path / "hold").touch()

    async def run():
        workers = [asyncio.create_task(asyncio.to_thread(box_eval.worker, tmp_path)) for _ in range(2)]
        await asyncio.sleep(0.5)
        assert not (tmp_path / "ran").exists()  # the folded checkpoint is not served yet
        (tmp_path / "go").touch()
        for _ in range(200):
            if len(list((tmp_path / "done").iterdir())) == 3:
                break
            await asyncio.sleep(0.1)
        assert not any(w.done() for w in workers)  # they keep their queue slots
        (tmp_path / "hold").unlink()
        await asyncio.gather(*workers)

    asyncio.run(run())
    assert sorted((tmp_path / "ran").read_text().split()) == names  # each template once
    assert all(json.loads((tmp_path / "done" / t).read_text())["exit"] == 0 for t in names)


def test_a_pass_that_died_is_closed_by_the_next_call_the_old_model_put_back_and_never_run_again(tmp_path, monkeypatch):
    monkeypatch.setattr(box_eval, "Q", tmp_path / "q")
    monkeypatch.delenv("VERSION", raising=False)
    fake.write_fake_adapter(tmp_path / "policies" / "v00001", 1)
    serving.publish(tmp_path, 1, tmp_path / "policies" / "v00001")
    p = box_eval.Pass(str(tmp_path))
    d = p.root / "v00001"
    d.mkdir(parents=True)
    for flag in ("go", "hold"):
        (d / flag).touch()
    box_eval.write_json(d / "state.json", {"state": "running", "tag": "tr-x-v00001-", "folded": "/served/v00001", "previous_model": "/models/base"})
    served = []
    monkeypatch.setattr(box_serve, "inspect", lambda name: {"model": "/served/v00001"})
    monkeypatch.setattr(box_serve, "serve", lambda gpu, model: served.append((gpu, model)) or {"ok": True})
    assert p.recover()
    assert served == [(2, "/models/base")] and not (d / "go").exists() and not (d / "hold").exists()
    assert json.loads((d / "state.json").read_text())["state"] == "failed"
    assert p.pick(serving.policies(tmp_path)) is None  # its directory is still the claim
    assert p.recover() and len(served) == 1  # nothing left to close
