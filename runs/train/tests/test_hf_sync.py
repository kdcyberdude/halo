"""The trainer as an HF Job, without the Hub: hf_trainer.py (the bundle, the refusals, the state repo), hf_job_entry.sh
(run as a local process from an unpacked bundle), sync_hf.sh (the bucket exchange; the installed hf CLI on a local
directory, tests/fake_hf.py) and trainer.sh's GPU gate. Run from recall_agent:
  uv run --no-sync pytest -q ../runs/train/tests/test_hf_sync.py
No network call is made and no job is submitted."""
import base64
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
REPO = TRAIN.parent.parent
sys.path[:0] = [str(TRAIN), str(HERE)]

import hf_trainer  # noqa: E402
from fake_hf import FakeRepoApi  # noqa: E402

SYNC = str(TRAIN / "sync_hf.sh")


@pytest.fixture
def env(tmp_path):
    e = {**os.environ, "HF_CLI": f"{sys.executable} {HERE / 'fake_hf.py'}", "FAKE_HF_ROOT": str(tmp_path / "buckets"),
         "FAKE_HF_LOG": str(tmp_path / "hub.log"), "FAKE_HF_REPOS": str(tmp_path / "repos"), "HF_BUCKET": "u/b",
         "HF_RUN": "r1", "HF_TOKEN": "dummy"}
    for k in ("HF_HUB_ENABLE_HF_TRANSFER", "FAKE_HF_FAIL", "RUN_DIR", "LOOP_CONFIG", "PROBE", "EXTRA"):
        e.pop(k, None)
    return e


def sync(env, run_dir, *args, fail=None):
    e = {**env, "RUN_DIR": str(run_dir)}
    if fail:
        e["FAKE_HF_FAIL"] = fail
    return subprocess.run(["bash", SYNC, *args], env=e, capture_output=True, text=True, timeout=120)


def hub_log(env) -> list[tuple[str, str]]:
    """(op, bucket path) of every transferred file, in order."""
    p = Path(env["FAKE_HF_LOG"])
    return [(r["op"], path) for r in map(json.loads, p.read_text().splitlines()) for path in r["paths"]] if p.exists() else []


def episode(run: Path, eid: str) -> None:
    (run / "episodes").mkdir(parents=True, exist_ok=True)
    (run / "episodes" / f"{eid}.json.gz").write_bytes(b"payload of " + eid.encode())
    with open(run / "episodes.jsonl", "a") as f:
        f.write(json.dumps({"eid": eid, "payload": True}) + "\n")


def publish(run: Path, n: int, listed: bool = True) -> None:
    d = run / "policies" / f"v{n:05d}"
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"adapter %d" % n)
    (d / "optimizer.pt").write_bytes(b"optimizer %d" % n)
    if listed:
        with open(run / "policies" / "manifest.jsonl", "a") as f:
            f.write(json.dumps({"version": n, "path": f"policies/v{n:05d}"}) + "\n")


def names(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


# ---- sync_hf.sh: the bucket exchange ----

def test_rollout_uploads_payloads_before_the_index_and_only_complete_lines(env, tmp_path):
    run = tmp_path / "rollout"
    run.mkdir()
    (run / "config.json").write_text("{}")
    episode(run, "e1")
    episode(run, "e2")
    with open(run / "episodes.jsonl", "a") as f:
        f.write('{"eid": "e3", "pay')  # a line still being written
    r = sync(env, run)
    assert r.returncode == 0, r.stderr
    up = [p for op, p in hub_log(env) if op == "upload"]
    assert up.index("runs/r1/episodes.jsonl") > max(up.index(f"runs/r1/episodes/{e}.json.gz") for e in ("e1", "e2"))
    remote = tmp_path / "buckets/u/b/runs/r1"
    assert [json.loads(x)["eid"] for x in (remote / "episodes.jsonl").read_text().splitlines()] == ["e1", "e2"]
    assert (remote / "config.json").exists()


def test_trainer_gets_the_index_only_after_every_payload_it_names(env, tmp_path):
    run, job = tmp_path / "rollout", tmp_path / "job"
    run.mkdir()
    (run / "config.json").write_text("{}")
    episode(run, "e1")
    episode(run, "e2")
    assert sync(env, run, "rollout", "up").returncode == 0
    job.mkdir()
    r = sync(env, job, "trainer", "down", fail="download:.*e2")
    assert r.returncode != 0
    assert not (job / "episodes.jsonl").exists() and names(job / "episodes") == []  # nothing half-installed
    r = sync(env, job, "trainer", "down")
    assert r.returncode == 0, r.stderr
    assert names(job / "episodes") == ["e1.json.gz", "e2.json.gz"]
    assert (job / "episodes" / "e2.json.gz").read_bytes() == b"payload of e2"
    assert len((job / "episodes.jsonl").read_text().splitlines()) == 2
    episode(run, "e3")  # uploaded after the trainer's first pass
    assert sync(env, run).returncode == 0 and sync(env, job, "trainer").returncode == 0
    assert "e3.json.gz" in names(job / "episodes") and len((job / "episodes.jsonl").read_text().splitlines()) == 3


def test_policies_reach_the_rollout_side_whole_and_before_the_manifest(env, tmp_path):
    job, run = tmp_path / "job", tmp_path / "rollout"
    job.mkdir()
    run.mkdir()
    publish(job, 1)
    publish(job, 2)
    publish(job, 3, listed=False)  # the trainer is still writing it
    (job / "tb" / "trainer").mkdir(parents=True)
    (job / "tb" / "trainer" / "metrics.jsonl").write_text("{}\n")
    r = sync(env, job, "trainer", "up")
    assert r.returncode == 0, r.stderr
    remote = tmp_path / "buckets/u/b/runs/r1"
    assert names(remote / "policies") == ["manifest.jsonl", "v00001", "v00002"]
    up = [p for op, p in hub_log(env) if op == "upload"]
    assert up.index("runs/r1/policies/manifest.jsonl") > up.index("runs/r1/policies/v00002/optimizer.pt")
    r = sync(env, run, fail="download:.*v00002/optimizer")
    assert r.returncode != 0
    assert names(run / "policies") == []  # no directory with a part of a policy, no manifest
    r = sync(env, run)
    assert r.returncode == 0, r.stderr
    assert names(run / "policies") == ["manifest.jsonl", "v00001", "v00002"]
    assert (run / "policies/v00002/optimizer.pt").read_bytes() == b"optimizer 2"
    assert (run / "tb/trainer/metrics.jsonl").exists()
    assert sync(env, run).returncode == 0  # a pass with nothing new


def test_bucket_restore_takes_the_newest_policy_and_a_failed_one_changes_nothing(env, tmp_path):
    job, again = tmp_path / "job", tmp_path / "job2"
    job.mkdir()
    again.mkdir()
    r = sync(env, again, "trainer", "restore")
    assert r.returncode == 0 and "first start" in r.stdout and names(again) == [".sync_hf"]
    publish(job, 1)
    publish(job, 2)
    (job / "rounds").mkdir()
    (job / "rounds" / "round-1.json").write_text("{}")
    assert sync(env, job, "trainer", "up").returncode == 0
    r = sync(env, again, "trainer", "restore", fail="download:.*optimizer")
    assert r.returncode != 0 and names(again) == [".sync_hf"]
    r = sync(env, again, "trainer", "restore")
    assert r.returncode == 0, r.stderr
    assert names(again / "policies") == ["manifest.jsonl", "v00002"]
    assert len((again / "policies/manifest.jsonl").read_text().splitlines()) == 2
    assert names(again / "rounds") == ["round-1.json"]


def test_a_pass_skips_while_another_runs_and_takes_over_a_dead_one(env, tmp_path):
    run = tmp_path / "rollout"
    (run / ".sync_hf" / "lock").mkdir(parents=True)
    (run / "config.json").write_text("{}")
    (run / ".sync_hf/lock/pid").write_text(str(os.getpid()))
    r = sync(env, run)
    assert r.returncode == 0 and "skipped" in r.stderr and hub_log(env) == []
    dead = subprocess.Popen(["true"])
    dead.wait()
    (run / ".sync_hf/lock/pid").write_text(str(dead.pid))
    r = sync(env, run)
    assert r.returncode == 0 and ("upload", "runs/r1/config.json") in hub_log(env)
    assert not (run / ".sync_hf/lock").exists()


# ---- trainer.sh: which GPU may train ----

def trainer_sh(tmp_path, gpu, **extra):
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    (stub / "timeout").write_text('#!/bin/sh\necho "ARGS $*"\n')
    (stub / "timeout").chmod(0o755)
    (tmp_path / "halo").mkdir(exist_ok=True)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"row_unit": "call"}))
    e = {k: v for k, v in os.environ.items() if k not in ("PROBE", "LOOP_CONFIG", "EXTRA")}
    e.update(PATH=f"{stub}:{e['PATH']}", RUN_DIR=str(tmp_path / "run"), TRAINER_GPU=gpu, HALO_ROOT=str(tmp_path / "halo"),
             **{"LOOP_CONFIG": str(cfg), **extra})
    return subprocess.run(["bash", str(TRAIN / "trainer.sh")], env=e, capture_output=True, text=True, timeout=30)


def test_trainer_sh_trains_on_rtx6000_and_probes_on_anything(tmp_path):
    for gpu in ("rtx6000", "h200", "b200"):
        r = trainer_sh(tmp_path, gpu)
        assert r.returncode == 0, r.stderr
        assert "--attn_implementation=sdpa" in r.stdout and "--probe" not in r.stdout
    r = trainer_sh(tmp_path, "h100")
    assert r.returncode == 2 and "h100" in r.stderr
    r = trainer_sh(tmp_path, "h100", PROBE="6000:64,9800:2000", LOOP_CONFIG="")
    assert r.returncode == 0 and "--probe 6000:64,9800:2000" in r.stdout, r.stderr
    r = trainer_sh(tmp_path, "rtx6000", PROBE="6000", LOOP_CONFIG="")
    assert r.returncode == 0, r.stderr


# ---- hf_trainer.py: submitting ----

class NoHub:
    def __init__(self, *a, **k):
        raise AssertionError("the Hub was contacted")


def test_a_gpu_job_needs_yes_gpu_and_the_default_is_one_rtx_pro_6000(monkeypatch, capsys):
    monkeypatch.setattr(hf_trainer, "HfApi", NoHub)
    monkeypatch.setattr(hf_trainer, "token", lambda: (_ for _ in ()).throw(AssertionError("the token was read")))
    with pytest.raises(SystemExit, match="--yes-gpu"):
        hf_trainer.main(["start", "r1", "--timeout", "30m", "--probe", "6000:64"])
    out = capsys.readouterr().out
    assert "rtx-pro-6000" in out and "blackwell-1.3.0" in out and "$2.75 per hour, at most $1.38" in out
    with pytest.raises(SystemExit, match="--yes-gpu"):
        hf_trainer.main(["start", "r1", "--timeout", "20h", "--flavor", "h200"])
    assert "$5.00 per hour, at most $100.00" in capsys.readouterr().out


def test_start_refuses_what_it_should(monkeypatch):
    monkeypatch.setattr(hf_trainer, "HfApi", NoHub)
    for args, why in ((["--timeout", "21h"], "at most 20h"), (["--timeout", "30m", "--fake"], "CPU flavor"),
                      (["--timeout", "30m", "--flavor", "cpu-basic"], "CPU flavor"),
                      (["--timeout", "30m", "--probe", "6k"], "--probe"),
                      (["--timeout", "30m", "--bucket", "u/b", "--sync-cmd", "x"], "one exchange"),
                      (["--timeout", "30m", "--network-alias", "trainer"], "--network-group"),
                      (["--timeout", "30m", "--secret", "NOT_SET_ANYWHERE_1"], "--secret")):
        with pytest.raises(SystemExit, match=why):
            hf_trainer.main(["start", "r1", *args])
    with pytest.raises(SystemExit):  # argparse: --timeout is required
        hf_trainer.main(["start", "r1"])


def test_start_submits_the_bundle_as_a_secret(monkeypatch, capsys):
    calls = {}

    class Api:
        def __init__(self, token=None):
            pass

        def list_jobs(self, **k):
            return []

        def run_job(self, **k):
            calls.update(k)
            return type("Job", (), {"id": "j1", "url": "u"})()

    monkeypatch.setattr(hf_trainer, "HfApi", Api)
    monkeypatch.setattr(hf_trainer, "token", lambda: "tok-for-test")
    monkeypatch.setenv("SHARE_KEY", "key-for-test")
    hf_trainer.main(["start", "r1", "--timeout", "30m", "--flavor", "cpu-basic", "--fake", "--state-repo", "u/state",
                     "--network-group", "g1", "--network-alias", "trainer", "--sync-cmd", "echo", "-e", "SYNC_EVERY_S=5",
                     "--secret", "SHARE_KEY"])
    assert calls["flavor"] == "cpu-basic" and calls["timeout"] == "30m" and calls["name"] == "halo-trainer-r1"
    assert calls["network_group"] == "g1" and calls["network_aliases"] == ["trainer"]
    assert set(calls["secrets"]) == {"HF_TOKEN", "CODE_B64", "SHARE_KEY"} and "volumes" not in calls
    env = calls["env"]
    assert env["STATE_REPO"] == "u/state" and env["SYNC_CMD"] == "echo" and env["SYNC_EVERY_S"] == "5" and env["RUN"] == "r1"
    said = capsys.readouterr().out + json.dumps(env)
    assert "tok-for-test" not in said and "key-for-test" not in said
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(calls["secrets"]["CODE_B64"]))) as tar:
        assert "runs/train/hf_job_entry.sh" in tar.getnames()


def test_the_bundle_holds_what_the_job_runs_and_unpacks_with_the_job_command(tmp_path):
    files = hf_trainer.code_files()
    code = hf_trainer.bundle(files)
    assert code == hf_trainer.bundle(files) and len(code) <= hf_trainer.MAX_BUNDLE_BYTES
    dests = {d for _, d in files}
    for need in ("runs/train/hf_job_entry.sh", "runs/train/trainer.sh", "runs/train/halo_offline_stream.py",
                 "runs/train/inkling_messages.py", "runs/train/sync_hf.sh", "runs/train/hf_trainer.py",
                 "runs/train/configs/halo-trainer.yaml", "recall_agent/recall_agent/__init__.py",
                 "recall_agent/recall_agent/train/buffer.py", *(f"halo_patch/{f}" for f in hf_trainer.PATCHED)):
        assert need in dests, need
    assert not any("/tests/" in d or "dry-run" in d for d in dests)
    out = tmp_path / "code"
    boot = hf_trainer.BOOT.replace(hf_trainer.CODE_DIR, str(out)).split(" && unset")[0]
    subprocess.run(["bash", "-c", boot], env={**os.environ, "CODE_B64": base64.b64encode(code).decode()}, check=True)
    assert (out / "runs/train/halo_offline_stream.py").read_bytes() == (TRAIN / "halo_offline_stream.py").read_bytes()
    assert os.access(out / "runs/train/trainer.sh", os.X_OK)


# ---- hf_trainer.py: the run's state in a model repo ----

def test_state_push_is_one_commit_of_what_changed_and_never_names_an_unfinished_policy(tmp_path):
    api, run = FakeRepoApi(tmp_path / "repos"), tmp_path / "run"
    run.mkdir()
    assert hf_trainer.state_push(api, "u/state", "r1", run) == 0 and not (tmp_path / "repos").exists()
    publish(run, 1)
    publish(run, 2, listed=False)
    with open(run / "policies/manifest.jsonl", "a") as f:
        f.write('{"version": 2, "path": "policies/v000')  # the line of v2 is being written
    (run / "rounds").mkdir()
    (run / "rounds/round-1.json").write_text("{}")
    (run / "rounds/round-2.jsonl.tmp").write_text("part")
    assert hf_trainer.state_push(api, "u/state", "r1", run) == 4
    repo = tmp_path / "repos/u/state/runs/r1"
    assert names(repo / "policies") == ["manifest.jsonl", "v00001"] and names(repo / "rounds") == ["round-1.json"]
    assert len((repo / "policies/manifest.jsonl").read_text().splitlines()) == 1
    assert len(api.commits) == 1
    assert hf_trainer.state_push(api, "u/state", "r1", run) == 0 and len(api.commits) == 1
    (run / "policies/manifest.jsonl").write_text('{"version": 1, "path": "policies/v00001"}\n{"version": 2, "path": "policies/v00002"}\n')
    api.fail = "commit:.*optimizer"
    with pytest.raises(ConnectionError):
        hf_trainer.state_push(api, "u/state", "r1", run)
    assert names(repo / "policies") == ["manifest.jsonl", "v00001"]  # a failed commit changes nothing
    api.fail = None
    assert hf_trainer.state_push(api, "u/state", "r1", run) == 3  # the two files of v2 and the manifest
    assert names(repo / "policies") == ["manifest.jsonl", "v00001", "v00002"]


def test_state_restore_resumes_from_the_newest_policy_or_changes_nothing(tmp_path):
    api, run, again = FakeRepoApi(tmp_path / "repos"), tmp_path / "run", tmp_path / "again"
    run.mkdir()
    again.mkdir()
    assert "first start" in hf_trainer.state_restore(api, "u/state", "r1", again)  # no repo
    publish(run, 1)
    publish(run, 2)
    (run / "rounds").mkdir()
    (run / "rounds/round-1.json").write_text("{}")
    (run / "tb/trainer").mkdir(parents=True)
    (run / "tb/trainer/metrics.jsonl").write_text("{}\n")
    hf_trainer.state_push(api, "u/state", "r1", run)
    assert "first start" in hf_trainer.state_restore(api, "u/state", "other-run", again)
    api.fail = "snapshot:.*v00002/optimizer"
    with pytest.raises(ConnectionError):
        hf_trainer.state_restore(api, "u/state", "r1", again)
    assert not any((again / d).exists() for d in ("rounds", "policies", "tb"))
    api.fail = None
    said = hf_trainer.state_restore(api, "u/state", "r1", again)
    assert "policies/v00002" in said and "1 rounds" in said
    assert names(again / "policies") == ["manifest.jsonl", "v00002"]
    assert (again / "policies/v00002/optimizer.pt").read_bytes() == b"optimizer 2"
    assert len((again / "policies/manifest.jsonl").read_text().splitlines()) == 2
    assert (again / "rounds/round-1.json").exists() and (again / "tb/trainer/metrics.jsonl").exists()
    assert "nothing restored" in hf_trainer.state_restore(api, "u/state", "r1", again)  # a second call is harmless


# ---- hf_job_entry.sh: the whole job as a local process ----

@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    """A dry run's directory: the config and the episodes the rollout side would have."""
    out = tmp_path_factory.mktemp("dry") / "run"
    subprocess.run([sys.executable, "-m", "recall_agent.train.run", "--dry-run", "--run-dir", str(out)],
                   cwd=REPO / "recall_agent", check=True, capture_output=True, timeout=120)
    return out


def wait_for(what, seconds=90):
    end = time.time() + seconds
    while time.time() < end:
        got = what()
        if got:
            return got
        time.sleep(0.5)
    raise AssertionError("timed out")


def test_job_entry_trains_exchanges_and_resumes(env, dry, tmp_path):
    code = tmp_path / "code"
    with tarfile.open(fileobj=io.BytesIO(hf_trainer.bundle(hf_trainer.code_files()))) as tar:
        tar.extractall(code)
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "uv").write_text(f'#!/bin/sh\nexec {sys.executable} {HERE / "fake_hf.py"} "$@"\n')  # `uv run hf_trainer.py state-*`
    (stub / "nvidia-smi").write_text('#!/bin/sh\necho "0, 97, 51234, 301.50"\necho "1, [N/A], 12, [N/A]"\n')
    for f in stub.iterdir():
        f.chmod(0o755)
    (tmp_path / "halo").mkdir()
    trainer = sys.executable + " -c " + hf_trainer.FAKE_TRAINER.split(" python -c ", 1)[1]
    job_env = {**env, "PATH": f"{stub}:{env['PATH']}", "RUN": "r1", "HALO_ROOT": str(tmp_path / "halo"),
               "SYNC_CMD": hf_trainer.BUCKET_SYNC, "STATE_REPO": "u/state", "SYNC_EVERY_S": "1", "STATE_EVERY_S": "1",
               "GPU_LOG_EVERY_S": "1", "TRAINER_CMD": trainer, "TRAINER_GPU": ""}

    def start(work):
        out = open(tmp_path / f"{work}.out", "w")
        return subprocess.Popen(["bash", str(code / "runs/train/hf_job_entry.sh")], env={**job_env, "WORK": str(tmp_path / work)},
                                stdout=out, stderr=subprocess.STDOUT)

    rollout = tmp_path / "rollout" / "r1"   # the rollout machine's run directory
    rollout.mkdir(parents=True)
    cfg = json.loads((dry / "config.json").read_text())
    cfg["max_rounds"] = 1   # one round for each trainer process: each "job" below publishes one policy and ends
    (rollout / "config.json").write_text(json.dumps(cfg))
    manifest = rollout / "policies" / "manifest.jsonl"
    versions = lambda: [json.loads(x)["version"] for x in manifest.read_text().splitlines()] if manifest.exists() else []  # noqa: E731

    job = start("w1")
    try:
        assert sync(env, rollout).returncode == 0   # config.json only: the job starts, the trainer waits for rows
        wait_for(lambda: (tmp_path / "w1/runs/r1/config.json").exists())
        time.sleep(3)
        assert job.poll() is None and versions() == []
        # episodes uploaded after the job started
        for line in (dry / "episodes.jsonl").read_text().splitlines():
            eid = json.loads(line)["eid"]
            (rollout / "episodes").mkdir(exist_ok=True)
            (rollout / "episodes" / f"{eid}.json.gz").write_bytes((dry / "episodes" / f"{eid}.json.gz").read_bytes())
            with open(rollout / "episodes.jsonl", "a") as f:
                f.write(line + "\n")
        assert sync(env, rollout).returncode == 0
        assert job.wait(timeout=120) == 0, (tmp_path / "w1.out").read_text()
    finally:
        job.poll() is None and job.kill()
    out1 = (tmp_path / "w1.out").read_text()
    assert "patched Halo files copied" in out1 and "fake trainer: round 1" in out1 and "state commit: done" in out1
    assert (tmp_path / "halo/halo/data/chat_render.py").exists()   # the patch files went over "Halo"
    assert sync(env, rollout).returncode == 0
    assert versions() == [1] and (rollout / "policies/v00001/adapter_model.safetensors").exists()
    gpu = [json.loads(x) for x in (rollout / "tb/gpu/metrics.jsonl").read_text().splitlines()]
    assert {"gpu0/utilization_pct", "gpu0/memory_used_mib", "gpu0/power_w", "gpu1/memory_used_mib"} == {g["tag"] for g in gpu}
    assert (rollout / "tb/trainer/metrics.jsonl").exists()
    state_repo = tmp_path / "repos/u/state/runs/r1"
    assert names(state_repo / "policies") == ["manifest.jsonl", "v00001"] and names(state_repo / "rounds")
    assert any("fake trainer: round 1" in p.read_text() for p in (state_repo / "logs").iterdir())

    # the same run name again, on a fresh disk: resumes at the next policy version
    job = start("w2")
    try:
        assert job.wait(timeout=120) == 0, (tmp_path / "w2.out").read_text()
    finally:
        job.poll() is None and job.kill()
    out2 = (tmp_path / "w2.out").read_text()
    assert "restored policies/v00001 (version 1)" in out2 and "fake trainer: round 2" in out2 and "round 1," not in out2
    assert sync(env, rollout).returncode == 0
    assert versions() == [1, 2] and (rollout / "policies/v00002/adapter_model.safetensors").exists()
    assert names(state_repo / "policies") == ["manifest.jsonl", "v00001", "v00002"]
    assert len(names(state_repo / "logs")) == 2

    # a cancelled job (SIGTERM) still makes its last exchange and state commit
    job = start("w3")
    try:
        wait_for(lambda: "restored policies/v00002" in (tmp_path / "w3.out").read_text())
        wait_for(lambda: list((tmp_path / "w3/runs/r1/logs").glob("*.log")) if (tmp_path / "w3/runs/r1/logs").is_dir() else None)
        time.sleep(2)
        job.send_signal(signal.SIGTERM)
        rc = job.wait(timeout=120)
    finally:
        job.poll() is None and job.kill()
    out3 = (tmp_path / "w3.out").read_text()
    assert "state commit: done" in out3 and rc != 0, out3
    assert any("stop signal" in p.read_text() for p in (state_repo / "logs").iterdir())
