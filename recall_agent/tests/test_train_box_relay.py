"""runs/train/box_episodes.py: the GPU box's rollouts are delivered into the cloud run's episode store so that the
trainer (share.sync + buffer.build_round) takes them like the cloud actor's own, and nothing else can get in."""
import gzip
import json
import threading

from recall_agent.train import buffer, share
from recall_agent.train.buffer import EpisodeStore
from tests.test_train_parts import ep, payload_of, round_cfg
from tests.test_train_serving_box import load

box = load("box_episodes")


def add(store, name: str, seed: int, outcomes, samples=None, version=0):
    for k, success in zip(samples if samples is not None else range(len(outcomes)), outcomes):
        task = f"shop.v3.a:{seed}:0"
        rec = ep(success, eid=f"shop.v3.a_{seed}_0__{name.replace('|', '__')}__s{k}", group=f"{task}|{name}", task_id=task,
                 template_id="shop.v3.a", site="shop", seed=seed, sample=k, level=0, size=5, hint="",
                 end="success" if success else "wrong_done", n_compactions=0, n_replays=0, loop_stop=False,
                 wall_time_s=1.0, prompt_tokens=0, completion_tokens=0, v_min=version, v_max=version, n_calls=8,
                 error=None, t=float(seed))
        store.add(rec, payload_of(8, version))


def test_the_index_keys_are_the_stores():
    assert box.INDEX_KEYS == (*buffer.INDEX_KEYS, "payload")


def test_complete_box_groups_reach_the_trainer_through_the_exchange_once_and_only_whole(tmp_path):
    cloud, stage, trainer = tmp_path / "cloud", tmp_path / "stage", tmp_path / "trainer"
    add(EpisodeStore(cloud), "cold|plain", 20001, [True, False])           # the cloud actor's own group
    add(EpisodeStore(stage), "cold|plain", 40001, [True, False])           # complete
    add(EpisodeStore(stage), "warm|plain", 40001, [True], samples=[0])     # one sample still running
    before = (cloud / "episodes.jsonl").read_bytes()

    out = box.deliver(stage, local=str(cloud), samples=2, cloud_index=cloud / "episodes.jsonl")
    assert (out["groups"], out["appended"], out["incomplete"]) == (1, 2, 1)
    after = (cloud / "episodes.jsonl").read_bytes()
    assert after.startswith(before) and after.endswith(b"\n") and after.count(b"\n") == 4
    assert not (cloud / ".box_in").exists()
    assert box.deliver(stage, local=str(cloud), samples=2)["groups"] == 0   # nothing twice
    assert (cloud / "episodes.jsonl").read_bytes() == after

    add(EpisodeStore(stage), "warm|plain", 40001, [False], samples=[1])    # the group completes later
    (stage / "delivered.jsonl").unlink()                                   # a lost cursor: the receiver skips what it has
    out = box.deliver(stage, local=str(cloud), samples=2)
    assert (out["groups"], out["appended"]) == (2, 2)
    assert len(EpisodeStore(cloud).index()) == 6 and len(EpisodeStore(cloud).done_eids()) == 6

    server = share.serve(cloud, 0, "k", "127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        (cloud / "config.json").write_text("{}")
        assert share.sync(url, trainer, "k", "down") == 0
    finally:
        server.shutdown()
    cfg = round_cfg(trainer, samples=2)
    rows, meta = buffer.build_round(trainer, cfg, 1, 0)
    used = {eid.split("__")[0] for eid in meta["used"]}
    assert used == {"shop.v3.a_20001_0", "shop.v3.a_40001_0"} and len(meta["groups"]) == 3 and rows


def test_what_could_hurt_the_run_is_refused_and_nothing_is_written(tmp_path):
    cloud, stage = tmp_path / "cloud", tmp_path / "stage"
    add(EpisodeStore(cloud), "cold|plain", 20001, [True, False])
    before = (cloud / "episodes.jsonl").read_bytes()
    add(EpisodeStore(stage), "cold|plain", 20001, [True, False])           # a cloud seed, and the cloud's episode ids
    add(EpisodeStore(stage), "cold|plain", 40002, [True, False])
    (stage / "episodes" / "shop.v3.a_40002_0__cold__plain__s1.json.gz").write_bytes(b"cut")  # a payload cut in transfer
    add(EpisodeStore(stage), "cold|plain", 40003, [True, False], version=9)  # a policy the run has not published
    add(EpisodeStore(stage), "cold|plain", 40004, [True, False])
    with open(stage / "episodes.jsonl", "a") as f:
        f.write(json.dumps({"eid": "x", "group": "g", "sample": 0, "seed": 40005, "extra": 1}) + "\n")
        f.write(json.dumps({"eid": "y", "group": "g", "sample": 1, "seed": 40005, "extra": 1}) + "\n")
        f.write('{"eid": "shop.v3.a_40004_0__cold__plain__s1", "group": "half a li')  # still being written
    with gzip.open(stage / "episodes" / "shop.v3.a_40004_0__cold__plain__s0.json.gz", "wt") as f:
        json.dump({"segments": []}, f)                                     # nothing to train on, but named as payload

    out = box.deliver(stage, local=str(cloud), samples=2, cloud_index=cloud / "episodes.jsonl", max_version=3)
    assert out["groups"] == 0 and out["refused"] == 5 and "appended" not in out, out
    assert (cloud / "episodes.jsonl").read_bytes() == before and not (stage / "delivered.jsonl").exists()


def test_the_receiver_refuses_a_directory_that_is_not_a_run_and_a_bundle_with_other_files(tmp_path):
    stage = tmp_path / "stage"
    add(EpisodeStore(stage), "cold|plain", 40001, [True, False])
    import pytest
    with pytest.raises(RuntimeError, match="not a run directory"):
        box.deliver(stage, local=str(tmp_path / "nowhere"), samples=2)
    assert not (stage / "delivered.jsonl").exists()
    import io, tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("../evil")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    cloud = tmp_path / "cloud"
    add(EpisodeStore(cloud), "cold|plain", 20001, [True, False])
    with pytest.raises(RuntimeError, match="unexpected member"):
        box.send(buf.getvalue(), ssh=None, local=str(cloud), dest="")
    assert not (tmp_path / "evil").exists()


def test_episodes_spread_over_the_servers_by_load_and_stay_on_theirs_until_they_end():
    from recall_agent.train.gateway import Gateway
    g = Gateway("http://a,http://b", port=1)
    eids = [f"shop.v3.a_40000_0__{c}__plain__s{k}" for c in ("cold", "warm") for k in range(4)]
    first = [g.route(e) for e in eids]
    assert sorted(first) == ["http://a"] * 4 + ["http://b"] * 4 and [g.route(e) for e in eids] == first
    for e in eids[:2] + eids[4:6]:        # two episodes of each server end; the next four go two to each
        g.pop(e)
    assert sorted(g.route(e) for e in ("n1", "n2", "n3", "n4")) == ["http://a"] * 2 + ["http://b"] * 2
    assert Gateway("http://a", port=1).route("x") == "http://a"


def test_a_server_that_loaded_the_weights_but_could_not_flush_its_cache_is_the_new_version_not_a_failed_reload(tmp_path, monkeypatch):
    import asyncio
    from recall_agent.train import fake, serving
    from recall_agent.train.config import Config
    from tests.test_train_parts import with_gateway

    fake.write_fake_release(tmp_path / "base")
    fake.write_fake_adapter(tmp_path / "policies" / "v1", 1)
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "secret")

    async def body(server, gw, http):
        cfg = Config(run_dir=str(tmp_path), reload="sglang_disk", base_release=str(tmp_path / "base"), upstream=gw.upstream,
                     reload_timeout_s=10, drain_timeout_s=5, extra={"flush_wait_s": 5})
        logs = []
        watcher = serving.Watcher(cfg, gw, log=logs.append)
        server.busy = 1  # one flush attempt fails, the next works
        assert await watcher.swap(serving.publish(tmp_path, 1, tmp_path / "policies" / "v1"))
        assert gw.version == server.version == 1 and watcher.failures == 0 and server.busy == 0
        server.busy = 99  # never flushes: still the new version, and said so
        fake.write_fake_adapter(tmp_path / "policies" / "v2", 2)
        cfg.extra["flush_wait_s"] = 1.5
        assert await watcher.swap(serving.publish(tmp_path, 2, tmp_path / "policies" / "v2"))
        assert gw.version == server.version == 2 and any("prefix cache" in m for m in logs)

    asyncio.run(with_gateway(body, admin_key="secret"))


def test_a_second_delivery_at_the_same_time_is_refused_and_a_dead_ones_leftovers_are_not_in_the_way(tmp_path):
    import os
    import pytest
    cloud, stage = tmp_path / "cloud", tmp_path / "stage"
    add(EpisodeStore(cloud), "cold|plain", 20001, [True, False])
    add(EpisodeStore(stage), "cold|plain", 40001, [True, False])
    before = (cloud / "episodes.jsonl").read_bytes()
    (cloud / ".box_in").mkdir()                                   # another delivery is unpacking right now
    with pytest.raises(RuntimeError, match="another delivery is running"):
        box.deliver(stage, local=str(cloud), samples=2)
    assert (cloud / "episodes.jsonl").read_bytes() == before and not (stage / "delivered.jsonl").exists()
    os.utime(cloud / ".box_in", (0, 0))                           # ... or it died long ago
    assert box.deliver(stage, local=str(cloud), samples=2)["appended"] == 2 and not (cloud / ".box_in").exists()


def test_drain_file_takes_a_server_out_of_new_routes_and_reloads(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from recall_agent.train import serving
    from recall_agent.train.gateway import Gateway, drain_state

    ups = "http://127.0.0.1:30000,http://127.0.0.1:30001,http://127.0.0.1:30002"
    gw = Gateway(ups, port=1)
    assert [gw.route(f"e{i}") for i in range(3)] == ups.split(",")  # no file: least loaded, all three
    drain = tmp_path / "DRAIN"
    monkeypatch.setenv("GATEWAY_DRAIN_FILE", str(drain))
    assert drain_state() == {}  # a missing file drains nothing
    drain.write_text("30002\n")
    assert drain_state() == {"30002": False}
    assert gw.route("e2") == "http://127.0.0.1:30002"  # a running episode keeps its server
    assert {gw.route(f"n{i}") for i in range(6)} == set(ups.split(",")[:2])  # new ones never go there
    gw.pop("e2")
    assert [list(gw.routes.values()).count(k) for k in range(3)] == [4, 4, 0]

    posted = []

    class Client:
        def __init__(self, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, **kw):
            posted.append(url)
            return SimpleNamespace(status_code=200, json=lambda: {"success": True}, text="")

    monkeypatch.setattr(serving.httpx, "AsyncClient", Client)
    cfg = SimpleNamespace(upstreams=ups.split(","), admin_key_env="X", reload_timeout_s=5, extra={}, served_dir=None,
                          run=tmp_path)
    r = serving.SGLangDisk(cfg)
    asyncio.run(r.activate({"version": 3}, "/model"))
    assert len(posted) == 3  # drained but not off: still reloaded (its last episodes run on it)
    drain.write_text("30002 off\n")
    posted.clear()
    asyncio.run(r.activate({"version": 4}, "/model"))
    assert sorted(posted) == [f"http://127.0.0.1:3000{k}/update_weights_from_disk" for k in (0, 1)]
    drain.write_text("")
    assert gw.route("back") == "http://127.0.0.1:30002"  # emptied file: the idle server gets the next episode
