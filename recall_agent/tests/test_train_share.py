"""The file exchange of the two training jobs (recall_agent/train/share.py) against its own server. CPU only."""
import json
import socket
import threading
import urllib.error
import urllib.request

import pytest

from recall_agent.train import buffer, serving, share

KEY = "test-key"


@pytest.fixture
def remote(tmp_path):
    """The rollout side: a run directory and the server on it."""
    root = tmp_path / "rollout"
    server = share.serve(root, 0, KEY, "127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def status(url, method="GET", key=KEY, data=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers={"X-Share-Key": key, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def episode(store, eid, payload=True):
    store.add({"eid": eid, "group": "g"}, {"segments": [eid]} if payload else None)


def test_wrong_or_missing_key_is_refused(remote):
    root, url = remote
    (root / "config.json").write_text("{}")
    assert status(f"{url}/config.json")[0] == 200
    assert status(f"{url}/config.json", key="wrong")[0] == 403
    assert status(f"{url}/config.json", key="")[0] == 403
    assert status(f"{url}/?list", key="wrong")[0] == 403
    assert status(f"{url}/policies/v00001/a.bin", "PUT", key="wrong", data=b"x")[0] == 403
    assert not (root / "policies").exists()


def test_paths_outside_the_run_directory_are_refused(remote, tmp_path):
    root, url = remote
    (tmp_path / "secret").write_text("s")
    (root / "policies").mkdir()
    (root / "policies" / "link").symlink_to(tmp_path)
    for path in ("../secret", "%2e%2e/secret", "policies/../../secret", "policies/link/secret"):
        assert status(f"{url}/{path}")[0] == 403, path
        assert status(f"{url}/{path}", "PUT", data=b"x")[0] == 403, path
    assert status(f"{url}/..?list")[0] == 403
    assert (tmp_path / "secret").read_text() == "s"
    assert share.resolve(root.resolve(), "/etc/passwd") == root.resolve() / "etc/passwd"  # absolute: taken as relative


def test_put_only_where_the_trainer_writes_and_atomically(remote):
    root, url = remote
    assert status(f"{url}/episodes.jsonl", "PUT", data=b"x")[0] == 403  # the actor's files are read-only
    assert status(f"{url}/config.json", "PUT", data=b"x")[0] == 403
    assert status(f"{url}/policies/v00001/a.bin", "PUT", data=b"abc")[0] == 201
    assert (root / "policies/v00001/a.bin").read_bytes() == b"abc"
    # an upload cut short leaves nothing under the name, and the listing does not show the part
    host, port = url[7:].split(":")
    with socket.create_connection((host, int(port))) as c:
        c.sendall(f"PUT /policies/v00001/b.bin HTTP/1.0\r\nX-Share-Key: {KEY}\r\nContent-Length: 5\r\n\r\nab".encode())
        c.shutdown(socket.SHUT_WR)
        assert c.recv(100).split()[1] == b"400"
    assert [f.name for f in (root / "policies/v00001").iterdir()] == ["a.bin"]
    (root / "policies/v00001/c.bin.part").write_bytes(b"zz")
    assert json.loads(status(f"{url}/policies/?list")[1]) == {"policies/v00001/a.bin": 3}


def test_range(remote):
    root, url = remote
    (root / "f").write_bytes(b"0123456789")
    assert status(f"{url}/f", headers={"Range": "bytes=4-"}) == (206, b"456789")
    assert status(f"{url}/f", headers={"Range": "bytes=2-5"}) == (206, b"2345")
    assert status(f"{url}/f", headers={"Range": "bytes=10-"})[0] == 416
    assert status(f"{url}/f") == (200, b"0123456789")
    assert status(f"{url}/missing")[0] == 404


def test_pull_episodes_resumes_a_partial_index(remote, tmp_path):
    root, url = remote
    store = buffer.EpisodeStore(root)
    episode(store, "e1")
    episode(store, "e2", payload=False)
    episode(store, "e3")
    local = tmp_path / "trainer"
    local.mkdir()
    full = store.index_path.read_bytes()
    (local / "episodes.jsonl").write_bytes(full[: len(full) // 2])  # a copy cut in the middle of a line; no payloads yet
    out = share.pull_episodes(url, local, KEY)
    assert (local / "episodes.jsonl").read_bytes() == full
    assert out == {"index_bytes": len(full) - len(full) // 2, "episode_files": 2}
    assert buffer.EpisodeStore(local).payload("e1") == {"segments": ["e1"]}
    assert not (local / "episodes" / "e2.json.gz").exists()
    # later passes: only the new bytes; a line still being written waits
    episode(store, "e4")
    with open(store.index_path, "a") as f:
        f.write('{"eid": "e5", "payl')
    assert share.pull_episodes(url, local, KEY)["episode_files"] == 1
    assert [r["eid"] for r in buffer.EpisodeStore(local).index()] == ["e1", "e2", "e3", "e4"]
    assert (local / "episodes.jsonl").read_bytes() == full + store.index_path.read_bytes()[len(full):].split(b"\n")[0] + b"\n"
    assert share.pull_episodes(url, local, KEY) == {"index_bytes": 0, "episode_files": 0}
    assert not list(local.rglob("*.part"))


def test_pull_episodes_never_names_a_missing_payload(remote, tmp_path):
    root, url = remote
    store = buffer.EpisodeStore(root)
    episode(store, "e1")
    (root / "episodes" / "e1.json.gz").unlink()
    with pytest.raises(FileNotFoundError):
        share.pull_episodes(url, tmp_path / "trainer", KEY)
    assert not (tmp_path / "trainer" / "episodes.jsonl").exists()


def policy(run, version, files=("adapter_model.safetensors", "sub/optimizer.pt")):
    d = run / "policies" / f"v{version:05d}"
    for name in files:
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(f"{version}-{name}".encode())
    serving.publish(run, version, str(d))
    return d


def test_push_policies_sends_the_manifest_last(remote, tmp_path, monkeypatch):
    root, url = remote
    run = tmp_path / "trainer"
    policy(run, 1)
    policy(run, 2)
    unpublished = run / "policies" / "v00003"  # the trainer is still writing it
    unpublished.mkdir()
    (unpublished / "adapter_model.safetensors").write_bytes(b"half")
    sent, real_put = [], share.put

    def put(url, key, rel, src):
        sent.append(rel)
        if rel.startswith("policies/v00002/sub"):
            raise OSError("network down")
        real_put(url, key, rel, src)

    monkeypatch.setattr(share, "put", put)
    with pytest.raises(OSError):
        share.push_policies(url, run, KEY)
    assert not (root / share.MANIFEST).exists()  # a policy is incomplete on the server: the reader must not see it
    assert serving.latest(root) is None

    monkeypatch.setattr(share, "put", lambda u, k, rel, src: (sent.append(rel), real_put(u, k, rel, src)))
    del sent[:]
    assert share.push_policies(url, run, KEY) == {"files": 1, "manifest": True}  # only what the server lacks
    assert sent == ["policies/v00002/sub/optimizer.pt", share.MANIFEST]
    assert not (root / "policies" / "v00003").exists()
    latest = serving.latest(root)
    assert latest["version"] == 2 and (root / "policies/v00002/sub/optimizer.pt").read_bytes() == b"2-sub/optimizer.pt"
    assert (root / "policies/v00001/adapter_model.safetensors").read_bytes() == b"1-adapter_model.safetensors"

    del sent[:]
    assert share.push_policies(url, run, KEY) == {"files": 0, "manifest": False}
    policy(run, 3, files=("adapter_model.safetensors",))
    share.push_policies(url, run, KEY)
    assert sent == ["policies/v00003/adapter_model.safetensors", share.MANIFEST]
    assert (root / share.MANIFEST).read_bytes() == (run / share.MANIFEST).read_bytes()


def test_sync_as_the_trainer_entry_calls_it(remote, tmp_path, monkeypatch, capsys):
    root, url = remote
    (root / "config.json").write_text('{"trainer_gpu": "rtx6000"}')
    episode(buffer.EpisodeStore(root), "e1")
    run = tmp_path / "trainer"
    monkeypatch.setenv("SHARE_KEY", KEY)
    monkeypatch.setenv("RUN_DIR", str(run))
    assert share.main(["sync", url, "trainer", "restore"]) == 0 and not (run / "policies").exists()  # a first start
    assert share.main(["sync", url, "trainer", "down"]) == 0
    assert json.loads((run / "config.json").read_text()) == {"trainer_gpu": "rtx6000"}
    assert buffer.EpisodeStore(run).done_eids() == {"e1"}
    policy(run, 1)
    policy(run, 2)
    assert share.main(["sync", url, "trainer"]) == 0 and serving.latest(root)["version"] == 2
    # a restarted trainer job: the newest policy and the whole manifest come back, and a pass then re-uploads nothing
    again = tmp_path / "trainer2"
    monkeypatch.setenv("RUN_DIR", str(again))
    assert share.main(["sync", url, "trainer", "restore"]) == 0
    assert serving.latest(again)["version"] == 2 and not (again / "policies" / "v00001").exists()
    assert (again / "policies/v00002/sub/optimizer.pt").read_bytes() == b"2-sub/optimizer.pt"
    assert share.push_policies(url, again, KEY) == {"files": 0, "manifest": False}
    monkeypatch.setenv("SHARE_KEY", "wrong")
    assert share.main(["sync", url, "trainer"]) == 1  # both halves refused
    monkeypatch.delenv("SHARE_KEY")
    with pytest.raises(SystemExit):
        share.main(["sync", url, "trainer"])


def test_the_trainers_scalar_files_reach_the_server_and_are_sent_again_only_when_they_grow(tmp_path):
    server_dir, trainer_dir = tmp_path / "server", tmp_path / "trainer"
    server = share.serve(server_dir, 0, "k", "127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        (trainer_dir / "tb" / "trainer").mkdir(parents=True)
        f = trainer_dir / "tb" / "trainer" / "metrics.jsonl"
        f.write_text("a\n")
        assert share.push_scalars(url, trainer_dir, "k") == {"scalar_files": 1}
        assert share.push_scalars(url, trainer_dir, "k") == {"scalar_files": 0}
        f.write_text("a\nb\n")
        assert share.push_scalars(url, trainer_dir, "k") == {"scalar_files": 1}
        assert (server_dir / "tb" / "trainer" / "metrics.jsonl").read_text() == "a\nb\n"
    finally:
        server.shutdown()
