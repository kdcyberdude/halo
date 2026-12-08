"""File exchange between the rollout job and the trainer job (two HF Jobs in one network group, no shared storage).
Files only: the server reads and writes files under one run directory and runs nothing. Stdlib only, so the trainer's
image can run it as a module or as a file (python3 .../train/share.py).

Rollout job (owns the run directory the actor writes):
  SHARE_KEY=... python -m recall_agent.train.share serve --dir RUN_DIR --port 8765
Trainer job (SHARE_KEY in the environment; URL = http://${HF_NETWORK_GROUP_PREFIX}<rollout alias>:8765):
  ... share pull-episodes URL RUN_DIR     new bytes of episodes.jsonl, after the episode files they name
  ... share push-policies URL RUN_DIR     policies/v*/ the manifest names, then policies/manifest.jsonl
  ... share sync URL trainer [up|down|restore]     hf_job_entry.sh's SYNC_CMD (`SYNC_CMD="... share sync URL"`, RUN_DIR
                                          from the environment): down = config.json once + pull-episodes, up =
                                          push-policies, restore = the manifest and its newest policy into an empty
                                          run directory (rounds/ is not exchanged: use STATE_REPO for it; tb/trainer and tb/gpu go up)

Server: every request needs the header X-Share-Key (= the server's SHARE_KEY), else 403. Paths that leave the run
directory are refused (403).
  GET  /<file>          the file; `Range: bytes=N-` and `bytes=N-M` are honoured (206; 416 when N is past the end)
  GET  /<dir>/?list     JSON {path relative to the run directory: size} of every file below it
  PUT  /<file>          only under PUT_DIRS (what the trainer owns); written to <file>.part, then renamed
An index never reaches a reader before what it names: both clients move the payloads first and the index last, and
every file appears under its name only when complete (.part, then rename), as buffer.py and serving.py write them."""
from __future__ import annotations

import argparse
import fcntl
import hmac
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PUT_DIRS = ("policies", "rounds", "tb/trainer", "tb/gpu", "logs")
MANIFEST = "policies/manifest.jsonl"
CHUNK = 1 << 20


# ---------------------------------------------------------------------- server
def resolve(root: Path, url_path: str) -> Path | None:
    """The file a request path names, or None when it is outside `root` (.., absolute paths, symlinks)."""
    rel = urllib.parse.unquote(urllib.parse.urlsplit(url_path).path).lstrip("/")
    try:
        p = Path(os.path.realpath(root / rel))
    except ValueError:
        return None
    return p if p == root or root in p.parents else None


def make_handler(run_dir, key: str):
    root = Path(os.path.realpath(run_dir))

    class Handler(BaseHTTPRequestHandler):  # HTTP/1.0: one request per connection
        def log_message(self, *args):
            pass

        def reply(self, code: int, body: bytes = b"", headers: dict | None = None) -> None:
            self.send_response(code)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def target(self) -> Path | None:
            """The request's file, or None after a 403 (wrong key or a path outside the run directory)."""
            ok = hmac.compare_digest((self.headers.get("X-Share-Key") or "").encode(), key.encode())
            p = resolve(root, self.path) if ok else None
            if p is None:
                self.reply(403)
            return p

        def do_GET(self):
            p = self.target()
            if p is None:
                return
            if urllib.parse.urlsplit(self.path).query == "list":
                files = {f.relative_to(root).as_posix(): f.stat().st_size for f in sorted(p.rglob("*"))
                         if f.is_file() and not f.name.endswith(".part")} if p.is_dir() else {}
                return self.reply(200, json.dumps(files).encode(), {"Content-Type": "application/json"})
            if not p.is_file():
                return self.reply(404)
            size, start, end = p.stat().st_size, 0, None
            rng = self.headers.get("Range") or ""
            if rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                try:
                    start, end = int(a), int(b) if b else None
                except ValueError:
                    return self.reply(400)
                if start >= size:
                    return self.reply(416, headers={"Content-Range": f"bytes */{size}"})
            end = size - 1 if end is None else min(end, size - 1)
            self.send_response(206 if rng else 200)
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(p, "rb") as f:  # the file may grow meanwhile: exactly the bytes promised
                f.seek(start)
                left = end - start + 1
                while left > 0 and (chunk := f.read(min(CHUNK, left))):
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def do_PUT(self):
            try:
                left = int(self.headers["Content-Length"])
            except (TypeError, ValueError):
                return self.reply(411)
            p = self.target()
            if p is None or not any(p.relative_to(root).as_posix().startswith(d + "/") for d in PUT_DIRS):
                while left > 0 and (chunk := self.rfile.read(min(CHUNK, left))):  # read it, so the client gets the 403
                    left -= len(chunk)
                return None if p is None else self.reply(403)
            p.parent.mkdir(parents=True, exist_ok=True)
            part = p.with_name(p.name + ".part")
            with open(part, "wb") as f:
                while left > 0 and (chunk := self.rfile.read(min(CHUNK, left))):
                    f.write(chunk)
                    left -= len(chunk)
                f.flush()
                os.fsync(f.fileno())
            if left:  # the upload was cut: nothing appears under the name
                part.unlink()
                return self.reply(400)
            os.replace(part, p)
            self.reply(201)

    return Handler


def serve(run_dir, port: int, key: str, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    if not key:
        raise SystemExit("share: SHARE_KEY is not set")
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer((host, port), make_handler(run_dir, key))


# ---------------------------------------------------------------------- client
def _open(url: str, key: str, rel: str, method: str = "GET", headers: dict | None = None, data=None):
    req = urllib.request.Request(url.rstrip("/") + "/" + urllib.parse.quote(rel, safe="/?"), data=data, method=method,
                                 headers={"X-Share-Key": key, **(headers or {})})
    return urllib.request.urlopen(req, timeout=120)


def get(url: str, key: str, rel: str, start: int = 0) -> bytes | None:
    """The file's bytes from `start` on; None when it is not there, b"" when it has no bytes past `start`."""
    try:
        with _open(url, key, rel, headers={"Range": f"bytes={start}-"} if start else None) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code in (404, 416):
            return None if e.code == 404 else b""
        raise


def fetch(url: str, key: str, rel: str, dest: Path) -> bool:
    """Download to dest (.part, then rename). False when the server does not have the file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with _open(url, key, rel) as r, open(part, "wb") as f:
            want, got = int(r.headers["Content-Length"]), 0
            while chunk := r.read(CHUNK):
                f.write(chunk)
                got += len(chunk)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    if got != want:
        raise OSError(f"share: {rel} cut at {got} of {want} bytes")
    os.replace(part, dest)
    return True


def put(url: str, key: str, rel: str, src) -> None:
    """Upload a file (Path) or bytes."""
    if isinstance(src, bytes):
        _open(url, key, rel, "PUT", data=src).close()
        return
    with open(src, "rb") as f:
        _open(url, key, rel, "PUT", {"Content-Length": str(os.path.getsize(src))}, f).close()


def listing(url: str, key: str, rel: str) -> dict:
    with _open(url, key, rel.rstrip("/") + "/?list") as r:
        return json.load(r)


def _rows(data: bytes) -> list[dict]:
    out = []
    for line in data.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _append(path: Path, data: bytes) -> None:
    with open(path, "ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def pull_episodes(url: str, run_dir, key: str) -> dict:
    """Append the server's new bytes of episodes.jsonl (whole lines; a local copy cut anywhere continues at its last
    byte), after fetching every episode file the index names that is missing here."""
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    with open(run / ".pull.lock", "w") as lock:  # the entry's sync loop and the trainer's own sync both call this:
        fcntl.flock(lock, fcntl.LOCK_EX)         # two overlapping pulls would append the same bytes twice
        return _pull_episodes(url, run, key)


def _pull_episodes(url: str, run: Path, key: str) -> dict:
    index = run / "episodes.jsonl"
    have = index.read_bytes() if index.exists() else b""
    new = get(url, key, "episodes.jsonl", len(have)) or b""
    new = new[: new.rfind(b"\n") + 1]  # a line the actor is still writing waits for the next pass
    fetched = 0
    for row in _rows(have + new):
        dest = run / "episodes" / f"{row.get('eid')}.json.gz"
        if row.get("payload") and not dest.exists():
            if not fetch(url, key, f"episodes/{dest.name}", dest):
                raise FileNotFoundError(f"share: episodes.jsonl names {dest.name}, which the server does not have")
            fetched += 1
    if new:
        run.mkdir(parents=True, exist_ok=True)
        _append(index, new)
    return {"index_bytes": len(new), "episode_files": fetched}


def _policy_names(manifest: bytes) -> list[str]:
    names = []
    for row in _rows(manifest):
        parts = Path(row.get("path", "")).parts
        if len(parts) != 2 or parts[0] != "policies" or not parts[1].startswith("v"):
            raise ValueError(f"share: unexpected policy path {row.get('path')!r} in the manifest")
        names.append(parts[1])
    return sorted(set(names))


def push_policies(url: str, run_dir, key: str) -> dict:
    """Upload the files of every policies/v* the manifest names that the server lacks (by size), then the manifest's
    complete lines as read before the uploads. A policy directory the trainer is still writing is not named yet."""
    run = Path(run_dir)
    if not (run / MANIFEST).exists():
        return {"files": 0, "manifest": False}
    manifest = (run / MANIFEST).read_bytes()
    manifest = manifest[: manifest.rfind(b"\n") + 1]
    remote, sent = listing(url, key, "policies"), 0
    for name in _policy_names(manifest):
        for f in sorted((run / "policies" / name).rglob("*")):  # absent here (a restored trainer): on the server already
            rel = f.relative_to(run).as_posix()
            if f.is_file() and remote.get(rel) != f.stat().st_size:
                put(url, key, rel, f)
                sent += 1
    changed = remote.get(MANIFEST) != len(manifest)
    if changed:
        put(url, key, MANIFEST, manifest)
    return {"files": sent, "manifest": changed}


def push_scalars(url: str, run_dir, key: str) -> dict:
    """Upload the trainer's scalar files (tb/trainer, tb/gpu: loss, grad norm, round timings, GPU load) that the
    server lacks or has shorter, so one TensorBoard over the rollout side's run directory shows both sides."""
    run, sent = Path(run_dir), 0
    remote = listing(url, key, "tb")
    for d in ("tb/trainer", "tb/gpu"):
        for f in sorted((run / d).glob("*")):
            data = f.read_bytes() if f.is_file() and f.stat().st_size < 32 * CHUNK else None  # bytes: the file grows
            rel = f.relative_to(run).as_posix()
            if data and remote.get(rel) != len(data):
                put(url, key, rel, data)
                sent += 1
    return {"scalar_files": sent}


def restore(url: str, run_dir, key: str) -> dict:
    """A restarted trainer's empty run directory: the manifest and the newest policy it names (the trainer resumes from
    that adapter)."""
    run = Path(run_dir)
    manifest = None if (run / "policies").exists() else get(url, key, MANIFEST)
    if not manifest:
        return {"restored": None}
    newest = _policy_names(manifest)[-1]
    for rel in listing(url, key, f"policies/{newest}"):
        fetch(url, key, rel, run / rel)
    part = run / (MANIFEST + ".part")
    part.write_bytes(manifest)
    os.replace(part, run / MANIFEST)
    return {"restored": newest}


def sync(url: str, run_dir, key: str, half: str = "") -> int:
    """One pass as hf_job_entry.sh calls it. A failed half does not keep the other from running; 0 when all worked."""
    run = Path(run_dir)

    def down():
        if not (run / "config.json").exists():
            fetch(url, key, "config.json", run / "config.json")
        return pull_episodes(url, run, key)

    up = [lambda: push_policies(url, run, key), lambda: push_scalars(url, run, key)]
    halves = {"": [down, *up], "down": [down], "up": up, "restore": [lambda: restore(url, run, key)]}[half]
    rc = 0
    for h in halves:
        try:
            print("share:", h())
        except (OSError, ValueError) as e:  # urllib's errors are OSErrors
            print(f"share: {type(e).__name__}: {e}", file=sys.stderr)
            rc = 1
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m recall_agent.train.share")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--dir", required=True)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="0.0.0.0")
    for name in ("pull-episodes", "push-policies"):
        s = sub.add_parser(name)
        s.add_argument("url")
        s.add_argument("run_dir")
    s = sub.add_parser("sync")
    s.add_argument("url")
    s.add_argument("side", choices=["trainer"])
    s.add_argument("half", nargs="?", default="", choices=["", "up", "down", "restore"])
    a = p.parse_args(argv)
    key = os.environ.get("SHARE_KEY") or ""
    if not key:
        raise SystemExit("share: SHARE_KEY is not set")
    if a.cmd == "serve":
        server = serve(a.dir, a.port, key, a.host)
        print(f"share: serving {a.dir} on {a.host}:{a.port}", flush=True)
        server.serve_forever()
    elif a.cmd == "sync":
        return sync(a.url, os.environ["RUN_DIR"], key, a.half)
    else:
        print("share:", (pull_episodes if a.cmd == "pull-episodes" else push_policies)(a.url, a.run_dir, key))
    return 0


if __name__ == "__main__":
    sys.exit(main())
