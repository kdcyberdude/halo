#!/usr/bin/env python3
"""Deliver the GPU box's finished rollouts into the cloud run, where the trainer job picks them up like the cloud
actor's own (it pulls episodes.jsonl by byte offset and episodes/<eid>.json.gz through share.py, and trains only on
groups that have all their samples). Runs on the Mac (STAGE = an rsync copy of the box actor's run directory) or on
the box itself (STAGE = that run directory; --identity = the box's ssh key). Stdlib only.

  box_episodes.py deliver STAGE --ssh JOB_ID@ssh.hf.jobs [--dest /root/run] [--max-groups 4] [--cloud-index FILE]
  box_episodes.py deliver STAGE --local DIR                 the same against a local directory (tests, dry runs)
  box_episodes.py plan STAGE                                what the next deliver would send; changes nothing

STAGE is a copy of the box actor's run directory (episodes.jsonl, episodes/), refreshed by rsync before each call
(runs/train/box_relay.sh). STAGE/delivered.jsonl is the cursor: one line per delivered episode.

Rules that keep the live run safe:
- Only COMPLETE groups go (every sample 0..samples-1 present, every payload file present and readable); a group is
  delivered once, as a whole, in one call.
- An index line is the box's line re-serialised with exactly the store's keys; anything else is refused.
- A seed outside the box's own range, or an episode id the cloud index already has, is refused: the box can never
  overwrite or shadow a cloud episode.
- Only one delivery runs at a time on the receiving side (the unpack directory is the lock).
- On the receiving side the payload files are in place (rename within the run directory) before the index names
  them, the lines are appended with one write of whole lines, and a line whose episode id is already in the index is
  skipped: a call that is repeated after a broken connection appends nothing twice."""
from __future__ import annotations

import argparse
import gzip
import io
import json
import shlex
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

INDEX_KEYS = ("eid", "group", "task_id", "template_id", "site", "seed", "condition", "sample", "level", "size", "hint",
              "success", "end", "grade_detail", "n_turns", "n_tool_calls", "gen_tokens", "n_tool_errors", "par_turns",
              "n_compactions", "n_replays", "loop_stop", "wall_time_s", "prompt_tokens", "completion_tokens",
              "v_min", "v_max", "n_calls", "error", "t", "payload")  # buffer.INDEX_KEYS + "payload" (a test compares)
SSH_OPTS = ["-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30"]

# Runs where the run directory is (python3 -c RECEIVER DEST, the tar on stdin). Prints one JSON line.
RECEIVER = r'''
import io, json, os, shutil, sys, tarfile, time
dest = sys.argv[1]
index = os.path.join(dest, "episodes.jsonl")
if not os.path.isfile(index) or not os.path.isdir(os.path.join(dest, "episodes")):
    sys.exit("receiver: %s is not a run directory with episodes" % dest)
tf = tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()), mode="r:gz")
for m in tf.getmembers():
    n = m.name
    ok = m.isfile() and (n == "lines.jsonl" or (n.startswith("episodes/") and n.endswith(".json.gz")
                                                and "/" not in n[9:] and ".." not in n))
    if not ok:
        sys.exit("receiver: unexpected member %r" % n)
tmp = os.path.join(dest, ".box_in")
try:
    os.mkdir(tmp)                          # also the lock: two deliveries never run at once
except FileExistsError:
    if time.time() - os.path.getmtime(tmp) < 600:
        sys.exit("receiver: another delivery is running (%s exists)" % tmp)
    shutil.rmtree(tmp, ignore_errors=True)  # left by a delivery that died
    os.mkdir(tmp)
tf.extractall(tmp)
have = set()
with open(index, "rb") as f:
    for line in f.read().splitlines():
        try:
            have.add(json.loads(line)["eid"])
        except Exception:
            pass
out = []
for line in open(os.path.join(tmp, "lines.jsonl"), "rb").read().splitlines():
    rec = json.loads(line)
    if rec["eid"] in have:
        continue
    if rec["payload"]:
        name = rec["eid"] + ".json.gz"
        src, dst = os.path.join(tmp, "episodes", name), os.path.join(dest, "episodes", name)
        if os.path.exists(src):
            os.replace(src, dst)
        if not os.path.getsize(dst):
            sys.exit("receiver: empty payload %s" % name)
    out.append(line + b"\n")
blob = b"".join(out)
if blob:
    fd = os.open(index, os.O_WRONLY | os.O_APPEND)
    try:
        done = os.write(fd, blob)          # one append of whole lines: other writers' lines cannot land inside it
        while done < len(blob):
            done += os.write(fd, blob[done:])
        os.fsync(fd)
    finally:
        os.close(fd)
shutil.rmtree(tmp, ignore_errors=True)
print(json.dumps({"appended": len(out), "bytes": len(blob)}))
'''


def whole_lines(path: Path) -> list[bytes]:
    """The file's complete lines (a line the writer has not finished is left for the next call)."""
    if not path.exists():
        return []
    data = path.read_bytes()
    return data[: data.rfind(b"\n") + 1].splitlines()


def records(path: Path) -> list[dict]:
    out = []
    for line in whole_lines(path):
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # a line cut by a crash: the actor reruns that episode
        if isinstance(rec, dict) and rec.get("eid"):
            out.append(rec)
    return out


def check(rec: dict, stage: Path, seeds: tuple[int, int], max_version: int | None) -> str | None:
    """Why this record must not be delivered, or None."""
    if set(rec) != set(INDEX_KEYS):
        return f"keys differ from the store's: {sorted(set(rec) ^ set(INDEX_KEYS))}"
    if not isinstance(rec["seed"], int) or not seeds[0] <= rec["seed"] <= seeds[1]:
        return f"seed {rec['seed']} is outside the box range {seeds[0]}-{seeds[1]}"
    if not isinstance(rec["sample"], int) or not isinstance(rec["group"], str) or not rec["group"]:
        return "no group or sample"
    if "/" in rec["eid"] or ".." in rec["eid"] or f":{rec['seed']}:" not in rec["task_id"]:
        return f"unexpected episode id or task id ({rec['eid']}, {rec['task_id']})"
    if max_version is not None and (rec["v_max"] or 0) > max_version:
        return f"policy version {rec['v_max']} is newer than the run's newest ({max_version})"
    if rec["payload"]:
        p = stage / "episodes" / f"{rec['eid']}.json.gz"
        if not p.exists():
            return "payload file is not here yet"
        try:
            with gzip.open(p, "rt") as f:
                payload = json.load(f)
        except (OSError, ValueError, EOFError) as e:
            return f"payload unreadable ({type(e).__name__})"
        if not isinstance(payload.get("segments"), list) or not payload["segments"]:
            return "payload has no segments"
    return None


def plan(stage: Path, samples: int, seeds: tuple[int, int], cloud_eids: set[str], max_version: int | None,
         max_groups: int) -> tuple[list[list[dict]], dict]:
    """The complete, valid, not yet delivered groups (oldest first, at most max_groups) and counts of the rest."""
    delivered = {r["eid"] for r in records(stage / "delivered.jsonl")}
    groups: dict[str, dict[int, dict]] = defaultdict(dict)
    for rec in records(stage / "episodes.jsonl"):
        groups[rec.get("group")][rec.get("sample")] = rec  # a rerun replaces the earlier record, as in buffer.py
    out, stats = [], defaultdict(int)
    for g, eps in sorted(groups.items(), key=lambda kv: max(e.get("t") or 0 for e in kv[1].values())):
        recs = [eps[k] for k in sorted(eps, key=str)]
        if all(r["eid"] in delivered for r in recs) and len(recs) >= samples:
            stats["delivered"] += 1
        elif any(r["eid"] in delivered for r in recs):
            stats["half_delivered_refused"] += 1  # must not happen (a group goes in one call); never repaired silently
        elif sorted(eps, key=str) != list(range(samples)):
            stats["incomplete"] += 1
        else:
            bad = [why for r in recs if (why := check(r, stage, seeds, max_version))]
            bad += [f"{r['eid']} is already in the cloud index" for r in recs if r["eid"] in cloud_eids]
            if bad:
                stats["refused"] += 1
                stats[f"refused: {bad[0]}"] += 1
            elif len(out) < max_groups:
                out.append(recs)
            else:
                stats["waiting"] += 1
    return out, dict(stats)


def _plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Files arrive owned by whoever unpacks them, not by this machine's user."""
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    return info


def bundle(stage: Path, groups: list[list[dict]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        lines = "".join(json.dumps({k: r[k] for k in INDEX_KEYS}) + "\n" for recs in groups for r in recs).encode()
        info = tarfile.TarInfo("lines.jsonl")
        info.size = len(lines)
        tf.addfile(info, io.BytesIO(lines))
        for recs in groups:
            for r in recs:
                if r["payload"]:
                    tf.add(stage / "episodes" / f"{r['eid']}.json.gz", arcname=f"episodes/{r['eid']}.json.gz", filter=_plain)
    return buf.getvalue()


def send(blob: bytes, *, ssh: str | None, local: str | None, dest: str, identity: str | None = None,
         timeout_s: float = 600.0) -> dict:
    if local:
        cmd = [sys.executable, "-c", RECEIVER, local]
    else:  # one quoted argument for the remote shell
        key = ["-i", identity, "-o", "IdentitiesOnly=yes"] if identity else []
        cmd = ["ssh", *SSH_OPTS, *key, ssh, f"python3 -c {shlex.quote(RECEIVER)} {shlex.quote(dest)}"]
    r = subprocess.run(cmd, input=blob, capture_output=True, timeout=timeout_s)
    if r.returncode != 0:
        raise RuntimeError(f"receiver failed ({r.returncode}): {r.stderr.decode(errors='replace')[-400:]}")
    return json.loads(r.stdout.decode().strip().splitlines()[-1])


def deliver(stage, *, ssh=None, local=None, dest="/root/run", samples=4, seeds=(40000, 43999), cloud_index=None,
            max_version=None, max_groups=4, identity=None) -> dict:
    stage = Path(stage)
    cloud_eids = {r["eid"] for r in records(Path(cloud_index))} if cloud_index else set()
    groups, stats = plan(stage, samples, seeds, cloud_eids, max_version, max_groups)
    out = {"groups": len(groups), "episodes": sum(len(g) for g in groups), **stats}
    if not groups or not (ssh or local):
        return out
    blob = bundle(stage, groups)
    out.update(send(blob, ssh=ssh, local=local, dest=dest, identity=identity), tar_bytes=len(blob))
    with open(stage / "delivered.jsonl", "a") as f:  # after the receiver said yes; a repeat is skipped over there
        f.write("".join(json.dumps({"eid": r["eid"], "group": r["group"], "t": round(time.time(), 1)}) + "\n"
                        for recs in groups for r in recs))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["deliver", "plan"])
    p.add_argument("stage")
    p.add_argument("--ssh")
    p.add_argument("--local")
    p.add_argument("--dest", default="/root/run")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seeds", default="40000-43999")
    p.add_argument("--cloud-index", help="a copy of the cloud run's episodes.jsonl: its episode ids are refused")
    p.add_argument("--manifest", help="a copy of the run's policies/manifest.jsonl: newer policy versions are refused")
    p.add_argument("--max-groups", type=int, default=4)
    p.add_argument("--identity", help="ssh private key file (the box's own key when the relay runs there)")
    a = p.parse_args(argv)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    newest = None
    if a.manifest:
        newest = max((r.get("version", 0) for r in map(json.loads, whole_lines(Path(a.manifest)))), default=0)
    if a.cmd == "deliver" and not (a.ssh or a.local):
        p.error("deliver needs --ssh or --local")
    out = deliver(a.stage, ssh=a.ssh if a.cmd == "deliver" else None, local=a.local if a.cmd == "deliver" else None,
                  dest=a.dest, samples=a.samples, seeds=(lo, hi), cloud_index=a.cloud_index, max_version=newest,
                  max_groups=a.max_groups, identity=a.identity)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
