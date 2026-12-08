#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub==2.5.0"]
# ///
"""The trainer of the async loop as a Hugging Face Job (ops/training-recipe.md, "Trainer on Hugging Face Jobs").

  uv run runs/train/hf_trainer.py start probe-1 --timeout 30m --probe 6000:64,9800:2000 --yes-gpu
  uv run runs/train/hf_trainer.py start async-1 --timeout 20h --state-repo USER/NAME --network-group halo-async-1 \\
      --network-alias trainer --sync-cmd '<the exchange with the rollout job>' --yes-gpu [--learning_rate=1e-5 ...]
  uv run runs/train/hf_trainer.py start plumb-1 --flavor cpu-basic --timeout 30m --fake     # no GPU: the dry run's trainer
  uv run runs/train/hf_trainer.py status [async-1]
  uv run runs/train/hf_trainer.py logs async-1 [-f] [-n 100]        # a run name or a job id
  uv run runs/train/hf_trainer.py cancel async-1

start packs the code the job needs (the trainer's files of runs/train, recall_agent's train package, our three patched
Halo files) into a gzipped tarball, hands it to the job as the secret CODE_B64 (private storage on the Hub is not
needed), and submits runs/train/hf_job_entry.sh on the Halo image of the flavor. A GPU flavor is submitted only with
--yes-gpu, after its price is printed. HF_TOKEN (environment, the repo's .env, or `hf auth login`) is passed to the
job as a secret and written nowhere.

What leaves the job, besides its log:
  --state-repo ID   a PUBLIC model repo: rounds/, policies/, tb/ and logs/ of the run under runs/<run>/, one commit
                    every STATE_EVERY_S seconds and one at exit. Starting the run name again restores from it and
                    resumes at the next policy version. The job creates the repo when it does not exist.
  --sync-cmd CMD    the exchange of episodes and policies with the rollout side, run inside the job every SYNC_EVERY_S
                    seconds as `CMD trainer` (and `CMD trainer up` at exit) with RUN_DIR, REPO and RUN set.
                    Between two jobs of one network group: recall_agent/train/share.py (see the recipe).
  --bucket ID       shorthand for the bucket exchange (runs/train/sync_hf.sh; needs writable private storage)

Inside the job, hf_job_entry.sh calls `hf_trainer.py state-restore` and `state-push`."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import huggingface_hub
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

REPO = Path(__file__).resolve().parents[2]
HALO_IMAGE = "public.ecr.aws/whitecircle/halo"
# flavor: (image, TRAINER_GPU = the profile name in recall_agent/train/config.py GPUS, dollars per hour on 2026-12-07)
FLAVORS = {
    "rtx-pro-6000": (f"{HALO_IMAGE}:blackwell-1.3.0", "rtx6000", 2.75),  # FlashAttention-4 does not run there: sdpa
    "rtx-pro-6000x2": (f"{HALO_IMAGE}:blackwell-1.3.0", "rtx6000", 5.50),  # the trainer uses one of the two
    "h200": (f"{HALO_IMAGE}:hopper-1.3.0", "h200", 5.00),
    "cpu-basic": (None, "", 0.01),
    "cpu-upgrade": (None, "", 0.03),
}
PATCHED = ("scripts/training/grpo/offline.py", "halo/data/chat_render.py", "halo/data/completion_spans.py")
# under runs/train: a run's output, or files of the other machines (the job's secret holds about 90 KB)
SKIPPED = {"tests", "dry-run", "run", "__pycache__", "box_eval.py", "box_eval.sh", "box_serve.py", "modal_trainer.py",
           "sync_modal.sh", "serve_sglang.sh", "launch.sh",
           # the box's, the Mac's and the rollout job's own files (the rollout job gets its code through hf_ssh.sh)
           "box_episodes.py", "box_relay.sh", "box_rollout.sh", "box_eval_one_pass.sh", "box_eval_loop.sh",
           "hf_status.py", "hf_ssh.sh", "hf_backup_loop.sh", "hf_watch.sh", "mac_mirror.sh", "hf_rollout_entry.sh"}
MAX_BUNDLE_BYTES = 90_000  # gzipped; a larger secret was not tried
MAX_TIMEOUT_S = 20 * 3600
LIVE = ("RUNNING", "SCHEDULING")
CODE_DIR = "/tmp/halo-code"
BOOT = (f'mkdir -p {CODE_DIR} && echo "$CODE_B64" | base64 -d | tar xz -C {CODE_DIR} && unset CODE_B64 && '
        f"exec bash {CODE_DIR}/runs/train/hf_job_entry.sh")
BUCKET_SYNC = 'bash "$REPO/runs/train/sync_hf.sh"'
FAKE_IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"
FAKE_TRAINER = (  # --fake: recall_agent.train.fake.fake_trainer, as `run.py --dry-run` wires it
    "uv run --no-project --with numpy --with uvicorn --with starlette --with httpx python -c \""
    "import os, sys, threading; sys.path.insert(0, os.environ['REPO'] + '/recall_agent'); "
    "from recall_agent.train import fake; from recall_agent.train.config import load; "
    "from recall_agent.train.tb import Scalars; "
    "cfg = load(os.environ['LOOP_CONFIG'], run_dir=os.environ['RUN_DIR']); "
    "fake.fake_trainer(cfg, threading.Event(), Scalars(cfg.run / 'tb' / 'trainer', 'trainer'))\""
)


def job_name(run: str) -> str:
    return f"halo-trainer-{run}"


def timeout_seconds(text: str) -> int:
    m = re.fullmatch(r"(\d+)([smhd]?)", text)
    if not m:
        raise SystemExit(f"--timeout {text!r}: a number with s, m, h or d, e.g. 30m or 20h")
    return int(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def code_files(repo: Path = REPO) -> list[tuple[Path, str]]:
    """(file, its path under code/<run>/) for everything the job runs."""
    out = []
    for top in ("runs/train", "recall_agent/recall_agent/train"):
        for p in sorted((repo / top).rglob("*")):
            rel = p.relative_to(repo / top)
            if p.is_file() and not SKIPPED.intersection(rel.parts) and not p.name.startswith("."):
                out.append((p, f"{top}/{rel.as_posix()}"))
    out.append((repo / "recall_agent/recall_agent/__init__.py", "recall_agent/recall_agent/__init__.py"))
    out += [(repo / "halo-private" / f, f"halo_patch/{f}") for f in PATCHED]  # copied over /workspace by the entry script
    return out


def bundle(files: list[tuple[Path, str]]) -> bytes:
    """The gzipped tarball the job unpacks (the same bytes for the same files: no times, no owners)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz", compresslevel=9) as tar:
        for path, dest in files:
            info = tarfile.TarInfo(dest)
            data = path.read_bytes()
            info.size, info.mode = len(data), 0o755 if os.access(path, os.X_OK) else 0o644
            tar.addfile(info, io.BytesIO(data))
    if len(raw.getvalue()) > MAX_BUNDLE_BYTES:
        big = sorted(files, key=lambda x: -x[0].stat().st_size)[:3]
        raise SystemExit(f"the code bundle is {len(raw.getvalue())} bytes gzipped, over {MAX_BUNDLE_BYTES} (it travels as "
                         f"a job secret). Largest: {', '.join(d for _, d in big)}. Name what the job does not need in SKIPPED")
    return raw.getvalue()


def token() -> str:
    found = os.environ.get("HF_TOKEN")
    env_file = REPO / ".env"
    if not found and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                found = line.split("=", 1)[1].strip().strip("'\"")
    found = found or huggingface_hub.get_token()
    if not found:
        raise SystemExit("no Hugging Face token: export HF_TOKEN, put it in .env, or run `hf auth login`")
    return found


def jobs_of(api: HfApi, run: str | None, live: bool = False) -> list:
    """This script's jobs (of one run), newest first."""
    found = api.list_jobs(status=list(LIVE) if live else None, labels={"name": job_name(run)} if run else None)
    found = [j for j in found if (j.labels or {}).get("name", "").startswith(job_name(""))]
    return sorted(found, key=lambda j: str(j.created_at), reverse=True)


def stage(job) -> str:
    return str(getattr(job.status.stage, "value", job.status.stage))


def start(a, overrides: list[str]) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", a.run):
        raise SystemExit(f"run name {a.run!r}: letters, digits, '.', '_' and '-' (it names the job and the state folder)")
    image, gpu, price = FLAVORS[a.flavor]
    is_gpu = not a.flavor.startswith("cpu-")
    seconds = timeout_seconds(a.timeout)
    if seconds > MAX_TIMEOUT_S:
        raise SystemExit("--timeout: at most 20h for one job; for a longer run start the same run name again (it resumes)")
    if a.probe and not re.fullmatch(r"\d+(:\d+)?(,\d+(:\d+)?)*", a.probe):
        raise SystemExit("--probe: row lengths in tokens, each optionally with its completion tokens, e.g. 6000,9800:2000")
    if a.fake == is_gpu:
        raise SystemExit("a CPU flavor runs only the plumbing test (--fake), and --fake runs only on a CPU flavor")
    if a.bucket and a.sync_cmd:
        raise SystemExit("--bucket and --sync-cmd: one exchange with the rollout side, not two")
    if a.network_alias and not a.network_group:
        raise SystemExit("--network-alias needs --network-group")
    bad = [o for o in overrides if not re.fullmatch(r"--\w+=.*", o)]
    if bad:
        raise SystemExit(f"not a Halo override (--key=value): {bad}")
    env = {"RUN": a.run, "TRAINER_GPU": gpu, "HF_CLI_VERSION": huggingface_hub.__version__,
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if a.probe:
        env["PROBE"] = a.probe
    if overrides:
        env["EXTRA"] = " ".join(overrides)
    if a.fake:
        image, env["TRAINER_CMD"] = FAKE_IMAGE, FAKE_TRAINER
    if a.state_repo:
        env["STATE_REPO"] = a.state_repo
    if a.bucket:
        env.update(SYNC_CMD=BUCKET_SYNC, HF_BUCKET=a.bucket)
    if a.sync_cmd:
        env["SYNC_CMD"] = a.sync_cmd
    env.update(kv.split("=", 1) for kv in a.env)
    missing = [n for n in a.secret if not os.environ.get(n)]
    if missing or {"HF_TOKEN", "CODE_B64"} & set(a.secret):
        raise SystemExit(f"--secret: a variable of this environment, not HF_TOKEN or CODE_B64; not set: {missing}")
    files = code_files()
    code = bundle(files)
    print(f"job {job_name(a.run)}: {a.flavor}, image {image}, timeout {a.timeout}")
    print(f"price: ${price:.2f} per hour, at most ${price * seconds / 3600:.2f} for this job")
    print(f"code: {len(files)} files, {len(code)} bytes gzipped, as the secret CODE_B64")
    print(f"state (resume): {'PUBLIC model repo ' + a.state_repo + ', folder runs/' + a.run if a.state_repo else 'none'}")
    print(f"exchange with the rollout side: {env.get('SYNC_CMD', 'none')}"
          + (f"   network group {a.network_group}, aliases {a.network_alias}" if a.network_group else ""))
    if not a.probe and not a.state_repo and "SYNC_CMD" not in env:
        print("NOTE: no --state-repo and no exchange: nothing but the log leaves this job, and a restart begins at v1")
    if a.dry_run:
        print("command: bash -c", repr(BOOT))
        print("env:", {k: v if len(v) < 70 else v[:60] + "..." for k, v in env.items()}, "+ secrets", ["HF_TOKEN", "CODE_B64", *a.secret])
        print("\n".join(f"  {dest}" for _, dest in files))
        print("dry run: nothing submitted")
        return
    if is_gpu and not a.yes_gpu:
        raise SystemExit("this is a GPU job: add --yes-gpu to submit it. Nothing was submitted.")
    secret = token()
    api = HfApi(token=secret)
    running = jobs_of(api, a.run, live=True)
    if running:
        raise SystemExit(f"run {a.run} already has a live job ({running[0].id}, {stage(running[0])}): two trainers "
                         f"on one run would both publish. Cancel it first, or pick another run name.")
    job = api.run_job(image=image, command=["bash", "-c", BOOT], env=env,
                      secrets={"HF_TOKEN": secret, "CODE_B64": base64.b64encode(code).decode(), **{n: os.environ[n] for n in a.secret}},
                      flavor=a.flavor,
                      timeout=a.timeout, name=job_name(a.run), labels={"run": a.run},
                      network_group=a.network_group, network_aliases=a.network_alias or None, ssh=a.ssh or None)
    print(f"submitted {job.id}  {job.url}")
    print(f"  logs:   uv run runs/train/hf_trainer.py logs {a.run} -f\n  stop:   uv run runs/train/hf_trainer.py cancel {a.run}")


# ---- the run's state in a model repo (called inside the job by hf_job_entry.sh) ----

STATE_DIRS = ("rounds", "policies", "tb", "logs")


def manifest_rows(text: str) -> list[dict]:
    """The complete lines of a policies/manifest.jsonl (a line still being written is not one yet)."""
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines() if line.strip()]


def state_files(run_dir: Path) -> dict[str, Path | bytes]:
    """What one commit holds, keyed by path under the run: rounds/, tb/, logs/, the manifest as it is right now and
    the adapter directories that copy names. The manifest is read first, and a line is appended to it only after its
    directory is complete, so the commit never names a policy it does not hold."""
    manifest = run_dir / "policies" / "manifest.jsonl"
    text = manifest.read_text() if manifest.exists() else ""
    text = text[: text.rfind("\n") + 1]
    out: dict[str, Path | bytes] = {}
    tops = [run_dir / d for d in ("rounds", "tb", "logs")] + [run_dir / r["path"] for r in manifest_rows(text)]
    for top in tops:
        for p in sorted(top.rglob("*")) if top.is_dir() else []:
            if p.is_file() and not p.name.endswith(".tmp"):
                out[p.relative_to(run_dir).as_posix()] = p
    if text:
        out["policies/manifest.jsonl"] = text.encode()
    return out


def state_push(api: HfApi, repo: str, run: str, run_dir: Path) -> int:
    """One commit with every state file that changed since the last push from this run directory. Returns its size."""
    seen_file = run_dir / ".state" / "pushed.json"
    seen = json.loads(seen_file.read_text()) if seen_file.exists() else {}
    files, stamps = state_files(run_dir), {}
    for rel, src in files.items():
        stamps[rel] = [len(src), 0] if isinstance(src, bytes) else [src.stat().st_size, src.stat().st_mtime_ns]
    changed = [rel for rel in files if seen.get(rel) != stamps[rel]]
    if not changed:
        return 0
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.create_commit(repo, repo_type="model", commit_message=f"{run}: {len(changed)} files",
                      operations=[CommitOperationAdd(f"runs/{run}/{rel}", files[rel] if isinstance(files[rel], bytes) else str(files[rel]))
                                  for rel in changed])
    seen_file.parent.mkdir(parents=True, exist_ok=True)
    seen_file.with_suffix(".tmp").write_text(json.dumps({**seen, **{rel: stamps[rel] for rel in changed}}))
    os.replace(seen_file.with_suffix(".tmp"), seen_file)
    return len(changed)


def state_restore(api: HfApi, repo: str, run: str, run_dir: Path) -> str:
    """Into a run directory without state: rounds/, tb/, the manifest and the newest policy it names. Everything is
    fetched into a staging directory first and moved into place at the end, the manifest last, so a failed restore
    leaves the run directory as it was (and raises: it must not be mistaken for a first start)."""
    have = [d for d in STATE_DIRS[:3] if (run_dir / d).exists()]
    if have:
        return f"{', '.join(have)} already in {run_dir}: nothing restored"
    base = f"runs/{run}"
    try:
        listed = api.list_repo_files(repo, repo_type="model")
    except RepositoryNotFoundError:
        return f"no repo {repo} yet: a first start"
    if f"{base}/policies/manifest.jsonl" not in listed:
        return f"nothing published under {repo}/{base}: a first start"
    stage_dir = run_dir / ".state" / "restore"
    shutil.rmtree(stage_dir, ignore_errors=True)
    api.snapshot_download(repo, repo_type="model", local_dir=stage_dir,
                          allow_patterns=[f"{base}/rounds/*", f"{base}/tb/*", f"{base}/policies/manifest.jsonl"])
    got = stage_dir / base
    rows = manifest_rows((got / "policies" / "manifest.jsonl").read_text())
    newest = rows[-1]["path"]
    api.snapshot_download(repo, repo_type="model", local_dir=stage_dir, allow_patterns=[f"{base}/{newest}/*"])
    want = [f for f in listed if f.startswith(f"{base}/{newest}/")]
    missing = [f for f in want if not (stage_dir / f).is_file()]
    if not want or missing:
        raise RuntimeError(f"policy {newest} of {repo}/{base} did not arrive whole: {missing or 'the repo has no file of it'}")
    for d in ("rounds", "tb", newest):
        if (got / d).exists():
            (run_dir / d).parent.mkdir(parents=True, exist_ok=True)
            os.replace(got / d, run_dir / d)
    os.replace(got / "policies" / "manifest.jsonl", run_dir / "policies" / "manifest.jsonl")
    shutil.rmtree(stage_dir, ignore_errors=True)
    rounds = len(list((run_dir / "rounds").glob("round-*.json"))) if (run_dir / "rounds").is_dir() else 0
    return f"restored {newest} (version {rows[-1]['version']}) and {rounds} rounds from {repo}/{base}"


def state(a) -> None:
    api, run_dir = HfApi(token=token()), Path(os.environ["RUN_DIR"])
    repo, run = os.environ["STATE_REPO"], os.environ["RUN"]
    if a.cmd == "state-restore":
        print("state:", state_restore(api, repo, run, run_dir), flush=True)
    else:
        n = state_push(api, repo, run, run_dir)
        if n:
            print(f"state: {n} files -> {repo}/runs/{run}", flush=True)


def status(a) -> None:
    api = HfApi(token=token())
    found = jobs_of(api, a.run)
    if not found:
        print("no trainer jobs" + (f" for run {a.run}" if a.run else ""))
    for j in found:
        end = j.finished_at or (datetime.now(timezone.utc) if stage(j) in LIVE else j.started_at)  # a cancelled job has no end time
        ran = (end - j.started_at).total_seconds() if j.started_at else 0
        cost = f"${FLAVORS[j.flavor][2] * ran / 3600:.2f}" if j.flavor in FLAVORS else "?"
        print(f"{j.id}  {stage(j):<10}  {(j.labels or {}).get('name', ''):<28}  {j.flavor:<14}  "
              f"created {j.created_at:%Y-%m-%d %H:%M}Z  ran {ran / 60:.0f} min ({cost})  {j.status.message or ''}")


def logs(a) -> None:
    api = HfApi(token=token())
    known = jobs_of(api, a.job)  # as a run name: its newest job; otherwise a job id
    for line in api.fetch_job_logs(job_id=known[0].id if known else a.job, follow=a.follow, tail=a.tail):
        print(line, flush=True)


def cancel(a) -> None:
    api = HfApi(token=token())
    known = jobs_of(api, a.job)  # as a run name: its live jobs; otherwise a job id
    ids = [j.id for j in known if stage(j) in LIVE] if known else [a.job]
    if not ids:
        print(f"run {a.job}: no live job")
    for job_id in ids:
        api.cancel_job(job_id=job_id)
        print(f"cancelled {job_id}: {stage(api.inspect_job(job_id=job_id))}")
    left = jobs_of(api, None, live=True)
    print("live trainer jobs now:", ", ".join(f"{j.id} ({(j.labels or {}).get('name')})" for j in left) or "none")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="pack the code and submit the job; unknown --key=value arguments are Halo overrides")
    s.add_argument("run", help="run name: job name halo-trainer-<run>, state folder runs/<run>")
    s.add_argument("--flavor", default="rtx-pro-6000", choices=sorted(FLAVORS))
    s.add_argument("--timeout", required=True, help="the job is stopped after this long, e.g. 30m or 20h (at most 20h)")
    s.add_argument("--probe", metavar="LIST", help="row lengths in tokens (tokens or tokens:completion): peak memory of each, then exit")
    s.add_argument("--yes-gpu", action="store_true", help="really submit a GPU job")
    s.add_argument("--fake", action="store_true", help="CPU plumbing test: the dry run's fake trainer on a small image")
    s.add_argument("-e", "--env", action="append", default=[], metavar="KEY=VALUE",
                   help="extra job environment, e.g. ROUNDS_PER_PROCESS=1, PROBE_COMPLETION=512, SYNC_EVERY_S=10")
    s.add_argument("--state-repo", metavar="ID", help="PUBLIC model repo for the run's state (adapters, rounds, tb): resume")
    s.add_argument("--sync-cmd", metavar="CMD", help="the exchange with the rollout side, run inside the job")
    s.add_argument("--secret", action="append", default=[], metavar="NAME",
                   help="pass this environment variable to the job as a secret, e.g. SHARE_KEY")
    s.add_argument("--bucket", metavar="ID", help="exchange through this private bucket (runs/train/sync_hf.sh)")
    s.add_argument("--network-group", metavar="NAME", help="join this HF Jobs network group (the rollout job joins it too)")
    s.add_argument("--network-alias", action="append", default=[], metavar="NAME", help="this job's alias in the group")
    s.add_argument("--ssh", action="store_true", help="reachable with `ssh <job id>@ssh.hf.jobs` (watch nvidia-smi)")
    s.add_argument("--dry-run", action="store_true", help="print what would be submitted")
    s = sub.add_parser("status", help="this script's jobs, newest first")
    s.add_argument("run", nargs="?")
    s = sub.add_parser("logs")
    s.add_argument("job", help="a run name (its newest job) or a job id")
    s.add_argument("-f", "--follow", action="store_true")
    s.add_argument("-n", "--tail", type=int)
    s = sub.add_parser("cancel")
    s.add_argument("job", help="a run name (its live jobs) or a job id")
    sub.add_parser("state-restore", help="inside the job: RUN_DIR, RUN, STATE_REPO from the environment")
    sub.add_parser("state-push", help="inside the job")
    a, rest = p.parse_known_args(argv)
    if rest and a.cmd != "start":
        p.error(f"unrecognized arguments: {rest}")
    {"start": lambda: start(a, rest), "status": lambda: status(a), "logs": lambda: logs(a), "cancel": lambda: cancel(a),
     "state-restore": lambda: state(a), "state-push": lambda: state(a)}[a.cmd]()


if __name__ == "__main__":
    main()
