#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "httpx", "huggingface_hub"]
# ///
"""Evaluate the newest policy of a training run on one GPU of the box, once. Called by box_eval.sh (which holds the
lock); ops/training-recipe.md, "Box: reloads and hourly eval".

  box_eval.py run RUN_DIR        one pass: newest policy without <RUN_DIR>/eval/v<N>/ -> fold -> serve on the eval GPU
                                 -> the dev slice through the frozen benchmark -> scores -> the GPU's old model back
  box_eval.py worker EVAL_DIR    what the pass queues in gq, once per worker slot of the eval GPU (stdlib only)

Each template runs once with live recall and a fresh store at seed 7400, using the current checkout's shared harness
and /alex/halo/bench/$BENCH's Python environment. The base comparison uses rows with the same task and harness revisions.

How the GPU is shared with the job queue. The pass queues one gq job per worker slot of the eval GPU (gq slots, 6) and
swaps the model only when they hold every free worker and no other queue job runs on that GPU. Each job then takes templates off the
list and runs the eval command, and keeps its slot until the old model is back. So from before the swap until after
the restore no other job can start on that GPU; jobs queued for it wait, `any` jobs go to the other GPUs. A job checks
that its server has the folded checkpoint mounted before every template.

A policy is evaluated at most once: <RUN_DIR>/eval/v<N>/ is created before anything runs and never removed after the
first episode could have started. A pass that died is marked failed by the next call (which also stops its jobs and
puts the GPU's model back); its finished rows stay, it gets no metrics line, and it is not run again.

Environment (defaults):
  EVAL_GPU=2            BENCH=v3.1            BASE_MODEL=/alex/gemma_swe_artifacts/models/Inkling-2-Mini
  DEV_SLICE=<repo>/ops/experiments/dev_slice.txt        TEMPLATES=a,b  (instead of the file: smoke tests)
  SERVED_DIR=<RUN_DIR>/served/eval   KEEP_FOLDED=1   (folded checkpoints kept, 19.5 GB each)
  KEEP_ROOT=/alex/halo/keep          (pi's per-episode directories: $KEEP_ROOT/train_<run>_v<N>)
  VERSION=N             evaluate that version instead of the newest (still only once)
  EVAL_TIMEOUT_MIN=240  give up on a pass that has not finished
  PUBLISH=1 HF_REPO=user/name [HF_TOKEN]   upload the evaluated adapter and its metrics line to that model repo
                        (created private if missing), under <run>/v<N>/"""
from __future__ import annotations

import json
import os
import shutil
import shlex
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
Q = Path(os.environ.get("GQ_DIR", "/alex/halo/q"))
GQ = os.environ.get("GQ", "/alex/halo/gpubox/gq.py")
SEED, MODE = 7400, "off"
SPLIT = os.environ.get("SPLIT", "train")  # owner Dec 8: SPLIT=test evaluates adapters on the test split (seed 7400 only)
FORBIDDEN_SEEDS = (1001, 1002, 1003)
JOB_ENV = ("export PATH=/alex/halo/node/current/bin:$HOME/.local/bin:$PATH PI_NODE=/alex/halo/node/current/bin/node "
           "PYTHONPATH={project}/recall_agent PI_HARNESS_DIR=${{PI_HARNESS_DIR:-{project}/pi-harness}} "
           "BROWSER_RECALL_DIR=/alex/halo/browser-recall OPENAI_API_KEY=${{OPENAI_API_KEY:-any}} HALO_PI_CONTEXT_WINDOW=32768")
COMMON = ("--harness pi --model mini --api-key-env OPENAI_API_KEY --version 3 --seed {seed} --n-per-template 1 "
          "--live-recall --episode-timeout 3600 --reasoning-effort {mode} --pi-keep-dir {keep}")
EVAL_CMD = ("{env}; cd {project}/recall_agent && {D}/venv/bin/python -m recall_agent.eval --base-url $BASE_URL {common} "
            "--split {split} --templates {t} --concurrency 2 --out {out}")
GUARD = ("m=$(docker inspect -f '{{{{range .Mounts}}}}{{{{if eq .Destination \"/model\"}}}}{{{{.Source}}}}{{{{end}}}}{{{{end}}}}' "
         "halo-mini-gpu$GPU 2>/dev/null); [ \"$m\" = \"{folded}\" ] || {{ echo \"box_eval: halo-mini-gpu$GPU serves '$m', "
         "not {folded}; not running\"; exit 3; }}")
ROW_KEYS = ("template_id", "condition", "seed", "split", "success", "end", "error", "n_tool_calls", "n_turns",
            "prompt_tokens", "completion_tokens", "wall_time_s", "bench_rev", "harness_rev", "reasoning_effort")


def log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ scores
def read_rows(root: Path, templates: list[str]) -> list[dict]:
    """The eval rows of `templates` under root/<template>/results.jsonl, without the trajectories."""
    rows = []
    for t in templates:
        p = root / t / "results.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if r["template_id"] == t:  # --templates matches by prefix
                    rows.append({k: r.get(k) for k in ROW_KEYS})
    return rows


def scores(rows: list[dict], n_templates: int) -> dict:
    won = [r for r in rows if r["success"]]

    def median(f):
        return round(statistics.median(f(r) for r in won), 1) if won else None

    return {"n": len(rows), "expected": n_templates, "solved": len(won),
            "solved_median_tool_calls": median(lambda r: r["n_tool_calls"]),
            "solved_median_tokens": median(lambda r: r["prompt_tokens"] + r["completion_tokens"]),
            "solved_median_completion_tokens": median(lambda r: r["completion_tokens"]),
            "solved_median_wall_s": median(lambda r: r["wall_time_s"]),
            "ends": dict(sorted(Counter(r["end"] for r in rows).items())), "errors": sum(r["end"] == "error" for r in rows)}


# ------------------------------------------------------------------------------------------------ the dev slice
def slice_names(text: str) -> list[str]:
    return [line.split()[0] for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def check_slice(names: list[str], train: set[str], test: set[str], splits: dict[str, str]) -> None:
    """Train-split templates of the training pool only; never a test template, never an eval seed."""
    want, other = (test, train) if SPLIT == "test" else (train, test)
    bad = [t for t in names if t not in want or t in other or splits.get(t) != SPLIT]
    if bad or not names or len(set(names)) != len(names):
        raise SystemExit(f"box_eval: dev slice refused; not train-pool templates (or repeated, or empty): {bad}")
    if SEED in FORBIDDEN_SEEDS:
        raise SystemExit(f"box_eval: seed {SEED} is a test seed")


def frozen_splits(bench: Path, names: list[str]) -> dict[str, str]:
    """Each template's split according to the frozen benchmark itself (as calib_eval.sh asks it)."""
    code = "import sys\nfrom recall_agent.tasks import TEMPLATES\nfor t in sys.argv[1:]: print(t, TEMPLATES[t].split if t in TEMPLATES else '?')"
    r = subprocess.run(["uv", "run", "--no-sync", "python", "-c", code, *names], cwd=bench / "recall_agent", capture_output=True,
                       text=True, env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(bench / "venv")})
    if r.returncode != 0:
        raise SystemExit(f"box_eval: could not read the frozen TEMPLATES: {r.stderr.strip()[-300:]}")
    return dict(line.split() for line in r.stdout.splitlines() if len(line.split()) == 2)


# ------------------------------------------------------------------------------------------------ the queue
def jobs(state: str) -> list[dict]:
    out = []
    for f in (Q / state).glob("*.json"):
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            pass
    return out


def running_on(gpu: int, tag: str) -> tuple[list[dict], list[dict]]:
    """(this pass's jobs, other jobs) running on the GPU."""
    on = [j for j in jobs("running") if str(j.get("ran_on", j.get("gpu"))) in (str(gpu), "any")]  # no ran_on: just claimed
    return [j for j in on if j["name"].startswith(tag)], [j for j in on if not j["name"].startswith(tag)]


def worker_slots(gpu: int) -> int:
    for f in (Q / f"slots.{gpu}", Q / "slots"):
        try:
            return max(1, int(f.read_text()))
        except (OSError, ValueError):
            continue
    return 1


def cancel_pending(tag: str) -> None:
    for j in jobs("pending"):
        if j["name"].startswith(tag):
            subprocess.run([sys.executable, GQ, "cancel", j["id"]], capture_output=True)


def others_during(gpu: int, tag: str, t0: float, t1: float) -> list[str]:
    """Jobs of anybody else that ran on the GPU while it did not serve its usual model."""
    seen = [j for st in ("running", "done") for j in jobs(st)]
    return sorted(j["id"] for j in seen if str(j.get("ran_on")) == str(gpu) and not j["name"].startswith(tag)
                  and j.get("started", 1e18) < t1 and j.get("ended", 1e18) > t0)


def worker(eval_dir: Path) -> None:
    """A gq job on the eval GPU: take templates off the list while the folded checkpoint is served (`go` exists), and
    keep the worker slot until the pass has put the old model back (`hold` is removed). A command still running when
    `go` goes away is stopped: its server is about to change."""
    plan = json.loads((eval_dir / "plan.json").read_text())
    (eval_dir / "logs").mkdir(exist_ok=True)
    deadline, go = time.time() + plan["hold_max_s"], eval_dir / "go"
    while (eval_dir / "hold").exists() and time.time() < deadline:
        todo = sorted((eval_dir / "todo").iterdir()) if go.exists() else []
        for f in todo:
            try:
                os.rename(f, eval_dir / "claimed" / f.name)  # one worker wins
            except OSError:
                continue
            t, t0 = f.name.split("_", 1)[1], time.time()
            with open(eval_dir / "logs" / f"{t}.log", "ab") as out:
                proc = subprocess.Popen(["bash", "-lc", plan["cmds"][t]], stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                while proc.poll() is None:
                    if not go.exists():
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(30)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                        break
                    time.sleep(2)
            write_json(eval_dir / "done" / t, {"exit": proc.wait(), "seconds": round(time.time() - t0, 1), "gpu": os.environ.get("GPU")})
            break
        else:
            time.sleep(2)


# ------------------------------------------------------------------------------------------------ one pass
class Pass:
    def __init__(self, run_dir: str):
        env = os.environ.get
        self.run = Path(run_dir).resolve()
        self.gpu = int(env("EVAL_GPU", 2))
        self.bench = Path("/alex/halo/bench") / env("BENCH", "v3.1")
        self.base = env("BASE_MODEL", "/alex/gemma_swe_artifacts/models/Inkling-2-Mini")
        self.served = Path(env("SERVED_DIR") or self.run / "served" / "eval").resolve()  # as docker reports the mount
        self.keep_root = Path(env("KEEP_ROOT", "/alex/halo/keep"))
        self.root = self.run / "eval"
        self.state: dict = {}

    def save(self, **fields) -> None:
        self.state.update(fields)
        write_json(self.dir / "state.json", self.state)

    # ---- what to evaluate
    def pick(self, policies: list[dict]) -> dict | None:
        """The newest published policy (or VERSION), unless it already has an eval directory or is not fully here."""
        want = os.environ.get("VERSION")
        found = [p for p in policies if p["version"] > 0 and (want is None or p["version"] == int(want))]
        entry = max(found, key=lambda p: p["version"], default=None)
        if entry is None:
            log("no policy to evaluate" if want is None else f"policy version {want} is not in the manifest")
        elif (self.root / f"v{entry['version']:05d}").exists():
            log(f"v{entry['version']} has an eval directory already; nothing new")
        elif not all((Path(entry["path"]) / f).exists() for f in ("adapter_config.json", "adapter_model.safetensors")):
            log(f"v{entry['version']}: {entry['path']} is not complete here yet")
        else:
            return entry
        return None

    def templates(self) -> list[str]:
        custom = os.environ.get("TEMPLATES")
        self.slice = "custom" if custom else os.environ.get("DEV_SLICE") or str(REPO / "ops/experiments/dev_slice.txt")
        names = [t for t in custom.split(",") if t] if custom else slice_names(Path(self.slice).read_text())
        pool = {name: set((self.bench / f"pool86_{name}.txt").read_text().split()) for name in ("train", "test")}
        check_slice(names, pool["train"], pool["test"], frozen_splits(self.bench, names))
        return names

    # ---- a pass that died
    def recover(self) -> bool:
        """Close what an interrupted pass left: release its queue slots, put the GPU's model back, mark it failed.
        False: its jobs are still in the middle of an episode; the next call finishes the job."""
        import box_serve
        for state_file in sorted(self.root.glob("v*/state.json")):
            st = json.loads(state_file.read_text())
            if st.get("state") in ("done", "failed"):
                continue
            self.dir, self.state = state_file.parent, st
            log(f"{self.dir.name}: an earlier pass stopped in state {st.get('state')}; closing it")
            for flag in ("go", "hold"):
                (self.dir / flag).unlink(missing_ok=True)
            cancel_pending(st["tag"])
            deadline = time.time() + 90
            while running_on(self.gpu, st["tag"])[0]:
                if time.time() > deadline:
                    log(f"{self.dir.name}: its jobs still run; leaving the GPU as it is until they end")
                    return False
                time.sleep(3)
            now = box_serve.inspect(f"halo-mini-gpu{self.gpu}")
            if st.get("previous_model") and now and now["model"] == st.get("folded"):
                log(f"GPU {self.gpu} still serves {now['model']}; putting {st['previous_model']} back")
                box_serve.serve(self.gpu, st["previous_model"])
            self.save(state="failed", error=f"interrupted in state {st.get('state')}")
        return True

    # ---- the pass
    def evaluate(self, entry: dict, names: list[str]) -> int:
        import box_serve
        from recall_agent.train import fold

        version = entry["version"]
        name = f"v{version:05d}"
        tag = f"tr-{self.run.name}-{name}-"
        if running_on(self.gpu, tag)[1]:
            log(f"GPU {self.gpu} is running other jobs; not swapping its model now ({name} stays unevaluated)")
            return 0
        self.dir = self.root / name
        self.dir.mkdir(parents=True)  # the claim: a second pass for this version stops here
        t_start = time.time()
        self.save(state="claimed", version=version, tag=tag, adapter=entry["path"], templates=names, t=t_start)
        folded, info = fold.fold_version(self.base, entry["path"], self.served, version)
        folded = str(folded)
        self.save(state="folded", folded=folded, fold_s=info["seconds"], adapter_sha256=info["adapter_sha256"])
        log(f"{name}: folded into {folded} in {info['seconds']} s ({info.get('tensors', 'reused')} tensors)")

        keep = self.keep_root / f"train_{self.run.name}_{name}"
        common = COMMON.format(seed=SEED, mode=MODE, keep=keep)
        project = shlex.quote(str(REPO))
        cmds = {t: GUARD.format(folded=folded) + "; " + EVAL_CMD.format(
            env=JOB_ENV.format(project=project), project=project, D=shlex.quote(str(self.bench)),
            common=common, split=SPLIT, t=t, out=self.dir / "train" / t) for t in names}
        for sub in ("todo", "claimed", "done"):
            (self.dir / sub).mkdir()
        for i, t in enumerate(names):
            (self.dir / "todo" / f"{i:03d}_{t}").touch()
        write_json(self.dir / "plan.json", {"cmds": cmds, "hold_max_s": 6 * 3600})
        (self.dir / "hold").touch()
        slots = worker_slots(self.gpu)
        for s in range(slots):
            subprocess.run([sys.executable, GQ, "add", "--prio", "1000", "--gpu", str(self.gpu), f"{tag}w{s}",
                            f"python3 {HERE / 'box_eval.py'} worker {self.dir}"], check=True, capture_output=True)
        deadline, taken, t_taken = time.time() + 120, 0, time.time()
        while True:
            mine, others = running_on(self.gpu, tag)
            if len(mine) != taken:
                taken, t_taken = len(mine), time.time()
            # Free workers take a job within seconds. One that takes none for 20 s is busy with something that is not
            # in the queue's running list (seen on the box: a job parked in q/held that waits for another model); the
            # job queued for it stays pending, so that worker joins this pass if it comes free.
            if not others and (taken == slots or (taken and time.time() - t_taken > 20)):
                break
            if others or time.time() > deadline:  # nothing has run: release the claim, a later call tries again
                (self.dir / "hold").unlink()
                cancel_pending(tag)
                log(f"{name}: could not take GPU {self.gpu}'s {slots} worker slots ({len(mine)} taken, others running: "
                    f"{[j['id'] for j in others]}); giving the claim back")
                while running_on(self.gpu, tag)[0]:
                    time.sleep(1)
                shutil.rmtree(self.dir)
                return 0
            time.sleep(1)

        previous, t_swap = None, time.time()
        try:
            served = box_serve.serve(self.gpu, folded)
            previous = served.get("previous_model") or self.base
            self.save(state="serving" if served["ok"] else "failed", serve=served, previous_model=previous)
            if not served["ok"]:
                previous = None  # box_serve put it back itself, or could not
                self.save(error="the folded checkpoint did not come up")
                log(f"{name}: the folded checkpoint did not come up on GPU {self.gpu}: {served.get('error')}")
                return 1
            log(f"{name}: served on GPU {self.gpu} after {served['healthy_s']} s; {len(names)} templates, {taken} at once"
                + ("" if taken == slots else f" ({slots - taken} of the GPU's {slots} workers are busy outside the queue)"))
            (self.dir / "go").touch()
            self.save(state="running", t_go=time.time())
            deadline = time.time() + 60 * float(os.environ.get("EVAL_TIMEOUT_MIN", 240))
            while len(list((self.dir / "done").iterdir())) < len(names):
                if not running_on(self.gpu, tag)[0]:
                    log(f"{name}: the queue jobs are gone before the list was finished")
                    break
                if time.time() > deadline:
                    log(f"{name}: not finished after EVAL_TIMEOUT_MIN; stopping the pass")
                    break
                time.sleep(5)
            eval_s = round(time.time() - self.state["t_go"], 1)
        finally:
            (self.dir / "go").unlink(missing_ok=True)
            if previous:
                back = box_serve.serve(self.gpu, previous)
                self.save(restore=back)
                log(f"GPU {self.gpu} serves {previous} again" if back["ok"] else f"GPU {self.gpu}: could NOT put {previous} back: {back}")
            (self.dir / "hold").unlink(missing_ok=True)
            cancel_pending(tag)
        if self.state.get("restore", {}).get("ok"):  # nothing reads the folded checkpoints any more
            fold.prune(self.served, int(os.environ.get("KEEP_FOLDED", 1)))

        rows = read_rows(self.dir / "train", names)
        got = scores(rows, len(names))
        baseline = f"inkling_{MODE}_32k_task"
        base_rows = read_rows(self.bench / "recall_agent" / "runs" / f"{self.bench.name}_calib" / baseline / SPLIT, names)
        base_rows = [r for r in base_rows if r["condition"] == "task"]
        def comparison_keys(items):
            return {(r["template_id"], r["seed"], r["split"], r["bench_rev"], r["harness_rev"], r["reasoning_effort"])
                    for r in items}

        same_harness = bool(rows and base_rows) and comparison_keys(rows) == comparison_keys(base_rows)
        line = {"t": round(time.time(), 1), "run": self.run.name, "version": version, "policy": name,
                "adapter_sha256": info["adapter_sha256"], "slice": Path(self.slice).name, "templates": len(names),
                "complete": got["n"] == got["expected"] and got["errors"] == 0
                and all(r["condition"] == "task" for r in rows)
                and {r["template_id"] for r in rows} == set(names)
                and len(list((self.dir / "done").iterdir())) == len(names),
                **got, "base": scores(base_rows, len(names)) if same_harness else None,
                "same_harness_as_base": same_harness,
                "seconds": {"fold": info["seconds"], "serve": served["healthy_s"], "eval": eval_s,
                            "restore": self.state["restore"].get("healthy_s"), "total": round(time.time() - t_start, 1)},
                "workers": taken, "other_jobs_on_gpu": others_during(self.gpu, tag, t_swap, time.time())}
        write_json(self.dir / "metrics.json", line)
        self.report(line)
        self.save(state="done", complete=line["complete"], seconds=line["seconds"])
        if line["other_jobs_on_gpu"]:
            log(f"WARNING: jobs of somebody else ran on GPU {self.gpu} while it served {name}: {line['other_jobs_on_gpu']}")
        base = line["base"]
        base_score = f"{base['solved']}/{base['n']}" if base else "unavailable"
        log(f"{name}: solved {got['solved']}/{got['n']}; matched base {base_score}; pass {line['seconds']['total']} s"
            + ("" if line["complete"] else f"; INCOMPLETE: {got['n']}/{got['expected']} rows, {got['errors']} infrastructure errors"))
        if os.environ.get("PUBLISH") == "1" and line["complete"]:
            self.publish(entry, line)
        return 0 if line["complete"] else 1

    def report(self, line: dict) -> None:
        """One line per policy in tb/eval/metrics.jsonl (`complete` says whether every row is there and none is an
        infrastructure error), and for a complete pass the numbers as TensorBoard scalars at step = version."""
        from recall_agent.train import tb
        out = self.run / "tb" / "eval"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if not line["complete"]:
            return
        now = time.time()
        scalars = {k: line[k] for k in ("solved", "solved_median_tool_calls", "solved_median_tokens",
                                       "solved_median_wall_s") if line[k] is not None}
        scalars["solve_rate"] = line["solved"] / line["n"]
        events = [tb.event(now, 0, file_version="brain.Event:2")] + [tb.event(now, line["version"], f"eval/{k}", float(v))
                                                                      for k, v in scalars.items()]
        (out / f"events.out.tfevents.{int(now)}.{os.getpid()}.eval").write_bytes(b"".join(tb.record(e) for e in events))

    def publish(self, entry: dict, line: dict) -> None:
        """The evaluated adapter as it was published (PEFT format) and its metrics line, to a Hugging Face model repo."""
        from huggingface_hub import HfApi
        try:
            repo, where = os.environ["HF_REPO"], f"{self.run.name}/{line['policy']}"
            api = HfApi(token=os.environ.get("HF_TOKEN"))
            api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
            api.upload_folder(repo_id=repo, repo_type="model", folder_path=entry["path"], path_in_repo=where,
                              allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
                              commit_message=f"{where}: {line['solved']}/{line['n']} solved on {line['slice']}")
            api.upload_file(repo_id=repo, repo_type="model", path_or_fileobj=json.dumps(line, indent=1).encode(),
                            path_in_repo=f"{where}/eval_metrics.json", commit_message=f"{where}: eval metrics")
            self.save(published=f"{repo}/{where}")
            log(f"{line['policy']}: published to {repo}/{where}")
        except Exception as e:  # the scores are on disk either way
            self.save(publish_error=f"{type(e).__name__}: {e}")
            log(f"{line['policy']}: publish failed: {type(e).__name__}: {e}")


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "worker":
        worker(Path(argv[1]))
        return 0
    if len(argv) != 2 or argv[0] != "run":
        raise SystemExit(__doc__)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that a stopped pass still puts the GPU's model back
    sys.path[:0] = [str(HERE), str(REPO / "recall_agent")]
    from recall_agent.train import serving
    p = Pass(argv[1])
    p.root.mkdir(parents=True, exist_ok=True)
    if not p.recover():
        return 0
    entry = p.pick(serving.policies(p.run))
    return p.evaluate(entry, p.templates()) if entry else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
