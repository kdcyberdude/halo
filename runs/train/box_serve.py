#!/usr/bin/env python3
"""Restart one SGLang server of the GPU box (container halo-mini-gpu<G>, port 3000<G>) on another checkpoint and wait
until it answers. Runs on the box (ssh kd@gpus); stdlib only, like gpubox/gq.py.

  box_serve.py GPU MODEL_DIR                      by hand, and from box_eval.py
  PORT=3000<G> MODEL_PATH=<dir> box_serve.py      as the loop's extra.restart_cmd (recall_agent/train/serving.py)

The container is replaced through runs/gpus_serve.sh (docker rm -f, docker run -d). What this adds:
- The new container gets the sglang flags of the one it replaces (FLAGS=keep, the default): they are read from
  `docker inspect` and passed as gpus_serve.sh's MM / SWA / MRR / CTX / MEMFRAC / HICACHE / SPEC / EXTRA; the result is
  compared flag by flag and corrected once through EXTRA, so a copy of gpus_serve.sh with other defaults (the Mac's and
  the box's differ) still gives the same server. FLAGS=default: gpus_serve.sh's own defaults and the caller's env.
- The docker restart policy of the replaced container is put back (the box runs them with unless-stopped).
- The old container is removed, and seen to be gone, before gpus_serve.sh runs (its own `docker rm -f` can time out).
- It waits for /health and one real chat completion, and prints one JSON line with the timings.
- If the new checkpoint does not come up within START_TIMEOUT (default 900 s), the previous checkpoint is started
  again with the same flags and the exit code is 1 (2 if that fails too).
It does not look at the job queue: whoever calls it makes sure nothing else is using that server (box_eval.py does).
  GPUS_SERVE=/path/gpus_serve.sh   default /alex/halo/runs/gpus_serve.sh (the box's own copy), else the repo's"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENV_FLAGS = {"MEMFRAC": "--mem-fraction-static", "SWA": "--swa-full-tokens-ratio", "CTX": "--context-length",
             "MRR": "--max-running-requests"}
ENV_SWITCHES = {"SPEC": "--speculative-algorithm", "MM": "--enable-multimodal", "HICACHE": "--enable-hierarchical-cache"}


def gpus_serve() -> str:
    for p in (os.environ.get("GPUS_SERVE"), "/alex/halo/runs/gpus_serve.sh", str(REPO / "runs" / "gpus_serve.sh")):
        if p and os.path.exists(p):
            return p
    raise SystemExit("box_serve: no gpus_serve.sh (set GPUS_SERVE)")


def inspect(name: str) -> dict | None:
    r = subprocess.run(["docker", "inspect", name], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    c = json.loads(r.stdout)[0]
    return {"args": c["Args"], "restart": c["HostConfig"]["RestartPolicy"]["Name"], "running": c["State"]["Running"],
            "restarts": c["RestartCount"],
            "model": next((m["Source"] for m in c["Mounts"] if m["Destination"] == "/model"), None)}


def flags(args: list[str]) -> dict:
    """The server's options as sglang resolves them: the last occurrence of an option wins."""
    out, i = {}, 0
    while i < len(args):
        if args[i].startswith("--"):
            valued = i + 1 < len(args) and not args[i + 1].startswith("--")
            out[args[i]] = args[i + 1] if valued else True
            i += valued
        i += 1
    return out


def serve_env(want: dict, extra: str = "") -> dict:
    """gpus_serve.sh's environment for a server with the options `want`."""
    env = {var: "1" if flag in want else "0" for var, flag in ENV_SWITCHES.items()}
    env.update({var: want[flag] for var, flag in ENV_FLAGS.items() if flag in want})
    return {**env, "EXTRA": extra}


def remove(name: str, timeout_s: float = 180.0) -> None:
    """Remove the container and wait until it is gone. gpus_serve.sh's own `docker rm -f` gives up after 10 s, and a
    loaded server needs longer to die (measured 11-15 s), which made the `docker run` after it fail on the name."""
    deadline = time.monotonic() + timeout_s
    while inspect(name) is not None:
        if time.monotonic() > deadline:
            raise RuntimeError(f"container {name} could not be removed")
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        time.sleep(1)


def start(gpu: int, model: str, name: str, old: dict | None) -> dict:
    """docker rm -f + docker run through gpus_serve.sh. Returns the environment it was given."""
    def run(env):
        remove(name)
        r = subprocess.run(["bash", gpus_serve(), str(gpu), model, name], env={**os.environ, **env},
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"gpus_serve.sh failed: {r.stderr.strip()[-400:]}")

    keep = old is not None and os.environ.get("FLAGS", "keep") == "keep"
    want = flags(old["args"]) if keep else {}
    env = serve_env(want) if keep else {}
    run(env)
    got = flags(inspect(name)["args"])
    if keep and got != want:  # this copy of gpus_serve.sh hard-codes other values: restate them where a later option wins
        surplus = sorted(set(got) - set(want))
        if surplus:
            raise RuntimeError(f"gpus_serve.sh adds options the replaced server did not have: {surplus}")
        env = serve_env(want, " ".join(k if want[k] is True else f"{k} {want[k]}" for k in want if got.get(k) != want[k]))
        run(env)
        got = flags(inspect(name)["args"])
        if got != want:
            diff = {k: (want.get(k), got.get(k)) for k in set(want) | set(got) if want.get(k) != got.get(k)}
            raise RuntimeError(f"could not reproduce the replaced server's options (wanted, got): {diff}")
    if old and old["restart"] not in ("", "no"):
        subprocess.run(["docker", "update", "--restart", old["restart"], name], capture_output=True, check=True)
    return env


def wait_healthy(port: int, name: str, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if urllib.request.urlopen(f"http://localhost:{port}/health", timeout=5).status == 200:
                return True
        except OSError:
            pass
        c = inspect(name)
        if c is None or not c["running"] or c["restarts"] > 0:  # the server process died while loading
            return False
        time.sleep(2)
    return False


def first_request(port: int, served_name: str) -> float:
    body = {"model": served_name, "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 4, "temperature": 0}
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.monotonic()
    json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]
    return round(time.monotonic() - t0, 2)


def serve(gpu: int, model: str, timeout_s: float = 900.0, log=lambda m: print(m, file=sys.stderr, flush=True)) -> dict:
    """Restart halo-mini-gpu<gpu> on `model`. Returns the timings; {"ok": False, ...} after a rollback."""
    name, port = f"halo-mini-gpu{gpu}", 30000 + gpu
    model = str(Path(model).resolve())
    for need in ("config.json", "model.safetensors.index.json"):
        if not os.path.exists(os.path.join(model, need)):
            raise SystemExit(f"box_serve: {model} has no {need}; the running server was not touched")
    old = inspect(name)
    out = {"ok": False, "gpu": gpu, "name": name, "model": model, "previous_model": old and old["model"]}
    t0 = time.monotonic()
    try:
        out["env"] = start(gpu, model, name, old)
        out["start_s"] = round(time.monotonic() - t0, 2)
        if wait_healthy(port, name, timeout_s):
            out["healthy_s"] = round(time.monotonic() - t0, 2)
            out["first_request_s"] = first_request(port, flags(inspect(name)["args"]).get("--served-model-name", "mini"))
            out["ok"] = True
            return out
        out["error"] = "the server did not answer /health"
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    log(f"box_serve: {name} on {model} failed: {out['error']}")
    log(subprocess.run(["docker", "logs", "--tail", "30", name], capture_output=True, text=True).stderr[-3000:])
    if old and old["model"] and old["model"] != model:
        log(f"box_serve: putting {old['model']} back")
        try:
            start(gpu, old["model"], name, old)
            out["rolled_back"] = wait_healthy(port, name, timeout_s)
        except (RuntimeError, OSError) as e:
            out["rolled_back"] = False
            log(f"box_serve: rollback failed: {e}")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    gpu = int(a[0]) if a else int(os.environ["PORT"]) - 30000
    model = a[1] if len(a) > 1 else os.environ["MODEL_PATH"]
    if not 0 <= gpu <= 7:
        raise SystemExit(f"box_serve: GPU {gpu}? (ports are 3000<gpu>)")
    res = serve(gpu, model, float(os.environ.get("START_TIMEOUT", 900)))
    print(json.dumps(res), flush=True)
    sys.exit(0 if res["ok"] else 1 if res.get("rolled_back") else 2)
