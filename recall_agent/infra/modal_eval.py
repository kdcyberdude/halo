"""RecallBench in ONE Modal container: vLLM (upstream Inkling-2-Mini build) on the GPU + the eval against 127.0.0.1.

  modal run runs/modal_eval.py::main --model thinkingmachines/Inkling-2-Mini --name base --seeds 0,1,2
  modal run runs/modal_eval.py::main --model /outputs/sft-v1/release --name sft-v1 --split train --seeds 900 --npt 2
  modal run runs/modal_eval.py::speed [--model ...]     # server speed check (decode, prefill, vLLM startup lines)
Results land in the halo-runs volume under /outputs/evals/<name>_<split>_s<seed>/ and are copied to runs/ locally.
"""
import os
import subprocess
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("halo-eval")
image = (modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini")
         .dockerfile_commands(["ENTRYPOINT []", "RUN ln -sf $(command -v python3) /usr/local/bin/python"])
         .pip_install("fastapi", "uvicorn", "jinja2", "python-multipart", "playwright", "httpx", "pydantic")
         .run_commands("python3 -m playwright install --with-deps chromium")
         .env({"HF_HOME": "/hf"})
         .add_local_dir(os.environ.get("RECALL_AGENT_DIR") or os.path.join(HERE, "..", "recall_agent"), "/root/recall_agent",
                        ignore=[".venv", "**/__pycache__", "tests", "*.md", ".pytest_cache"]))
vols = {"/outputs": modal.Volume.from_name("halo-runs"), "/hf": modal.Volume.from_name("halo-hf", create_if_missing=True)}
SECRETS = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
VLLM_ARGS = os.environ.get("VLLM_ARGS", "")  # extra serve flags for experiments


def _start(model):
    return subprocess.Popen(["bash", "-lc", f"nvidia-smi > /tmp/smi.txt 2>&1; vllm serve {model} --served-model-name mini "
                             "--port 8000 --max-model-len 32768 --gpu-memory-utilization 0.92 --enable-auto-tool-choice "
                             "--tool-call-parser inkling --reasoning-parser inkling --enable-prefix-caching --max-num-seqs 64 "
                             f"{VLLM_ARGS} > /tmp/vllm.log 2>&1"])


def _wait(srv, t0):
    import urllib.request
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            return None
        except Exception:
            if srv.poll() is not None or time.time() - t0 > 1800:
                return {"error": "vllm failed", "log": open("/tmp/vllm.log").read()[-3000:]}
            time.sleep(5)


@app.function(image=image, gpu="RTX-PRO-6000", volumes=vols, timeout=4 * 3600, cpu=float(os.environ.get("EVAL_CPU", "32")), memory=65536, secrets=SECRETS)
def run_eval(model: str, name: str, split: str = "test", seeds: str = "0,1,2", npt: int = 5, version: int = 1,
             condition: str = "both", concurrency: int = 32, episode_timeout: int = 600, harness: str = "",
             templates: str = "") -> dict:
    """harness: JSON of harness-setting overrides (recall_agent/harness/config.py), e.g. '{"diff_snapshots": true}'."""
    t0 = time.time()
    srv = _start(model)
    if err := _wait(srv, t0):
        return err
    out = {"server_ready_s": round(time.time() - t0)}
    for s in seeds.split(","):
        d = f"/outputs/evals/{name}_{split}_s{s}"
        t = time.time()
        rc = subprocess.run(["bash", "-lc", f"cd /root/recall_agent && OPENAI_API_KEY=x python -m recall_agent.eval "
                             f"--base-url http://127.0.0.1:8000/v1 --model mini --seed {s} --split {split} --version {version} "
                             f"--n-per-template {npt} --condition {condition} --templates '{templates}'"
                             f" --concurrency {concurrency} --episode-timeout {episode_timeout} --out {d} 2>&1 | tail -14"],
                            env={**os.environ, "RECALL_HARNESS": harness}).returncode
        out[f"s{s}"] = {"rc": rc, "seconds": round(time.time() - t)}
        vols["/outputs"].commit()
    os.makedirs("/outputs/_logs", exist_ok=True)
    subprocess.run(["cp", "/tmp/vllm.log", f"/outputs/_logs/vllm_{name}_{split}.log"])
    vols["/outputs"].commit()
    srv.terminate()
    return out


@app.function(image=image, gpu="RTX-PRO-6000", volumes=vols, timeout=8 * 3600, cpu=32, memory=65536, secrets=SECRETS)
def rollouts(model: str, tag: str, seeds: str, samples: int = 4, limit: int = 0, concurrency: int = 16,
             temperature: float = 0.8, version: int = 1, budget_h: float = 3.0, condition: str = "both",
             harness: str = "") -> dict:
    """Self-rollouts of `model` on TRAIN tasks (collect.py, local provider) -> /outputs/rollouts/raw/mini_<tag>.jsonl.
    Stops starting new tasks after budget_h hours (resumable: rerun skips finished episodes)."""
    t0 = time.time()
    srv = _start(model)
    if err := _wait(srv, t0):
        return err
    p = subprocess.Popen(["bash", "-lc", f"cd /root/recall_agent && RECALL_DATA_DIR=/outputs/rollouts LOCAL_API_KEY=x "
                          f"python -m recall_agent.datagen.collect --teacher mini --provider local --seeds {seeds} "
                          f"--samples {samples} --limit {limit} --concurrency {concurrency} --temperature {temperature} "
                          f"--version {version} --condition {condition} --budget 1e9 --episode-timeout 1500 --tag {tag} 2>&1 | tail -20"],
                         env={**os.environ, "RECALL_HARNESS": harness})
    while p.poll() is None and time.time() - t0 < budget_h * 3600:
        time.sleep(60)
        vols["/outputs"].commit()
    if p.poll() is None:
        p.terminate()
    vols["/outputs"].commit()
    srv.terminate()
    return {"rc": p.returncode, "hours": round((time.time() - t0) / 3600, 2)}


@app.local_entrypoint()
def selfplay(model: str, tag: str, seeds: str, samples: int = 4, limit: int = 0, concurrency: int = 16,
             temperature: float = 0.8, version: int = 1, budget_h: float = 3.0, condition: str = "both", harness: str = ""):
    print(rollouts.remote(model, tag, seeds, samples, limit, concurrency, temperature, version, budget_h, condition, harness))


@app.function(image=image, gpu="RTX-PRO-6000", volumes=vols, timeout=3600, cpu=16, memory=65536, secrets=SECRETS)
def probe(model: str) -> str:
    """Decode tok/s (1 and 16 streams), ~5k-token prefill latency, nvidia-smi and vLLM's notable startup lines."""
    import concurrent.futures as cf
    import json
    import urllib.request
    srv = _start(model)
    if err := _wait(srv, time.time()):
        return str(err)

    def one(msg, n):
        b = json.dumps({"model": "mini", "messages": [{"role": "user", "content": msg}], "max_tokens": n}).encode()
        t = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=900))
        return r["usage"], time.time() - t

    one("hi", 5)
    u, dt = one("Write a 300-word story.", 400)
    lines = [f"single decode {u['completion_tokens'] / dt:.0f} tok/s"]
    t = time.time()
    with cf.ThreadPoolExecutor(16) as ex:
        rs = list(ex.map(lambda i: one(f"Write a 300-word story #{i}.", 400), range(16)))
    lines.append(f"16x decode {sum(r[0]['completion_tokens'] for r in rs) / (time.time() - t):.0f} tok/s")
    long = " ".join(f"item{i} price {i * 7 % 97}" for i in range(1500))
    u, dt = one(long + "\nWhich item has price 3? Answer briefly.", 20)
    lines.append(f"prefill {u['prompt_tokens']} tok: {dt:.2f}s")
    keys = ("backend", "cuda graph", "kv cache", "concurrency", "compil", "quant", "warn", "fp4", "marlin")
    keep = [l[-220:] for l in open("/tmp/vllm.log").read().splitlines() if any(k in l.lower() for k in keys)]
    srv.terminate()
    return "\n".join(lines + [open("/tmp/smi.txt").read()[:1200]] + keep[-40:])


@app.local_entrypoint()
def main(model: str, name: str, split: str = "test", seeds: str = "0,1,2", npt: int = 5, version: int = 1,
         condition: str = "both", concurrency: int = 32, episode_timeout: int = 600, harness: str = "",
         templates: str = ""):
    r = run_eval.remote(model, name, split, seeds, npt, version, condition, concurrency, episode_timeout, harness, templates)
    print(r)
    for s in seeds.split(","):
        local = os.path.join(HERE, "..", "runs", f"modal_{name}_{split}_s{s}")
        os.makedirs(local, exist_ok=True)
        for f in ("results.jsonl", "summary.json"):
            subprocess.run(["modal", "volume", "get", "--force", "halo-runs", f"/evals/{name}_{split}_s{s}/{f}", os.path.join(local, f)])


@app.local_entrypoint()
def speed(model: str = "thinkingmachines/Inkling-2-Mini"):
    print(probe.remote(model))
