"""Evaluate adapter checkpoints with the frozen browser harness on offline Kaggle."""
from collections import Counter
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
PORT = 30080
SERVER = f"http://127.0.0.1:{PORT}"
FINAL_SEEDS = {1001, 1002, 1003}
MODEL_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"


def locate(name):
    paths = list(INPUT.rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one input named {name}, found {len(paths)}")
    return paths[0]


def unpack(archive, destination):
    destination.mkdir()
    codec = destination.parent / "zstd"
    if not codec.exists():
        shutil.copyfile(locate("halo-codec/zstd"), codec)
        codec.chmod(0o755)
    subprocess.run(["tar", f"--use-compress-program={codec}", "-xf", str(archive), "-C", str(destination)], check=True)


def link_cuda_driver(scratch):
    # Kaggle provides the runtime soname. FlashInfer also needs the unversioned linker name.
    ctypes.CDLL("libcuda.so.1")
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6:
            mapped = Path(fields[5])
            if mapped.name.startswith("libcuda.so."):
                links = scratch / "cuda-linker"
                links.mkdir()
                (links / "libcuda.so").symlink_to(mapped.resolve(strict=True))
                return links
    raise RuntimeError("The NVIDIA driver loaded but its library path could not be located")


def stage_browser_runtime(harness, scratch):
    # The unprivileged MCP process needs Node and Playwright, while the grader stays private.
    harness.chmod(0o700)
    runtime = scratch / "browser-runtime"
    runtime.mkdir()
    node = runtime / "node"
    shutil.copy2(harness / "node/bin/node", node)
    modules = runtime / "node_modules"
    packaged = harness / "pi-harness/node_modules"
    for package in ("@playwright/mcp", "playwright", "playwright-core"):
        shutil.copytree(packaged / package, modules / package, symlinks=True, copy_function=os.link)
    return node, modules / "@playwright/mcp"


def wait_healthy(process):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"SGLang exited with code {process.returncode}; see the server log")
        try:
            with urllib.request.urlopen(SERVER + "/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(3)
    raise TimeoutError("SGLang did not become healthy within ten minutes")


def read_results(policy, seed):
    path = WORK / "evaluation" / policy / str(seed) / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keyed = {(row["task_id"], row["condition"]): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate task instances in {path}")
    return keyed


def compare(checkpoint, seeds):
    comparisons = []
    for seed in seeds:
        base, tuned = read_results("base", seed), read_results(checkpoint, seed)
        for key in base.keys() & tuned.keys():
            for field in ("bench_rev", "harness_rev"):
                if base[key].get(field) != tuned[key].get(field):
                    raise ValueError(f"Mismatched {field} in eval pair {key}")
        eligible = [key for key in base.keys() & tuned.keys() if base[key]["end"] != "error" and tuned[key]["end"] != "error"]
        comparisons.append({
            "seed": seed, "paired": len(eligible), "base_only_instances": len(base.keys() - tuned.keys()),
            "adapter_only_instances": len(tuned.keys() - base.keys()),
            "infra_pairs_excluded": len(base.keys() & tuned.keys()) - len(eligible),
            "base_solved": sum(bool(base[key]["success"]) for key in eligible),
            "adapter_solved": sum(bool(tuned[key]["success"]) for key in eligible),
            "gains": sum(not base[key]["success"] and bool(tuned[key]["success"]) for key in eligible),
            "losses": sum(bool(base[key]["success"]) and not tuned[key]["success"] for key in eligible),
        })
    print(json.dumps({"event": "paired_evaluation", "policy": checkpoint, "seeds": comparisons}), flush=True)
    return comparisons


def score_tone(root):
    audits = list(INPUT.rglob("halo-tone-audit.json"))
    if not audits:
        return
    result = []
    for case in json.loads(audits[0].read_text()):
        scored = {"seed": case["seed"], "condition": case["condition"]}
        for variant in case["variants"]:
            ids, first = variant["input_ids"], variant["first"]
            # SGLang emits a null at the first requested position. Start one token earlier.
            body = json.dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                               "return_logprob": True, "logprob_start_len": first - 1}).encode()
            request = urllib.request.Request(SERVER + "/generate", data=body,
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=180) as response:
                values = json.load(response)["meta_info"]["input_token_logprobs"][-(len(ids) - first):]
            if [value[1] for value in values] != ids[first:] or any(value[0] is None for value in values):
                raise ValueError("SGLang returned an unexpected alignment for the tone comparison")
            total = sum(value[0] for value in values)
            scored[variant["name"]] = {"tokens": len(values), "mean_logp": total / len(values), "sum_logp": total}
        result.append(scored)
    (root / "tone-comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"event": "same_context_tone_comparison", "rows": result}), flush=True)


def run_policy(name, checkpoint, model, plan, scratch, env, python, harness_python, harness_env):
    if checkpoint is None:
        served_model = model
    else:
        served_model = scratch / "folded"
        subprocess.run(
            [str(harness_python), "-c", "import sys; from fold import fold; print(fold(*sys.argv[1:]))",
             str(model), str(checkpoint), str(served_model)],
            check=True, env=harness_env,
        )
    root = WORK / "evaluation" / name
    root.mkdir(parents=True)
    command = [
        str(python), "-m", "sglang.launch_server", "--model-path", str(served_model),
        "--served-model-name", "mini", "--attention-backend", "fa4", "--dtype", "bfloat16",
        "--reasoning-parser", "inkling", "--tool-call-parser", "inkling2",
        "--context-length", "65536", "--chunked-prefill-size", "2048",
        "--mem-fraction-static", "0.84", "--max-running-requests", "8",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    log_path = root / "sglang.log"
    print(json.dumps({"event": "starting_inference", "policy": name}), flush=True)
    with log_path.open("w") as log:
        server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            try:
                wait_healthy(server)
            except (RuntimeError, TimeoutError):
                with log_path.open("rb") as reader:
                    reader.seek(max(0, log_path.stat().st_size - 12_000))
                    print(reader.read().decode(errors="replace"), flush=True)
                raise
            if name == "base":
                try:
                    score_tone(root)
                except (OSError, ValueError, KeyError) as error:
                    print(json.dumps({"event": "tone_comparison_error", "error": str(error)}), flush=True)
            counts = []
            for seed in plan["seeds"]:
                out = root / str(seed)
                command = [
                    str(harness_python), "-m", "recall_agent.eval", "--harness", "pi",
                    "--base-url", SERVER + "/v1", "--model", "mini", "--api-key-env", "OPENAI_API_KEY",
                    "--version", "3", "--split", plan["split"], "--seed", str(seed),
                    "--n-per-template", "1", "--templates", ",".join(plan["templates"]),
                    "--reasoning-effort", "off", "--concurrency", "4",
                    "--episode-timeout", "3600", "--live-recall", "--out", str(out),
                ]
                subprocess.run(command, env=harness_env, check=True)
                rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
                if any(row.get("condition") != "task" or row.get("n_cards_preloaded") != 0
                       or not (row.get("harness") or {}).get("live_recall")
                       or not (row.get("harness") or {}).get("no_done") for row in rows):
                    raise RuntimeError("An evaluation episode did not use the shared live-recall harness")
                summary = {"event": "eval_finished", "policy": name, "seed": seed,
                           "expected": len(plan["templates"]), "episodes": len(rows),
                           "solved": sum(bool(row["success"]) for row in rows),
                           "ends": dict(Counter(row["end"] for row in rows)),
                           "when_utc": datetime.now(timezone.utc).isoformat()}
                (out / "score.json").write_text(json.dumps(summary, indent=2))
                print(json.dumps(summary), flush=True)
                counts.append(summary)
            return counts
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main():
    plan = json.loads(locate("halo-eval.json").read_text())
    using_final = set(plan["seeds"]) & FINAL_SEEDS
    if plan["split"] == "test":
        if (set(plan["final_seed_plan"]) != FINAL_SEEDS or len(plan["seeds"]) != 1
                or not using_final or len(plan["checkpoints"]) != 1):
            raise ValueError("Each final evaluation shard needs one reserved seed and one selected adapter")
    elif using_final or plan["split"] != "train":
        raise ValueError("Dev evaluation cannot use reserved final seeds")
    weights = locate("model-00001-of-00001.safetensors")
    with weights.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA256:
            raise RuntimeError("Evaluation requires the same base weights as training")
    model = weights.parent
    scratch = Path(tempfile.mkdtemp(prefix="halo-eval-"))
    scratch.chmod(0o755)
    try:
        serve = scratch / "serve"
        harness = scratch / "harness"
        cuda_linker = link_cuda_driver(scratch)
        print(json.dumps({"event": "inference_runtime_preparation", "driver": str((cuda_linker / "libcuda.so").resolve())}), flush=True)
        unpack(locate("sglang-runtime.tar.zst"), serve)
        unpack(locate("halo-eval-harness.tar.zst"), harness)
        py_root = serve / "opt/python/cpython-3.12.16-linux-x86_64-gnu"
        python = py_root / "bin/python3.12"
        sgl = serve / "opt/sglang/lib/python3.12/site-packages"
        env = {
            **os.environ, "PATH": f"{py_root / 'bin'}:{os.environ['PATH']}",
            "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
            "LIBRARY_PATH": os.pathsep.join([str(cuda_linker), *filter(None, [os.environ.get("LIBRARY_PATH")])]),
            "PYTHONPATH": f"{serve / 'sgl-workspace/sglang/python'}:{serve / 'sgl-workspace/sgl-nvidia-mega'}:"
                          f"{sgl}:{sgl / 'nvidia_cutlass_dsl/dsl_packages'}",
            "SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL": "1",
        }
        node, playwright_mcp = stage_browser_runtime(harness, scratch)
        libraries = harness / "browser-libs"
        shutil.copytree(locate("libatk-1.0.so.0").parent, libraries)
        harness_env = {
            **env, "PYTHONPATH": f"{harness / 'recall_agent'}:{harness / 'site-packages'}:{harness}",
            "PATH": f"{node.parent}:{py_root / 'bin'}:{os.environ['PATH']}",
            "PI_NODE": str(node), "PI_HARNESS_DIR": str(harness / "pi-harness"),
            "HALO_PLAYWRIGHT_MCP_DIR": str(playwright_mcp),
            "BROWSER_RECALL_DIR": str(harness / "browser-recall"),
            "PLAYWRIGHT_BROWSERS_PATH": str(harness / "browsers"),
            "LD_LIBRARY_PATH": f"{libraries}:{os.environ.get('LD_LIBRARY_PATH', '')}",
            "HALO_PI_CONTEXT_WINDOW": "32768", "OPENAI_API_KEY": "local-only",
            "OPENBLAS_NUM_THREADS": "4",
        }
        result = run_policy("base", None, model, plan, scratch, env, python, python, harness_env)
        comparisons = {}
        for checkpoint in plan["checkpoints"]:
            adapter = locate(checkpoint + "/adapter_model.safetensors").parent
            result.extend(run_policy(checkpoint, adapter, model, plan, scratch, env, python, python, harness_env))
            comparisons[checkpoint] = compare(checkpoint, plan["seeds"])
        (WORK / "eval-summary.json").write_text(json.dumps({"runs": result, "paired": comparisons}, indent=2))
    finally:
        shutil.rmtree(scratch)


if __name__ == "__main__":
    main()
