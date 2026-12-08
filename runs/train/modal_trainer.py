"""The trainer of the async loop on a Modal B200 (or H200). Nothing here was launched by the build: ~$6.25/h on B200.

  modal run runs/train/modal_trainer.py --run probe --probe 6000,12000,20000,28000   # ~10 min: peak memory per row length
  modal run --detach runs/train/modal_trainer.py --run async-1                        # trains until stopped (or max_rounds)

The run directory is /outputs/async/<run> on the halo-runs volume. The rollout side (the machine with the inference
GPUs and the pi harness) keeps its own copy and exchanges files with the volume through runs/train/sync_modal.sh
(loop config: extra.sync_cmd): it uploads config.json and the episodes, and downloads the policies.

UNVERIFIED: the Halo part follows runs/modal_halo.py, which has trained on Modal; the commit/reload loop that makes
the two sides see each other's files has not been run (ops/training-recipe.md, section 10, check 6).
"""
import os
import subprocess
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
app = modal.App("halo-async-trainer")
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
         .dockerfile_commands(["ENTRYPOINT []"])
         .env({"HF_HOME": "/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}))
PATCH_DIR = "/root/halo_patch"  # our branch's files over the image's /workspace, as runs/modal_halo.py does
for _f in ("scripts/training/grpo/offline.py", "halo/data/chat_render.py", "halo/data/completion_spans.py"):
    image = image.add_local_file(os.path.join(REPO, "halo-private", _f), f"{PATCH_DIR}/{_f}")
image = (image.add_local_dir(HERE, "/root/repo/runs/train", ignore=["tests", "dry-run", "run", "**/__pycache__"])
         .add_local_file(os.path.join(REPO, "recall_agent/recall_agent/__init__.py"), "/root/repo/recall_agent/recall_agent/__init__.py")
         .add_local_dir(os.path.join(REPO, "recall_agent/recall_agent/train"), "/root/repo/recall_agent/recall_agent/train",
                        ignore=["**/__pycache__"]))
vols = {"/outputs": modal.Volume.from_name("halo-runs", create_if_missing=True),
        "/hf": modal.Volume.from_name("halo-hf", create_if_missing=True)}


@app.function(image=image, gpu="B200", volumes=vols, timeout=24 * 3600, cpu=8, memory=98304,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def trainer(run: str, gpu: str = "b200", probe: str = "", extra: str = "") -> int:
    run_dir = f"/outputs/async/{run}"
    os.makedirs(run_dir, exist_ok=True)
    subprocess.run(["bash", "-lc", f"cp -r {PATCH_DIR}/. /workspace/ && nvidia-smi --query-gpu=name,memory.total --format=csv"], check=True)
    env = {**os.environ, "RUN_DIR": run_dir, "TRAINER_GPU": gpu, "REPO": "/root/repo", "HALO_ROOT": "/workspace", "EXTRA": extra}
    if probe:
        env["PROBE"] = probe
        env["LOOP_CONFIG"] = ""
    else:
        while not os.path.exists(f"{run_dir}/config.json"):  # uploaded by the rollout side's first sync
            time.sleep(15)
            vols["/outputs"].reload()
        env["LOOP_CONFIG"] = f"{run_dir}/config.json"
    proc = subprocess.Popen(["bash", "/root/repo/runs/train/trainer.sh"], env=env)
    while proc.poll() is None:  # publish what the trainer wrote, fetch what the rollout side uploaded
        time.sleep(20)
        try:
            vols["/outputs"].commit()
            vols["/outputs"].reload()
        except Exception as error:  # a file open at that moment: the next pass does it
            print(f"volume sync skipped: {type(error).__name__}: {error}", flush=True)
    vols["/outputs"].commit()
    return proc.returncode


@app.local_entrypoint()
def main(run: str, gpu: str = "b200", probe: str = "", extra: str = ""):
    fn = trainer.with_options(gpu={"b200": "B200", "h200": "H200"}[gpu])
    print("trainer exit code:", fn.remote(run, gpu, probe, extra))
