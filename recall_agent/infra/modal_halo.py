"""Run Halo training on Modal (RTX PRO 6000 by default) with persistent volumes.

  modal volume put halo-data <local> <remote>          # upload datasets once
  modal run runs/modal_halo.py::train --cfg runs/configs/X.yaml [--method sft] [--gpu RTX-PRO-6000] [--merge]
  modal run --detach ... to keep it running after the client exits.
  Offline GRPO on multi-turn rollouts: --method grpo/offline --env 'OFFLINE_GRPO_ASSISTANT_MARKER="<|message_model|>"'

Volumes: /data (halo-data, datasets), /outputs (halo-runs, checkpoints and logs), /hf (halo-hf, model cache).
"""
import os
import subprocess

import modal

app = modal.App("halo-train")
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
         .dockerfile_commands(["ENTRYPOINT []"])
         .env({"HF_HOME": "/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}))
vols = {"/data": modal.Volume.from_name("halo-data", create_if_missing=True),
        "/outputs": modal.Volume.from_name("halo-runs", create_if_missing=True),
        "/hf": modal.Volume.from_name("halo-hf", create_if_missing=True)}
PATCH_DIR = "/root/halo_patch"  # files from our branch copied over the image's /workspace (fixes not in the image)
PATCHED = ["scripts/training/grpo/offline.py",  # assistant-span loss mask for multi-turn offline GRPO
           "halo/data/chat_render.py", "halo/data/completion_spans.py"]  # Inkling 2: train every message of a turn
for _f in PATCHED:
    image = image.add_local_file(os.path.join(os.path.dirname(__file__), "..", "halo-private", _f), f"{PATCH_DIR}/{_f}")


def _sh(cmd: str) -> int:
    print("+", cmd, flush=True)
    return subprocess.run(["bash", "-lc", cmd], cwd="/workspace").returncode


@app.function(image=image, gpu="RTX-PRO-6000", volumes=vols, timeout=6 * 3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def run_halo(cfg_text: str, name: str, method: str = "sft", merge: bool = False, extra: str = "", env: str = "") -> dict:
    _sh(f"cp -r {PATCH_DIR}/. /workspace/ && nvidia-smi --query-gpu=name,memory.total --format=csv && "
        "python3 -c 'import halo.data.completion_spans as m; print(\"halo from\", m.__file__)'")
    os.makedirs("/outputs/_logs", exist_ok=True)  # not inside output_dir: Halo refuses a non-empty one
    cfg = f"/outputs/_logs/{name}.yaml"
    open(cfg, "w").write(cfg_text)
    rc = _sh(f"{env} halo launch {method} {cfg} -- --attn_implementation=sdpa {extra} 2>&1 | tee /outputs/_logs/{name}.log; exit ${{PIPESTATUS[0]}}")
    out = {"train_exit": rc}
    if rc == 0 and merge:
        ck = sorted([d for d in os.listdir(f"/outputs/{name}") if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))[-1]
        out["merge_exit"] = _sh(f"python3 scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/{name}/{ck} "
                                f"--output_dir /outputs/{name}/merged 2>&1 | tail -5")
    vols["/outputs"].commit()
    return out


@app.local_entrypoint()
def train(cfg: str, method: str = "sft", merge: bool = False, extra: str = "", name: str = "", env: str = ""):
    name = name or os.path.splitext(os.path.basename(cfg))[0]
    print(run_halo.remote(open(cfg).read(), name, method, merge, extra, env))


@app.function(image=image, gpu="RTX-PRO-6000", volumes=vols, timeout=2 * 3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def merge_ckpt(adapter_dir: str, output_dir: str) -> int:
    _sh(f"cp -r {PATCH_DIR}/. /workspace/")
    rc = _sh(f"python3 scripts/after_training/merge_peft_adapters.py --adapter_dir {adapter_dir} --output_dir {output_dir} 2>&1 | tail -5")
    vols["/outputs"].commit()
    return rc


@app.local_entrypoint()
def merge(adapter_dir: str, output_dir: str):
    """modal run runs/modal_halo.py::merge --adapter-dir /outputs/X/checkpoint-N --output-dir /outputs/X/merged"""
    print(merge_ckpt.remote(adapter_dir, output_dir))
