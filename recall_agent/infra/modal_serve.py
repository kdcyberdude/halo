"""Serve a model from the halo-runs volume (or the Hub) with upstream vLLM (Inkling-2-Mini support) on Modal.

  MODEL=/outputs/sft-v0/merged modal deploy runs/modal_serve.py     # then: modal app stop halo-serve
  The URL is printed by deploy; it needs the header  Authorization: Bearer $SERVE_KEY  (from .env).
Scales to zero after 10 idle minutes.
"""
import os
import subprocess

import modal

MODEL = os.environ.get("MODEL", "thinkingmachines/Inkling-2-Mini")
KEY = os.environ.get("SERVE_KEY", "")
app = modal.App(os.environ.get("APP", "halo-serve"))
image = (modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini").dockerfile_commands(["ENTRYPOINT []", "RUN ln -sf $(command -v python3) /usr/local/bin/python"])
         .env({"HF_HOME": "/hf", "MODEL": MODEL, "SERVE_KEY": KEY}))
vols = {"/outputs": modal.Volume.from_name("halo-runs"), "/hf": modal.Volume.from_name("halo-hf", create_if_missing=True)}


@app.function(image=image, gpu="RTX-PRO-6000", volumes=vols, timeout=24 * 3600, scaledown_window=600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=1200)
def serve():
    cmd = (f"vllm serve {os.environ['MODEL']} --served-model-name mini --host 0.0.0.0 --port 8000 --max-model-len 32768 "
           "--gpu-memory-utilization 0.92 --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling "
           "--enable-prefix-caching --max-num-seqs 64")
    if os.environ.get("SERVE_KEY"):
        cmd += f" --api-key {os.environ['SERVE_KEY']}"
    subprocess.Popen(["bash", "-lc", cmd])
