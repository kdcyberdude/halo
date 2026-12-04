"""Run Halo CPU tests from our private copy inside the Halo image (Modal, CPU only).

  modal run runs/halo_cpu_tests.py --tests "tests/cpu/data/test_segmented_turn_spans.py"
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("halo-cpu-tests")
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
         .dockerfile_commands(["ENTRYPOINT []"]).env({"HF_HOME": "/hf"})
         .add_local_dir(os.path.join(HERE, "..", "halo-private", "halo"), "/src/halo")
         .add_local_dir(os.path.join(HERE, "..", "halo-private", "tests"), "/src/tests")
         .add_local_dir(os.path.join(HERE, "..", "halo-private", "jinja-templates"), "/src/jinja-templates")
         .add_local_file(os.path.join(HERE, "..", "halo-private", "pyproject.toml"), "/src/pyproject.toml"))
vols = {"/hf": modal.Volume.from_name("halo-hf", create_if_missing=True)}


@app.function(image=image, volumes=vols, cpu=4, memory=16384, timeout=3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def run(tests: str, models: str) -> str:
    import subprocess
    from huggingface_hub import snapshot_download
    for m in filter(None, models.split(",")):
        snapshot_download(m, allow_patterns=["*.json", "*.jinja", "tokenizer*", "*.model", "*.txt"])
    r = subprocess.run(["bash", "-lc", f"cd /src && python -m pytest -q -p no:cacheprovider -p no:warnings --tb=short {tests} 2>&1"],
                       capture_output=True, text=True)
    return r.stdout + r.stderr


@app.local_entrypoint()
def main(tests: str, models: str = "thinkingmachines/Inkling-Small"):
    print(run.remote(tests, models))
