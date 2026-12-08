"""Run the project SFT on Kaggle with all network access disabled."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import yaml

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
FILES = {
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "model-00001-of-00001.safetensors": "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
}


def locate(name):
    paths = list(INPUT.rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one input named {name}, found {len(paths)}")
    return paths[0]


def unpack(archive, destination):
    destination.mkdir()
    codec = destination.parent / "zstd"
    shutil.copyfile(locate("halo-codec/zstd"), codec)
    codec.chmod(0o755)
    subprocess.run(["tar", f"--use-compress-program={codec}", "-xf", str(archive), "-C", str(destination)],
                   check=True)


def main():
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    print(json.dumps({"event": "gpu_verified", "gpu": gpu}), flush=True)
    if "RTX PRO 6000" not in gpu:
        raise RuntimeError("This SFT recipe requires the NVIDIA RTX PRO 6000")
    model = locate("model-00001-of-00001.safetensors").parent
    for name, expected in FILES.items():
        with (model / name).open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Attached base checkpoint differs from the validated source: {name}")
    print(json.dumps({"event": "weights_verified", "files": list(FILES)}), flush=True)
    scratch = Path(tempfile.mkdtemp(prefix="halo-sft-"))
    runtime = scratch / "runtime"
    unpack(locate("runtime.tar.zst"), runtime)
    payload = scratch / "code"
    shutil.copytree(locate("halo-sft-payload/halo-src").parent, payload)
    interpreter = runtime / "python/bin/python3.12"
    repo = payload / "halo-src"
    scripts = payload / "project/runs/sft/kaggle"
    output = WORK / "adapter"
    data = locate("train.jsonl")
    run = json.loads(locate("halo-run.json").read_text())
    config = scratch / "train.yaml"
    settings = yaml.safe_load((scripts / "sft-synth.yaml").read_text())
    if settings.get("test_size") == 0:
        settings.pop("test_size")
    settings.update(model_name_or_path=str(model), dataset=[str(data)], output_dir=str(output),
                    logging_nan_inf_filter=False)
    for option in run["training_overrides"]:
        key, value = option.removeprefix("--").split("=", 1)
        settings[key] = yaml.safe_load(value)
    config.write_text(yaml.safe_dump(settings))
    env = {
        **os.environ,
        "PYTHONPATH": f"{repo}:{runtime / 'site-packages'}",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
        "HALO_SFT": str(repo / "scripts/training/sft.py"),
        "SFT_AUDIT_ROWS": str(locate("audit.jsonl")),
        "SFT_AUDIT_OUTPUT": str(WORK / "base-likelihood.jsonl"),
        "SFT_AUDIT_LIMIT": str(run["audit_rows"]),
    }
    subprocess.run([str(interpreter), "-c", "import torch, transformers; assert torch.cuda.is_available(); "
                    "print(torch.__version__, transformers.__version__, flush=True)"], env=env, check=True)
    command = [str(interpreter), "-X", "faulthandler", str(scripts / "sft_train.py"), str(config)]
    print(json.dumps({"event": "training_start", "mode": run["mode"]}), flush=True)
    try:
        subprocess.run(command, env=env, check=True)
        checkpoints = sorted(p.name for p in output.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file())
        if not checkpoints:
            raise RuntimeError("The trainer did not save an adapter checkpoint")
        print(json.dumps({"event": "training_complete", "checkpoints": checkpoints}), flush=True)
    finally:
        shutil.rmtree(scratch)


if __name__ == "__main__":
    main()
