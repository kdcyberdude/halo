"""Halo SFT (halo-private/scripts/training/sft.py, unchanged) with Inkling-2-Mini's loop messages built inside each
looped layer's gradient checkpoint (runs/train/inkling_messages.py, the RL trainer's patch: peak 84.1 GiB at 27.5k-token
rows on an RTX PRO 6000), so the synthetic traces (rows up to 18k tokens) train unpacked-or-packed on one 96 GB card.

  python sft_train.py CONFIG.yaml [--key=value ...]      HALO_SFT=<path to scripts/training/sft.py>  (one GPU)

The patch is installed on the policy right after Halo loads it and before the LoRA adapter is attached, as in
runs/train/halo_offline_stream.py. INKLING_MESSAGES_IN_LAYERS=0 trains with upstream's order instead."""
import os
import json
import math
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("INKLING_MESSAGES_DIR", str(HERE.parent.parent / "train")))

import halo.entrypoints.model_setup as model_setup  # noqa: E402
import halo.trainers.sft as sft  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

_load = model_setup.load_policy_model


class TrainingMonitor(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        metrics = {key: logs[key] for key in ("loss", "grad_norm", "eval_loss") if key in (logs or {})}
        if any(not math.isfinite(value) for value in metrics.values()):
            raise RuntimeError(f"Nonfinite training metric at step {state.global_step}: {metrics}")
        if metrics:
            print(json.dumps({"event": "training_metrics", "step": state.global_step,
                              "epoch": state.epoch, **metrics}), flush=True)


class MonitoredTrainer(sft.DistributedSFTTrainer):
    def __init__(self, *args, callbacks=None, **kwargs):
        super().__init__(*args, callbacks=[*(callbacks or ()), TrainingMonitor()], **kwargs)


def load_policy_model(*args, **kwargs):
    policy = _load(*args, **kwargs)
    if policy.model.config.model_type == "inkling2_loop" and os.environ.get("INKLING_MESSAGES_IN_LAYERS", "1") != "0":
        import inkling_messages

        inkling_messages.install(policy.model)
        print("sft_train: Inkling loop messages are built inside each looped layer's checkpoint", flush=True)
    if audit_rows := os.environ.get("SFT_AUDIT_ROWS"):
        from audit_likelihood import audit

        audit(policy.model, policy.tokenizer, args[1], audit_rows, os.environ["SFT_AUDIT_OUTPUT"],
              int(os.environ.get("SFT_AUDIT_LIMIT", "3")))
    return policy


model_setup.load_policy_model = load_policy_model  # sft.py imports the name, so patch before it is loaded
sft.DistributedSFTTrainer = MonitoredTrainer
script = os.environ.get("HALO_SFT", str(HERE.parents[2] / "scripts" / "training" / "sft.py"))
sys.argv = [script, *sys.argv[1:]]
runpy.run_path(script, run_name="__main__")
