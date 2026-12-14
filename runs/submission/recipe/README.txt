# Browser Recall · Inkling 2 Mini offline GRPO v2

Run from the Halo checkout root. The commands assume this directory is `runs/submission/recipe`. Download the pinned base model (`thinkingmachines/Inkling-2-Mini`) into `./Inkling-2-Mini` and the full training dataset (`kdcyberdude/dejaweb-recallbench-grpo-v2`) into `./dataset`:

```bash
hf download thinkingmachines/Inkling-2-Mini --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --local-dir ./Inkling-2-Mini
hf download --repo-type dataset kdcyberdude/dejaweb-recallbench-grpo-v2 --local-dir ./dataset
```

Keep the relative file layout intact and use an empty output directory. The paths in `train.yaml` are relative to the working directory.

The original run used Python 3.12, Halo, PyTorch 2.11.0+cu130, Triton 3.6.0, Transformers 5.24.1, PEFT 0.22.0, TRL 1.14.2, Datasets 5.0.1, PyArrow 24.0.0 and safetensors 0.8.0 on three 32 GB RTX 5090s and four 24 GB RTX 4090s.

### Running on H100 / H200 / B200 / RTX 6000 PRO

`grpo_local_7gpu_train.py` automatically detects each GPU's VRAM and compute capability (GPUs with >=28 GB VRAM use the high-VRAM path). To run on H100, H200, B200, or RTX 6000 PRO:
- Set `gpus:` in `runs/submission/recipe/train.yaml` to the GPU indices available on your host (for example, `gpus: [0]` for 1 GPU or `gpus: [0, 1, 2, 3]` for 4 GPUs).
- On 80 GB+ GPUs (H100/H200/B200/RTX 6000 PRO), you can set `offload_layers_5090: []` to keep all layers in VRAM for faster training.

```bash
export PYTHONPATH="$PWD:$PWD/recall_agent"
r=runs/submission/recipe
python "$r/check_data.py"
python "$r/grpo_local_7gpu_train.py" "$r/train.yaml" --dry-run-cpu
python "$r/grpo_local_7gpu_train.py" "$r/train.yaml" --stop-after-step 56
OPENBLAS_NUM_THREADS=2 python recall_agent/recall_agent/train/fold.py ./Inkling-2-Mini ./training-output/checkpoint-56 ./folded-step56
```

Training consumes the released 1,010 rows directly. Seed 2042 defines the order of 56 groups per epoch. The original run paused at each 28-step epoch boundary and resumed twice over the full 84-step schedule. Stopping at step 56 preserves the planned schedule. Dynamic GPU assignment and floating-point reductions can vary across runs.

## Choose a fixed stopping epoch

The epoch option is a convenience for the submission recipe. It maps epoch 2 to step 56 and epoch 3 to step 84, with the original scheduler and checkpoint boundaries. To save the submitted adapter first and then continue from that checkpoint, use the following in place of the training command above.

```bash
python "$r/grpo_local_7gpu_train.py" "$r/train.yaml" --stop-after-epoch 2
python "$r/grpo_local_7gpu_train.py" "$r/train.yaml" --resume --stop-after-epoch 3
```

Alternatively, run `--stop-after-epoch 3` once from a fresh output directory. Both paths keep `checkpoint-56` and `checkpoint-84`. The submission uses `checkpoint-56`. Keep `num_train_epochs: 3` in the configuration. Add `--dry-run-cpu` to check the selected boundary and the full schedule before training.

## Raw episode conversion

The builder takes captured episode directories containing `result.json` and `tokens.jsonl`. This conversion is only for investigators with the original raw captures. The distributed dataset already contains every segment used by the trainer.

```bash
PYTHONPATH=. python runs/submission/recipe/build_grpo_official_dataset.py \
  --episodes-dir ./episodes --out ./rebuilt \
  --include-unhinted-repairs --include-all-pass
```

The offline recipe uses episode-ID order when selecting successes in mixed groups and tool-call order for all-win groups. The 11 successful answer-format interventions are identified by the source episode IDs. The builder computes advantages with Halo and preserves the captured completion tokens. It does not create fresh rollouts.
