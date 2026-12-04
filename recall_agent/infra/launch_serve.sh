#!/bin/bash
# Serve a model on one RTX PRO 6000 with upstream vLLM (Mini support), port exposed through HF Jobs.
# usage: runs/launch_serve.sh MODEL_ID NAME [TIMEOUT]
set -e; unset HF_HUB_ENABLE_HF_TRANSFER
~/.local/bin/hf jobs run --detach --flavor rtx-pro-6000 --timeout "${3:-90m}" --label name="$2" --expose 8000 \
  --secrets HF_TOKEN -e HF_HOME=/tmp/hf \
  -- vllm/vllm-openai:inkling-2-mini bash -lc "vllm serve $1 --served-model-name mini --host 0.0.0.0 --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.92 --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling --enable-prefix-caching --max-num-seqs 64"
