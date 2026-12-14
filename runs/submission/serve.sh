#!/usr/bin/env bash
# External evaluation server. Pass a local base or folded model directory, then one GPU or a pair.
set -euo pipefail
model_dir=$(realpath "${1:?Usage: bash runs/submission/serve.sh MODEL_DIR GPU_IDS}")
devices=${2:?Pass a GPU index or two comma-separated indices}
if [[ ! -f "$model_dir/model.safetensors.index.json" ]]; then
    echo "Expected the release-format model directory" >&2
    exit 1
fi
extra=()
if [[ "$devices" =~ ^[0-9]+$ ]]; then
    tp=1
    sequences=4
    extra=(--gpu-memory-utilization 0.94)
elif [[ "$devices" =~ ^([0-9]+),([0-9]+)$ && ${BASH_REMATCH[1]} != "${BASH_REMATCH[2]}" ]]; then
    tp=2
    sequences=8
else
    echo "Use one GPU index or two distinct indices" >&2
    exit 1
fi
image=vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d
exec docker run --rm --gpus "\"device=$devices\"" --ipc host \
    -p "${BIND_IP:-127.0.0.1}:${PORT:-8000}:8000" -v "$model_dir:/model:ro" -e HF_HUB_OFFLINE=1 \
    "$image" /model --served-model-name mini --host 0.0.0.0 --port 8000 \
    --tensor-parallel-size "$tp" --max-model-len 65536 --max-num-seqs "$sequences" \
    --max-num-batched-tokens 2048 --kv-cache-dtype auto --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0}' --reasoning-parser inkling \
    --enable-auto-tool-choice --tool-call-parser inkling \
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
    "${extra[@]}"
