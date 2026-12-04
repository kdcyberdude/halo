#!/usr/bin/env bash
# Serve Inkling-2-Mini (or a folded checkpoint) with SGLang + DSpark speculative decoding on one RTX 5090 of the
# owner's GPU box (ssh kd@gpus). Settings copied from the owner's earlier working setup
# (/alex/gemma_swe_artifacts/luna_backend_20261124/*/sources/inkling_rollouts.py), not invented.
#   runs/gpus_serve.sh GPU_INDEX [MODEL_DIR] [NAME]     -> http://gpus:3000<GPU_INDEX>/v1, model name "mini"
#   SPEC=0 runs/gpus_serve.sh ...                        same without DSpark speculative decoding
#   MM=1 runs/gpus_serve.sh ...                          also accept images (--enable-multimodal; vision tower loaded)
#   MEMFRAC=0.78 runs/gpus_serve.sh ...                  another --mem-fraction-static (default 0.81)
# Run on the box (or: ssh kd@gpus 'bash -s' < runs/gpus_serve.sh 0).
# Memory tuning (2026-12-04, ops/audit/sglang-tuning.md): the default --swa-full-tokens-ratio 0.1 left only ~7k
# sliding-window KV tokens, so 1-2 requests ran, the rest queued and cached prefixes were evicted (hit 2-14% at c8-16).
# swa 0.25 + chunked prefill 2048 (smaller prefill CUDA-graph pool, so a bit more mem-fraction-static) gives ~15k SWA /
# ~62k full tokens and ~1.3 GB headroom. Do not go above 0.81: 0.84 (0.5 GB headroom) OOM-crashed under a burst of 16.
# Best client concurrency: ~8 for throughput; see the audit for clean per-episode timing.
set -euo pipefail
gpu=${1:?gpu index}; model=${2:-/alex/gemma_swe_artifacts/models/Inkling-2-Mini}; name=${3:-halo-mini-gpu$gpu}
port=$((30000 + gpu))
spec="--speculative-algorithm DSPARK --speculative-num-draft-tokens 8"; [ "${SPEC:-1}" = 0 ] && spec=""
mm=""; [ "${MM:-0}" = 1 ] && mm="--enable-multimodal"
mkdir -p /alex/halo/sglang-cache
docker rm -f "$name" >/dev/null 2>&1 || true
docker run -d --name "$name" --gpus "device=$gpu" --ipc=host --ulimit memlock=-1 -p "$port:30000" \
  -v "$model:/model:ro" -e HF_HUB_OFFLINE=1 -v /alex/halo/sglang-cache:/root/.cache \
  -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
  -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
  -e SGLANG_LOGPROB_CHUNK_SIZE=512 \
  lmsysorg/sglang:inkling-2-mini sglang serve --model-path /model --served-model-name mini --tp 1 --ep 1 \
  --attention-backend fa4 --dtype bfloat16 --page-size 128 \
  $spec $mm \
  --chunked-prefill-size 2048 --mem-fraction-static ${MEMFRAC:-0.81} --swa-full-tokens-ratio 0.25 \
  --context-length 32768 --max-running-requests 16 --grammar-backend xgrammar \
  --reasoning-parser inkling --tool-call-parser inkling2 --enable-metrics --host 0.0.0.0 --port 30000
echo "started $name on port $port; logs: docker logs -f $name"
