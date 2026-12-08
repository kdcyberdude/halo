#!/usr/bin/env bash
# The inference server of the async loop: SGLang + DSpark with the flags the eval is served with
# (runs/gpus_serve.sh), scaled to the inference GPU by the loop (MAX_RUNNING, MEM_FRACTION from
# recall_agent/train/config.py GPUS). Started by the loop (config extra.own_server) with MODEL_PATH and PORT set;
# SGLANG_ADMIN_API_KEY (from .env, never printed) enables /update_weights_from_disk for reload: sglang_disk.
#   GPU=1 (docker --gpus device index)   IMAGE=lmsysorg/sglang:inkling-2-mini   SPEC=0 (no DSpark)
set -euo pipefail
: "${MODEL_PATH:?}" "${PORT:?}"
spec="--speculative-algorithm DSPARK --speculative-num-draft-tokens 8"; [ "${SPEC:-1}" = 0 ] && spec=""
served=$(dirname "$MODEL_PATH")   # the folded copies sit beside each other; mount their parent so a reload finds both
name=${NAME:-halo-async-serve}
docker rm -f "$name" >/dev/null 2>&1 || true
exec docker run --rm --name "$name" --gpus "device=${GPU:-1}" --ipc=host --ulimit memlock=-1 -p "$PORT:30000" \
  -v "$served:$served" -e HF_HUB_OFFLINE=1 -e SGLANG_ADMIN_API_KEY \
  -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
  -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
  -e SGLANG_LOGPROB_CHUNK_SIZE=512 \
  "${IMAGE:-lmsysorg/sglang:inkling-2-mini}" bash -c "exec sglang serve --model-path '$MODEL_PATH' --served-model-name mini --tp 1 --ep 1 \
  --attention-backend fa4 --dtype bfloat16 --page-size 128 $spec \
  --enable-hierarchical-cache --hicache-size ${HICACHE_GB:-64} --hicache-io-backend direct \
  --chunked-prefill-size 2048 --mem-fraction-static ${MEM_FRACTION:-0.88} --swa-full-tokens-ratio ${SWA:-0.1} \
  --context-length 65536 --max-running-requests ${MAX_RUNNING:-48} --grammar-backend xgrammar \
  --reasoning-parser inkling --tool-call-parser inkling2 --enable-metrics --host 0.0.0.0 --port 30000 \
  \${SGLANG_ADMIN_API_KEY:+--admin-api-key \$SGLANG_ADMIN_API_KEY} ${EXTRA_SERVE:-}"
