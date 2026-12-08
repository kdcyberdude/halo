#!/usr/bin/env bash
# The trainer process of the async loop. Started (and restarted) by recall_agent.train.run with RUN_DIR, LOOP_CONFIG
# and TRAINER_GPU set; run it by hand the same way. Must run where Halo runs: inside the Halo image, with our
# patched files copied over /workspace (runs/modal_halo.py PATCHED), on the trainer GPU.
#   HALO_ROOT (default /workspace)   REPO (default: two levels above this file)   EXTRA="--key=value ..." (Halo overrides)
#   PROBE=6000,12000,20000,28000 runs/train/trainer.sh    # peak memory per row length, then exit; needs no LOOP_CONFIG
#                                                         # and runs on any TRAINER_GPU
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); REPO=${REPO:-$(cd "$here/../.." && pwd)}; HALO_ROOT=${HALO_ROOT:-/workspace}
: "${RUN_DIR:?}" "${TRAINER_GPU:?}"
[ -n "${PROBE:-}" ] || : "${LOOP_CONFIG:?}"
case "$TRAINER_GPU" in
  b200 | h200 | rtx6000) accum=16 ;;  # rtx6000: one RTX PRO 6000 (96 GB), the HF Jobs trainer
  *) if [ -z "${PROBE:-}" ]; then
       echo "trainer: a $TRAINER_GPU cannot hold one training row at EP1 (ops/training-recipe.md, section 3); use b200, h200 or rtx6000" >&2; exit 2
     fi
     accum=16 ;;  # probe only (h100, ...)
esac
out="$RUN_DIR/halo/$(date +%s)"   # Halo refuses a non-empty output_dir; policies live in $RUN_DIR/policies
mkdir -p "$RUN_DIR/halo"
probe=(); [ -n "${PROBE:-}" ] && probe=(--probe "$PROBE")
cd "$HALO_ROOT"
export RECALL_AGENT="$REPO/recall_agent" PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
[ -n "${LOOP_CONFIG:-}" ] && [ "$(python3 -c "import json,os;print(json.load(open(os.environ['LOOP_CONFIG']))['row_unit'])")" = segment ] && \
  export OFFLINE_GRPO_ASSISTANT_MARKER='<|message_model|>'
exec timeout --signal=TERM "${TRAINER_TIMEOUT:-86400}" python3 "$here/halo_offline_stream.py" "$here/configs/halo-trainer.yaml" \
  --attn_implementation=sdpa --gradient_accumulation_steps=$accum --output_dir="$out" ${EXTRA:-} ${probe[@]+"${probe[@]}"}
