#!/usr/bin/env bash
# Evaluate the newest policy of a training run on one GPU of the box (ssh kd@gpus), while training goes on.
# One pass per call; call it as often as you like (once an hour from a loop or cron):
#   runs/train/box_eval.sh RUN_DIR
#   while sleep 3600; do runs/train/box_eval.sh /alex/halo/train/run1; done
# A call does nothing when another pass on RUN_DIR is still running, when the newest policy already has
# RUN_DIR/eval/v<N>/, or when the eval GPU is running somebody else's jobs. A policy is never evaluated twice.
# Output: RUN_DIR/eval/v<N>/train/<template>/results.jsonl (the benchmark's rows), RUN_DIR/eval/v<N>/metrics.json,
# one line per policy in RUN_DIR/tb/eval/metrics.jsonl, the log RUN_DIR/eval/box_eval.log.
# Settings (EVAL_GPU=2, DEV_SLICE, TEMPLATES, VERSION, PUBLISH=1 HF_REPO=..., ...): see box_eval.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
run=${1:?usage: box_eval.sh RUN_DIR}
export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=${UV_CACHE_DIR:-/alex/halo/uv-cache}
mkdir -p "$run/eval"
exec 9> "$run/eval/.lock"
if ! flock -n 9; then echo "$(date '+%F %T') another pass on $run is running" | tee -a "$run/eval/box_eval.log"; exit 0; fi
uv run -q "$here/box_eval.py" run "$run" 2>&1 | tee -a "$run/eval/box_eval.log"
