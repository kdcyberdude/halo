#!/usr/bin/env bash
# Runs on the GPU box, detached: one box_eval.sh call every EVERY seconds (default 600). A call is a no-op while the
# newest policy is already evaluated, not complete on the box yet, or another pass is running, so the cadence is one
# pass per newest adapter, back to back (a 15-template pass takes about 40-45 min on one 5090).
#   setsid nohup bash runs/train/box_eval_loop.sh RUN_DIR > /dev/null 2>&1 &      log: RUN_DIR/eval/loop.log
# Stop: touch RUN_DIR/eval/stop (the loop ends after the pass in progress).
here=$(cd "$(dirname "$0")" && pwd); run=${1:?usage: box_eval_loop.sh RUN_DIR}; every=${EVERY:-600}
export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=${UV_CACHE_DIR:-/alex/halo/uv-cache}
mkdir -p "$run/eval"
echo "$(date '+%F %T') eval loop starts (pid $$, every $every s)" >> "$run/eval/loop.log"
while [ ! -e "$run/eval/stop" ]; do
  bash "$here/box_eval.sh" "$run" >> "$run/eval/loop.log" 2>&1 || echo "$(date '+%F %T') box_eval.sh exit $?" >> "$run/eval/loop.log"
  sleep "$every"
done
echo "$(date '+%F %T') eval loop stops (stop file)" >> "$run/eval/loop.log"
