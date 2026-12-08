#!/usr/bin/env bash
# One dev-slice eval pass (15 train templates x cold/warm, seed 7400, thinking off, frozen tree v3.1) of ONE adapter
# of long-1 on GPU 2, by hand. About 40-45 min; GPU 2's previous model is put back at the end.
#   VERSION=7 bash /alex/halo/long-1/run/eval/RUN_ONE_PASS.sh          (no VERSION: the newest adapter on the box)
#   nohup: VERSION=7 setsid nohup bash /alex/halo/long-1/run/eval/RUN_ONE_PASS.sh > /dev/null 2>&1 < /dev/null &
# Log: /alex/halo/long-1/run/eval/box_eval.log   Result: eval/v<N>/metrics.json, tb/eval/metrics.jsonl
# A version is evaluated at most once (eval/v<N>/ exists -> nothing happens).
# REFUSES while the rollout actor uses GPU 2 (its config lists port 30002) or the server on 30002 has requests:
# the pass restarts halo-mini-gpu2 on another checkpoint, which would break those episodes. First take
# http://127.0.0.1:30002 out of the box rollout actor's upstreams (restart it on GPUs 0 and 1 only) or stop it, run
# this, then give GPU 2 back. FORCE=1 skips the check (in-flight rollout calls on GPU 2 will fail).
# NOT verified: that after a pass the rollout side's server on GPU 2 comes back with its admin key and slot mount
# (box_serve.py puts back the mount and flags it found; the slot then holds whatever was folded last).
set -euo pipefail
run=/alex/halo/long-1/run; code=/alex/halo/long-1/code
export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=/alex/halo/uv-cache KEEP_ROOT=/alex/halo/long-1/keep EVAL_GPU=2
if [ "${FORCE:-0}" != 1 ]; then
  for pid in $(pgrep -f "[r]ecall_agent.train.run .*--role actor" || true); do
    dir=$(tr '\0' '\n' < /proc/$pid/cmdline | grep -A1 -x -- --run-dir | tail -1)
    if grep -q "30002" "$dir/config.json" 2> /dev/null; then
      echo "RUN_ONE_PASS: refused: rollout actor pid $pid ($dir) has port 30002 (GPU 2) in its upstreams. Take GPU 2 away from it first (see the header)." >&2; exit 3
    fi
  done
  for i in 1 2 3; do
    busy=$(curl -s -m 5 localhost:30002/metrics | awk '/^sglang:num_(running|queue)_reqs/ {s += $NF} END {print s + 0}')
    if [ "$busy" != 0 ]; then
      echo "RUN_ONE_PASS: refused: the server on GPU 2 (port 30002) has $busy requests running or queued. Whoever sends them must stop first." >&2; exit 3
    fi
    sleep 5
  done
fi
exec bash "$code/runs/train/box_eval.sh" "$run"
