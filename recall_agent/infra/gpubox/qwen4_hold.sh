#!/usr/bin/env bash
# gq job that takes GPU 0 from Inkling and serves Qwen4 there until /alex/halo/q/qwen4.hold is removed,
# then restores Inkling (halo-mini-gpu0). Holding the worker keeps fillers off the GPU meanwhile.
#   python3 gq.py add --prio 10 --gpu 0 qwen4-hold 'bash /alex/halo/gpubox/qwen4_hold.sh'
set -uo pipefail
hold=/alex/halo/q/qwen4.hold; touch "$hold"
docker stop halo-mini-gpu0
trap 'docker rm -f halo-qwen4-gpu0; docker start halo-mini-gpu0' EXIT
bash /alex/halo/runs/gpus_serve_qwen4.sh 0
while [ -e "$hold" ]; do
  docker inspect -f '{{.State.Running}}' halo-qwen4-gpu0 2>/dev/null | grep -q true || echo "$(date -u +%T) qwen4 container not running"
  sleep 60
done
