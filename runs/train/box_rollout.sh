#!/usr/bin/env bash
# The box's own rollout loop for a cloud run (runs/train/configs/box-rollout.yaml). Runs ON the box.
#   box_rollout.sh start | stop | status        L=/alex/halo/long-1 (run directory $L/boxrun-task)
# start is safe to repeat and resumes from the run directory (after a reboot: start the two servers first, see
# $L/setup_servers.sh, then this). stop lets nothing finish: episodes in flight are lost, finished ones are on disk.
set -euo pipefail
L=${L:-/alex/halo/long-1}; B=${RUN_DIR:-$L/boxrun-task}; D=${BENCH_DIR:-/alex/halo/bench/v3.1}
PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
alive() { [ -f "$B/$1.pid" ] && kill -0 "$(cat "$B/$1.pid")" 2> /dev/null; }
case "${1:-status}" in
  start)
    if alive actor; then echo "actor already running (pid $(cat $B/actor.pid))"; exit 0; fi
    for p in $(grep '^upstream:' "$PROJECT/runs/train/configs/box-rollout.yaml" | grep -o '127.0.0.1:[0-9]*' | cut -d: -f2); do
      curl -sf -m 5 localhost:$p/health > /dev/null || { echo "no server on port $p" >&2; exit 1; }
    done
    mkdir -p "$B"
    export PATH=/alex/halo/node/current/bin:$HOME/.local/bin:$PATH PI_NODE=/alex/halo/node/current/bin/node \
      PI_HARNESS_DIR=${PI_HARNESS_DIR:-$PROJECT/pi-harness} BROWSER_RECALL_DIR=/alex/halo/browser-recall HALO_PI_CONTEXT_WINDOW=32768 \
      PYTHONPATH=$PROJECT/recall_agent PYTHONUNBUFFERED=1 SGLANG_ADMIN_API_KEY="$(cat $L/.admin_key)" \
      GATEWAY_DRAIN_FILE=$B/DRAIN   # lines `<port> [off]`: runs/box/gpu2.sh takes a server out of the pool with it
    cd "$PROJECT"
    alive gpu || setsid nohup bash -c "echo \$\$ > $B/gpu.pid; exec nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 5" >> "$B/gpu.csv" 2> /dev/null < /dev/null &
    setsid nohup bash -c "echo \$\$ > $B/actor.pid; exec $D/venv/bin/python -m recall_agent.train.run --config runs/train/configs/box-rollout.yaml --role actor --run-dir $B" >> "$B/actor.log" 2>&1 < /dev/null &
    sleep 3; alive actor && echo "actor started (pid $(cat $B/actor.pid)); log $B/actor.log" ;;
  stop)
    for n in actor gpu; do if alive $n; then kill -TERM "$(cat $B/$n.pid)"; echo "stopped $n"; fi; done ;;
  status)
    alive actor && echo "actor running (pid $(cat $B/actor.pid))" || echo "actor NOT running"
    [ -f "$B/episodes.jsonl" ] && echo "episodes: $(wc -l < $B/episodes.jsonl)"
    tail -n 3 "$B/actor.log" 2> /dev/null | cut -c1-240 ;;
esac
