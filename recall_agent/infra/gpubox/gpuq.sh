#!/usr/bin/env bash
# Tiny per-GPU job queue on the box, so each GPU's server gets the next client job as soon as one ends.
#   gpuq.sh add GPU NAME 'command'   queue a job for that GPU's server (command sees PORT=3000<GPU>, BASE_URL)
#   gpuq.sh run GPU                  worker loop for one GPU (start once per GPU with nohup)
#   gpuq.sh ls                       pending / running / done jobs
# Jobs run oldest first, one at a time per GPU; logs in /alex/halo/queue/gpuN/NAME.log, exit code in NAME.done.
set -uo pipefail
Q=/alex/halo/queue
case "${1:-}" in
  add) g=$2; n=$3; mkdir -p $Q/gpu$g; printf '%s\n' "$4" > "$Q/gpu$g/$(date +%s%N)_$n.job"; echo "queued $n on gpu$g" ;;
  run) g=$2; mkdir -p $Q/gpu$g; export PORT=$((30000 + g)) BASE_URL=http://localhost:$((30000 + g))/v1 UV_CACHE_DIR=/alex/halo/uv-cache
       while true; do
         j=$(ls $Q/gpu$g/*.job 2>/dev/null | head -1)
         if [ -z "$j" ]; then sleep 15; continue; fi
         b=${j%.job}; mv "$j" "$b.running"
         bash "$b.running" > "$b.log" 2>&1; echo $? > "$b.done"; mv "$b.running" "$b.cmd"
       done ;;
  ls) for d in $Q/gpu*; do echo "== $(basename $d)"; ls -1t $d | grep -E '\.(job|running|done)$' | head -12; done ;;
  *) echo "usage: gpuq.sh add|run|ls" >&2; exit 2 ;;
esac
