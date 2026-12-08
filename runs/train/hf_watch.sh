#!/usr/bin/env bash
# One line per problem of a two-job run (for a Monitor); quiet when all is well. A line repeats at most every 10 min.
#   runs/train/hf_watch.sh RUN_DIR_COPY ROLLOUT_JOB TRAINER_JOB
here=$(cd "$(dirname "$0")" && pwd); copy=$1; shift; prev=""; t_prev=0
while true; do
  out=$(python3 "$here/hf_status.py" "$copy" --alerts 2>&1 | cut -c1-200)
  ps=$(hf jobs ps 2> /dev/null) && for j in "$@"; do
    echo "$ps" | grep -q "^$j" || out="$out"$'\n'"ALERT job $j is not running (hf jobs ps)"
  done
  out=$(echo "$out" | grep . | sort -u)
  now=$(date +%s)
  if [ -n "$out" ] && { [ "$out" != "$prev" ] || [ $((now - t_prev)) -ge 600 ]; }; then echo "$out"; prev=$out; t_prev=$now; fi
  [ -z "$out" ] && prev=""
  sleep 120
done
