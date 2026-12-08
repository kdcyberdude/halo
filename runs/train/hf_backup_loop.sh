#!/usr/bin/env bash
# Keeps a copy of the rollout job's run directory on this machine (episodes, policies, curriculum, scalars) while the
# job lives: the copy is what a replacement job is restored from (hf_ssh.sh restore) and what TensorBoard reads here.
#   runs/train/hf_backup_loop.sh JOB_ID|FILE DEST [SECONDS]   (default every 300 s; stops after 6 failed passes in a row)
# AFTER='command': run after every pass that worked (e.g. runs/train/box_relay.sh: adapters on to the GPU box).
here=$(cd "$(dirname "$0")" && pwd); job=$1 dest=$2 every=${3:-300} fails=0
while [ "$fails" -lt 6 ]; do
  [ -f "$1" ] && job=$(cat "$1")   # JOB_ID may be a file that holds it (read every pass: the job can be replaced)
  if bash "$here/hf_ssh.sh" backup "$job" /root/run "$dest" 2> "$dest.err"; then fails=0; [ -z "${AFTER:-}" ] || bash -c "$AFTER" >> "$dest.after.log" 2>&1 || echo "$(date '+%H:%M:%S') AFTER failed"; else fails=$((fails + 1)); fi
  echo "$(date '+%H:%M:%S') backup rc_fails=$fails size=$(du -sh "$dest" 2> /dev/null | cut -f1)"
  sleep "$every"
done
echo "$(date '+%H:%M:%S') backup loop stops: 6 failed passes"
