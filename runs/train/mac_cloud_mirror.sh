#!/usr/bin/env bash
# While the GPU box is off: the Mac copies the small status files and the adapters straight from the cloud rollout job
# (no episode payloads, no optimizer state). Stops by itself once the box mirror (runs/train/mac_mirror.sh) works again.
#   bash runs/train/mac_cloud_mirror.sh JOB_FILE DEST [SECONDS]
set -u
job_file=$1 dest=$2 every=${3:-120}
opts=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=30)
while :; do
  if tail -1 "$(dirname "$dest")/mirror.log" 2> /dev/null | grep -q "mirror ok"; then echo "$(date +%T) box mirror is back: stopping"; exit 0; fi
  if ssh -n "${opts[@]}" "$(cat "$job_file")@ssh.hf.jobs" "cd /root/run && tar czf - --exclude optimizer.pt --exclude tokenizer.json tb episodes.jsonl curriculum.json policies gpu.csv" | tar xzf - -C "$dest"; then
    date +%s > "$dest/.last"; echo "$(date +%T) cloud mirror ok"
  else echo "$(date +%T) cloud mirror failed"; fi
  sleep "$every"
done
