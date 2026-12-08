#!/usr/bin/env bash
# The adapters straight from the TRAINER job (its run directory), independent of the rollout job's exchange: the
# rollout job ends before the trainer does, and the trainer's last adapters would otherwise exist nowhere else.
#   bash runs/train/mac_trainer_policies.sh JOB_FILE DEST [SECONDS]
set -u
job_file=$1 dest=$2 every=${3:-180}
opts=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=30)
mkdir -p "$dest"
while :; do
  if ssh -n "${opts[@]}" "$(cat "$job_file")@ssh.hf.jobs" "cd /root/halo-job/runs/long-1 && tar czf - --exclude tokenizer.json --exclude optimizer.pt policies rounds/*.json 2>/dev/null" | tar xzf - -C "$dest" 2> /dev/null; then
    echo "$(date +%T) trainer policies ok: $(ls "$dest/policies" | grep -c '^v') versions"
  else echo "$(date +%T) trainer policies failed"; fi
  sleep "$every"
done
