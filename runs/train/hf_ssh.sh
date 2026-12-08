#!/usr/bin/env bash
# Private copy channel to a Hugging Face job started with --ssh (the owner's SSH key is registered on HF): our code
# does not fit a job request (limit about 100 KB) and HF private storage is full. Measured Dec 7: push 5 s, 20 MB back in 9 s.
#   runs/train/hf_ssh.sh push JOB_ID            the rollout job's code -> /root/halo, then /root/halo/.ready
#   runs/train/hf_ssh.sh pull JOB_ID DIR DEST   remote DIR (e.g. /root/run) -> DEST/ on this machine
#   runs/train/hf_ssh.sh sh JOB_ID 'command'    one command in the job
#   runs/train/hf_ssh.sh backup JOB_ID DIR DEST   incremental copy of the run directory (episodes, policies, curriculum)
#   runs/train/hf_ssh.sh restore JOB_ID SRC DIR   the reverse, into a fresh job (then push the code)
# The job's own command waits for the code: until [ -f /root/halo/.ready ]; do sleep 5; done; bash runs/train/hf_rollout_entry.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$here/../.." && pwd)
cmd=$1 host=$2@ssh.hf.jobs
opts=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=30)
[ -z "${HF_SSH_KEY:-}" ] || opts+=(-i "$HF_SSH_KEY" -o IdentitiesOnly=yes)   # the GPU box: its own key for HF jobs
case "$cmd" in
  push)
    cd "$REPO"
    COPYFILE_DISABLE=1 tar czf - --no-xattrs --exclude node_modules --exclude .git --exclude .venv --exclude __pycache__ \
      --exclude 'recall_agent/runs' --exclude 'runs/train/run' --exclude '*.pyc' \
      recall_agent pi-harness browser-recall runs/train ops/experiments/pool86.txt ops/experiments/pool86_test.txt |
      ssh "${opts[@]}" "$host" 'mkdir -p /root/halo && tar xzf - -C /root/halo 2>/dev/null && touch /root/halo/.ready && du -sh /root/halo' ;;
  pull)
    mkdir -p "$4"
    ssh -n "${opts[@]}" "$host" "tar czf - -C '$3' --exclude served --exclude models ." | tar xzf - -C "$4" ;;
  backup)  # hf_ssh.sh backup JOB DIR DEST: only what changed since the last backup (DEST/.last), every call
    mkdir -p "$4"; last=$(cat "$4/.last" 2> /dev/null || echo 0); now=$(($(date +%s) - 60))
    ssh -n "${opts[@]}" "$host" "cd '$3' && find . -type f -newermt @$last -not -path './served/*' -not -name gpu.csv -not -name server.log -print0 | tar czf - --null -T - " | tar xzf - -C "$4" && echo "$now" > "$4/.last"
    ssh -n "${opts[@]}" "$host" "cat '$3/gpu.csv'" > "$4/gpu.csv" 2> /dev/null || true ;;
  restore)  # hf_ssh.sh restore JOB SRC DIR: put a backed-up run directory back into a new job before the code is pushed
    COPYFILE_DISABLE=1 tar czf - --no-xattrs -C "$3" --exclude .last --exclude gpu.csv . | ssh "${opts[@]}" "$host" "mkdir -p '$4' && tar xzf - -C '$4' && du -sh '$4'" ;;
  sh) ssh -n "${opts[@]}" "$host" "$3" ;;
  *) echo "usage: hf_ssh.sh push JOB | pull JOB DIR DEST | sh JOB 'command'" >&2; exit 2 ;;
esac
