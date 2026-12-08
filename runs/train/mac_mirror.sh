#!/usr/bin/env bash
# The Mac's light view of the run once the GPU box holds the full copy (hf_backup_loop.sh on the box): only what
# hf_status.py, hf_watch.sh and the local TensorBoard read (index, scalars, curriculum, manifest, GPU log); no episode
# payloads, no adapters. A failed pass is retried: the Mac reaches the box over a link that drops now and then.
#   runs/train/mac_mirror.sh BOX_COPY_DIR DEST [SECONDS]     e.g. /alex/halo/long-1/cloudcopy runs/long/long-1/rollout 120
src=$1 dest=$2 every=${3:-120} host=${BOX_HOST:-kd@gpus}
while true; do
  if rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=15" --exclude 'episodes/' --exclude 'policies/v*' --exclude served --exclude policies \
      --exclude server.log "$host:$src/" "$dest/" 2> "$dest.mirror.err"; then
    echo "$(date '+%H:%M:%S') mirror ok"
  else
    echo "$(date '+%H:%M:%S') mirror failed: $(tail -1 "$dest.mirror.err" | cut -c1-120)"
  fi
  sleep "$every"
done
