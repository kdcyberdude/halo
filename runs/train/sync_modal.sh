#!/usr/bin/env bash
# Rollout side of the two-machine layout: push this run's config and episodes to the Modal volume the trainer reads,
# pull the policies (and the trainer's dashboard scalars) it wrote. Set in the loop config:
#   extra: {sync_cmd: runs/train/sync_modal.sh, sync_every_s: 60}
# UNVERIFIED (never run): check the `modal volume` flags against the installed CLI first.
set -euo pipefail
: "${RUN_DIR:?}"
vol=${MODAL_VOLUME:-halo-runs}; remote=/async/$(basename "$RUN_DIR"); stamp="$RUN_DIR/.synced"
modal volume put --force "$vol" "$RUN_DIR/config.json" "$remote/config.json"
touch "$RUN_DIR/.syncing"
if [ -f "$stamp" ]; then newer=(-newer "$stamp"); else newer=(); fi
find "$RUN_DIR/episodes" -name '*.json.gz' "${newer[@]}" -print0 | while IFS= read -r -d '' f; do
  modal volume put --force "$vol" "$f" "$remote/episodes/$(basename "$f")"
done
# the index after the payloads it names, so the trainer never reads a line whose payload is missing
[ -f "$RUN_DIR/episodes.jsonl" ] && modal volume put --force "$vol" "$RUN_DIR/episodes.jsonl" "$remote/episodes.jsonl"
mv "$RUN_DIR/.syncing" "$stamp"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
if modal volume get --force "$vol" "$remote/policies" "$tmp/" 2>/dev/null; then
  mkdir -p "$RUN_DIR/policies"
  for d in "$tmp"/policies/v*/; do  # adapter directories first, the manifest that names them last
    [ -d "$d" ] && [ ! -d "$RUN_DIR/policies/$(basename "$d")" ] && cp -r "$d" "$RUN_DIR/policies/"
  done
  [ -f "$tmp/policies/manifest.jsonl" ] && cp "$tmp/policies/manifest.jsonl" "$RUN_DIR/policies/manifest.jsonl.tmp" \
    && mv "$RUN_DIR/policies/manifest.jsonl.tmp" "$RUN_DIR/policies/manifest.jsonl"
fi
modal volume get --force "$vol" "$remote/tb/trainer" "$RUN_DIR/tb/" 2>/dev/null || true
