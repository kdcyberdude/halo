#!/usr/bin/env bash
# One pass of the exchange between a run directory and its copy in an HF bucket. An option, not the default: it needs
# writable private storage (hf_trainer.py start --bucket; rollouts on one machine, the trainer as an HF Job on another;
# ops/training-recipe.md, "Trainer on Hugging Face Jobs"). Bucket copy: hf://buckets/$HF_BUCKET/runs/<run>.
#   sync_hf.sh                   rollout side. Loop config: extra: {sync_cmd: runs/train/sync_hf.sh, sync_every_s: 60}
#                                  up    config.json, episodes/*.json.gz, then episodes.jsonl
#                                  down  policies/v*/, then policies/manifest.jsonl; tb/trainer, tb/gpu
#   sync_hf.sh trainer           trainer side (hf_job_entry.sh runs it every ~30 s)
#                                  down  config.json, episodes/*.json.gz, then episodes.jsonl
#                                  up    rounds/, policies/v*/, then policies/manifest.jsonl; tb/; logs/
#   sync_hf.sh trainer up|down   that half only
#   sync_hf.sh trainer restore   once, into an empty run directory: rounds/, tb/, the manifest and its newest policy
# RUN_DIR (required)   HF_BUCKET (default kdcyberdude/halo-runs)   HF_RUN (default: the name of RUN_DIR)
# HF_CLI (default hf, or with HF_CLI_VERSION set and uv installed that version through `uv tool run`; any command line
#   that runs the hf CLI)
#
# An index (episodes.jsonl, manifest.jsonl) never reaches a reader before the payloads it names:
#   up    copy the index first (it names only payloads already complete on this disk), upload the payloads, then
#         upload that copy
#   down  fetch the index first (it names only payloads already complete in the bucket), fetch the payloads it names
#         into a staging directory, rename them into place, then rename the index into place
# A pass that is killed anywhere leaves both sides readable, and the next pass finishes the work. Exit code: 0 when
# every half of the pass succeeded.
set -euo pipefail
: "${RUN_DIR:?}"
side=${1:-rollout}; half=${2:-}
remote="hf://buckets/${HF_BUCKET:-kdcyberdude/halo-runs}/runs/${HF_RUN:-$(basename "$RUN_DIR")}"
state="$RUN_DIR/.sync_hf"   # lock, scratch, staging: on the run directory's filesystem, so a rename into place is atomic
if [ -z "${HF_CLI:-}" ] && [ -n "${HF_CLI_VERSION:-}" ] && command -v uv > /dev/null; then
  HF_CLI="uv tool run --quiet --from huggingface_hub==$HF_CLI_VERSION hf"   # in the job: the submitting machine's CLI version
fi
hf() { command ${HF_CLI:-hf} "$@"; }
put() { HF_HUB_DISABLE_PROGRESS_BARS=1 hf buckets cp "$1" "$2" > /dev/null; }  # <file> <bucket path>

complete_lines() {  # <append-only file> <copy>: its complete lines (a line still being written waits for the next pass)
  cp "$1" "$2"
  if [ -n "$(tail -c1 "$2")" ]; then sed '$d' "$2" > "$2.cut"; mv "$2.cut" "$2"; fi
}

column() {  # <jsonl file> <key> [<flag key>]: <key> of every line (of every line whose <flag key> is true)
  python3 -c '
import json, sys
for line in open(sys.argv[1]):
    try:
        row = json.loads(line)
    except ValueError:
        continue
    if len(sys.argv) < 4 or row.get(sys.argv[3]):
        print(row[sys.argv[2]])' "$@"
}

install() {  # <file> <place>: readers see the old file or the new one, never a part
  mkdir -p "$(dirname "$2")"
  cp "$1" "$2.tmp"; mv "$2.tmp" "$2"
}

root_file() {  # <name>: a file of the run's root into $tmp. Until it has been fetched once, "not there yet" is no error
  if HF_HUB_DISABLE_PROGRESS_BARS=1 hf buckets cp "$remote/$1" "$tmp/$1" > /dev/null 2> "$tmp/err"; then return 0; fi
  if [ -e "$RUN_DIR/$1" ]; then cat "$tmp/err" >&2; exit 1; fi
  echo "sync_hf: $1 not fetched (not uploaded yet?): $(tail -1 "$tmp/err")" >&2
  return 1
}

policy_names() {  # <manifest>: the adapter directories it names, as names under policies/
  local paths p
  paths=$(column "$1" path)
  for p in $paths; do
    case "$p" in
      policies/*/* | policies/.* | policies/) echo "sync_hf: unexpected policy path $p in the manifest" >&2; exit 1 ;;
      policies/*) echo "${p#policies/}" ;;
      *) echo "sync_hf: unexpected policy path $p in the manifest" >&2; exit 1 ;;
    esac
  done
}

remote_manifest() {  # the bucket's manifest as $tmp/policies/manifest.jsonl; no file when nothing is published yet
  hf buckets sync "$remote/policies" "$tmp/policies" --include manifest.jsonl --quiet
}

stage_policies() {  # <names...>: those adapter directories of the bucket into $state/incoming, complete or not at all
  local name
  rm -rf "$state/incoming"; mkdir -p "$state/incoming"
  : > "$tmp/filter"
  for name in "$@"; do echo "+ $name/*" >> "$tmp/filter"; done
  echo "- *" >> "$tmp/filter"
  hf buckets sync "$remote/policies" "$state/incoming" --filter-from "$tmp/filter" --quiet
  for name in "$@"; do
    [ -d "$state/incoming/$name" ] || { echo "sync_hf: the manifest names policies/$name, which is not in the bucket" >&2; exit 1; }
  done
}

place_policies() {  # <names...>: staged adapter directories into policies/, then the manifest that names them
  local name
  mkdir -p "$RUN_DIR/policies"
  for name in "$@"; do mv "$state/incoming/$name" "$RUN_DIR/policies/$name"; done
  install "$tmp/policies/manifest.jsonl" "$RUN_DIR/policies/manifest.jsonl"
}

up_rollout() {
  if [ -f "$RUN_DIR/config.json" ]; then put "$RUN_DIR/config.json" "$remote/config.json"; fi
  [ -f "$RUN_DIR/episodes.jsonl" ] || return 0
  complete_lines "$RUN_DIR/episodes.jsonl" "$tmp/episodes.jsonl"
  if [ -d "$RUN_DIR/episodes" ]; then
    hf buckets sync "$RUN_DIR/episodes" "$remote/episodes" --include '*.json.gz' --quiet
  fi
  put "$tmp/episodes.jsonl" "$remote/episodes.jsonl"
}

down_rollout() {
  local names name missing=()
  remote_manifest
  if [ -f "$tmp/policies/manifest.jsonl" ]; then
    names=$(policy_names "$tmp/policies/manifest.jsonl")
    for name in $names; do
      [ -d "$RUN_DIR/policies/$name" ] || missing+=("$name")
    done
    if [ ${#missing[@]} -gt 0 ]; then stage_policies "${missing[@]}"; fi
    place_policies ${missing[@]+"${missing[@]}"}
  fi
  hf buckets sync "$remote/tb" "$RUN_DIR/tb" --include 'trainer/*' --include 'gpu/*' --quiet
}

down_trainer() {
  local eids eid file
  if [ ! -f "$RUN_DIR/config.json" ] && root_file config.json; then  # the trainer reads it once, at its start
    install "$tmp/config.json" "$RUN_DIR/config.json"
  fi
  root_file episodes.jsonl || return 0
  eids=$(column "$tmp/episodes.jsonl" eid payload)
  : > "$tmp/wanted"
  for eid in $eids; do
    [ -f "$RUN_DIR/episodes/$eid.json.gz" ] || echo "$eid.json.gz" >> "$tmp/wanted"
  done
  if [ -s "$tmp/wanted" ]; then
    rm -rf "$state/incoming"; mkdir -p "$state/incoming" "$RUN_DIR/episodes"
    { sed 's/^/+ /' "$tmp/wanted"; echo "- *"; } > "$tmp/filter"
    hf buckets sync "$remote/episodes" "$state/incoming" --filter-from "$tmp/filter" --quiet
    while read -r file; do
      [ -f "$state/incoming/$file" ] || { echo "sync_hf: episodes.jsonl names $file, which is not in the bucket" >&2; exit 1; }
    done < "$tmp/wanted"
    while read -r file; do mv "$state/incoming/$file" "$RUN_DIR/episodes/$file"; done < "$tmp/wanted"
  fi
  install "$tmp/episodes.jsonl" "$RUN_DIR/episodes.jsonl"
}

up_trainer() {
  local names name
  if [ -f "$RUN_DIR/policies/manifest.jsonl" ]; then complete_lines "$RUN_DIR/policies/manifest.jsonl" "$tmp/manifest.jsonl"; fi
  if [ -d "$RUN_DIR/rounds" ]; then hf buckets sync "$RUN_DIR/rounds" "$remote/rounds" --exclude '*.tmp' --quiet; fi
  if [ -f "$tmp/manifest.jsonl" ]; then
    names=$(policy_names "$tmp/manifest.jsonl")
    : > "$tmp/filter"   # only the directories the manifest names: one the trainer is still writing is not uploaded
    for name in $names; do
      [ ! -d "$RUN_DIR/policies/$name" ] || echo "+ $name/*" >> "$tmp/filter"
    done
    echo "- *" >> "$tmp/filter"
    hf buckets sync "$RUN_DIR/policies" "$remote/policies" --filter-from "$tmp/filter" --quiet
    put "$tmp/manifest.jsonl" "$remote/policies/manifest.jsonl"
  fi
  if [ -d "$RUN_DIR/tb" ]; then hf buckets sync "$RUN_DIR/tb" "$remote/tb" --quiet; fi
  if [ -d "$RUN_DIR/logs" ]; then hf buckets sync "$RUN_DIR/logs" "$remote/logs" --quiet; fi
}

restore_trainer() {  # every download is staged, then renamed into place: a failed restore changes nothing; run it again
  local part names newest=""
  for part in rounds tb policies; do
    [ ! -e "$RUN_DIR/$part" ] || { echo "sync_hf: restore is for an empty run directory; $RUN_DIR/$part exists" >&2; exit 1; }
  done
  rm -rf "$state/restore"; mkdir -p "$state/restore"
  hf buckets sync "$remote/rounds" "$state/restore/rounds" --quiet
  hf buckets sync "$remote/tb" "$state/restore/tb" --quiet
  remote_manifest
  if [ -f "$tmp/policies/manifest.jsonl" ]; then
    names=$(policy_names "$tmp/policies/manifest.jsonl")
    newest=$(echo "$names" | sort | tail -1)
    # the trainer resumes from the newest policy (adapter and optimizer state); the older ones stay in the bucket
    if [ -n "$newest" ]; then stage_policies "$newest"; fi
  fi
  for part in rounds tb; do
    [ ! -d "$state/restore/$part" ] || mv "$state/restore/$part" "$RUN_DIR/$part"
  done
  if [ -f "$tmp/policies/manifest.jsonl" ]; then
    place_policies $newest
    echo "sync_hf: restored up to policies/${newest:-none} and $(find "$RUN_DIR/rounds" -name 'round-*.json' 2> /dev/null | wc -l | tr -d ' ') rounds from $remote"
  else
    echo "sync_hf: nothing published under $remote yet: a first start"
  fi
}

halves() {  # each half stops at its first failed command; a failed half does not keep the other from running
  local rc=0 h
  for h in "$@"; do
    set +e
    ( set -e; "$h" )
    [ $? -eq 0 ] || rc=1
    set -e
  done
  return $rc
}

mkdir -p "$state"
if ! mkdir "$state/lock" 2> /dev/null; then  # the loop kills a pass that takes over 600 s, but not the pass's children
  pid=$(cat "$state/lock/pid" 2> /dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null; then echo "sync_hf: pass $pid is still running; skipped" >&2; exit 0; fi
  rm -rf "$state/lock"; mkdir "$state/lock"
fi
echo $$ > "$state/lock/pid"
rm -rf "$state"/tmp.*
tmp=$(mktemp -d "$state/tmp.XXXXXX")
trap 'rm -rf "$tmp" "$state/lock"' EXIT
trap 'exit 143' TERM INT

case "$side:$half" in
  rollout:) halves up_rollout down_rollout ;;
  rollout:up) halves up_rollout ;;
  rollout:down) halves down_rollout ;;
  trainer:) halves down_trainer up_trainer ;;
  trainer:up) halves up_trainer ;;
  trainer:down) halves down_trainer ;;
  trainer:restore) halves restore_trainer ;;
  *) echo "usage: sync_hf.sh [rollout|trainer] [up|down|restore]" >&2; exit 2 ;;
esac
