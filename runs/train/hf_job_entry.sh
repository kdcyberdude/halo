#!/usr/bin/env bash
# What runs inside the trainer's HF Job (ops/training-recipe.md, "Trainer on Hugging Face Jobs"). Submitted by
# runs/train/hf_trainer.py, which unpacks the code bundle and starts this file from it. The run directory is on the
# job's local disk.
#   1 our three patched Halo files over $HALO_ROOT (when this is the Halo image)
#   2 restore rounds/, tb/ and the newest policy of an earlier job with this run name: a restarted job resumes
#   3 wait for config.json (the rollout side's exchange delivers it)
#   4 the trainer (trainer.sh, or TRAINER_CMD); the exchange every SYNC_EVERY_S; a state commit every STATE_EVERY_S;
#     GPU telemetry every 5 s to tb/gpu/metrics.jsonl
#   5 on exit (trainer done or failed, job cancelled or timed out): a last exchange and a last state commit
# Set by hf_trainer.py: RUN, TRAINER_GPU, HF_TOKEN (secret); optional PROBE, EXTRA, TRAINER_CMD and
#   STATE_REPO  a PUBLIC model repo: the run's state goes to runs/$RUN/ in it and comes back from it (hf_trainer.py
#               state-push / state-restore). Without it step 2 asks the exchange (`$SYNC_CMD trainer restore`).
#   SYNC_CMD    the exchange of episodes and policies with the rollout side: any command line; it is run as
#               `$SYNC_CMD trainer` (both directions), `$SYNC_CMD trainer up` (a probe; at exit) and
#               `$SYNC_CMD trainer restore`, with RUN_DIR, REPO and RUN in the environment, and must be safe to kill.
#               The bucket variant is `bash "$REPO/runs/train/sync_hf.sh"` (with HF_BUCKET).
# Other knobs: WORK (default $HOME/halo-job), SYNC_EVERY_S (30), STATE_EVERY_S (300), CONFIG_WAIT_S (1800).
set -euo pipefail
: "${RUN:?}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${WORK:-${HOME:-/tmp}/halo-job}
export REPO RUN_DIR="$WORK/runs/$RUN" HF_RUN="$RUN" HALO_ROOT="${HALO_ROOT:-/workspace}" PYTHONUNBUFFERED=1
mkdir -p "$RUN_DIR/.entry"
stop_file="$RUN_DIR/.entry/stop"; rm -f "$stop_file"
if [ -d "$HALO_ROOT" ]; then
  cp -R "$REPO/halo_patch/." "$HALO_ROOT/"
  echo "entry: patched Halo files copied over $HALO_ROOT: $(cd "$REPO/halo_patch" && find . -type f | sort | tr '\n' ' ')"
else
  echo "entry: no Halo at $HALO_ROOT (not the Halo image): patch files not applied"
fi
echo "entry: run $RUN, run directory $RUN_DIR, state repo ${STATE_REPO:-none}, exchange ${SYNC_CMD:-none}"
df -h "$WORK" | tail -1

bounded() { if command -v timeout > /dev/null; then timeout "$@"; else shift; "$@"; fi; }  # <seconds> <command...>
pass() {  # one pass of the exchange, bounded: a hung transfer must not stop the passes after it
  [ -n "${SYNC_CMD:-}" ] || return 0
  bounded 900 bash -c "$SYNC_CMD"' "$@"' sync "$@"
}
state() {  # restore | push
  [ -n "${STATE_REPO:-}" ] || return 0
  if command -v uv > /dev/null; then bounded 3000 uv run --no-project --quiet "$REPO/runs/train/hf_trainer.py" "state-$1"
  else bounded 3000 python3 "$REPO/runs/train/hf_trainer.py" "state-$1"; fi
}
every() {  # <seconds> <command...>: again and again until the stop file, a fixed period from each start
  local period=$1 started; shift
  while [ ! -e "$stop_file" ]; do
    started=$(date +%s)
    "$@" || echo "entry: '$*' failed; the next one retries"
    while [ ! -e "$stop_file" ] && [ $(($(date +%s) - started)) -lt "$period" ]; do sleep 1; done
  done
}

gpu_log() {  # utilization, memory used, power draw per GPU, in the format of tb/trainer/metrics.jsonl (step = unix time)
  local out="$RUN_DIR/tb/gpu/metrics.jsonl" t i util mem power
  mkdir -p "$RUN_DIR/tb/gpu"
  while :; do
    t=$(date +%s)
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits 2> /dev/null |
      while IFS=', ' read -r i util mem power; do
        for pair in "utilization_pct:$util" "memory_used_mib:$mem" "power_w:$power"; do
          case "${pair#*:}" in
            '' | *[!0-9.]*) ;;  # "[N/A]" on a card that does not report it
            *) printf '{"t": %s, "step": %s, "tag": "gpu%s/%s", "value": %s}\n' "$t" "$t" "$i" "${pair%%:*}" "${pair#*:}" ;;
          esac
        done
      done >> "$out" || true
    sleep "${GPU_LOG_EVERY_S:-5}"
  done
}


if [ -n "${PROBE:-}" ]; then
  export LOOP_CONFIG=""
else
  tries=0
  until if [ -n "${STATE_REPO:-}" ]; then state restore; else pass trainer restore; fi; do
    tries=$((tries + 1))
    if [ $tries -ge 3 ]; then
      echo "entry: the restore failed 3 times; not starting (a trainer without its policies would start again at v1)" >&2
      exit 1
    fi
    sleep 10
  done
  waited=$(date +%s)
  until [ -f "$RUN_DIR/config.json" ]; do
    pass trainer down || true
    [ ! -f "$RUN_DIR/config.json" ] || break
    if [ $(($(date +%s) - waited)) -ge "${CONFIG_WAIT_S:-1800}" ]; then
      echo "entry: no $RUN_DIR/config.json after ${CONFIG_WAIT_S:-1800} s: start the rollout side (its exchange delivers it) and submit again" >&2
      exit 1
    fi
    echo "entry: waiting for config.json"
    sleep 15
  done
  export LOOP_CONFIG="$RUN_DIR/config.json"
  if [ -z "${TRAINER_CMD:-}" ]; then  # the round builder takes its row cap and round size from the config's trainer_gpu
    cfg_gpu=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['trainer_gpu'])" "$LOOP_CONFIG")
    if [ "$cfg_gpu" != "${TRAINER_GPU:-}" ]; then
      echo "entry: config.json has trainer_gpu=$cfg_gpu, this job runs on ${TRAINER_GPU:-?}: set trainer_gpu in the loop config to match" >&2
      exit 2
    fi
  fi
fi

mkdir -p "$RUN_DIR/logs"
log="$RUN_DIR/logs/trainer-$(date -u +%Y%m%dT%H%M%SZ).log"   # one file per job start: an earlier job's log is not overwritten
: > "$log"
tail -n +1 -F "$log" 2> /dev/null &   # the job's own log shows what the file gets
tail_pid=$!
gpu_pid=""
if command -v nvidia-smi > /dev/null; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader >> "$log"
  gpu_log &
  gpu_pid=$!
fi
if [ -n "${PROBE:-}" ]; then every "${SYNC_EVERY_S:-30}" pass trainer up & else every "${SYNC_EVERY_S:-30}" pass trainer & fi
sync_pid=$!
every "${STATE_EVERY_S:-300}" state push &
state_pid=$!

trainer_cmd=${TRAINER_CMD:-'bash "$REPO/runs/train/trainer.sh"'}
trainer_pid=""; stopping=""
trap 'stopping=1; kill -TERM "$trainer_pid" 2> /dev/null || true' TERM INT
rc=0
while [ -z "$stopping" ]; do
  bash -c "$trainer_cmd" >> "$log" 2>&1 &
  trainer_pid=$!
  rc=0; wait "$trainer_pid" || rc=$?
  [ $rc -eq 75 ] || break  # 75: ROUNDS_PER_PROCESS rounds are done, a planned restart (halo_offline_stream.py)
done
if [ -n "$stopping" ]; then  # cancelled or timed out: the time left is for the upload, not for a slow shutdown
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$trainer_pid" 2> /dev/null || break; sleep 1; done
  kill -KILL "$trainer_pid" 2> /dev/null || true
  echo "entry: stop signal; trainer stopped" >> "$log"
fi
trap - TERM INT
echo "entry: trainer exit code $rc" >> "$log"

touch "$stop_file"
wait "$sync_pid" "$state_pid" || true
if [ -n "$gpu_pid" ]; then kill "$gpu_pid" 2> /dev/null || true; fi
last=done
pass trainer up || last=failed
state push || last=failed
echo "entry: last exchange and state commit: $last; exit $rc"
sleep 2; kill "$tail_pid" 2> /dev/null || true
exit $rc
