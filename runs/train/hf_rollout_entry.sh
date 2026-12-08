#!/usr/bin/env bash
# The rollout side of the async loop inside ONE container of the SGLang image (lmsysorg/sglang:inkling-2-mini; an HF
# Job with one GPU, no docker inside): environment, model, SGLang + DSpark, the file exchange for the trainer job, GPU
# log, then the actor + gateway (recall_agent.train.run --role actor). The code is already at $REPO (recall_agent,
# pi-harness, browser-recall, runs/train, ops/experiments/pool86*.txt). Every step skips what is already there, so
# running it again resumes (the loop resumes from $RUN_DIR).
#   hf_rollout_entry.sh          everything; ends by exec'ing the actor
#   hf_rollout_entry.sh setup    the environment only (no GPU, no model, no token)
#   hf_rollout_entry.sh serve    exec `sglang serve` on MODEL_PATH and PORT: the loop config's serve_cmd, so the loop
#                                itself starts the server and restarts it on a folded checkpoint (extra.own_server)
# Environment:
#   LOOP_CONFIG  (required) loop config; see runs/train/configs/hf-rollout.yaml
#   RUN_DIR      run directory (default /root/run)
#   HF_TOKEN     for the model download; not passed on to the actor
#   SHARE_KEY    starts the file exchange (recall_agent/train/share.py) on SHARE_PORT (8765); without it: no exchange
#   MODEL_REPO   default thinkingmachines/Inkling-2-Mini, downloaded to the config's base_release (or MODEL_DIR,
#                default /root/models/Inkling-2-Mini); MODEL_REPO= (empty) when the checkpoint is already there
#   DRAFTER_REPO empty = the DSpark drafter inside the base checkpoint (mtp.safetensors), as the box serves it; a repo
#                (intuit/Inkling-2-Mini-dspark) replaces that file with the repo's mtp.safetensors
#   SGLANG_ADMIN_API_KEY  only for reload: sglang_disk
#   MAX_MINUTES  passed to the loop as --max-minutes
#   serve knobs (runs/train/serve_sglang.sh): MAX_RUNNING, MEM_FRACTION (default: the config's inference_gpu profile),
#                HICACHE_GB (64), SWA (0.1), SPEC=0 (no DSpark), EXTRA_SERVE
set -euo pipefail
REPO=${REPO:-/root/halo}
RUN_DIR=${RUN_DIR:-/root/run}
VENV=/opt/halo-venv
NODE=v22.21.1                      # as runs/calib/luna_modal.py
NODE_DIR=/opt/node-$NODE-linux-x64
PW_MCP_DIR=/opt/playwright-mcp     # outside /root: the episode's unprivileged uid (sandbox mode uid-drop) reads it
say() { echo "rollout-entry: $*"; }

if [ "${1:-}" = serve ]; then      # flags and env of runs/train/serve_sglang.sh, without docker
  : "${MODEL_PATH:?}" "${PORT:?}"
  spec="--speculative-algorithm DSPARK --speculative-num-draft-tokens 8"; [ "${SPEC:-1}" = 0 ] && spec=""
  export HF_HUB_OFFLINE=1 SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
    SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 SGLANG_LOGPROB_CHUNK_SIZE=512
  # shellcheck disable=SC2086
  exec /opt/sglang/bin/sglang serve --model-path "$MODEL_PATH" --served-model-name mini --tp 1 --ep 1 \
    --attention-backend fa4 --dtype bfloat16 --page-size 128 $spec \
    --enable-hierarchical-cache --hicache-size "${HICACHE_GB:-64}" --hicache-io-backend direct \
    --chunked-prefill-size 2048 --mem-fraction-static "${MEM_FRACTION:-0.88}" --swa-full-tokens-ratio "${SWA:-0.1}" \
    --context-length 65536 --max-running-requests "${MAX_RUNNING:-48}" --grammar-backend xgrammar \
    --reasoning-parser inkling --tool-call-parser inkling2 --enable-metrics --host 0.0.0.0 --port "$PORT" \
    ${SGLANG_ADMIN_API_KEY:+--admin-api-key "$SGLANG_ADMIN_API_KEY"} ${EXTRA_SERVE:-}
fi

# ---------------------------------------------------------------- 1 environment (steps of runs/calib/luna_modal.py)
t0=$(date +%s)
for d in recall_agent pi-harness browser-recall runs/train; do
  [ -d "$REPO/$d" ] || { echo "rollout-entry: $REPO/$d is missing (copy the code first)" >&2; exit 1; }
done
if ! command -v curl > /dev/null || ! command -v xz > /dev/null || ! command -v gcc > /dev/null; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl xz-utils build-essential ca-certificates
fi
if [ ! -x "$NODE_DIR/bin/node" ]; then
  say "installing node $NODE"
  curl -fsSL "https://nodejs.org/dist/$NODE/node-$NODE-linux-x64.tar.xz" | tar -xJ -C /opt
fi
export PATH="$NODE_DIR/bin:$PATH"
if [ ! -f "$VENV/.synced" ] || [ "$REPO/recall_agent/uv.lock" -nt "$VENV/.synced" ]; then
  say "python environment $VENV (recall_agent/uv.lock)"
  UV_PROJECT_ENVIRONMENT=$VENV uv sync --quiet --frozen --no-dev --no-install-project --python 3.12 --project "$REPO/recall_agent"
  uv pip install --quiet --python "$VENV/bin/python" pyyaml   # loop configs are YAML
  touch "$VENV/.synced"
fi
if [ ! -f "$VENV/.chromium" ]; then
  say "playwright chromium and its system libraries"
  DEBIAN_FRONTEND=noninteractive "$VENV/bin/python" -m playwright install --with-deps chromium > /tmp/playwright-install.log 2>&1 \
    || { tail -20 /tmp/playwright-install.log >&2; exit 1; }
  touch "$VENV/.chromium"
fi
npm_ci() {  # <dir> [npm ci flags]: when node_modules is older than the lock file
  local dir=$1; shift
  if [ ! "$dir/node_modules/.package-lock.json" -nt "$dir/package-lock.json" ]; then
    say "npm ci in $dir"
    (cd "$dir" && npm ci --no-audit --no-fund --loglevel=error "$@")
  fi
}
npm_ci "$REPO/pi-harness"
npm_ci "$REPO/browser-recall" --omit=dev
pw_mcp=$("$VENV/bin/python" -c "import json, sys; print(json.load(open(sys.argv[1]))['dependencies']['@playwright/mcp'])" "$REPO/pi-harness/package.json")
if [ "$(cat "$PW_MCP_DIR/.version" 2> /dev/null)" != "$pw_mcp" ]; then
  say "@playwright/mcp@$pw_mcp in $PW_MCP_DIR"
  mkdir -p "$PW_MCP_DIR" && (cd "$PW_MCP_DIR" && echo '{"private": true}' > package.json \
    && npm install --no-audit --no-fund --loglevel=error --save-exact "@playwright/mcp@$pw_mcp") && chmod -R a+rX "$PW_MCP_DIR"
  echo "$pw_mcp" > "$PW_MCP_DIR/.version"
fi
# what the box's eval sets (ops/box/calib_eval.sh), plus the Playwright MCP directory of luna_modal.py
export PI_NODE="$NODE_DIR/bin/node" PI_HARNESS_DIR="$REPO/pi-harness" BROWSER_RECALL_DIR="$REPO/browser-recall" \
  HALO_PLAYWRIGHT_MCP_DIR="$PW_MCP_DIR/node_modules/@playwright/mcp" HALO_PI_CONTEXT_WINDOW=32768 \
  PYTHONPATH="$REPO/recall_agent" PYTHONUNBUFFERED=1
# pi's bash sandbox (pi-harness/bin/sandbox): Landlock where the kernel has it; else, as root, an unprivileged uid per
# episode, and then Unix permissions must hide the repo and the run directory (as luna_modal.py does on Modal)
sandbox=$("$REPO/pi-harness/bin/sandbox" --probe)
mkdir -p "$RUN_DIR"
if [ "$sandbox" = uid-drop ]; then chmod 700 /root "$REPO" "$RUN_DIR"; fi
say "sandbox mode: $sandbox; environment ready in $(($(date +%s) - t0)) s"
[ "${1:-}" = setup ] && exit 0

# ---------------------------------------------------------------- 2 loop config, model
: "${LOOP_CONFIG:?}"
cd "$REPO"   # the config's pool_file and hints_file are relative to the repo
eval "$("$VENV/bin/python" - "$LOOP_CONFIG" << 'PY'
import shlex, sys
from recall_agent.train.config import load
c = load(sys.argv[1])
for k, v in {"own_server": int(bool(c.extra.get("own_server"))), "serve_cmd": c.serve_cmd, "upstream": c.upstreams[0],
             "n_upstreams": len(c.upstreams), "base_release": c.base_release, "reload": c.reload,
             "cfg_max_running": c.inference["max_running"], "cfg_mem_fraction": c.inference["mem_fraction"],
             "start_timeout": int(c.start_timeout_s), "slot": c.extra.get("sglang_slot", "")}.items():
    print(f"{k}={shlex.quote(str(v))}")
PY
)"
MODEL_DIR=${base_release:-${MODEL_DIR:-/root/models/Inkling-2-Mini}}
MODEL_REPO=${MODEL_REPO-thinkingmachines/Inkling-2-Mini}
if [ -n "$MODEL_REPO" ] && [ ! -f "$MODEL_DIR/.downloaded" ]; then
  say "downloading $MODEL_REPO to $MODEL_DIR"
  hf download "$MODEL_REPO" --local-dir "$MODEL_DIR" > /dev/null
  if [ -n "${DRAFTER_REPO:-}" ]; then
    say "drafter: mtp.safetensors of $DRAFTER_REPO"
    hf download "$DRAFTER_REPO" mtp.safetensors --local-dir "$MODEL_DIR.drafter" > /dev/null
    cp -f "$MODEL_DIR.drafter/mtp.safetensors" "$MODEL_DIR/mtp.safetensors"
  fi
  touch "$MODEL_DIR/.downloaded"
fi
[ -f "$MODEL_DIR/config.json" ] || { echo "rollout-entry: no checkpoint at $MODEL_DIR" >&2; exit 1; }
unset HF_TOKEN

# ---------------------------------------------------------------- 3 file exchange, server, GPU log, actor
if [ -n "${SHARE_KEY:-}" ]; then
  "$VENV/bin/python" -m recall_agent.train.share serve --dir "$RUN_DIR" --port "${SHARE_PORT:-8765}" >> "$RUN_DIR/share.log" 2>&1 &
  say "file exchange on port ${SHARE_PORT:-8765}"
else
  say "SHARE_KEY is not set: no file exchange, the trainer job cannot reach this run directory"
fi
unset SHARE_KEY
if [ "$own_server" = 1 ]; then   # the loop starts the server through serve_cmd, and restarts it on a new checkpoint
  case "$serve_cmd" in
    *hf_rollout_entry.sh\ serve*) say "the loop starts the server ($serve_cmd), reload: $reload" ;;
    *) echo "rollout-entry: extra.own_server needs serve_cmd: bash runs/train/hf_rollout_entry.sh serve (no docker here)" >&2; exit 1 ;;
  esac
else
  if [ "$reload" = restart ] || [ "$n_upstreams" != 1 ]; then
    echo "rollout-entry: one server in this container: one upstream, and reload: restart needs extra.own_server" >&2; exit 1
  fi
  serve_path=$MODEL_DIR
  if [ -n "$slot" ]; then   # reload: sglang_disk refolds this one directory in place, then the server reloads it (seconds)
    [ -f "$slot/config.json" ] || { mkdir -p "$(dirname "$slot")"; cp -al "$MODEL_DIR" "$slot"; }
    serve_path=$slot
  fi
  say "starting sglang on $upstream from $serve_path (reload: $reload)"
  MODEL_PATH=$serve_path PORT=${upstream##*:} MAX_RUNNING=${MAX_RUNNING:-$cfg_max_running} \
    MEM_FRACTION=${MEM_FRACTION:-$cfg_mem_fraction} bash "$0" serve >> "$RUN_DIR/server.log" 2>&1 &
  server=$!
  waited=$(date +%s)
  until curl -sf -m 5 "$upstream/health" > /dev/null; do
    kill -0 $server 2> /dev/null || { tail -30 "$RUN_DIR/server.log" >&2; echo "rollout-entry: sglang exited" >&2; exit 1; }
    [ $(($(date +%s) - waited)) -lt "$start_timeout" ] || { echo "rollout-entry: sglang not healthy after $start_timeout s" >&2; exit 1; }
    sleep 5
  done
  say "sglang healthy after $(($(date +%s) - waited)) s"
fi
if command -v nvidia-smi > /dev/null; then   # one line per second
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 1 >> "$RUN_DIR/gpu.csv" &
fi
say "starting the actor ($(($(date +%s) - t0)) s since the entry started)"
exec "$VENV/bin/python" -m recall_agent.train.run --config "$LOOP_CONFIG" --role actor --run-dir "$RUN_DIR" \
  ${MAX_MINUTES:+--max-minutes "$MAX_MINUTES"}
