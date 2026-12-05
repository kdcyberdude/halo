#!/usr/bin/env bash
# RecallBench: one command that scores one model (judges' eval command). Docs: infra/RECALLBENCH.md.
#
#   bash recall_agent/infra/run_recallbench.sh --model-path thinkingmachines/Inkling-2-Mini --name base
#   bash recall_agent/infra/run_recallbench.sh --model-path <our folded checkpoint> --name ours
#   bash recall_agent/infra/run_recallbench.sh --dry-run ...       # print every command, run nothing
#
# What it does, in order:
#   1. setup (idempotent, cached under --workdir): uv, Node 22, the eval's Python env and headless Chromium, the pi
#      harness, browser-recall at a pinned commit, and a pinned vLLM nightly wheel in its own venv (the image's own
#      Python env is left untouched), then the model weights;
#   2. starts `vllm serve` on one GPU and waits for /health (skipped when VLLM_SERVER_URL is set);
#   3. runs the frozen test split: every seed x every tier (RECALLBENCH_TIER), cold and warm, on the pi harness;
#   4. writes per-tier and pooled summaries (and the report, if recall_agent.report is present).
# A global deadline (--timeout-min, default 115) bounds the whole command; runs cut by it keep their finished
# episodes and are marked incomplete in run.json.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RA=$(cd "$HERE/.." && pwd)                       # recall_agent project (pyproject.toml, uv.lock)
ROOT=$(cd "$RA/.." && pwd)                       # repo root (pi-harness/ lives here)

# ------------------------------------------------------------------ pins (how each was chosen: RECALLBENCH.md)
# vLLM: the exact build of the vllm/vllm-openai:nightly image that served Inkling-2-Mini with DSpark on SM120 and B200
# on 2026-12-04 (image layers match nightly-9bf3920799299413edbed2e23ad1f216dc5e0e91; its per-commit wheel index).
VLLM_COMMIT=9bf3920799299413edbed2e23ad1f216dc5e0e91
VLLM_VERSION=0.35.0rc1.dev208+g9bf392079
VLLM_INDEX=https://wheels.vllm.ai/$VLLM_COMMIT
TORCH_INDEX=https://download.pytorch.org/whl/cu132   # the image is CUDA 13.2; the wheel's metadata pins torch
VLLM_PYTHON=3.12
UV_PIN=0.11.4
NODE_VERSION=22.21.1                                 # pi needs Node >= 22.19
NODE_SHA256_LINUX_X64=680d3f30b24a7ff24b98db5e96f294c0070f8f9078df658da1bce1b9c9873c88
BROWSER_RECALL_URL=https://github.com/kdcyberdude/browser-recall.git
BROWSER_RECALL_REV=0d24bb2016ff540e73b07a04df03a187d325241a
TEST_TEMPLATES=${TEST_TEMPLATES:-13}                 # held-out test types (tasks/v2.py split); used for the estimate only

# ------------------------------------------------------------------ arguments
MODEL=thinkingmachines/Inkling-2-Mini
NAME=base
CONC=4
DRY=0
SEEDS=1001,1002,1003
TIERS=1,2,3
NPT=2
TEMP=1.0
EP_TIMEOUT=600
TIMEOUT_MIN=115
OUT=""
WORK=${RECALLBENCH_HOME:-$HOME/.cache/recallbench}
GPU_MEM=0.92
SPEC=1
SETUP_ONLY=0
PORT=${PORT:-8000}
EST_EP_S=${EST_EP_S:-25}   # mean episode wall time at the chosen concurrency, for the up-front estimate
EXTRA=()

usage() { sed -n '2,8p' "$0"; cat <<'EOF'
Flags:
  --model-path P      HF repo id or local dir of a release-format checkpoint (default thinkingmachines/Inkling-2-Mini)
  --name N            run label; outputs go to runs/recallbench/N unless --out (default base)
  --concurrency C     episodes in flight (default 4; RTX 5090: 4, H100/H200/B200: 8)
  --dry-run           print every command without running anything
  --seeds S           comma list (default 1001,1002,1003: the frozen eval seeds)
  --tiers T           comma list of difficulty levels (default 1,2,3)
  --n-per-template K  items per test type, seed and tier (default 2)
  --temperature X     sampling temperature (default 1.0)
  --episode-timeout S seconds per episode before it is scored as failed (default 600)
  --timeout-min M     global deadline for the whole command (default 115)
  --out DIR           output dir
  --workdir DIR       cache for venvs, Node, browser-recall (default $RECALLBENCH_HOME or ~/.cache/recallbench)
  --gpu-mem F         vLLM --gpu-memory-utilization (default 0.92)
  --no-spec           no DSpark speculative decoding (by default it is on, with one automatic retry without it)
  --setup-only        install everything and download the model, then exit
  -- ARGS             passed through to `python -m recall_agent.eval` (e.g. -- --limit 1)
Env: VLLM_SERVER_URL=http://host:port/v1 uses that server (no vLLM install or launch); HF_TOKEN for the gated model.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model-path) MODEL=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --concurrency) CONC=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --tiers) TIERS=$2; shift 2 ;;
    --n-per-template) NPT=$2; shift 2 ;;
    --temperature) TEMP=$2; shift 2 ;;
    --episode-timeout) EP_TIMEOUT=$2; shift 2 ;;
    --timeout-min) TIMEOUT_MIN=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --workdir) WORK=$2; shift 2 ;;
    --gpu-mem) GPU_MEM=$2; shift 2 ;;
    --no-spec) SPEC=0; shift ;;
    --setup-only) SETUP_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done
OUT=${OUT:-$ROOT/runs/recallbench/$NAME}
IFS=, read -r -a SEED_LIST <<< "$SEEDS"
IFS=, read -r -a TIER_LIST <<< "$TIERS"
VENV=$WORK/vllm-$VLLM_COMMIT
SERVED=mini

# ------------------------------------------------------------------ helpers
START=$(date +%s)
DEADLINE=$((START + TIMEOUT_MIN * 60))
RESERVE=120   # seconds kept for the report and shutdown
log() { printf '[recallbench %s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
run() { if [ "$DRY" = 1 ]; then show "$@"; else "$@"; fi; }
# indir DIR CMD...: run CMD inside DIR (a subshell), or print it on a dry run.
indir() { local d=$1; shift; if [ "$DRY" = 1 ]; then printf '+ cd %q &&' "$d"; show "$@" | cut -c2-; else (cd "$d" && "$@"); fi; }
left() { echo $((DEADLINE - RESERVE - $(date +%s))); }
# bounded CMD...: run CMD, killed when the global deadline (minus the report reserve) passes; returns 124 then.
bounded() {
  local r; r=$(left)
  if [ "$DRY" = 1 ]; then show timeout -k 30 "<remaining s>" "$@"; return 0; fi
  [ "$r" -gt 0 ] || { log "global deadline reached"; return 124; }
  timeout -k 30 "$r" "$@"
}
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

# ------------------------------------------------------------------ up-front estimate
n_ep=$(( ${#SEED_LIST[@]} * ${#TIER_LIST[@]} * TEST_TEMPLATES * NPT * 2 ))
est() { echo $(( n_ep * $1 / CONC / 60 + 2 * ${#SEED_LIST[@]} * ${#TIER_LIST[@]} + 6 )); }  # + ~2 min per run (task generation, Chromium, tail) + server start
log "plan: model=$MODEL name=$NAME seeds=$SEEDS tiers=$TIERS n/template=$NPT -> $n_ep episodes, concurrency $CONC"
log "estimate (eval only, setup excluded): $(est 12) min at 12 s/episode, $(est "$EST_EP_S") min at $EST_EP_S s, $(est 40) min at 40 s;" \
    "deadline ${TIMEOUT_MIN} min (s/episode = mean wall time per episode at this concurrency; RECALLBENCH.md)"
[ "$(est 40)" -lt "$TIMEOUT_MIN" ] || log "WARNING: the 40 s/episode estimate exceeds the deadline; consider --n-per-template 1 or more --concurrency"
[ "$DRY" = 1 ] && log "dry run: printing commands only"

# ------------------------------------------------------------------ 1. setup
t_setup=$(date +%s)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  log "installing uv $UV_PIN"
  run python3 -m pip install --user "uv==$UV_PIN"
fi

node_ok() { command -v node >/dev/null && node -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||(a==22&&b>=19)?0:1)'; }
if ! node_ok; then
  ndir=$WORK/node-v$NODE_VERSION-linux-x64
  if [ ! -x "$ndir/bin/node" ]; then
    [ "$(uname -sm)" = "Linux x86_64" ] || [ "$DRY" = 1 ] || die "Node >= 22.19 needed (only linux-x64 is fetched automatically)"
    log "fetching Node $NODE_VERSION"
    run mkdir -p "$WORK"
    run curl -fsSL -o "$WORK/node.tar.xz" "https://nodejs.org/dist/v$NODE_VERSION/node-v$NODE_VERSION-linux-x64.tar.xz"
    if [ "$DRY" = 0 ]; then [ "$(sha256 "$WORK/node.tar.xz")" = "$NODE_SHA256_LINUX_X64" ] || die "Node tarball checksum mismatch"; fi
    run tar -xJf "$WORK/node.tar.xz" -C "$WORK"
  fi
  export PATH="$ndir/bin:$PATH"
fi
[ "$DRY" = 1 ] || export PI_NODE=$(command -v node)

log "eval env (uv sync) and headless Chromium"
indir "$RA" uv sync --frozen
pw=(playwright install chromium)
if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then pw=(playwright install --with-deps chromium); fi
indir "$RA" uv run --frozen "${pw[@]}"

export PI_HARNESS_DIR=${PI_HARNESS_DIR:-$ROOT/pi-harness}
if [ ! -d "$PI_HARNESS_DIR/node_modules/@earendil-works/pi-coding-agent" ]; then
  log "pi harness (npm ci)"
  indir "$PI_HARNESS_DIR" npm ci --no-audit --no-fund
fi

if [ -z "${BROWSER_RECALL_DIR:-}" ]; then
  export BROWSER_RECALL_DIR=$WORK/browser-recall-$BROWSER_RECALL_REV
  if [ ! -d "$BROWSER_RECALL_DIR/node_modules" ]; then
    log "browser-recall @ $BROWSER_RECALL_REV"
    run rm -rf "$BROWSER_RECALL_DIR"
    run git clone --quiet --filter=blob:none "$BROWSER_RECALL_URL" "$BROWSER_RECALL_DIR"
    run git -C "$BROWSER_RECALL_DIR" checkout --quiet "$BROWSER_RECALL_REV"
    indir "$BROWSER_RECALL_DIR" npm ci --no-audit --no-fund
  fi
fi

if [ -z "${VLLM_SERVER_URL:-}" ]; then
  if [ "$DRY" = 1 ] || [ "$("$VENV/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null)" != "$VLLM_VERSION" ]; then
    log "vLLM $VLLM_VERSION into $VENV"
    run uv venv --quiet --clear --python "$VLLM_PYTHON" "$VENV"
    run uv pip install --python "$VENV/bin/python" "vllm==$VLLM_VERSION" \
      --extra-index-url "$VLLM_INDEX" --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
    if [ "$DRY" = 0 ]; then
      got=$("$VENV/bin/python" -c 'import vllm; print(vllm.__version__)')
      [ "$got" = "$VLLM_VERSION" ] || die "installed vLLM is $got, expected $VLLM_VERSION"
    fi
  fi
  if [ ! -d "$MODEL" ]; then
    log "model weights: $MODEL (HF_TOKEN needed for the gated release)"
    run "$VENV/bin/python" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])" "$MODEL"
  fi
fi
setup_s=$(( $(date +%s) - t_setup ))
log "setup done in $((setup_s / 60)) min $((setup_s % 60)) s"
if [ "$SETUP_ONLY" = 1 ]; then exit 0; fi

# ------------------------------------------------------------------ 2. server
run mkdir -p "$OUT"
SERVER_PID=""
cleanup() { if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi; }
trap cleanup EXIT
trap 'exit 130' INT TERM

serve_args() {
  local seqs=$(( CONC * 2 > 8 ? CONC * 2 : 8 ))
  SERVE=("$VENV/bin/vllm" serve "$MODEL" --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT"
         --max-model-len 32768 --gpu-memory-utilization "$GPU_MEM" --enable-auto-tool-choice
         --tool-call-parser inkling --reasoning-parser inkling --enable-prefix-caching --max-num-seqs "$seqs")
  if [ "$1" = 1 ]; then
    SERVE+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
  fi
}
# start_server SPEC: 0 when /health answers, 1 when the server exits or does not come up in time.
start_server() {
  serve_args "$1"
  log "starting vLLM (spec=$1); log: $OUT/vllm.log"
  if [ "$DRY" = 1 ]; then show "${SERVE[@]}"; show curl -sf "http://127.0.0.1:$PORT/health"; return 0; fi
  "${SERVE[@]}" >> "$OUT/vllm.log" 2>&1 &
  SERVER_PID=$!
  local limit=$(( $(date +%s) + 1500 ))
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null || [ "$(date +%s)" -gt "$limit" ] || [ "$(left)" -le 0 ]; then
      kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""
      return 1
    fi
    sleep 5
  done
}

if [ -n "${VLLM_SERVER_URL:-}" ]; then
  URL=$VLLM_SERVER_URL; SPEC_USED=external
  SERVED=${SERVED_MODEL_NAME:-$SERVED}
  log "using the server at $URL (model name $SERVED)"
else
  URL=http://127.0.0.1:$PORT/v1; SPEC_USED=$SPEC
  t_srv=$(date +%s)
  if ! start_server "$SPEC"; then
    [ "$SPEC" = 1 ] || die "vLLM did not start; see $OUT/vllm.log"
    log "vLLM with DSpark did not start; retrying without speculative decoding (recorded in run.json)"
    SPEC_USED=0
    start_server 0 || die "vLLM did not start; see $OUT/vllm.log"
  fi
  log "server ready in $(( $(date +%s) - t_srv )) s"
fi

# ------------------------------------------------------------------ 3. eval: seed-major, so a cut leaves whole seeds
t_eval=$(date +%s)
DONE_RUNS=()
CUT=0
for seed in "${SEED_LIST[@]}"; do
  for tier in "${TIER_LIST[@]}"; do
    d=$OUT/s${seed}_t${tier}
    if [ -s "$d/summary.json" ]; then log "skip $d (done)"; DONE_RUNS+=("$d"); continue; fi
    log "seed $seed tier $tier -> $d"
    cmd=(env RECALLBENCH_TIER="$tier" OPENAI_API_KEY=EMPTY uv run --frozen python -m recall_agent.eval
         --base-url "$URL" --model "$SERVED" --harness pi --split test --version 2 --seed "$seed"
         --n-per-template "$NPT" --condition both --temperature "$TEMP" --concurrency "$CONC"
         --episode-timeout "$EP_TIMEOUT" --out "$d" ${EXTRA[@]+"${EXTRA[@]}"})
    rc=0
    if [ "$DRY" = 1 ]; then indir "$RA" timeout -k 30 "<remaining s>" "${cmd[@]}"; else
      mkdir -p "$d"
      (cd "$RA" && bounded "${cmd[@]}") > "$d.log" 2>&1 || rc=$?
      tail -n 12 "$d.log" >&2
    fi
    if [ "$rc" = 0 ]; then DONE_RUNS+=("$d"); else
      log "run $d ended with code $rc"
      if [ "$rc" = 124 ] || [ "$rc" = 137 ] || [ "$(left)" -le 0 ]; then CUT=1; break 2; fi
    fi
  done
done
eval_s=$(( $(date +%s) - t_eval ))

# ------------------------------------------------------------------ 4. summaries and report
log "summaries"
# summ NAME FILES...: mean ± std over seeds of these runs -> NAME.json and NAME.txt
summ() {
  local name=$1; shift
  [ $# -gt 0 ] || return 0
  if [ "$DRY" = 1 ]; then
    indir "$RA" uv run --frozen python -m recall_agent.eval summarize "$@" --out "$OUT/$name.json"
  else
    indir "$RA" uv run --frozen python -m recall_agent.eval summarize "$@" --out "$OUT/$name.json" \
      > "$OUT/$name.txt" 2>&1 || log "summarize failed for $name"
  fi
}
shopt -s nullglob
for tier in "${TIER_LIST[@]}"; do
  if [ "$DRY" = 1 ]; then summ "summary_tier$tier" "$OUT/s<seed>_t$tier/results.jsonl"
  else summ "summary_tier$tier" "$OUT"/s*_t"$tier"/results.jsonl; fi
done
if [ "$DRY" = 1 ]; then summ summary_all "$OUT/s<seed>_t<tier>/results.jsonl"
else summ summary_all "$OUT"/s*_t*/results.jsonl; fi
if [ "$DRY" = 0 ] && [ -s "$OUT/summary_all.txt" ]; then cat "$OUT/summary_all.txt" >&2; fi
if [ "$DRY" = 1 ] || (cd "$RA" && uv run --frozen python -c 'import recall_agent.report' 2>/dev/null); then
  indir "$RA" uv run --frozen python -m recall_agent.report "$OUT" || log "recall_agent.report failed (summaries above still hold)"
fi

if [ "$DRY" = 0 ]; then
  br_rev=$(git -C "$BROWSER_RECALL_DIR" rev-parse HEAD 2>/dev/null || echo unknown)
  vllm_used=$VLLM_VERSION; [ -z "${VLLM_SERVER_URL:-}" ] || vllm_used="external server"
  python3 - "$OUT/run.json" <<EOF
import json, sys
json.dump({"model": "$MODEL", "name": "$NAME", "seeds": "$SEEDS", "tiers": "$TIERS", "n_per_template": $NPT,
           "temperature": $TEMP, "concurrency": $CONC, "episode_timeout_s": $EP_TIMEOUT, "server": "$URL",
           "vllm": "$vllm_used", "vllm_pin_commit": "$VLLM_COMMIT", "dspark": "$SPEC_USED",
           "browser_recall_rev": "$br_rev", "setup_s": $setup_s, "eval_s": $eval_s,
           "total_s": $(( $(date +%s) - START )), "cut_by_deadline": bool($CUT),
           "complete_runs": "${DONE_RUNS[*]+${DONE_RUNS[*]}}".split()}, open(sys.argv[1], "w"), indent=1)
EOF
fi
log "done in $(( ($(date +%s) - START) / 60 )) min (setup $((setup_s / 60)), eval $((eval_s / 60))); outputs in $OUT"
[ "$CUT" = 0 ] || { log "WARNING: the global deadline cut the eval; run.json lists the complete runs"; exit 3; }
