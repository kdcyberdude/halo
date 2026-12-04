#!/bin/bash
# Harness-settings sweep with base Mini on the dev slice (v2 train, seed 900, 3 per template, both conditions).
# One Modal container per setting; results land in runs/modal_hs-<name>_train_s900/.
#   RECALL_AGENT_DIR=<code snapshot> runs/harness_sweep.sh name1 name2 ...
cd "$(dirname "$0")/.."
cfg() {
  case "$1" in
    base) echo '{}' ;;
    late) echo '{"max_context_chars": 80000}' ;;
    late-k4) echo '{"max_context_chars": 80000, "keep_snapshots": 4}' ;;
    early) echo '{"max_context_chars": 20000, "keep_snapshots": 1}' ;;
    digest-text) echo '{"digest_text_chars": 400}' ;;
    diff) echo '{"diff_snapshots": true}' ;;
    get8k) echo '{"max_resp_get": 8000}' ;;
    big-page) echo '{"max_elements": 160, "max_text": 6000, "max_resp_get": 8000}' ;;
    base2) echo '{}' ;;
    combo) echo '{"max_context_chars": 80000, "keep_snapshots": 2, "digest_text_chars": 400, "diff_snapshots": true, "max_resp_get": 8000}' ;;
    *) echo "unknown setting $1" >&2; exit 2 ;;
  esac
}
for n in "$@"; do
  modal run --detach runs/modal_eval.py::main --model thinkingmachines/Inkling-2-Mini --name "hs-$n" --split train \
    --seeds 900 --npt 3 --version 2 --concurrency 16 --episode-timeout 1500 --harness "$(cfg "$n")" \
    > "runs/_hs_$n.log" 2>&1 &
  sleep 40  # Modal limits how fast apps can be created
done
wait
tail -n 3 runs/_hs_*.log
