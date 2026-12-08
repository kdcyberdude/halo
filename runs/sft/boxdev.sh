#!/usr/bin/env bash
# Run expert episodes on the GPU box (48 cores; no GPU is used) instead of the Mac:
#   runs/sft/boxdev.sh NAME TEMPLATE[,TEMPLATE...] [--seed 31000] [--concurrency N] ...
# Copies the local recall_agent tree to /alex/halo/sft/NAME/recall_agent on the box (NAME: your own workspace name, so
# parallel users do not overwrite each other), runs `python -m recall_agent.sft.dev` there (same arguments), and
# copies the output back to runs/sft/dev/NAME/<run id>/ (results.jsonl, <template>.<condition>.txt, server.log,
# eval.log). Prints dev's PASS/FAIL lines with local paths. Exit code = dev's.
set -uo pipefail
name=${1:?usage: boxdev.sh NAME TEMPLATES [dev args]}; shift
here=$(cd "$(dirname "$0")/../.." && pwd)
run=$(date +%m%d-%H%M%S)-$$
box=kd@gpus; root=/alex/halo/sft/$name
ssh_() { ssh -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=30 "$box" "$@" < /dev/null; }
for i in 1 2 3; do ssh_ "mkdir -p $root/out $root/pi-harness" && break; sleep 5; done
rsync -a --delete --exclude .venv --exclude __pycache__ --exclude '*.pyc' --exclude 'runs/' --exclude 'data/' \
  "$here/recall_agent/" "$box:$root/recall_agent/" || { echo "rsync to the box failed"; exit 2; }
rsync -a --exclude node_modules --exclude .pytest_cache "$here/pi-harness/" "$box:$root/pi-harness/" || exit 2
ssh_ "test -e $root/pi-harness/node_modules || ln -s /alex/halo/pi-harness/node_modules $root/pi-harness/node_modules" || exit 2
args=$(printf '%q ' "$@")
ssh_ "cd $root/recall_agent && export PATH=/alex/halo/node/current/bin:\$HOME/.local/bin:\$PATH PI_NODE=/alex/halo/node/current/bin/node \
  PI_HARNESS_DIR=$root/pi-harness BROWSER_RECALL_DIR=/alex/halo/browser-recall HALO_PI_CONTEXT_WINDOW=32768 \
  PYTHONPATH=$root/recall_agent PYTHONUNBUFFERED=1 SFT_TOKENIZER=/alex/gemma_swe_artifacts/models/Inkling-2-Mini \
  UV_CACHE_DIR=/alex/halo/uv-cache && /alex/halo/bench/v3.1/venv/bin/python -m recall_agent.sft.dev $args --out $root/out/$run" 2>&1 \
  | grep -v "Warning\|warnings.warn" | sed "s|$root/out/$run|runs/sft/dev/$name/$run|g"
rc=${PIPESTATUS[0]}
mkdir -p "$here/runs/sft/dev/$name/$run"
rsync -a --exclude keep "$box:$root/out/$run/" "$here/runs/sft/dev/$name/$run/" || echo "copying the output back failed"
exit $rc
