#!/usr/bin/env bash
# Sync the code the box runs: recall_agent, browser-recall and pi-harness (the harness loads browser-recall's in-page JS and daemon).
# Never deletes box-side node_modules, runs or venvs.
set -euo pipefail
cd "$(dirname "$0")/../.."
rsync -a --exclude .venv --exclude __pycache__ --exclude runs --exclude .pytest_cache recall_agent/ kd@gpus:/alex/halo/recall_agent/
rsync -a --exclude node_modules --exclude .git --exclude '*.db' browser-recall/ kd@gpus:/alex/halo/browser-recall/
# pi harness (eval --harness pi): extension + recall CLI; node_modules are installed on the box with its private Node
# (cd /alex/halo/pi-harness && PATH=/alex/halo/node/current/bin:$PATH npm ci)
rsync -a --exclude node_modules pi-harness/ kd@gpus:/alex/halo/pi-harness/
echo "synced recall_agent + browser-recall + pi-harness to gpus:/alex/halo"
