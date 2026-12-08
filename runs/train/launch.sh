#!/usr/bin/env bash
# One command for the async loop (ops/training-recipe.md).
#   runs/train/launch.sh --dry-run                    CPU only: fake server, fake episodes, fake trainer; ~10 s
#   runs/train/launch.sh [runs/train/configs/loop.yaml] [--max-minutes 600] [--role actor]
# Rerun the same command after a crash: it resumes from the run directory. Dashboards:
#   tensorboard --logdir <run_dir>/tb        (or read <run_dir>/tb/*/metrics.jsonl)
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo/recall_agent"
if [ "${1:-}" = "--dry-run" ]; then
  shift
  exec uv run --no-sync python -m recall_agent.train.run --dry-run --run-dir "$repo/runs/train/dry-run" "$@"
fi
cfg=${1:-$repo/runs/train/configs/loop.yaml}; [ $# -gt 0 ] && shift
set -a; [ -f "$repo/.env" ] && . "$repo/.env"; set +a   # SGLANG_ADMIN_API_KEY etc.; never echoed
cd "$repo"
exec env PYTHONPATH="$repo/recall_agent" uv run --no-sync --project "$repo/recall_agent" python -m recall_agent.train.run --config "$cfg" "$@"
