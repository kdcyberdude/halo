#!/usr/bin/env bash
# Tier calibration baseline: base Mini, pi harness (pi's default system prompt), cold+warm, one tier for all templates
# of one split, on NON-frozen seeds (7000+; frozen eval seeds are 1001-1003).
#   python3 gq.py add --gpu any base-t2-train-s7000 'TIER=2 SPLIT=train SEED=7000 bash /alex/halo/gpubox/baseline_tiers.sh'
set -uo pipefail
: "${TIER:?}" "${SPLIT:?}" "${SEED:?}"
out=/alex/halo/runs/baseline_tiers/base_t${TIER}_${SPLIT}_s${SEED}
mkdir -p "$(dirname "$out")"
cd /alex/halo/recall_agent && RECALLBENCH_TIER=$TIER OPENAI_API_KEY=x ~/.local/bin/uv run python -m recall_agent.eval \
  --base-url "$BASE_URL" --model mini --harness pi --seed "$SEED" --split "$SPLIT" --version 2 --n-per-template 2 \
  --condition both --episode-timeout 1500 --temperature 1.0 --concurrency 4 --out "$out"
