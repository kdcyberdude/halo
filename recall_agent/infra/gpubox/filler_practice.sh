#!/usr/bin/env bash
# Filler chunk for an idle GPU: one batch of practice runs with the next unused seed
# (all templates of the split x cold+warm, temperature 1.0, concurrency 4).
#   python3 gq.py filler G 'bash /alex/halo/gpubox/filler_practice.sh'
#   TAG=r2 ...      -> runs/practice/r2_s<seed>; each tag has its own seed counter from 4000, so models cover the same seeds.
#   SPLIT=test ...  -> audit traces of the held-out templates on NON-frozen seeds from 6000 (frozen eval seeds are 1001-1003).
set -uo pipefail
tag=${TAG:-base}; split=${SPLIT:-train}; start=4000
c=/alex/halo/runs/practice/next_seed; [ "$tag" = base ] || c=$c.$tag
if [ "$split" != train ]; then c=$c.$split; tag=${tag}_$split; start=6000; fi
mkdir -p /alex/halo/runs/practice
seed=$(flock "$c.lock" bash -c "s=\$(cat $c 2>/dev/null || echo $start); echo \$((s+1)) > $c; echo \$s")
cd /alex/halo/recall_agent && OPENAI_API_KEY=x ~/.local/bin/uv run python -m recall_agent.eval --base-url "$BASE_URL" \
  --model mini --seed "$seed" --split "$split" --version 2 --n-per-template 1 --condition both --episode-timeout 1500 \
  --temperature 1.0 --concurrency 4 --out "/alex/halo/runs/practice/${tag}_s$seed" || { echo "chunk failed; backing off"; sleep 120; exit 1; }
