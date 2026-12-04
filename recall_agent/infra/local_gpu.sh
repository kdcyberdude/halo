#!/usr/bin/env bash
# Serve Inkling-2-Mini (or a folded checkpoint) on one local GPU and run RecallBench against it. Untested on an
# RTX 5090 (32 GB; the weights take ~20 GB, so the KV cache is small: keep concurrency low).
#
#   runs/local_gpu.sh serve [GPU_INDEX] [MODEL]        # vLLM on port 8000+GPU_INDEX (docker, nvidia runtime)
#   runs/local_gpu.sh probe [GPU_INDEX]                # one request + tokens/s
#   runs/local_gpu.sh eval  [GPU_INDEX] NAME [eval args...]      e.g. eval 0 base --split train --seed 900 --version 2
#   runs/local_gpu.sh rollouts [GPU_INDEX] TAG SEEDS [collect args...]   e.g. rollouts 1 v2-r2 310-329 --condition warm
#
# Needs: docker with the nvidia runtime, HF_TOKEN in the environment (gated model), uv, and
# `uv run playwright install chromium` once in recall_agent/.
set -euo pipefail
cmd=${1:?serve|probe|eval|rollouts}; gpu=${2:-0}
port=$((8000 + gpu))
here=$(cd "$(dirname "$0")/.." && pwd)
case "$cmd" in
  serve)
    model=${3:-thinkingmachines/Inkling-2-Mini}
    docker run -d --name "mini-gpu$gpu" --gpus "device=$gpu" --ipc=host -p "$port:8000" \
      -e HF_TOKEN -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" -v "$here/runs:/runs" \
      vllm/vllm-openai:inkling-2-mini "$model" --served-model-name mini --max-model-len 32768 \
      --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
      --enable-prefix-caching --max-num-seqs 8
    echo "waiting for http://127.0.0.1:$port/health (docker logs -f mini-gpu$gpu)"
    until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do sleep 5; done; echo ready ;;
  probe)
    t=$(date +%s.%N)
    out=$(curl -s "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"mini","messages":[{"role":"user","content":"Write a 300-word story."}],"max_tokens":400}')
    python3 -c "import json,sys,time; u=json.loads(sys.argv[1])['usage']; print(u, round(u['completion_tokens']/(time.time()-float(sys.argv[2]))), 'tok/s')" "$out" "$t" ;;
  eval)
    name=${3:?name}; shift 3
    cd "$here/recall_agent" && OPENAI_API_KEY=x uv run python -m recall_agent.eval --base-url "http://127.0.0.1:$port/v1" \
      --model mini --concurrency 4 --episode-timeout 1500 --out "../runs/local_${name}_gpu$gpu" "$@" ;;
  rollouts)
    tag=${3:?tag}; seeds=${4:?seeds}; shift 4
    cd "$here/recall_agent" && LOCAL_BASE_URL="http://127.0.0.1:$port/v1" LOCAL_API_KEY=x uv run python -m recall_agent.datagen.collect \
      --teacher mini --provider local --seeds "$seeds" --samples 4 --temperature 0.8 --version 2 --concurrency 4 \
      --budget 1e9 --episode-timeout 1500 --tag "$tag-gpu$gpu" "$@" ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
