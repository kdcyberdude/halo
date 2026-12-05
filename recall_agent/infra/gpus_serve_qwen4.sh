#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (NVFP4) with SGLang on one RTX 5090 (32 GB, SM120) of the owner's GPU box (ssh kd@gpus),
# for the RecallBench comparison against Inkling 2 Mini (runs/gpus_serve.sh). Prepared 2026-12-05, NOT YET RUN.
# Findings, sources and what is unverified: research/qwen4-5090-serving.md.
#   DOWNLOAD=1 runs/gpus_serve_qwen4.sh GPU     first time only: pull the image, fetch weights into the HF cache, exit
#   runs/gpus_serve_qwen4.sh GPU [CONTAINER]    -> http://gpus:3000<GPU>/v1, served model name "qwen4"
# Knobs (env):
#   SPEC=mtp|none|dflash2   speculative decoding (default mtp: in-checkpoint MTP head, NEXTN 3/1/4).
#                           dflash2 needs a newer image than :qwen4 (cookbook note), set IMAGE=... for it.
#   MEMFRAC=0.93            --mem-fraction-static (default 0.93 with MTP, 0.90 otherwise: the cookbook 5090 recipes)
#   MAXTOK=65536            --max-total-tokens, the full-attention KV pool in tokens (cookbook: 16384 MTP / 32768 none)
#   MRR=8                   --max-running-requests, also the decode CUDA-graph batch (cookbook MTP recipe: 4)
#   CHUNK=2048              --chunked-prefill-size (cookbook: 512 MTP / 2048 none)
#   RADIX=1                 0 adds --disable-radix-cache (the cookbook's MTP recipe; costs all prefix reuse)
#   GDN=flashinfer          linear-attention (Gated DeltaNet) prefill/decode kernels: flashinfer|triton
#   EFFORT=                 server default reasoning_effort (xhigh|high|low|off); empty = model default (high)
#   SERVED=qwen4  IMAGE=...  MODEL=RadixArk/Qwen4-35B-A3B-NVFP4  REV=<HF commit>
# Run on the box (or: ssh kd@gpus 'bash -s' < runs/gpus_serve_qwen4.sh 1). Pick a GPU that is not serving Inkling.
set -euo pipefail
gpu=${1:?gpu index}; name=${2:-halo-qwen4-gpu$gpu}
port=$((30000 + gpu))

# Image: lmsysorg/sglang:qwen4 is the day-0 NVIDIA image the cookbook lists for every NVIDIA target incl. rtx5090
# (docs/src/snippets/configs/Qwen/qwen4.jsx, 2026-12-04). Pinned to the multi-arch digest pushed 2026-12-04 02:08 UTC
# (15.5 GB) so a re-push of the tag cannot change the server under a running comparison.
# The owner's lmsysorg/sglang:inkling-2-mini (2026-11-20) predates Qwen4 support (PR #55182, still open) and cannot load it.
image=${IMAGE:-lmsysorg/sglang:qwen4@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd}

# Weights: the NVFP4 checkpoint is the only precision the cookbook enables on a 32 GB 5090 ("BF16 and FP8 weights do not
# fit"). Routed experts NVFP4 W4A4 (ModelOpt), PLE n-gram table FP8, everything else (attention, GDN, shared experts,
# MTP head, embeddings) BF16. 43.7 GiB on disk, of which ~17-19 GiB is the PLE table that stays in host RAM.
# REV pins the HF commit of 2026-12-03 (RadixArk/Qwen4-35B-A3B-NVFP4).
model=${MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}; rev=${REV:-7d83fac3c8f038eebf69d6373e332853fb5001a7}
hf=/alex/halo/hf   # HF cache on the box (HF_HOME inside the container)
mkdir -p "$hf" /alex/halo/sglang-cache

if [ "${DOWNLOAD:-0}" = 1 ]; then
  # First run only: online (HF_HUB_OFFLINE=0). ~44 GiB of weights (+0.7 GiB DFlash2 draft) and the 15.5 GB image;
  # on 2026-12-05 the box had 1.7 TB free on / (docker) and 3.1 TB on /alex. Uses the image's own huggingface_hub, nothing installed on the host.
  docker pull "$image"
  docker run --rm -v "$hf:/hf" -e HF_HOME=/hf -e HF_HUB_OFFLINE=0 -e HF_HUB_ENABLE_HF_TRANSFER=0 --entrypoint python3 "$image" -c "
from huggingface_hub import snapshot_download as d
print(d('$model', revision='$rev'))
print(d('RadixArk/Qwen4-35B-A3B-Dflash2', revision='cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7'))"
  echo "downloaded into $hf; now run without DOWNLOAD=1"; exit 0
fi

# Speculative decoding. MTP = the checkpoint's own 1-layer MTP head via NEXTN 3 steps / top-k 1 / 4 draft tokens, the
# cookbook's verified 5090 recipe (accept length 3.30, 248.7 tok/s end-to-end at c=1, 8k in / 1k out, 2.25 ms TPOT).
# Do not raise draft tokens above 4: QSA's compress ratio is 4 and draft_tokens > ratio crashes (issue #44099).
# DFlash2 forces a BF16 KV cache (no FP4 KV) and is "not yet in the published qwen4 image" (cookbook), so it is opt-in.
case "${SPEC:-mtp}" in
  mtp)     spec="--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"; mf=0.93;;
  none)    spec=""; mf=0.90;;
  dflash2) spec="--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2
             --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification"; mf=0.90;;
  *) echo "SPEC must be mtp|none|dflash2" >&2; exit 1;;
esac
mrr=${MRR:-8}
radix=""; [ "${RADIX:-1}" = 0 ] && radix="--disable-radix-cache"
effort=""; [ -n "${EFFORT:-}" ] && effort="--default-chat-template-kwargs {\"reasoning_effort\":\"$EFFORT\"}"
gdn=${GDN:-flashinfer}

docker rm -f "$name" >/dev/null 2>&1 || true
# Flag notes (cookbook = docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B, section 2.6 + qwen4.jsx rtx5090 cells):
#  --trust-remote-code            required: the checkpoint ships its own Qwen4Tokenizer (cookbook).
#  --ple-offload-embedding        PLE n-gram table (FP8) in host RAM, ~25 GiB per server; the box has 246 GB (cookbook 5090).
#  --qsa-indexer-dtype fp8_e4m3   FP8 QSA indexer cache + FP8 scoring GEMMs; validated on SM90/SM100/SM120 (cookbook, PR code).
#  --linear-attn-*-backend        FlashInfer GDN kernels, as in every NVIDIA recipe; GDN=triton is the A/B alternative
#                                 (the cookbook's 8k/1k throughput table used Triton backends).
#  --mamba-ssm-dtype bfloat16     GDN recurrent state in BF16 (~31 MiB per request instead of ~61 MiB in fp32) (cookbook).
#  no --attention-backend         the 10 full-attention layers run Qwen Sparse Attention through its own backend; on SM120
#                                 decode uses FlashInfer paged decode ("validated on SM100 and SM120", PR #55182 code).
#                                 fa4 (our Inkling choice) is SM100-only CuTe and is not an option here.
#  no --kv-cache-dtype            on Blackwell (incl. SM120) Qwen4 defaults to an FP4 KV cache (fp4_e4m3_block16, 3.6x
#                                 smaller than BF16; the vLLM recipe says the model was trained for NVFP4 KV). Check the
#                                 log line "Use fp4_e4m3_block16 KV cache by default for Qwen4 on Blackwell".
#  --mem-fraction-static          cookbook 5090 values (0.93 MTP, 0.90 none). Keep >= ~1.3 GB free in nvidia-smi under a
#                                 burst (lesson from ops/audit/sglang-tuning.md: 0.5 GB headroom OOM-crashed Inkling).
#  --max-total-tokens             KV pool cap. FP4 KV costs ~6 KB/token (10 QSA layers x 2 KV heads x 256 dims), so 64k
#                                 tokens is ~0.4 GB: raised from the cookbook's 16384/32768 because 32k context needs it.
#                                 UNVERIFIED on the box; fall back to 32768 if startup OOMs.
#  --max-running-requests / --cuda-graph-max-bs-decode   8 = our client concurrency (cookbook MTP recipe: 4).
#  --chunked-prefill-size 2048    cookbook "none" value (MTP recipe used 512, which is slow for 8-16k agent prompts).
#  --cuda-graph-backend-prefill disabled   both 5090 recipes: prefill CUDA graphs do not fit next to the weights.
#  radix cache on                 multi-turn agent prompts share prefixes (Inkling: 61% hit at c4). The MTP 5090 recipe
#                                 disabled it to fit; with it on, SGLang auto-selects the mamba extra-buffer strategy
#                                 (required for QSA paging + radix). UNVERIFIED with MTP on 32 GB: RADIX=0 is the fallback.
#  --context-length 32768         harness requirement; the model is native 1M.
#  qwen4 parsers                  reasoning -> reasoning_content, native XML tool calls -> tool_calls (cookbook).
docker run -d --name "$name" --gpus "device=$gpu" --ipc=host --ulimit memlock=-1 -p "$port:30000" \
  -v "$hf:/hf" -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -v /alex/halo/sglang-cache:/root/.cache \
  "$image" sglang serve --model-path "$model" --revision "$rev" --served-model-name "${SERVED:-qwen4}" \
  --trust-remote-code --tp 1 \
  --ple-offload-embedding --qsa-indexer-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 \
  --linear-attn-prefill-backend "$gdn" --linear-attn-decode-backend "$gdn" \
  $spec $radix \
  --mem-fraction-static "${MEMFRAC:-$mf}" --max-total-tokens "${MAXTOK:-65536}" \
  --max-running-requests "$mrr" --cuda-graph-max-bs-decode "$mrr" \
  --chunked-prefill-size "${CHUNK:-2048}" --cuda-graph-backend-prefill disabled \
  --context-length 32768 --grammar-backend xgrammar \
  --reasoning-parser qwen4 --tool-call-parser qwen4 $effort \
  --enable-metrics --host 0.0.0.0 --port 30000
echo "started $name ($image, SPEC=${SPEC:-mtp}) on port $port; logs: docker logs -f $name"
