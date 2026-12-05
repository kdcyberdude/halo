# Qwen4-35B-A3B on one RTX 5090 with SGLang (desk research, 2026-12-05)

Purpose: serve Qwen4-35B-A3B on one RTX 5090 (32 GB, SM120) of the owner's box. It will be compared against Inkling 2 Mini
on RecallBench through the pi harness. Nothing here has been run yet.
Server script: `runs/gpus_serve_qwen4.sh`, which follows the style of `runs/gpus_serve.sh`.
Tags: **[src]** comes from a source, **[calc]** is my own arithmetic, **[UNVERIFIED]** must be tested on the box.

## Model facts (HF card, 2026-12-03; SGLang cookbook, 2026-12-04)

- The model has 35B total parameters, 3B active, plus a 20B n-gram embedding ("PLE") and a 2B MTP head. That makes 57B parameters stored [src].
  It has 40 layers: 10 x (3 Gated DeltaNet linear-attention layers + 1 Qwen Sparse Attention (QSA) layer), each followed by MoE.
  The MoE has 256 experts, 8 routed + 1 shared, with expert intermediate size 512. Hidden size is 2048.
  QSA has 16 Q heads and 2 KV heads with head dim 256, plus an FP8 indexer. Native context is 1M. The card also lists a vision encoder.
- The model thinks by default (`reasoning_effort=high`). `preserve_thinking` is on, so earlier turns' reasoning is re-sent in the prompt when the client returns it [src].
- It needs `--trust-remote-code` (it ships its own Qwen4Tokenizer), `--reasoning-parser qwen4` and `--tool-call-parser qwen4`.
  The qwen3 parsers do not work: `</think>` is a special token, and tool calls use a native XML format [src cookbook].

## 1. Fit and quantization: use NVFP4 (`RadixArk/Qwen4-35B-A3B-NVFP4`)

| precision | checkpoint | on-GPU weights | fits 32 GB? |
|---|---|---|---|
| BF16 | Qwen/Qwen4-35B-A3B, 106 GiB | 72.7 GB GPU + 41 GB host for PLE (vLLM recipe) | no |
| FP8 | Qwen/Qwen4-35B-A3B-FP8, 56 GiB | 39.7 GB GPU + 20.5 GB host for PLE (vLLM recipe) | **no**, not even before KV |
| NVFP4 | RadixArk/Qwen4-35B-A3B-NVFP4, 43.7 GiB, HF commit 7d83fac (2026-12-03) | ~21 GiB without MTP, ~25 GiB with MTP; PLE (~17-19 GiB FP8) in host RAM [calc from the HF safetensors dtype counts] | **yes**, the only one the cookbook enables on a 5090 |
| AWQ/GPTQ/W4A16 int4 | ~15 community repos, all dated 2026-12-04, none official | similar to NVFP4 | probably, but no SGLang validation |

Why NVFP4:
- The SGLang cookbook (section 2.6, "NVFP4 on RTX 5090") says: "BF16 and FP8 weights do not fit in 32 GB VRAM and are disabled."
  Its 5090 None, MTP and DFlash2 cells are all marked `verified: true` in `qwen4.jsx` [src].
- Quantization scheme: routed experts NVFP4 W4A4 (ModelOpt, group size 16). The PLE is FP8. Attention, GDN, shared experts, routers, embeddings, lm_head and all MTP tensors stay BF16.
  Quality on GB300: GSM8K 98.5% vs 99.0% for BF16, and AIME25 88.33%, the same as BF16 [src NVFP4 card].
- On SM12x, SGLang automatically runs NVFP4 experts through **Marlin** (FP4 weights, BF16 activations). The cookbook calls this the fastest single-request path.
  `--moe-runner-backend flashinfer_cutlass` (true W4A4) helps only long-prompt TTFT (about 9-10% at 8K input) and NEXTN at c=32 [src cookbook 2.5].
  On SM120 an int4 AWQ/GPTQ build would therefore run essentially the same W4A16 Marlin path. It brings no speed gain, only loader risk:
  the PLE/n-gram handling is new, and issue #49493 is an open bug where BF16 PLE shards are cast to FP8 with a unit scale in a community NVFP4.
- GGUF is not a path for SGLang. The NVFP4 route needs no GGUF.

## 2. Speculative decoding

- **MTP (in-checkpoint head):** `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` [src].
  It is verified on a 5090 with NVFP4. Result at 8k in / 1k out, c=1: **248.7 tok/s end-to-end, accept length 3.30, 2.25 ms TPOT (~440 tok/s decode), TTFT 1.38 s**, peak VRAM 27.7-28.8 GiB [src cookbook 2.6/2.7].
  The cookbook warns that its synthetic prompts were repetitive, which inflates acceptance.
  - Do not raise draft tokens above 4. QSA's compress ratio is 4, and `draft_tokens > ratio` crashes late in init (open issue #44099).
  - Expected gain: the cookbook gives no no-spec 5090 number. My estimate is 1.5-2x decode at c=1 for agent text (acceptance ~2.5-3), shrinking toward 1.2-1.4x at c=8 [UNVERIFIED].
- **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.74 GiB draft) is verified on a 5090 (~29.6 GiB VRAM). On an RTX PRO 6000 it gives 320 tok/s at c=1 and 1168 tok/s at c=8 [src].
  But the cookbook says it "needs the Qwen4 DFlash hidden-state capture change, which is not yet in the published qwen4 image". It also forces a BF16 KV cache.
  It is opt-in (`SPEC=dflash2 IMAGE=<newer>`) for later.
- The RTX PRO 6000 Blackwell uses the same GB202 die and has the same 1.8 TB/s bandwidth as the 5090. Its throughput numbers are therefore a fair proxy, except for capacity [calc].

## 3. Memory, KV, concurrency, backends

Per-token full-attention KV [calc]: 10 QSA layers x 2 (K, V) x 2 heads x 256 dims = 10,240 values.
- **FP4 KV** (`fp4_e4m3_block16`, the default for Qwen4 on Blackwell, including SM120, per the PR #55182 override `is_blackwell` = SM10x/11x/12x): ~5.8 KB/token.
  Add ~0.3 KB/token for the FP8 indexer (compress ratio 4). **32k tokens is about 0.2 GB, and 128k about 0.8 GB.** The vLLM recipe says the model was trained for NVFP4 KV.
- BF16 KV (what DFlash2 forces): 20 KB/token, so 32k is about 0.66 GB.
- GDN state per running request: 30 layers x 32 heads x 128 x 128 x 2 B ≈ 30 MiB, plus ~1.4 MiB conv state, with `--mamba-ssm-dtype bfloat16`.
  MTP verify keeps per-draft-token states, ~4x more per request. Radix-cached prefixes each need their own GDN checkpoint (~31 MiB).
  So **GDN state, not KV, is what limits concurrency and prefix caching on this card** [calc].
- Budget: the 5090 has 31.8 GiB. Weights are ~21 GiB (none) or ~25 GiB (MTP), plus the CUDA context and activations.
  At 0.93 that leaves ~3-4 GiB of pool under MTP, enough for 8 running requests (8 x ~130 MiB) plus 64k FP4 KV tokens plus ~40-60 prefix checkpoints [calc, UNVERIFIED].
- The cookbook's 5090 caps are conservative and too small for us:
  - MTP: `--max-total-tokens 16384 --max-running-requests 4 --disable-radix-cache --chunked-prefill-size 512 --cuda-graph-max-bs-decode 4`. 16k total tokens cannot hold one 32k request.
  - None: `--max-total-tokens 32768 --max-running-requests 16 --chunked-prefill-size 2048`.
  The script uses **MAXTOK 65536, MRR 8 (with decode CUDA-graph batch 8), chunk 2048, radix on**. These are knobs to sweep [UNVERIFIED].
- Attention backend: do not pass `--attention-backend`.
  - The QSA layers have their own backend. On SM120 the decode path is FlashInfer paged decode ("validated on SM100 and SM120"); prefill uses Triton/FA2 sparse kernels [src PR code].
  - **fa4 is not an option**: its CuTe kernels are SM100-only. Our Inkling tuning notes already hit "FP8 is only supported on SM100 for FA4 CuTe".
  - GDN uses `flashinfer` for prefill and decode, as all NVIDIA recipes do. `GDN=triton` is the alternative (the cookbook's throughput table used Triton).
- CUDA graphs: decode graphs are on. Prefill graphs are off (`--cuda-graph-backend-prefill disabled`), as in both 5090 recipes, to save memory.
- Radix cache: with it on, SGLang automatically picks the mamba "extra_buffer" strategy, which QSA paging needs (`--mamba-radix-cache-strategy auto`).
  The MTP 5090 recipe turned radix off to fit; whether MTP plus radix fits at 0.93 is the first thing to test. `--enable-int8-mamba-checkpoint` is a later lever (about 2x cached prefixes).
- mem-fraction-static: 0.93 for MTP and 0.90 for none, the cookbook values. The Inkling lesson applies: keep ≥ ~1.3 GB free under a burst, because 0.84 crashed there with 0.5 GB headroom.
- Host RAM: `--ple-offload-embedding` needs ~25 GiB per server. The box has 246 GB with 226 GB available (checked 2026-12-05), so three servers would fit.

## 4. Image / version

- **`lmsysorg/sglang:qwen4`**, pushed 2026-12-04 02:08 UTC. It is 15.5 GB, built for amd64 and arm64, with index digest `sha256:a574b8c4…7eccbd`.
  The script pins this digest. The cookbook lists it for every NVIDIA target, including `rtx5090`.
- Qwen4 support is still the open PR #55182 ("[Feat] model: Qwen4 day-0 support"), so no release tag has it yet.
  The source fallback is `git fetch origin refs/pull/55182/head`.
- `lmsysorg/sglang:inkling-2-mini` (2026-11-20) predates Qwen4 and cannot load it.
- Box, checked read-only on 2026-12-05:
  - Only `inkling-2-mini` (39.2 GB) is present, so the qwen4 image must be pulled. `vllm-openai:v0.19.1` is no longer listed.
  - Driver 615.71.09.
  - Disk: 1.7 TB free on `/`, 3.1 TB on `/alex`.
  - **All 3 GPUs currently run `halo-mini-gpu{0,1,2}`** (~18.8 GB used each), so one must be freed for Qwen4.

## 5. Server script and benchmark plan

`runs/gpus_serve_qwen4.sh GPU [CONTAINER]`:
- Serves on port 30000+GPU under the served name `qwen4` (`SERVED=`).
- `DOWNLOAD=1` pulls the image and runs `snapshot_download` inside the image into the HF cache `/alex/halo/hf`, with HF_HUB_OFFLINE=0. It downloads the pinned NVFP4 revision and the DFlash2 draft.
- Normal runs use HF_HUB_OFFLINE=1.
- Knobs: `SPEC=mtp|none|dflash2`, `MEMFRAC`, `MAXTOK`, `MRR`, `CHUNK`, `RADIX`, `GDN`, `EFFORT` (server-default reasoning_effort), `IMAGE`, `MODEL`, `REV`.
- The argument assembly was checked with a stub `docker`. Every flag name was checked against SGLang main or the verified recipe.

Default launch:
```
sglang serve --model-path RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac… --served-model-name qwen4 --trust-remote-code --tp 1
  --ple-offload-embedding --qsa-indexer-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
  --mem-fraction-static 0.93 --max-total-tokens 65536 --max-running-requests 8 --cuda-graph-max-bs-decode 8
  --chunked-prefill-size 2048 --cuda-graph-backend-prefill disabled --context-length 32768
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-metrics
```

### Step 0: start-up and API checks (per config)
- The log must contain "Use fp4_e4m3_block16 KV cache…", Marlin for the experts, the token and mamba pool sizes, and the CUDA-graph batches.
- Record `nvidia-smi` used memory after warmup.
- curl `/v1/chat/completions` with `stream: true` and a tool. Expect `delta.reasoning_content`, then `delta.tool_calls`. Also run `tool_choice: "required"`. Check `/v1/models` shows `qwen4`.
- Note: a malformed tool call returns HTTP 500 `incomplete_tool_call` / `malformed_tool_call`. pi must retry on it, not crash.

### Step 1: screening with `sglang.benchmark.serving`
The old name `sglang.bench_serving` may still work. Run it inside the container, against the native backend so token counts are exact:
```
docker exec halo-qwen4-gpu$G python3 -m sglang.benchmark.serving --backend sglang --port 30000 \
  --dataset-name random --random-input-len 16384 --random-range-ratio 0.5 \
  --random-output-len 1500 \
  --num-prompts $((C*6)) --max-concurrency $C --request-rate inf --warmup-requests 2 \
  --output-file /root/.cache/qwen4_bench.jsonl --output-details
```
- `random-input-len 16384` with range ratio 0.5 gives 8-16k input. Output must be 300-1500, but one range ratio applies to both lengths, so run the 300- and 1500-token outputs as two passes.
- Run at C = 1, 4, 8.
- `random` samples ShareGPT text, which gives more honest spec acceptance than `random-ids`.
- For prefix reuse, add a `generated-shared-prefix` pass: `--gsp-num-groups 8 --gsp-prompts-per-group 8 --gsp-system-prompt-len 10000 --gsp-question-len 1500 --gsp-output-len 800`.
  The `agentic-trace` dataset (multi-turn replay through `sglang-oai-chat`) is the closest match if we convert pi traces to it.
- Record: output tok/s, mean/median TTFT, TPOT, `Accept length`, plus `/metrics` cache hit, running/queued and token usage.

Sweep one axis at a time from the default:
- SPEC mtp vs none
- RADIX 1 vs 0
- MEMFRAC 0.88 / 0.90 / 0.93
- CHUNK 1024 / 2048 / 4096
- MRR 4 / 8 (graph batch = MRR)
- MAXTOK 32768 / 65536 / 131072
- GDN flashinfer vs triton

Crash test for every candidate: a burst of 16 requests at 16k input (`--max-concurrency 16 --request-rate inf --random-range-ratio 1`). Reject any config that OOMs or leaves < 1.3 GB free.

### Step 2: confirm on the real workload
Mirror `ops/audit/sglang-tuning.md`. Run the 54-task RecallBench run (seed 900, both conditions, same temperature as Inkling) for the top 2 configs at client c4 and c1.
Pick by episodes/hour at unchanged success (40-45/54 is noise at sd ~3). Use c1 for the clean per-episode timing that is compared against Inkling.
Tie-break on memory headroom.

## Risks and open items

1. **MTP + radix + 64k pool + 8 requests at 0.93 is untested.** The verified MTP recipe is much tighter (16k tokens, 4 requests, radix off).
   If it OOMs, the fallbacks are `RADIX=0`, then `MRR=4`, then `SPEC=none` (verified with radix and 32k tokens).
2. 32k context versus thinking. Reasoning defaults to high, with up to 262k tokens of thinking recommended, and preserve_thinking re-sends earlier reasoning.
   Agent turns can overflow 32k. Cap `max_tokens` per turn in pi, consider `EFFORT=low` (and test that it does not hurt success), and decide whether pi sends `reasoning_content` back.
3. Day-0 software: the PR is unmerged, the image is one day old, and SM120 coverage is thin (cookbook only). Pin the image digest and HF revision, which the script does.
4. Spec gain on real agent text is likely below the cookbook's 3.3 acceptance (synthetic, repetitive prompts).
5. Fairness of the comparison: Qwen4 is used at its sampling defaults (temp 1.0, top_p 0.95, top_k 20 when thinking). Match how Inkling is sampled, or state the difference.
6. The vision encoder is loaded but unused (some VRAM). No text-only flag was confirmed.
7. A GPU must be freed: all three currently serve Inkling.

## Sources (fetched 2026-12-05)
- HF model card: https://huggingface.co/Qwen/Qwen4-35B-A3B. FP8 card: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8. NVFP4 card: https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4.
  Safetensors dtype counts came from the HF API `?expand[]=safetensors`. The quantized-derivatives list came from `api/models?filter=base_model:quantized:Qwen/Qwen4-35B-A3B`.
- SGLang cookbook: https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B. Its source is `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, plus `docs/src/snippets/configs/Qwen/qwen4.jsx` (rtx5090 cells) and `python/sglang/cli/_commands/RadixArk--Qwen4-35B-A3B-NVFP4.json`. Last commit 2026-12-04 (#55206).
- SGLang PR #55182 (Qwen4 day-0, open, 2026-12-04), head b69214f: `arg_groups/model_overrides/qwen4_exp.py` (FP4 KV default, SM120 indexer gate), `layers/attention/qwen_sparse_attn_backend.py`, `mem_cache/qsa_kv_pool.py`.
  SGLang main `arg_groups/fields/exec_.py` (mamba radix strategy) and `docs/docs/developer_guide/bench_serving.mdx`.
- SGLang issues #44099, #49493, #55419.
- vLLM recipe: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B (FP8 memory figures, NVFP4 KV).
- Docker Hub `lmsysorg/sglang` tags API (qwen4 digest and date).
- The X post https://x.com/sgl_project/status/2128676813497135222 could not be fetched (HTTP 402), and no copy was found by search. Its content is not reflected here.
- Box state: `ssh kd@gpus` read-only (docker images, nvidia-smi, df, free, docker ps), 2026-12-05.
