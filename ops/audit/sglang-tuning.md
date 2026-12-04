# SGLang tuning: Inkling-2-Mini on one RTX 5090 (GPU 2), 2026-12-04

Goal: more agent episodes per hour on the multi-turn browser-agent workload, at unchanged success.
Server: `runs/gpus_serve.sh` (DSpark speculative decoding on throughout), container `halo-mini-gpu2`, port 30002.

## Diagnosis

With the old defaults (`mem-fraction-static` 0.779 auto, `swa-full-tokens-ratio` 0.1, `chunked-prefill-size` 4096)
the pools were ~72k full-attention KV tokens but only **~7.2k sliding-window (SWA, window 1024) KV tokens**.
Each running request needs ~1.15k SWA tokens (window + one 128-token page), a 4096-token prefill chunk needs ~5k,
and every cached conversation prefix also needs its SWA tail (one window + page) to be reusable. So:

- only 1-2 requests could run; the rest queued (`window_1024 token usage` 0.7-0.98);
- cached prefixes lost their SWA tail and could not be matched: `#cached-token: 0` on most prefills under load,
  cache hit 32% at c4, 10% at c8, 6% at c16 (GPU0 reference runs). Each turn re-prefilled the whole 3-15k prompt.

The mamba cap (13 running requests) was never the binding limit. Per-token KV cost (bf16): full layers ~31 KB,
SWA layers ~156 KB (more SWA layers), so SWA tokens are 5x as expensive as full tokens.

Memory notes (from the server log): weights 17.9 GB + DSpark draft 1.3 GB; the prefill CUDA-graph pool is
5.65 GB at chunk 4096 and 4.72 GB at chunk 2048. Disabling prefill CUDA graphs OOMs on the first 4096-token
eager prefill. FP8 KV cache is not available here: `fp8_e4m3` fails (FA4: q bf16 != k fp8) and `mxfp8` fails
("FP8 is only supported on SM100 for FA4 CuTe"; the 5090 is SM120).

## Synthetic probe (screening)

`runs/tune_probe.py` on the box: 16 episodes (24 for A), each 8-20 turns, prompt ~3k growing ~0.8k per turn,
150 output tokens per turn, append-only. eph = episodes/hour; hit = cached / (cached + new) prefill tokens.

| cfg | extra args | full / SWA KV tokens | headroom | C | eph | ep wall mean | hit |
|---|---|---|---|---|---|---|---|
| A (old) | none (mem 0.779, chunk 4096, swa 0.1) | 72k / 7.2k | 1.44 GB | 8 | 295 | 91 s | ~5% |
| B | chunk 2048, mem 0.85, swa 0.25 | 77k / 19k | 0.21 GB | 8 | 720 | 36 s | 77% |
| D | chunk 4096, mem 0.87, swa 0.25, no prefill graph | 84k / 21k | 0.73 GB | 8 | OOM on first prefill | | |
| E | chunk 2048, mem 0.83, swa 0.25 | 69k / 17k | ~0.8 GB | 8 | 548 | 49 s | |
| E | same | | | 16 | 357 | 133 s | 37% (both C) |
| F | E + `--kv-cache-dtype fp8_e4m3` / `mxfp8` | | | | fails to start (FA4 on SM120) | | |
| G | chunk 2048, mem 0.84, swa 0.25 | 73k / 18k | 0.50 GB | 8 | 617 | 43 s | 68% |

The probe is very sensitive to KV capacity at C=8 (B > G > E, each step ~0.3 GB of pool), and collapses at C=16
because the working set of 16 growing conversations no longer fits and prefixes are evicted again.

## Real benchmark (54 tasks, seed 900, train, v2, both conditions, temperature 1.0)

eph = 54 / total wall clock. GPU columns are means over the run from `gpubox/gpu.csv`.
Reference rows ran on GPU0 with the old config.

| run | config | C | total | eph | success (cold+warm) | ep wall mean / med / p90 | running / queued | cache hit |
|---|---|---|---|---|---|---|---|---|
| cal_conc4 (ref) | A old | 4 | ~416 s | ~470 | 45 (21+24) | 26.7 / 17.2 / 63.5 s | 1.8 / 0.8 | 32% |
| cal_conc8 (ref) | A old | 8 | ~513 s | ~379 | 42 (19+23) | 64.6 / 42.1 / 159 s | 1.8 / 4.1 | 10% |
| cal_conc16 (ref) | A old | 16 | ~554 s | ~351 | 43 (19+24) | 124 / 84 / 276 s | 1.8 / 9.9 | 6% |
| tune_G_c8 | G (mem 0.84) | 8 | 325 s | 598 | 44 (19+25) | 34.0 / 19.4 / 74.2 s | 4.3 / 0.4 | 43% |
| tune_G_c16 | G (mem 0.84) | 16 | | | **server OOM-crashed** on the first burst of 16 prefills | | | |
| tune_H_c8 | **H (mem 0.81)** | 8 | 414 s | 470 | 44 (20+24) | 39.8 / 20.7 / 100 s | 3.5 / 0.9 | 29% |
| tune_H_c4 | **H (mem 0.81)** | 4 | 262 s | **742** | 40 (17+23) | **15.3** / 11.2 / 30.2 s | 2.3 / 0.0 | 61% |
| tune_H_c1_l10 | H | 1 | 201 s (20 eps) | 358 | 15/20 (first 10 tasks x 2 conditions) | 6.6 / 6.1 / - s | ~1 / 0 | |

Reference totals are from the GPU0 activity window in gpu.csv (start of cal_conc4 estimated), so +-5%.
Success: 40-45 of 54 across all runs; sampling at temperature 1.0 gives a binomial sd of ~3 episodes, and the
same old config scored 40-45 across cal_conc4/8/16/temp0/temp1. H_c4's 40 is at the low edge of that range;
no run shows a systematic drop (H_c8 on the same server scored 44).

## Recommendation

Server (now the default in `runs/gpus_serve.sh`, also on the box, and serving on GPU 2):
`--chunked-prefill-size 2048 --mem-fraction-static 0.81 --swa-full-tokens-ratio 0.25` (DSpark kept on).
This keeps ~1.3 GB of headroom, close to the old config's 1.44 GB. 0.84 was faster (598 vs 470 eph at c8)
but OOM-crashed under a 16-request burst; 0.85 left only 0.21 GB. Do not raise it without a crash test at c16.

(a) Throughput (practice runs): **client concurrency 4** -> 742 eph, 1.6x the best old setting (c4, ~470 eph).
c8 on this pool is worse (470 eph): 8 growing conversations no longer fit, cache hit drops 61% -> 29%.

(b) Clean per-episode timing (evaluation): **concurrency 1**. On the same 20 episodes (first 10 tasks, both
conditions), mean episode wall / model seconds per turn:

| run | ep wall mean | model s/turn |
|---|---|---|
| H, c1 (unloaded) | 6.6 s | 0.57 |
| H, c4 | 11.4 s (1.7x) | 0.95 |
| H, c8 | 11.3 s | 1.15 |
| G, c8 | 15.3 s | 1.39 |
| old, c4 (GPU0) | 14.0 s | 1.33 |
| old, c8 (GPU0) | 30.5 s | 2.81 |

Over all 54 episodes, model s/turn: H c4 1.22, H c8 3.21; old c4 2.03, c8 5.15, c16 10.35.
c4 already inflates per-episode time ~1.7x, so for timing that should match unloaded serving use c1
(358 eph); c2 was not measured and is the likely compromise if c1 is too slow.

## Not tried / next levers

- `--schedule-policy lpm` and `--radix-eviction-policy` variants (tlru, slru): not measured (time).
- `--swa-full-tokens-ratio` between 0.15 and 0.35 at fixed memory: only 0.25 was measured.
- Client side: once the context passes 40k chars, `harness/agent.py:compact` digests the third-newest snapshot each
  turn, which changes the prompt in the middle and caps prefix reuse; compacting in larger steps (e.g. digest
  several snapshots at once, less often) would raise the hit rate further.
- FP8 KV would roughly double capacity but needs an attention backend other than FA4 on SM120.
