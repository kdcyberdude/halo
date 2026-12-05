# Spend ledger

| When (UTC) | Provider | Job | GPU-hrs | $ |
|---|---|---|---|---|
| 2026-12-03T23:37Z | HF Jobs | r1-sft-smoke rtx-pro-6000 (job 6b11fd45) | 0.03 (mount failed) | ~0.08 |
| 2026-12-04 | HF Jobs | r1-sft-smoke-b (6b11fece, bad args) | 0.002 | 0.01 |
| 2026-12-04 | HF Jobs | r1-sft-smoke-c (6b11ff3d) SFT+merge OK | 0.17 | 0.48 |
| 2026-12-04 | HF Jobs | r3-vllm-mini (6b11ff4d) Halo image can't load Mini | 0.04 | 0.11 |
| 2026-12-04 | HF Jobs | r3b-vllm-upstream-mini (6b120286) PASS | ~0.2 | ~0.55 |
| 2026-12-04 | HF Jobs | r2 tries 1-2 (6b1202ca, 6b1202fe) failed + 2 CPU debug jobs | ~0.2 | ~0.5 |
| 2026-12-04 | HF Jobs | r2 tries 3-4 (6b1204be fail, 6b12064c PASS) + 2 CPU debug | ~0.35 | ~0.9 |
| 2026-12-04 | Nebius+Mistral API | datagen teacher pilot (100 eps) + smoke evals | – | ~0.85 |
| 2026-12-04 | HF Jobs | serve-base-mini (6b120a86) baseline v0 | ~1.3 | ~3.6 |
| 2026-12-04 | Nebius API | full collection DeepSeek-V4.1-Flash (1443 eps) | – | 6.10 |
| 2026-12-04 | Modal | sft-v0 RTX-PRO-6000 (2 epochs, 83 min + merge) | ~1.6 | ~5 |
| 2026-12-04 | Nebius API | v1 teacher pilots ×2 | – | 2.38 |
| 2026-12-04 | HF Jobs | serve-base-mini-v1 (6b1217dc, 3h cap) | running | ~$2.75/hr |
| 2026-12-04 | Nebius API | v1 collection DeepSeek (1891 eps) | – | 30.30 |
| 2026-12-04 | Mistral API | v1 collection mistral-medium (1059 eps) | – | 28.21 (Mistral usage page, Dec 1–4; credit balance not yet debited) |
| 2026-12-04 | Modal | sft-v1 RTX-PRO-6000 (~2 h) | done | ~6 |
| 2026-12-04 | Modal | halo-serve / halo-serve-base (stopped) | done | ~4 |
| 2026-12-04 | Modal | dev evals ×4 + speed probe + fold | done/running | ~5 |
| 2026-12-04 | Modal | sft-v2 RTX-PRO-6000 | running | ~$3/hr |

Total so far: ~$86 (+ running). Nebius ≈$39 of $118; Mistral ≈$20 of $100.
| 2026-12-04 | Modal | selfplay base-r1 rollouts (≤3 h) | running | ~$3.5/hr |
| 2026-12-04 | Modal | selfplay base-r2 rollouts (≤3 h) | running | ~$3.5/hr |
| 2026-12-04 | Modal | selfplay r1+r2 stopped early (~1.3 h each) | done | ~9 |
| 2026-12-04 | Modal | v2 calibration, base Mini: train (80 eps) + test templates (60 eps), 2 containers ~0.5 h each | done | ~4 |
| 2026-12-04 | Nebius | v2 calibration, DeepSeek Flash: 150 episodes (~13M tokens) | done | ~4 |
| 2026-12-04 | Modal | selfplay v2-r1 (800 replay episodes, ≤2.5 h) | running | ~$3.5/hr |

Total so far: ~$118 (+ running selfplay). Modal ≈$50 of $200; Nebius ≈$43 of $118; Mistral $28 of $100; HF ≈$11 of $150.

## 2026-12-04 ~11:00 UTC — checked against the providers' own numbers (replaces the estimates above)
- Modal: `modal billing summary` metered $106.06 (ephemeral apps $101.39, deployed $4.21, volumes $0.45), all covered by credits. My running estimate (~$50) was far too low: eval containers run 32 CPU + 64 GB beside the GPU, and the sweep ran 8 at once.
- Nebius: account balance $97.60 (usage page subtotal $13.58 as of 09:20 UTC). Spent ≈ $20 of $118. Earlier estimate (~$43) ignored cache discounts.
- Hugging Face: credits left $147.86; current period usage $7.02. Public storage 4.9 TB of 6.9 TB (2 TB free); private 1,274 GB of 100 GB (over).
- Mistral: $28.21 of $100 (usage page, earlier today). OpenAI, White Circle, Baseten, OpenRouter: unused.
- Total ≈ $106 + $20 + ~$9 + $28 ≈ $163 of ~$570.
| 2026-12-05 | Nebius | xmodel pilot (RecallBench v2 train s8000, pi harness): DeepSeek-V4-Pro-0813 ~7.3M prompt/0.37M compl tokens, Kimi-K3.1-Pro ~5.2M/0.29M; 2 smokes + 4 runs + 2 reruns, 175 episodes | done | ~11.8 est. ($10.1–11.8 with prompt caching, $24 ceiling if no cache hits; check Nebius usage page) |
