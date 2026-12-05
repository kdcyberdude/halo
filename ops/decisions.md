# Decisions

- 2026-12-04: Track ft-inkling, model Inkling 2 Mini, LoRA r32, SFT then offline GRPO (online GRPO unsupported on Mini). Primary eval = self-contained RecallBench; WebArena-Verified secondary.
- 2026-12-04: Brave CDP handshake times out (Brave waits for a user "Allow"), so the browser can't be driven. GPU source switched to HF Jobs (`rtx-pro-6000` $2.75/hr, HF_TOKEN already set) until a Modal token exists.
- 2026-12-04: setup.sh needs the gh "workflow" scope (browser) and an App install (browser). Did its steps by hand over SSH instead: fork kdcyberdude/halo (public, competition branch), private kdcyberdude/halo-private (main + competition + work), local clone at halo/halo-private with remotes origin=private, public=fork, upstream=whitecircle. App install left to the user.
- 2026-12-04: User rejected the per-connection "Allow remote debugging?" prompt of the everyday Brave. Switched to a separate agent Brave instance (`tools/agent_brave.sh`: --user-data-dir ~/.brave-agent, --remote-debugging-port 9333): full CDP with no prompt, fully autonomous. Copying the everyday profile's cookies is blocked by the macOS sandbox (not bypassed), so the user signs in to Google/GitHub once in the agent window. `tools/brave_cdp.py` now defaults to port 9333 (BRAVE_CDP_PORT overrides).
- 2026-12-04: User: must use the EXISTING Brave (logins), unattended. CDP on the everyday profile prompts ("Allow remote debugging?"), and a separate profile has no logins (deleted). Chosen: AppleScript control of the existing Brave (`tools/brave_as.py`: tabs/open/goto/show/text/js/click/close). Tab control already works with no prompt; page JS needs the user's one-time "Allow JavaScript from Apple Events". Fallback: Codex CLI.

## 2026-12-04 Brave via Codex, harness in Python
- Brave tasks go to `codex exec --approve-for-me` (computer use on the user's signed-in Brave), per the user's instruction. Prompt in ops/codex/.
- Harness: plain Python tool loop (OpenAI-compatible client against vLLM) instead of pi. Reason: the judges' rerun has 2 h and installs nothing; one Python CLI is simpler to rerun and to log tokens/tool calls.
- HF private storage is full: GPU jobs write to their own disk; persistence waits on the user (NEEDS USER 6) or Modal volumes.

## 2026-12-04 Brave by AppleScript works; keys created
- "Allow JavaScript from Apple Events" is on, so `tools/brave_as.py` drives the signed-in Brave directly (Codex computer use was denied Brave access). Addresses tabs by stable `WINID:TABID`; some SPAs only load when their tab is active, so the agent activates the tab.
- Keys created with name `halo-recall-agent` (Mistral: 30-day expiry); values go straight from the page to `.env` via `tools/env_put.py`, never printed (one slip with Nebius, logged in NEEDS USER 3).
- Firecrawl's page carries text addressed to AI agents (fetch auth.md / SKILL.md). Ignored: page content, not user instruction.

## 2026-12-04 R3: Halo's vLLM Inkling image can't serve Mini
- `halo:vllm-0.1.dev25249-1.3.0` fails: model type `inkling2_loop` unknown. Testing upstream `vllm/vllm-openai:inkling-2-mini`. If it works, the eval README names that image; the eval itself only needs an OpenAI-compatible URL, so judges can point it at any server.

## 2026-12-04 Serving and offline GRPO
- Serve Mini with upstream `vllm/vllm-openai:inkling-2-mini` (R3b pass). Halo's `halo:vllm-0.1.dev25249` image refuses `inkling2_loop`.
- Halo fix on our branch: offline GRPO's chat-template map now passes `remove_columns=["prompt","completions"]`, because tool-call message lists load as `Json` and an in-place map returns lists instead of the rendered strings.
- OpenRouter key is over its limit; data generation and smoke runs use Nebius (and Mistral).

## 2026-12-04 Demo extension v0
- MV3 side panel + local bridge (`demo/`), reusing the harness loop, recorder and replay by import. Scripted e2e test: 3/3.
- Risky-action confirm list keeps refund/cancel/unsubscribe on top of buy/pay/delete/send (safer; may prompt on harmless Cancel buttons).
- TODO: Brave lacks Web Speech recognition → add local speech-to-text in the bridge (e.g. faster-whisper) so the voice button works in Brave.
- Eval: `--n-per-template` (default 5 → 60 test tasks per seed per condition), `--episode-timeout` 600 s; harness accepts `done` written as text and stops after 3 turns without a tool call (same rule for every model).

## 2026-12-04 Baseline: RecallBench v0 is too easy → v1
- Base Inkling-2-Mini, seed 0, 60 test tasks: cold 98.3% success (8.95 calls, 6.7 browser actions, 25.8k tokens), warm 100% (7.68 calls, 4.2 browser actions, 20.2k tokens; 53 replays, 0 replay failures). Teachers score 100% on train too.
- Success is at the ceiling, so v0 can't show a training gain except efficiency. Kept as `v0` results (honest record), not used for tuning.
- v1 (before any training, so no test-set tuning): harder templates where recall/scripts matter — bulk tasks over many items (filter + act on N), deep pagination/search, multi-step chains across pages, tasks whose recorded request must be adapted (different but related endpoint/params), and a step/token budget so slow browsing can fail. Headline metric becomes success under budget plus calls/tokens/time.

## 2026-12-04 v1 budgets, prompt, serving trained models
- Eval uses each task's turn budget (`--max-turns 0` default) and tells the model "You have at most N turns"; the system prompt says turns are limited and independent actions can be batched in one turn. Same prompt for base and trained models. Teacher v1 train success 39% → 61% with it.
- "Workflow script" = batching replays across targets (parallel tool calls in one turn); the python tool stays offline compute (no network), so a script can't mutate the site behind the harness's back.
- v1 generator: a template whose target pool is empty at a seed is skipped deterministically (~1% of seeds); the summary's n shows it.
- Trained models are served from the Modal volume with `runs/modal_serve.py` (upstream vLLM, API key from .env).

## 2026-12-04 Cold budget = 3x task budget
- v1 baseline (base Mini, seed 0, 40 tasks per condition, before this change): cold 2.5% success, warm 92.5% (19.6 calls, 7.6 browser actions, 38.7k tokens, 220 s). Cold failed on turns: bulk tasks can't be clicked through in 12–14 turns, so cold measured nothing.
- Change (benchmark design, same for every model, no trained model exists yet): cold gets 3x the task's turn budget; warm keeps the tight budget. The seed-0 baseline is rerun under the new rule; the old run stays in runs/ as a record.
- Headline metrics: warm success and efficiency (calls, tokens, time) where recall matters; cold success shows first-visit ability.

## 2026-12-04 Locked baseline (base Inkling-2-Mini, RecallBench v1 test, seeds 0-2, 5 per template)
- cold 69.2±8.8% success, 35.9 calls, 230k tokens, 327 s; warm 90.8±5.2%, 20.4 calls, 8.1 browser actions, 44.5k tokens, 155 s.
- 3 seeds took 1009 + 833 + 782 s ≈ 44 min against one RTX PRO 6000 vLLM server over the HF Jobs proxy (concurrency 32): inside the 2 h rule.
- Dev slice for all tuning decisions: train split, v1, seed 900 (2 per template), never the test split.

## 2026-12-04 Serving trained adapters: fold LoRA into the release checkpoint
- Halo's merge writes bf16 experts + a transformers config; upstream vLLM's Inkling loader rejects it ("loop_num_passes ... need loop_config.is_varloop"). Halo's export_engine_adapter refuses Mini.
- `runs/fold_lora_release.py` copies the release (NVFP4 experts untouched) and adds B@A·α/r to the 120 attention tensors (names: language_model→llm, self_attn→attn, q/k/v/relative_position_bias/o → wq_du/wk_dv/wv_dv/wr_du/wo_ud), checking each against the merged checkpoint (max rel err 0.2% on sft-v0).

## 2026-12-04 — Eval infra on Modal
- Base Mini on Modal is slower per turn than on HF Jobs with the same vLLM flags: 25 s (16 CPU, 32 concurrent episodes) or 13 s (32 CPU, 16 concurrent), versus 7.5 s on HF. With a 600 s episode timeout, slowness turned into failures.
- Decision: all dev comparisons run on the same Modal config (runs/modal_eval.py: 32 CPU, concurrency 16, episode timeout 1500 s) so base and ours share infra. The turn budget, not wall time, limits episodes.
- The final test-split numbers will be re-run for base on the same config, so the locked HF baseline is not mixed with Modal results.
- SFT v2 = the same recipe on the batched data (consecutive same-card replays merged into one turn), trained from base.

## 2026-12-04 — SFT on teacher data hurts; switch to on-policy data
- Dev slice (train v1 seed 900, same Modal config): base cold 81.2% / warm 78.1%; SFT v1 59.4% / 65.6%. SFT v1 makes fewer calls per turn (warm 1.67 vs 2.0) and hits the turn limit more often (19 vs 13 episodes). The teacher style (serial calls) transfers badly to a turn-budgeted benchmark.
- New plan: base Mini self-rollouts on train tasks (seeds 300-349, v1, 4 samples, temp 0.8; runs/modal_eval.py::selfplay). They give (a) rejection-sampling SFT data (the model's own best successes, via build_sft) and (b) offline GRPO groups (build_grpo). SFT v2 (batched teacher data) still trains, for comparison.

## 2026-12-04 — Redirect: speed-first objective, pure RL, benchmark conversion
- The user restated the objective: the main win is SPEED (time, actions, tokens) via recall/replay at equal-or-better success; accuracy is secondary. The eval must discriminate (no model near 0 or 100%). Prefer converting an established benchmark. Pure RL. One seed while iterating. 3× RTX 5090 arriving for free inference.
- Found and fixed a Halo bug (commit 2aaf9d89): for Inkling 2, only the LAST message of a multi-message assistant turn was trained (no segment closer found), so SFT never saw batched tool calls or the text before a call. This explains SFT v1/v2 batching less (1.1 calls/turn vs base 1.3 cold / 2.0 warm). SFT v2 dev: cold 68.8% / warm 75.0% (base 81.2 / 78.1).
- Offline GRPO now has an opt-in assistant-only loss mask (OFFLINE_GRPO_ASSISTANT_MARKER) so tool outputs are context, not trained.
- SFT is paused. Next: (1) benchmark-conversion research, (2) trace analysis of base behaviour + harness fixes, (3) parity between the harness recorder and browser-recall (real-browser use), all running as subagents.
- Deadline: the competition branch (updated Dec 4) says the cutoff is Dec 10 22:59 UTC; the user said Dec 13. Planning for a complete submission by Dec 10 until confirmed.
- 2026-12-04: user re-confirmed the deadline is Dec 13 22:59 UTC (extended), although the competition branch text still says Dec 10. Plan to Dec 13.
- 2026-12-04: stakeholder status page created at the user's request: https://claude.ai/artifact/EZLed97e12nE3QHpU1bpYf (private). Refreshed about every 30 min by a session cron job (fc3984f5) and at each milestone.

## 2026-12-04 — RecallBench v2 first calibration (one seed; test templates at a calibration seed, not the final seeds)
- v2 built (30 templates: 24 WebArena-Verified ports, 6 REAL-style; 20 train / 10 test). Full suite 672 passed. Pushed b4f3ba62 (private, branch work).
- Runs: train seed 900 x2 per template, test seed 901 x3; DeepSeek Flash via Nebius, base Mini on Modal (partial at time of writing).
  - DeepSeek: train cold 62% / warm 90%; test cold 77% / warm 97%. Warm vs cold: 5.5 vs 21 turns, 12 s vs 35 s, 22k vs 144k tokens.
  - Base Mini (complete; runs/modal_v2cal-base_*): train cold 48% / warm 80% (fast 45%); test cold 73% / warm 83% (fast 47%); warm 6 turns, 75-93 s median vs 185-197 s cold. DeepSeek fast success: train 60%, test 57%.
- Reading failures by hand found two unfair spots, fixed before any training: (1) the set-answer grader failed a correct answer that named the user's own account in an aside; (2) "Mark all Lamp products as out of stock" was ambiguous against the "Lamp Hanger" distractor, now "all Lamps". The agent prompt now says how to report an impossible task (change nothing, say so in done).
- Plain warm success is too easy for a discriminative benchmark. Decisions:
  1. Headline = **fast success**: solved within par turns, par = budget // 2 + 1 (a clean replay plan plus one). At par: DeepSeek 57-60%, Mini ~46%, cold 0%. This is the speed-first number the user asked for and the one RL should move. Plain success, turns, time and tokens are still reported.
  2. v2 warm stores are **lived-in**: they hold the cards of every other template of the split, so the agent must choose a card (as a real store would). Smoke run: DeepSeek still 10/10 on test, so this adds realism more than difficulty.
  3. A **chore tier** (about 10 WebChoreArena-style templates: two-hop target gathering, per-item computed values, two endpoints, calculations, sequential cross-site codes) is being added so strong models also fail on plain success. Published band for that style: frontier 37-48%.
  4. v2 instances of one template at one seed are de-duplicated (some templates repeated an instance).
- Tuning uses the train split and one calibration seed of the test templates for benchmark design only (no model or prompt is tuned on test). The final test seeds stay unused until the freeze.

## 2026-12-04 — Harness settings sweep (user request: best settings for a 32k context)
- The harness is our thin Python loop with the pi-style tool schema (GOAL §3.2 allows this); settings found here carry over to any harness that feeds the model the same snapshots.
- Measured on base Mini's calibration runs before sweeping: only ~20% of cold episodes and ~3% of warm ones ever pass the 40k-char compaction trigger; the largest prompt was 11k tokens. 55% of cold snapshots repeat a URL the model already has (each click returns the whole page). 7% of warm replay GET outputs are cut at 3000 chars; 2.5% of snapshots hit the 80-element cap.
- All of this is now in recall_agent/harness/config.py (override with RECALL_HARNESS JSON; every row records its settings). New option diff_snapshots: after click/type/select on the same page, return only what changed.
- Sweep (runs/harness_sweep.sh; base Mini, v2 train seed 900, 3 per template, both conditions, paired by task): base, late (80k trigger), late-k4, early (20k, keep 1), digest-text, diff, get8k, big-page. Table: runs/harness_sweep_table.py.
- Sweep result (base Mini, 60 tasks x cold/warm per setting, paired vs base; temperature 0 but vLLM batching is not deterministic, so ±6 points is noise):
  - early (20k chars, keep 1): cold 40% -> 20%, 0 wins / 12 losses. Compacting early clearly hurts. Rule: never compact before the window needs it.
  - late (80k chars ≈ 18k tokens peak prompt): warm 77 -> 85% (7 wins / 2 losses), cold 40 -> 44%; +27k tokens per cold episode.
  - diff snapshots: cold 40 -> 47%, 10.6k fewer tokens per cold episode; warm unchanged.
  - digest keeps 400 chars of text: cold 40 -> 47% (6 / 2).
  - get8k: warm 77 -> 83% (8 / 4); big-page: cold 52% (7 / 1) but warm 73% (1 / 3).
  - Fast success (warm) did not move with any setting (45-52%): the turn count is policy behaviour, not context. That is RL's job.
  - Follow-up launched: base2 (repeat of base, to measure noise) and combo (late + digest text + diff + get8k).
- Tension to resolve: longer context at inference (late compaction) makes self-play episodes longer, but GRPO rows must stay ≤ 8k tokens on one RTX PRO 6000 (the first GRPO launch OOMed at 12k; 137 of 800 v2-r1 episodes were dropped by the 8k cap). Options: per-turn training rows (GOAL §3.2), a bigger GPU for training, or keep 8k-friendly settings.
- GRPO round 1 (grpo-v2-r1): 118 groups / 445 completions, rows ≤ 8k tokens, 112 steps, ~26 s/step (~1.7k tokens/s), LoRA r32, z_norm, loss grpo, lr 2e-5, assistant-only mask.

## 2026-12-04 — Chore tier calibrated; RecallBench v2 test set frozen
- Chore tier (10 templates; train seed 900 x2, test templates seed 901 x3), warm success / warm fast success:
  - base Mini: train 67% / 25%, test 50% / 33%; cold 42% / 27%.
  - DeepSeek Flash: train 83% / 33%, test 58% / 33%; cold 33% / 8%.
  - GLM-5.3: train 75% / 25%, test 83% / 58%; cold 50% / 58%.
  No model near 0 or 100; cold is far harder (8-58%). This is the discriminative band the user asked for.
- Fixes found by reading traces: cross-site prompts now name the other site and its URL, and an empty recall_lookup lists the sites that have cards (the agent looked up "linkup", the display name, instead of "network"). mail.chore.otp_batch is solvable by replay after the fix (one run verified all three codes, then ran out of turns deleting the mails; a clean plan needs 4 turns of 8).
- Frozen (runs/recallbench_v2_freeze.json): 14 test templates, final eval seeds 1001-1003, 5 per template, cold+warm (420 episodes per model). Headline: warm fast success. The final eval must run its 3 seeds in parallel containers to stay under 2 h (one container needs ~3 h for 420 episodes at today's decode speed).

## 2026-12-04 — Serving speed (user asked: GPU use, prefill/decode, cache, speculative decoding)
- Probe on RTX PRO 6000, vllm/vllm-openai:inkling-2-mini, no speculative decoding: single-stream decode 76-91 tok/s; 16 streams 328-428 tok/s on short prompts. Prefill 11k tokens: 13 s first time (Triton JIT), 0.67 s after. Agent-like turn (16 sessions, ~5k prompt, 170 new tokens): ~15 s, ~11 tok/s per session = the 12 s/turn seen in evals. Decode with context + concurrency is the bottleneck, not prefill. Prefix-cache hit rate in evals 88%.
- GPU busy only ~5% of samples during probes and ~6% KV-cache use in evals; power mostly ~90-100 W of 600 W. Now logged (/tmp/gpu.csv -> /outputs/_logs/gpu_*.csv) in every eval/probe container.
- Speculative decoding (DSpark, in the checkpoint; vLLM recipe: --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}') fails on RTX PRO 6000 with "no kernel image is available for execution on the device": the draft kernels are not built for SM120 (RTX PRO 6000 and RTX 5090 are both SM120). Testing vLLM nightly on SM120 and the stock image on B200 to separate missing kernels from slow hardware.
- Harness sweep, conclusion: the repeat of the unchanged baseline (base2) moved +4 (cold) / +6 (warm) points and flipped 16 warm tasks versus the first run, so ±6 points per 60-task cell is run-to-run noise (vLLM batching is not deterministic at temperature 0). Only one effect is clearly larger than noise: compacting early (20k chars, keep 1) halves cold success. The combined setting (late + digest text + diff + get8k) is no better than base (cold 46%, warm 77%).
- Decision: keep the defaults (compact at 40k chars ≈ 10k tokens, keep the newest 2 snapshots, 80 elements / 2,500 chars per page, 3,000-char GET output). They match the data RL round 1 was trained on and keep training rows ≤ 8k tokens. diff_snapshots stays available (it saves ~10k tokens per cold episode at no measured loss) and is the first candidate if cold-episode length becomes the training limit. Rule for any harness: never compact before the window needs it.
- Speed probe, B200 (stock inkling-2-mini image): single decode 159 tok/s; 16 streams 2,176 tok/s; prefill 11k tokens 0.25 s warm; agent-like turn (16 x ~5k prompt, 170 new tokens) 1.9 s, versus ~15 s on RTX PRO 6000. With DSpark speculative decoding on B200: 191 / 2,433 tok/s, agent-like turn 1.3 s (2,162 out tok/s, +55%). DSpark works on B200 (SM100) but not on RTX PRO 6000 (SM120).
- Cost per agent turn: B200 $7.49/h vs RTX PRO 6000 $3.39/h on Modal, so at 8-12x the speed the B200 is ~4-5x cheaper per episode. Decision: evals and self-play move to B200 with DSpark (same server settings for base and ours). Training stays on RTX PRO 6000 (it is compute-bound in PyTorch, not vLLM).
- Risk for the user's RTX 5090s (SM120, same family as RTX PRO 6000): likely the same slow kernels and no DSpark. Checking vLLM nightly on SM120.

## 2026-12-04 11:20 UTC — RL round 1 result; RTX PRO 6000 / 5090 speed path; fast bonus

- **Round 1 (GRPO on 118 warm groups, 112 steps) vs base**, dev slice = train templates, seed 900, 2 per template,
  52 tasks x cold/warm, same server (RTX PRO 6000, no spec): warm success 81% -> 88% (4 won / 0 lost), fast success
  46% -> 42% (1 won / 3 lost), warm time 105 s -> 85 s, cold success 40% -> 46% (6 won / 3 lost). All within the
  ~±6 point run-to-run noise measured in the harness sweep. Round 1 did not deliver the speed gain.
- **Why the reward missed speed:** the turn penalty (0.03/turn) separates a 5-turn and a 9-turn success by only 0.12,
  less than the gap noise in token counts makes. Added `--fast` to build_grpo: a step bonus for success within par
  turns (the eval's fast_success). Round-1 data rebuilt with --fast 0.3: same 118 groups (spread was already >0.02),
  but fast successes now sit ~0.4 above slow ones. Round 2 uses --fast 0.3.
- **Round 2 self-play** started with the round-1 model on B200 + DSpark (seeds 310-329, 4 samples, warm).
- **SM120 speed (RTX PRO 6000, same family as the RTX 5090):** vLLM nightly image fixes it. inkling-2-mini image:
  single 76-91 tok/s, 16x 328-428, agent-like turn ~15 s, DSpark crashes. Nightly: single 157, 16x 475, agent-like
  7.0 s; nightly + DSpark: single 167, 16x 1,165, agent-like 6.4 s. runs/local_gpu.sh now serves the nightly image
  with DSpark by default (SPEC=0 to turn off). Training stays on Halo's image.

## 2026-12-04 11:55 UTC — RL round 2 setup
- Self-play v2-r2 (round-1 model, B200 + DSpark): 2,080 warm episodes (seeds 310-329, 26 train templates x 4 samples)
  in 19 min (round 1: 800 in 50 min on RTX PRO 6000). Success 82%, ~47% within par; 145/520 tasks mix pass and fail.
- The 8k cap would drop 491 runs (24%), mostly long slow ones: the very behaviour the speed reward should push
  down. Train on B200 instead with a 16k cap: 401 groups, 1,595 completions, 8 dropped. Reward --fast 0.3.
- Start from the round-1 merged model (bf16) with a fresh LoRA, one epoch (~200 steps). Serve by folding the new
  adapter onto the round-1 release (fold_lora_release.py now takes a local --base).
- Dev check moved to B200 + DSpark with 4 per template (104 tasks x cold/warm) for base, round 1 and round 2 on the
  same code: twice the round-1 dev slice, to get under the ±6 point noise.

## 2026-12-04 12:03 UTC — round 1 re-checked on B200 (104 tasks)
- dev4 (train templates, seed 900, 4 per template, B200 + DSpark, same code): base warm 78% / fast 43% / 6.2 turns /
  7 s / 29k tok, cold 42% / 21.0 turns / 23 s; round 1 warm 77% / fast 45% / 6.0 turns / 8 s, cold 41%.
  Paired: warm success 11 won / 12 lost, fast 11 / 9, cold 6 / 7. Round 1 = no effect; the dev2 +7 was noise.
- B200 + DSpark eval: 208 episodes in 388 s (server start 385 s), GPU mean 45% util, 510 W. Warm task 7 s vs
  ~105 s on RTX PRO 6000 without spec.
- Modal metered $124.17, all from credits (billed $0).

## 2026-12-04 12:10 UTC — GPU policy (user)
- User: B200-class GPUs only for RL training (VRAM too big to run locally). Evals, self-play, probes and serving go
  to the user's RTX 5090 system (coming soon) or token-factory APIs. Until the 5090s are available, queue that work.
- Consequence: round-2 dev scoring waits for the 5090s; merge/fold of round 2 runs on CPU. The B200 dev numbers
  already collected (base, round 1) stay as reference; round 2 will be scored with base and round 1 re-run on the
  same 5090 setup so the comparison is like-for-like.

## 2026-12-04 12:25 UTC — training on hold (user)
- User: start no new training; let running jobs finish; they will review results first to protect credits. Meanwhile
  use Claude/Codex to make the tasks and environment correct.
- Running review: (1) failure audit of dev4 base + round 1 (benchmark fault vs model error) -> ops/audit/failures-dev4.md;
  (2) par/speed audit (is par reachable, what slow successes spend turns on) -> ops/audit/speed-par.md;
  (3) independent Codex review of graders/generators -> ops/codex/review-grading.result.md.
- Round-2 training (started before the hold) finishes; it will be merged/folded but not scored until the 5090s.

## 2026-12-04 13:00 UTC — review findings and fix pass
- Reports: ops/codex/review-grading.result.md (12 grader/generator defects, 3 high), ops/audit/failures-dev4.md
  (168 failures: 158 model, 10 benchmark-primary, 74 with a benchmark/harness contribution), ops/audit/speed-par.md
  (par fair for 39/40; slow = one read per turn; harness compaction and prompt rule 1 work against batching),
  ops/audit/behaviour.md (Mini weaker at reading not replay; RL round 1 moved only the first-turn habit; 62-72% of
  groups are all-success speed-only; fast wrong `done` wins all-fail groups; reasoning dropped from history/training).
- Fix pass running as two agents on disjoint files: graders/tasks/eval reporting, and harness/sites/prompt.
- Reward: failures now get a flat 0 with no speed term (--fail-speed restores the old rule used for v2-r1/r2).
- Eval decoding: dev4 (B200 + DSpark, temperature 0) has 12% episodes with long hidden reasoning and no tool call,
  absent at 0.8 and on RTX PRO 6000. To test on the 5090s before the next eval: temp 0 vs the model's default, with
  and without DSpark.
- Open for the user's review before any training: per-turn credit (only turn 0-1 habits moved), whether to warm-start
  with SFT on Mini's own fastest samples, reasoning tokens in the trained sequence.
- Round 2 trained (200 steps, 50 min, B200 ~$6.3); merge + fold queued; scoring waits for the 5090s.

## 2026-12-04 13:40 UTC — user requirements clarified (no change of goal)
- No evals/inference runs until the setup is final and the run is for the report (credits).
- Headline metrics: success plus tool calls, tokens (incl. reasoning) and time (model vs tool) per task; fast
  success is not the headline. No cold/warm split in the claim: the model picks its route; the store's contents vary.
- Recall must be the real browser-recall layer used in real life (large, noisy, GB-scale store; reuse session
  cookies or log in again; retrieve the right requests). Today training/eval use a simplified stand-in
  (harness/recorder.py cards, curated store) — a known gap.
- Reward should be graded (tool calls, tokens, time), groups of 8 rollouts, and training must log reward and
  behaviour curves to show whether learning happens.
- Observation/action format must follow proven computer-use practice for this model.
- Research running: research/cua-setups.md (proven CUA/browser setups, Inkling specifics),
  ops/audit/env-metrics-proposal.md (environment/task structure, store at scale, metrics, reward).

## 2026-12-04 ~14:30 UTC — owner's direction on the redesign
- No simulated GB-scale history in the public eval: it can't be made faithful. The eval stays the normal,
  reproducible setup (fresh sites, empty or recorded history); the model gets good tools to query history. Real
  history only for showcase examples/videos at the end.
- Combine A and B, my call: keep RecallBench v2 (with all fixes) as the public eval; take from the redesign the parts
  that make it honest and standard: recordings labelled by clicks/page titles, not task wording; Playwright's
  standard page view/tools; outcome metrics (success, tool calls, tokens incl. reasoning, time model/tool); reward
  with flat failures, 8 rollouts, later-turn credit; per-round learning curves.
- Work in parallel. Abundant: 3x RTX 5090 (ssh kd@gpus, SGLang + DSpark, owner's proven setup), Claude/Codex.
  Scarce: rented big GPUs (training only, ask-worthy).

## 2026-12-04 14:30 UTC — 5090 box online
- ssh kd@gpus (192.168.195.233): 3x RTX 5090, 48 cores, 246 GB RAM. Serving with the owner's proven SGLang setup
  (lmsysorg/sglang:inkling-2-mini, DSpark 8 draft tokens, fa4, 32k context, parsers inkling/inkling2):
  runs/gpus_serve.sh. GPU0 :30000 and GPU1 :30001 run base Mini. Single-request decode 198 tok/s (B200 vLLM: 159-191).
  Tool calls and reasoning_content come back correctly; usage reports reasoning_tokens.
- Benchmark runs on the box itself (/alex/halo/recall_agent, UV_CACHE_DIR=/alex/halo/uv-cache because the owner's
  ~/.cache/uv has a conflicting entry; left untouched). 4-episode smoke test end to end OK, reasoning logged.

## 2026-12-04 14:15 UTC — keep the 5090s busy (owner)
- Owner: GPUs must stay at best utilisation; build utilities/triggers so idle time is noticed and filled.
- On the box (/alex/halo/gpubox, copies in runs/gpubox/): gpulog.sh (10 s CSV: util, power, memory, SGLang running/
  queued requests, gen tok/s, KV use, cache hit, DSpark accept length), gpustat.py (summary; --idle-alert M),
  gpuq.sh (one FIFO job queue per GPU; workers running for GPUs 0-2; jobs get PORT/BASE_URL).
- Local Monitor polls every 2 min and alerts on any GPU idle for 5 min or the box unreachable.

## 2026-12-04 14:35 UTC — 5090 calibration (base Mini, train seed 900, 27 templates x cold/warm, one sample)
- Client concurrency on one 5090 (temp 1.0): c=4 cold 78% / warm 89%, mean episode 39 s / 15 s; c=8 70% / 85%,
  97 s / 32 s; c=16 (temp 0 run) 177 s / 68 s. Throughput flat beyond c=4: per-episode time is mostly queueing.
  Server log: max_running_requests capped to 13 by the mamba cache, full KV 76k tokens, SWA KV 7.5k tokens,
  1-2 requests running with 10+ queued, prefix-cache hit ~14%. Tuning on GPU 2 by a subagent (ops/audit/sglang-tuning.md).
- Consequence for honest time metrics: evaluate timing at a fixed low concurrency (or report model time separately);
  throughput settings are for practice runs only.
- Temperature 0 with vs without DSpark (same tasks): identical success (cold 17/27, warm 23/27); no stuck-reasoning
  artifact seen here. Base success on this slice is higher than the B200 dev4 numbers (harness fixes + temp), noisy.

## 2026-12-04 15:00 UTC — owner's ideas: two-step chores, environments, browser-recall central, scheduler
- Two-step chore eval adopted as the main measure: step 1 empty store (browse; agent's own traffic recorded),
  step 2 a different instance of the same chore using only step-1 recordings; headline = step-2 cost and the
  step-2/step-1 ratio (tool calls, tokens, time) plus success of each step. Being built (eval.py --mode chain).
- Write-up wording: "environments" (ported from WebArena-Verified, WebChoreArena, REAL), not "tasks".
- browser-recall (owner's repo) becomes the one recall layer for training, eval and real use, as an MCP server
  fed by the daemon; study + prototype on branch halo-integration (research/browser-recall-integration.md).
- GPU scheduler v2 on the box: runs/gpubox/gq.py (priorities, any-GPU jobs, re-prioritise, cancel, per-GPU filler
  work). Filler on GPUs 0-1 = base practice runs on train templates, one seed per chunk (runs/practice/base_s4000+).
- Round 2 graders/eval/datagen fixes landed (947 tests pass): sibling on another seed, strict infeasible/number/list
  graders, dislike moved test->train (27 train / 13 test, 65 test tasks per frozen seed, freeze hash 87c132efe2468905),
  BENCH_REV in rows and keys, error labels first, reasoning counted in GRPO tokens.

## 2026-12-04 15:10 UTC — browser-recall integration
- Prototype (research/browser-recall-integration.md, recall_bridge/, browser-recall branch halo-integration
  d4cc8d4 + ae52c32): daemon-served MCP recall_lookup/recall_replay with parity to our Python recorder on 40 v2
  templates (179/179 card ids, 178 identical; 459/464 replay outputs identical, rest a 1 s timestamp; graded
  replays 33/33 both). Overhead +4-9% per oracle step (~55-60 ms); record 14-19 ms; replay 27-34 ms vs 19-27 ms.
- Switch-over started (harness steps 1-3, 5 by an agent; eval/datagen step 4 after the chain-mode agent lands).
- Real everyday Brave: CDP needs remote debugging + an "Allow" click per restart; fix = a small extension relaying
  chrome.debugger CDP events to the daemon (~2-3 days, shows a debugging bar). For the demo, later.

## 2026-12-04 — 5090 serving config H (from ops/audit/sglang-tuning.md)
- `--swa-full-tokens-ratio 0.25 --mem-fraction-static 0.81 --chunked-prefill-size 2048` (was ratio 0.1): the 7k-token sliding-window pool forced re-prefill every turn. Practice throughput at concurrency 4: ~742 vs ~470 episodes/h per GPU; success unchanged within sampling noise. Now the default in runs/gpus_serve.sh, rolled out to all 3 GPUs.
- Practice/filler runs: concurrency 4. Scored evals (per-episode timing): concurrency 1 (c4 inflates per-episode time 1.7x).

## 2026-12-04 — Owner decisions: pi harness, outcome-only success, functional first
- **Harness: pi** (`@earendil-works/pi-coding-agent`) + our MCP servers, overriding the earlier "own Python loop" choice and research/mcp-tool-design.md §4. Reason (owner): pi brings proven defaults (compaction, its compaction prompt, session handling) instead of us re-writing them. Use pi's compaction prompt as-is; threshold tuned for the 32k window (owner suggests ~16k; take pi's documented mechanism).
- **Success is outcome-only**: graded on the end state/answer, never on which tools were used (browser or recall). Cost metrics (tool calls, tokens incl. reasoning, time) are reported separately in eval and training.
- **Functional before security** (research preview/POC): bash may run unsandboxed; the model may use session cookies when needed. Prefer the session attached automatically (in-page replay / auto-attached latest cookies per site) so the model needn't handle them, but never block a task for security reasons.

## 2026-12-04 — Screenshots and per-task final audit (owner)
- Observation: text accessibility tree by default (literature: text matches or beats screenshots on web tasks — WorkArena, OSWorld; Anthropic browser tool and Playwright MCP prefer the tree, screenshots on demand). Inkling 2 Mini is multimodal (1280x800 = 640 image tokens; ScreenSpot Pro 76.5%) but has no published browser-benchmark numbers, so we add an on-demand screenshot tool and measure text-only vs text+screenshot on a small free 5090 run.
- Final audit: once the setup is frozen (pi harness, neutral prompt, structured done, harder variants), one audit agent per chore type, up to 20 in parallel, reruns on the 5090s.

## 2026-12-04 — Eval prompt = pi's default system prompt
Owner: "by neutral it should be default pi prompt". The pi harness stops overriding the system prompt. The facts the task needs (done/infeasible semantics, browser already signed in, the recall CLI) move into tool descriptions and snippets through pi's standard extension API. No strategy hints. PI_HARNESS_VERSION is bumped. Delegated to the pi agent.

## 2026-12-04 — pi harness v3: fit the 32k window
The pi v2 smoke on the box (16 episodes) had one HTTP 400: 25k input + 8192 completion > 32768. pi's bash keeps up to 50 KB (~20k tokens) and compaction only runs between turns. The extension (halo.ts) now cuts each tool result's text to 16000 chars (env PI_HALO_MAX_RESULT_CHARS), with the factual notice "output cut to fit the context window", and lowers max_tokens so input plus completion fit (2.3 chars per token, at least 1024). PI_HARNESS_VERSION is now 3. Test: test_pi_episode_big_result_is_cut_and_completion_fits_the_window. Smoke results otherwise: cold 2/8, warm 5/8, 1 error (this one).

## 2026-12-04 — Recorder: query echoes are not prefilled (HARNESS_VERSION 3)
The parity test failed on forge.chore.assign_to_author (tier 3 milestone filter). A GET filter page shows its own query value as selected, and both recorders counted that echo as "prefilled", which made a varying filter optional. JS saw every page, so it was wrong. Python was right only because it lost one page body. Fix, the same in recorder.py and browser-recall cards.js (0d24bb2): a page value that appears in that page's own URL query is not prefilled. Side effect: search `q` is now required where it varied (forge follow, shop cancel_orders/notify, mail delete_brand). HARNESS_VERSION is now 3. The tier baseline queued at 19:33 UTC ran with the old recorder; its warm cards for those templates use the old rule, and cold is unaffected.

## 2026-12-04 — Owner directions (evening)
- **MCP in pi:** use pi's built-in MCP support, not our own wrapper. Default: exposure "direct", because pi's default "codemode" hides tools behind a code-writing tool.
- **"Nothing to do" / infeasible answers:** grade on outcome. No backend writes plus done means success, whatever the wording. Question tasks with an empty true answer pass any reply that asserts no wrong value. Delegated to a grader agent.
- **Screenshots vs text:** settle it from published practice and community evidence rather than our own experiment. If nobody recommends a setup, treat that as a no. Delegated to a research agent (research/browser-control-modality.md).
- **Power cuts on the box:** auto-resume at boot (gq.py boot via cron @reboot), plus a local monitor that fires when the box is back.

## 2026-12-04 — Browser control: text snapshot with refs; screenshot optional and read-only
Source: research/browser-control-modality.md (desk research; sources and dates are in its table).
- Frameworks (Playwright MCP, browser-use, Stagehand, Anthropic's tool, OpenHands) default to the accessibility tree with element refs.
- Pixel-coordinate targeting hurt open VLMs much more than removing the tree did.
- Screenshot-only control is recommended only by vendors of pixel-grounded models, so by the owner's rule it is a no.

Setup: our text snapshot plus ref actions stays. Offer the optional, read-only viewport screenshot, keeping only the newest image in context, and drop it before training if practice runs show it is almost never used. No coordinate click or type tools. Recall/replay (direct HTTP) stays as the complement.

## 2026-12-05 — Grader: "nothing to do" / infeasible graded on the outcome (BENCH_REV 2026-12-05.1)
Owner rule (12-04 evening): never reject a correct outcome for its wording. Grader only; tasks and sites unchanged.
- Mutate instances with `feasible=False`: pass iff the episode ended with done (any status, any answer, also none) and no DB of any episode site changed (insert, update or delete in any table). Not counted: `sessions` and `sqlite_sequence` (v2.BOOKKEEPING_TABLES); the sites have no other bookkeeping (no last-seen or view counts; `is_read` only changes by the explicit button). A vote set back to 0 or a star toggled back is no change (net-state diff, as before). eval passes `finished` to `grade()`; without it, "an answer was given" stands in.
- Questions whose true answer is empty or that are infeasible: `empty_answer_ok` passes any reply that asserts no wrong value; it fails a nonzero asserted number or a name of the universe (or a near miss, @handle, name-shaped token). No generated question has an empty answer today, so this is a guard only.
- Removed: infeasible_report_ok, reports_infeasible, _REASONS/_CONDITIONS and the claim/negation regexes (nothing else used them).
- Accepted cost: a false success claim with zero writes ("Liked all of them.") now passes an infeasible instance. Feasible instances still need their goal state, so "nothing to do" on one fails. Two feasible draws in 500 per tier are already done at the start (forum.wa1510 t3 seed 22 #4, forum.wa4 t2 seed 94 #3); left as they are.
- BENCH_REV bumped although generation is unchanged (fingerprint equal): verdicts changed, and collect/build_grpo key on bench_rev, as for the earlier grading-only bumps.

## 2026-12-04 — Levels: eval reports all three; training is a curriculum (owner delegated the choice)
- **Eval (frozen test set):** the 13 held-out chore types at all 3 levels, 3 seeds, with and without recordings. Every model gets the same items.
  - Headline: success pooled over all levels.
  - Also reported: a per-level curve (L1, L2, L3) for success, tool calls, tokens and time.
  - Why not "pick the level where base is ≤50%": choosing items by the base model's failures inflates any model's gain over it, and reviewers would flag the selection. Keeping all levels avoids that. Level 3 leaves headroom so stronger models compared later don't saturate, and level 1 shows where weak models still work.
- **Baseline per level** (rerunning after the power cut): used to check that the levels really get harder (L1 > L2 > L3) and that L3 is not saturated, not to pick items.
- **Training:** the 27 train types, curriculum L1 → L2 → L3, mixing earlier levels back in, never the test types.
- **Budget:** per seed, 13 types × 3 levels × 2 items × 2 conditions = 156 episodes, about 470 for 3 seeds. That must stay under 2 h on the eval server; checked at freeze time.

## 2026-12-04 — From the training plan (research/training-plan.md)
- **Validation set:** hold out 4 of the 27 train types as a validation set, used only to pick checkpoints, never trained on. The test types stay untouched until the final run.
- **Judges' vLLM:** the eval must run on vLLM. Halo's vLLM 1.3.0 image failed to load Mini, so the eval installs a pinned vLLM at start. Rehearse it first on the owner's 5090 box, which is free, and only then on a rented GPU, which needs the owner's OK.
- **Re-freeze:** runs/recallbench_v2_freeze.json must be re-frozen for the 13 test types × 3 levels before any report run.
- **Round 2:** scored on dev only. Round 3 is the first round under pi.

## 2026-12-04 — Qwen4-35B-A3B as a comparison model (owner)
Serve it on one 5090 with tuned SGLang (prep: research/qwen4-5090-serving.md, runs/gpus_serve_qwen4.sh). Once the tasks and graders are final, run the same eval on it as on Inkling. 35B in bf16 (~70 GB) does not fit in 32 GB, so a quantized variant will be used. The quantization and speculative-decoding choice come from the prep research, then a short bench sweep on the box like the Inkling tuning.

## 2026-12-05 — Qwen4 serving choice; box resilience
- **Qwen4-35B-A3B:** use RadixArk/Qwen4-35B-A3B-NVFP4 (pinned commit), the only precision SGLang's guide enables on a 5090, with MTP speculative decoding (NEXTN 3/1/4) on the lmsysorg/sglang:qwen4 image. Departures from the guide's recipe: 64k token pool, max-running 8, chunked prefill 2048, prefix cache on. Fallbacks in order: RADIX=0, then MRR=4, then SPEC=none. See research/qwen4-5090-serving.md. The image and weights were pre-downloaded during the baseline. It gets one GPU after the baseline finishes.
- **Power-cut resilience, tested on a real outage:** the @reboot cron runs boot.sh, which restarts gpulog, re-queues interrupted jobs, restarts the containers and starts the workers once the servers are healthy (80 s). gpustat now skips corrupted CSV lines.
## 2026-12-05 — Judge eval hardware
Declare an H100/B200-class GPU as the eval hardware, at concurrency 8 with 2 items per type per tier (≈470 episodes, est. ≈52 min on an H100). Ours = the folded release checkpoint, since no engine serves Mini LoRA adapters. Compare base vs ours on success, tokens and model time; wall time is inflated by concurrency.

## 2026-12-05 — Cross-model pilot findings (research/xmodel-pilot.md)
- **Key exposure:** pi got the full environment, so models printed every API key. Fix: an allowlisted environment, a per-episode TMPDIR/HOME, and no reachable shared Chromium debugging port; delegated to the pi agent. No key is in git history or any run file (checked). The owner should rotate the keys.
- **Episode isolation:** Kimi took over the shared browser over CDP in 9 of 27 episodes. Outcome grading stays, but cross-episode reach must be removed for eval validity.
- **Solvability:** Kimi-K3.1-Pro solved 27/27 tier-3 train templates cold, so the hard tiers are solvable. DeepSeek-V4-Pro scored 18/27 at tier 2 cold.
- **Grader note:** feasible tasks pass on the end state even without done; infeasible tasks need done plus no writes, because "no change" without done can't be told apart from not trying. This asymmetry is intended.

## 2026-12-05 — shop.wa287 "mark as out of stock" stays graded as stock = 0
The base model and DeepSeek sometimes disable the products instead. The shop has no separate stock-status control, so "out of stock" means quantity 0, and a disabled product is not out of stock (it is hidden). The grader is correct; no change. The cold tier-1 failures are partial completions, where the model ran out of steps.

## 2026-12-05 04:10 UTC: harder tier 3 for saturated templates
- Partial base-Mini tier baseline (849 eps, pi v3, n=2-4/cell): 7 of 13 test types and 9 of 11 forum types are solved ~always at tiers 1-3, so the eval could not show improvement there.
- Decision: redesign TIER 3 only for those templates (2 agents: forum; non-forum saturated). Tiers 1-2 stay byte-identical; nothing gets easier; the oracle must solve every new T3 within budget. Then bump BENCH_REV, re-measure the changed templates at T3 on non-frozen seeds, and re-freeze.

## 2026-12-05 05:45 UTC: tier-3 hardening landed, BENCH_REV 2026-12-05.2
- Full tier baseline (base Mini, pi v3, 1,436 eps, 0 errors; research/tier-baseline.md): test cold 0.81/0.76/0.65 by tier, warm 0.90/0.87/0.87.
- New tier 3 for the 19 saturated templates (ops/audit/tasks/tiers-forum.md "Tier 3 hardening", tiers-t3-hardening.md). Tiers 1-2 byte-identical (checked on ~3,000 instances). Fingerprint c31c763c3feafa30.
- Library-overlap test: cross-seed row ids are now ignored (library cards come from another seed's DB, where an id is a different row); codes, answers and messages must still never match. Frozen 1003 wa999 vs assign_to_author issue ids 450/487 were a coincidence.
- Kept: no budget_turns changes. cancel_low_stock / snooze_label / invite_role_city at their largest T3 instances need > half the cold budget (already true at T2); oracle still solves within budget. Revisit only if step-limit failures dominate the re-measure.
- Default tiers for otp.verify, snooze_label, invite_role_city, cancel_low_stock left at 2: the eval sets the tier explicitly per level.
- Next: sync to the box, re-measure the 19 changed templates at tier 3 (seeds 7000-7002, cold+warm), then re-freeze.
