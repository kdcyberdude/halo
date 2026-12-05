# Training plan, Dec 5–13 (forward plan for the RL phase)

Written 2026-12-04 20:30 UTC (21:30 CET), for owner review. This is a plan only: nothing here has been launched.
Sources are cited inline. Numbers marked *guess* are not measured yet.

## 0. Where we stand

- **Rounds so far.** GRPO round 1 had no effect. On 104 dev tasks (B200), warm success was 78% → 77% and fast success
  43% → 45%; paired wins and losses were 11/12 (`ops/decisions.md`, 12:03 UTC). Round 2 trained for 200 steps, 50 min
  on one B200, about $6.3 (`runs/_train_v2r2.log`, `runs/configs/grpo-v2-r2.yaml`). It has not been scored.
- **Round 2 was trained in another setup.** It used the old Python harness, the hinted prompt, warm-only rollouts and
  pre-tier tasks. The eval is now pi with its default prompt, a 32k window, compaction at 16k, and L1–L3 levels
  (`research/pi-harness.md`, `ops/decisions.md` "Levels"). Expect little transfer. Round 2 tells us whether the
  `--fast` reward moved turns at all. It is not a candidate for the final model.
- **Spend.** Modal metered **$130.38**, all from credits (`modal billing summary`, run today). Nebius is ≈$20,
  Mistral $28.21, and HF ≈$9 (`ops/ledger.md`). That makes **≈$188 of ≈$570**.
  - GPU money left: Modal ≈$70–100 (it depends on whether the $30 Starter credit applies; *check the Modal billing
    page*) and HF $147.86.
  - Modal credits, not the total budget, are the binding limit for B200 training.
- **Box.** The 5090 box did not answer ssh at 20:28 UTC ("Host is down"), most likely another power cut. The
  tier-baseline rerun after the earlier cut is unconfirmed (`ops/decisions.md` "Levels").
- **Stale freeze file.** `runs/recallbench_v2_freeze.json` still says `bench_rev 2026-12-04.2`, 5 per template and a
  "warm fast_success" headline. The owner's later decisions differ: pooled success over all levels; 13 types × 3 levels
  × 2 items × 2 conditions = 156 episodes per seed; cost metrics reported separately. It must be re-frozen before any
  report run.

## 1. Timeline (UTC; deadline Dec 13 22:59)

Each step lists inputs → outputs, the gate, and **[OK]** where the owner must approve.

| When | Step | Inputs → outputs | Go/no-go gate |
|---|---|---|---|
| Dec 5 AM | **S1 Freeze the setup** | pi harness v3, tiers, graders, BENCH_REV → new `recallbench_v2_freeze.json` (levels, 2 items, pooled-success headline, eval temperature, harness_rev) | Full test suite green; oracle passes every tier; tier baseline shows L1 > L2 > L3 on train types with L3 not saturated and not at 0. **[OK] setup frozen.** |
| Dec 5 PM | **S2 Score round 2 on dev** (5090s, free) | base, r1 and r2 on train types, seed 7100, 3 levels × 2 items × 2 conditions = 324 episodes per model, c=4 → `runs/dev_pi/*` plus a trace study (`ops/audit/`) | r2 vs base: turns or tokens down ≥10% at equal success → evidence the speed reward works. Otherwise the reward is redesigned (§4) before any new GPU spend. |
| Dec 5 PM | **S3 Build round 3 data path** | `collect --harness pi`, `build_grpo` with the §4 reward → dry run on 50 episodes | Rows ≤ 20k tokens; ≥40% of groups have a reward spread ≥ 0.05; the reward-hack scan (§4.4) is clean. **[OK] round 3 rollouts (free) and training (~$10).** |
| Dec 6 | **R3 rollouts + train** | base Mini, L1 70% / L2 30%, 8 per group (§2) → `data/grpo-pi-r3` → 1 B200 run (§3) → fold → dev | Training: no NaN, and dev success not lower by more than 4 pts. **Gain gate:** turns or tokens −10% or success +5 pts on dev, or on the held-out-type val set if approved (§2.4). |
| Dec 7 | **R4 rollouts + train** (from the R3 merge) | L1 20 / L2 50 / L3 30 → `grpo-pi-r4` → B200 → dev | Same gate vs R3 and vs base. If R3 and R4 both fail the gate, switch to the fallback (§2.3 RFT) **[OK]**. |
| Dec 8 | **R5 or RFT fallback** | L1 10 / L2 30 / L3 60, or one RFT round | **Training freeze Dec 8 23:00.** Final pick by dev/val only, written in `ops/decisions.md` *before* the test run. **[OK] final checkpoint.** |
| Dec 9 | **Final eval** (5090s) | frozen test, seeds 1001–1003, base + ours, c=4 for success plus a c=1 timing subset; general check | Within-noise agreement between two base runs; results logged once, no reruns. |
| Dec 9–10 | **Judge-path rehearsal** | clean checkout → one command on the declared GPU with the pinned vLLM patch | Under 2 h eval, under 30 min setup, numbers within noise of the Dec 9 final eval. **[OK] ~$10 rented GPU** (outside the "B200 for training only" rule). |
| Dec 10 | Reserve released; API model comparisons (Nebius/Mistral) | same test set → comparison table | Spend ≤ $45 of Nebius/Mistral. |
| Dec 10–11 | Uploads, figures, writeup, demo video | HF model, data and traces; plots (§6) | HF storage fixed (**NEEDS USER**). |
| Dec 12 | Freeze, public fork, `submission.yaml` | — | trufflehog clean. **[OK] flip HF public, `final_review: true`, X post.** |
| Dec 13 | Buffer only. Submit by 18:00 UTC (5 h margin). | | |

Buffers: Dec 8 is a half-day slack for one failed round, Dec 10 for the rehearsal fix, and Dec 13 is empty. If the
box loses more than 12 h, drop R5 (§5).

## 2. Data plan

### 2.1 Rollouts per round

- **Group.** 8 rollouts of the same task with the same store contents (owner: groups of 8). Temperature 1.0, as in the
  tier baseline (`runs/gpubox/baseline_tiers.sh`).
- **Store condition.** Per task, a coin flip between an empty store and a store with the sibling's recordings. Both
  are realistic; the model picks its route (owner: no cold/warm split in the claim). A group never mixes conditions.
- **Per round.** 27 train types × 2 active tiers × 5 tasks × 8 rollouts = **2,160 episodes**, about 270 groups.
  R4 and R5 use three tiers with 3–4 tasks each, again about 2,200 episodes.
- **Expected yield.** From the self-play groups of 4: 60% were all-success and 12% all-fail; only 28% had mixed
  success (`research/trace-analysis-base.md` Q4). With 8 samples and a graded cost term, most all-success groups
  still carry signal.
  - Plan for about 65% of groups kept, i.e. **~1,400 completions** per round (*guess*).
  - All-fail groups are dropped: their advantage is zero under the flat-zero failure rule.
- **Seeds.** Use 5000+ for rollouts, 7100+ for dev, and never 1001–1003.

### 2.2 Time on the 5090 box

- **Old Python harness.** About 742 episodes per hour per GPU at concurrency 4 under config H
  (`ops/decisions.md` "5090 serving config H"), i.e. about 19 s of wall time per episode.
- **pi episodes** in the latest baseline took 4–40 s. pi adds:
  - ~1.6k tokens of extra fixed prompt (3,294 vs 1,702);
  - compaction calls;
  - longer L2/L3 tasks;
  - bash `recall fetch` loops that return raw HTML (cold prompt tokens 140k vs 149k in Python, warm 43k vs 27k;
    `research/pi-harness.md`).
- **Planning rate: 250 episodes per hour per GPU** (a third of the Python rate; the plausible range is 250–480).
  - With 3 GPUs at 85% uptime: **~640/h**, so one round of rollouts is about **3.5 h**. The dev check
    (3 models × 324 episodes) is about 1.5 h.
  - Measure the real rate in the first hour of S2 and re-plan. If it is above 400, add a 4th task per tier rather
    than more rounds.

### 2.3 SFT warm-up on our own successes (rejection sampling)? Recommendation: not by default; keep it as the fallback

**For.**
- It is on-policy data (the model's own fastest successes), so there is no teacher-style mismatch. That mismatch is
  what sank SFT v1, and the Halo multi-message masking bug made it worse (fixed in 2aaf9d89; `ops/decisions.md`).
- Filtered behaviour cloning is RL with a 0/1 reward (expert iteration), so it can be argued as consistent with
  "pure RL".
- It is cheap: about 1 B200-hour on rows we already collect.
- It directly teaches the habits RL rounds 1–2 failed to move: batching, calling done right after replays, no
  re-reads.

**Against.**
- The owner prefers pure RL.
- SFT has hurt every time we measured it (SFT v1: cold 81 → 59%; v2: 81 → 69%).
- Cloning the fastest success collapses diversity, so later GRPO groups have less spread.
- It adds a stage to explain, evaluate and reproduce.
- It raises general-check risk more than a small-LR GRPO does.

**Decision rule.** Run it only if R3 and R4 both miss the gain gate. Use the shortest successful rollout per group,
on L2/L3, with no teacher rows. Needs **[OK]**.

### 2.4 Validation without touching test (proposal, needs [OK])

Hold out 4 of the 27 train types (one per site, e.g. `forge.wa330.follow`, `forum.wa19.post_in_forums`,
`mail.real_gomail21.snooze_label`, `shop.wa284.tracking`) as a val set for checkpoint choice.

- Today every dev check is on types we train on, so it cannot detect overfitting to types. The test is 13 unseen
  types.
- Cost: 15% less training variety. If not approved, choose by dev and say so in the writeup.

## 3. Training compute (Modal B200)

- **Measured.** Round 2 took 1,595 completions (≤16k tokens), 200 steps, batch 1 × grad-accum 8, LoRA r32 on
  attention, in 3,028 s (0.53 completions/s ≈ **1,900 completions per B200-hour**; `runs/_train_v2r2.log`).
  - Halo documents no Mini offline-GRPO throughput on B200. Its Inkling-2 page has only SFT memory figures on
    H200 and B300 EP2 async numbers (`halo-private/agent-docs/models/inkling2.md`). We use our own measurement.
- **Per run.** About 1,400 completions → 0.75 h of training, plus about 0.35 h of image pull, model load, save and
  merge. That is **~1.1 B200-hours ≈ $8–9** at the metered $7.49/h (B200 plus the CPU/RAM it was given;
  `ops/decisions.md` "Serving speed"). Folding runs on CPU (< $0.5).
- **Row length.** pi compacts at 16k, and build_grpo trains the first segment, so rows are ≤ ~17k tokens. Set
  `max_prompt_length + max_completion_length` = 20k: it fits on a B200 (about 28k is the ceiling, GOAL §2).
- **Budget.**

  | Item | GPU-h | $ |
  |---|---|---|
  | R3, R4, R5 training | 3.3 | 25 |
  | One failed/repeated run | 1.1 | 9 |
  | RFT fallback (if used, replaces R5) | (1.0) | (0) |
  | Judge-path rehearsal, 1 B200 or RTX PRO 6000 | 2.5 | 10–19 |
  | **Planned total** | **≈7** | **≈45–55** |
  | **Reserve until Dec 10** (20% of Modal+HF ≈ $250) | | **$50** |

  - This fits in Modal's remaining $70–100 with the reserve held on HF credits.
  - HF Jobs offers H200 (141 GB, ~18–20k-token rows), not B200 (`notion/compute.md`). The HF H200 price and the
    Halo image on HF Jobs are *unverified*. Check them before HF is needed.
- **Hyperparameters, round 3.** Start from base, with a fresh LoRA r32 each round on the previous merge (as in R2).
  Keep z_norm and loss `grpo`, 1 epoch, kl_beta 0. Raise the LR from 2e-5 to **4e-5**.
  - Why: R1 and R2 moved only first-turn habits (`ops/audit/behaviour.md`) and R2's mean train loss was 0.0013.
  - The higher LR is a *guess*. Guard it: abort if mean |Δlogprob| on held rows is more than 3× R2's, or if dev
    success drops more than 4 pts.

## 4. Reward design

### 4.1 Formula, per episode

- A failure gets **R = 0**, with no speed credit (`ops/decisions.md` 13:00).
- A success gets **R = 1 + 0.5·S**, where S ∈ [0, 1] is a cost score:

  `S = 0.45·(1 − turns/B) + 0.25·(1 − gen_tokens/G) + 0.15·(1 − tool_calls/C) + 0.15·(1 − model_time/T)`

  Each term is clipped to [0, 1], and the success bonus is never smaller than any speed gain.
  - B, G, C and T are the base model's 90th-percentile values for that type × tier, from the tier baseline. They
    are fixed per round, so every term is scaled per template and the levels are comparable.
  - **Turns** (sequential model calls) get the largest weight. Time is mostly turns × decode
    (`research/trace-analysis-base.md`: wall time ≈ model time, browser < 1%).
  - **Tool calls** get a small weight, because penalising calls also punishes batching, which is good for speed
    (same file, Q4).
  - **Time** uses model time, not wall time, because wall time at c=4 is inflated by queueing (1.7×).
  - **gen_tokens** include reasoning (server-reported in pi).
- **Shaping.** −0.05 per invalid tool call or replay 4xx, capped at −0.2, on successes only.

### 4.2 Why the shape

R1's turn penalty of 0.03 per turn separated a 5-turn and a 9-turn success by 0.12, which is within noise. R2's
`--fast 0.3` was a step, with no credit for being faster below par. A graded S worth up to 0.5 gives about 0.25 of
spread between a clean and a slow success within a group, and z_norm turns that into a clear advantage.

### 4.3 Curriculum

- **Tier shares:** R3 L1 70 / L2 30; R4 20 / 50 / 30; R5 10 / 30 / 60.
- **Advance** a type to the next tier early when its rollout success is ≥ 80% with fewer than 25% mixed groups
  (too easy).
- **Hold** a type at its tier when its success is ≤ 10% (no signal). Its groups are dropped anyway.
- The reward is not scaled by tier. Tiers enter only through the sampling share and the per-tier references.

### 4.4 Anti-reward-hacking checks (a script over every rollout batch, before build_grpo)

1. **Infeasible abuse.** A no-write `done` passes infeasible instances, and "Liked all of them" on an infeasible
   instance is an accepted pass (`ops/decisions.md` 2026-12-05 grader). Track the rate of status=infeasible or of
   zero-write `done` on feasible instances.
   - Alarm if it rises more than 5 pts over base. Infeasible instances are about 10% of instances.
2. **Environment escape.** pi's bash is unsandboxed. Grep the trajectories for `.sqlite`, `recall_agent/`,
   `/alex/halo`, `grade`, `oracle`, `ps`/`netstat`, or ports other than the episode's sites.
   - Any hit means the episode gets R = 0 and the run is investigated. This is the highest-impact hack, and it is
     cheap to check.
3. **Collateral writes** per episode (the grader already fails them; watch the trend).
4. **Ending without `done`.** Rate of success graded without `done` or with `text_done`. Trace analysis found
   120 "successes" that looped to max turns.
5. **Degenerate answers.** Answer length near 0, the same answer across a group, or hedged numbers (number parser
   returns None).
6. **Calibration.** Every round, compare the rollout success by tier with the dev eval success by tier. Gaps over
   10 pts mean the reward or grader is being gamed on train instances.
7. **Manual sample.** A trace-study subagent reads 30 random top-reward episodes per round
   (`ops/audit/round-N.md`; the owner's practice).
8. *Optional:* the White Circle policy check (hallucinated success, destructive action) as an audit, not a reward
   term. About 2,000 × $0.0025 = $5 per round.

## 5. Risk register

L = likelihood and I = impact, each high/medium/low (H/M/L).

| # | Risk | L | I | Early signal | Pre-planned response |
|---|---|---|---|---|---|
| 1 | The 5090 box loses power (down at 20:28 UTC today) | H | H | Monitor alert; ssh "Host is down" | gq.py resumes at boot. Rollouts are chunked per template so partial rounds are usable. More than 12 h lost: drop R5. More than 24 h: use the Dec 8 slack. Mini is not on any token API, so dev scoring has no free substitute. Ask the owner about a short rented eval GPU. |
| 2 | Modal B200 capacity or queueing | M | M | Container pending > 15 min | Fall back to H200 on HF Jobs (rows ≤ 18k: set the cap to 17k) or B300 on Modal. Keep runs ≤ 1.5 h. |
| 3 | Modal credits run out (≈$70–100 left) | M | H | `modal billing summary` at each check-in | Training only on Modal. Rehearsal on HF. Ask in `#support`. RFT instead of R5. |
| 4 | The LoRA does not improve (R1 precedent) | H | H | Dev turns and tokens flat after R3 | §4 reward and higher LR. Then RFT (§2.3). Last resort: submit base + recall tooling + an honest negative result, with efficiency coming from the tools (GOAL §10). |
| 5 | Reward hacking (infeasible claims, env escape) | M | H | §4.4 scan alarms | Zero the episode reward, patch grader or harness, bump BENCH_REV, re-collect only the affected types. |
| 6 | Eval/train drift (harness_rev, BENCH_REV, temperature, prompt) | M | H | harness_rev or bench_rev mismatch in rows | build_grpo refuses mixed revs. Re-freeze once (S1); no harness edits after Dec 6 without [OK]. |
| 7 | Serving drift: SGLang on the 5090s vs vLLM for the judges | H | H | Base success differs > 6 pts between servers | Rehearsal (Dec 9–10). Report both. The headline is from the judge path. |
| 8 | Halo's vLLM 1.3.0 image cannot serve Mini (`inkling2_loop` unknown, R3) | H (known) | H | Already observed | Pinned `pip install` of a vLLM build with Inkling 2 at eval start (FAQ allows it). Test it in the rehearsal. If it fails, ask in Discord `#halo` by Dec 9. |
| 9 | Eval exceeds 2 h on the judges' GPU (470 pi episodes per model) | M | H | Rehearsal wall time | Run seeds as parallel processes, c=8. Declare a B200 in `run.hardware`. Cut to 1 item for L1 only if needed (documented). |
| 10 | pi harness bugs (aborts during compaction, nudge loops, `requests.jsonl` mismatch) | M | M | `error` end class > 3%; pairing failures in model_calls | Drop affected rows (already done for some). Fix before S1, never after. |
| 11 | Context overflow (25k + 8k > 32k seen) or long-episode credit loss | M | M | HTTP 400s; share of compacted episodes | 16k-char tool-result cut (v3). GRPO trains the first segment only; report the coverage. |
| 12 | Recall replay breaks on L2/L3 (filters, pagination, CSRF, new endpoints) | M | H | Replay 4xx rate by tier; "unknown param" errors | Trace study after S2. Grader and harness fixes only (owner rule: never make tasks easier). |
| 13 | Dev/test noise hides real gains (±6 pts per 60-task cell) | H | M | Two base runs disagree | Report paired wins/losses and bootstrap CIs. Rely on cost metrics (lower variance). Pool levels. |
| 14 | General-capability regression | L | H | IFEval/GSM8K/BFCL slice drops > 2 pts | Attention-only LoRA, 1 epoch. Pick an earlier round. Mix 10% general tool-use rows into the RFT fallback. |
| 15 | HF private storage full (1,274 of 100 GB) | H (now) | H | Upload 403 | **NEEDS USER:** free space or PRO. Fallback: upload directly as public on Dec 12 after [OK]; keep Modal volumes as the mirror. |
| 16 | Submission rule violations: file > 10 MB, secrets in history, text aimed at reviewers, OpenAI outputs in training | M | H (DQ) | Pre-push hook, trufflehog | Run a checklist script Dec 11. Only Mini self-rollouts are training data from now on (no teachers, no OpenAI). |
| 17 | Contamination (sibling recordings share rows with test tasks) | L | M | Contamination checker on the frozen set | Already mitigated (siblings on another seed). Run the checker on the final training set. |
| 18 | Fold/merge fidelity (folded LoRA vs Halo merge) | L | M | Max rel err > 1%; dev drop after fold | Existing check (0.2% on sft-v0). Run it on each round. |
| 19 | Deadline confusion (the branch says Dec 10) | L | H | — | Owner confirmed Dec 13. Still have a complete submission pushed by Dec 12 evening. |

## 6. Showcase plan

Every number comes from logged runs, on the frozen test set, 3 seeds, mean ± std, with paired wins and losses.

1. **Main table.** Base vs ours: success (pooled), tool calls, tokens (in/out, of which reasoning), time (model and
   tool), per episode.
2. **Per-level curves.** L1, L2 and L3 on the x-axis; success and each cost metric as lines for base and ours.
   This shows where the gain comes from, and that L3 still has headroom.
3. **Cost/speed Pareto.** x = median time (or tokens) per solved chore, y = success. One point per model: base, R3,
   R4, final, and the API models (DeepSeek Flash, GLM-5.3 and Mistral Medium via Nebius/Mistral; Dec 10). Iso-cost
   lines.
4. **Empty store vs recordings (step 1 vs step 2).** The chain eval: step-2/step-1 ratio of calls, tokens and time,
   base vs ours. "Learns once, then direct" in one figure.
5. **Learning curves across rounds.** Rollout success, turns, tokens and the share of episodes using replay, per
   tier, for base → R3 → R4 → R5 (offline GRPO has no in-run reward curve, so the curve is per round). Add the reward
   spread and the fraction of groups kept.
6. **Behaviour shift.** Turns where the first replay happens, calls per turn (batching), re-reads after
   `check_passed`, verification turns. From the §4.4/trace scripts.
7. **Trace examples.** Three side-by-side traces (base vs ours, same task): a bulk chore done by replay batching, a
   case where ours falls back to the browser correctly, and a failure we still have. Collapsed reasoning, timing bar.
8. **Honesty panels.** The general check table, the R1 null result, the noise floor (two base runs), the failure
   taxonomy.

Comparisons: base vs ours on the judge path (headline); on the 5090 path (time); API models as context only (on the
same pi harness and prompt). WebArena-Verified stays out unless time is left (GOAL §9 item 7).

## 7. Next 15 actions (priority order)

| # | Action | Duration | Depends on |
|---|---|---|---|
| 1 | Confirm the box is back. Check that gq.py resumed and the monitor is green. Note the outage in `ops/status.md` | 15 min | power |
| 2 | Finish the tier baseline on train types (all 3 levels, seed 7000). Check L1 > L2 > L3 | 3 h on box | 1 |
| 3 | Re-freeze `runs/recallbench_v2_freeze.json`: levels, 2 items, pooled headline, eval temperature, harness_rev, new BENCH_REV. **[OK]** | 1 h | 2 |
| 4 | Get round 2's weights onto the box: finish the re-download and fold, check the fold error | 1 h | 1 |
| 5 | S2 dev scoring: base, R1, R2 under pi (324 episodes each), then a trace study → `ops/audit/r2-pi.md` | 2 h box + 1 h read | 3, 4 |
| 6 | Implement the §4 reward in build_grpo (graded S, per-type-tier refs from item 2) with unit tests | 2 h | 2 |
| 7 | Write the §4.4 reward-hack scan script and run it on existing rollouts | 1.5 h | — |
| 8 | Owner decisions batch: round 3 go, LR 4e-5, val hold-out (§2.4), RFT-as-fallback, pi default tools yes/no | 15 min owner | 5, 6, 7 |
| 9 | R3 rollouts (2,160 episodes) → build_grpo (20k cap) → stats | 3.5 h box | 8 |
| 10 | R3 B200 training (~1.1 h, ~$9) → fold → dev and val | 2.5 h | 9 |
| 11 | Judge-path spike on the 5090: pinned pip vLLM with Inkling 2 serving the folded checkpoint from a clean checkout | 2 h | 4 (parallel to 9) |
| 12 | R4 rollouts + training (or RFT if R3 fails the gate) | 6 h | 10 |
| 13 | General-check script (small IFEval/GSM8K/BFCL slices) on the 5090s, base first | 2 h | parallel |
| 14 | Final pick written in decisions → final 3-seed test eval + c=1 timing subset + chain eval | 4 h box | 12 |
| 15 | Figures 1–8 (§6) from the result files, then the API-model comparison runs | 4 h | 14 |

Unsure: the real pi episode rate on L2/L3; whether a 4e-5 LR is safe; the HF H200 price; whether a pip-installed vLLM
for Inkling 2 fits the 30-minute setup budget; whether the $30 Modal Starter credit is on top of $200.
