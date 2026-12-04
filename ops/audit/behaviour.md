# Behaviour study: web agents across models and RL stages

Date: 2026-12-04. Scope: how and why each model acts as it does (strategy, habits, drift with training).
Not covered here: grader vs model fault (failures-dev4.md) and par / turn-limit fairness (speed-par audit).
Scripts: `ops/audit/behaviour_scripts/` (run with `uv run --no-project python <script>` from the repo root;
`feat.py` holds the per-episode feature extractor, `show.py` prints a trace).

## Data and method

| set | model | tasks | card store (warm) | decoding |
|---|---|---|---|---|
| dev4 base / grpo1 | Mini base, Mini after RL round 1 | 26 train templates x 4, cold + warm (208 each) | ~36 cards (lived-in) | temp 0, B200 + DSpark |
| dev2 base / grpo1 | same | 26 x 2 (104 each) | ~36 | temp 0, RTX PRO 6000 |
| v2cal (A) | Mini base vs DeepSeek V4.1 Flash | 20 train + 10 test templates, 70 per condition | 1-3 cards (sibling only) | temp 0 |
| chore (B) | Mini base vs DeepSeek vs GLM-5.3 | 6 train + 4 test chore templates, 24 per condition | ~36 | temp 0 |
| r1 self-play | Mini base | 20 templates, 200 tasks x 4 samples, warm (800) | 28-30 | temp 0.8 |
| r2 self-play | Mini round 1 | 26 templates, 520 tasks x 4, warm (2,080) | 34-39 | temp 0.8, B200 + DSpark |

- Matched comparisons: DeepSeek's v2cal warm runs had a 1-3 card store, dev4 a 36-card store, so Mini vs DeepSeek uses
  `modal_v2cal-base` (same tasks, same store). Store size barely matters: on the same 40 warm tasks Mini scores 0.80 with
  2 cards and 0.85 with 36; the first lookup already holds the card that ends up being replayed in 97-100% of episodes.
- Mini's reasoning is not in the traces: vLLM runs with `--reasoning-parser inkling` and `agent.py` keeps only
  `msg.content` and tool calls. Visible text is 3% (cold) to 10-20% (warm) of Mini's completion tokens. So Mini's
  "planning" can only be read from its actions. DeepSeek and GLM also write little visible text (9-28% of tokens).
- Noise: decisions.md measured ±6 points per 60-task cell. DeepSeek/GLM cells are 24-70 episodes. Differences under
  ~10 points in success are not findings. Behaviour rates (per turn, per call) are steadier than success rates.
- "Fast" for DeepSeek v2cal runs (no fast_success field) is recomputed as success with n_turns <= budget//2+1.

---

## Q1. Strategy profile per model and condition

### 1a. What the agents do (per episode; turn shares are the share of turns that contain at least one call of that kind)

| set | n | success | fast | turns | 1st = lookup | 1st = snapshot | lookup turns | replay turns | browse turns | python turns | lookups/ep |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A Mini base, cold | 70 | 0.56 | 0 | 19.7 | 0.90 | 0.06 | 0.06 | 0 | 0.88 | 0.00 | 1.0 |
| A DeepSeek, cold | 70 | 0.66 | 0 | 20.4 | 0.83 | 0.17 | 0.07 | 0 | 0.92 | 0.00 | 1.2 |
| B Mini base, cold | 24 | 0.33 | 0 | 24.5 | 0.88 | 0.12 | 0.06 | 0 | 0.92 | 0.02 | 1.6 |
| B DeepSeek, cold | 24 | 0.21 | 0 | 24.8 | 0.54 | 0.46 | 0.06 | 0 | 0.93 | 0.02 | 1.7 |
| B GLM, cold | 24 | 0.54 | 0.08 | 23.3 | 0.67 | 0.33 | 0.07 | 0 | 0.91 | 0.03 | 1.9 |
| C dev4 base, cold | 104 | 0.42 | 0 | 21.0 | 0.95 | 0.05 | 0.07 | 0 | 0.92 | 0.01 | 1.3 |
| C dev4 grpo1, cold | 104 | 0.41 | 0 | 20.4 | 0.98 | 0.02 | 0.07 | 0 | 0.92 | 0.01 | 1.3 |
| A Mini base, warm | 70 | 0.81 | 0.46 | 6.1 | 0.99 | 0.01 | 0.22 | 0.26 | 0.43 | 0.00 | 1.4 |
| A DeepSeek, warm | 70 | 0.90 | 0.59 | 5.5 | 0.84 | 0.16 | 0.20 | 0.29 | 0.44 | 0.00 | 1.2 |
| B Mini base, warm | 24 | 0.58 | 0.29 | 7.8 | 0.88 | 0.12 | 0.20 | 0.18 | 0.56 | 0.04 | 1.6 |
| B DeepSeek, warm | 24 | 0.71 | 0.33 | 7.5 | 0.58 | 0.42 | 0.14 | 0.20 | 0.65 | 0.04 | 1.3 |
| B GLM, warm | 24 | 0.79 | 0.42 | 6.7 | 0.75 | 0.25 | 0.17 | 0.21 | 0.53 | 0.04 | 1.8 |
| C dev4 base, warm | 104 | 0.78 | 0.43 | 6.2 | 0.98 | 0.02 | 0.22 | 0.26 | 0.42 | 0.01 | 1.4 |
| C dev4 grpo1, warm | 104 | 0.77 | 0.45 | 6.1 | 1.00 | 0.00 | 0.24 | 0.27 | 0.40 | 0.01 | 1.5 |
| D r1 self-play (base) | 800 | 0.80 | 0.51 | 5.7 | 0.95 | 0.05 | 0.23 | 0.29 | 0.37 | 0.00 | 1.3 |
| D r2 self-play (round 1), same 20 templates | 1600 | 0.82 | 0.54 | 5.7 | 0.97 | 0.03 | 0.24 | 0.31 | 0.35 | 0.00 | 1.4 |

No episode's first call is browser_open. All models obey the system prompt's "call recall_lookup first", even
cold (where it always returns "no cards" and costs a turn). The strong models more often pair the lookup with a
snapshot in the same first turn (1b, 2b).

### 1b. Batching, reading, verification, python, errors

| set | calls/turn | multi-call turns | replays per replay turn | used replay | read before 1st mutation | browses after last replay (verify) | pages >= 2 read | python used | eps with a tool error | after error: same tool again / switch to browser |
|---|---|---|---|---|---|---|---|---|---|---|
| A Mini base, cold | 1.18 | 0.11 | - | - | - | - | 0.30 | 0.00 | 0.11 | 0.18 / 0.82 |
| A DeepSeek, cold | 1.26 | 0.18 | - | - | - | - | 0.31 | 0.11 | 0.14 | 0.08 / 0.83 |
| B GLM, cold | 1.51 | 0.31 | - | - | - | - | 0.42 | 0.33 | 0.17 | 0 / 1.00 |
| C dev4 base, cold | 1.26 | 0.13 | - | - | - | - | 0.39 | 0.06 | 0.14 | 0.04 / 0.83 |
| A Mini base, warm | 2.12 | 0.34 | 4.95 | 0.87 | 0.90 | 0.08 | 0.31 | 0.00 | 0.03 | (2 events) |
| A DeepSeek, warm | 2.35 | 0.50 | 4.77 | 0.90 | 0.91 | 0.07 | 0.34 | 0.01 | 0.03 | (3 events) |
| B Mini base, warm | 2.22 | 0.40 | 4.07 | 0.58 | 1.00 | 0.00 | 0.38 | 0.25 | 0.04 | (1 event) |
| B DeepSeek, warm | 2.57 | 0.64 | 5.46 | 0.62 | 1.00 | 0.00 | 0.46 | 0.21 | 0.04 | (1 event) |
| B GLM, warm | 3.04 | 0.69 | 6.57 | 0.67 | 1.00 | 0.00 | 0.33 | 0.25 | 0 | - |
| C dev4 base, warm | 2.22 | 0.39 | 5.02 | 0.82 | 0.82 | 0.09 | 0.38 | 0.08 | 0.00 | - |
| C dev4 grpo1, warm | 2.26 | 0.42 | 5.11 | 0.84 | 0.85 | 0.08 | 0.38 | 0.08 | 0.00 | - |
| D r1 | 2.32 | 0.37 | 5.27 | 0.91 | 0.83 | 0.09 | 0.26 | 0.04 | 0.02 | 0.53 / 0.16 |
| D r2 | 2.34 | 0.42 | 4.87 | 0.88 | 0.86 | 0.09 | 0.36 | 0.08 | 0.03 | 0.45 / 0.20 |

- Replays are batched: about 5 replays per replay turn for every model. Mini puts all mutations in one turn in
  92-97% of warm episodes with 2+ mutations; DeepSeek does so in 74%. Bulk batching is not where Mini lags.
- Checking a replay by browsing is rare (7-10%) and the same for all models. The prompt rule "check_passed means done"
  holds.
- Replay errors almost never happen (0-4% of warm episodes), so the benchmark barely tests error recovery after a
  replay. In cold, tool errors (5 s click/fill timeouts, refs that are gone) hit 11-29% of episodes. Every model
  usually moves on to a different browser action instead of retrying the same one.
- Python appears in 0-8% of Mini warm episodes and 21-33% on the chore tier for every model. It is almost always
  arithmetic: price x 1.15, averages, sums (shop.wca10160.total_completed 100%, upvote_above_avg 49%,
  adjust_price 46%).

### 1c. How episodes end, infeasible tasks, and token use

| set | failures | of which: turn limit | done but collateral | done but wrong or incomplete | infeasible: solved / n | completion tokens mean (median) | visible text chars |
|---|---|---|---|---|---|---|---|
| Mini base (A+B), warm | 23 | 0.96 | 0.04 | 0.00 | 2/4 | 1,500 (1,228) / 2,408 (1,855) | 51 |
| DeepSeek (A+B), warm | 14 | 0.64 | 0.14 | 0.21 | 3/4 | 1,317 (1,114) / 2,307 (1,719) | 127 |
| GLM (B), warm | 5 | 0.60 | 0.20 | 0.20 | 1/1 | 2,425 (1,697) | 262 |
| dev4 base, warm | 23 | 0.96 | 0.04 | 0 | 4/9 | 3,407 (1,379) | 55 |
| dev4 grpo1, warm | 24 | 0.88 | 0.12 | 0 | 2/9 | 2,790 (1,424) | 69 |
| dev4 base, cold | 60 | 0.95 | 0.02 | 0 | 4/9 | 12,982 (2,685) | 71 |
| r1 | 159 | 0.86 | 0.14 | 0.00 | 12/68 (18%) | 1,660 (1,295) | 44 |
| r2 | 368 | 0.86 | 0.11 | 0.02 | 60/160 (38%) | 2,128 (1,461) | 76 |

- **Mini does not give up and does not over-claim. It runs out of turns.** On feasible tasks no model ever called
  done saying the task is impossible (0 of 3,438 feasible episodes, broad phrase match). 88-96% of Mini's failures end at the turn limit without
  a done call. A third of DeepSeek's and GLM's warm failures end in a confident done that is wrong or touched other
  rows. The strong models commit; Mini keeps reading.
- **Infeasible tasks:** Mini keeps searching until the turn limit. In r1, 52 of 68 infeasible episodes ran out of
  turns, 12 were reported impossible and 3 changed data. After RL round 1 (r2): 60 of 160 reported, 96 ran out,
  none changed data, and correct reports took 6.7 turns (7.9 in r1). Trace (r2,
  network.real_networkin10.connect_n, "Connect with 7 new people who work at Falcon"): lookup, lookup again,
  replay `GET /people?q=Falcon Ventures` -> "No people found", then browser_open the same URL, type "Falcon",
  open /companies, /companies?q=Falcon, /people?q=Falcon&page=2 ... turn limit, no done.
- **Reasoning blowups at temperature 0 (dev4 only):** 25 of 208 dev4-base episodes (22 for grpo1) have turns that end
  with no tool call after long hidden reasoning ("Continue: call a tool" nudges). They use 70% of all dev4
  completion tokens (up to 137k per episode) and only 3-4 of them succeed. The same model at temperature 0.8 in r2
  self-play had 1 nudge in 2,080 episodes, and dev2 (RTX PRO 6000, no DSpark) had none. This looks like a greedy-decoding
  (or B200/DSpark) artifact of the eval setup, not a policy trait RL can see. It also explains dev4's very large mean
  completion tokens.

---

## Q2. What separates the strong models (DeepSeek, GLM) from Mini

On most templates there is no gap. Over 40 template x condition cells in the matched A+B comparisons, warm is tied on
28, DeepSeek ahead on 8 and Mini ahead on 4. Cold is tied on 24, DeepSeek ahead on 10 and Mini ahead on 6. The gap is
in a few read-heavy templates: shop.wa368.sku_units_left (warm 0/2 vs 2/2), shop.chore.cancel_low_stock (0/2 vs 2/2),
forum.wa27.edit_add_line (0/3 vs 3/3), shop.wa280.notify (dev4 Mini 1/4 vs DeepSeek 2/2), and network.chore.cofounders
(0/3 vs 2/3, GLM 3/3).
The habits below explain those gaps.

### 2a. Where warm turns go (successful episodes; turns per episode)

| set | n | turns | 1st turn is a lone lookup | lookup-only turns | turns with one read call only | turns with mutations | verify turns |
|---|---|---|---|---|---|---|---|
| Mini base, v2 | 57 | 5.63 | 0.58 | 0.88 | 2.25 | 0.89 | 0.04 |
| DeepSeek, v2 | 63 | 5.48 | 0.30 | 0.43 | 1.76 | 1.00 | 0.05 |
| Mini base, chore | 14 | 6.93 | 0.57 | 1.07 | 2.07 | 0.71 | 0 |
| DeepSeek, chore | 17 | 7.00 | 0.12 | 0.29 | 1.18 | 1.00 | 0 |
| GLM, chore | 19 | 6.32 | 0.00 | 0.68 | 1.26 | 0.74 | 0 |
| Mini, failures (dev4 base) | 23 | 8.30 | 0.39 | 0.87 | 5.30 | 0.13 | 0.13 |

Mini's extra turns come from two habits: a first turn that holds only `recall_lookup`, and reads issued one page or
one item per turn. Its failures are almost all serial reading. On average a failed episode spends 5.3 turns on a single
read each and reaches a mutation in only 13% of cases.

### 2b. Habit prevalence (share of episodes)

| habit | DeepSeek warm | GLM warm | Mini base warm (A+B) | Mini dev4 base / grpo1 | r1 / r2 self-play | DeepSeek cold | GLM cold | Mini cold |
|---|---|---|---|---|---|---|---|---|
| first turn has 2+ calls (lookup + snapshot/open) | 0.67 | 1.00 | 0.43 | 0.50 / 0.62 | 0.36 / 0.55 | 0.56 | 1.00 | 0.53 |
| any turn with 2+ browser_open | 0.44 | 0.88 | 0.35 | 0.30 / 0.24 | 0.22 / 0.25 | 0.56 | 0.92 | 0.64 |
| browser_open calls per open turn | 1.43-2.40 | 2.76-3.04 | 1.37-2.31 | 1.70 / 1.58 | 1.64 / 1.80 | | | |
| all mutations in one turn (2+ mutations) | 0.74 | 0.94 | 0.97 | 0.92 / 0.93 | 0.92 / 0.89 | | | |
| reads via a GET card replay | 0.35 | 0.33 | 0.43 | 0.42 / 0.42 | 0.42 / 0.51 | | | |
| python | 0.06 | 0.25 | 0.06 | 0.08 / 0.08 | 0.04 / 0.08 | 0.15 | 0.33 | 0.06 |
| share of browser_open that re-open a URL already read (cold) | | | | | | 0.13 | 0.15 | 0.28-0.34 |
| share of turns with visible text | 0.11-0.23 | 0.18 | 0.02-0.05 | 0.05 / 0.07 | 0.05 / 0.08 | 0.04-0.05 | 0.12 | 0.01 |
| browser_type + click share of browser calls (warm) | 0.03-0.07 | 0.03 | 0.08-0.14 | 0.11 / 0.06 | | | | |

What separates them, in order of effect on speed:

1. **Plan the reads, then read in parallel.** DeepSeek and GLM open the first turn with lookup plus a snapshot,
   build filtered URLs, and fetch several list pages at once. Mini reads one page per turn and drives the search UI.
   - Trace (shop.wa280.notify:900:0, warm, DeepSeek, success in 6 turns): turn 3 opens
     `/admin/orders?q=Nadia+Sousa&status=pending` and `...q=Rafael+Young&status=pending`, turn 4 opens three more,
     turn 5 makes 5 comment replays.
   - Same task, Mini (fail at the 8-turn limit): `browser_type e5 "Nadia Sousa"`, `browser_click e6`,
     `browser_type e5 "Rafael Young"`, `browser_click e6`, then `...q=Rafael+Young&page=2`, then
     `browser_type e5 "Jana Park"`, and the turns run out.
2. **Use what is known about the list.** On shop.wa368.sku_units_left ("SKU of the products that have 26 units
   left"), DeepSeek opens `?sort=qty`, then pages 3, 4 and 5 in one turn and answers in 4 turns. Mini opens
   `/admin/products`, then `?sort=qty`, then replays pages 2-3 by GET card, looks up again, then re-opens pages 2, 3
   and 4 one turn at a time, and runs out at 8 turns.
3. **Keep what was read.** In cold, 28-34% of Mini's browser_open calls re-open a URL it had already read (DeepSeek 13%,
   GLM 15%). Worst case (v2cal-base, network.real_networkin6.invite_role_city:900:1): `/people?q=Account+Executive&page=2`
   opened 6 times, pages 3 and 4 five times each. Old snapshots are compacted to a digest, and Mini's reasoning (its
   only memory) is dropped from the context. DeepSeek and GLM write short visible notes that survive compaction:
   "Newest 6 posts (by date): 118, 108, 117, 111, 113, 120. Now upvoting each." Mini almost never writes text
   (1-5% of turns).
4. **Commit.** The strong models call done more readily, wrong a third of the time (1c). Mini never calls done
   wrongly but runs out of turns. For the speed objective Mini's habit costs more: a turn-limit failure uses the whole
   budget.
5. **Not a difference:** replay batching (Mini is at least as good), lookup quality (first lookup hits the right card
   97-100% for all), verification rate (7-10% for all), reading a GET card versus the page.

### 2c. Which of these Mini already shows in some samples (learnable from its own best samples)

For each habit: the share of self-play tasks where at least one of the 4 samples shows it, and the share of
discordant pairs within a task (one sample has it, the other not, reward gap >= 0.02) in which the higher-reward
sample is the one with the habit. Above 0.5 means GRPO pushes the habit up.

| habit | r1: tasks with it | r1: P(winner has it) | r2: tasks with it | r2: P(winner has it) |
|---|---|---|---|---|
| first turn has 2+ calls | 0.70 | 0.65 | 0.82 | 0.66 |
| first turn is a lone lookup | 0.90 | 0.38 | 0.71 | 0.36 |
| more reads per read turn (pairs where both read >= 2) | | 0.72 | | 0.70 |
| fewer read calls in total | | 0.77 | | 0.78 |
| numeric notes in visible text (3+ numbers) | 0.18 | 0.61 | 0.24 | 0.64 |
| GET card replay for reading | 0.61 | 0.60 | 0.69 | 0.63 |
| all mutations in one turn | 0.74 | 0.92 | 0.67 | 0.81 |
| 2+ turns with a single read | 0.70 | 0.05 | 0.72 | 0.05 |
| 2+ lookups | 0.59 | 0.33 | 0.67 | 0.19 |
| browse after replay (verify) | 0.11 | 0.03 | 0.11 | 0.08 |
| browser only, no replay | 0.18 | 0.29 | 0.22 | 0.31 |
| a hand-built query URL (both samples browse) | | 0.33 | | 0.36 |
| calls done | 0.95 | 0.98 | 0.94 | 0.99 |

All of the strong models' speed habits (paired first turn, parallel reads, fewer reads, notes) appear in a large share
of Mini's own samples, and the reward already favours them. They are learnable without a teacher. One exception
follows from the confounds: hand-built query URLs lose within Mini groups (0.33-0.36). Most of Mini's are page scans
of `/network?page=N` (381 opens, 12% success) on the hardest network chores, so this measures task difficulty, not
the habit.

What the reward cannot teach from Mini's own samples: how to find targets on the hardest templates (cancel_low_stock,
invite_role_city, notify, connect_n), where Mini succeeds in 21-53% of r2 samples. Those need demonstrations
(DeepSeek or GLM traces) or harness help.

---

## Q3. Training drift: base vs round 1

### 3a. dev4, same 104 tasks, paired (round 1 minus base), 95% bootstrap CI

| cond | metric | base | change | CI |
|---|---|---|---|---|
| warm | success | 0.78 | -0.01 | [-0.10, +0.09] |
| warm | fast success | 0.43 | +0.02 | [-0.07, +0.11] |
| warm | turns | 6.15 | -0.11 | [-0.34, +0.12] |
| warm | **first turn has 2+ calls** | 0.50 | **+0.12** | **[+0.04, +0.19]** |
| warm | **lookups per episode** | 1.36 | **+0.16** | **[+0.03, +0.29]** |
| warm | browser calls | 4.29 | -0.41 | [-1.11, +0.21] |
| warm | completion tokens | 3,407 | -617 | [-2,403, +1,003] (heavy tail) |
| warm | visible text chars | 55 | +14 | [-14, +46] |
| warm | answer chars | 203 | +4 | [-26, +33] |
| cold | success | 0.42 | -0.01 | [-0.08, +0.06] |
| cold | **first turn has 2+ calls** | 0.55 | **+0.13** | **[+0.06, +0.21]** |
| cold | turns | 21.0 | -0.61 | [-1.46, +0.20] |
| cold | completion tokens | 12,982 | +1,456 | [-2,363, +5,232] |

### 3b. Self-play r1 (base) to r2 (round 1), 20 shared templates (template-balanced; different seeds and hardware)

| metric | r1 | r2 | change | templates up |
|---|---|---|---|---|
| success | 0.80 | 0.82 | +0.02 | 8/20 |
| fast success | 0.51 | 0.54 | +0.03 | 9/20 |
| turns | 5.73 | 5.69 | -0.04 | 8/20 |
| **first turn has 2+ calls** | 0.36 | 0.48 | **+0.12** | **18/20** |
| GET card replay used | 0.42 | 0.47 | +0.06 | 12/20 |
| any parallel reads | 0.22 | 0.19 | -0.03 | 6/20 |
| verify after replay | 0.10 | 0.11 | +0.01 | 8/20 |
| lookups | 1.33 | 1.37 | +0.04 | 10/20 |
| completion tokens | 1,660 | 1,782 | +122 | 11/20 |
| visible text chars | 44 | 61 | +16 | 11/20 |
| answer chars | 215 | 225 | +10 | 12/20 |
| infeasible reported correctly (9 templates with infeasible instances) | 0.22 | 0.29 | +0.07 | |
| feasible task claimed impossible | 0 | 0 | 0 | |

What changed after one RL round:
- **One habit moved clearly:** the first turn now pairs lookup with a snapshot or open (+12 points on dev4 warm and
  cold, 18 of 20 templates in self-play). This is the most common divergence point within groups (Q4), so it got the
  most signal.
- **Habits the reward favoured did not move:** fewer lookups (they went up on dev4, CI excludes 0), no runs of
  single-read turns (successes: 1.64 to 1.66 per episode), no verify after replay (10% to 11%), parallel reads (flat
  or down). Success, fast success and turns are unchanged. A slightly better first turn did not shorten episodes.
- **Infeasible handling improved in self-play** (18% to 38% of infeasible episodes reported correctly, 3 data-changing
  episodes to 0). On dev4 it went 4/9 to 2/9, too few to say.
- Visible text, answer length and token use rose slightly, within noise. No sign of answers getting shorter to game
  the token term.

### 3c. Does the reward rank the behaviours we want highest within a group?

Mostly yes. Table 2c shows the reward favours what we want: paired first turn, parallel and fewer reads, one
mutation turn, GET reads, calling done, no verification. The problems are in how the reward and the group building
weight the signal, plus three ways it can be gamed:

1. **All-fail groups rank a fast wrong done above an honest attempt that ran out of turns.** Failures are ranked only
   by the speed penalty. A wrong done in 6 turns (-0.20) beats running out at 8 turns (-0.25). With z-norm each such
   group pushes as hard as a success/failure group. There are 4 (r1) and 8 (r2) such groups. Example group (r2,
   "Notify Arjun Schmidt, Hugo Zimmer, ... in their most recent pending order"), top completion:
   `R=-0.201 turns=6 "Notified all six customers in their most recent pending order (first pending order in the admin
   orders list...)"`, which is wrong; the other three samples hit the turn limit (`R=-0.256 ... -0.271`). r1 has the
   same pattern on "Delete all Gymbo related emails": the top answer also deleted a look-alike sender ("Gymbo (Gymboo)").
   In 9 of the 12 all-fail groups the top completion is a done with a wrong result, and in 2 no sample called done.
   The last (r1, "Delete all Parcelo related emails", an infeasible instance) is the reverse case: the top answer was the right behaviour, "No
   Parcelo-related emails exist ... Nothing was deleted". The grader scored it `reported=False` because it did not use
   "not possible" wording. That happened to 1 r1 and 4 r2 infeasible episodes. Handed to the failure audit: right
   behaviour scored as failure becomes noise in the reward.
   This teaches committing to a wrong answer, the strong models' failure mode (1c). Mixed groups rank their failures
   among themselves the same way.
2. **z-norm gives tiny speed differences the same weight as success flips.** 85 of 118 r1 groups (72%) were
   all-success with a mean reward spread of 0.05, which is one or two turns. In r2, 249 of 401 groups (62%) were
   all-success, 139 of them split by the +0.3 fast bonus. After normalisation each pushes as hard as a group where one
   sample failed. This may be intended for speed, but it means most of the gradient is about one turn, mostly turn 0.
3. **The token term sees 3-20% of the tokens.** `generated_tokens()` counts visible content and tool-call JSON. Mini's
   hidden reasoning (80-97% of completion tokens) is neither penalised nor trained: GRPO completions are rendered
   without it. So the policy that was sampled (reason, then act) is not the sequence that is trained (act only). The
   token term mostly penalises visible notes, which help (P(winner) 0.61-0.64) and win anyway.
4. **Infeasible shortcut (risk, not yet seen):** a quick "This task is not possible" earns about 0.9 on infeasible
   instances (8% of r2 episodes). On a feasible task it is a failure, but a short failure, so it outranks an honest
   turn-limit failure (point 1). No feasible-task impossibility claims so far (0 of 3,438). Monitor it every round.
5. **The r1 length cap removed the slow tasks.** The 8k cap and the spread filter dropped 355 of 800 r1 episodes,
   including shop.wa368.sku_units_left 36/40 and network.real_networkin6.invite_role_city 34/40. Those are the slow,
   read-heavy templates where Mini trails DeepSeek. Dropped episodes had more failures (success 0.71 vs 0.87) and more
   infeasible instances (14% vs 4%). r2's 16k cap fixed this: what r2 drops is mostly trivially solved templates
   (cancel_orders 80/80, bio 80/80).

---

## Q4. Within-group variance in self-play: what RL learns from

### 4a. Group types

| | r1 raw tasks | r1 kept groups | r2 raw tasks | r2 kept groups |
|---|---|---|---|---|
| all samples succeed | 134 (67%) | 85 | 347 (67%) | 110 + 139 split by the fast bonus |
| mixed success | 50 (25%) | 29 | 145 (28%) | 144 |
| all fail | 16 (8%) | 4 | 28 (5%) | 8 |

### 4b. Best vs worst completion in kept groups (means)

| group type | turns best / worst | mutating replays | browser calls | lookups | read calls | calls done | answer chars |
|---|---|---|---|---|---|---|---|
| r1 mixed (29) | 5.8 / 7.2 | 4.6 / 2.2 | 3.1 / 7.0 | 1.3 / 1.3 | 5.6 / 8.5 | 0.97 / 0.10 | 298 / 37 |
| r1 all-success (85) | 4.7 / 6.3 | 7.1 / 7.0 | 1.6 / 3.3 | 1.1 / 1.5 | 3.0 / 4.7 | 1.00 / 0.98 | 253 / 277 |
| r2 mixed (144) | 6.6 / 8.1 | 5.6 / 2.6 | 5.2 / 8.5 | 1.6 / 2.1 | 8.2 / 10.9 | 0.91 / 0.12 | 316 / 41 |
| r2 all-success, fast split (139) | 4.8 / 7.0 | 5.9 / 6.0 | 2.0 / 3.4 | 1.2 / 1.8 | 3.4 / 5.2 | 1.00 / 0.94 | 265 / 271 |
| r2 all-success (110) | 5.1 / 6.4 | 6.8 / 6.9 | 2.5 / 3.3 | 1.3 / 1.9 | 5.0 / 6.1 | 1.00 / 0.95 | 307 / 320 |

### 4c. Where best and worst first diverge (call types of that turn: best | worst)

- Turn index of the first difference: r1 turn 0: 52, turn 1: 35, later: 31 (74% within the first two turns).
  r2 turn 0: 183, turn 1: 133, later: 85 (79%).
- Most common in r2 all-success groups: `lookup + browse | lookup` (62), the reverse (37), `browse | lookup` (28),
  `mutating replay | browse` (26), `GET replay | lookup` or `| browse` (37).
- Most common in r2 mixed groups: first-turn composition (55), `GET replay | browse` (19), `done | browse` (10).

Is the signal speed, correctness or noise?
- **Mixed groups (25-36% of groups) carry correctness, and it is about path choice.** The winner takes the replay
  path and finishes; the loser browses (2-3x more browser calls) until the turn limit (only 10-12% call done).
- **All-success groups (62-72%) carry speed, and it is real but shallow.** The winner saves 1.5-2 turns, almost all by
  making fewer reads and fewer lookups early. The cut is never by tokens alone: no kept all-success group has best and
  worst with the same turn count.
- **Noise:** the outcome comes from sampling at one or two early decisions (temperature 0.8), and the same task often
  goes both ways. That is usable signal. But GRPO scores the whole multi-turn completion with one advantage, so credit
  for a turn-4 choice is spread over all turns. Only the turn-0 choice, which comes right after the identical prompt,
  moved after one round (Q3). The all-fail groups are close to pure noise or anti-signal (3c, point 1).

---

## Q5. Benchmark coverage of behaviours that matter in real use

| behaviour | coverage | evidence |
|---|---|---|
| Read a value on a page before replaying (IDs, names, current text) | **Well covered** | 82-100% of warm episodes with a mutation read first. Read-to-replay templates: notify, invite_collaborators, add_members, like_user_forum, downvote_top_k, upvote_newest, staff_by_workload, edit_add_line (test) |
| Pagination / targets spread over list pages | **Well covered (train), moderate (test)** | successful warm runs read up to page 4-7 on staff_by_workload, invite_role_city, cancel_low_stock, sku_units_left; 2-3 on adjust_price, like_user_forum, connect_n, top_in_both; test: delete_reviews, edit_add_line |
| Look-alike distractors | Covered | built into the v2 "bulk lift" (e.g. Gymbo vs Gymboo); collateral fails the task |
| Infeasible instance, report and change nothing | Covered (9/26 train, 7/14 test templates, ~20% of their instances) | Mini solves 18-38%, mostly by running out of turns |
| Aggregation / arithmetic (python or mental) | Moderate | total_completed, upvote_above_avg, adjust_price, process_returns (test); 4 retrieve templates in train, 1 in test |
| Bulk edits of 10+ items | **Weak** | median targets >= 10 only on snooze_label (13), cancel_low_stock (14), out_of_stock (10); test: cofounders (14), process_returns (10). Most have 5-9. Mini already batches 92-97%, so bulk size barely separates models |
| Two different mutating endpoints in one task | Weak | 2 distinct mutating cards only in cancel_low_stock (train) and process_returns (test) |
| Cross-site steps (read an OTP in mail, use it on network) | **Not trained, weakly evaluated** | 0 of 26 train templates have extra_sites; 2 test templates (mail.real_otp.verify, mail.chore.otp_batch). Mini looked up site "linkup" (display name) and fell back to the browser |
| Adapting a recorded request beyond slot values (another action, missing step, extra filter) | **Not covered** | Every warm store holds a recording of a sibling of the same template (`sample_sibling`; v2 never uses `sibling_intent`). The first lookup holds the right card 97-100% of the time, even with 36 cards. The only structural adaptation is adding query params to GET cards (staff_by_workload, cancel_low_stock, delete_brand, adjust_price) |
| Recovering from a failed or stale replay (4xx, renamed field, expired session, changed CSRF) | **Not covered** | replay failures in 0-4% of warm episodes; CSRF auto-refresh hides it |
| Card store without the needed endpoint (replay some steps, browse others) | Incidental | "browser only" warm episodes (10-18%) happen by the model's choice, not by task design |
| Long-horizon memory under compaction | Covered by cold, incidentally | cold re-open rates 13-34%; cold failures are 89-95% turn-limit |
| Ambiguous instructions / asking the user; confirming destructive actions | Not covered | no task rewards asking or pausing |
| Multi-page forms, uploads, modals, auth/session loss | Not covered | sites are single-form, logged in |

How well the benchmark separates models:
- Warm success separates Mini from DeepSeek and GLM by only ~10 points, mostly on 4-5 read-heavy templates. Warm fast
  success and turns separate them by how they read (2a), which is what the speed objective needs.
- Cold measures browsing endurance under a 3x budget. Everyone fails by running out of turns, so cold success mostly
  measures how many turns are wasted.

---

## Implications for training (ranked)

1. **Fix the credit assignment before running more rounds of the same recipe.** One round moved only the turn-0 habit
   (+12 points), though the reward also favoured fewer lookups, batched reads, no single-read runs and no
   verification (2c). Options, in order:
   - per-turn training rows with a per-turn advantage (GOAL §3.2), or at least down-weight the shared prompt prefix;
   - more steps or epochs on the 401 r2 groups (round 1 was 112 steps of LoRA on attention only);
   - check with a paired dev run that habits other than the first turn move.
   Evidence: 3a and 3b. 74-79% of first divergences fall in the first two turns (4c).
2. **Stop rewarding fast wrong commits among failures.** Give all failures one flat reward (no speed term), or drop
   all-fail groups and keep the speed term only between successes. Evidence: 3c point 1; in 9 of 12 all-fail groups the top
   completion is a done with a wrong result. It also closes the infeasible shortcut (3c point 4).
3. **Log and decide on hidden reasoning.**
   - Store `reasoning_content` in `agent.py`. It is 80-97% of Mini's tokens and the only planning the model does.
   - Count usage completion tokens (not visible ones) in the token term, or drop the term. It now penalises mostly
     visible notes, which help.
   - Make the trained sequence match the sampled one: train with the reasoning, or sample without it.
   Evidence: 3c point 3; table 1c; the dev4 runaway reasoning turns (70% of tokens, 12% of episodes).
4. **Teach "plan the reads, read in parallel, keep notes" from Mini's own best samples.** Before or with GRPO, add a
   rejection-sampled SFT step on the fastest successful sample per task. It shows paired first turns, multi-page reads
   and numeric notes, which the strong models use and which win 61-78% of within-group pairs (2c). Add DeepSeek and
   GLM successes only for the templates Mini rarely solves (notify, cancel_low_stock, sku_units_left, invite_role_city,
   cofounders). There Mini's own samples hold too few wins.
5. **Train infeasible handling on purpose.** Round 1 doubled correct reports (18% to 38%), but 60% of infeasible
   episodes still run out of turns. Add more infeasible instances to the self-play mix. Every round, keep a held-out
   check that no feasible task is claimed impossible (now 0%). Also accept a no-change answer that says the
   target does not exist (see 3c point 1, the Parcelo case).
6. **Keep the 16k cap or per-turn rows.** Never filter by length in a way that removes the slow templates the speed
   reward is meant to fix (3c point 5).
7. **Treat z-norm on near-ties deliberately.** Either raise `--min-spread` above one turn (0.03) for all-success groups
   or use batch-level scaling, so one-turn differences do not weigh as much as success flips (3c point 2). Decide this
   together with change 1.

## Implications for the benchmark (ranked)

1. **Add warm conditions where the store does not fit exactly.**
   - Record a related but different action (`sibling_intent`, e.g. an upvote card for a downvote task).
   - Record only some of the steps.
   - Add stale cards (renamed field, 4xx, expired session).
   Today lookup succeeds 97-100% of the time and replay failures are under 4%, so adapting a request and recovering
   from a failed replay are not measured. Real use needs both.
2. **Put cross-site chains into train, and add more to test.** OTP from mail, an address from shop into mail, and so
   on. There are 0 in train and 2 in test, and the one Mini trace failed at site naming before any reasoning.
3. **Report how episodes fail and where turns go, next to success.**
   - Failure split: turn limit, wrong done, collateral.
   - Turns that hold only a lookup, runs of single-read turns, re-opened URLs.
   - Usage completion tokens including reasoning.
   These separate Mini from the strong models far better than success does (1c, 2a, 2b), and they show what RL is
   changing.
4. **Make target discovery harder instead of adding targets.** Replay batching is saturated (92-97%). Discriminative
   tasks need reading 3+ pages or two entity types to find the targets (where Mini trails: sku_units_left,
   cancel_low_stock, cofounders). Raise target counts to 10-30 only where they force multi-page discovery.
5. **Pin down the eval decoding setup.** dev4 (temperature 0, B200 + DSpark) shows runaway reasoning with no tool call
   in 12% of episodes. That does not happen at temperature 0.8 or on the RTX PRO 6000 runs. Either eval at the training
   temperature with several seeds, or confirm the artifact is fixed. Otherwise dev4 deltas include a decoding failure
   the policy never sees in training.
6. **Keep infeasible instances, but score them separately.** They are 8% of episodes, Mini handles them by running out
   of turns, and they are the main way a speed reward can be gamed (a quick "not possible").
7. **Add ambiguity, confirmation and session-loss tasks if the write-up claims real-use readiness.** None exist today.
