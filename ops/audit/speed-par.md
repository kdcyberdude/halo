# Speed audit: is par fair, and what do slow runs spend their turns on? (2026-12-04)

Scope: RecallBench v2 (40 templates). Main data: `runs/modal_dev4-{base,grpo1}_train_s900` (26 train templates x 4 instances, cold and warm each).
Reference models: DeepSeek-V4.1-Flash (`v2cal_deepseek_*`, `chore_deepseek_*`) and GLM-5.3 (`chore_glm_*`).
Code read: `tasks/v2.py`, `eval.py`, `harness/{agent,tools,replay,recorder,config}.py`, `sites/*/app.py`.
No repo code was changed.

## TL;DR

1. **Par is fair for 39 of 40 templates. The ~35-point gap between success and fast success is caused by how the agent behaves, not by the metric.**
   - Base warm: 78% success, 43% fast. That leaves 36 runs that succeed but finish over par, on average 2.0 turns over.
   - Re-scoring these runs with a corrected per-template par (ideal + 1, below) moves base fast success only from 43% to 49% (grpo1: 45% to 49%).
2. **One template has an unreachable par.**
   - `forge.wa298.members_of_my_repo` has budget 5, so par is 3.
   - The ideal is 4: lookup, repo search (to get the project id), members page, done.
   - 0 of 10 runs across all models were fast.
3. **Some templates are too lenient: par is at least ideal + 2.**
   - `shop.wa257.cancel_orders` and `shop.wa284.tracking`: ideal 3, par 5.
   - Budget-10 templates whose page count is known from the task: `downvote_top_k`, `upvote_newest`, `order_address`.
4. **Several templates have zero slack once a safe or realistic plan is assumed.**
   - Network invites: the agent must check who already sent you an invitation.
   - `sku_units_left`: the target page is unknown.
   - `upvote_above_avg` when python computes the average; `count_reviews_term`; `bio`.
5. **Slow runs are slow because of reads, not writes.**
   - Writes are batched: 93% of write-replay turns hold more than one replay (6.8 replays per turn on average).
   - Reads are not: 79-81% of read turns hold a single read.
   - Of the 207 turns over ideal in base+grpo1 slow successes:
     - 101 (49%) are independent reads issued one turn at a time;
     - 38 (18%) are page-by-page pagination;
     - 28 (14%) are extra `recall_lookup` turns;
     - 23 are other avoidable reads (UI navigation, detail pages);
     - 10 are python turns.
   - Slow successes have zero replay failures.
6. **The harness itself penalizes batched reads.**
   - Compaction keeps only the newest 2 browser snapshots once the context passes 40k chars, and that includes pages from the batch the model just requested.
   - In 7 episodes, 2-17 freshly opened pages were reduced to one-line digests before the model ever saw them. All 7 episodes failed.
   - The first turn is effectively lookup-only: a useful read was batched with the lookup in 1 of 104 base episodes.
   - The model is never told what par is.
7. **Cold condition:** fast success is about 0 by construction (0/104 base, 0/104 grpo1, 2/118 API runs, both retrieve tasks). Any blended fast metric is meaningless.

## Method

**Ideal turns.** The fewest assistant turns a perfect agent needs, given the task, the site pages and the cards actually in the warm store:

- T1 is `recall_lookup`. A snapshot alongside it is free.
- Each later turn is one round of reads or writes that do not depend on each other, issued in parallel.
- `done` comes in its own turn, after `check_passed` has been seen.

Two variants are given:

- **Blind pages:** all list pages are requested at once. Here the page count is known from the task (top k, top 20, n) or can be guessed; the server clamps out-of-range pages.
- **Page-1-first or safe:** page 1 is read to learn the page count. For network invites, connection or invitation status is also checked before inviting.

The `eval.par_turns` docstring defines par as "a clean replay run plus one", so by that design par should be at least the safe ideal + 1.

**Warm store contents.** I recorded the library locally: oracle runs of every template's first sibling, `record_sibling`, at seeds 900/901, 1.5 min on CPU.

- It reproduces the stores in the runs exactly: 36 unique train cards (`n_cards_preloaded` 35-38) and 30 test cards.
- Every template's write endpoint is present (checked against `v2.ENDPOINTS`).
- In 136 of 140 base/grpo1 write-card uses, the first lookup had already returned the write card. All 4 misses were `out_of_stock`.

**Two lower bounds that the ideal does not use.** Each saves 1 more turn:

- putting the first read in the same turn as the lookup (or skipping the lookup);
- putting `done` in the same turn as the last write batch. The harness allows this: later calls get "skipped: episode already finished".

**Caveats.**

- 4 instances per template, so per-template rates are coarse.
- The DeepSeek v2 runs (`v2cal_*`) used the older sibling-only store (1-3 cards, not the lived-in 36). Their lookups were easier, but their turn structure is comparable.
- Base and grpo1 have no test-split runs.
- About 20% of instances are infeasible. Their ideal is 3 (lookup, read, done), so par is lenient for them.

## Per-template table (warm)

How to read the columns:

- "min/median" counts turns of successful runs only.
- "fast" is fast successes over all runs.
- API = DS (DeepSeek-V4.1-Flash) and GLM (GLM-5.3); "–" means no data.
- "par − ideal" uses the blind-pages ideal, then the page-1-first or safe ideal.

| template | split | budget | par | ideal (blind / page-1-first or safe) | par − ideal | min/median turns: base · grpo1 · API | fast base | fast grpo1 | fast API | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| forge.chore.staff_by_workload | train | 10 | 6 | 5 / 6 | +1 / +0 | 8/8.5 · 8/8 · DS 6/8, GLM 8/8 | 0/4 | 0/4 | DS 1/2 · GLM 0/2 | Tight. Both repo searches fit in one turn; agents use 2-3 turns and a 2nd/3rd lookup. |
| forge.wa293.invite_collaborators | train | 8 | 5 | 4 | +1 | 5/6.5 · 5/7.5 · DS 4/4.5 | 1/4 | 1/4 | DS 2/2 | OK. Waste: UI search typing, a members-page read. |
| **forge.wa298.members_of_my_repo** | train | 5 | **3** | 4 | **−1** | 5/5 · 5/5 · DS – | 0/4 | 0/4 | DS 0/2 | **Unreachable.** Needs lookup, `/?q=repo` (project id), `/projects/{id}/members`, done. Only possible by skipping or merging the lookup. The only card is `GET /`; the members page has no card. |
| forge.wa328.open_issue | train | 8 | 5 | 4 | +1 | 4/4.5 · 4/5 · DS 5/5 | 2/4 | 2/4 | DS 2/2 | OK. |
| forge.wa330.follow | train | 8 | 5 | 4 | +1 | 4/6 · 4/5 · DS 4/4 | 1/4 | 2/4 | DS 2/2 | OK. Slow runs open user pages after the `/users?q=` replays. |
| forge.wa351.add_members | train | 8 | 5 | 4 | +1 | 5/5.5 · 5/5 · DS 5/5.5 | 2/4 | 3/4 | DS 1/2 | OK. Waste: open `/`, type into search, open the members page. |
| forum.wa19.post_in_forums | train | 8 | 5 | 4 | +1 | 5/6.5 · 6/6 · DS 5/5.5 | 1/4 | 0/4 | DS 1/2 | OK. `/forums` already shows the forum ids (`#sub-N`); every model then also opens `/submit` (+1). |
| forum.wa22.upvote_newest | train | 10 | 6 | 4 | +2 | 4/4 · 4/4 · DS 6/8 | 3/4 | 3/4 | DS 1/2 | Lenient (+2). |
| forum.wa24.downvote_top_k | train | 10 | 6 | 4 | +2 | 4/4.5 · 5/5 · DS 4/4 | 4/4 | 4/4 | DS 2/2 | Lenient (+2). k is given, so the page count is known. |
| forum.wa25.like_user_forum | train | 10 | 6 | 4 / 5 | +2 / +1 | 5/6.5 · 6/6 · DS 5/5.5 | 2/4 | 2/4 | DS 2/2 | OK. |
| forum.wa6.bio | train | 4 | 3 | 3 | +0 | 3/3 · 3/3 · DS 3/3 | 4/4 | 4/4 | DS 2/2 | Zero slack, but met every time. |
| forum.wca30120.top_in_both | train | 6 | 4 | 3 | +1 | 4/5.5 · 4/4 · DS 5/5, GLM 5/5 | 1/4 | 3/4 | DS 0/2 · GLM 0/2 | OK. n is given, so all pages of both forums fit in one turn. |
| forum.wca30190.upvote_above_avg | train | 8 | 5 | 4 / 5 | +1 / +0 | 5/6 · 5/6 · DS 5/5, GLM 5/6 | 1/4 | 1/4 | DS 1/2 · GLM 1/2 | Tight. With python for the average (every model uses it), ideal = par. |
| mail.real_gomail1.delete_brand | train | 8 | 5 | 4 | +1 | 5/5 · 5/5 · DS 5/6.5 | 3/4 | 3/4 | DS 1/2 | OK. Waste: searching again after the deletes. |
| mail.real_gomail21.snooze_label | train | 8 | 5 | 4 | +1 | 4/4 · 4/4 · DS 4/4 | 4/4 | 4/4 | DS 2/2 | OK. |
| network.chore.role_outreach | train | 8 | 5 | 4 / 5 | +1 / +0 | 7/7 · 6/7 · DS 8/8, GLM 6/7 | 0/4 | 0/4 | DS 0/2 · GLM 0/2 | Tight. 0 fast in every model. The safe plan (person pages in one batch) = par. |
| network.real_networkin10.connect_n | train | 8 | 5 | 4 / 5 | +1 / +0 | 8/8 · 6/7 · DS 5/6.5 | 0/4 | 0/4 | DS 1/2 | Tight. Incoming invitations show only on `/network`; the invite API accepts them, so sending one is collateral. |
| network.real_networkin6.invite_role_city | train | 10 | 6 | 4 / 6 | +2 / +0 | 8/8.5 · 8/8 · DS 8/8 | 0/4 | 0/4 | DS 0/2 | Tight. Role search runs 3-5 pages, plus a status check. All models' min is 8. |
| shop.chore.cancel_low_stock | train | 10 | 6 | 4 / 5 | +2 / +1 | – · 9/9 · DS 9/9.5, GLM – | 0/4 | 0/4 | DS 0/2 · GLM 0/2 | OK. The low-stock and ordered-products reports are independent (one turn); cancel and comment can share a turn. Agents split both. |
| shop.wa257.cancel_orders | train | 8 | 5 | 3 | +2 | 3/3 · 3/3 · DS 3/3 | 4/4 | 4/4 | DS 2/2 | Lenient (+2). No read is needed. |
| shop.wa280.notify | train | 8 | 5 | 4 | +1 | 7/7 · 5/5 · DS 6/6.5 | 0/4 | 1/4 | DS 0/2 | OK. `/admin/orders?q=<name>&status=pending` per customer in one turn; agents go through customer pages. |
| shop.wa284.tracking | train | 8 | 5 | 3 | +2 | 4/4 · 4/4 · DS 5/5 | 4/4 | 4/4 | DS 1/2 | Lenient, but has a card trap (below): 8/8 base+grpo1 successes needed a redo turn. |
| shop.wa287.out_of_stock | train | 8 | 5 | 4 / 5 | +1 / +0 | 4/4 · 4/4 · DS – | 3/4 | 1/4 | DS 0/2 | OK. |
| shop.wa368.sku_units_left | train | 8 | 5 | 4 / 5 | +1 / +0 | 6/7 · 7/7.5 · DS 4/4.5 | 0/4 | 0/4 | DS 2/2 | Tight. Which page holds qty N is unknown: read page 1, then target pages. Base walks pages one by one. A 19-page batch was compacted away and the run failed. |
| shop.wa742.adjust_price | train | 10 | 6 | 4 / 5 | +2 / +1 | 6/6 · 6/6 · DS 7/8.5 | 2/4 | 2/4 | DS 0/2 | OK. Waste: verification reads after the writes. |
| shop.wca10160.total_completed | train | 10 | 6 | 4 / 5 | +2 / +1 | 5/5 · 5/5.5 · DS 5/5, GLM 5/5.5 | 3/4 | 3/4 | DS 2/2 · GLM 2/2 | OK. Ideal 3 with a mental sum; python adds a turn. |
| forge.chore.assign_to_author | test | 12 | 7 | 6 | +1 | DS 6/6, GLM 6/6 | – | – | DS 3/3 · GLM 3/3 | OK. |
| forge.wa354.star_top | test | 8 | 5 | 4 | +1 | DS 4/4 | – | – | DS 3/3 | OK. |
| forge.wa999.assign_issues | test | 10 | 6 | 5 / 6 | +1 / +0 | DS 5/5 | – | – | DS 3/3 | Tight. |
| forum.wa1510.dislike_user_forum | test | 10 | 6 | 4 / 5 | +2 / +1 | DS 5/5 | – | – | DS 3/3 | OK. |
| forum.wa27.edit_add_line | test | 10 | 6 | 5 / 6 | +1 / +0 | DS 4/8 | – | – | DS 1/3 | Tight. `body` is required, so every post must be read. |
| forum.wa4.subscribe_from_post | test | 8 | 5 | 4 | +1 | DS 7/7 | – | – | DS 0/3 | OK. The grader checks only subscriptions and `/forums` gives the ids; DS opens the post pages. |
| mail.chore.otp_batch | test | 8 | 5 | 4 | +1 | DS –, GLM 8/8 | – | – | DS 0/3 · GLM 0/3 | OK. The code is in the email subject; models open every email one at a time. |
| mail.real_otp.verify | test | 8 | 5 | 4 | +1 | DS 8/8 | – | – | DS 0/3 | OK. Same; DS used the UI instead of replays. |
| network.chore.cofounders | test | 10 | 6 | 5 / 6 | +1 / +0 | DS 10/10, GLM 6/6 | – | – | DS 0/3 · GLM 2/3 | Tight. |
| network.real_networkin1.follow_companies | test | 8 | 5 | 4 | +1 | DS 5/5.5 | – | – | DS 1/3 | OK. |
| shop.chore.process_returns | test | 10 | 6 | 5 | +1 | DS 6/6.5, GLM 5/6 | – | – | DS 1/3 · GLM 2/3 | OK. |
| shop.wa240.order_address | test | 10 | 6 | 4 | +2 | DS 4/5 | – | – | DS 2/3 | Lenient (+2). |
| shop.wa246.delete_reviews | test | 10 | 6 | 4 / 5 | +2 / +1 | DS 4/5 | – | – | DS 3/3 | OK. |
| shop.wa288.count_reviews_term | test | 5 | 3 | 3 | +0 | DS 3/4 | – | – | DS 1/3 | Zero slack. |

Infeasible instances (about 20% on templates that support them): ideal 3, so par has 2-3 turns of slack.

### Cold condition

- Cold runs have 3x the turn budget and no cards, but `fast_success` uses the same par.
- For mutate templates, the UI needs about 2 turns per target: open the page, then click a ref taken from that snapshot. With 5-15 targets that is 10-30 turns against a par of 4-7.
- Observed cold fast success: base 0/104, grpo1 0/104, DeepSeek 0/94, GLM 2/24 (`top_in_both`, `total_completed`, both retrieve tasks).
- Par is only reachable in cold for the 5 retrieve templates: ideal = warm ideal − 1, since no lookup is needed.

## Where the extra turns go (question 3)

Turns over ideal in successful-but-slow warm runs (n_turns > par), attributed per turn:

- A pre-write read turn counts as excess only beyond the template's ideal number of read rounds.
- Excess is assigned to the most clearly wasteful turns first.
- "Independent" means the turn's arguments use nothing that first appeared in the previous turn's results, so it could have gone into an earlier turn.

| cause | base (36 runs, 111 turns over ideal) | grpo1 (33 runs, 96) | DeepSeek+GLM (40 runs, 136) |
|---|---|---|---|
| Independent reads issued in separate turns (list/search, detail pages, UI search) | **56** | **45** | **57** |
| Sequential pagination (page 2, 3, … each in its own turn) | 21 | 17 | 18 |
| Extra `recall_lookup`-only turns | 14 | 14 | 2 |
| Dependent but unneeded reads (UI click/type navigation, extra detail or list pages) | 14 | 9 | 42 |
| `python` turns (average, sum, set logic) | 5 | 5 | 7 |
| Re-snapshot, or a first turn spent before the lookup | 2 | 5 | 6 |
| Write side: batch split, redo after a check that passed but did nothing, reads after writes to verify | 1 | 1 | 16 |
| Nudges (no tool call) | 0 | 0 | 2 |

Over all successful warm runs (base, 81 runs, 141 turns over ideal) the picture is the same: 34 independent list reads, 27 pagination steps, 20 independent detail-page reads, 17 extra lookups, 8 python turns, 5 verification reads after writes, 4 redos after a falsely passed check.

What is **not** the cause:

- **Replay failures:** zero in every base and grpo1 success.
- **One replay per turn:** 5 of 72 base write turns hold a single replay.
- **Missing write cards:** the first lookup returned the write card in 136 of 140 cases.
- **Batching itself:** writes are batched, reads are not.

| | read turns after T1 | single-read turns | reads per turn | write turns | single-write turns | writes per turn |
|---|---|---|---|---|---|---|
| base | 341 | 270 (79%) | 1.73 | 72 | 5 (7%) | 6.75 |
| grpo1 | 319 | 258 (81%) | 1.66 | 77 | 4 (5%) | 6.78 |
| DeepSeek+GLM | 380 | 220 (58%) | 2.29 | 109 | 16 (15%) | 5.84 |

Typical slow patterns, with examples:

- **Two searches the task names, done in two turns:** `staff_by_workload`, search the src repo, then later the dst repo; `notify`, one customer, then the other 3.
- **"Probe one, then batch the rest":** `/people/207` alone, then 9 person pages (`invite_role_city`, base and grpo1); `/posts/163` alone, then the rest (`subscribe_from_post`, DS).
- **UI navigation instead of URLs:** `add_members`, `members_of_my_repo` and `invite_collaborators` open `/`, type the repo name into the search box, then open the project. `/?q=repo` (a card) does the same in one call.
- **Unneeded intermediate pages:** `post_in_forums` opens `/forums` (which has the ids) and then `/submit`.
- **Page-by-page pagination where the count is known or every page is needed:** `sku_units_left` (base walked 6 pages over 6 turns), `cancel_low_stock`, `staff_by_workload` issue lists.
- **Repeated lookups for read endpoints:** 30 of 104 base and 43 of 104 grpo1 warm episodes make 2 or more lookups. RL made this worse.

Counting only the clearly avoidable turns (independent reads, extra lookups, python, re-snapshots, verification), removing them would take base warm fast from 43% to about 71%, against 78% success. Also putting the lookup in the same turn as the first read would take it to about 77%. This is a rough upper bound, because "independent" is a heuristic.

## Does the harness discourage batching? (question 4)

1. **Parser and loop: no.**
   - `run_episode` executes every `tool_calls` entry in order.
   - 30% of base turns and 43-63% of API turns hold more than one call; there were 7 nudges in 640 base turns, none of which held tool calls written as text.
2. **Prompt: it encourages batching, but its examples are about writes.**
   - Rule 4 says "Batch independent actions… one recall_replay per target item, or several browser_open calls to read list pages".
   - Rule 1 says "First call recall_lookup". Models read it as a lookup-only first turn: T1 held a useful read in 1/104 base, 0/104 grpo1 and 4/118 API episodes. Almost every template's first read (search by name, list URL, `/forums`, `/network`) does not need the card, so this costs 1 turn per episode.
   - Rule 5 ("call done right after the last replay batch") rules out putting `done` in the write turn. That is fine: it guards against checks that pass falsely (see tracking).
3. **Compaction actively punishes batched reads.** This is a real disincentive.
   - `compact()` turns every snapshot except the newest `keep_snapshots=2` into a one-line digest (ids only, `digest_text_chars=0`) once the conversation exceeds `max_context_chars=40000`.
   - It counts pages, not turns, so a batch of k `browser_open` calls loses k−2 pages before the model reads them.
   - Replaying the stored trajectories through `compact()`: 11 batches in 7 episodes had 2-17 fresh pages digested away (`sku_units_left` 19-page batch with 17 lost; `invite_role_city` 8 and 11 lost; `role_outreach` 4-8; `cofounders` 8; `connect_n` 4). **All 7 episodes failed.**
   - GET replays are not compacted (they are capped at 3000 chars, and none was truncated).
4. **The model never sees par.**
   - The prompt says only "You have at most N turns", with N = budget.
   - Par is N/2+1, and a run at N−1 turns is a full success to the model.
5. **Tool results:** the replay result format is fine. It gives status, check_passed and a short response; nothing in it suggests one call per turn.

## Card and site issues found

- **`shop.wa284.tracking`: carrier value trap plus a check that passes falsely.**
  - The task says "Federal Express"; the form only accepts `FedEx`.
  - Replaying with "Federal Express" returns a 303 redirect, so `check_passed: True`, but no shipment is added.
  - The card does not list the allowed values (`carrier(form,str,req,e.g. 'USPS')`).
  - Cost: all 8 base and grpo1 successes spent a redo turn; DeepSeek one run.
- **`members_of_my_repo`:** the warm store has only the `GET /` search card. `/projects/{id}/members` has no query params, so the recorder never makes a card for it. That does not change the turn count (`browser_open` works), but it is why par 3 is unreachable.
- **GET cards with a literal path segment are not reusable.**
  - Train cards `GET /f/cooking` and `GET /f/retrocomputing` have no slot; the test store has `GET /f/{f_slug}` and `GET /u/{u_slug}`.
  - Agents fall back to `browser_open`, which costs no turns but costs tokens and snapshot compaction.
- **Network invites:** `POST /api/invitations` refuses existing connections and your own pending invitations, but accepts people who already invited you. That is collateral, and it is the distractor in these templates.
  - The only place to see incoming invitations is `/network`. This is by design, but it is why network templates have no slack under a safe plan.
- **Write-card coverage:** complete for all 40 templates (checked against `v2.ENDPOINTS`).

## Recommendations

### Par and metric

1. **Fix `forge.wa298.members_of_my_repo`: par 3 → 5** (ideal 4 + 1).
   - Evidence: par < ideal; 0/10 fast in every model; every success takes at least 5 turns.
2. **Decouple par from budget: store `clean_turns` per template and set `par = clean_turns + 1`.**
   - The chore tier already does this (`_tier` asserts `budget//2+1 == clean+1`).
   - Changing `budget_turns` would change the prompt ("at most N turns") and the cold turn limit, so it is not a pure metric change.
   - Proposed par values (safe ideal + 1). Rescoring existing runs gives base fast 43.3% → 49.0%, grpo1 45.2% → 49.0%, DS+GLM chore 37.5% → 39.6%.
   - Lower:
     - `cancel_orders` 5 → 4
     - `tracking` 5 → 4 (after fixing the carrier trap)
     - `downvote_top_k` 6 → 5
     - `upvote_newest` 6 → 5
     - `order_address` 6 → 5
   - Raise by one:
     - `bio`, `count_reviews_term`
     - `connect_n`, `role_outreach`
     - `sku_units_left`, `out_of_stock`
     - `upvote_above_avg`
     - `staff_by_workload`, `assign_issues`, `edit_add_line`, `cofounders`, `invite_role_city`
   - Alternative if raising feels too generous: keep the current par for these and accept that they have zero slack.
   - Either way, write the per-template plan into `V2[id]["plan"]` so par is auditable. Only the chore tier has one today.
3. **Report `fast_success` for warm only, or give cold its own par** (for example the oracle UI step count / 2 + 1). Cold fast success is 0/208 for base+grpo1, so including cold only dilutes the headline.
4. Make the reference strong-model run comparable: re-run DeepSeek on the dev4 setup (lived-in 36-card store, 104 tasks). Its v2 numbers come from sibling-only stores.

### Harness and prompt (these attack 80%+ of the waste)

1. **Remove the lookup-only first turn.** Two options:
   - Have the harness run `recall_lookup(site, task intent)` before turn 1 and put the cards in the user prompt. This saves 1 turn on every warm episode; lower par by 1 if you do it.
   - Or change rule 1 to: "In your first turn call recall_lookup **and** open the search/list pages the task already names (e.g. `/?q=<repo>`, `/users?q=<name>`, `/forums`, `/network`)."
   - Evidence: T1 held a useful read in 1/104 episodes; 14 extra lookup turns in base slow runs; first lookups already held the write card in 136/140 cases.
2. **Make compaction respect batches.** Keep every snapshot from the latest tool turn in full (count `keep_snapshots` in turns, not pages), or keep at least the batch size.
   - Evidence: 7/7 episodes with a batch digested before it was seen failed. This is exactly the behavior the speed objective needs.
3. **Spell out read batching in the prompt**, since writes are already batched:
   - "Search for all named items in one turn."
   - "Open all detail pages you need in one turn; do not open one first to look."
   - "When you know (or can guess) the page count, open all pages at once."
   - "To search, open the search URL instead of typing into the search box."
   - Evidence: 79-81% single-read turns; 101 independent-read turns, plus 16 avoidable UI-navigation turns in the waste table.
4. **Tell the model the target:** "Aim to finish within P turns", with P = par. This helps base and API models in eval; under RL the `--fast` reward already carries it.
5. **For RL reward shaping, penalize** extra lookup-only turns and single-call read turns that could have been batched. GRPO round 1 increased repeated lookups (43/104 vs 30/104 episodes with 2 or more lookups) and did not move fast success (43% → 45%).

### Cards and recorder

1. **Record `<select>` options as enum values in form-param cards.** Also make the success check detect a form that redirected without applying, for example by checking that the response or flash text changed.
   - Example: tracking `carrier ∈ {UPS, DHL, FedEx, USPS}`.
   - This fixes the tracking redo turn (8/8 runs) and the class of checks that pass falsely.
2. **Make slot inference consistent for path segments in GET cards.** `GET /f/cooking` should be `GET /f/{f_slug}`, as in the test store.
3. **Make cards for parameterless GET pages that hold ids** (`/projects/{id}/members`, `/forums`, `/network`, `/people/{id}`).
   - A replay returns trimmed text with links, and is not subject to snapshot compaction, so batched detail reads stay readable.

## Reproduce

Analysis scripts are in `/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/`. Run them from `halo/` with `uv run --project recall_agent python <script>`.

- `rec.py`: records the warm library via the oracles. Output goes to `library.json` and `cards.txt` (written to the parent `scratchpad/` folder; copies are in `speedpar/`).
- `s7.py`: observed per-template statistics.
- `attr.py slow|all`: turn-waste attribution.
- `ideal.py`: the ideal numbers used by `attr.py` and `whatif.py`. The table above uses `ID` in `md.py`.
- `compact_sim.py`: replays compaction over the trajectories.
- `rb.py`: batching rates.
- `rescore.py`: fast rate under the proposed par.
- `cold.py`: cold statistics.
