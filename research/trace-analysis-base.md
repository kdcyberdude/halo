# Trace analysis: Inkling-2-Mini base as a recall/replay browser agent

Data: base dev eval (`runs/modal_dev-base_train_s900`, 64 eps, 16 train templates x 2 tasks x warm/cold), SFT v2 dev eval (same tasks),
base self-play `mini_base-r1/r2` (1475 eps, 370 groups, T=0.8, snapshot of 2026-12-04), teachers deepseek-flash (1891) and mistral-medium (1059).
Teacher cold runs used a 1x budget (max 14), base/SFT cold runs use 3x. Scripts and intermediate files: `/private/tmp/claude-501/s/381429368473/scratchpad/scripts/`.

## Headline

| set | cond | n | success | turns / budget | calls/turn | wall s | s/turn | max-turn hit | episodes with replay |
|---|---|---|---|---|---|---|---|---|---|
| base dev | warm | 32 | 0.78 | 8.4 / 11.9 | 2.00 | 250 | 29.8 | 0.16 | 0.91 |
| base dev | cold | 31 | 0.84 | 21.4 / 35.8 | 1.32 | 381 | 17.7 | 0.26 | 0 |
| SFT v2 dev | warm | 32 | 0.75 | 8.5 / 11.9 | 1.71 | 167 | 19.5 | 0.25 | 0.91 |
| SFT v2 dev | cold | 32 | 0.69 | 22.6 / 35.8 | 1.12 | 194 | 8.5 | 0.28 | 0 |
| base rollouts | warm | 746 | 0.74 | 9.0 / 12.0 | 1.84 | 100 | 11.0 | 0.26 | 0.88 |
| base rollouts | cold | 727 | 0.76 | 22.9 / 35.7 | 1.28 | 217 | 9.4 | 0.35 | 0 |
| deepseek | warm | 948 | 0.81 | 7.9 / 11.9 | 2.04 | 26 | 2.5 | 0.16 | 0.76 |
| deepseek | cold (1x) | 943 | 0.41 | 10.8 / 11.9 | 1.55 | 32 | 2.3 | 0.68 | 0 |

Wall time is model time: browser and replay calls take under 1% of it. **Speed comes down to the number of sequential turns** (each turn takes 10 to 30 s on the Modal endpoint). Warm is about 2.5x fewer turns than cold. A clean warm run needs about 3 to 4 turns (lookup plus reads, then a batch of replays, then done). The base model uses 8.4.

## Q1. Warm: replay vs browser fallback

Of mutate-template warm episodes, base dev has 20/24 (83%) writing through POST replays, and rollouts have 417/557 (75%). Real UI-write fallback is rare. Most `browser_type`/`browser_click` calls in warm runs are search boxes, filters and "Next" links (reads), not writes.

Failure and slowdown modes. The flags overlap, so one episode can count under several.

| mode | base dev (32) | rollouts (746) | succ. when flagged (rollouts) | main templates |
|---|---|---|---|---|
| GET replay response truncated at 800 chars, so the page is re-read in the browser | 15 (47%) | 308 (41%) | 227/308 | count_company, subscribe_author_forums, top_assignee, company_connections |
| browser verification after `check_passed: True` replays | 10 (31%) | 162 (22%) | 127/162 | bulk_tag, reopen_label, decline_city |
| never wrote anything (stuck in discovery) | 3 (9%) | 89 (12%) | 0/89 | bulk_edit_my_posts (52), subscribe_author_forums (19), company_connections (17) |
| POST replay 4xx (enum guessed wrong, then retried) | 2 | 66 (9%) | 60/66 | decline_city (63) |
| **optional param silently defaulted to the recorded example, causing collateral damage** | 2 | 53 (7%) | 12/53 | bulk_tag (all) |
| UI clicks instead of replay (ID needed by the card is not visible) | 1 | 52 (7%) | 36/52 | subscribe_author_forums (47) |
| `unknown param` error (GET card lacks the filter the model wants) | 0 | 29 (4%) | 1/29 | top_assignee |
| lookup with a URL as `site`, so no cards come back | 0 | 1 | 0/1 | bulk_tag |
| clean (replay only, no re-reads, no verification) | 3 (9%) | 170 (23%) | 169/170 | cancel_orders, discount, comment |

Where warm turns go (mutate templates, base dev): 4.8 turns before the first POST replay, 1.3 POST turns (6.5 replays, well batched), 0.9 turns after the last POST that are not the done turn (80% of episodes). 5.0 of 8.0 turns hold a single call.
**Wrong-card lookups do not happen**: BM25 over 2 to 4 cards always surfaces the right card. Distrust of `check_passed` is moderate (verification costs about 1 turn).

Excerpts:
- Collateral from defaults (bulk_tag): `recall_replay {"contact_id": 13, "tag": "customer"}` returns `"phone":"+1 578-555-4945","tag":"customer"`. That is the sibling's phone written onto every contact. Grade: `done=9/9 ... collateral=[122, 123, 13, 50, 99]`. 43 of 55 bulk_tag episodes that omitted `phone` failed. Warm bulk_tag success is 0.42, against 0.96 cold.
- Truncation, then a browser re-read (company_connections): `recall_replay network-86712a {"page": "2"}`, `{"page": "3"}`, ... and then the next turns are `b.open /network?page=2`, `b.open /network?page=3`, ... one page per turn until `max turns (14) reached`.
- Verification after success (base, cancel_customer_open_orders): 4 replays, all `check_passed: True`, then `browser_open .../admin/orders?q=Jana`, then done. Also: `recall_lookup {"intent":"get forum id for a forum name"}` followed by `browser_click e15` (forum_id is not exposed anywhere in the snapshot of /forums).

## Q2. Turns and time per template (base)

| template | budget warm/cold | warm succ dev | warm turns dev | warm wall s | warm succ ro | warm max-turn ro | cold succ dev | cold turns dev | cold wall s | cold succ ro | cold max-turn ro |
|---|---|---|---|---|---|---|---|---|---|---|---|
| forge.assign_to_author | 10/30 | 2/2 | 5.5 | 68 | 1.00 | 0.00 | 2/2 | 8.5 | 73 | 1.00 | 0.00 |
| forge.bulk_assign_milestone | 14/42 | 2/2 | 7.0 | 164 | 1.00 | 0.00 | 2/2 | **42.0** | 737 | 0.84 | 0.48 |
| forge.reopen_label | 14/42 | 2/2 | 8.0 | 134 | 1.00 | 0.03 | 2/2 | 17.0 | 200 | 0.94 | 0.50 |
| forge.top_assignee | 12/36 | 1/2 | 10.5 | 403 | **0.18** | **0.82** | 1/2 | 22.0 | 516 | 0.55 | 0.45 |
| forum.subscribe_author_forums | 9/27 | 1/2 | 8.0 | 195 | 0.56 | **0.75** | 2/2 | 8.0 | 202 | 0.80 | 0.22 |
| forum.bulk_edit_my_posts | 12/36 | 0/2 | 12.0 | 222 | **0.04** | **0.96** | 0/1 | 36.0 | 667 | **0.04** | **0.98** |
| forum.comment_uncommented | 14/42 | 2/2 | 7.5 | 476 | 0.96 | 0.06 | 0/2 | 42.0 | 608 | 0.42 | **0.94** |
| forum.total_score | 10/30 | 2/2 | 6.5 | 82 | 1.00 | 0.00 | 2/2 | 5.0 | 79 | 1.00 | 0.00 |
| network.count_company | 12/36 | 2/2 | 9.5 | 111 | 0.97 | 0.03 | 2/2 | 8.5 | 140 | 0.98 | 0.00 |
| network.bulk_tag | 14/42 | **0/2** | 9.0 | 106 | **0.42** | 0.14 | 2/2 | 27.0 | 131 | 0.96 | 0.11 |
| network.decline_city | 12/36 | 2/2 | 9.5 | 115 | 0.94 | 0.06 | 2/2 | 16.5 | 96 | 0.82 | 0.08 |
| network.company_connections | 14/42 | 1/2 | 13.0 | 147 | **0.38** | **0.76** | 2/2 | 34.0 | 190 | 0.72 | 0.45 |
| shop.bulk_disable_low_stock | 10/30 | 2/2 | 7.0 | 756 | 1.00 | 0.00 | 1/2 | 28.0 | 1286 | 0.44 | **0.75** |
| shop.cancel_customer_open_orders | 12/36 | 2/2 | 6.5 | 282 | 1.00 | 0.00 | 2/2 | 18.0 | 384 | 1.00 | 0.00 |
| shop.category_stock_total | 10/30 | 2/2 | 7.0 | 264 | 1.00 | 0.00 | 2/2 | 7.5 | 346 | 0.97 | 0.03 |
| shop.discount_products | 12/36 | 2/2 | 7.5 | 480 | 0.97 | 0.12 | 2/2 | 30.0 | 584 | 0.83 | 0.47 |

(dev = base dev eval, 2 eps per cell. ro = rollouts, 28 to 72 eps per cell.)

Last 3 turns of episodes that hit max turns (rollouts) were nearly all reads. In cold, 849 of about 1000 calls were `browser_open`, 369 of them `?page=N`. 244/253 cold max-turn episodes repeat a call made earlier in the episode. 84 cold and 36 warm max-turn episodes were graded successful: **the work was done and the model kept looping instead of calling done.**
Duplicate calls: cold base has 6.7 duplicate `browser_open` per episode (39% of opens). Deepseek has 0.7. 70% of the duplicates come after the original snapshot was elided by `compact()` (KEEP_SNAPSHOTS=2, 40k chars).

Excerpts:
- forum.comment_uncommented cold (base dev, 9/11 done): turns 32 to 41 are `b.open(/f/cycling) b.open(/f/cycling?page=2) b.open(/f/cycling?page=3) b.open(/f/cycling) ...` until `max turns (42)`.
- forge.bulk_assign_milestone cold (base dev, graded success 6/6): the last assignment is at turn 26. Turns 27 to 41 cycle `...milestone=Beta+2`, `&page=1`, `&page=2` five times and done is never called.
- forum.bulk_edit_my_posts warm: `browser_open /u/lurker` returns `{"detail":"Not found"}`, then `python {"code":"print(\"check\")"}`. The model cannot find out who "you" is (see the bugs below).

## Q3. Cold episodes

- Recordable writes: 75% of base cold episodes perform real UI writes (`Post comment` 491, `Disable` 444, tag `select` 352, `Save details` 345, `Can't go` 304, `Subscribe` 279...). In other words, every mutate template writes through the UI, so the recorder sees the POST. The model often navigates by building filter URLs (`?state=open&assignee=none&milestone=Beta+2`, `?category=Outdoor&page=1`), which give parameterised GET cards. That is good card material.
- Wasted actions:
  - `recall_lookup` runs in 100% of cold episodes and always returns `no cards recorded for site 'shop'`. 26% of rollouts spend turn 1 on the lookup alone, and there are 0.57 lookup-only turns per episode.
  - Duplicate page reads account for about 30% of all cold calls (see Q2).
  - Clicks on stale refs time out (`error: TimeoutError: Locator.click: Timeout 5000ms exceeded`).
  - Toggle buttons get double-clicked. Base dev bulk_disable_low_stock clicks `e26` at turns 4, 7, 8, 11 and 12, which ends in `collateral=[133, 6, 86]`.
  - There are a few guessed URLs that return 404 (0.2 per episode).
- In a cold episode the model cannot exploit its own first UI write: cards are built only after the episode ends. So bulk cold tasks (comment_uncommented, bulk_disable) run out of turns at one click per turn.

## Q4. Self-play groups (r1 + r2, 370 groups of 2 or more, 361 full groups of 4)

| | warm | cold | all |
|---|---|---|---|
| groups of 4 by successes 0/1/2/3/4 | 21/14/22/19/109 | 21/11/12/24/108 | 42/25/34/43/217 (12%/7%/9%/12%/60%) |
| mixed-success groups | 30% | 26% | 28% |
| tool-call spread in group (median, IQR) | 4 (2 to 7) | 7 (2 to 21) | 5 (2 to 11) |
| GRPO signal, R as given (completion_tokens field), spread >= 0.02 | 74% | 49% | 62% |
| same, with `build_grpo` token count (compacted completion incl. tool output, Inkling tokenizer) | 63% | 41% | 52% |
| ...after `build_grpo` drops completions over 8k tokens | 34% | 21% | **28%** |
| episodes at the 0.4 penalty cap (field / build_grpo) | 40% / 63% | 66% / 79% | 53% / 71% |
| alternative: penalty 0.02 per **turn** (cap 0.4) | 94% | 59% | |

In all-success groups the only signal is the efficiency penalty. The cap binds at 20 tool calls, so most cold groups are flat. 51% of episodes exceed the 8k-token filter.
Penalising **tool calls** also penalises parallel batching (5 replays in one turn cost 0.10), while speed is a function of **turns**.
Always-0 templates: bulk_edit_my_posts (12/14 groups at 0/4 in both conditions, so no signal), top_assignee warm (4 of 11 at 0/4). Always-4 templates (no success signal, only efficiency): cancel_orders, assign_to_author, total_score, category_stock_total, bulk_assign warm.

## Q5. Recommended changes before training (ranked by expected impact)

1. **Replay: stop filling omitted optional params with the recorded example** (`replay.py` `vals.setdefault(p["name"], p["example"])`). Omit them, or prefill from the live form. At minimum, echo the defaulted values in the replay output. This fixes bulk_tag warm (0.42 to about 0.95) and silent collateral damage on any edit-style card.
2. **GET replay output: raise `MAX_RESP` from 800 to about 3000, using the same main-text extraction as the snapshot, and let GET cards take extra query params instead of `unknown param`.** This removes the re-read in 41% of warm episodes and should rescue top_assignee (0.18), company_connections (0.38) and part of subscribe.
3. **Snapshot must show the signed-in user and ids that cards need.** `browser.py` only extracts `<main>` text, so the header `Signed in as <b id="whoami">` is never visible. Fix: include header text, or element ids and `data-*`, for example forum ids on Subscribe buttons. bulk_edit_my_posts is about 4% for every model and is effectively impossible. Subscribe falls back to the UI because `forum_id` is hidden.
4. **Stop the read loops:**
   - (a) A prompt rule: "`check_passed: True` is authoritative; call done right after the last replay batch; never re-open a page you already read; when all targets are handled, call done."
   - (b) Better compaction. Keep the URL plus a one-line digest in elided stubs, or raise `max_context_chars`, so the model does not re-open pages (70% of duplicate opens follow an elision).
   - (c) Optionally, nudge with "you have N turns left" in the last 3 turns.
5. **Cold prompt:** state "no recorded cards exist yet" (or skip lookup when the store is empty) to save about 0.5 turns. Add "batch independent reads: open all list pages in one turn". 5 of 8 warm turns hold a single call.
6. **Live recording in cold** (optional design change): build cards after each UI write so items 2 to N of a bulk task can be replayed in the same episode. Bulk cold templates are at 0.42 to 0.84 with 45 to 94% max-turn hits.
7. Card quality:
   - Record enum options from the source `<select>`/buttons. decline_city guesses `"cant_go"`, gets `400 response must be going, interested or not_going`, and pays one turn in 9% of episodes.
   - Fix misleading slot names: `POST /messages/{message_id}` is actually a user id, and `{issue_id}` vs `{number}` mean the same thing on forge.
   - Normalise `site` when given a URL.
8. **Reward:** penalise turns (or model calls) rather than tool calls, lift or soften the cap, and count only generated tokens, or raise the 8k filter. Currently only 28% of groups survive with signal; a turn penalty gives 94% warm / 59% cold.

Grader and task issues:
- bulk_edit_my_posts is impossible in practice (the whoami is hidden). See item 3.
- Mutate tasks grade success without `done`: 120 rollout successes looped to max turns, which is lenient for a speed objective. Require done, or penalise its absence.
- subscribe_author_forums warm budget 9 is too tight given the hidden ids (75% hit max turns, even among successes).
- top_assignee warm budget 12 is infeasible with 800-char replays and 5+ list pages.
- bulk_tag warm failures are a harness bug (item 1), not model error.
- Teacher cold data was collected at a 1x budget (68 to 76% max-turn), so it is a poor cold SFT source compared with base cold at 3x.
- Retrieve graders look correct: every wrong non-empty answer was really wrong, for example `expected=6 answer='5'`.
- SFT v2 compared with base: same warm success (0.75 vs 0.78), lower cold (0.69 vs 0.84), half the completion tokens and shorter wall time. It does not reduce turns (8.5 warm).
