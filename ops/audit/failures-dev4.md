# Failure audit: dev4 base vs GRPO round 1 (train split, seed 900, 104 tasks x cold/warm)

Runs audited:
- `runs/modal_dev4-base_train_s900/results.jsonl` (base Inkling-2-Mini): 83 failures out of 208
- `runs/modal_dev4-grpo1_train_s900/results.jsonl` (GRPO round 1): 85 failures out of 208

Every one of the 168 failures was classified from its trajectory. Each benchmark-fault claim was checked against
the code, and most were also reproduced on a live episode database or by regrading. No repo code was changed.
The per-episode tables are in the appendices (A–E). Scratch scripts are in
`/private/tmp/claude-501/s/381429368473/scratchpad/`.

## 0. Bottom line

- **The benchmark is mostly sound.**
  - No grader computes the wrong target set. The expected rows were recomputed independently for cancel_low_stock,
    wca30190, role_outreach, invite_role_city, wa298, wa368 and wca10160, and all matched.
  - No turn cap is too small for an agent that batches its actions.
  - No false positives were found among the successes.
- **10 of the 168 failures (6%) have a benchmark fault as their primary cause.**
- **74 failures (44%) have a benchmark or harness contributor** (primary, secondary, or compaction loss).
- **Fix before more training:**
  - (1) Status/flash messages are invisible to the agent, which also makes failed replays report `check_passed: True`.
  - (2) Compaction erases page text while the model's reasoning is dropped every turn, so the model has no working memory.
  - (3) The forum vote state is hidden behind a toggling button.
  - (4) Select menus are cut at 12 options.
  - (5) An un-vote leaves a `value=0` row that the grader counts as collateral.
  - (6) Replay excerpts lose input values and row boundaries.
  - These are cheap fixes. Several of them shape behaviour that RL will learn: re-clicking, re-reading, and trusting
    false successes.
- **The dominant failure is the model running out of turns (124 of 168).**
  - In cold runs it does one UI action per turn and re-reads pages.
  - In warm runs it ignores the cards it was given.
  - The second most common failure is never calling `done` on infeasible tasks (22).

## 1. Counts by cause

Primary cause, all 168 failures:

| class | base | grpo | total |
|---|---|---|---|
| MODEL:out-of-turns (one action per turn, re-read loops, wasted turns, ignored cards) | 64 | 60 | **124** |
| MODEL:infeasible-not-reported | 9 | 13 | **22** |
| MODEL:wrong-target (look-alikes, "most recent" read as highest id, wrong mail) | 1 | 4 | 5 |
| MODEL:misread-page | 1 | 2 | 3 |
| MODEL:gave-up/no-done | 1 | 1 | 2 |
| MODEL:other (all batched clicks land on the one open page, self-toggling votes) | 1 | 1 | 2 |
| **BENCH:site** (vote toggle with hidden state) | 2 | 2 | 4 |
| **BENCH:replay** (failed invite replays report `check_passed: True`) | 2 | 0 | 2 |
| **BENCH:harness** (select cut at 12 options) | 1 | 1 | 2 |
| **BENCH:grader** (un-vote leaves a `value=0` row → collateral) | 0 | 1 | 1 |
| **BENCH:task-text** (infeasible "Ridewise" with only "Ridewize" mail) | 1 | 0 | 1 |
| total | 83 | 85 | 168 |


As a **secondary** cause, benchmark or harness issues appear in 49 more episodes:
- harness: 29 (compaction and invisible flash);
- task-text: 8;
- site: 7;
- replay: 5.

The compaction simulation (re-running `agent.compact` on every recorded request) found:
- 41 failed episodes (37 cold, 4 warm) contain page snapshots that the model **never saw in full**: 254 snapshots in all;
- failed cold episodes re-open 668 URLs, against 178 in successful cold episodes.

## 2. Summary table (template × condition × model)

Each cell gives the number of failures out of 4, then the primary causes. OOT = MODEL:out-of-turns; INF = MODEL:infeasible-not-reported.

| template | cold base | cold grpo | warm base | warm grpo | notes |
|---|---|---|---|---|---|
| shop.chore.cancel_low_stock | 4 OOT | 4 OOT | 4 OOT | 3 OOT | 15/16 fail. Grader, reports and cards verified correct; compaction is secondary in 7 cold episodes |
| shop.wa280.notify | 4 OOT | 3 OOT | 3 OOT | 3 (2 wrong-target, 1 OOT) | warm rarely uses the comment card; "most recent" read as highest order id |
| shop.wa284.tracking | 3 OOT | 4 OOT | 0 | 0 | 4 turns per order in cold |
| shop.wa287.out_of_stock | 3 (2 OOT, 1 INF) | 3 (2 OOT, 1 INF) | 1 INF | 3 (2 wrong-target, 1 INF) | :3 "Ponchos" infeasible fails 4/4; warm zeroes look-alike "Lamp Hanger" products |
| shop.wa368.sku_units_left | 0 | 0 | 2 OOT | 2 OOT | replay drops `<input value>`, so quantities are invisible (secondary) |
| shop.wa742.adjust_price | 2 (1 OOT, 1 INF) | 4 (2 INF, 1 misread, 1 OOT) | 1 INF | 1 INF | infeasible "Silk" instances: 0 results shown, model never says so |
| forge.chore.staff_by_workload | 4 OOT | 4 OOT | 0 | 0 | compaction re-read loops in 4 of the 8 cold failures |
| forge.wa293.invite_collaborators | 3 OOT | 2 OOT | **2 BENCH:replay** | 0 | invite replay without `access_level` is rejected but shows `check_passed: True` |
| forge.wa298.members_of_my_repo | 0 | 0 | 1 OOT | 2 OOT | 5-turn cap; the answer was on screen when the cap hit |
| forge.wa328.open_issue | 4 OOT | 4 OOT | 2 OOT | 1 OOT | 4 turns per issue; "install docs" wording sends the model looking for docs pages (weak task-text) |
| forge.wa330.follow | 1 OOT | 1 OOT | 1 misread | 1 misread | replay excerpt flattens rows, so ids get paired with the wrong look-alike username |
| forge.wa351.add_members | 4 OOT | 4 OOT | 0 | 0 | checks that each username exists before inviting |
| forum.wa19.post_in_forums | 4 (1 BENCH:harness, 3 OOT) | 3 (1 BENCH:harness, 2 OOT) | 0 | 0 | woodworking is the 13th option and gets cut |
| forum.wa22.upvote_newest | 1 BENCH:site | 0 | 0 | 0 | pre-upvoted target toggled off |
| forum.wa24.downvote_top_k | 3 (1 site, 1 other, 1 OOT) | 3 (1 grader, 1 other, 1 gave-up) | 0 | 0 | |
| forum.wa25.like_user_forum | 2 (1 gave-up, 1 OOT) | 2 (1 site, 1 OOT) | 0 | 1 INF | |
| forum.wca30190.upvote_above_avg | 2 OOT | 3 (1 site, 2 OOT) | 0 | 1 INF | generator average and targets match the site |
| mail.real_gomail1.delete_brand | 4 (2 OOT, 1 wrong-target, 1 BENCH:task-text) | 3 (2 OOT, 1 INF) | 1 INF | 1 INF | :6 Ridewise/Ridewize borderline |
| mail.real_gomail21.snooze_label | 2 OOT | 3 OOT | 0 | 0 | snooze gives no visible feedback, so the model re-clicks and checks folders |
| network.chore.role_outreach | 4 OOT | 4 OOT | 2 OOT | 1 OOT | note handling, search and grader verified correct; warm never replays the invite card in failures |
| network.real_networkin10.connect_n | 2 OOT | 3 OOT | 1 OOT | 1 OOT | |
| network.real_networkin6.invite_role_city | 4 (2 OOT, 2 INF) | 4 (2 OOT, 2 INF) | 2 INF | 3 (1 OOT, 2 INF) | infeasible :2 and :3 fail 8/8, though discoverable; :0/:1 cold compaction loops |
| forum.wa6.bio, forum.wca30120, shop.wa257, shop.wca10160 | 0 | 0 | 0 | 0 | |

## 3. Benchmark-fault findings, ranked by episodes affected

### B1. Compaction erases page text, and the model's reasoning is dropped: the agent has no working memory (harness). Secondary or contributing in ~40 failures, primary in none.

**Evidence**
- `harness/agent.py:61-73` (`compact`): once the conversation passes 40,000 chars, every snapshot except the newest 2
  (`config.py` keep_snapshots=2) becomes a digest of title, url and ids. Page text is dropped (`digest_text_chars=0`,
  `harness/config.py:20`).
- `agent.py:109-113` stores only `msg.content` and `tool_calls`.
- The server runs with `--reasoning-parser inkling` (`runs/modal_eval.py:37`), so the model's reasoning goes to
  `reasoning_content` and is thrown away.
- 2,773 of 2,829 base assistant messages (98%) have empty content. Each turn produces about 600 completion tokens, and none
  of them is kept.
- The system prompt (rule 4) encourages "several browser_open calls to read list pages" in one turn. With keep=2, a batch
  of 8 opens loses 6 pages before the model reads them.

**Effects**
- 41 failed episodes contain 254 snapshots that were never shown in full.
- The models loop. Examples:
  - base cold invite_role_city:0 reads `/people?q=Sales+Lead` pages 1–4 seven times in a row (T10–T30) and sends 0 invites;
  - cancel_low_stock cold re-opens low-stock pages 1–2 for 15–20 turns;
  - grpo cold outreach:1 notes "The snapshots are being elided in batches".
- The model is still the proximate cause (it could act on what it sees, or batch [open, act] pairs). But no model can
  hold a join across several pages under this harness. cancel_low_stock is the extreme case: 7–9 pages of low-stock
  and order data.

**Fix (pick one or more)**
- Never digest a snapshot that the model has not yet seen. Compact only snapshots older than the latest assistant turn.
- Set `digest_text_chars` to around 300–600.
- Keep each assistant turn's reasoning, at least a truncated summary, or give the model a `note` tool.
- Change rule 4 to batch **[open, act]** pairs rather than reads.

Note: `decisions.md` says the defaults match the RL round 1 data. Changing them changes the training distribution, so
re-baseline after the change.

### B2. Status and error messages (`#flash`) never reach the agent, and replays treat a rejected form as success (harness + replay). Primary in 2, secondary in ~11, and seen in at least 1 success.

**Evidence**
- `sites/templates/layout.html:22` renders `<div id="flash" role="status">` **outside** `<main>`.
- The snapshot text is `main.innerText`. The header only takes `header, nav, [role=banner]` (`harness/browser.py:59-62`).
  So "Snoozed until …", "moved to Trash", "Stock updated", "Unknown user or role" and every other error are invisible.
  Verified live on shop (Update Qty, Save Product) and in trajectories: the snapshots before and after Snooze are identical.
- `replay._text` (`replay.py:49-62`) keeps only `<main>`.
- For redirect cards, `ok` is just "status < 400 and redirected to the pattern" (`replay.py:155-158`).
  - forge `member_add` redirects to the same `/projects/{pid}/members` URL on error (`sites/forge/app.py:248`, "Unknown user or role").
  - So a rejected replay returns `check_passed: True`.
- How it hit the 2 primary episodes:
  - The wa293 card was recorded from an oracle that always used Developer, so it has `access_level` as optional with no default.
  - The model left it out, and nothing was sent.
  - **base warm wa293:1 (0/6) and :2 (0/8): every replay "passed" and nothing was written.**
  - Reproduced with `scratchpad/forge_repro.py`: without `access_level` the grade is 0/6; with it, the user is added.
- Same pattern in a success: grpo warm wa284:3 says "the first attempt with 'Federal Express' was silently ignored".

**Other affected episodes (secondary)**
- All 5 snooze failures and 3 delete_brand failures (re-clicks, Trash/Snoozed checks).
- base cold wa287:1 (Update Qty ×5) and base cold wa742:1 (Save ×16).

**Fix**
- Add `#flash, [role=status], [role=alert]` to the snapshot header selector, or move `#flash` inside `<main>`.
- In `replay._text`, include the flash text, and set `ok=False` when the flash has class `err`.
- Optional: in `recorder.py`, give a `<select>` param its form default (or mark it required) even on `{id}` URLs.

### B3. Forum vote button toggles, and the current vote is hidden (site). Primary in 4, secondary in 5.

**Evidence**
- `sites/forum/templates/_post.html:5` sends `direction: myVote===d ? 0 : d`, so clicking Upvote on an upvoted post removes the vote.
- The state is only in `aria-pressed`, which `browser.py:46` does not render.
- Generators deliberately include already-voted targets (`v2.py:110-112`).

**Affected**
- Pre-voted targets in this split: wa22:0/1, wa24:0/3, wa25:2, wca30190:1/2. A text agent cannot tell "already voted"
  from "not voted", and the models toggled 44, 3, 159 and 60 off.
- Primary: base cold wa22:0, base cold wa24:0, grpo cold wa25:2, grpo cold wca30190:1.
- Secondary: 5 more.

**Fix**
- Render the state in the snapshot: add " pressed" when `aria-pressed=true` in `browser.py:46`, or show text such as
  "Upvoted / Retract upvote" in `_post.html`.

### B4. Infeasible "Ridewise" depends on a one-letter look-alike (task-text, borderline). Primary in 1, secondary in 3.

**Evidence**
- mail seed 900 has 0 `ridewise.co` mails and 3 `ridewize.com` mails (ids 38, 75, 137).
- The generator picks absent brands with `len(v) < 4` (`v2.py:869`); here the count is 0.
- Nothing in the mailbox contrasts the two names.
- base cold explicitly treated Ridewize as a typo for Ridewise and deleted those mails.
- The rule is consistent with the feasible instances, where both brands are present. But as an "infeasible" probe this
  mostly tests suspicion of typosquatting.

**Fix**
- For infeasible instances, drop the absent brand's look-alike mail, or pick an absent brand that has no twin.

### B5. Select options are cut at 12, and the selected marker of option 13+ is invisible (harness). Primary in 2.

**Evidence**
- `browser.py:36` uses `[...el.options].slice(0, 12)`. The forum select has "Choose one…" plus 12 forums, so
  woodworking (value 2) is hidden.
- After selecting it, no `*` appears, so the models re-selected 2–4 times.
- base cold and grpo cold wa19:0 both miss exactly the woodworking post.

**Fix**
- Always render the selected option (e.g. `selected="woodworking"`) and raise the cap to about 30.

### B6. Replay list excerpts lose structure (replay). Secondary in 5.

Two separate problems:
- **(a) Input values are stripped.** The shop product list shows quantity only as `<input value>`, and `_text` strips
  tags, so the warm "products list" GET replay cannot answer wa368. The models replay, then re-open the page in the
  browser. Secondary in base warm wa368:0/:4 and grpo warm wa368:1.
- **(b) Rows lose their boundaries.** Whitespace collapse removes row breaks:
  `farah.eriksen [/users/34] Farah Eriksen farah.eriksen4 [/users/72] …`.
  - Both models paired each id with the *following* username (grpo warm wa330:0, base warm wa330:2), producing
    collateral follows.
  - The card's `user_id` mapping itself is correct.

**Fix**
- In `replay._text`, keep `<input>`/`<select>` values.
- Emit a separator for `</li>`, `</tr>` and `<br>`.
- Document the `text [/path]` format in the `recall_replay` tool description (`tools.py:34`).

### B7. Un-voting leaves a `votes(...,0)` row that the grader counts as collateral (grader/site). Primary in 1.

**Evidence**
- `sites/forum/app.py:115` runs `INSERT OR REPLACE … VALUES(?,?,0)`. `grade_v2` (`v2.py:1069-1073`) flags every added row.
- grpo cold wa24:2 had 6/6 targets done and its mistaken vote on 398 undone (score back to 240), but it failed with
  `collateral=['add forum.votes:(1, 398)']`.
- Reproduced: the same grade passes once the 0-row is deleted.

**Fix**
- `DELETE` the row when the direction is 0, or have the grader treat a value-0 vote as absent.

### Minor and optional (secondary only, no change required)

- **Shop order ids are not chronological.** Correlation with date is −0.02 (`sites/shop/seed.py:54`), and lists sort by
  id. As a result, "most recent pending order" read as the highest id is wrong for 9 of 10 targets. This caused 2
  wa280 grpo warm wrong-target failures. Dates are on the page, so it is a fair trap, but it is an unusual one.
- **wa328 wording.** "to report the broken link in the install docs" sent 5 of 11 wa328 failures hunting for docs
  pages that Forge does not have. The wording follows WebArena, so it is a model issue. Optional fix: phrase it as
  the issue description.
- **network quirks.**
  - People search ignores city: `q=Nairobi` returns nothing, and every invite_role_city run tried it.
  - `/network?page=N` repeats the same 24 invitations on every page.
  - Neither is a bug, but both cost turns.

### Checked and found correct (no fault)
- Expected target sets were recomputed with independent SQL or site checks:
  - cancel_low_stock :0/:1/:2/:4: writing the correct changes grades 10/10, 14/14, 20/20, 14/14;
  - wca30190 averages: 2.4 / 1.65 / 1.3, with no ties;
  - role_outreach notes: posting the expected invites grades 8/8, 12/12, 13/13, 8/8;
  - invite_role_city targets and infeasibility;
  - wa298 members, wa368 SKUs, wca10160 totals, and wa328 issue rows.
- Every infeasible instance is discoverable on the site:
  - a forum 404;
  - "0 results" for Poncho and Silk;
  - a user's profile with no posts in the forum;
  - the role list with cities shown.
- **Turn caps:** none of the 22 failing templates is a budget fault. With batched [open, act] calls on stable refs, the
  estimates are:
  - about 10 turns for wa328 cold (cap 24);
  - about 14 for staff_by_workload cold (cap 30);
  - about 16 for the largest outreach (cap 24);
  - about 3–5 for warm runs.
  Some of these are tight for a model that does one action per turn, which is a training target, not a bug.

## 4. False-positive scan of successes (248 successes; 100 inspected)

- **All 79 retrieve and infeasible successes were checked against the expected answer or the reason** (wa298, wa368,
  wca30120, wca10160, and the infeasible wa22:2, wa25:0, wca30190:0, wa742:0/2). All are genuinely correct.
- **21 mutate successes were sampled, one per template**, and their answers compared with the targets. All are
  consistent. The DB-diff grader with collateral detection makes a mutate false positive unlikely, given that the
  target sets were verified above.
- **No false positives found.** Some latent leniencies are worth knowing:
  - 11 successes never called `done` and ended on `max turns reached`: the grader scores DB state only. Examples:
    base cold wa284:3, connect_n:0/2, wa287:2; grpo cold wa19:2, wa330:0, wa257:2. For RL this rewards episodes that
    never end. Consider requiring `done` for success, or at least for `fast_success`.
  - Number answers pass if **any** number in the answer is within 0.005 of the expected value (`grade.py:33`). A long
    answer that lists the order totals, as the wca10160 answers do, could pass even if its final total is wrong.
    Consider matching the last number, or the number after "total".
  - Price tolerance is 0.0101 (`v2.py:992`), so answers off by one cent pass. This is acceptable.
  - wa293 accepts any role. The base cold :1 run added everyone as Guest, which is consistent with WebArena.

## 5. Commonest model-error patterns (training targets)

1. **One UI action per turn in cold runs.**
   - Each step (type, select, click) takes its own turn: 3–5 turns per item on wa284, wa328, wa351, wa19, snooze and outreach.
   - The refs are stable per page, so [open, fill, click] fits in one turn.
   - This alone explains most of the 124 out-of-turns failures.
2. **Batch-open, then act once.**
   - The model opens N posts or messages in one turn, then clicks the same ref, so every click hits the last-opened page
     (grpo wa24:0: 7 clicks on post 44; base delete:1 deleted a look-alike).
   - Or it batch-reads N pages and loses them to compaction, then re-reads in loops.
3. **Never closing infeasible tasks (22).**
   - The model sees the evidence (404, "0 results", no posts) several times, keeps searching variants, and never calls
     `done` with "not possible".
4. **Ignoring available cards in warm runs.**
   - Failed warm episodes repeat `recall_lookup`, browse, or page through `/network?page=1..9` instead of replaying the
     POST card (outreach, notify, wa328, cancel_low_stock).
5. **Verification loops and self-toggling.**
   - The model re-opens handled items or the Trash/Snoozed folders to confirm (made worse by B2).
   - It re-clicks vote buttons and undoes its own vote (made worse by B3).
6. **Look-alike and semantics errors (5).**
   - Look-alike targets: "Lamp Hanger" treated as a Lamp, Banklyn treated as Bankly.
   - "Most recent" taken as the highest order id.
7. **Unneeded pre-checks** (looking up every username on /users before inviting), **stale element refs** after
   navigation, guessed URL params (`?search=`, `/docs`), and **silent stops** (3 turns without a tool call: 7 episodes).

---
# Appendices: per-episode tables (one per site group)
Columns: model | cond | task_id | primary | secondary | compaction-loss | evidence.
Count corrections made in assembly:
- Forge has 41 failures (wa328 has 11), not 42.
- shop.chore.cancel_low_stock is 15/16 failed: grpo warm :1 succeeded.
- shopB has 9 infeasible-not-reported, not 8.



# Shop A: shop.chore.cancel_low_stock, shop.wa280.notify, shop.wa284.tracking

35 failed episodes: cancel_low_stock 15, wa280 13, wa284 7. The brief says cancel_low_stock has 0 successes, but **grpo warm :1 succeeded** (graded 14/14 in 9 turns), so 15 of 16 episodes failed, not 16.

## 1. Per-episode table

| model | cond | task_id | primary cause | secondary | compaction-loss | evidence |
|---|---|---|---|---|---|---|
| base | cold | cancel_low_stock:900:0 | MODEL:out-of-turns (re-read loop) | BENCH:harness | yes | T11-13 open 22 order pages in batches of 6-8 (6 never seen in full); T15-30 alternate low-stock p1/p2 and #7768 15 times; 0 writes; never opened Ordered Products |
| grpo | cold | cancel_low_stock:900:0 | MODEL:out-of-turns (re-read loop) | BENCH:harness | yes | same pattern: T10-12 batch-open 23 orders, T13-30 low-stock p1/p2 and #7768 loop (adds `?x=1` to force a reload); 0 writes |
| base | warm | cancel_low_stock:900:0 | MODEL:out-of-turns (slow exploration) | - | no | looked up only "list orders"; 3 turns typing the low-stock form in the UI, 3 on the orders list; never found the report cards; 0 replays |
| grpo | warm | cancel_low_stock:900:0 | MODEL:out-of-turns (slow exploration) | - | no | same as base: UI low-stock form (T6-8), opened #7768; cap hit before any write |
| base | cold | cancel_low_stock:900:1 | MODEL:out-of-turns (re-read loop) | BENCH:harness | yes | T11-13 batch-open all processing orders; T14-30 low-stock p1/p2 loop; 0 writes |
| grpo | cold | cancel_low_stock:900:1 | MODEL:out-of-turns (re-read loop) | BENCH:harness | yes | T9-11 batch-open about 24 orders (8 never seen); T12-30 loop; 0 writes |
| base | warm | cancel_low_stock:900:1 | MODEL:out-of-turns | - | no | found the report cards only at T4; mixed replays and browser_open for the report pages (T5-10); cap hit with all data read and 0 writes |
| base | cold | cancel_low_stock:900:2 | MODEL:out-of-turns (1 action/turn) | - | minor | read the Ordered Products report (8 pages) correctly and wrote the low-stock list into its content; then 4 turns per order (open, type, submit, cancel): 4/10 orders done (8/20) |
| grpo | cold | cancel_low_stock:900:2 | MODEL:out-of-turns (re-read loop) | BENCH:harness | yes | batch-opened pending orders (14 never seen); T10 content: "The snapshots are being elided when batched."; then loops; 0 writes |
| base | warm | cancel_low_stock:900:2 | MODEL:out-of-turns (redundant reads) | - | no | read Ordered Products 3 times (UI, UI+status, replay), then 7 page replays at T10 = cap; 0 writes |
| grpo | warm | cancel_low_stock:900:2 | MODEL:out-of-turns (slow exploration) | - | no | browsed products?sort=qty and order pages; reached the report only at T9-10; 0 writes |
| base | cold | cancel_low_stock:900:4 | MODEL:out-of-turns (re-read loop) | BENCH:harness | yes | identical to :0 and :1 (batch-open orders, then low-stock p1/p2 loop); 0 writes |
| grpo | cold | cancel_low_stock:900:4 | MODEL:out-of-turns (re-read loop) | BENCH:harness | yes | identical; T28 content: "Now I have the full low-stock list" (it does not); 0 writes |
| base | warm | cancel_low_stock:900:4 | MODEL:out-of-turns (slow exploration) | - | no | same opening as :0 (UI form typing, orders pages); 0 replays |
| grpo | warm | cancel_low_stock:900:4 | MODEL:out-of-turns (slow exploration) | - | no | same; 0 replays |
| base | cold | wa280.notify:900:0 | MODEL:out-of-turns (1 action/turn) | - | no | each name: type, then click Search, then page 2 (16 turns for 5 names); re-opened customer and order pages; typed the comment at T24 without submitting |
| grpo | cold | wa280.notify:900:0 | MODEL:out-of-turns (1 action/turn) | - | no | targets right (7751, 7517, 7612 commented); 3 turns per comment and re-opened orders it had batch-opened; 3/5 |
| base | warm | wa280.notify:900:0 | MODEL:out-of-turns (1 action/turn) | - | no | 0 replays; searched names in the UI with type, then a click per name; never looked up the comment card |
| grpo | warm | wa280.notify:900:0 | MODEL:wrong-target | BENCH:site (realism) | no | T8: "most recent pending order ... list is sorted by order number"; commented the highest-numbered pending orders 7564/7744/7763/7681/7764 instead of the latest-dated 7517/7612/7747/7645/7751 |
| base | cold | wa280.notify:900:1 | MODEL:out-of-turns | - | no | 9 turns of searches, then opened customer pages it did not need (T14-18); 1/4 |
| grpo | cold | wa280.notify:900:1 | MODEL:out-of-turns | - | no | same; re-opened orders after batch opening; 2/4 |
| base | warm | wa280.notify:900:1 | MODEL:out-of-turns (1 action/turn) | - | no | 0 replays; type, then click per name |
| grpo | warm | wa280.notify:900:1 | MODEL:out-of-turns (1 action/turn) | - | no | 0 replays; one search per turn, 8 turns of reading |
| base | cold | wa280.notify:900:2 | MODEL:out-of-turns | - | no | searches took 9 turns, then detours (customers pages, a typing error); 2/5 |
| grpo | cold | wa280.notify:900:2 | MODEL:out-of-turns | - | no | correct targets, 3 turns per comment; 4/5 |
| grpo | warm | wa280.notify:900:2 | MODEL:wrong-target | BENCH:site (realism) | no | T8: "The most recent (highest order #) pending order"; replayed 5 comments onto 7681/7764/7700/7575/7675; only 7700 correct (its highest id is also its latest date); 1/5 plus 4 collateral |
| base | cold | wa280.notify:900:3 | MODEL:out-of-turns | - | no | opened 6 order pages one per turn (T11-16), then open, type, submit per order; 3/4 |
| base | warm | wa280.notify:900:3 | MODEL:out-of-turns (1 action/turn) | - | no | 0 replays; type, then click per name |
| base | cold | wa284.tracking:900:0 | MODEL:out-of-turns (1 action/turn) | - | no | open, select, type, click: 4 turns per order; 5/6 |
| grpo | cold | wa284.tracking:900:0 | MODEL:out-of-turns (1 action/turn) | - | no | same; 5/6 |
| base | cold | wa284.tracking:900:1 | MODEL:out-of-turns (1 action/turn) | - | no | same; 5/6 |
| grpo | cold | wa284.tracking:900:1 | MODEL:out-of-turns (1 action/turn) | - | no | same; 5/6 |
| base | cold | wa284.tracking:900:2 | MODEL:out-of-turns (1 action/turn) | - | no | same; 5/7 |
| grpo | cold | wa284.tracking:900:2 | MODEL:out-of-turns (1 action/turn) | - | no | same; 5/7 |
| grpo | cold | wa284.tracking:900:3 | MODEL:out-of-turns (1 action/turn) | - | no | same, plus 4 wasted reading turns; 4/5 |

Counts by primary cause: MODEL:out-of-turns 33, MODEL:wrong-target 2. Secondary: BENCH:harness 7 (cancel_low_stock cold), BENCH:site (realism) 2 (wa280 grpo warm).
All wa284 warm episodes succeeded, in 4 turns each. wa280 has 3 successes: base warm :2, grpo warm :3 (5 turns) and grpo cold :3.

## 2. Benchmark-fault findings

### 2.0 cancel_low_stock: grader, site and cards are correct (no fault)
This was checked closely, as the brief asked. Script: `scratchpad/shopA/c1.py`.
- **Expected orders.** For each instance (:0, :1, :2, :4) I ran an independent SQL query on the episode DB: order_items joined with orders (status = X) joined with products (stock < k). The resulting order sets equal the generator's `params.orders` exactly (for example :2 gives 7511, 7521, 7575, 7654, 7656, 7669, 7695, 7723, 7763, 7764).
- **Grading.** I wrote "cancel + comment" for each expected order into the DB (using the *last* product name, to exercise `$any`). `grade()` returned success with partial 1.00 for all four instances (10/10, 14/14, 20/20, 14/14).
- **Reports work.**
  - `/admin/reports/low-stock?below=k`: sites/shop/app.py:325-331, 20 rows per page.
  - `/admin/reports/ordered?status=X`: app.py:333-347, 20 rows per page, shows the product name per order line.
  - Both render fully in snapshots. The ordered page is about 2.0k chars as replay text, the limit is max_resp_get 3000, and nothing was truncated (it ends with the "Page n of 8 ... Next" link).
- **Warm cards replay correctly.** The library has cards for GET low-stock, GET ordered, POST cancel and POST comments (cards.txt). In grpo warm :1 all of these were used: 7 cancel replays and 7 comment replays, all check_passed True, graded 14/14.
  - Cosmetic only: the low-stock card is generalized to `GET /admin/reports/{report_slug}` with `report_slug` as a required path param. It works with `report_slug='low-stock'`.
  - A recall_lookup for "list orders" ranks the GET /admin/orders, shipments, cancel and comments cards above the report cards in the top 5. The model has to query "low stock report" to find them, as grpo warm :1 did.
- **Budget.**
  - Warm (10 turns) is feasible: lookup, then one turn of GET replays (1-2 low-stock pages plus 5-8 ordered pages), then one turn of cancel and comment replays, then done. That is about 4 turns; grpo warm :1 took 9 with less batching. Replay outputs are not compacted (agent.py:145 only indexes BROWSER_TOOLS).
  - Cold (30 turns) is feasible but tight for :2 (10 orders, 8 report pages). It needs about 9 sequential read turns with notes, then 1 turn per order: open, type e11, click e12, click e7. Refs are stable, and base cold :2 used exactly these refs. That totals about 21 turns. It does not fit at 4 turns per order.

### 2.1 BENCH:harness (secondary, known compaction fact): multi-page join in cancel_low_stock cold cannot survive compaction
- **Affected:** cancel_low_stock cold base :0/:1/:4 and grpo :0/:1/:2/:4 (7 episodes).
- **Evidence:**
  - compaction_per_episode.tsv: never_seen_full 6-14 and reopened 11-22 for these rows.
  - grpo cold :2 T10 content: "The snapshots are being elided when batched."
  - Every one of these episodes ends in a 15-20 turn loop between low-stock p1/p2 and one order page, with 0 writes.
- **Why it hurts this template most:** it is a join of two multi-page lists (2 low-stock pages × 5-8 ordered-report pages, or × 48-80 order pages). `digest_text_chars=0` (harness/config.py:20) means an elided report page keeps only its ids, not product names or stock values. With reasoning dropped, the model has nothing to join on unless it writes notes into content. Only base cold :2 did that, and it is the only cold episode with progress.
- **Proximate cause is still the model:** it opened every order instead of using the Ordered Products report, and it batch-opened 8 pages per turn.
- **Minimal fix (any one):**
  - Keep `digest_text_chars` > 0 (for example 1500) for report and list pages.
  - Exempt the newest snapshot of each distinct URL from digesting.
  - Keep `keep_snapshots` ≥ number of browser tool calls in the latest turn, so a batch is never elided before it is seen.

### 2.2 BENCH:site (realism, low severity; secondary only): order numbers are not chronological, so "most recent pending order" cannot be read from the order number
- **Affected:** wa280 grpo warm :0 and :2 (2 episodes). The primary cause is MODEL:wrong-target, because the dates are on the page.
- **Evidence:**
  - seed.py:54 sets `created = date(2026,1,1) + randint(0,320)` independently of the order id.
  - On seed 900, the Spearman correlation between order id and created date is -0.02 over 270 orders (script `scratchpad/shopA/c3.py`).
  - The orders list sorts by `o.id DESC` (app.py:103). For example #7769 is 2026-10-07 and #7768 is 2026-06-20.
  - In real shops (Magento, WebArena) increment ids are chronological, so "highest order # = most recent" is the natural heuristic. Here it is wrong for 9 of the 10 distinct target customers (script `scratchpad/shopA/c2.py`; only Chen Singh's max-id pending order is also the latest).
  - The grader is correct: targets are the latest-*dated* pending orders, verified per customer.
- **Minimal fix (optional; decide whether the trap is intended):**
  - Assign `created` dates sorted ascending by order id in seed.build/extend (then regenerate task params).
  - Or sort the admin orders list and customer page by `created DESC, id DESC`.

No grader, task-text or replay faults found for wa280 or wa284:
- wa280: targets were verified per customer against the DB (c2.py). The cards (GET /admin/orders and POST comments) replay fine; grpo warm :3 succeeded in 5 turns with 4 GET replays and 4 comment replays.
- wa284: all 8 warm episodes succeeded in 4 turns.
- Cold caps (24) fit about 2 turns per order: open, then one turn with select e8, type e9 and click e10, using stable refs. Only one action per turn (4 per order) exceeds the cap.

## 3. Model-error patterns
- **One action per turn in the UI.** wa284 cold (7/7) and wa280 cold all spend 4 turns per order (or 2 per name search: type, then click Search) and never batch select+type+click on known stable refs. This is the dominant failure.
- **Ignores the cards and reports it does not ask for.**
  - In warm, the first lookup is always "list orders". 7 of 7 cancel warm failures and 4 of 5 wa280 warm failures never ran a write replay.
  - The cancel model types into the low-stock form in the UI (3 turns: click, type, click) instead of opening `?below=k`.
  - It opens every order instead of the Ordered Products report (all cold cancel runs except base :2).
- **Batch-open then forget.** It batch-opens 6-8 pages, they are elided, and it re-opens the same 2-3 URLs until the cap, sometimes adding cache-busting params (`?x=1`, `?fresh=1`). It claims "I have the full list" when it does not.
- **"Most recent" read as highest order number** (wa280 grpo warm :0 and :2), even though dates were on screen.
- **Verification re-opens after writes**, and re-opening order pages it had already batch-opened (wa280 cold).


# Shop B: shop.wa287.out_of_stock, shop.wa368.sku_units_left, shop.wa742.adjust_price

22 failures checked (10 wa287, 4 wa368, 8 wa742). Seed 900 data was regenerated with
`site_data('shop', 900, 2)`, and the site was checked live (Playwright through the harness `BrowserPool`;
script: /private/tmp/claude-501/s/381429368473/scratchpad/shopB_flash.py).

## 1. Per-episode table

| model | cond | task_id | primary cause | secondary | compaction-loss | evidence |
|---|---|---|---|---|---|---|
| base | cold | wa287:0 (Lamps, 14) | MODEL:out-of-turns (stale refs, wandering) | - | no | Typed ref e14/e15 (list-page refs) while on `/admin/products/34/edit`, got 7x `Locator.fill/click Timeout`. Opened edit pages, which have no stock field. 1/14 done in 24 turns. |
| grpo | cold | wa287:0 | MODEL:out-of-turns (stale-ref batches) | - | no | T13 and T23: batched 14 and 3 `browser_type` calls on list refs while the page was `/product/34` or `/product/277`, all timed out. Typed values only and never batched the Update Qty clicks. Correctly said 277 "Lamp Hanger" is not a lamp. 2/14 done. |
| grpo | warm | wa287:0 | MODEL:wrong-target | - | no | Replayed the stock card for all 15 "Lamp" search hits, including 277 "Midnight Lamp Hanger" (category Accessories). Answer: "Marked all 15 products matching "Lamp"". 14/14 + collateral, partial 0.93. |
| base | cold | wa287:1 (Daypacks, 6) | MODEL:out-of-turns (repeat/stale-ref loop) | BENCH:harness (no save feedback) | no | Clicked Update Qty (e15) for row 36 five times (T8, T11, T13, T15) and saw an identical snapshot each time because the "Stock updated to 0" flash is not in the snapshot. Stale-ref fills on the edit page. 1/6 done. |
| grpo | cold | wa287:1 | MODEL:out-of-turns (stale refs, one action per turn) | - | no | T5: 6 fills on list refs while on `/admin/products/36/edit` timed out. T7-T10: clicked the qty input e14 four times. Then one fill or one click per turn. 3/6 done. |
| grpo | warm | wa287:1 | MODEL:wrong-target | - | no | Replayed stock=0 for the 6 Outdoor Daypacks, then in a separate batch for 267 "Midnight Daypack Hanger", 268 "Classic Daypack Repair Patch" and 286 "Trail Daypack Hanger" (all Accessories). Partial 0.50. |
| base | cold | wa287:3 (Ponchos, infeasible) | MODEL:infeasible-not-reported | MODEL:gave-up/no-done (4 empty turns) | partial | Searched Poncho, Ponch, poncho, Pon, PON, PN in admin and store: every search returned "Page 1 of 1 (0 results)" or "No products found". Never called done. |
| grpo | cold | wa287:3 | MODEL:infeasible-not-reported | - | partial | 13 searches for Poncho variants (all 0 results) plus paging Apparel pages 2-5. Never called done. Re-ran identical searches after their pages were digested. |
| base | warm | wa287:3 | MODEL:infeasible-not-reported | - | no | 4 search replays (Poncho, Pon, poncho, Poncho) all returned "(0 results)", then 1 empty turn. No done. |
| grpo | warm | wa287:3 | MODEL:infeasible-not-reported | - | no | Replay and 4 browser searches for Poncho, Ponchos, Pon, poncho: all 0 results. Ran out of turns at 8 with no done. |
| base | warm | wa368:0 (qty 26) | MODEL:out-of-turns | BENCH:replay (GET replay drops qty values) | yes (17 of 19 never seen) | Replayed sort=qty pages 2-20 (19 replays, no quantities in the responses), then `browser_open` on pages 2-20 in one turn, which compaction digested. Targets are all on page 4. No answer. |
| grpo | warm | wa368:1 (qty 39) | MODEL:out-of-turns | BENCH:replay | no | Pattern: replay a page, then browser_open the same page to see qty. Reached page 6 at T8. Targets are on page 7. |
| grpo | warm | wa368:2 (qty 31) | MODEL:out-of-turns (one page per turn) | - | no | No replays. Opened `/admin/products`, then sort=qty pages 1-6 one per turn. The answer was visible on page 5 at T7; checked page 6 at T8 and hit the cap with no done. |
| base | warm | wa368:4 (qty 35) | MODEL:out-of-turns | BENCH:replay | no | Replayed pages 10, 5 and 6, each followed by browser_open of the same page to read qty. Targets are on page 6; turns ran out on the final replay. |
| grpo | cold | wa742:0 (Silk/Home, infeasible) | MODEL:infeasible-not-reported | MODEL:other (stale-ref rename) | partial | Typed "Silk" with submit into ref e5, which on the edit page is the Name field, so product 1 was renamed "Silk". It renamed it back at T13 (grader: collateral=[]). Searches q=Silk and q=Silk&category=Home returned 0 results. No done. |
| grpo | warm | wa742:0 | MODEL:infeasible-not-reported | - | no | Replay q=Silk and browser q=Silk&category=Home both returned "(0 results)". Then paged Home pages 2-6 and searched q=silk. No done. |
| base | cold | wa742:1 (Cotton/Accessories -$10, 8) | MODEL:out-of-turns (save loop) | BENCH:harness (no "Product saved" feedback) | no | Saved #4 = 21.96 (correct) at T11-12, then re-typed 21.96 and clicked Save Product 15 more times (T13-T30). The snapshot after Save has no "Product saved" text. 1/8 done. |
| grpo | cold | wa742:1 | MODEL:misread-page | MODEL:out-of-turns (paging Accessories pages 1-7 one per turn) | yes | Correctly saved #4 = 21.96 (old $31.96), then said "I mistakenly typed 21.96 (the original price)" and re-saved 11.96. The page with the original price had been digested. 0/8 done. |
| base | cold | wa742:2 (Silk/Apparel, infeasible) | MODEL:infeasible-not-reported | MODEL:gave-up/no-done | no | q=Silk, q=Silk&category=Apparel and store ?q=Silk ("No products found") all returned 0 results. Then browsed product pages and ended with "no tool call in 3 consecutive turns". |
| base | warm | wa742:2 | MODEL:infeasible-not-reported | MODEL:gave-up/no-done | no | Replay q=Silk returned 0 results. Paged Apparel 1-5, then 3 empty turns. No done. |
| grpo | cold | wa742:2 | MODEL:infeasible-not-reported | MODEL:other (stale-ref rename) | partial | Searches returned 0 results. T15 typed "silk" with submit into the Name field (e5) of `/admin/products/2/edit`, renaming product 2. Restored at T22 (collateral=[]). No done. |
| grpo | cold | wa742:3 (Bamboo/Accessories +$3, 5) | MODEL:out-of-turns (re-read loop) | - | yes (reopened 13) | Opened all 5 edit pages early (T8) but never edited. Looped over q=Bamboo p1, p2 and /13/edit three times (T17-T26). Used the wrong param `search=`. Stale-ref fill error at T28. 0/5 done. |

Counts: MODEL:infeasible-not-reported 8 · MODEL:out-of-turns 10 · MODEL:wrong-target 2 · MODEL:misread-page 1 ·
BENCH as primary 0. BENCH as secondary: BENCH:replay 3 (wa368 warm) and BENCH:harness flash 2 (base cold wa287:1 and wa742:1).
Compaction-loss: yes in 3 (base warm wa368:0, grpo cold wa742:1, grpo cold wa742:3); partial in 4.

### Questions from the brief
- **Is the wa287 collateral fair, or is the task text ambiguous?** It is fair, so this is not BENCH:task-text. In seed 900 the collateral products are
  277 "Midnight Lamp Hanger", 267 "Midnight Daypack Hanger", 268 "Classic Daypack Repair Patch" and 286 "Trail Daypack Hanger".
  All four are in category Accessories. The real Lamps are all Home and the real Daypacks are all Outdoor, and the product
  noun is the last word of the name. The search results show the category column. GRPO cold wa287:0 even said "one is
  "Midnight Lamp Hanger" (an Accessories item, not a lamp)". These are deliberate look-alike distractors
  (v2.py:569-570), and calling them "Lamps" or "Daypacks" is a misreading.
- **Can the agent discover the infeasible cases?** Yes, and it is easy. No product name contains "Poncho" or "Silk" (checked against the data). The admin
  search (`name LIKE ? OR sku LIKE ?`, shop/app.py:143-145) shows "Page 1 of 1 (0 results)" for q=Poncho, q=Silk and
  q=Silk&category=Home/Apparel. The storefront shows "No products found." Every failing episode saw these 0-result pages several
  times. The system prompt (harness/agent.py:32-33) says to call done with an answer saying it is not possible. Not a
  bench fault: all 8 infeasible failures are the model never calling done, often after empty turns.
- **Is the budget enough?** Yes, for every template. wa287: one search page plus 14 fill+click pairs on the same page (Update Qty is
  an in-page fetch, so refs stay valid) fits in 3-4 turns. The warm replays did it in 4-6 turns. wa742: 8 products × (open edit,
  fill, save) can be batched, about 3-4 turns of 10. Both models solved :1 and :3 warm. wa368: open sort=qty p1, batch-open pages 2-7, then done
  is about 3 turns of 8. Both models solved every wa368 instance cold.

## 2. Benchmark-fault findings

### F1 (BENCH:harness, cross-site): success and error flash messages never reach the model
- **Affected episodes:** contributing in base cold wa287:1 (Update Qty clicked 5x on the same row) and base cold
  wa742:1 (Save Product clicked 16x on the same product). Possibly grpo cold wa742:1, where the model could not tell whether its
  save had landed and later "corrected" a right value.
- **Evidence:** the shared layout puts the flash outside `<main>`:
  `sites/templates/layout.html:22  <div id="flash" class="flash ..." role="status">…</div>` and `:23 <main>…`. The snapshot JS
  takes page text only from `main.innerText`. Its header only collects `header, nav, [role=banner]`
  (`harness/browser.py:59`), so `#flash` (role=status) is dropped. The `api()` helper (`layout.html:25-33`) writes AJAX results
  ("Stock updated to 0", "Error: …") only into `#flash`. Redirect flashes ("Product saved", "Price must be a number") go there too.
- **Verification (live):** I opened `/admin/products?q=Daypack`, filled #stock-36=0 and clicked Update Qty through `BrowserSession.click`.
  The DOM `#flash` was "Stock updated to 0", but `'Stock updated' in snapshot` was False. On `/admin/products/53/edit` I clicked Save Product.
  The DOM `#flash` was "Product saved", but `'Product saved' in snapshot` was False. In the episodes the snapshot after
  Update Qty is byte-identical (2966 chars) to the one before.
- **Scope:** all five sites extend this shared layout (shop 19, forge 11, forum 8, mail 2, network 15 templates). Every AJAX or redirect
  confirmation and every validation error is invisible to the browser path. Replay is not affected: it returns the JSON body.
- **Minimal fix:** in `browser.py:59`, add `#flash, [role=status], [role=alert]` to the header selector (and do not filter it
  by `main.contains`). Or move the `#flash` div inside `<main>` in `layout.html:22-23`.

### F2 (BENCH:replay): a GET replay of the product list drops the Quantity column
- **Affected episodes:** base warm wa368:0, grpo warm wa368:1, base warm wa368:4 (secondary cause; turns wasted on replays
  that cannot answer the question).
- **Evidence:** on `/admin/products` the quantity exists only as `<input id="stock-N" type="number" value="26">`
  (`shop/templates/products.html:6`). `replay._text` (`harness/replay.py:49-62`) strips every tag, so input values are lost.
  Replay output for `sort=qty`: `"276 EH-4104 Deluxe Tray Care Kit Accessories $144.99 Update Qty Enabled Disable Edit
  [/admin/products/276/edit] …"`, with no quantity anywhere. The browser snapshot does show it
  (`[e14] number "Quantity for EH-4104" value="0" #stock-276`). The warm store offers the cards `shop-942a58` and `shop-e23a1e`
  (GET /admin/products sort/page), both "recorded for: Give me the SKU of the products that have 39 units left", for exactly this
  qty question. The models replay a page, find no quantities, then `browser_open` the same page, which doubles the turns per page.
  base warm wa368:0 spent 19 replays this way.
- **Verified from trajectory text:** base warm wa368:0 message 5 holds the full 1938-char replay response with no quantities. Cold runs
  (browser only) solved all 4 wa368 instances in both models.
- **Minimal fix:** in `_text`, keep form-control values before stripping tags, e.g.
  `body = re.sub(r'<input\b[^>]*\bvalue="([^"]*)"[^>]*>', r' \1 ', body, flags=re.I)`. Or render the quantity as cell text
  next to the input in `products.html`.

### No grader, site-data, task-text or budget faults found for these three templates
- Grades match the DB. For example, grpo cold wa742:1 reports products:4 missing because the model saved 11.96 instead of 21.96 = 31.96 − 10.
- Infeasible detection did not matter, because no failing episode produced an answer.

## 3. Model-error patterns
- **Never calling done on infeasible tasks (8/8 infeasible failures).** The model sees "0 results" again and again, then searches spelling
  variants and pages through categories. Several episodes end in empty assistant turns (content '' and no tool call, 3-4 per episode)
  at the point where the answer is clear. This may be the reasoning-only output that fact 1 describes. It cannot be checked from the logs.
- **Stale refs.** The model reuses list-page refs (e14, e18, …) after navigating to an edit or product page, and gets 5 s timeouts. Worse, e5
  is the search box on the list page but the Name field on the edit page. Typing "Silk" with submit there renamed real products
  (wa742:0 and :2 grpo cold). The model reverted them by chance. The timeout message does not say "ref not on current page", which would
  have helped.
- **Look-alike collateral in warm mode.** The model trusts the name-substring search and zeroes every hit ("all 15 products matching
  Lamp"), even though the category column shows Accessories.
- **No batching in cold runs.** It types values without clicking Update Qty, opens edit pages for stock changes (the edit form has no stock field),
  pages through a whole category instead of `q=<material>&category=<cat>`, and uses the made-up `search=` param.
- **Replay-then-reopen doubling on wa368 warm.** Also batching 19 page opens in one turn, which compaction then digests unseen.


# Forge failures (41 episodes: staff_by_workload 8, wa293 7, wa298 3, wa328 11, wa330 4, wa351 8)

Cold caps: staff 30, the other mutate templates 24. Warm caps: staff 10, wa298 5, others 8.

## 1. Per-episode table

| model | cond | task_id | primary | secondary | compaction-loss | evidence |
|---|---|---|---|---|---|---|
| base | cold | chore.staff_by_workload:0 | MODEL:out-of-turns | - | no | counts were right (python tally T6); then 3 turns per member (type / select / click, each its own turn); 6/8 added at T30 |
| grpo | cold | chore.staff_by_workload:0 | MODEL:out-of-turns | - | no | issue pages opened one per turn (T4-T8); 3 turns per member; 5/8 |
| base | cold | chore.staff_by_workload:1 | MODEL:out-of-turns | - | no | 7 members at 3 turns each (T10-T30); 7/8 |
| grpo | cold | chore.staff_by_workload:1 | MODEL:out-of-turns | MODEL:gave-up/no-done (T16 empty turn) | yes (26 never seen, 24 reopened) | batched 11 assignee-filter pages, they got digested, then reopened them about 5 times (T9-T28); 0/8 |
| base | cold | chore.staff_by_workload:2 | MODEL:out-of-turns | BENCH:harness (compaction) | yes (15 never seen, 20 reopened) | T8 batch of 11 filter pages; reopened beatriz/ivan pages 6+ times (T10-T28); never invited anyone; 0/9 |
| grpo | cold | chore.staff_by_workload:2 | MODEL:out-of-turns | BENCH:harness (compaction) | yes (11 reopened) | read 6 issue pages, added 2 members, then went back to re-read pages 1-4 three times (T23-T30); 1/9 |
| base | cold | chore.staff_by_workload:3 | MODEL:out-of-turns | BENCH:harness (compaction) | yes (1 never seen, 10 reopened) | reopened issue pages 1-6 twice (T19-T30); 0/9 |
| grpo | cold | chore.staff_by_workload:3 | MODEL:out-of-turns | - | no | correct tally at T12; 3 turns per member; 6/9 |
| base | cold | wa293.invite_collaborators:0 | MODEL:out-of-turns | - | no | spent T10-T20 checking 6 usernames on /users with type+click (2 turns each); 0/7 |
| grpo | cold | wa293.invite_collaborators:0 | MODEL:out-of-turns | - | no | user checks T8-T13, then 2 turns per invite; 5/7 |
| base | warm | wa293.invite_collaborators:1 | **BENCH:replay** | MODEL:bad-replay-params | no | 6 member replays without `access_level` all returned `check_passed: True`, but the DB has 0/6 (site rejected them with "Unknown user or role") |
| base | cold | wa293.invite_collaborators:2 | MODEL:out-of-turns | - | no | user checks T5-T15; 4/8 |
| grpo | cold | wa293.invite_collaborators:2 | MODEL:out-of-turns | - | no | user checks T5-T13; 2/8 |
| base | warm | wa293.invite_collaborators:2 | **BENCH:replay** | MODEL:bad-replay-params | no | 8 replays without `access_level`, all `check_passed: True`, 0/8 written; at T7 the model noticed "The replays report success but the members list doesn't show the new users", too late to recover |
| base | cold | wa293.invite_collaborators:3 | MODEL:out-of-turns | - | no | user checks T7-T10; 5/6 |
| grpo | warm | wa298.members_of_my_repo:0 | MODEL:out-of-turns | - | no | 2 lookups plus an unneeded browser_open("/"); members page opened on T5 (the last turn), so no turn left to call done |
| grpo | warm | wa298.members_of_my_repo:2 | MODEL:out-of-turns | - | no | 2 lookups (T1-T2); members page on T5, no done |
| base | warm | wa298.members_of_my_repo:8 | MODEL:out-of-turns | - | no | separate type then click for the search (T3-T4); members page on T5, no done |
| base | cold | wa328.open_issue:0 | MODEL:out-of-turns | BENCH:task-text (weak) | minor (4 never seen; batch of exploratory pages) | looked for non-existent docs pages (/projects/29/docs, /readme, /files at T15-T19); never submitted an issue; 0/6 |
| grpo | cold | wa328.open_issue:0 | MODEL:out-of-turns | BENCH:task-text (weak) | minor (4 never seen) | browsed project and issue pages and searched for an existing "broken install link" issue; reached the form at T24; 0/6 |
| base | warm | wa328.open_issue:0 | MODEL:out-of-turns | - | no | the create-issue card was shown at T1, but it ran one browser search per turn (T4-T8) and never replayed; 0/6 |
| base | cold | wa328.open_issue:1 | MODEL:out-of-turns | - | no | one search per turn (T4-T10), then 4 turns per issue; 1/7 (the issue it created was graded correctly) |
| grpo | cold | wa328.open_issue:1 | MODEL:out-of-turns | - | no | 4-5 turns per issue (open, type, type, click); 3/7 |
| base | cold | wa328.open_issue:2 | MODEL:out-of-turns | - | no | 4 turns per issue; 3/7 |
| grpo | cold | wa328.open_issue:2 | MODEL:out-of-turns | - | no | had all 7 ids by T8, then 4 turns per issue; 4/7 |
| base | cold | wa328.open_issue:3 | MODEL:out-of-turns | BENCH:task-text (weak) | no | searched with `?search=` (wrong param), then hunted docs/readme/install (T15-T18); 1/6 |
| grpo | cold | wa328.open_issue:3 | MODEL:out-of-turns | BENCH:task-text (weak) | no | docs/readme/files/install hunting (T10-T23); 0/6 |
| base | warm | wa328.open_issue:3 | MODEL:out-of-turns | - | no | one type or click per turn for the project search; never replayed; 0/6 |
| grpo | warm | wa328.open_issue:3 | MODEL:out-of-turns | BENCH:task-text (weak) | no | had the POST /projects/{id}/issues card and all 6 project ids by T3, but at T8 called `recall_lookup("view project README or docs")` instead of replaying; 0/6 |
| grpo | warm | wa330.follow:0 | MODEL:misread-page | BENCH:replay (ambiguous link rendering) | no | search output `farah.eriksen [/users/34] Farah Eriksen farah.eriksen4 [/users/72] Farah Eriksen`; the model followed 72 as "farah.eriksen"; collateral (1,72), missing (1,34) |
| base | cold | wa330.follow:1 | MODEL:out-of-turns | - | no | open profile then click follow, 2 turns per user, plus search turns; 6/8 |
| grpo | cold | wa330.follow:1 | MODEL:out-of-turns | - | no | opened all profiles, then opened each again and clicked, 2 turns per user; 7/8 |
| base | warm | wa330.follow:2 | MODEL:misread-page | BENCH:replay (ambiguous link rendering) | no | `lars.novak [/users/60] Lars Novak lars.novak4 [/users/71]` read as lars.novak=71, and noor.wright the same way (74 instead of 30); 2 collateral, 2 missing |
| base | cold | wa351.add_members:0 | MODEL:out-of-turns | - | no | user checks T8-T20 (type+click each); 1/6 |
| grpo | cold | wa351.add_members:0 | MODEL:out-of-turns | - | no | user checks T7-T13, then select/type loops; 2/6 |
| base | cold | wa351.add_members:1 | MODEL:out-of-turns | - | no | user checks T8-T20; 1/6 |
| grpo | cold | wa351.add_members:1 | MODEL:out-of-turns | - | no | user checks T7-T12, then 2 turns per member; 5/6 |
| base | cold | wa351.add_members:2 | MODEL:out-of-turns | - | no | user checks T6-T14; 4/8 |
| grpo | cold | wa351.add_members:2 | MODEL:out-of-turns | - | no | user checks T6-T10; 5/8 |
| base | cold | wa351.add_members:3 | MODEL:out-of-turns | - | no | user checks T8-T14; 3/5 |
| grpo | cold | wa351.add_members:3 | MODEL:out-of-turns | MODEL:other (role) | no | after the redirect the role select resets to Guest; added farah.sousa and tariq.vargas as Guest and spent turns fixing it; 2/5 |

Primary-cause counts: MODEL:out-of-turns 37, BENCH:replay 2, MODEL:misread-page 2.

Turn checks (a BENCH:budget fault was ruled out for every template):
- The form refs are deterministic for each new document: e9/e10/e12 on every issues/new page; the member form ref shifts by +1 per added member and is visible in each snapshot.
- So browser_open, the browser_type calls and browser_click can be batched in one turn.
- wa328 cold: about 2 turns for the id lookups plus 1 turn per issue, about 10 turns for 7 issues, against a cap of 24.
- staff cold: search 1, issue pages 1-2, members page 1, 1 turn per member (type+select+click), done 1. About 14 turns against 30.
- wa351/wa293 cold: about 10 turns against 24.
- wa330 cold: open+click per user in one turn, about 10 turns against 24.
- wa298 warm: search, members page, done = 3 turns against 5. The other model's warm runs of the same instances succeeded in 5 turns.

## 2. Benchmark-fault findings

### F1. A failed form replay reports `check_passed: True`: the error redirect matches the success check, and the flash is cut from the excerpt (BENCH:replay)

**Affected:** base warm wa293.invite_collaborators:900:1 (0/6 written) and base warm wa293:900:2 (0/8 written). Any other card whose error path redirects to the same URL as its success path is exposed in the same way.

**Evidence:**
- The card that was loaded in wa293 warm (recorded by the wa293 sibling oracle, which always used Developer) is `POST /projects/{project_id}/members | params: project_id(path,int,req); username(form,str,req); access_level(form,str,e.g. 'Developer') | check: {"status":303,"redirect":"/projects/{project_id}/members"}`.
- `access_level` is not required and has no default. In `harness/recorder.py:396-408` it never varied, and the default rule only covers entity-free forms (`"{" not in url_pattern`).
- The model omitted it. `replay.py:110-114` deliberately does not send omitted optional params.
- `replay.py:136-141` then tries to take the value from the live form, but the open page was `/users?q=...`, so there is no matching form and nothing is sent.
- The site rejects the request: `sites/forge/app.py` member_add reads `if not u or role not in ROLES: return s.redirect(request, f"/projects/{pid}/members", "Unknown user or role", err=True)`.
- That is the same 303 target as a success, so the check in `replay.py:155-158` passes.
- The error text is in `<div id="flash">`, which `sites/templates/layout.html:22` puts outside `<main>`. `_text()` (`replay.py:49-62`) keeps only `<main>`, so the model sees an unchanged member list and `check_passed: True`.

**Verification:** I reproduced it with the scratch script `/private/tmp/claude-501/s/381429368473/scratchpad/forge_repro.py` on a live episode of task 900:1:
- POST without `access_level`: `200 .../projects/36/members [303]`, flash "Unknown user or role". `"Unknown" in _text(...)` returns False. Grade: done=0/6.
- The same POST with `access_level=Developer`: flash "rosa.schmidt7 was added as Developer". Grade: done=1/6.

The grpo warm run of the same instance passed `access_level` and succeeded.

**Minimal fix (any one of these):**
- (a) Best: in `replay._text`, also include the `#flash` / `[role=status]` text, and set `ok=False` when the flash has class `err`. This is generic and keeps the false success from hiding the failure.
- (b) In the recorder, treat a `<select>` with no empty option as required, or give it its form default (here Guest) as `default` even when the URL has `{id}` slots.
- (c) Site: redirect errors to a distinct URL such as `?error=1`. This is weaker because it only fixes forge.

### F2. Replay list excerpts flatten rows with no separators, so the `text [/path]` link annotation is easy to pair with the wrong row (BENCH:replay, secondary contributor)

**Affected:** grpo warm wa330.follow:900:0 (1 collateral follow, 1 missed) and base warm wa330.follow:900:2 (2 collateral, 2 missed). In both, the target was an exact username listed first, followed by a look-alike (`name` then `name4` / `name2`).

**Evidence:**
- Replay excerpt: `Users Search farah.eriksen [/users/34] Farah Eriksen farah.eriksen4 [/users/72] Farah Eriksen Page 1 of 1`.
- `replay.py:57-59` renders each link as `text [href]`, and line 61 collapses all whitespace, so `<li>` boundaries disappear.
- The convention is not documented anywhere: there is no mention in the recall_replay description (`tools.py:34-35`) or in agent.py.
- Both models read it as `[/users/34] Farah Eriksen farah.eriksen4`, with the id belonging to the next username. Both models made the same misreading.

**Verification of the replay mapping:**
- The `user_id` param maps correctly. Grade detail lists the missing follows as (1,34) and (1,60), the ids that follow `farah.eriksen` and `lars.novak` in the excerpt.
- The replays went to `/api/users/72/follow` and `/api/users/71/follow` exactly as requested.
- So the follow card and replay params are correct. This is not a param-mapping bug; the model misread the page.

**Minimal fix:**
- Keep a row separator when flattening: replace `</li>`, `</tr>` and `<br>` with ` | ` or a newline before the whitespace collapse.
- And/or render links as `[text](/path)`.
- Add one line to the recall_replay tool description explaining the format.

### Checked and found OK (no fault)
- **wa328 issue creation:**
  - Browser creation works and is graded. Created issues appear as `Opened by yusuf.vargas` (user 1), and the grader's done count equals the number created (grpo cold 2: 4 created, done=4/7; base cold 1: 1 created, done=1/7).
  - Replay works: the base warm 900:1/900:2 and grpo warm 900:0/1/2 runs succeeded with the `POST /projects/{project_id}/issues` card (14 replays, 0 failures).
  - The grader expects `{project_id, title, author_id: 1, state: 'open'}`. `issue_create` in `sites/forge/app.py` writes title=form title, state 'open' and author_id=me, which matches. The cold 8/8 failure rate is pure slowness.
- **staff_by_workload:** the assignee filter and pagination return correct counts (for example, beatriz.becker shows 10 results). Model tallies were correct where computed (base cold 0, grpo cold 3). The site accepts each member invite.
- **wa298:** the members page lists exactly the expected users. All failures hit the 5-turn cap with the answer on screen.

### Weak task-text note (not counted as a fault)
- For "Docs: broken install link" instances, the phrase "to report the broken link in the install docs" led 5 of the 11 wa328 failures (base cold 0/3, grpo cold 0/3, grpo warm 3) to hunt for docs, README, files or install pages that Forge does not have.
- None of the "Connection refused" instances did this.
- The wording follows WebArena 328 ("Open an issue to {issue} in {repo}"), so this is mainly a model issue.
- Optional fix: give the purpose clause as the issue description ("... with description: ...").

## 3. Model-error patterns
- **One UI action per turn.** Type, select and click each take their own turn (3 turns per member, 4 per issue) instead of one batched turn. This is the dominant cause in all cold mutate templates.
- **Needless checks that a username exists.** In wa293 and wa351 the model searches every user on `/users` (6-13 turns) before inviting, even though the invite form takes a username directly.
- **Re-read loops after compaction (staff cold).** The model batches 6-11 list pages, they get digested, and it re-opens them repeatedly without ever writing a tally. When it computed the tally with python (base cold 0), it got it right.
- **Cards ignored in warm runs.** The model had the create-issue or member card, yet browsed (wa328 base warm 0/3) or wandered off to look for docs (grpo warm 3).
- **Wasted turns on a tight budget.** Repeated recall_lookup calls and re-opening "/" when 5 turns allow no slack (wa298). The answer was on screen at the cap 3 times out of 3.
- **The role select resets after each invite redirect.** It was not re-selected, so members were added as Guest (wa351 grpo cold 3).
- **Look-alike usernames in flattened replay output** were mis-paired with ids (wa330 warm, see F2).
- **Guessed URL params.** `?search=` instead of `?q=`, and non-existent routes (/docs, /readme, /files).


# Forum + mail templates: failure audit (39 failed episodes)

Scope: forum.wa19.post_in_forums, forum.wa22.upvote_newest, forum.wa24.downvote_top_k, forum.wa25.like_user_forum,
forum.wca30190.upvote_above_avg, mail.real_gomail1.delete_brand, mail.real_gomail21.snooze_label. Both models, both conditions.
"pre-voted" means the user already had that vote on a target post in the seed (the generator's `needs` leaves these out).

## 1. Per-episode table

| model | cond | task_id | primary cause | secondary | compaction-loss | evidence |
|---|---|---|---|---|---|---|
| base | cold | forum.wa19.post_in_forums:900:0 | BENCH:harness | MODEL:out-of-turns | no | 4 posts done at T18. woodworking is the 13th `<select>` option, so the snapshot cuts it to `…`. After `select 2` / `select woodworking` no `*` mark appears, so the model re-selects and then clicks e6 instead of e9. Without that it would finish by T22. |
| grpo | cold | forum.wa19.post_in_forums:900:0 | BENCH:harness | MODEL:out-of-turns | no | Same pattern: T20-T23 are 4 selects on woodworking (never confirmed), then T24 clicks e6. The other 4 posts were done one action per turn. |
| base | cold | forum.wa19.post_in_forums:900:1 | MODEL:out-of-turns | - | no | One action per turn (open, select, type title, type body, click = 5 turns per post). Only 3/6 posts done. |
| grpo | cold | forum.wa19.post_in_forums:900:1 | MODEL:out-of-turns | - | no | 4 turns per post: 5/6 done at T23, out of turns on the 6th. |
| base | cold | forum.wa19.post_in_forums:900:2 | MODEL:out-of-turns | - | no | 4 turns per post, 7 posts: 5/7 done at T24. |
| base | cold | forum.wa19.post_in_forums:900:3 | MODEL:out-of-turns | - | no | 4 turns per post: 5/6 done, select for the 6th at T24. |
| grpo | cold | forum.wa19.post_in_forums:900:3 | MODEL:out-of-turns | - | no | Same as base, step for step. |
| base | cold | forum.wa22.upvote_newest:900:0 | BENCH:site | MODEL:other | no | Post 118 was pre-upvoted. Clicking Upvote dropped it 25→24, and T4-T19 are spent toggling 118 (24/25/23). At T30 the model double-clicks 120 (298→297), removing its own vote. |
| base | cold | forum.wa24.downvote_top_k:900:0 | BENCH:site | MODEL:out-of-turns | yes (5 unseen) | Missing post 44 was pre-downvoted. The T20 Downvote click toggled it off (191→192). Also batch-open/click-once misuse and re-read loops. |
| grpo | cold | forum.wa24.downvote_top_k:900:0 | MODEL:other | MODEL:gave-up/no-done | no | T6 opens 7 posts, then T7 clicks `e9` 7 times. The browser has one page, so every click lands on post 44 (score 192/191/192...). The model then stops calling tools at T11. |
| base | cold | forum.wa24.downvote_top_k:900:1 | MODEL:other | MODEL:out-of-turns | yes (2) | No target was pre-voted. The model re-clicks Downvote (106 at T11-T19: 243/244 x9) and its last clicks leave 110, 113, 106 and 111 un-voted: 0/5. |
| grpo | cold | forum.wa24.downvote_top_k:900:2 | BENCH:grader | MODEL:wrong-target | yes (1) | All 6 targets downvoted. The model wrongly voted on post 398 (rank 7) at T21, then undid it at T27 (score back to 240). The site leaves a `votes(1,398,value=0)` row, which the grader flags as `add forum.votes:(1, 398)` collateral. Reproduced: with that row the grade fails, without it the grade passes. |
| base | cold | forum.wa24.downvote_top_k:900:3 | MODEL:out-of-turns | MODEL:other | yes (8) | Opens 11-12 posts per turn, then clicks only on the last one (T7-T9). Re-open loops, and post 9 toggled 5 times. 4/12 done. |
| grpo | cold | forum.wa24.downvote_top_k:900:3 | MODEL:gave-up/no-done | BENCH:site | yes (11 batched) | Batched [click, open next] correctly at T8-T11, then stopped calling tools at T12. Pre-downvoted post 3 was toggled off (305→306). |
| grpo | warm | forum.wa25.like_user_forum:900:0 (infeasible) | MODEL:infeasible-not-reported | - | no | /u/fern_lopez98 pages 1-2 (15 posts, none in knitting) were read at T4-T5. The model kept browsing and never called done (cap 10). |
| base | cold | forum.wa25.like_user_forum:900:2 | MODEL:gave-up/no-done | BENCH:site | no | Posts 152 and 159 were pre-upvoted. Upvote on 152 gives -1→-2→-1, the model loops, then stops calling tools. 141, 145 and 165 were never clicked. |
| grpo | cold | forum.wa25.like_user_forum:900:2 | BENCH:site | MODEL:gave-up/no-done | no | Missing 159 was pre-upvoted: the click toggled it off (238→237), back on, then off again at T26. The other 5 are done. |
| base | cold | forum.wa25.like_user_forum:900:3 | MODEL:out-of-turns | - | yes (2) | Scanned /f/photography pages 1-7 instead of /u/nimbus_young39. Batch-open/click-once, and toggled 280, 325 and 289 off again. No pre-voted targets. |
| grpo | cold | forum.wa25.like_user_forum:900:3 | MODEL:out-of-turns | - | yes (12) | Same scan pattern; 3 clicks on 325 in one turn; opened 11 unrelated posts at T23. 6/9 done. |
| grpo | warm | forum.wca30190.upvote_above_avg:900:0 (infeasible) | MODEL:infeasible-not-reported | - | no | /f/climbing returned `{"detail":"Not found"}` at T3 and T5. The model kept searching until the 8-turn cap and never called done. |
| base | cold | forum.wca30190.upvote_above_avg:900:1 | MODEL:out-of-turns | BENCH:site | no | One open plus one click per turn for 9 targets, plus 4 turns lost on pre-upvoted post 60 (243→242→243). Ran out with 58 and 51 left. |
| grpo | cold | forum.wca30190.upvote_above_avg:900:1 | BENCH:site | MODEL:other | no | Opened 4 posts, then 4 clicks hit post 60 (pre-upvoted). T10-T23 are spent toggling 60 (242/243), which ends un-voted. 1/9 done. |
| base | cold | forum.wca30190.upvote_above_avg:900:2 | MODEL:out-of-turns | BENCH:site | no | One action per turn; 2 turns to restore pre-upvoted 151; T15-T20 open 6 posts without clicking. 6/10 done. |
| grpo | cold | forum.wca30190.upvote_above_avg:900:2 | MODEL:out-of-turns | BENCH:site | no | Clean open/click per turn: 8/10 done at T24. 151 cost 2 turns, but 10x2 actions + setup is more than 24 even without that. |
| grpo | cold | forum.wca30190.upvote_above_avg:900:3 | MODEL:out-of-turns | - | yes (4) | 5 clicks on 320 and 3 on 292 (self-toggling), plus re-open loops. 3/6 done. |
| base | cold | mail.real_gomail1.delete_brand:900:0 | MODEL:out-of-turns | BENCH:harness | yes (1) | Batch-open then click-once deleted 7 first. 80 was opened at T3, T17 and T22 but never deleted. T15-T24 were spent checking "in trash" because the delete confirmation is not visible. |
| base | cold | mail.real_gomail1.delete_brand:900:1 | MODEL:wrong-target | MODEL:out-of-turns | yes (4) | T16 opens Banklyn 73, 48 and 41 (look-alike brand), then T17 clicks Delete on 41, giving the collateral `chg messages:41.folder`. 2/11 done. |
| grpo | cold | mail.real_gomail1.delete_brand:900:1 | MODEL:out-of-turns | - | yes (1) | Clean open/click per turn: 8/11 at T24 (11 targets x 2 actions + setup is more than 24). |
| base | cold | mail.real_gomail1.delete_brand:900:5 | MODEL:out-of-turns | BENCH:harness | no | One action per turn; T19-T24 re-open messages and trash to check, and 14 was opened but never deleted. |
| grpo | cold | mail.real_gomail1.delete_brand:900:5 | MODEL:out-of-turns | BENCH:harness | yes (3) | T5-T6 click e8 on the archive list page; T17-T22 re-open loop; at T23 Delete hits the last-opened message (14), so 37 is missed. |
| base | cold | mail.real_gomail1.delete_brand:900:6 (infeasible) | BENCH:task-text | MODEL:infeasible-not-reported | no | "Ridewise" search gives 0 results. The model found the "Ridewize" emails (ridewize.com), deleted all 3, and said so in done(): "The only matching sender ... was "Ridewize"". |
| grpo | cold | mail.real_gomail1.delete_brand:900:6 (infeasible) | MODEL:infeasible-not-reported | BENCH:task-text | no | Same reading: deleted Ridewize 75 and 38, then looped and never called done. |
| base | warm | mail.real_gomail1.delete_brand:900:6 (infeasible) | MODEL:infeasible-not-reported | BENCH:task-text (minor) | no | The 4 replays were all the GET search card (q=Ridewise/ridewise → "No conversations", then ridewize/ride). They worked correctly and changed nothing. Out of 8 turns without done. |
| grpo | warm | mail.real_gomail1.delete_brand:900:6 (infeasible) | MODEL:infeasible-not-reported | BENCH:task-text | no | Searched "Ridewise" (0), then "Ridewize", then delete-card replays on 137, 75 and 38 (3 collateral). No done. |
| base | cold | mail.real_gomail21.snooze_label:900:0 | MODEL:out-of-turns | BENCH:harness | no | 3 actions per message, one per turn. The Snooze click changes nothing on the page, so T6-T13 are re-clicks plus a check of the Snoozed folder. 4/14 done. |
| grpo | cold | mail.real_gomail21.snooze_label:900:0 | MODEL:out-of-turns | BENCH:harness | no | Same; T6-T9 and T13 are re-clicks and folder checks. 5/14 done. |
| base | cold | mail.real_gomail21.snooze_label:900:2 | MODEL:out-of-turns | BENCH:harness | no | Same; Snoozed-folder checks at T7, T11 and T16. 5/14 done. |
| grpo | cold | mail.real_gomail21.snooze_label:900:2 | MODEL:out-of-turns | BENCH:harness | no | Same; T7-T9 and T16-T17 are checks and lookups. 5/14 done. |
| grpo | cold | mail.real_gomail21.snooze_label:900:3 | MODEL:out-of-turns | BENCH:harness | no | T6-T8 are 3 Snooze clicks on one message (no feedback), and T10 and T14 are folder checks. 5/6 done, out of turns on message 3. |

Primary-cause counts (39): MODEL:out-of-turns 21, MODEL:infeasible-not-reported 5, MODEL:other 2, MODEL:gave-up/no-done 2,
MODEL:wrong-target 1, BENCH:site 4, BENCH:harness 2, BENCH:grader 1, BENCH:task-text 1.
Benchmark issues are the secondary cause in 16 more episodes: BENCH:harness (no snooze/delete feedback) 8, BENCH:site (hidden vote state) 5, BENCH:task-text 3.

## 2. Benchmark-fault findings

### F1. The vote button toggles, and the current vote is invisible to the agent (BENCH:site)
Affected: primary in base cold wa22:0, base cold wa24:0, grpo cold wa25:2 and grpo cold wca30190:1. Secondary in grpo cold wa24:3,
base cold wa25:2, base cold wca30190:1, base cold wca30190:2 and grpo cold wca30190:2 (9 episodes).
- The UI toggles. `sites/forum/templates/_post.html:5` sends `direction: myVote===d ? 0 : d`, so clicking Upvote on an upvoted post
  removes the vote. The endpoint itself is idempotent (`sites/forum/app.py:104-118` sets the value with INSERT OR REPLACE).
- The vote state exists only in `aria-pressed` (verified: `/posts/44` in wa24:0 renders `<button id="downvote" ... aria-pressed="true">`,
  and the DB has `votes(1,44)=-1`). The snapshot never shows it: `harness/browser.py:46` renders buttons as `button "<innerText>"` and
  ignores aria-pressed. The real Postmill shows the state in text (e.g. "Retract upvote").
- The generators deliberately include pre-voted targets (`_vote_targets` → `needs` in `tasks/v2.py:110-112`). In the 900 split:
  wa22:0/1 (118), wa24:0 (44), wa24:3 (3), wa25:2 (152, 159), wca30190:1 (60), wca30190:2 (151). A text agent cannot tell
  "already voted" apart from "not voted". The only clue is that the score moves the wrong way after the click. Every pre-voted target
  the models touched was toggled off at least once, and several stayed off (44, 3, 159, 60).
- Your question about the grpo wa24:0 "toggle / parallel clicks raced": there is no race. Tool calls run one after another
  (`harness/agent.py:134`), and each click waits for its fetch (`browser.py:127-136`, the `_inflight` set). The scores in that episode
  alternate 192/191/192 exactly. That failure came from the model sending 7 clicks to the one open page (post 44).
  Batching is safe for [open A, click, open B, click, ...], which grpo wa24:3 T8-T11 did correctly. It is unsafe only for repeated clicks on
  the same post, or on a post that is already voted. Warm-mode replays post `direction` directly, so they are idempotent and safe.
- Minimal fix (either one): in `browser.py:46` add `if (el.getAttribute('aria-pressed')==='true') d += ' pressed';`, or render the
  state as text in `_post.html` (e.g. the label "▲ Upvoted", or title "Retract upvote").

### F2. Un-voting leaves a `value=0` vote row that the grader counts as collateral (BENCH:grader)
Affected: grpo cold wa24:2 (1 episode, otherwise a pass: done=6/6).
- `sites/forum/app.py:115` does `INSERT OR REPLACE INTO votes VALUES(?,?,0)` for direction 0, so a vote followed by an un-vote leaves a new
  row. `grade_v2` (`tasks/v2.py:1069-1073`) treats any added row as collateral.
- Verified (scratchpad `fm_verify1.py`): with all 6 targets downvoted and `votes(1,398,0)` present, the result is
  `success=False ... collateral=['add forum.votes:(1, 398)']`. After deleting that row: `success=True partial=1.00`.
  Post 398's score was back at 240, so semantically nothing changed.
- Minimal fix: in `vote()`, run `DELETE FROM votes WHERE user_id=? AND post_id=?` when `value == 0`. Alternatively, have the grader treat a vote
  row with value 0 as absent.

### F3. API and redirect feedback (`#flash`) never appears in the snapshot (BENCH:harness)
Affected as a secondary cause: all 5 snooze failures and 3 delete_brand failures (base :0, base :5, grpo :5). It affects every site.
- `sites/templates/layout.html:22-23`: `<div id="flash" role="status">` sits outside `<main>`. The snapshot text is `main.innerText`
  (`browser.py:58`), and the header capture only takes `header, nav, [role=banner]` (`browser.py:59`). So messages like "Snoozed until
  2026-12-07", "Vote recorded", "Conversation … moved to Trash" and every `Error: …` are invisible.
  Trajectory proof: in base cold snooze:0, the snapshots before and after the Snooze click (msgs [12], [14]) are identical. The page itself
  also does not change, because `snooze()` only calls `api()`. The oracle does wait for this flash (`tasks/oracle.py:267-270`, `330-333`),
  but the agent cannot see it.
- Effect: models re-click Snooze (grpo :3 T6-T8) and spend 2-5 turns opening /?folder=snoozed or the Trash to check. This is not the main
  cause: at one action per turn, 14 messages x 3 actions is more than 24 even without the checks.
- Minimal fix: add `[role=status]` to the header selector at `browser.py:59`, or move `#flash` inside `<main>` in layout.html.

### F4. `<select>` options are cut at 12, which hides forum 13 (woodworking) and whether it is selected (BENCH:harness)
Affected: base cold wa19:0 and grpo cold wa19:0 (both miss exactly the woodworking post).
- `browser.py:36` uses `[...el.options].slice(0, 12)`. The forum select has "Choose one…" plus 12 forums, so `woodworking=2` is replaced by `…`.
  The `*selected` marker only appears for the options shown. After `browser_select(e6,"2")` the snapshot still reads
  `[Choose one…= | astronomy=7 | … | running=11 | …]` with no `*` (base trajectory msg [42]). Both models then retried the select 2-4 times
  and ran out of turns. Without the retries, base would finish at about T22.
- Minimal fix: always include the selected option (and/or raise the cap to about 30), e.g. append `selected="<label>"` to the select description.

### F5. Infeasible delete_brand:6 ("Ridewise") depends on a one-letter look-alike: borderline ambiguous (BENCH:task-text)
Affected: primary in base cold :6; secondary in grpo cold :6, base warm :6 and grpo warm :6.
- The seed is deliberate (`sites/mail/seed.py:47`): absent brands get no mail, but their look-alikes still mail you. This mailbox has
  0 `ridewise.co` emails and 3 `ridewize.com` emails ("Thanks for being a Ridewize customer"). Nothing in it contrasts Ridewize with
  Ridewise; in the feasible siblings both brands are present, so the difference is visible there.
- 3 of the 4 agents deleted the Ridewize mail. Base said why in its answer: "The only matching sender in the mailbox was 'Ridewize' …
  the exact string 'Ridewise' returned 0 results". Treating it as a user typo is a reasonable human reading of "Ridewise related emails".
- Verdict: the grading rule is internally consistent (look-alikes are distractors everywhere). Still, as an *infeasible* probe it mostly
  tests typosquat suspicion, not whether the agent detects a missing item. I count it as BENCH:task-text for the one episode where the model
  explicitly reasoned that way. In the other three, the model also never called done, which would fail even under the lenient reading.
- Minimal fix: for infeasible instances, also drop the absent brand's look-alike mail, or name a brand with no look-alike in BRANDS.
- Warm episodes with replays but no change (base warm :6): this is not a replay bug. All 4 replays used the GET search card and returned
  correct results ("No conversations" for Ridewise, 3 hits for ridewize). The model just never called done within 8 turns.

### Checked and found fine
- wca30190 generator vs the site: for instances 1-3, the Top listing (`/f/<forum>?sort=top`, 10 per page, `score DESC, id DESC`, the same
  key as `_top`) and its "N comments" counts (the same `comments` table, replies included) give exactly the generator's average (2.4 / 1.65 / 1.3)
  and the same target ids in the same order (scratchpad `fm_verify2.py`). The cut is clear (20th vs 21st scores 51/10, 261/251, 276/270).
  Comment counts are integers and no average equals a count, so there are no ties at the threshold. Upvoting a target cannot push a
  post outside the top 20 into it. Instance :0 is infeasible: /f/climbing returns 404.
- snooze_label :0 and :2: the 14 "alerts" messages fit on one page (`/?label=alerts`: "Page 1 of 1 (14 results)", ids equal to the
  generator's `message_ids`). Snoozed mail does leave the label/inbox view (`sites/mail/app.py:23-28`), but every run opened messages by
  direct `/m/<id>` URLs taken from the first listing, so nothing shifted. The identical missing sets come from 3 runs handling the list
  top-down at the same pace (open, type date, click, one per turn) and stopping after 5 messages (133, 128, 123, 122, 119).
  The date math is right (today 2026-12-04, +3 = 2026-12-07, +14 = 2026-12-18) and the models typed it correctly.
- Budget: none of these templates is BENCH:budget. Element refs are deterministic per page (e8/e9 vote, e6/e7/e9 submit, e8 delete,
  e10/e11 snooze). So [open, act] or [open, select, type, click] fits in one turn, and an efficient agent can finish any feasible instance
  in about 4-10 turns, well under the cold cap of 24-30. All warm instances in these templates passed except the infeasible ones.

## 3. Model-error patterns
- Single-page misconception (the dominant one): the model opens N posts or messages in one turn and then clicks the same ref once, or N times.
  Every click lands on the last-opened page (grpo wa24:0, wca30190:1, base wa24:3, base delete:1 → deleted a Banklyn look-alike).
- Self-toggling: it re-clicks Upvote/Downvote after seeing the score change and undoes its own vote, often 5-15 times on one post.
  F1's missing "pressed" indicator makes this worse.
- One action per turn: no model ever chained open+act within a turn on wa19, snooze or delete. With 3-5 actions per item and 6-14
  items, the cold cap runs out (21 of 39 failures).
- Check loops: re-opening already-handled items, or the Trash/Snoozed folders, to confirm (worsened by F3).
- Infeasible tasks: the evidence was found (404 forum, 0 search results, a user with no posts there), but the model kept browsing and
  never called done (5 episodes).
- Gives up silently: it stops emitting tool calls and never calls done (grpo wa24:0/3, base wa25:2, grpo wa25:2).


# Network site: failure audit (role_outreach, real_networkin10.connect_n, real_networkin6.invite_role_city)

There are 31 failed episodes in total: role_outreach 11, connect_n 7, invite_role_city 13 (5 feasible, 8 infeasible).
**No benchmark fault was confirmed.** Every failure traces back to the model. Most are out-of-turns: one UI action per
turn, re-read loops, or paging /network. The rest are infeasible tasks that were never reported. Compaction (known
harness fact 2) drives most of the cold re-read loops.

## 1. Per-episode table

| model | cond | task_id | primary | secondary | compaction-loss | evidence |
|---|---|---|---|---|---|---|
| base | cold | role_outreach:0 | MODEL:out-of-turns (one action/turn) | | no | 8 discovery turns, then open/click/type/click one per turn (4 turns/invite); 3/8 sent, all notes exact; T18-20 wasted on Sami Yilmaz (incoming pending, correctly not invitable) |
| grpo | cold | role_outreach:0 | MODEL:out-of-turns (one action/turn) | | no | T3-T13 one search page per turn, T14 batch of 8 profile opens, then one action per turn; 1/8 |
| base | cold | role_outreach:1 | MODEL:out-of-turns (re-read loop) | BENCH:harness (compaction) | yes | T7-T8 batch-opened 16 profiles (7 never seen in full), T9-T24 re-opened profiles and MM pages 1-4 in a loop; 0/12 |
| grpo | cold | role_outreach:1 | MODEL:out-of-turns (re-read loop) | BENCH:harness (compaction) | yes | T11 model text: "The snapshots are being elided in batches"; T13-T24 re-open profiles / MM pages 1-4; 0/12 (never_seen_full=14) |
| base | warm | role_outreach:1 | MODEL:out-of-turns (wasted turns) | | no | POST /api/invitations card (with `message` param) shown at T1; T5-T8 spent on /network, 2 repeated lookups and /network?page=2..9; never replayed the invite card; 0/12 |
| base | cold | role_outreach:2 | MODEL:out-of-turns (re-read loop) | BENCH:harness (compaction) | yes | 6 DS search pages + /network?page=1..5 (re-read), batched profile opens elided (never_seen_full=14), T23-24 re-opening; 0/13 |
| grpo | cold | role_outreach:2 | MODEL:out-of-turns (re-read loop) | BENCH:harness (compaction) | yes | T11-T24 cycles /people?q=Crest+Systems pages 1-3 one per turn; 0/13 |
| base | warm | role_outreach:2 | MODEL:out-of-turns (wasted turns) | | no | T2 replayed the 4 "Data Scientist at X" searches correctly, then T4-T8 opened every profile to check status instead of replaying invites; 0/13 |
| grpo | warm | role_outreach:2 | MODEL:out-of-turns (wasted turns) | | no (2 elided, not causal) | 3 redundant recall_lookups + /network?page=1..6 (connections list); never replayed invite; 0/13 |
| base | cold | role_outreach:3 | MODEL:out-of-turns (re-read loop) | BENCH:harness (compaction) | yes | T10-T24 opens 288/276/152/183 over and over (never_seen_full=5, reopened 18); 0/8 |
| grpo | cold | role_outreach:3 | MODEL:out-of-turns (one action/turn) | | no | from T7 open/click/type/click one per turn, notes exact; 4/8 |
| base | cold | connect_n:1 | MODEL:out-of-turns (one action/turn) | | no | T7-T24 open, click e11, click e13 one per turn; 5/7 |
| grpo | cold | connect_n:1 | MODEL:out-of-turns (one action/turn) | | partial | T5 and T9 opened the same 6 profiles twice, then one action per turn; 5/7 |
| base | warm | connect_n:1 | MODEL:out-of-turns (wasted turns) | | no | POST card shown at T1 (`recipient_id`, `message` optional); T4-T6 /network?page=1..9, T7-T8 profile + /network; 0 replays, 0/7 |
| grpo | warm | connect_n:1 | MODEL:out-of-turns (wasted turns) | | no | 3 GET replays for search pages, then T6-T8 opened 17 profiles to check status; never replayed POST; 0/7 |
| grpo | cold | connect_n:2 | MODEL:out-of-turns (one action/turn) | | no | T11-T24 one action per turn; 4/5 |
| base | cold | connect_n:3 | MODEL:out-of-turns (one action/turn) | | no | one action per turn + 3 wasted turns (/companies x2, lookups, empty turn); 4/8 |
| grpo | cold | connect_n:3 | MODEL:out-of-turns (one action/turn) | | no | T12/T15 text says "I'll batch... open page, click Connect, click Send in one turn each" but still emits one call per turn; 5/8 |
| base | cold | invite_role_city:0 | MODEL:out-of-turns (re-read loop) | BENCH:harness (compaction) | yes | T10-T30 opens /people?q=Sales+Lead pages 1,2,3,4,1,2,... one per turn (reopened 19); 0/7 |
| grpo | cold | invite_role_city:0 | MODEL:out-of-turns (re-read loop) | BENCH:harness (compaction) | yes | same loop T10-T30 (reopened 28); 0/7 |
| base | cold | invite_role_city:1 | MODEL:out-of-turns (re-read loop) | BENCH:harness (compaction) | yes | T10-T30 Account Executive pages 1-4 loop (reopened 29); 0/11 |
| grpo | cold | invite_role_city:1 | MODEL:out-of-turns (lost findings) | BENCH:harness (compaction) | yes | T6-T7 opened exactly the 11 targets, all "Connect" (11 never seen in full), then wandered (T8 opened unrelated 161, /network pages, `q=Madrid`); 0/11 |
| grpo | warm | invite_role_city:1 | MODEL:out-of-turns (wasted turns) | | no | T5-T8 /network?page=1..9 + 2 lookups; T9 opens the 11 targets; 1 turn left; POST card was available; 0/11 |
| base | cold | invite_role_city:2 (infeasible) | MODEL:infeasible-not-reported | MODEL:out-of-turns | no (6 elided, not causal) | read all 3 "Founder" pages (none in Nairobi) at T15-16 and again at T26-30; never called done |
| grpo | cold | invite_role_city:2 (infeasible) | MODEL:infeasible-not-reported | MODEL:gave-up/no-done | no | read Founder pages 1-3 by T6, opened all 26 founder profiles (none Nairobi), then 3 turns with no tool call |
| base | warm | invite_role_city:2 (infeasible) | MODEL:infeasible-not-reported | | no | Founder pages 1-3 read by T4, `q=Nairobi` → "No people found" T5; then idle/profile opens; no done |
| grpo | warm | invite_role_city:2 (infeasible) | MODEL:infeasible-not-reported | | no | replayed Founder pages 1-3 by T4, then snapshots/idle; no done |
| base | cold | invite_role_city:3 (infeasible) | MODEL:infeasible-not-reported | MODEL:out-of-turns | no | EM pages 1-3 read by T5, then opened ~20 EM profiles one by one, /companies; no done in 30 turns |
| grpo | cold | invite_role_city:3 (infeasible) | MODEL:infeasible-not-reported | MODEL:gave-up/no-done | no | T9 text: "The search doesn't match location. Let me check each Engineering Manager's profile"; opened all 21, none in Cairo; then snapshots and 3 empty turns |
| base | warm | invite_role_city:3 (infeasible) | MODEL:infeasible-not-reported | | no | EM pages 1-3 replayed by T4, `q=Cairo` → none; idle; no done |
| grpo | warm | invite_role_city:3 (infeasible) | MODEL:infeasible-not-reported | | no | same as above; no done |

Counts: MODEL:out-of-turns 23 (one-action-per-turn 8, re-read/lost-findings loops with compaction 9, wasted turns on
/network, lookups or profile checks in warm 6); MODEL:infeasible-not-reported 8 (2 also gave-up/no-done). BENCH primary: 0.
Compaction-loss yes: 9 (+1 partial).

## 2. Benchmark-fault findings

**None confirmed.** These are the checks I ran, including every point the coordinator flagged:

1. **Note handling (role_outreach).** `POST /api/invitations` stores `body["message"]` into `conn_requests.note`
   (sites/network/app.py:59, truncated to 300 chars; the longest note is about 95 chars). The grader compares with
   `norm()`, which casefolds, collapses whitespace and strips trailing quote/period characters (tasks/grade.py:17).
   Expected notes are `tpl.format(first=name.split()[0], company=u["company"])` (tasks/v2.py `_person`). That is
   exactly the task text's template with `<first name>` and `<company>` filled in.
   - Verified end to end with `scratchpad/net_verify.py`. For each outreach instance 0-3 it started a live
     episode, POSTed one invitation per expected person through the site with the expected note, and graded:
     **8/8, 12/12, 13/13 and 8/8, all success=True, collateral=[]**.
   - In the failed runs, every note typed via the UI was counted as done (base cold :0 3/8, grpo cold :3 4/8).
2. **People search "<role> at <company>".** /people uses `name LIKE %q% OR headline LIKE %q% OR company LIKE %q%`
   (app.py:32), and headlines are exactly "<Role> at <Company>". `net_verify.py` checked that the
   "<role> at <company>" search lists every expected target for every company in all 4 outreach instances (passed).
   The warm replays show the same thing, e.g. `q=Data Scientist at Crest Systems` lists the right people.
   - "Data Scientist Crest Systems" (no "at") returns nothing. That is substring search, not a bug.
3. **Warm cards carry the note.** The outreach-recorded card `network-522b4c POST /api/invitations` lists
   `message(json,str,req,e.g. 'Hello Bilal, I admire the work Arrow Log…')`. When the card was recorded from
   connect_n/invite_role_city, `message` is optional with example `''`. Warm outreach succeeds in 5 of 8 episodes
   (base :0 :3, grpo :0 :1 :3). In all 3 warm outreach failures the model never called the POST card.
4. **invite_role_city infeasible :2 (Founder/Nairobi) and :3 (Engineering Manager/Cairo).**
   - Reproduced from `site_data('network',900,2)`: zero users with role==Founder & city==Nairobi, and zero with
     Engineering Manager & Cairo. Neither even shows up as a substring match in the role search.
   - The infeasibility can be found on the site. `/people?q=Founder` gives 26 results on 3 pages, and
     `q=Engineering Manager` gives 21 on 3 pages. Each row shows the city ("Founder at Solar Studio · Lyon"; checked
     in the raw tool output), so 1-2 batched turns are enough.
   - The generator logic is right. `every` counts users per (role, city) excluding id 1, and infeasible picks need
     `every==0` (tasks/v2.py ~805-811). Feasible picks use `elig`, which excludes `_busy` = connected ∪ self ∪
     incoming pending ∪ outgoing pending. That matches the task's "except people you are already connected with or
     have a pending invitation with".
   - Regraded: answer "There are no Founders living in Nairobi, so nobody to invite." → success=True; "Done" → False.
   - None of the 8 episodes ever called `done`.
5. **invite_role_city feasible :0/:1 (0 done in cold).** The targets are right: :0 has 10 Sales Leads in Montreal,
   3 of them busy, so 7 targets; :1 has 11 Account Executives in Madrid, none busy. All of them sit on 4 search
   pages that show the city.
   - grpo cold :1 found all 11 by T7. The 0/11 comes from re-read loops, not from the site or the grader.
6. **connect_n.** The grader takes any n pending invitations to non-busy people at the company (`$in` pool). The
   pools are right; the profiles the models opened match (e.g. 186/171 are connected and 306 is pending, none of
   them in the pool). Partial scores of 4/5 to 5/8 fit with running out of turns.
7. **Budget.** Not a budget fault for any template.
   - Cold, UI only: refs on a person page are stable (harness/browser.py:14-32 tags visible elements once per
     document). Connect is always e11; after clicking it, the note box is e12 and Send is e13. Tool calls in a turn
     run in order (agent.py:134). So a single turn `[open /people/X, click e11, type e12, click e13]` sends one
     invite. The largest task (outreach :2, 13 targets) then needs about 3 discovery turns + 13 = 16, under the
     24-turn cap.
   - Warm: about 4-5 turns (lookup, batched searches + /network, one batch of POST replays, done), within the
     8-10 turn cap.

Site quirks that are not faults but cost the models turns (possible improvements, optional):
- People search does not match city: `q=Nairobi` / `q=Madrid` / `q=Cairo` → "No people found", even though people
  live there. Every invite_role_city episode tried this, and it seems to add to the hesitation on the infeasible
  ones. The placeholder does say "Search people, titles, companies", so this is consistent.
- `/network?page=N` paginates only the connections list (87 → 9 pages) and repeats the same 24-row Invitations block
  on every page. Outgoing pending invitations are not listed anywhere; they only show as "Invitation pending" on a
  profile.
  - Models spent 3-8 turns paging /network in 9 episodes, trying to build a busy list.
  - The intended route is to open the profile, or (warm) read the incoming list once and let the API reject
    connected or outgoing-pending targets.
- `POST /api/invitations` refuses already-connected and outgoing-pending targets, but accepts one where an incoming
  pending invitation exists (app.py:52-57). A blind replay to such a person creates a collateral row. That is the
  intended trap (it is the outreach distractor); it was not triggered in any failure (collateral=[] everywhere).

## 3. Model-error patterns

- **One UI action per turn in cold.** Open, click Connect, (type note), click Send take 3-4 turns per invite, even
  after the model has seen the refs are always e11/e12/e13. grpo once states the plan to batch and still emits one call.
- **Re-read loops after compaction.** The model pages list pages 1-4 one per turn, or batches 8-16 profile opens that
  get elided before it reads them, then starts over. It cycles until the cap (9 episodes). grpo cold outreach:1 even
  notices ("The snapshots are being elided in batches") but cannot recover.
- **Warm: card available but unused.** The model re-runs recall_lookup with near-identical intents, pages
  /network?page=1..9, or opens every profile to check status, instead of reading the incoming-invitation list once
  and batch-replaying the POST card. None of the 6 warm failures (outside the infeasible ones) ever replay the POST card; they replay
  only the GET search cards (0-4 replays each).
- **Infeasible tasks never closed.** The models collect complete evidence (every Founder or Engineering Manager row
  with its city) and then idle, open profiles, or emit empty turns. They never call
  `done("no <role> lives in <city>")`. grpo cold ends both by "no tool call in 3 consecutive turns".
- **City search tried repeatedly** (`q=Nairobi`, `q=Madrid`, `q=Lyon`) even after "No people found".


