# Audit slice forum3 (2026-12-04)

Templates: forum.wca30120.top_in_both, forum.wca30190.upvote_above_avg (train), forum.wa27.edit_add_line,
forum.wa4.subscribe_from_post (test, held out). Base Inkling 2 Mini, temp 1.0.

Data:
- Train: /alex/halo/runs/practice/base_s4000..s4029, 30 seeds x cold/warm, bench_rev .2. Forum generation is unchanged in .3, and re-grading these rows with the current graders gives the same verdicts (forum-handoff.md).
- Test: base_test_s6000..6002 plus my audit runs /alex/halo/runs/audit/forum3_t6330..t6343 (n-per-template 2), 17 seeds and 34 episodes per condition. Rows are rev .3 and .6; neither revision changed these two templates.

| template | split | n cold/warm | success cold/warm | tool calls c/w | tokens c/w | failure classes | verdict |
|---|---|---|---|---|---|---|---|
| forum.wca30120.top_in_both | train | 30/30 | 1.00 / 0.93 | 9.5 / 8.1 | 34k / 27k | model 2 (warm turn limit) | ok; too easy, needs change |
| forum.wca30190.upvote_above_avg | train | 30/30 | 0.83 / 1.00 | 23.8 / 13.0 | 208k / 30k | model 5 | ok; warm too easy |
| forum.wa27.edit_add_line | test | 34/34 | 0.68 / 0.94 | 36.8 / 21.9 | 301k / 65k | site 8 (fixed), model 5 | fixed |
| forum.wa4.subscribe_from_post | test | 34/34 | 1.00 / 1.00 | 8.6 / 8.9 | 23k / 17k | none | ok; too easy, needs change |

## forum.wca30120.top_in_both (retrieve)

- **Task, grader and site: correct.**
  - Across 6 seeds, the answer equals the set of authors common to the live site's Top listings, read page by page. The cut at n is clear.
  - Ordering: the expected order is plain alphabetical. A natural sort or a sort that ignores underscores never differs from it on seeds 4000-4099.
  - Every answer in the traces is the bare `a, b, c` list. The grader accepts these formats: a prefix sentence, a bullet list, "a, b and c", and upper case. It rejects reverse order, a missing name, an extra real user and a repeated name (tests).
  - Twin users (aurora_vargas82 / aurora_vargas821) appear in the answers and are handled correctly.
- **Failures:**
  - warm 4014 (n=30) and 4017: turn limit 6 hit while paging one page per turn (model).
- **The logged-in user is an expected answer in 79% of instances.** You post in every forum. Including yourself is literally correct, and no trace excluded itself. This is noted, not a bug.
- **Too easy.** n=20 in 90% of instances (seeds 4000-4099), always on old forums with 16-28 posts. "Top 20" is then nearly every post, 2 pages per forum.
- **Proposal (generation change, needs a rev bump; not implemented because it moves the generation fingerprint):** use the busy forums.

  ```python
  # v2.py, forum.wca30120 sampler
  tops = {(f, n): ... for n in (20, 30, 40) ...}            # was (20, 30, 50); 50 is almost never available
  ns = sorted({n for *_, n in cands if n >= 30}) or [20]
  n = r.choice(ns)
  a, b, n = r.choice([c for c in cands if c[2] == n])
  ```

  On seeds 4000-4099 this gives n=30 57% / n=40 43%, answer sizes 1-6 (mean 4.6-5.3), and 3-4 pages per forum. Ideal turns stay at 3 (all pages read in one turn); budget 6 is fine. Expected success drop: moderate.

## forum.wca30190.upvote_above_avg (mutate)

- **Task, grader and site: correct.**
  - Across 8 seeds, the targets are exactly the posts in the live Top listing's first 20 with comment count above the mean of those 20. The listing shows the comment count, and it equals the count of all comments, replies included.
  - The cut at 20 is clear: a score gap of at least 1 in every instance, and only 1 in 8%.
  - A comment count equal to the average (4% of instances) is correctly excluded.
  - Your votes only raise targets, so the top 20 is stable while you work.
- **Traps:**
  - 58% of instances contain a target you already upvoted. Pressing ▲ there removes the vote, which fails.
  - 35% contain a target you downvoted, which must be flipped.
  - Upvoting a post at or below the average is collateral and fails (tests).
- **Failures, all model:**
  - cold 4011, 4024, 4026: turn limit with 10/11, 10/11 and 9/11 done (two UI turns per post).
  - cold 4019: infeasible instance (forum "running" missing); it upvoted posts from other forums (collateral).
  - cold 4021: infeasible, wandered for 24 turns and never called done.
- **Difficulty:** 83% cold / 100% warm. Optional proposal: "top {n}" with n in {20, 30}, which gives more pages and a bigger average set; needs a rev bump. Warm is the replay case, so 100% there is expected.

## forum.wa27.edit_add_line (mutate, test)

- **Site fault, fixed.** The post page rendered `#post-body` with collapsed whitespace, so a correctly saved "body\nEDIT: ..." showed as one line: "... thinks. EDIT: ...".
  - The snapshot uses innerText. The agent concluded that browser_type had turned `\n` into a space, then burned its budget retrying and testing the textarea.
  - Example: 6330:0 cold typed TEMPTEST / FirstLine / LineA into post 259 while experimenting. That post's first save had actually been correct.
  - This happened in 8 of 10 cold turn_limit failures (6330:0, 6332:0, 6334:1, 6335:1, 6337:0, 6339:0, 6342:0, 6342:1) and in about half of the successes.
  - **Fix:** recall_agent/sites/forum/templates/_post.html:4 now has `<div class="card" id="post-body" style="white-space:pre-line">`.
  - I checked it with the real snapshot JS in Playwright: the added line now appears on its own line.
  - Display only: no DB or grading change, and seed bodies have no newlines. It only matters for posts with multi-line bodies (wa27 edits, wa19 posts with a body). No bench-rev bump is needed, but the box needs a re-sync.
- **Grader: correct.**
  - Accepts the body plus the new line in either order, CRLF (which a browser submits), and a blank line in between.
  - Rejects the text appended on the same line, a skipped post, the line also put in the title, and an extra edit of one of your posts in another forum (tests).
- **Generator: correct.**
  - 3-12 targets (mean 7.7); your profile has 3-5 pages.
  - Infeasible rate 19%. You post in every forum, so the infeasible variant is always "no forum named X". The site returns 404 for it, and all 8 infeasible episodes answered correctly.
- **Other failures, model:**
  - cold 6000:0 and 6340:1: turn limit, editing sequentially with 3 turns per post.
  - warm 6337:0 (wrong_done): read only page 1 of the profile, edited 2 of 9 posts.
  - warm 6336:1: turn limit.
- **Difficulty:** 68% cold / 94% warm before the fix. Expect cold to rise to about 85% once re-synced, which is still useful. No change proposed.

## forum.wa4.subscribe_from_post (mutate, test)

- **Correct.** The /forums table lists every forum with a Subscribe / Unsubscribe button.
  - The already-subscribed forum in each instance is a fair trap: its button says Unsubscribe, and pressing it fails.
  - An extra subscription fails. Unsubscribing and then resubscribing passes (tests).
  - Unused params "post_selector" and "sort" are only used by the oracle; harmless.
- **Failures:** none. 34/34 in both conditions, about 4 turns. Every agent reads /forums once and clicks or replays 3-5 buttons. Far too easy, and it no longer resembles its source task ("open a trending post and subscribe").
- **Proposal (intent change, needs a rev bump).**
  - New intent: "Subscribe to every forum that {user} has posted in."
  - `user` is a poster with 3-6 forums. Seeds 4000-4099 have about 42 such users per seed, with forum counts 3:33%, 4:27%, 5:23%, 6:16%. 61% of instances would include 1-3 already-subscribed forums (the existing trap, now unannounced).
  - Prefer users with a v2 look-alike twin (amber_park12 / amber_park121), so profile names must be matched exactly. Profiles are 1-3 pages.
  - Grading stays the same shape: W subscriptions rows for the user's forums. Distractor: one of the twin's other forums.
  - It touches the same endpoint, so it stays a fresh test endpoint.

## Proposed shared-code changes
- None to the shared grader helpers. set_answer_ok and _eq/_lines handle every format and line ending seen.

## Notes for the coordinator
- **Re-sync needed:** the box needs a re-sync for the _post.html fix.
- **Fingerprint test failure is not from this slice:** `test_bench_rev_pins_generation` fails (hash 450d74efeb8fba6d) because of other agents' generation edits. I made no v2.py changes.
- Tests: tests/test_audit_forum3.py has 15 tests, all passing. `tests/test_tasks_v2_grading.py` + `tests/test_tasks_v2.py`: 179 passed, 1 failed (the fingerprint test above). Forum site tests: 57 passed.
