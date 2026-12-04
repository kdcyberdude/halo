# Audit slice forum2: forum.wa24.downvote_top_k, forum.wa25.like_user_forum, forum.wa6.bio (all train)

Data: /alex/halo/runs/practice/base_s4000..s4030 (base Inkling 2 Mini, temp 1.0): 31 seeds x cold/warm per template
(30 rows bench_rev .2, 1 row .3; forum generation and grading are identical between .2 and .3). Copy:
scratchpad/forum2/rows.jsonl. Starting point: ops/audit/tasks/forum-handoff.md (slice-1 agent); its findings
re-checked and confirmed below. Generator stats over seeds 4000-4199 (scratchpad/forum2/py/gen_stats.py).

| template | split | n cold/warm | success cold/warm | mean tool calls c/w | mean tokens c/w | failure classes | verdict |
|---|---|---|---|---|---|---|---|
| forum.wa24.downvote_top_k | train | 31/31 | 0.77 / 0.71 | 19.3 / 10.1 | 150k / 26k | task-text 14, model 2 | **fixed** (intent wording), then too easy: proposal |
| forum.wa25.like_user_forum | train | 31/31 | 1.00 / 1.00 | 23.2 / 13.7 | 171k / 28k | none | ok, too easy (no data-supported lift) |
| forum.wa6.bio | train | 31/31 | 1.00 / 1.00 | 6.4 / 4.0 | 18k / 10k | none | ok, too easy by design |

## forum.wa24.downvote_top_k
- TASK-TEXT FAULT (fixed): intent "Thumbs down the top {k} post ever in {forum}." with k = 5..12 reads as "the k-th
  post". 14 of 62 episodes downvoted only the k-th ranked post and said so in the answer (task ids
  forum.wa24.downvote_top_k:<seed>:0): cold 4003, 4006, 4012, 4018, 4022, 4025; warm 4006, 4009, 4012, 4015, 4018,
  4019, 4024, 4026. Fix: recall_agent/tasks/v2.py:203-205, intent now "Thumbs down the top {k} posts ever in
  {forum}." and source notes "(reworded: plural; ...)". Params, grading and the oracle are unchanged, but the intent
  string changes, so **BENCH_REV[2] and BENCH_FINGERPRINT must be bumped centrally** (test_bench_rev_pins_generation
  fails until then; that is the only expected failure from this change).
- Other failures (model): 4002 warm infeasible_missed (404 on /f/chess at turn 2, then wandered through other 404s
  and searches, never called done in 10 turns); 4026 cold turn_limit 11/12 (one open + one click per turn, 30 turns).
- Grader: all 14 infeasible answers (7 seeds x 2) pass correctly; no false passes (every success has partial=1.00,
  collateral=[]). DB-diff verified live: the generator's top k == the site's /f/<forum>?sort=top order (score DESC,
  id DESC), the k/k+1 score gap (>=3) keeps the set stable while the agent votes; downvoting only the k-th fails;
  pressing Downvote on a pre-downvoted target toggles it off and fails (state visible as "pressed" in snapshots).
- Generator: 18.5% infeasible (missing forum, a real topic absent from that seed, never a one-edit look-alike); k
  uniform 5..12 (mean 8.5 targets); 85% of feasible instances have 1-5 pre-voted targets (150 pre-up, 90 pre-down
  over 163 instances: a fair "read the button state" trap). Sibling target overlap 2/200 (different seed DB).
- Difficulty after the fix: expected ~95% both conditions (the 14 wording fails become passes) -> too easy.
  PROPOSAL (not implemented: changes generation and turn pressure; measure with the neutral prompt first): widen k
  to 8..20 (`_ranked(..., lo=8, hi=20)` in the wa24 sampler, `targets="8-20 posts"`). Always 2 Top pages, ~14
  targets; data supports it (>=102 valid (forum, k) candidates per seed over seeds 4000-4039). Cold then needs
  batching to fit 30 turns; warm is one replay batch.

## forum.wa25.like_user_forum
- No failures in 62 episodes; 8 infeasible episodes (user exists, has 5+ posts, none in that forum) all answered
  correctly, including the vacuous phrasing "Nothing to do ... nothing to like" (accepted: it names the user/forum
  and the absent condition; tested with real answers 4008 warm, 4015 cold).
- Generator: targets are exactly the user's posts in the forum as the live profile shows them (tested on 3 seeds);
  19.5% infeasible; 5-15 targets (mean 9.0); 85% of instances have pre-voted targets (192 pre-up, 87 pre-down /161).
  Seed v2 twins (amber_park12 -> amber_park121) post in the same forums, so liking a twin's post is collateral;
  but agents use /u/<user>, which excludes twins, so the trap rarely bites.
- Too easy (100/100). A two-forum lift ("in forums A and B") is not supported by the data (0 candidates on some
  seeds, mean 1.5). Recommendation: keep as is and re-measure under the neutral prompt; if still >=85%, the lever is
  site data (more heavy posters with 15-25 posts so profiles span 2-3 pages), not the template. Shares
  `_user_votes` with wa1510 (left untouched).

## forum.wa6.bio
- No failures; single-field settings change (WebArena-faithful). Grader uses norm(): surrounding whitespace and the
  intent's quotes are accepted, a truncated text fails (tested). 189 distinct contents over 200 seeds.
- Too easy by design (6.4 / 4.0 calls). Recommendation: keep as the short-horizon anchor (clean cold-vs-warm speed
  signal: 5.4 -> 3.0 turns, 100% fast_success warm). If a harder version is wanted, a dependency variant, e.g.
  'Change my bio to "Mostly posting in f/<the forum I have posted in most>"', is a new template, not a fix.

## Changes made
- recall_agent/tasks/v2.py:203-205: wa24 intent plural + source note (task-text change => central bench rev bump).
- tests/test_audit_forum2.py (new, 13 tests): wa24 plural intent across 40 seeds; live top-listing == targets,
  k-th-only fails, toggle-off of pre-downvoted fails, top k stable after votes; infeasible 404 + real answers;
  wa25 targets == profile posts in the forum, distractor collateral, real "nothing to like" answers; wa6 bio
  whitespace/quote tolerance and generator variety.

## Proposed shared-code changes
- None required. Central: bump BENCH_REV[2] and BENCH_FINGERPRINT for the wa24 intent change; re-sync the box.
