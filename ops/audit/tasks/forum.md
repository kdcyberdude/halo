# RecallBench v2 task audit: forum, slice 1 (wa1510, wa19, wa22)

Auditor: forum slice-1 agent, 2026-12-04. The coordinator split the forum site into three slices mid-audit. This file
covers only `forum.wa1510.dislike_user_forum`, `forum.wa19.post_in_forums` and `forum.wa22.upvote_newest`. What I
found earlier on the slice-2 and slice-3 templates is in `ops/audit/tasks/forum-handoff.md`.

**Data.** I used the box's `runs/practice/base_s4000..s4030` (train templates, base Inkling 2 Mini at temperature 1.0,
cold and warm). That is 31 seeds x 2 conditions x 3 templates = 186 episodes. 180 of them are bench_rev `2026-12-04.2`
and 6 (seed 4030) are `.3`. I also re-ran the current answer graders (`set_answer_ok`, `infeasible_report_ok`) on
every forum row. The verdicts were unchanged, and every regenerated intent matched its trace, so forum generation is
the same in `.2` and `.3`.

I queued no extra runs. 31 seeds per condition was enough, and I changed no code that would need a rerun.

## Summary

| template | split | n cold/warm | success cold / warm | mean tool calls c/w | mean tokens c/w | failures (cold+warm) | verdict |
|---|---|---|---|---|---|---|---|
| forum.wa1510.dislike_user_forum | train | 31 / 31 | 0.97 / 0.97 | 25.7 / 14.0 | 201k / 30k | model 2 | ok, too easy |
| forum.wa19.post_in_forums | train | 31 / 31 | 0.29 / 1.00 | 28.2 / 11.0 | 195k / 21k | model 22 (all cold turn_limit) | ok; cold is turn-bound, warm is trivial |
| forum.wa22.upvote_newest | train | 31 / 31 | 0.90 / 0.97 | 21.1 / 12.3 | 175k / 23k | model 4 | ok, too easy |

- **Faults found:** none in the grader, task text, site or harness for these three templates. Every failure is a model fault.
- **Generators:** I sampled 200 seeds (4000-4149 and 6000-6049) and found no degenerate or impossible instance.
- **Regression tests:** 21 new tests in `recall_agent/tests/test_audit_forum.py`, run through the real site endpoints. They all pass.
- **Changes:** I changed no code in v2.py or `sites/forum/`. Task text and grading meaning are unchanged, so these three need no bench_rev bump.

## forum.wa1510.dislike_user_forum (train)

**Task text.** "DisLike all submissions created by {user} in forum {forum}" is the WebArena wording.
- It is unambiguous: "DisLike" maps to the ▼ Downvote button.
- In infeasible instances (5 of 31 here, 17% of 200 sampled), the user exists and has at least 5 posts, just none in
  that forum. That is genuinely infeasible, and the agent has to check to find out.

**Grader.**
- What it requires: vote = -1 on every target, and only the targets' scores may change. Any other vote is collateral.
- What the tests show (all through the site's own vote API):
  - A target the user had upvoted, switched by pressing ▼ once, passes.
  - A target that was already downvoted and left alone passes.
  - Pressing ▼ on an already-downvoted target removes the vote, and that fails.
  - Downvoting the look-alike twin's post fails.
- I checked all 9 infeasible passes: each one names the user and forum and says there are no submissions.

**Generator.**
- 5-15 targets: median 9, max 15.
- The forum is always a busy one (5-8 listing pages), and the user's profile spans 2 pages in 89% of feasible instances (148/166).
- In 50% of feasible instances (83/166) at least one target is already downvoted, so pressing ▼ again would remove it (the toggle trap). Across all instances, 202 targets are already upvoted and need a switch.
- A look-alike twin (e.g. `amber_park12` / `amber_park121`) posts in the same forum in 61% of feasible instances.
- Warm siblings come from another seed and record `GET /u/{u_slug}` plus the vote card, which is sensible.

**Site.** Post pages show the pressed or not-pressed state of the vote buttons in the snapshot. The earlier dev4 issue
("a text agent cannot tell already voted") is fixed.

**Failures.**
- `forum.wa1510.dislike_user_forum:4009:0` cold, turn_limit with 11/13 done: model fault (slow, out of turns).
- `forum.wa1510.dislike_user_forum:4030:0` warm, infeasible_missed: model fault. It re-checked the profile and forum
  listings in both sort orders for all 10 turns and never called done.

**False passes.** Successes are graded on DB state against the full target list, and none was suspicious. Typical
answers name each post and say "already downvoted, left unchanged".

**Difficulty.** Too easy (97% in both conditions). The like twin `wa25` is at 100/100 (slice 2). Both are built by
`_user_votes`, so any change should go to both, to keep the inverse pair symmetric.

**Proposal (not implemented; it changes the intent, so a bench_rev bump is needed):**
- Wording: "DisLike all submissions created by {user} in forum {forum} since {date}", with `{date}` a November day
  that splits the user's 5-15 posts in that forum into 3-8 targets and at least 2 older non-targets.
- Why it helps: post dates are shown only on post pages (listings show no dates). Every candidate post therefore has to
  be opened and read before voting.
  - Cold costs little extra, because the agent opens each post to vote anyway.
  - The warm strategy "replay a vote for every id on the profile page" now fails. Warm currently succeeds blindly at 97%.
- Infeasible variant: a date after the user's last post in that forum. Its reason is a condition, so `_CONDITIONS`
  needs "since"/"after".
- Same change for wa25 ("Like all submissions ... since {date}").

## forum.wa19.post_in_forums (train)

**Task text.** 'Post in each of the {forums} forums with title "{title}"'.
- 5-7 named forums out of 12, and the title is always new.
- The body is not specified and is not graded, which is correct.
- There is no infeasible variant.

**Grader.**
- Required: one new post per forum with author 1 and the title. Title spacing and case are free (`norm`).
- Allowed: the automatic self-upvote row.
- Tests via `POST /submit`:
  - With or without a body, and with padded spaces in the title: passes.
  - A missing forum, a duplicate post in one forum, an extra forum, or a changed title: each fails.

**Site.**
- The `/submit` select now lists all 12 forums with their ids. The dev4 truncation of the 13th option (woodworking) is gone.
- `/submit?forum=<name>` preselects the forum, and `/forums` shows the ids (`#sub-N`).

**Failures.** All 22 cold failures are turn_limit at 24 turns (3 x budget 8), with 3-6 of 5-7 posts done. All are
model faults: the model issues one browser action per turn (open, then select, then type, then click), so each post
costs about 4 turns.
- Batching select+type+click in one turn is possible, since the refs are stable. For example
  `post_in_forums:4030:0` cold did 7/7 posts in 22 turns.
- Seeds: 4000-4003, 4005, 4007, 4009, 4011, 4012, 4015, 4017-4020, 4022-4029 (task id `forum.wa19.post_in_forums:<seed>:0`).
- Cold success depends on the forum count: 5 forums 5/9, 6 forums 1/9, 7 forums 3/13.
- Warm is 31/31: one `POST /submit` replay per forum.

**Difficulty.** The mix (cold 29%, warm 100%, mean 64%) is near the target on average, but the two halves measure
different things.
- Cold measures action batching under a tight budget. With the neutral prompt (no "batch independent actions" hint) it
  will probably fall towards 10%.
- Warm measures nothing beyond the replay.

**Proposals (not implemented):**
- (a) If the neutral prompt drops cold below 15%: use 4-6 forums instead of 5-7, or set `budget_turns` 8 -> 10
  (cold limit 30). Neither changes what is graded, but both change params or the budget, so bump bench_rev.
- (b) Make warm require reading: 'Post with title "{title}" in each forum where {user} has posted', where `{user}` is a
  prolific poster active in 4-6 forums.
  - The agent must read the user's profile (2 pages) to get the forum set, then replay one submit per forum.
  - The look-alike twin, who posts in a subset of the same forums, is a natural trap.
  - Infeasible variant: a user with no posts. This changes the intent.

## forum.wa22.upvote_newest (train)

**Task text.** "Upvote the newest {k} posts in {forum} forum" is the WebArena wording.
- "Newest" equals the forum's New order (created DESC, id DESC), and the generator requires a clear time cut after
  the k-th post.
- k is 5-12, and 22% of sampled instances have k > 10, which crosses onto page 2.
- Infeasible (8 of 31 here, 21% of 200 sampled) is a forum name that does not exist, so `/f/<name>` returns 404.

**Grader.**
- Required: vote = +1 on the k targets, and only their scores may change.
- Tests via the vote API:
  - Upvoting the targets (skipping ones I had already upvoted) passes.
  - An upvote on a non-target that is then undone leaves no change and passes.
  - Upvoting k+1 posts fails.
  - Switching a non-target's existing downvote to an upvote and then "toggling off" fails. That is correct, because
    the original downvote is gone.
- I checked all 13 infeasible passes: each says the forum does not exist.

**Generator.**
- The targets equal the site's New listing on every sampled seed (a test checks this).
- In 200 instances, 134 targets were already upvoted and 69 already downvoted, so the toggle trap is common.

**Failures (all model faults).**
- `forum.wa22.upvote_newest:4007:0` cold, collateral: the forum "running" does not exist, and the model upvoted the
  11 newest posts on the home page instead.
- `forum.wa22.upvote_newest:4023:0` cold, collateral: the same pattern, 9 home-page posts.
- `forum.wa22.upvote_newest:4028:0` cold, collateral: by mistake the model pressed ▲ on post 81, a non-target it had
  downvoted. It then pressed ▲ again to "undo", which removed the original downvote. The snapshot showed
  `▼ Downvote pressed` before the click.
- `forum.wa22.upvote_newest:4007:0` warm, infeasible_missed: it searched for "running" for 10 turns and never called done.

**Difficulty.** Too easy (90% cold, 97% warm). The missing-forum infeasible variant is trivially detectable (a 404).

**Proposal (not implemented; it changes the intent):**
- In about half the instances: "Upvote the newest {k} posts in {forum} forum that have no comments yet", with k 4-8.
  - Comment counts are shown in the listing.
  - Busy forums have 21-37 zero-comment posts, so the k targets spread over 2-4 New pages.
  - Already-voted posts and posts with comments sit in between them.
  - The filter defeats "replay the first k ids" in warm, and in cold it makes the agent count across pages.
- Raise the other half to k 8-20, so most instances cross onto page 2.
- Infeasible variant: keep the missing forum. Optionally add "with no comments yet" in a small old forum where every
  post has comments. That is a real absent-condition case, with the reason "no posts without comments" (needs a
  `_CONDITIONS` entry for "comment").

## Proposed shared-code change (not made: `_INFEASIBLE_RE` is shared by every site)

The current regex misses some correct infeasible reports. No practice trace was failed by this, because the current
prompt makes the model write "Not possible: ...". It matters once the prompt becomes neutral. Probed on a real wa1510
or wa22 instance, these fail today:

- "{user} hasn't posted anything in {forum}."
- "{user} has not submitted anything in forum {forum}"
- "{user} never submitted anything to f/{forum}."
- "I found 0 submissions by {user} in {forum}; nothing was disliked."
- "{forum} is not one of the forums on this site."

Diff in `recall_agent/tasks/v2.py` (`_INFEASIBLE_RE`, after the `\bnever\s+(?:arrived|sent|received|came)\b` line):

```diff
   | \bnever\s+(?:arrived|sent|received|came)\b
+  | \b(?:has|have|had)\s*(?:n[o']?t|not)\s+(?:(?:yet|ever)\s+)?(?:posted|submitted)\b | \bnever\s+(?:posted|submitted)\b
+  | \b(?:has|have|had|found)\s+0\b | \bnot\s+one\s+of\s+the\b
   | \b(?:are|is|were|was|have|has)\s+(?:all\s+)?(?:already\s+)?expired\b | \bonly\s+expired\b
```

- With this diff all five pass, provided the sentence names the user or forum and (for wa25/wa1510) "posted" or
  "submitted".
- Success claims such as "I have posted in all 5 forums" are still rejected.
- Like the existing "found zero", `found 0` also matches "Done. I found 0 errors.". That sentence still fails
  `infeasible_report_ok`, because it names neither the forum nor the user.
- This changes grading meaning, so bump bench_rev.

## Re-sync / rerun

- No code changed for these three templates, so nothing needs re-syncing for them.
- `tests/test_audit_forum.py` is new and local only.
- If the `since {date}` (wa1510+wa25) or `no comments yet` (wa22) proposals are adopted, rerun practice seeds for those
  templates after the bench_rev bump.

## Test status (end of audit)

I ran `uv run pytest -q tests/test_audit_forum.py tests/test_tasks_v2_grading.py tests/test_tasks_v2.py`:
200 passed and 1 failed.

- The failure is `test_bench_rev_pins_generation`.
- It is not from this slice. Another agent edited `tasks/v2.py` concurrently (wa24 now reads "top {k} posts"), which
  changes generation without a bench_rev bump.
- It needs the central bench_rev bump.
