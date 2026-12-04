# Difficulty tiers, solvability and bypass tests: forum (10 templates)

Agent: tiers-forum, 2026-12-04. Brief: ops/audit/tasks/TIERS_BRIEF.md. Code: `recall_agent/tasks/v2.py` (forum section and
the two forum chore templates). Tests: `tests/test_tiers_forum.py` (new); `tests/test_audit_forum{,2,3}.py` now pin
tier 1. No harness/, eval.py, chain.py or datagen/ edits; no train/test split change; seeds used >= 4000 and 7000+.

## Mechanism

- `params["tier"]` (1, 2 or 3) is recorded on every forum instance (task and sibling).
- **Default (eval) tier.** `v2.FORUM_TIERS` holds it per template:
  - **3** for the templates that are too easy: wa1510, wa25, wa22, wa24 (projected ~95% after its wording fix), wa6, wa4, wca30120.
  - **2** otherwise: wa19, wca30190, wa27.
- **Choosing another tier:**
  - in code, `v2.FORUM_TIER_OVERRIDE = {"*": 1}` or a per-template-id entry (it is consulted first);
  - from the environment, `RECALLBENCH_TIER="2"` or `RECALLBENCH_TIER="forum.wa6.bio=1,*=3"`.
  - This is read at generation time, so it applies to eval, collect and datagen without touching them.
- **Tier 1 is byte-identical to today.** For every forum template, over seeds 4000-4039, 1, 2, 3 and 900 with i = 0..2 (1320 tasks), `RECALLBENCH_TIER=1` gives identical intents, params, siblings and budgets. The only difference is the added keys (`tier`, plus the new intent slots, which are empty at tier 1).
- **Generation changes at the default tiers**, so BENCH_REV[2] and BENCH_FINGERPRINT need the central bump.
- **Intent slots.** Templates whose wording changes per tier got a slot that renders the tier-1 text unchanged:
  - `{since}` in wa25/wa1510;
  - `{when}` in wa24 ("ever");
  - `{which}` in wa22 and wa4;
  - `{where}` in wa19, wa27 and wca30120;
  - `{how}` in wa6;
  - `{n}` in wca30190.
- **Per-tier par.** `V2[id]["tier_ideal_turns"]` is the ideal warm plan per tier. `V2[id]["ideal_turns"]` (par) stays at the tier-1 value. See the proposed diffs below.
- **Never-fail fallbacks.** Every tier generates on all 100 data seeds 4000-4099, feasible and infeasible, and on the sibling data seeds. Where a tier-3 extra condition is missing on a rare seed (at most 4 in 100), the sampler takes the nearest instance instead of failing. This applies to:
  - the user-vote twin;
  - wa22's downvoted skip;
  - wa6's score tie (it falls back to the post-count wording);
  - wca30190 (it falls back to top 25).
- **Distinct instances.** Each default tier gives 5-6 distinct goals per seed (seeds 1, 2, 3, 5, 7, 11, 900, 4000, 4001):
  - the chore templates and the test-split templates (wa4, wa27) give 6;
  - so `generate(..., 6)` on the test split has no shortfall.

## Per template

"Writes" is the number of mutating requests. "B" is the browser-only turn estimate: listing or profile page 1, its other pages in one round, detail pages ≤5 per turn, one turn per write (open + act), and done. Cold budget = 3 × `budget_turns`. Numbers are over seeds 4000-4039 (scratch `steps.txt`).

**Reading the B column.** Under this one-write-per-turn model, tier 1 itself already exceeds the brief's "budget ≥ 2× browser steps" on wa25, wa1510, wa27 and wca30190. So I held every harder tier to **max B(tier) ≤ max B(tier 1)** or **2 × B ≤ cold budget**, and kept writes ≤ tier 1's maximum.

**No budget was raised.** eval.py now gives every condition 3 × `budget_turns` ("same budget with or without recordings"), so every tier's par (`tier_ideal_turns + 1`) fits the turn limit. The test checks this.

### forum.wa1510.dislike_user_forum / forum.wa25.like_user_forum (train, default 3)

**Levers:**
- **Tier 2:** "... in forum F since <November d>". Dates appear only on post pages. 3-8 targets among 5-15 posts of the user there, with ≥2 older non-targets that must be left alone. Nobody posts on day d, so reading "since" as inclusive or exclusive gives the same set.
- **Tier 3:** tier 2 plus two conditions:
  - a target you already voted on (a toggle or switch trap);
  - a one-edit look-alike user (amber_park12 / amber_park121) who also posts in that forum.
- **Infeasible (tiers 2-3):** the user did post there, but not since d. The reason is "has not submitted anything in forum F since d", and voting on the older posts is collateral.

**Examples:**
- t1: "DisLike all submissions created by hazel_nakamura70 in forum homelab"
- t2: "DisLike all submissions created by atlas_moreau91 in forum homelab since November 14"
- t3: "Like all submissions created by spruce_eriksen3 in forum cooking since November 15"

**Writes and turns:**

| | t1 | t2 | t3 |
|---|---|---|---|
| writes, mean / max | 7.7 / 15 | 4.0 / 7 | 4.7 / 8 |
| B, mean / max | 10.6 / 18 | 8.9 / 13 | 9.8 / 14 |
| warm ideal | 5 | 6 | 6 |

These are wa1510's numbers; wa25 is similar (writes max 13 / 8 / 8, B max 16 / 13 / 14). The cold budget is 30 and the warm budget 10.

### forum.wa22.upvote_newest (train, default 3)

**Levers:**
- **Tier 2:** "the newest k posts with no comments", k 4-8. The comment counts are in the listing. The span crosses onto New page 2, and at least 3 commented posts are skipped.
- **Tier 3:** "the newest k posts I have not voted on yet", k 5-9. Your vote shows only on the post page. At least 2 skipped voted posts, including one you downvoted (upvoting it is collateral), and at most 15 post pages to read.
- **Infeasible:** a missing forum (unchanged).

**Examples:**
- t1: "Upvote the newest 6 posts in knitting forum"
- t2: "Upvote the newest 6 posts with no comments in astronomy forum"
- t3: "Upvote the newest 9 posts I have not voted on yet in birding forum"

**Writes and turns:**

| | t1 | t2 | t3 |
|---|---|---|---|
| writes, max | 12 | 7 | 9 |
| B, max | 15 | 10 | 15 |
| warm ideal | 4 | 5 | 6 |

The cold budget is 30 and the warm budget 10.

### forum.wa24.downvote_top_k (train, default 3)

**Levers:**
- **Tier 2:** "the top k posts since <November d>", k 4-8. Each top post's date is on its page. At least 2 older top posts rank above the k-th target, and the k-th target sits in the first 2 Top pages. There is a score gap of ≥3 after the k-th post under both readings of "since", so the votes do not reorder the targets.
- **Tier 3:** k 6-8, at least 4 older posts skipped, and a target you already thumbed down. Pressing ▼ again removes the vote and fails.
- **Infeasible:** a missing forum.

**Examples:**
- t1: "Thumbs down the top 10 posts ever in birding."
- t2: "Thumbs down the top 8 posts since November 10 in birding."
- t3: "Thumbs down the top 8 posts since November 11 in boardgames."

**Writes and turns:**

| | t1 | t2 | t3 |
|---|---|---|---|
| writes, max | 12 | 8 | 7 |
| B, max | 15 | 14 | 14 |
| warm ideal | 4 | 6 | 6 |

### forum.wca30190.upvote_above_avg (train, default 2)

**Levers:**
- **Tier 2:** top 25-30 of a busy forum: 3 Top pages and a larger average.
- **Tier 3:** top 30-40, falling back to 25 on a rare seed, with a target you already upvoted (the toggle trap).
- **Both tiers:** at most 14 targets, as at tier 1. Larger n would give 15-26 targets, which does not fit 24 cold turns.
- Intent wording is unchanged apart from N.

**Examples:**
- t2: "... top 25 most voted ... (of those 25 posts) in forum birding."
- t3: "... top 30 ... (of those 30 posts) in forum retrocomputing."

**Writes and turns:**

| | t1 | t2 | t3 |
|---|---|---|---|
| writes, max | 13 | 13 | 13 |
| B, max | 16 | 16 | 16 |
| warm ideal | 5 | 5 | 5 |

### forum.wca30120.top_in_both (train, retrieve, default 3)

**Levers:**
- **Tier 2:** two busy forums at top 30 or 40 (3-4 pages each). This is the forum3 proposal.
- **Tier 3:** three forums' top 20, 30 or 40: "in each of the forums A, B and C".
- **Both tiers:** the answer has 2-6 names (tier 1 allows 1). A one-name answer would make the order check vacuous.

**Examples:**
- t2: "... top 40 by votes in both forum homelab and forum photography ..."
- t3: "... top 40 by votes in each of the forums cooking, photography and climbing ..."

**Turns:** B = 3 and the warm ideal is 3 at every tier.

### forum.wa6.bio (train, default 3)

**Levers:** the bio text depends on your own profile (3-5 pages). The lead phrase is one of six ("Mostly posting in", "Best known for", "Find me in", ...), so a seed has 6 distinct goals.
- **Tier 2:** 'Change my bio to "<lead> f/<forum>" ..., where <forum> is the forum I have submitted the most posts to'. On a tie in post counts it uses the harder criterion: the forum where my posts have the highest combined score.
- **Tier 3:** the two forums with the highest combined score of my posts, the higher first. On a score tie (1 seed in 40) it uses the two forums with the most posts.

**Grading:** an exact bio, with case and spacing free. These fail: the order swapped, the placeholder text, and a wrong forum.

**Budget:**
- The tier-2/3 warm plan is lookup; profile p1; other pages; settings replay; done = 5, so par is 6.
- That exceeds `budget_turns` 4, but not eval's turn limit of 12 (3 × 4, now in every condition).
- B = 4. The budget is unchanged.

### forum.wa4.subscribe_from_post (test, default 3)

**Levers:**
- **Tier 2:** "Subscribe to every forum that <user> has posted in." (forum3's proposal.) The user posts in 3-6 forums, at least one of which you are already subscribed to (pressing again unsubscribes). The user has a one-edit look-alike who posts in a different set of forums. Requiring the look-alike to post outside the set gave only 4-5 distinct instances on some seeds.
- **Tier 3:** tier 2 plus ", and unsubscribe from all other forums". At least one subscription must go. This is the same endpoint, with the toggle off.

**Turns:**

| | t1 | t2 | t3 |
|---|---|---|---|
| writes, max | 5 | 5 | 7 |
| B, max | 7 | 8 | 10 |
| warm ideal | 4 | 5 | 5 |

The cold budget is 24, so 2 × 10 ≤ 24.

### forum.wa19.post_in_forums (train, default 2)

**Levers:**
- **Tier 2:** 'Post in each forum that <user> has posted in, with title "..."'. The user posts in 4-6 forums, and a one-edit look-alike posts in other forums.
- **Tier 3:** a user active in 6-8 forums over 2+ profile pages (more targets and more pages).

**Turns:**

| | t1 | t2 | t3 |
|---|---|---|---|
| writes, max | 7 | 6 | 8 |
| B, max | 9 | 8 | 11 |
| warm ideal | 4 | 5 | 5 |

The cold budget is 24, so 2 × 11 ≤ 24. The warm par of 6 is within the budget of 8.

### forum.wa27.edit_add_line (test, default 2)

**Levers:**
- **Tier 2:** "Edit my posts in the F forum since <November d> ...". 3-8 targets with ≥2 older posts of yours there to leave alone.
- **Tier 3:** two forums: "the A and B forums since d". 4-10 targets with ≥3 older ones, and both forums have targets.
- **Infeasible (tiers 2-3):** you posted there, but nothing since d.
- The oracle now follows each post's own forum.

**Examples:**
- t2: "Edit my posts in the baking forum since November 9 by adding a line ..."
- t3: "Edit my posts in the birding and boardgames forums since November 15 ..."

**Turns:**

| | t1 | t2 | t3 |
|---|---|---|---|
| writes, max | 22 | 16 | 20 |
| B, max | 25 | 19 | 23 |
| warm ideal | 6 | 6 | 6 |

## Tests (tests/test_tiers_forum.py)

**What the tests check:**
- **Generation:**
  - the tier is recorded;
  - intents stay natural;
  - the default tiers;
  - the env and code override;
  - on every seed, tiers 2-3 generate, with target counts ≤ tier 1's maximum.
- **Targets equal the live site** (2 instances per template and tier). They are read from the site's pages, not from the generator's data:
  - listings and profiles page by page;
  - dates and your own vote state from post pages;
  - comment counts, Top order and /forums state;
  - the "since" day reads the same inclusive and exclusive.
- **Valid routes pass:**
  - the site's targets written through the API in reverse order;
  - bio case, spacing and a final period;
  - retrieve answers as a list, a sentence, bullets or upper case;
  - the oracle UI run, tiers 1-3 for each template, which also only hits the template's endpoints.
- **These fail:**
  - done without acting;
  - "Not possible: <the reason>" on a feasible instance;
  - partial work (one target left out; wa4 tier 3 subscribing without the unsubscriptions);
  - over-broad action: every candidate the filter should have narrowed (older posts, the whole span or top n), or every forum;
  - look-alikes on top of correct work: an older post, a skipped commented or voted post, a twin user's post or forum;
  - toggle traps: pressing the button on an already-done target (wa24 and wca30190 tier 3), or upvoting a skipped downvoted post (wa22 tier 3);
  - confident wrong answers for wca30120: reversed order, a missing name, an extra name, and at tier 3 the two-forum answer to a three-forum question;
  - wa6 bio wrong in order or forum, or left as the placeholder.
- **Infeasible tiers 2-3:**
  - the oracle's report passes;
  - "Done." and a bare "This is not possible." fail;
  - acting on the user's older posts is collateral;
  - real phrasings pass ("hasn't posted anything in F since ...", "There are no submissions by U in forum F since ..."), and a success claim fails.

**Results:** `tests/test_tiers_forum.py` 118 passed (338 s). `test_tasks_v2.py`, `test_tasks_v2_chore.py`, `test_tasks_v2_grading.py` plus `test_audit_forum{,2,3}.py`: 243 passed, 3 failed, none caused by forum: `test_chore_retrieve_answers` (shop wca10160 money total), `test_infeasible_needs_the_missing_condition_and_no_write_claim` (shop wa240 phrasing, grading.py:338), and `test_bench_rev_pins_generation` (expected: the new fingerprint d9163b1601b4f307 needs the coordinator to bump BENCH_REV). Tier 1 is byte-identical to before on 1320 instances, apart from the added `tier`/`since` keys.

**Oracle sweep** (scratch `sweep.py`: every forum template × tiers 1-3 × seeds 7000-7007 × i 0-1, feasible and infeasible, real browser): 480/480 solved across tiers 1-3 before the last edits; 320/320 solved for tiers 2-3 on the final code (20 template×tier cells, 16/16 each).

## Proposed shared diffs (not applied)

1. **Per-tier par.** In `tasks/v2.py` `par_turns`, plus one line in eval.py:

   ```diff
   -def par_turns(template_id: str) -> int | None:
   -    ideal = V2.get(template_id, {}).get("ideal_turns")
   +def par_turns(template_id: str, params: dict | None = None) -> int | None:
   +    meta = V2.get(template_id, {})
   +    ideal = meta.get("tier_ideal_turns", {}).get((params or {}).get("tier")) or meta.get("ideal_turns")
        return ideal + 1 if ideal else None
   ```

   In eval.py: `v2_par(task.template_id, task.params)`. Also add `"tier": task.params.get("tier")` to the eval row, so results can be split by tier.

2. **One tier switch for all sites.** forge, shop and forum each have a `<SITE>_TIERS` / `<SITE>_TIER_OVERRIDE` / `_<site>_tier()` with the same `RECALLBENCH_TIER` env syntax. One shared `tier_of(template_id, defaults)` would remove the copies. Mine imports `os` locally, to stay inside the forum section.

## Left open

- **Infeasible tiers 2-3 of wa25/wa1510/wa27.** A report that ignores the date ("X has not posted in F") still passes, because `_REASONS` needs only the user and forum. It is true about "since d" but not literally true. Adding the date as a required term would reject correct paraphrases ("this month", "recently"). I left the shared grader alone.
- **wa6 par.** At tiers 2-3, par 6 is above `budget_turns` 4. It is within eval's turn limit of 12. The template-level `ideal_turns` (used for par until diff 1) stays at the tier-1 value of 3.
- **Tier 2 of wa22 and wa24 has fewer writes than tier 1** (filters instead of volume). It is harder by reading, not by step count. The neutral-prompt baseline should confirm the ordering; if tier 2 ≥ tier 1 in success, swap in tier 3 as the default (it already is the default).
- **wa6** was the short-horizon anchor (forum2). At its default tier 3 it no longer is; set `forum.wa6.bio=1` if that anchor is wanted.
- **Not run:** the 5090 quick check (it needs a coordinator sync).
