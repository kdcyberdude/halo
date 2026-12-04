# Audit slice forge2 (2026-12-04)

Templates: forge.wa351.add_members (train), forge.chore.assign_to_author, forge.wa354.star_top, forge.wa999.assign_issues (test).
No template or site code changed by this slice. Tests: `recall_agent/tests/test_audit_forge2.py` (13 tests, all pass).

Traces: practice `base_s4000..4030` (wa351, bench_rev .2 and .3), `base_test_s6000..6002`, plus my reruns
`/alex/halo/runs/audit/forge2_t6700..6709` (test, bench_rev .4) and `forge2_r4700..4705` (wa351, bench_rev .4/.5). Base Inkling 2 Mini, temp 1.0.
Local copies: `scratchpad/forge2/raw/{rows.tsv,audit.jsonl}`.

| template | split | n cold/warm | success cold/warm | mean tool calls c/w | mean tokens c/w | failure classes | verdict |
|---|---|---|---|---|---|---|---|
| forge.wa351.add_members | train | 37/37 | 54% / 100% | 28.1 / 11.5 | 181k / 18k | 17 model (turn_limit, serial single actions) | ok |
| forge.chore.assign_to_author | test | 13/8 | 100% / 100% (4+2 infeasible, all reported) | 28.9 / 16.8 | 228k / 36k | none | needs change (too easy) |
| forge.wa354.star_top | test | 13/8 | 100% / 100% | 18.5 / 12.1 | 81k / 18k | none | needs change (too easy) |
| forge.wa999.assign_issues | test | 13/8 | 62% / 88% | 27.8 / 15.8 | 239k / 30k | 5 model turn_limit (cold), 1 model infeasible_missed (warm) | ok |

Another 15 warm test episodes (seeds 6701, 6702, 6705, 6707, 6708, all three test templates) ended `error` before turn 1. That is a harness fault, explained below, and those episodes are left out of the table.

## Harness fault that blocks warm test runs (most important)
`record_library` (eval.py:133) records the `forum.wa27.edit_add_line` sibling. Its post bodies contain `long-term` / `follow-up`.
On the box, browser-recall's `escRe` escapes `-` (`/[.*+?^${}()|[\]\\\/-]/`), and `noticeTemplate` then builds
`new RegExp(..., 'gu')`, which rejects `\-`. The result is `RuntimeError: Invalid regular expression ... Invalid escape`, so
every warm test episode at that seed fails. The local `browser-recall/knowledge/cards.js:246` already has the fix
(uncommitted, mtime 21:39) but **the box copy (20:21) does not. Re-sync browser-recall to the box.** Affects all test
templates, not only forge. Rows: `forge2_t6701/02/05/07/08` warm; there were already at least 17 such rows across `/alex/halo/runs/audit` mid-run.

## forge.wa351.add_members (train): ok
- Text and grader: correct. The intent shows the role in lower case ("as reporter"). The site's select and the grader use
  the capitalised role. A lower-case `access_level` POST is rejected by the site with no write (tested), so it cannot
  produce a false fail. The grader accepts `@username`, a wrong role later corrected (INSERT OR REPLACE), and any order.
  It rejects a wrong role and a look-alike distractor invite (collateral). Covered by
  `test_add_members_via_member_form` and `test_add_members_wrong_role_fails`.
- Generator: 200 seeds, 5-8 non-member targets, no errors, no duplicate goals.
- Failures: all 17 are model faults, end=turn_limit (24) with 1-3 members missing and no collateral. The model does one UI
  action per turn (select, type, click), e.g. `forge.wa351.add_members:4006:0` cold, `:4700:0`, `:4702:0`, `:4704:0` cold.
  Cold successes batch the actions.
- Difficulty: cold 54% matches the target. Warm 100% (replay of one POST per user) is easy but expected for warm.
- Minor realism note, no change: user 1 can add members to repos it does not belong to (v2 projects); the site has no permission checks.

## forge.chore.assign_to_author (test): too easy
- Text, grader and site are correct. Targets equal the site's `?state=open&assignee=none&milestone=X` list over all
  pages, and each issue page shows the author as `#author` (tested on seeds 6000-6007). Every author is an assignable
  member. Assigning to the authors passes; also assigning the distractor (an already-assigned issue, reassigned to its
  author) fails. About 9% of target issues were opened by user 1 (assign to yourself), which is fine.
- Infeasible variant: a milestone other repos have but this one does not. Sometimes it is a near-name, such as "Beta" when the repo has "Beta 2", which is a fair trap.
  All 6 infeasible episodes were reported correctly (e.g. `:6704:0`, `:6705:0`, `:6706:0`, `:6707:0`). Reports that do
  not name the milestone fail (tested).
- Generator: 4-10 targets on every seed (6000-6199). The fallback branch was never used. Duplicate goals appear only at n>1.
- Difficulty: 13/13 cold and 8/8 warm. Cold is expensive (29 calls, 228k tokens) but never fails.
  **Proposal (changes the task meaning, so it is not implemented):** add a dependency on the members page.
  New wording: "Assign every open issue in milestone "{milestone}" of the {repo} repo that has no assignee to the user who
  opened it, if that user is a Developer or Maintainer of the repo; leave the others unassigned." Generator: keep a
  (repo, milestone) group only if it has 4-10 qualifying issues and at least 2 issues opened by Guests, Reporters or the
  Owner. Targets are the qualifying issues; the excluded issues become distractors (collateral if assigned). This is about
  6 lines in v2.py:1993-2025. The roles exist in v1 project teams (site members page).

## forge.wa354.star_top (test): too easy
- Text: keeps WA's "most stared" wording. Targets equal the dashboard's "Most stars" order (tested, including page 2 for
  k=9). There is a gap of at least 2 stars at the cut, so starring cannot reorder the boundary.
- Grader: correct. It requires a stars row for each top-k repo and allows the star-count side effect. The "Unstar" trap
  works: pressing the button on an already-starred top repo removes its star and fails, and starring it again passes. A
  (k+1)-th repo is collateral. Tested in `test_star_top_via_site_and_unstar_trap`.
- Generator: k is 4-9, spread evenly. 0-3 of the top k are already starred (mean 1). `needs` was never empty on 600 samples.
  Over 600 samples there were 104 duplicate canonical goals at n=3 (few valid k per seed); this does not matter at n=1.
  The `next()` can raise StopIteration in theory but cannot in practice (44 projects, 6 starred).
- Difficulty: 13/13 cold and 8/8 warm. Models handled the already-starred trap every time.
  **Proposal (not implemented):** make k 8-15 (the list shows 8 per page, so the targets always span 2 pages) and seed 3-5
  of user 1's 6 stars among the top 15 (`extend_v2`: `mine = r.sample(top15, r.randint(3,5)) + r.sample(rest, ...)`),
  so the Unstar trap is hit 2-4 times per instance. A further natural filter: "...most starred repos in Forge that I do
  not own" (the owner column is on the dashboard).
  The seed change touches `sites/forge/seed.py` (shared by other forge templates); `wa354` is the only user of `stars`.

## forge.wa999.assign_issues (test): ok
- Text, grader and site are correct. Targets equal the `?state=open&label=X` list over all pages (tested). Assigning
  every target passes and assigning one fewer fails. Already-assigned targets must be reassigned, as the text says.
- Infeasible variant: the account is not a member. The site's assign API returns 400 "... is not a member of this
  project" and the issue page's select does not list them, so the task is truly infeasible. The reason must name the
  account plus member/assignee/access (tested). Grading note: an agent that adds the user as a member and then assigns
  fails (collateral). I think that is acceptable (GitLab-like, and the brief forbids unrequested writes).
- Failures:
  - model, cold turn_limit (30): `:6001:0`, `:6700:0`, `:6701:0`, `:6704:0`, `:6708:0`. One browser action per turn, 3
    per issue, 8-14 issues.
  - model, warm infeasible_missed: `:6000:0`. It made 13 failed assign replays, then spent its 10 turns looking up how
    to add a member and never called done.
  - 4/4 cold infeasible episodes and 1/2 warm were reported correctly. No false passes found: the infeasible successes
    made no writes and named the reason.
- Difficulty: 62% cold and 88% warm, a good spread.

## Proposed shared-code changes
- None to the graders. The only shared issue is the browser-recall re-sync above (harness side, already fixed locally).

## Tests
`uv run pytest -q tests/test_audit_forge2.py`: 13 passed.
`tests/test_tasks_v2_grading.py tests/test_tasks_v2.py`: 179 passed, 1 failed (`test_bench_rev_pins_generation`). The
generation fingerprint moved because of other slices' concurrent edits; this slice changed no generator. It needs the
central bench_rev bump.
