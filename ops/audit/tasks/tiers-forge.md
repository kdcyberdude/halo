# Forge difficulty tiers (2026-12-04)

Scope: the 9 forge templates. Code: `recall_agent/tasks/v2.py` (forge section and the forge chore section). Tests:
`tests/test_tiers_forge.py` (new); `tests/test_audit_forge.py` and `tests/test_audit_forge2.py` now pin tier 1 with an
autouse fixture. No site, harness, eval, chain or datagen change. Grading code is unchanged: every tier is graded by
the existing DB diff (wanted rows, and any other change is collateral). Tier levers live in the generators only.

## Mechanism (mirrors the shop agent's `SHOP_TIERS`)
- `params["tier"]` is 1, 2 or 3 and is recorded in every instance. The warm sibling is sampled at the same tier.
- `FORGE_TIERS[id]` holds the default eval tier: 3 for wa330, wa298, wa354 and chore.assign_to_author (≥85% in the
  baseline), 2 for the others. A tier is passed in through `FORGE_TIER_OVERRIDE[id]` or `["*"]` (tests, curricula), or
  through the env var `RECALLBENCH_TIER`, which is the same var and syntax the shop agent uses.
- **Tier 1 is unchanged.** It makes the same rng draws, so the intent, params and sibling are identical to the pre-tier
  code (the only difference is the extra keys).
  - Checked on 9 templates × 30 seeds × 3 instances against a copy of the old package: 810/810 identical.
  - Pinned by `test_tier1_is_the_original_generation` (hash `14d4ca5c6fe55743`).
- Where a tier adds text, the intent template got an empty-at-tier-1 slot: `{also}`, `{skip}`, `{same_role}`,
  `{purpose}{cond}`, `{kind}{cond}`, `{which}{any_label}{keep}`, `{ms_phrase}{cond}`. wa999 now uses `{labels}`, which
  renders as `"x" label`.
- `FORGE_TIER_IDEAL[id]` gives the ideal warm turns per tier. Par stays per template (`IDEAL_TURNS`); tests check that
  ideal + 1 ≤ budget_turns at every tier.
- **No budget changed.**

## Solvability measure
"B" is the number of turns a browser-only agent needs:
- read rounds, where independent page loads are batched into one turn;
- plus one turn per write (conservative: no batching of writes);
- plus `done`.

The requirement is 2·B ≤ cold budget (3 × budget_turns). It holds at every tier for every template, with one exception:
wa999 tier 1, which is unchanged, needs up to B=17 against a cold budget of 30 on its 13-15-issue instances.

The oracle UI run (Playwright, real requests) solves sampled instances of every template × tier. It only hits the
declared endpoints. The table below is over seeds 7000-7029, feasible instances. "Oracle steps" are raw scripted
browser actions.

| template (budget, cold) | tier 1 | tier 2 | tier 3 |
|---|---|---|---|
| wa330.follow (8, 24) | 6-9 rows, B 7-10, ideal 4 | 9 rows, B 9, ideal 4 | 9 rows, B 10, ideal 5 |
| wa351.add_members (8, 24) | 5-8, B 7-10, ideal 4 | 6-7, B 9-10, ideal 5 | 6-7, B 9-10, ideal 5 |
| wa293.invite_collaborators (8, 24) | 5-8, B 7-10, ideal 4 | 5-7, B 8-10, ideal 5 | 5-7, B 8-10, ideal 5 |
| wa328.open_issue (8, 24) | 5-7, B 7-9, ideal 4 | 5-6 of 7 repos, B 8-9, ideal 5 | 7 of 9 repos, B 10, ideal 5 |
| wa298.members_of_my_repo (5, 15) | 3-6 names, B 3, ideal 4 | 1-4 names, B 4, ideal 4 | 1-3 names, B 4, ideal 4 |
| wa999.assign_issues (10, 30) | 6-13, B 10-17, ideal 6 | 6-10, B 10-14, ideal 6 | 8-11, B 12-15, ideal 6 |
| wa354.star_top (8, 24) | 4-9, B 6-11, ideal 4 | 9-11, B 10-12, ideal 4 | 5-9, B 7-12, ideal 5 |
| chore.staff_by_workload (10, 30) | 7-11, B 11-15, ideal 6 | 6-8, B 11-13, ideal 6 | 5-7, B 10-12, ideal 6 |
| chore.assign_to_author (12, 36) | 4-10, B 9-15, ideal 6 | 4-10, B 9-15, ideal 6 | 5-10, B 10-15, ideal 6 |

Coverage: the share of seeds (7000-7199) with no instance of a tier is 0/200 everywhere except tier 2 of
assign_to_author (2), wa298 (1) and wa354 (1). None of these three uses tier 2 as its default.

## Per template

### forge.wa330.follow (train, default 3)
- **Levers:**
  - T2: 9 accounts, 6 of them with a look-alike account, 2 already followed (their button says Unfollow) → 7 follows.
  - T3: 7 listed accounts (4 look-alikes, 2 already followed), plus 2 people given by full name and repo. Each shares
    the full name with another account that is not in that repo, so the agent has to check the repo's members page or
    the user's profile.
- **Examples:**
  - T1: `Follow ["rosa.torres3", "kai.alvarez4", "hana.kowalski", "emeka.abbott", "nikhil.kowalski", "pablo.petrov"] on Forge`
  - T2: `Follow ["kai.alvarez", "kai.alvarez4", "nikhil.kowalski", "olga.abbott", "beatriz.bauer", "noor.zhang", "valentina.dubois", "tomas.bauer", "tomas.bauer3"] on Forge`
  - T3: `Follow ["beatriz.bauer", "tomas.bauer", ...] on Forge, and also Sven Hansen from the oak-bot repo and Rafael Martin from the meadow-core repo`
- **Tests:**
  - pass: API route, an already-followed account followed again (no change);
  - fail: no-op, false infeasible claim, partial, the toggle pressed on every listed profile, the same-name look-alike
    (instead of or as well as the right person), the distractor.

### forge.wa351.add_members (train, default 2)
- **Levers:**
  - T2: 6-7 new users plus 1 listed user who is already a member with another role, and the clause "(skip anyone who
    is already a member)". Re-adding that user changes their role (the site does INSERT OR REPLACE), which counts as
    collateral.
  - T3: 2 such members. One new user's same-display-name look-alike is a member, so a name match on the members page
    skips the wrong person.
- **Examples:**
  - T2: `Add the following users to repo summit-sdk as guest: "valentina.dubois", ... and "sven.hansen" (skip anyone who is already a member)`
  - T3: `... as guest: "tariq.schmidt", "noor.petrov", "sven.hansen", "sven.hansen5", "tariq.schmidt7", ... (skip anyone who is already a member)`. Here sven.hansen5 and tariq.schmidt7 are members, and sven.hansen and tariq.schmidt are new.
- **Tests:**
  - pass: reverse order, @usernames, re-adding a member with their current role;
  - fail: no-op, partial, adding everyone listed, skipping the look-alike's twin.

### forge.wa293.invite_collaborators (train, default 2)
- **Levers:**
  - T2: each invitee gets the role they hold in another repo. The roles differ (2+), so one role for everyone fails.
  - T3: the same, plus 1 listed person who is already in the repo with another role and has to keep it.
- **Examples:**
  - T2: `Invite emeka.reyes4, zofia.costa, kai.alvarez4, quinn.jansen and hugo.larsen as collaborator(s) to glacier-sync repo, each with the same role they have in the quartz-ui repo`
  - T3: `Invite noor.petrov, ... as collaborator(s) to cinder-bot repo, each with the same role they have in the forge-api repo (anyone who is already in cinder-bot keeps their current role)`
- **Tests:**
  - pass: the API route;
  - fail: partial, one role for all, inviting everyone listed with their source role.

### forge.wa328.open_issue (train, default 2)
- **Levers:**
  - T2: the title is an existing issue title. Of 7 listed repos, 1-2 already have it open (skip them) and 1 has it only
    closed (it still needs one). The clause is "that does not already have an open issue with this title".
  - T3: 9 repos: 2 open, 1-2 closed only, and 1 with an open look-alike title (same subject, another verb), which still
    needs one.
  - Titles from the seed's split "Speed up" verb ("Speed X", "up X") are excluded.
  - Tier 1's typo "respositories" (WA's own) is kept.
- **Examples:**
  - T2: `Open an issue with title "Support metrics endpoint" in each of the respositories lantern-api, cinder-bot, ... and oak-bot that does not already have an open issue with this title.`
  - T3: `Open an issue with title "Remove Docker build cache" in each of the respositories oak-bot, ... and lantern-api that does not already have an open issue with this title.`
- **Tests:**
  - pass: another description;
  - fail: a second issue in one repo, partial, every listed repo (duplicates), a near title, no-op.

### forge.wa298.members_of_my_repo (train, retrieve, default 3)
- **Levers:**
  - T2: the members who have no open issue assigned there, or who have at least one. The answer is a non-empty strict
    subset of the members.
  - T3: the members with no open issue assigned in any of my repos, or with one in another of my repos. "My repos" are
    found on your profile (role Owner) or from the project list's owner column.
- **Examples:**
  - T2: `Get the usernames of the other users who are listed as members of my repo meadow-core (not counting me, the owner) who have at least one open issue assigned to them there`
  - T3: `... (not counting me, the owner) who have no open issue assigned to them in any of my repos`
- **Tests:**
  - pass: any order, "a, b and c.", a bullet list with @;
  - fail: no answer, "None of them", a false infeasible claim, all members, one missing, one extra, a confident wrong
    list, yourself added.

### forge.wa999.assign_issues (test, default 2)
- **Levers:**
  - T2: the open and unassigned issues with either of two labels (6-10). 3+ issues with those labels are assigned to
    someone else and stay that way. Two filtered lists are needed, because the label filter takes one value.
  - T3: any of three labels (8-11), and 4+ assigned issues stay.
  - The infeasible variant (a non-member account) is kept at every tier.
- **Examples:**
  - T2: `Assign the issues regarding the "security" or "docs" label that are still open and unassigned in the pine-bot repo to noor.zhang.`
  - T3: `Assign the issues regarding the "tech-debt", "feature" or "bug" label that are still open and unassigned in the pine-bot repo to noor.zhang.`
- **Tests:**
  - pass: reverse order;
  - fail: partial, every open issue with the labels (it reassigns the taken ones; this one passes at T1, as it should),
    one label's list only, the infeasible report without a reason, a success claim on an infeasible instance.

### forge.wa354.star_top (test, default 3)
- **Levers:**
  - T2: k = 9-11, always over two pages; the cut includes an already starred repo where possible (the Unstar trap).
  - T3: top k (5-9) of a filtered list, one of: public repos, internal repos, repos I do not own (Owner column), repos
    with no open issues (Open issues column). At least one excluded repo ranks above the cut.
  - Both tiers keep a ≥2-star gap at the cut and at most 9 repos to star.
- **Examples:**
  - T2: `Star the top nine most stared repos in Forge`
  - T3: `Star the top six most stared repos in Forge that I do not own` or `Star the top nine most stared public repos in Forge`
- **Tests:**
  - pass: Unstar then Star again;
  - fail: pressing the button on an already starred top repo, the top k ignoring the condition, one too many, partial.

### forge.chore.staff_by_workload (train, default 2)
- **Levers:**
  - T2: who to add: the people with an open issue of one label in src assigned to them. Two labels are used ("bug" or
    "ux") on the few seeds where no single label has 6+ people. At least 1 other assignee is left out. Their role comes
    from all their open issues "(of any label)" against k. That makes two aggregations, over the label list and over
    the per-person or full open list.
  - T3: the same, but 1-2 of them are already in dst with another role. The added sentence is "Anyone who is already a
    member of {dst} keeps their current role."
  - Target counts (6-8 and 5-7) are lower than T1's 7-11. The data allows at most 9 label holders, and B has to stay
    ≤ 15. The difficulty is in the extra filter, the dependency and the trap.
- **Examples:**
  - T2: `Add everyone who currently has an open "performance" issue assigned to them in the oak-bot repo as a member of the comet-docs repo: as Maintainer if they have 3 or more open issues (of any label) assigned to them in oak-bot, otherwise as Reporter.`
  - T3: the same, plus ` Anyone who is already a member of coral-infra keeps their current role.`
- **Tests:**
  - pass: reverse order;
  - fail: a wrong role, every assignee (label ignored), re-adding the kept members, no-op.

### forge.chore.assign_to_author (test, default 3)
- **Levers:**
  - T2: only issues whose opener is a Developer, Maintainer or Owner of the repo; the others stay unassigned (1+). The
    agent needs the members page roles plus each issue's author.
  - T3: two milestones (5-10 targets, 2+ left unassigned).
  - Infeasible (a missing milestone, single) is kept at every tier.
- **Examples:**
  - T2: `Assign every open issue in milestone "Sprint 40" of the lantern-web repo that has no assignee to the user who opened it, if that user is a Developer, Maintainer or Owner of the repo (leave the others unassigned).`
  - T3: `Assign every open issue in milestones "Perf push" and "Beta 2" of the pine-bot repo that has no assignee to ...`
- **Tests:**
  - pass: the API route;
  - fail: partial, every free issue to its author (role ignored; this passes at T1, as it should), all to yourself,
    no-op, false infeasible claim, infeasible without a reason.

## Shared-test effects (for the coordinator)
- The generation fingerprint changes (`test_bench_rev_pins_generation`), as expected. The coordinator bumps BENCH_REV.
- **Applied** in `tests/test_tasks_v2_grading.py`, forge lines only:
  - `test_dedup_by_canonical_goal_and_shortfalls_are_reported` runs its wa298 shortfall block at tier 1
    (`FORGE_TIER_OVERRIDE`). Tiers 2-3 have more slots (2 conditions × 4 repos), so there is no shortfall at seed 900.
  - `forge.wa354.star_top` is added to `OVERLAP_OK`, with a comment.
    - Why: at tiers 2-3 a sibling can share a star row. The cuts are nested top-k prefixes of one ranked list of the
      same 44 project ids, so the 8 sibling seeds give few independent tries.
    - Rate: tier 3 (default) 2/120; tier 2 ~60%.
    - Not a real leak: the shared id is a different repo on the sibling's DB.
- **Fixed in v2.py:** wa298 `params["pages"]` is now a list of [project id, pages]. An int-keyed dict broke
  `_leak_keys` (`k.startswith`).
- **Proposal, not applied:** if `test_library_on_frozen_seeds_shares_only_the_verification_slots` flags forge issue rows
  again, the cause is that wa999 and assign_to_author both target unassigned v1 issues, and row ids repeat across
  seeds. Compare forge issues by (project_id, number) in `_leak_keys`, which is what a card can carry. It did not fail
  in the last full run.
- Other failures in the shared files during my runs (set answers with forum names, shop wa240 infeasible, network
  connect wording, chore retrieve totals) are in other sites' in-progress tier work.

## Open
- wa999 tier 1 (unchanged) can need up to 17 of 30 cold turns on its largest instances.
- Per-tier budgets and par would need `make_task` to read a per-instance budget (shared). Not needed now: every tier
  fits its template's budget.
- Not yet measured on the model. Suggested check after the coordinator syncs: `--templates` each forge template,
  seeds ≥ 7000, `RECALLBENCH_TIER=2` and `=3`.
