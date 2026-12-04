# Forge task audit, slice 1 (staff_by_workload, wa293, wa298, wa328, wa330)

Scope: the five forge templates of slice 1; all five are train templates. Slice 2 (wa351, chore.assign_to_author, wa354,
wa999) is audited separately. My early notes on it are in `forge-handoff.md`.

Data: base Inkling 2 Mini, temperature 1.0, `runs/practice/base_s4000..4030`. I have 31 episodes per template and
condition: seeds 4000-4029 at bench_rev `2026-12-04.2` and seed 4030 at `.3`. Rows filtered to forge are in
`/private/tmp/claude-501/s/381429368473/scratchpad/forge/train_rows2.jsonl`. Trace id = `template:seed:0` + condition.

The `.3` change was grading only (same generation fingerprint). So I re-graded the recorded wa298 answers with the
current grader. The mutate templates are graded on DB state, which the `.3` change does not affect.

## Summary

| template | split | n cold/warm | success cold/warm | mean tool calls c/w | mean tokens c/w | failure classes | verdict |
|---|---|---|---|---|---|---|---|
| forge.chore.staff_by_workload | train | 31/31 | 35% / 100% | 38.2 / 22.3 | 285k / 64k | model 20 (all cold, turn limit) | ok; warm too easy (needs change) |
| forge.wa293.invite_collaborators | train | 31/31 | 77% / 100% | 26.4 / 14.5 | 167k / 27k | model 7 (cold, turn limit) | ok; warm too easy |
| forge.wa298.members_of_my_repo | train | 31/31 | 100% / 94% as recorded; **87% / 81% under the current `.3` grader** | 6.4 / 5.0 | 15k / 13k | model 2 (warm, 5-turn cap); **grader 8** (false fails under `.3`, see below) | needs change: grader fix (shared) + too easy |
| forge.wa328.open_issue | train | 31/31 | 13% / 94% | 32.7 / 14.9 | 225k / 25k | model 29 (27 cold, 2 warm; task text a weak contributor in 2-3) | ok but lopsided; cold broken-hard by model slowness, warm easy |
| forge.wa330.follow | train | 31/31 | 90% / 100% | 27.5 / 17.2 | 132k / 16k | model 3 (cold, turn limit) | too easy (≥85% both) |

- Every recorded failure ends with `turn_limit`. No episode called done with a wrong state, and no collateral was
  recorded in any of the 310 episodes.
- Spot checks of successes found no false passes. The mutate graders compare exact rows (members role, follows, new
  issue title/author/state) and fail on any collateral. All 58 wa298 answers that were graded as passes list exactly the
  expected members.
- Cold turn caps are 3x budget: staff 30, the others 24, wa298 15. Warm caps equal the budget: staff 10, wa298 5, the
  others 8.
- The dominant cold failure is the same as in `failures-dev4.md`: one UI action per turn. 18-29 of 24-30 turns hold a
  single tool call, and type/select/click each take their own turn.
- Second cold failure: needless `/users?q=` checks that each username exists before inviting (wa293).
- An ideal cold run needs about 10-14 turns, so the turn budget is not the fault.

## Per-template notes

### forge.chore.staff_by_workload (train)
- **Task, grader and site: ok.**
  - Text is unambiguous: who to add (open issues assigned in src), where (dst), and the role rule (≥k → hi, else lo).
  - The grader checks each `members(dst, user)` row's role exactly. Any other member change is collateral.
  - The site's assignee filter lists all src members. Every assignee is a src member (checked on 40 seeds).
- **Generator ok** (sweep over seeds 4000-4399, i=0..4: no exceptions):
  - 6-11 people. k ranges 2-7, giving 1-9 "hi" and 2-9 "lo" people.
  - dst never already contains any of them, and you are never one of them.
  - src is a big v1 repo (ids 11-14), with 5-7 pages of open issues, except at ~5/400 seeds where it is a small v0 repo.
  - At 2/400 seeds the `ks` fallback leaves only one "hi" person. That is harmless.
- **Failures:** cold 20/31, all model / turn limit. Seeds 4001-4005, 4007, 4008, 4010, 4012-4016, 4022-4026, 4029,
  4030 (cold).
  - Example 4001 cold: correct per-assignee counts via `?assignee=` filter pages, all roles correct, then 3 turns per
    invite. 5/8 done at T30.
  - Cold success drops with size: 4/5 at 6-7 people, 7/26 at ≥8.
- **Difficulty:** cold 35% is in range. Warm 100% (31/31) is too easy: the per-assignee filter GET and the member POST
  replay make it mechanical.
- **Proposal (generation change, needs a bench_rev bump):** add a filter dimension that warm cards do not answer
  directly. "...who currently has an open **{label}** issue assigned to them in {src}..." (v1 repos have labels). Or
  "...an open issue in milestone {m}...". The agent then has to combine label and assignee (two filters, or one filtered
  list across 2-4 pages) before counting. It reads naturally, and the count/role logic stays unchanged.

### forge.wa293.invite_collaborators (train)
- **Task, grader and site: ok.** "as collaborator(s)" accepts any role (`$any` ROLES), which is the right reading.
  Invitees are always existing non-members (5-8). At 91% of seeds at least one invitee is a look-alike username, such as
  `pablo.gupta6` or `valentina.abbott2`.
- **Failures:** cold 7/31, all model / turn limit.
  - Seeds 4000, 4007, 4008, 4010, 4017, 4024, 4027 (cold).
  - Example 4010: it types each username into `/users` search (type and click each in its own turn, T8-T17) before
    inviting.
- **Difficulty:** 77% / 100%. Warm is too easy.
- **Proposal (site + generation; needs a bump):** make an existing member's re-invite an error, as in GitLab ("X is
  already a member"). Today `member_add` is `INSERT OR REPLACE`, which silently changes the existing member's role.
  Then put 1-2 current members (with their current role) into the invite list. The agent must notice they are already
  collaborators, and a careless re-invite via the replay card fails visibly instead of rewriting their role.
  - Grade: their rows are unchanged; the others are added.
  - This adds judgement to warm without changing the wording.

### forge.wa298.members_of_my_repo (train, retrieve)
- **GRADER FAULT (current `.3` grader; shared code, not fixed by me).** `set_answer_ok`, via `_list_shape_ok`, treats
  the excluded owner (you) as a listed entry whenever the answer names you as the repo's owner. Three forms trigger it:
  - the possessive "`zofia.sousa's` repo kestrel-bot ... are: a, b";
  - a path "`zofia.sousa/kestrel-bot`";
  - "the repo owned by `zofia.sousa`".
  - It happens even when the same sentence also says "(excluding zofia.sousa, the owner)", because the bracket is
    blanked before the check.
  - Re-grading the 58 recorded answers with today's code turns 8 correct passes into fails:
    - cold: 4001, 4009, 4016, 4021;
    - warm: 4005, 4009, 4015, 4026.
  - So under `.3` the template measures 87% / 81% where the true rate is 100% / 94%. That is 14% false fails, all on
    correct answers.
  - The models write this form naturally, because the page header shows `owner / repo` and the owner is the logged-in
    user.
  - Fix proposed below (shared-code list). With it, all 58 recorded answers grade as recorded, and
    `tests/test_tasks_v2_grading.py` still passes (114 passed with the patch applied in memory). Wrong lists (owner
    listed, look-alike, missing or repeated name) still fail.
  - Regression: `tests/test_audit_forge.py::test_members_of_my_repo_owner_mention_is_not_a_listing`. It is marked
    `xfail(strict=True)` until the fix lands; then drop the marker.
- **Other failures:** warm 2/31, model / 5-turn cap.
  - 4008 warm: typed and then clicked the project search in separate turns, so the members page arrived on T5 with no
    turn left for done.
  - 4014 warm: the same pattern.
- **Generator: diversity is limited.**
  - You own exactly the v0 projects with id%3==1, i.e. ids 1, 4, 7, 10 at every seed. So there are only 4 distinct
    instances per seed; n=5 is short at every seed (see the earlier Codex finding).
  - Answers have 3-6 names. Members are v0 users only, so no look-alike usernames appear on the page.
- **Difficulty:** trivially easy: 100% / 94% recorded, about 5 tool calls and 15k tokens.
- **Proposal (text + generation; needs a bump):** "Get the usernames of the members of my repo {repo} who have no open
  issue assigned to them there (not counting me, the owner)."
  - It needs the members page plus the open-issue list or assignee filter (v0 repos have 8-22 issues, 1-3 pages).
  - It is a natural triage question with 1-4 names, so sample only instances with ≥1 name.
  - Optionally add a ~20% infeasible variant with a repo name you do not have, using `_far` names: "you have no repo
    named X".
  - Longer term, let you own some v2 projects too, for more than 4 instances per seed (a site-data change: all
    templates).

### forge.wa328.open_issue (train)
- **Grader and site: ok.**
  - Each new issue must match `{project_id, title, author_id=1, state=open}`. The description is not graded, which is
    fine since only the title is quoted.
  - A duplicate issue in the same repo is collateral, which is correct.
  - Created issues are graded right: done counts equal issues created in every failed trace.
- **Task text, weak (not counted as a fault):**
  - Typo "respositories" in the intent (`tasks/v2.py` wa328 `_v2` call).
  - The "to report the broken link in the install docs" purpose sends models looking for docs/README pages. In 4013
    warm the second lookup was `recall_lookup("view install documentation")`.
  - The "(staging)"/"(prod)" suffixes are sometimes read as an environment: 4028 warm opened `/?q=staging` and members
    pages instead of replaying.
  - Proposed text change (bump): fix the typo, and give the purpose as the body, e.g.
    `Open an issue titled "{title}" (description: "{issue}") in each of the repositories {repos}.` Or keep the WA
    wording and drop the docs idea from ISSUE_IDEAS.
- **Failures:**
  - Cold 27/31, model / turn limit. Seeds 4000-4002, 4004-4016, 4018, 4019, 4021-4027, 4029, 4030 (cold).
    - Typical run: a project search per repo, sometimes a per-repo `?q=` search of existing issues, then 4 single-call
      turns per issue (open the form / type title / type body / click).
    - The form refs are fixed (e9/e10/e12), so 1 turn per issue would fit easily.
    - Cold success is 1/12 at 5 repos and 3/19 at 6-7 repos.
  - Warm 2/31, model: 4013 (docs hunt, never replayed the issue card), 4028 (dithering, never replayed).
- **Difficulty:** cold 13% is broken-hard, but only through model slowness, not the task. Warm 94% is easy. The
  neutral prompt will push cold lower still.
- **Proposal (generation; bump):** add a natural dedup condition that makes warm read before it writes: "...in each of
  the repositories {repos} that does not already have an open issue with this title".
  - Seed 1-2 of the repos with an open issue of that exact title by another user, and one with a closed one, which
    still needs a new issue.
  - Grade: no new issue in the deduped repos.
  - Keep 5-7 repos.

### forge.wa330.follow (train)
- **Task, grader and site: ok.**
  - Text: follow the listed accounts (JSON list as in WA).
  - The grader wants exactly those follow rows; an unfollow is collateral.
  - Each list has 4-8 accounts to follow plus 1 already followed. On that user's page the button reads "Unfollow" and
    toggles, which is a fair trap; no trace fell for it.
  - Distractors are look-alikes (`ada.kim` / `ada.kim2`) and are never in the list or already followed (40-seed test).
  - Replay excerpts no longer flatten list rows (failures-dev4 F2), and no misread occurred in these 62 runs.
- **Failures:** cold 3/31, model / turn limit (open the profile and click follow in separate turns, plus a search per
  user): 4000, 4007, 4025 (cold, each 7/8 done).
- **Difficulty:** too easy at 90% / 100%.
- **Proposal (generation; bump):** 8-12 accounts, 2-3 already followed (the toggle trap), and at least half the targets
  with a look-alike. Optionally name 1-2 targets by display name plus a disambiguator, e.g. "Ada Kim (the one in the
  ember-api repo)". That forces a members-page check, and a display name alone is ambiguous because look-alikes share
  full names.

## Fixes made
- No changes to `tasks/v2.py` or `sites/forge/`.
  - The only correctness bug in my slice is in the shared set grader.
  - Every other change I recommend alters generation or text, which would also break the generation fingerprint test
    until the central bump.
- New `tests/test_audit_forge.py`:
  - generator invariants for the 5 templates over train seeds 4000-4039;
  - wa298 grader accept/reject cases;
  - 6 strict-xfail cases built from the recorded owner-mention answers.
- Result: 7 passed, 6 xfailed; with the proposed patch in memory, 13 passed.
- Required suite (`test_audit_forge.py`, `test_tasks_v2_grading.py`, `test_tasks_v2.py`): 186 passed, 6 xfailed, 1 failed. The failure is `test_bench_rev_pins_generation`: another agent edited `tasks/v2.py` at 21:46 and changed generation. I made no edits to `v2.py`, so the central bench_rev bump has to cover that change.

## Proposed shared-code changes
1. **`tasks/v2.py` `_list_shape_ok` (used by every set answer; `ignore` is only set by forge.wa298).** Read the excluded
   name as a mention when it is written as the repo owner. Changes grading meaning for wa298 only, so bump bench_rev
   (grading only; generation fingerprint unchanged). Verified: recorded answers and `test_tasks_v2_grading.py` 114
   passed.
   ```diff
   +_OWNER_AFTER_RE = re.compile(r"['’]s\b|/")  # "ada.kim's repo", "ada.kim/repo": the excluded name as the owner
   +_OWNER_BEFORE_RE = re.compile(r"\b(?:owned\s+by|owner(?:\s+is)?)\s*$", re.I)
   +
   +
    def _list_shape_ok(text: str, depth: list[int], spans: list[tuple], ignore: set) -> bool:
    ...
   -    for a, _, low in spans:
   +    for a, b, low in spans:
            if low in ignore:
   -            if not depth[a]:
   +            if not depth[a] and not _OWNER_AFTER_RE.match(text, b) and not _OWNER_BEFORE_RE.search(masked[max(0, a - 20):a]):
                    stop = _SENTENCE_END_RE.search(flat, a)
   ```
2. **Text and generation changes for the bump batch** (details above):
   - wa328: typo plus purpose-as-description, and the dedup condition;
   - wa330: more targets and already-followed;
   - wa298: the "no open issue assigned" variant plus the infeasible variant;
   - staff_by_workload: label or milestone filter;
   - wa293: already-member invitees plus a site error on re-invite (`sites/forge/app.py` member_add; also affects wa351
     and staff, slice 2).
3. **Harness/prompt (not mine to change):** no new findings; failures-dev4 F1/F2 are fixed in `harness/replay.py`.

## Re-sync / rerun
- Nothing of mine needs a re-sync for running code. `tests/test_audit_forge.py` is test-only.
- After the shared grader fix lands, re-grading wa298 needs no rerun for mutate templates. wa298 rows written under
  `.3` before the fix undercount by about 14%.
