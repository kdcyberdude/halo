# forge slice-2 handoff (from the forge slice-1 auditor, partial notes)

Slice 2: forge.wa351.add_members (train), forge.chore.assign_to_author (test), forge.wa354.star_top (test), forge.wa999.assign_issues (test).

## Traces gathered so far
- Train rows (all bench_rev 2026-12-04.2, seeds 4000-4029, 1 per template per condition) filtered to forge:
  /private/tmp/claude-501/s/381429368473/scratchpad/forge/train_rows.jsonl (copy it; do not edit).
  Helpers in the same dir: summ.py (per template/condition table: `python3 summ.py train_rows.jsonl`),
  show.py (compact trajectory: `python3 show.py FILE TEMPLATE COND IDX [WIDTH] [True|False]`).
- forge.wa351.add_members: cold 16/30 (53%), tc 27.5, 178k tok; warm 30/30 (100%), tc 11.4, 18k tok.
  All 14 cold failures are end=turn_limit (24 turns) with 1-3 members missing and no collateral; no wrong_done.
  Earlier audit (ops/audit/failures-dev4.md "Forge failures") attributes these to the model: one UI action per turn,
  needless /users existence checks per username, role select resets to Guest after each invite redirect.
- Test templates (assign_to_author, wa354, wa999): no traces existed at 21:35 IST; base_test_s6000.. were just starting.

## Generator sweep (seeds 4000-4399, make_task i=0..4; script scratchpad/forge/sweep.py)
- No exceptions for any of the 4 templates.
- Distinct canonical goals per seed at n=5 are often short: wa354.star_top has 2-4 distinct goals at ~370/400 seeds
  (only a few k values have a >=2-star gap); chore.assign_to_author 2-4 at ~190/400; wa999 4 at 13/400. Irrelevant at
  n_per_template=1 but limits n>1 runs.

## Code observations (not yet verified on traces)
- wa354: `dis = next(p for p in ps[k:] if p["id"] not in mine)` would raise StopIteration, which generate() does not
  catch (it catches IndexError/RuntimeError). Theoretical: 44 projects, 6 starred.
- wa999 infeasible: account is a non-member; the site's assign endpoint rejects non-members. An agent could add the
  user as a member first and then assign (collateral -> fail). Arguably fine (GitLab-like), worth a sentence in notes.
  Check also that `needs` is never empty (all matching issues already assigned to the account -> trivial instance).
- assign_to_author: the author can be user 1 (you); then the target is assigning to yourself. Infeasible milestone is one
  other repos have. Issue author is only on the issue page (#author), not in the list.
- wa351: intent shows the role lowercase ("as developer"); site select options and grader use capitalised ROLES; grader
  checks role exactly. Site member_add is INSERT OR REPLACE (re-inviting an existing member changes the role).
- replay flash/error handling (failures-dev4 F1) looks fixed in harness/replay.py (notices with err).
