# Mail slice audit (2026-12-04)

Templates: `mail.real_gomail1.delete_brand`, `mail.real_gomail21.snooze_label` (train); `mail.chore.otp_batch`,
`mail.real_otp.verify` (test, seeds >= 6000 only). Builds on ops/audit/tasks/mail-handoff.md (netmail agent).

Data: train rows base_s4000..4029 (all bench_rev .2: grader changes since then only touch infeasible reports, re-checked
below). Test rows: practice base_test_s6000..6002 + my runs /alex/halo/runs/audit/mail_t6600..6609 (both conditions,
rev .3). The two `end=error` rows of mail_t6608 warm are excluded: a stale browser-recall build on the box (fixed by the
coordinator at about 22:10). Seed 6608 warm is requeued as mail_t6608b and was not in these numbers. Local copies are in
scratchpad/mail/tr/.

| template | split | n cold/warm | success cold/warm | mean tool calls c/w | mean tokens c/w | failure classes | verdict |
|---|---|---|---|---|---|---|---|
| mail.real_gomail1.delete_brand | train | 31/31 | 0.77 / 0.81 (feasible 22/25, 25/25; infeasible 2/6, 0/6) | 30.1 / 15.7 | 209k / 39k | model (turn_limit on one-by-one deletes; infeasible over-search) | ok (proposal) |
| mail.real_gomail21.snooze_label | train | 30/31 | 0.50 / 1.00 | 29.6 / 13.5 | 216k / 17k | model (turn_limit, browser one at a time) | ok, too easy warm (proposal) |
| mail.chore.otp_batch | test | 13/12 | 0.69 / 0.08 | 30.4 / 12.4 | 247k / 50k | model (turn_limit) + site (replay check false negative) | fixed (site) + needs change (budget) |
| mail.real_otp.verify | test | 13/12 | 1.00 / 0.42 (infeasible 1/1, 0/1) | 11.9 / 10.5 | 61k / 44k | model (turn_limit, warm) | ok, too easy cold (proposal) |

No grader faults found: every failed episode has `collateral=[]` and is a turn_limit, an infeasible_missed or an
honest partial wrong_done. I sampled successes for false passes and found none. Grading is by DB end state, and the
end-state tests below cover the obvious ways a pass could be wrong.

## Fix made (site)
- **recall_agent/sites/network/app.py:279-280** (the `/settings/security/verify` success notice): `Verified: {purpose}` ->
  `Verified: “{purpose}”`. The replay check (`harness/replay.ack_pattern`) treats the capitalised first word of the
  purpose as a variable but the lowercase rest as fixed text. A verify card recorded on the sibling's request
  ("Verified: Add a recovery phone number") therefore reported `check_passed: False` on every successful verify of
  another request. This happened in all 7 such replays (otp_batch 6605 and 6609 warm). The prompt tells the model to
  trust check_passed, so in 6605 it re-checked and ran out of turns with 3/6 done. A quoted title matches any quoted
  text, as mail's “subject” notices already do (the delete replays all passed their check).
- Only the notice text changes. Intents, params and verdicts are the same, but warm cards and warm outcomes change, so a
  bench_rev bump is advisable. **The box needs a re-sync.** This verify endpoint is used only by the two OTP templates.

## Per-template notes

### mail.real_gomail1.delete_brand (train)
- Task text and grader are correct. Targets are every email from the brand's domain (4-14, all in the inbox, none already in
  Trash). The look-alike brand (TripNests for TripNest, Gymboo, Banklyn) shows up in a `q=<brand>` search, and
  deleting it counts as collateral. Archiving is not deleting. Infeasible brands are `_far` from every sender.
- Failures (all model): feasible cold 4000, 4002 and 4004 hit turn_limit (one browser delete per turn; 8-10 of 11-13 done).
  Infeasible warm 4003, 4011, 4012, 4015, 4019 and 4024, plus cold 4003, 4012, 4019 and 4024, are infeasible_missed: the
  model keeps searching variants and paging the inbox (4019 cold searched "nova", "pay", "billing" and others) and never
  calls done.
- Re-graded the two infeasible answers in the traces with the current grader: both pass. Paraphrase sweep (the tests
  have the list): "The mailbox contains no X emails.", "Searched for X: 0 results. Nothing to delete." and
  "There were 0 X emails" fail. These are shared-regex false negatives (see the proposals below) and none came up in a trace.
- Difficulty: 0.77/0.81. Feasible warm is 25/25 (too easy); the infeasible variant drags the score down. Proposal
  (changes seed data, needs a rev bump): archive 1-3 of the brand's emails (and maybe trash 1, a no-op). The inbox
  search only covers the inbox, so "all" then needs a `folder=archive` search too, which is realistic Gmail behaviour.
  Optionally put the brand name in the body of one friend email ("my TripNest booking"), which is "related" and must be
  deleted. That would also need a task-text decision.

### mail.real_gomail21.snooze_label (train)
- Task text is unambiguous. The grader wants `snoozed_until == today + n` (the page shows "Today is 2026-12-04"). A
  date one day short fails, and re-snoozing to the right date then passes, as does any order. Labels exist only on
  visible-inbox mail, so `/?label=X` lists exactly the targets (<= 20, one page).
- Failures: 15 cold turn_limit and 1 cold wrong_done (4028, an honest "Snoozed 8 of 15"). All model faults.
- Degenerate: about 1% of seeds (4079) fall back to the smallest label ("alerts", 2 emails). This is valid.
- Difficulty: cold 0.50, warm 1.00 in 4.1 turns (too easy warm). Proposal: add a filter the model has to read, such as
  "Snooze all unread "{label}" emails ..." (the list marks unread with ●, and mail's v2 data sets about 40% unread). Or
  "... received before {date} ...". Alternatively raise the targets to 15-30 so the list has two pages, which needs
  seed changes.

### mail.chore.otp_batch (test)
- Task text is clear: verify 3-4 named requests, then delete exactly the emails whose codes were used. Grader (tested):
  any order works (delete-then-verify too). Deleting an expired code email of the same request is collateral. The
  missing-code purpose is never picked. Targets are the newest genuine `security@linkup.com` emails.
- Failures. Cold 6001: the model filled four code forms and then clicked each Verify, but each form is separate and the
  page reloads, so only the first submitted; then turn_limit. Cold 6601, 6607 and 6608 hit turn_limit at 7/8, 5/6 and
  6/8 (deletes one per turn). Warm 6000, 6001, 6002, 6600-6604, 6606 and 6607 hit turn_limit: mostly no replay at all,
  one browser action per turn within the 8-turn warm budget (6000 warm also typed into refs of a page no longer open).
  Warm 6605 hit turn_limit after three verify replays returned the false `check_passed: False` (site/harness, fixed above).
- Leaks (Codex): re-checked on test seeds 6000-6059 plus the tests' seeds. Neither the sibling nor the library recordings
  (both recorded on other seeds) hold a code that is live in the evaluated DB or appears anywhere in its mailbox, and none
  shares a target message id. Verification ids 1-6 coincide by design (the same six purposes every seed). Replaying a
  sibling card with its example code returns "Invalid or expired code" and writes nothing, so a shared slot is not a leak.
  The test is `test_otp_recordings_hold_no_live_code_or_target_message`.
- Difficulty: cold 0.69, warm 0.08, so warm is broken-hard. The warm budget of 8 turns (cold gets 24) is the binding
  constraint, because reading 3-4 code emails dominates and cards don't shorten it. Proposal: `budget` 8 -> 10 in the
  `_v2(...)` call (this changes the prompt's turn limit, so it is a task change and needs a rev bump). First re-measure
  after the notice fix and the coming neutral prompt.

### mail.real_otp.verify (test)
- Task text: "the one-time code LinkUp emailed you". The Security page shows "requested HH:MM", which equals the newest
  genuine code's time. In the infeasible variant (6/60 seeds) both emailed codes predate the request and the live code
  appears in no email (tested over 40 seeds), so it is truly infeasible. Wrong codes write nothing.
- Minor realism note: emails say "expires in 15 minutes" and the codes are from 07:00-11:50 with no visible clock. A strict
  reader could call every code expired, but no trace did. Optional: drop the 15-minute sentence or show a clock.
- Failures. Warm 6000, 6001, 6600, 6604, 6605 and 6606 hit turn_limit (browser reads spread over turns, the Security page
  re-opened). Warm 6607 is infeasible_missed. All model faults. The single cold infeasible (6607) passed with a good
  explanation.
- Infeasible grader paraphrases pass, including "never sent a valid code", "codes are expired" and "never received".
  "...are older than the request and are rejected as expired; no current code was received" fails (shared regex).
- Difficulty: cold 1.00 (too easy), warm 0.42. Proposal: lock a request after 3 wrong codes ("Too many attempts",
  realistic). Then using a phishing look-alike or an expired code becomes costly, and the generator could make a
  phishing email for the target purpose the newest LinkUp-looking mail.

## Proposed shared-code changes (not made)
1. `tasks/v2.py` `_INFEASIBLE_RE` (shared), to remove the false negatives above:
   - `| \bzero\s+(?:[\w-]+\s+){0,2}?(?:posts?|...|results?|matches)\b` -> `| \b(?:zero|0)\s+(?:[\w-]+\s+){0,2}?(?:posts?|...|results?|matches)\b`
   - add `| \bcontain(?:s|ed)?\s+no\b`
   - in `\bno\s+(?:posts?|submissions?|...|[\w-]+-related)\b`, allow a name first: `\bno\s+(?:[\w'’-]+\s+){0,2}?(?:posts?|...)\b`
     (accepts "No Cartwheel emails."). The reason and condition checks still apply per sentence, and infeasible
     grading still requires no write.
2. Stale comments in `eval.py` (`LIBRARY_SEED_OFFSET ... seeds in use are < 2000`) and `generate.py`: seeds in use are now
   >= 4000. No collision results, since every recording seed is the evaluated seed plus a positive offset.
3. Card checks (`harness/replay.ack_pattern`): a recorded notice that names an entity in Sentence case ("Verified: Add a
   recovery phone number") becomes a fixed-word pattern. Sites can quote titles (done here for verify). A harness-side
   option is to treat the text after a colon as variable.

## Tests
- New: recall_agent/tests/test_audit_mail.py, 37 passed. It covers end states through the real endpoints for all four
  templates, infeasible paraphrases (pass and fail), generator invariants over 15-40 seeds, OTP leak checks and the
  verify notice check.
- `uv run pytest -q tests/test_tasks_v2_grading.py tests/test_tasks_v2.py`: 179 passed, 1 failed:
  `test_bench_rev_pins_generation`. Generation changed through other agents' v2.py edits, and the central bench_rev
  bump is pending. My change does not touch generation.
- Network/security site tests (`test_sites_v2*.py -k "security or verify or otp or network"`): 38 passed.
