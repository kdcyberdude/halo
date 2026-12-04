# Mail templates: handoff from the netmail audit agent (scope moved to network only)

Partial findings so far, 2026-12-04. Nothing in code was changed for mail.

## Data used
- Train traces: base_s4000..base_s4029 on the box (`/alex/halo/runs/practice/*/results.jsonl`). All mail rows there are
  bench_rev "2026-12-04.2" (predate the newest graders). No test-template rows (base_test_s6000..) existed yet at 21:33.
- Local extract (network + mail rows only, 300 rows): /private/tmp/claude-501/s/381429368473/scratchpad/netmail/tr/rows.jsonl (copy: scratchpad/network/tr/rows.jsonl)
  Helper scripts in the same dir: stats.py (per template/condition), calls.py `<task_id> <cold|warm>` (compact trace),
  show.py. Generator scan: ../scripts/gen.py `<seed_lo> <seed_hi>` (run from recall_agent/ with `uv run python`).

## Numbers (30 seeds, n=30 per condition)
| template | cold succ | warm succ | notes |
|---|---|---|---|
| mail.real_gomail1.delete_brand | 0.77 (feasible 21/24, infeasible 2/6) | 0.80 (feasible 24/24, infeasible 0/6) | warm turns 6.0, 37k tok; cold 21.5 turns, 212k tok |
| mail.real_gomail21.snooze_label | 0.50 (all failures turn_limit, 1 wrong_done) | 1.00 (fast 0.97) | warm 4.1 turns, 18k tok: too easy warm |

## Failure classes seen (no grader faults found so far)
- Every failure had collateral=[]; all are turn_limit or infeasible_missed with answer=None (model never called done).
- delete_brand infeasible warm 0/6 (4003, 4011, 4012, 4015, 4019, 4024): model keeps searching variants / paging the
  inbox until the 8-turn warm budget runs out. Model fault; aggravated by the harness giving no "turns left" signal.
- delete_brand infeasible cold 4003, 4012, 4019, 4024: same (24 turns, never done). 4019 cold: searched "nova"
  (hit a person "Felix Novak"), "pay", "billing" etc.
- delete_brand cold feasible failures 4000 (10/11), 4002 (9/10), 4004 (8/13): turn_limit, one-by-one browser deletes.
- snooze_label cold failures: all turn_limit with 5-9 of 9-15 done (browser one email at a time); 4028 cold wrong_done:
  answered "Snoozed 8 of the 15 travel-labeled emails" (honest partial).
- Re-graded every infeasible answer (delete_brand 4011, 4015 cold) with the current infeasible_report_ok: verdicts unchanged (pass).

## Generator scan (seeds 4000-4099)
- delete_brand: 24% infeasible, 0-14 targets, no errors, sibling never shares a target.
- snooze_label: 2-15 targets; seed 4079 has no label with 5-15 inbox emails, so the fallback picks the smallest label
  ("alerts", 2 emails). Valid but degenerate (1%).
- mail.real_otp.verify: 18% infeasible, no errors. mail.chore.otp_batch: 3-4 items (6-8 targets); the sibling shares
  only verification ids (inherent: 6 per seed), never a message id.

## Site notes (mail)
- Search q matches sender_name/email/subject/body with LIKE, so look-alike brands that contain the brand as a substring
  show up in the brand's search (TripNest -> TripNests, Gymbo -> Gymboo, Bankly -> Banklyn); intended distractor, but
  only for those 3 of 8 brands (Parcelo/Parcela, Streamly/Streamlo, Fooddash/Foodash, Ridewise/Ridewize, Readwell/Readwel
  do not substring-match the brand query).
- The sidebar "Inbox (N)" is the unread count, not the total; a model read "48 emails but 128 results" as a search bug.
- GET /m/{id} does not mark read (no collateral from reading). Mark-read toggle would be collateral.
- snooze: grader wants snoozed_until == TODAY + n exactly; page shows "Today is 2026-12-04". /?label=X lists only
  inbox (non-snoozed) mail, so snoozed emails drop out of the list as you go (5-15 targets fit on one 20-row page).
- OTP: a wrong code POST redirects with "Invalid or expired code" and writes nothing, so trying old codes on an
  infeasible verify is safe. Verification "requested" time equals the newest (missing) email's time.

## Not yet done
- Test-template traces (otp.verify, otp_batch), grader paraphrase tests for mail, difficulty proposals.
