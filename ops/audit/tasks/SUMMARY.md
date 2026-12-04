# Audit summary: 40 chore types (2026-12-04)

Sources: shop.md, shop2.md, shop3.md, forum.md, forum2.md, forum3.md, forge.md, forge2.md, netmail.md, mail.md, INTEGRATE.md. Base Inkling 2 Mini, temperature 1.0, current (hinted) prompt. "(fix)" = number after a fix; "(proj)" = the report's projection, not measured. Too easy = >=85% in both conditions. Cold = no recordings; warm = with recordings (warm budget is currently 1/3 of cold; see design item 8).

## 1. Table

| template id | split | success cold | success warm | tool calls c / w | faults found and fixed | verdict |
|---|---|---|---|---|---|---|
| forge.chore.staff_by_workload | train | 0.35 | 1.00 | 38.2 / 22.3 | none | ok (warm too easy) |
| forge.wa293.invite_collaborators | train | 0.77 | 1.00 | 26.4 / 14.5 | none | ok (warm too easy) |
| forge.wa298.members_of_my_repo | train | 1.00 (fix) | 0.94 (fix) | 6.4 / 5.0 | shared owner-mention grader false fails (8/58): fixed | too easy |
| forge.wa328.open_issue | train | 0.13 | 0.94 | 32.7 / 14.9 | none (typo "respositories" open) | too hard cold |
| forge.wa330.follow | train | 0.90 | 1.00 | 27.5 / 17.2 | none | too easy |
| forge.wa351.add_members | train | 0.54 | 1.00 | 28.1 / 11.5 | none | ok |
| forge.chore.assign_to_author | test | 1.00 | 1.00 | 28.9 / 16.8 | none | too easy |
| forge.wa354.star_top | test | 1.00 | 1.00 | 18.5 / 12.1 | none | too easy |
| forge.wa999.assign_issues | test | 0.62 | 0.88 | 27.8 / 15.8 | none | ok |
| forum.wa1510.dislike_user_forum | train | 0.97 | 0.97 | 25.7 / 14.0 | none | too easy |
| forum.wa19.post_in_forums | train | 0.29 | 1.00 | 28.2 / 11.0 | none | ok (cold step-bound) |
| forum.wa22.upvote_newest | train | 0.90 | 0.97 | 21.1 / 12.3 | none | too easy |
| forum.wa24.downvote_top_k | train | 0.77 | 0.71 | 19.3 / 10.1 | wording "top {k} post" (14/62): fixed; (proj) ~0.95 | recheck |
| forum.wa25.like_user_forum | train | 1.00 | 1.00 | 23.2 / 13.7 | none | too easy |
| forum.wa6.bio | train | 1.00 | 1.00 | 6.4 / 4.0 | none | too easy (by design) |
| forum.wca30120.top_in_both | train | 1.00 | 0.93 | 9.5 / 8.1 | none | too easy |
| forum.wca30190.upvote_above_avg | train | 0.83 | 1.00 | 23.8 / 13.0 | none | ok |
| forum.wa27.edit_add_line | test | 0.68 | 0.94 | 36.8 / 21.9 | site: post body collapsed newlines (8/10 cold fails): fixed; (proj) cold ~0.85 | recheck |
| forum.wa4.subscribe_from_post | test | 1.00 | 1.00 | 8.6 / 8.9 | none | too easy |
| mail.real_gomail1.delete_brand | train | 0.77 | 0.81 | 30.1 / 15.7 | none | ok |
| mail.real_gomail21.snooze_label | train | 0.50 | 1.00 | 29.6 / 13.5 | none | ok (warm too easy) |
| mail.chore.otp_batch | test | 0.69 | 0.08 | 30.4 / 12.4 | site: verify notice gave false check failures on replays: fixed | recheck; warm budget 8 |
| mail.real_otp.verify | test | 1.00 | 0.42 | 11.9 / 10.5 | none | ok |
| network.real_networkin10.connect_n | train | 0.43 (fix) | 0.37 | 40.0 / 20.0 | infeasible reason terms: fixed | ok |
| network.real_networkin6.invite_role_city | train | 0.51 | 0.67 | 45.0 / 24.4 | none | ok |
| network.chore.role_outreach | train | 0.12 | 0.96 | 48.6 / 28.9 | none | too hard cold, warm too easy |
| network.real_networkin1.follow_companies | test | 0.97 | 1.00 | 22.9 / 11.9 | none | too easy |
| network.chore.cofounders | test | 0.29 (fix) | 0.81 (fix) | 45.8 / 25.5 | infeasible grading: 2 local + 4 shared fixes | ok (cold hard) |
| shop.chore.cancel_low_stock | train | 0.00 | 0.39 | 91.4 / 21.5 | none | too hard cold |
| shop.wa257.cancel_orders | train | 0.94 | 0.97 | 26.9 / 11.3 | none | too easy |
| shop.wa280.notify | train | 0.35 | 0.45 | 30.7 / 18.8 | wording "most recent" (32/37 fails): fixed; (proj) 0.8-0.9 | recheck queued |
| shop.wa284.tracking | train | 0.39 | 1.00 | 27.6 / 8.9 | none | ok (warm too easy) |
| shop.wa287.out_of_stock | train | 0.81 | 0.71 | 31.8 / 16.2 | none | ok |
| shop.wa368.sku_units_left | train | 1.00 (fix) | 0.94 (fix) | 7.9 / 7.0 | shared set grader false fails: fixed | too easy |
| shop.wa742.adjust_price | train | 0.90 | 0.87 | 25.9 / 12.8 | half-cent rounding (~10% of instances): fixed | too easy (borderline) |
| shop.wca10160.total_completed | train | 1.00 | 1.00 | 8.9 / 9.1 | none | too easy |
| shop.chore.process_returns | test | 0.61 | 0.92 | 37.6 / 19.8 | none | ok |
| shop.wa240.order_address | test | 0.87 (fix) | 1.00 (fix) | 28.0 / 10.0 | infeasible phrasing: fixed | too easy |
| shop.wa246.delete_reviews | test | 0.88 (fix) | 0.95 | 21.8 / 16.9 | reviewer phrasing + shared write-claim: fixed | too easy |
| shop.wa288.count_reviews_term | test | 1.00 | 0.97 (fix) | 6.5 / 4.6 | shared number parsing: fixed | too easy |

Harness: a stale browser-recall copy on the box broke some warm runs; fixed, and runs/gpubox/sync.sh now syncs both repos.

## 2. Counts
- Too easy: 18. Too hard (one condition): 4 (cancel_low_stock, wa328, role_outreach, otp_batch warm). Ok: 18 (3 need a post-fix recheck).
- Found and fixed: 11 grader, 2 task-text, 2 site, 1 harness = 16. No false passes found. BENCH_REV now 2026-12-04.8.
- All other failures: model (mostly running out of steps doing one browser action per step; warm infeasible runs that never call done).

## 3. Proposed harder variants
Full list with designs in the per-site reports (sections "Difficulty"). Main ones: forum "since {date}" filters and larger k; forge role/label filters, pre-starred traps; shop category/date/customer filters and exclusions; network property-based targets and clean-up tasks; mail archived/filtered targets and OTP lockout. Decide after the neutral-prompt baseline in the pi harness.

## 4. Open design items
1. Structured `done` (status + typed answer), WebArena-Verified style, to replace free-text parsing.
2. Equal step budgets for cold and warm (owner rejects an artificial split).
3. Harness: short text excerpt in digests of small pages; show "step k of N"; stale refs from an earlier snapshot resolving against the current page (3 collateral fails).
4. Remaining grader edge cases (bracketed first name in lists; trailing "Done."; city-only reason in invite_role_city).
5. Update runs/recallbench_v2_freeze.json at freeze time.
