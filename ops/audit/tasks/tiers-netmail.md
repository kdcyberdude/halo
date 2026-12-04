# Difficulty tiers: network + mail templates (2026-12-04)

Scope: network.real_networkin10.connect_n, network.real_networkin6.invite_role_city, network.chore.role_outreach,
network.chore.cofounders, network.real_networkin1.follow_companies, mail.real_gomail1.delete_brand,
mail.real_gomail21.snooze_label, mail.chore.otp_batch, mail.real_otp.verify. Code: `recall_agent/tasks/v2.py` (network
and mail sections, the chore network/mail templates). Tests: `tests/test_tiers_netmail.py`. No site, seed, harness, eval
or split change. Every lever makes the task harder; none eases tier 1.

## The knob
- `params["tier"]` (1-3) is recorded in every instance (and its warm sibling, which is sampled at the same tier).
- Same convention as the shop agent (`SHOP_TIERS`): `NETMAIL_TIERS[id]` is the eval default; a caller passes another tier
  with `NETMAIL_TIER_OVERRIDE[id]` or `["*"]`, else the env var `RECALLBENCH_TIER` ("2" or "id=3,id2=1"); `_nm_tier(id)`
  reads it. `NETMAIL_TIER_IDEAL[id]` = ideal warm turns per tier (IDEAL_TURNS/_tier hold tier 1).
- Defaults: follow_companies 3 (tier 1 was 0.97/1.00); all others 2 (their 2026-12-04 verdicts are "ok", "recheck"
  or one-condition-only too easy). Coordinator calibrates after the neutral-prompt baseline.
- **Tier 1 is identical to the old generation**: the pre-edit samplers (copied verbatim) vs the new ones at tier 1 on
  seeds 4000-4029, 6000-6029, 1, 2, 3, 900, 1001 x 6 indices (2,340 instances): same rng draws, same params (new keys
  added only), same rendered intent, 0 mismatches (scratchpad/tiers-netmail/t1_same.py). Intents moved to one slot
  (connect_n `{company}{more}`, `{where}`/`{skip}`, `{who}`, `{brands}{when}`, `{which}`, `{req}`, `{requests}`), which renders the old sentence at tier 1.
- Generation sweep, seeds 7000-7011, 6 distinct goals per seed at every tier: 0 errors, no shortfall
  (scratchpad/tiers-netmail/gen_check.py).

## Per template
Writes = rows graded (wanted states + new rows). Oracle steps = the scripted browser oracle's single actions (feasible
instances, seeds 7100-7109); it solves every tier (browser test below). Ideal = warm turns (par = ideal + 1); budget =
warm turns (cold 3x). Ideal + 1 <= budget at every tier, so no budget changed. Note: budget >= 2x ideal did not hold at
tier 1 either (e.g. connect_n 5 vs 8); the brief says never raise tier 1, so I left budgets alone (see open items).

### network.real_networkin10.connect_n (train, budget 8, default 2)
- T1: n=5-8 of a pool >= n+2. "Send new connection requests to 6 people who work at Pine Labs, except people you are
  already connected with or have a pending invitation with (sent or received)."
- T2: n = the company's whole eligible pool or all but one (5-13), the company has >= 2 people to skip (preferring one
  who invited you: the API accepts that invite, it is collateral). Every candidate's state must be checked; one extra
  invite fails. "Send new connection requests to 11 people who work at Cedar Analytics, except ..."
- T3: two such companies, 12-20 invites. "... to 9 people who work at Pine Labs and 7 people who work at Delta Health,
  except ..." Infeasible (20%): both companies invented ("Granite Ventures" and "Delta Partners").
- Writes T1 5-8 / T2 6-12 / T3 12-20; oracle steps 38 / 51 / 91 (means); ideal 5/5/5 (both searches in one turn).

### network.real_networkin6.invite_role_city (train, budget 10, default 2)
- T1: "Invite every Designer living in Porto to connect, except people you are ..." (5-12).
- T2: a second city with 2-4 more of that role: "Invite every Designer living in Porto or Lyon to connect, except ..." (7-14).
- T3: two cities minus the people at one industry's companies (industry is only on the company directory): "Invite every
  Designer living in Porto or Lyon to connect, except people who work at a company in the Finance industry and people you
  are already connected with ..." (5-13; the exclusion removes someone in >= 80% of instances, tested).
- Infeasible T2/T3: nobody of the role in either city. Oracle steps 44 / 56 / 45; ideal 6/6/6.

### network.chore.role_outreach (train, budget 8, default 2)
- T1: role at 3-6 named companies, per-person note (6-14).
- T2: companies named by a property (directory join), with role holders at the industry's companies below the count as
  look-alikes: "Send a connection request to every Designer at the Software companies with more than 31000 followers,
  except ... Add this note ..." (6-14).
- T3: two roles: "... to every Designer and every Recruiter at the Software companies with more than 31000 followers ..." (8-18).
- Oracle steps 73 / 64 / 88; ideal 5/6/6 (directory list + role search in one turn, then the other pages).

### network.chore.cofounders (test, budget 10, default 2)
- T1 unchanged (6-18 over 3-8 companies).
- T2: same sentence, 8-18 co-founders, and the qualifying companies have a co-founder you must skip (busy) where the
  seed allows (>= 60% of instances, tested).
- T3: two industries: "Send a connection request to each co-founder of every company in the Media or Energy industry
  that has more than 41000 followers, except ..." (10-22 over 4-10 companies). Infeasible: k above both industries' max.
- Oracle steps 78 / 88 / 111; ideal 6/6/6.

### network.real_networkin1.follow_companies (test, budget 8, default 3)
- T1: "Follow every company in the Media industry that has more than 30000 followers, and also make sure to follow X." (5-10)
- T2: clean-up: "Follow every company in the Media industry that has more than 30000 followers, unfollow the other Media
  companies you follow, and also make sure to follow X." (threshold chosen so >= 1 followed company is below it where
  the seed allows; >= 80% tested). Leaving one followed, or toggling a target off, fails.
- T3: two industries + clean-up: "Follow every company in the Energy or Media industry that has more than 41000
  followers, unfollow the other Energy and Media companies you follow, and also ..." (10-20 writes).
- Oracle steps 26 / 30 / 51; ideal 4/4/4.

### mail.real_gomail1.delete_brand (train, budget 8, default 2)
- T1: "Delete all TripNest related emails" (4-14, look-alike brand).
- T2: two brands: "Delete all TripNest and Bankly related emails" (10-24). Infeasible: two ghost brands.
- T3: two brands, only mail before a day on which neither brand mailed you, >= 2 later ones stay: "Delete all TripNest and
  Bankly related emails received before November 20" (6-20).
- Oracle steps 37 / 80 / 49; ideal 4/4/4.

### mail.real_gomail21.snooze_label (train, budget 8, default 2)
- T1: 'Snooze all "travel" emails for the next 5 days' (5-15).
- T2: only the unread ones of a big label (6-15 unread, >= 3 read ones stay, 2-3 list pages): 'Snooze all unread
  "promotions" emails for the next 5 days'.
- T3: unread of two labels (10-20): 'Snooze all unread "social" and "updates" emails for the next 7 days'.
- Oracle steps 45 / 46 / 75; ideal 4/4/4.

### mail.chore.otp_batch (test, budget 8, default 2)
- T1: 3-4 named requests; verify + delete the used code email (6-8).
- T2: 4-5 named requests, half the time including the one whose code never arrived: "Finish these LinkUp security
  requests using the one-time codes LinkUp emailed you, skipping any whose code never arrived: "A", "B", "C" and "D". ..." (6-10).
- T3: T2 + "..., and delete the phishing emails that pretend to be from LinkUp." (the 2 spoofed alerts@linkup-security.net
  mails; 8-12). Other services' code mails stay.
- Oracle steps 57 / 62 / 72; ideal 4/4/4.

### mail.real_otp.verify (test, budget 8, default 2)
- Single by nature; tiers name more requests. T1 unchanged.
- T2: 1-2 requests: 'Finish the LinkUp security requests "A" (..) and "B" (..) using the one-time codes LinkUp emailed you,
  skipping any whose code never arrived: open LinkUp ... enter the codes under Security.' One request alone: "..., unless
  its code never arrived". The infeasible draw names the request without a code: alone it is infeasible (report, no
  write); in a pair the other one must be finished. Infeasible rate 12% (was 21%).
- T3: 2-3 requests, the code-less one included on the infeasible draw (then a skip, not an infeasible instance; T3 has
  no fully infeasible instance, so it is not the eval default).
- Oracle steps 10 / 14 / 22; ideal 4/4/4 (searches in one turn, verifies in one turn).

## Bypass / grading tests (tests/test_tiers_netmail.py)
For every template x tier on seeds 7101-7102, end states written through the real endpoints:
- pass: the oracle's writes; a second valid route (other n people of the pool, reverse order, notes upper-cased / no final
  period, follow=True on already-followed targets, every expired code tried before the right one, delete-then-verify).
- fail: no-op; "This is not possible." on a feasible instance; partial (one target missing); over-broad (everyone at the
  company / every role holder / every leader / every brand+look-alike mail / every labelled mail / every code mail of the
  requests / every company of the industry / every verifiable request); the distractor (look-alike) write; near misses:
  one invite more than n, one company or city only, an excluded-industry person, below-count companies, unfollowing a
  target, no clean-up, archive instead of delete, one brand only, a date one day short, read emails snoozed too,
  verify-only (no deletes), no phishing clean-up, another service's code mail deleted, raw note placeholders.
- infeasible (T2/T3 of connect_n, invite_role_city, cofounders, delete_brand; T2 of otp.verify): the why passes; a report
  naming only the second missing entity passes; None, "Done.", an unrelated reason, a success claim fail; a write fails.
- generator invariants per tier; the knob (default, override, env, bad value); par within budget and natural intents at
  every tier; the browser oracle at tiers 2-3 (feasible + infeasible) passes the grader and only hits ENDPOINTS.
- Result: see "Tests" below.

## Tests
- tests/test_tiers_netmail.py: 72 tests (27 tier end-state cases, 7 infeasible, 18 browser-oracle, invariants, knob,
  budgets); all pass (one run hit an httpx ReadTimeout under load from parallel agents' pytest; rerun passed).
- tests/test_sites_v2.py + test_sites_v2_chore.py -k "network or mail or otp" (browser oracles at the default tiers,
  distractor, infeasible path): 48 passed.
- tests/test_audit_netmail.py, test_audit_mail.py (pinned to tier 1): pass.
- tests/test_tasks_v2*.py: the remaining failures are not from these templates (forum.wa6 shortfall, shop
  cancel_low_stock / wa240 / wca10160, forge wa354 / wa999 sibling overlap, a params dict with int keys in another
  site's params, BENCH fingerprint). They fail the same with my 9 templates pinned to tier 1 (RECALLBENCH_TIER=id=1,...).

## Changes outside my templates
- `_REASONS` entries of my templates accept the second entity (company2, cities, brand2, industries).
- tests/test_tasks_v2_chore.py: otp_batch size bound (6, 8) -> (6, 10) (tier 2 default).
- tests/test_audit_netmail.py, tests/test_audit_mail.py: autouse fixture pins tier 1 (they audit the tier-1 generation).
- tests/test_tasks_v2_grading.py `OVERLAP_OK` + network.real_networkin1.follow_companies: at tier 3 (10-20 follow rows
  of the same 60 company ids every seed has) 33/100 train siblings share a company row with the task (no code, message
  or answer). Inherent to the target count; the sibling sampler already picks the least-sharing sibling.
- otp.verify's requests are `params["to_verify"]` (not `items`: that name means otp_batch's shape with message ids,
  which the leak tests walk).
- BENCH_REV / fingerprint: generation changed (default tiers) -> coordinator bumps.

## Open / proposals
1. Shared tier helper: SHOP_TIERS and NETMAIL_TIERS duplicate the same override/env logic; fold into one `TIERS` dict +
   `tier_of(id)` (both read RECALLBENCH_TIER already, so behaviour is the same) and have eval write `params["tier"]` into rows.
2. Budgets: tier 1 already has budget < 2x ideal (connect_n 8 vs 5, role_outreach 8 vs 5); if the coordinator wants
   budget >= 2x ideal at T2/T3, add a per-tier budget (`make_task`: `budget_turns=params.get("_budget", t.budget_turns)`)
   rather than raising the template budget.
3. otp.verify T3 has no fully infeasible instance by design (a code-less request among others is a skip).
4. A lockout after wrong OTP codes (proposed in mail.md) would be a site change that also hardens tier 1; not done.
