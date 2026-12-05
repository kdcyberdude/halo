# Tier-3 hardening of the saturated non-forum templates (2026-12-05)

## Why
Base Inkling 2 Mini (pi harness, temperature 1.0, n=2-4 per cell, cold) solved these at about 1.00 at every tier, 1
through 3:
- **Test split:** forge.chore.assign_to_author, forge.wa354.star_top, mail.real_otp.verify,
  network.real_networkin1.follow_companies, shop.wa240.order_address, shop.wa288.count_reviews_term.
- **Train split:** mail.real_gomail21.snooze_label, network.real_networkin6.invite_role_city, shop.chore.cancel_low_stock,
  shop.wca10160.total_completed.

## What changed
- **Only tier 3 changed.** Each template's new T3 branches at the top of its sampler into its own helper, so tier-1 and
  tier-2 rng draws are untouched.
- **Tiers 1 and 2 are byte-identical.** I compared intents, params and sibling params against the pre-edit copy
  (`halo-private/recall_agent`):
  - forge and shop: 6 templates × T1/T2 × seeds 7000-7015 × 3 instances, 576/576 identical. The only new key is
    `more` ("") on wa240.
  - netmail: 336/336 identical. The new keys `busy`, `staff` and `accepts` were left out of the comparison.
- **Unchanged:** the default eval tiers (`*_TIERS`), the split, BENCH_REV, harness/, eval.py, chain.py and datagen/.
- **No `budget_turns` changed.** Only the T3 entries of `FORGE_TIER_IDEAL`, `SHOP_TIER_IDEAL` and `NETMAIL_TIER_IDEAL`
  were raised where T3 needs an extra read round. Par still fits every budget.
- **Infeasible instances** still pass only on done with no DB write (retrieve: `empty_answer_ok`), as before.
- **How "B" is counted:** browser-only turns = batched read rounds + one turn per write + done. The requirement is
  2·B ≤ cold budget (3 × budget_turns).
- **Oracle steps** below are raw scripted actions, feasible instances, seeds 7100-7129.

## Forge

### forge.wa354.star_top (test, budget 8 / cold 24; T3 ideal 5 → 6)
- **Levers:** count only the repos I have not starred yet, among all repos, public repos, internal repos, or repos I do
  not own.
  - Whether I starred a repo shows only on its page (the Star / Unstar button), so every candidate down the ranking
    has to be opened.
  - One or more already-starred repos of the list rank above the cut (39/40 instances). Each pushes the cut down: the
    top k of the list alone is partial, and pressing the button on a starred repo unstars it, which is collateral.
  - For a filtered list, one or more excluded repos rank above the cut.
  - Clear cut: the k-th and (k+1)-th not-yet-starred repos differ by 2+ stars. k is 5-8 (4 on the few seeds that need
    a relaxed rule).
  - The distractor is the (k+1)-th repo.
  - The old T3's "no open issues" view was dropped: its column is on the list page.
- **Example:** `Star the top eight most stared repos in Forge that I do not own and have not starred yet`
- **Steps:** writes 4-8; oracle 29 mean / 34 max steps; B ≤ 3 + 8 + 1 = 12 = cold/2.
- **Tests** (`tests/test_tiers_forge.py::_star_top_t3`, `test_star_top_t3_traps_are_common`):
  - targets recomputed from the seed;
  - Unstar then Star again passes;
  - each of these fails: one press on a starred repo above the cut; the list's top k with the starred ones skipped
    (the cut not pushed down); the top k not-yet-starred of all repos when the list is filtered; one too many
    (distractor); partial; no-op; false infeasible.

### forge.chore.assign_to_author (test, budget 12 / cold 36; T3 ideal 6 → 7)
- **Levers:** the milestones are given by a due date ("a milestone due before April 1, 2027", or "due after")
  instead of by name.
  - The dates are only on the repo's Milestones page.
  - 1-2 of the repo's 2-3 milestones qualify. Another milestone holds 1+ free issue that would otherwise qualify:
    that is the date trap and the distractor.
  - Tier 2's role rule is kept: only openers who are a Developer, Maintainer or Owner (members page). 2+ free issues
    opened by a Guest or Reporter stay unassigned.
  - Targets: 6-11 where the seed allows. Seeds with fewer than 6 such splits also take relaxed ones (4-5 targets, 1
    role-excluded issue), so a seed still yields 6 distinct goals. Overall 4-5 targets in ~32% of feasible instances,
    6-11 in the rest.
  - The cut date lies strictly between two due dates: the 1st or 15th of a month, else the day after the earlier one.
- **Infeasible (20%):** a date on or before the repo's first due date. Nothing is assigned; done with no write passes.
- **Example:** `Assign every open issue in a milestone due before June 1, 2027 of the orbit-core repo that has no assignee to the user who opened it, if that user is a Developer, Maintainer or Owner of the repo (leave the others unassigned).`
- **Steps:** writes 4-11; oracle 53 mean / 75 max steps (the oracle also opens the milestones page); B ≤ 5 + 11 + 1 = 17
  ≤ 18.
- **Tests** (`test_assign_to_author` n=3):
  - the milestone set is recomputed from the due dates and the cut;
  - each of these fails: every milestone (date ignored); every free issue to its author (role ignored); partial;
    all assigned to you; no-op.
  - `test_infeasible_tiers` covers the new infeasible path (browser oracle, outcome grading, a write fails).

## Shop

### shop.wa240.order_address (test, budget 10 / cold 30; T3 ideal 5 → 6)
- **Levers:** two customers' address changes in one request, each with its own old city and new address.
  - For each customer, only the open orders that still ship to the old city count. Every open order has to be opened:
    up to 12 per customer.
  - One or more open orders ship elsewhere, and a closed order in the old city exists where the seed has one.
  - 4-8 orders in all (3 on the few seeds that need it).
  - The intent gained an empty-below-T3 `{more}` slot.
- **Infeasible:** neither customer has an open order that ships to their (closed-order) city.
- **Example:** `Modify the address of every open (pending or processing) order of Kai Martin that still ships to Zurich to 992 Maple Street, Apartment 3A, Osaka, 75321, and of every open order of Jana Abbott that still ships to Madrid to 544 Harbor Road, Apartment 5B, Prague, 29025`
- **Steps:** writes 3-6; oracle 43 mean / 58 max steps; B ≈ 3 + 6 + 1 = 10 ≤ 15.
- **Tests:**
  - `_check` recomputes both groups.
  - `_t3_near_misses`: the two new addresses swapped fails; the first customer skipped fails.
  - The generic checks also fail: every open order of both customers (over-broad); the distractor, which is a closed
    old-city order or an open order elsewhere.

### shop.wa288.count_reviews_term (test, budget 5 / cold 15; T3 ideal 4)
- **Levers:**
  - one category, and 2-3 terms whose reviews overlap (each review counted once);
  - one row condition on top: approved only, rated 2 stars or lower, or rated 4 stars or higher. The rating has no
    filter link.
  - 6-15 reviews count among 30+ search hits. 2+ of the category's hits fail the condition.
  - The answer never equals a term's "N reviews found".
- **Example:** `Get the total number of reviews of our Outdoor products that our store received so far that mention term "cheap", "great" or "sturdy", counting only reviews rated 4 stars or higher`
- **Steps:** oracle 10 mean / 11 max steps (searches; rows read over all pages); B ≈ 1 + 2 + 1 + 1 = 5 ≤ 7.5.
- **Tests:**
  - `_check` recomputes the count with the condition;
  - each of these fails: the answer with the condition ignored (`_broad_answer`); one term only; off-by-one; hedged.

### shop.wca10160.total_completed (train, budget 10 / cold 30; T3 ideal 5 → 6)
- **Levers:** three customers and a window of months, as before, now counting only one category's items.
  - Customer pages show order totals only, so each of the 4-12 window orders has to be opened and its category lines
    summed (qty × price).
  - One or more window orders have no item of the category, and one or more mix it with others, so order totals are
    wrong.
  - The order page shows product names, not categories. Look-alike accessories (e.g. "Hoodie Care Kit") carry another
    category's noun.
- **Example:** `What is the total cost for completed orders that Yara Jansen, Pablo Weber and Nikhil Schmidt purchased from March through July 2026, counting only the Apparel items in those orders?`
- **Steps:** oracle 41 mean / 61 max steps (it adds each line's price qty times while reading the order pages); B ≈ 4
  ≤ 15.
- **Tests:**
  - `_check` recomputes the sum and the without / mixed traps;
  - each of these fails: the window's order totals (category ignored); the category over all completed orders
    (window ignored); +10; hedged.

### shop.chore.cancel_low_stock (train, budget 10 / cold 30; T3 ideal 5 → 6)
- **Levers:** tier 3's date and status levers stay, plus only orders from customers of two of the three groups ("from a
  General or Retailer customer").
  - The group is shown only on the customer list or page. The reports and the order page show neither the group nor
    the customer's group.
  - One or more low-stock orders of the third group stay open; they are the distractor.
- **Instance diversity:** 167 distinct intents over 180 instances (seeds 7000-7059 × 3), the same as before.
  `hits` is memoized, so generation is about as fast as the old T3.
- **Example:** `Cancel every processing order from a General or Retailer customer placed before August 1, 2026 that contains a product with fewer than 33 units left in stock, and add the comment "Canceled: <product name> is low on stock" ... (if an order contains several, name the one with the fewest units left).`
- **Steps:** writes 8-24, the same range as tier 2: a cancel and a comment per order, 4-12 orders. Oracle 90 mean /
  115 max steps.
- **Tests:**
  - `_check` recomputes the target set with the group rule;
  - each of these fails: the third group's orders canceled and commented too; the existing fewest-units near miss.

## Network + mail
(Done by a forked agent; full notes were in its scratch file.)

### mail.real_otp.verify (test, budget 8; T3 ideal 4 → 5)
- **Levers:** the requests are not named.
  - The agent finishes every pending request made before or after a time that is shown only on LinkUp's Security
    page.
  - One named request must stay pending; verifying it is the distractor.
  - The request whose code never arrived is skipped.
  - 1+ request with a valid code lies outside the window.
  - 2-3 verifies. All instances stay feasible, as before.
- **Example:** `Finish the LinkUp security requests made after 09:40 today, except "Turn on two-step verification" (leave that one pending), using the one-time codes LinkUp emailed you and skipping any whose code never arrived: open LinkUp from the top bar and enter the codes under Security.`
- **Steps:** B ≈ 3 + 3 + 1 = 7 of 24.
- **Tests:** these fail: the excluded request verified too; the window ignored. The existing bypasses still apply.

### network.real_networkin1.follow_companies (test, budget 8; T3 ideal 4 → 5)
- **Levers:** a second condition, "more than m people on LinkUp", shown only on each company page.
  - 2+ companies above the follower count fail it.
  - The clean-up unfollows any followed company of the two industries that misses either condition.
  - Writes ≤ 8.
- **Example:** `Follow every company in the Finance or Logistics industry that has more than 42000 followers and more than 5 people on LinkUp, unfollow the other Finance and Logistics companies you follow, and also make sure to follow Jade Studio.`
- **Steps:** B ≤ 12 = cold/2.
- **Tests:** these fail: the head count ignored, plus the existing over-broad, partial, unfollowed-target and
  no-clean-up cases.

### mail.real_gomail21.snooze_label (train, budget 8; T3 ideal 4)
- **Levers:** two groups with different snooze lengths: one label's unread mail for n1 days, and one brand's unread mail
  for n2 days.
  - The brand has a look-alike sender (Bankly / Banklyn) whose mail stays.
  - Read mail stays.
  - 8-20 emails.
- **Example:** `Snooze all unread "finance" emails for the next 2 days and all unread Ridewise emails for the next 14 days`
- **Tests:** these fail: label only, brand only, one length for both, lengths swapped, read mail too, the twin brand,
  every name-search hit.

### network.real_networkin6.invite_role_city (train, budget 10; T3 ideal 6 → 7)
- **Levers:** role, two cities and the excluded industry stay. Anyone in the set who already invited you must have
  their invitation **accepted** (My Network) instead of getting a new invite.
  - A person page shows "Invitation pending" in both directions, so the agent has to check the invitations list.
  - 4-12 invites plus 1-3 accepts.
- **New endpoint:** `network POST /network/invitations/{id}/accept` was added to this template's `ENDPOINTS`, plus a new
  `TIER3_ONLY_ENDPOINTS`. `tests/test_sites_v2.py` (the default-tier oracle check) now subtracts the tier-3-only
  endpoints below tier 3.
- **Example:** `Invite every Account Executive living in Seattle or Zurich to connect, except people who work at a company in the Media industry and people you are already connected with or have already invited; if one of them has already invited you, accept their invitation instead.`
- **Tests:** these fail: invites only, invite instead of accept, ignore instead of accept, accept every invitation,
  partial accepts.

## Test results
- `tests/test_tiers_forge.py` and `tests/test_tiers_shop.py`: 226 passed (browser oracle runs included).
- `tests/test_tiers_netmail.py`: 72 passed (forked agent).
- An extra browser oracle run on seeds 7200-7205 for each of the 6 forge/shop T3 templates: 36/36 graded success.
- `tests/test_sites_v2.py` and `test_sites_v2_chore.py` filtered to these templates: 30 passed. The forge and shop
  audit tests (pinned to tier 1): 290 passed.
- `tests/test_tasks_v2*.py`: 195 passed, 1 skipped, 5 failed in the full run. Status of the 5:
  - `test_bench_rev_pins_generation`: expected; the coordinator bumps BENCH_REV.
  - `test_chore_instances_vary_and_sizes`: fixed. The assign_to_author size bound is now (4, 11), and generation no
    longer falls short on seeds 1, 2, 3, 7, 11 or 987654.
  - `test_v2_generation_fresh_versioned_and_v0_v1_untouched` (77 vs 78, an assign_to_author shortfall on seed 987654):
    fixed by the "due after" splits; passes now.
  - `test_connect_wording_and_distractor`: the forked agent moved invite_role_city's busy clause into a `{busy}` slot,
    so the check broke. It now checks the rendered tier-1 clause; passes.
  - `test_library_on_frozen_seeds_shares_only_the_verification_slots`: **still fails**, see Open 5.

## Open / for the coordinator
1. **BENCH_REV bump needed.** The T3 generation changed for 10 templates. wa240 gained the `{more}` slot, which is
   empty below T3. `test_bench_rev_pins_generation` fails until the bump.
2. **Default tiers not changed.** These are at tier 2 by default: cancel_low_stock, otp.verify, snooze_label and
   invite_role_city. Since they were saturated at every tier, setting their default to 3 is the coordinator's
   calibration call.
3. **Budgets.** Some largest cases do not meet 2·B ≤ cold budget:
   - cancel_low_stock: up to 24 writes, the same as tier 2;
   - snooze_label: up to 20 writes;
   - invite_role_city: up to 15 writes.
   These were already over before this change. Fixing them needs a per-tier budget in the shared `make_task`
   (`budget_turns=params.get("_budget", t.budget_turns)`); I did not raise `budget_turns`, because that would also
   change tiers 1-2.
4. **Dead code.** The tier-3 branches inside `_order_address_tiered`, `_total_completed_tiered`, `_count_reviews` tier
   3, and the star_top tier-3 view list in the shared tier-2/3 block are no longer reached. They were left in place, so
   tier 2 stays byte-identical.
5. **Frozen-seed library overlap: still failing.** The test flags `forge.wa999.assign_issues:1003:2` against the
   library's assign_to_author card: both name forge `issues` rows 450 and 487. The library card comes from another
   seed's DB (`seed + LIBRARY_SEED_OFFSET`), where those ids are different issues, so nothing leaks. The forge tiers
   report predicted this: wa999 and assign_to_author both target unassigned v1 issues, and the new T3 draws other
   issues.
   - Proposed fix (shared test helper, not applied): exempt cross-seed forge `issues` row ids for these two templates
     in `_leak_keys`, or compare (project_id, number) together with the seed.
6. **Shared test edits I made:**
   - `tests/test_tasks_v2_chore.py`: the assign_to_author bound is now (4, 11).
   - `tests/test_tasks_v2_grading.py::test_connect_wording_and_distractor`: substitutes the `{busy}` slot.
   - The forked agent edited `tests/test_sites_v2.py` (`TIER3_ONLY_ENDPOINTS`).
7. **Not yet measured on the model.** Suggested run after sync: `RECALLBENCH_TIER=3`, `--templates` these 10, seeds ≥
   7000, cold.
