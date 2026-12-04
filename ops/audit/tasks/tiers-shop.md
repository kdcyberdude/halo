# Shop difficulty tiers (2026-12-04)

Scope: the 12 shop templates. Code: `recall_agent/tasks/v2.py` (shop section and the three shop chore templates).
Tests: `tests/test_tiers_shop.py`. Scratch files: `/private/tmp/claude-501/s/381429368473/scratchpad/tiers-shop/`.

## Mechanism
- **Where the tier lives.** `params["tier"]` holds the tier (1, 2 or 3) and is recorded in every task and its sibling.
- **How the tier is chosen.** `_shop_tier(id)` returns the template's default eval tier from `SHOP_TIERS`, unless a tier
  is passed in. Two ways to pass one in:
  - `v2.SHOP_TIER_OVERRIDE[id]`, or `SHOP_TIER_OVERRIDE["*"]` for every template (tests and curricula use this);
  - the env var `RECALLBENCH_TIER`, either `"2"` for all templates or per template, e.g.
    `"shop.wa257.cancel_orders=3,shop.wa284.tracking=1"`. This works on the box without editing `eval.py`.
- **Default tiers.**
  - Tier 3 (too easy in the baseline): wa257, wa368, wa742, wca10160, wa240, wa246, wa288.
  - Tier 2: wa280, wa284, wa287, process_returns, cancel_low_stock.
  - cancel_low_stock is too hard cold (0% cold), not "ok". The brief's rule gives it tier 2, but the coordinator may
    want tier 1 for it.
- **Intents.** Each tier changes its wording only through slots that are empty at tier 1 (`{condition}`, `{which}`,
  `{scope}`, `{when}`, `{before}`, `{total_rule}`, `{since}`, `{incl}`). So the template strings changed, but the
  tier-1 text is unchanged.
- **Tier 1 is unchanged.** On 1632 instances (with siblings, seeds 1, 2, 900, 7000, 4000-4014 and 6000-6014), tier 1
  matches the pre-tier `v2.py` (the box copy) exactly: same intents, params, targets and rng draws. The only difference
  is the new param keys. A hash test pins this.
- **Budgets.** `SHOP_TIER_IDEAL` gives the ideal warm turns per tier. No budget was changed: every tier keeps
  ideal + 1 ≤ budget.
- **Seed coverage.** Every tier generates on all 120 seeds checked (4000-4059, 6000-6059). Tiers 2-3 are as varied as
  tier 1 (test).

## Per template
"Ideal" is warm turns (lookup, batched reads, batched replays, done) against budget_turns. "B" is the mean/max number
of browser-only actions with one action per tool call and direct URLs; the cold limit is 3× budget.

| template | tier 2 lever | tier 3 lever | ideal T1/T2/T3 (budget) | B mean/max T1 → T2 → T3 (cold limit) |
|---|---|---|---|---|
| wa257 cancel_orders | 7-11 listed orders; those over a grand-total limit stay (2-4 of them) | 9-12 listed; also orders that contain a product of one material stay (shown only on the order page) | 3/4/4 (8) | 16/21 → 16/21 → 18/21 (24) |
| wa280 notify | latest **open** (pending or processing) order; 1-2 customers' latest is processing and they have an older pending one | 5-7 customers, 2-3 such traps | 4/4/4 (8) | 22/25 → 22/25 → 26/29 (24) |
| wa284 tracking | 2-3 of 5-7 orders named "X's processing order from 2026-10-04" (needs a customer lookup) | 6-8 orders, 3-4 named that way, all for customers with several open orders; look-alike = the same customer's other open order | 3/4/4 (8) | 25/29 → 28/32 → 33/37 (24) |
| wa287 out_of_stock | "with fewer than k units left" (k 10-50): 4+ targets, 2+ of the noun above k stay, look-alike accessories below k | two nouns | 5/5/5 (8) | 25/33 → 13/23 → 19/34 (24) |
| wa368 sku_units_left | enabled products with stock between lo and hi "(both included)": 6-12 SKUs, 1+ disabled in range | 10-16 SKUs, 2+ disabled | 5/5/5 (8) | 5/7 → 7/10 → 6/11 (24) |
| wa742 adjust_price | only the group's products that cost more than $X: 4+ targets, 2+ below stay | two materials in one category | 5/5/5 (10) | 22/37 → 17/24 → 25/41 (30) |
| wca10160 total_completed | completed orders "from March through June 2026"; each customer has completed orders in and out of the window | three customers | 5/5/5 (10) | 5/5 → 5/5 → 7/7 (30) |
| chore.cancel_low_stock | the comment names the order's product with the **fewest** units left (ties: either); 1+ order holds several | also "placed before August 1, 2026" (later orders stay open); also the "open (pending or processing)" status | 5/5/5 (10) | 39/59 → 43/59 → 51/66 (30) |
| chore.process_returns | approval also needs "order total is at least $X"; 1+ request fails only on that | two reasons, only requests "on or after D"; older pending requests of those reasons stay | 5/5/5 (10) | 33/40 → 33/40 → 36/41 (30) |
| wa240 order_address | only open orders "that still ship to {old city}" (2+ targets, 1+ open order elsewhere); the customer page shows no addresses, so every open order must be opened | 2+ open orders elsewhere, plus a closed order shipping to the old city (trap; relaxed on the few seeds that lack it) | 4/5/5 (10) | 29/43 → 20/24 → 21/22 (30) |
| wa246 delete_reviews | two authors ("by A or by B"; one has a one-letter twin when a seed has one) or two categories; 10-18 targets | one twinned author plus the pending negatives of one category (a review in both counts once) | 5/5/5 (10) | 13/22 → 24/35 → 25/28 (30) |
| wa288 count_reviews_term | one category's reviews: count 4-12 among 16+ hits, so the page's "N reviews found" is wrong | two terms that share reviews ("Broke ... refund"), each review counted once | 3/4/4 (5) | 2/2 → 3/7 → 5/10 (15) |

### Example intents (seed 7000)
- **wa257**
  - T1: `Cancel order #8709, #8741, #8746, #8748, #8808 and #8961`
  - T2: `Cancel order #8706, …, #8961, except any whose grand total is over $700: leave those for a manager to approve`
  - T3: `Cancel order #8746, …, #8961, except orders with a grand total over $1200 and orders that contain a Denim product: leave those for a manager to approve`
- **wa280**
  - T1: `…to the most recent pending order (the one with the latest order date) of each of these customers: …` (5 customers)
  - T2: same wording with `most recent open (pending or processing) order` (5 customers)
  - T3: as T2, with 6 customers
- **wa284**
  - T1: `Update order #8761 with the Federal Express tracking number …, order #8937 …`
  - T2: `Update order #8847 with …, Keiko Vargas's processing order from 2026-09-21 with the UPS tracking number 63214449292, …`
  - T3: 8 orders, 3 of them named by customer, status and date
- **wa287**
  - T1: `Mark all Watches as out of stock`
  - T2: `Mark all Belts with fewer than 50 units left as out of stock`
  - T3: `Mark all Belts and Wallets with fewer than 40 units left as out of stock`
- **wa368**
  - T1: `Give me the SKU of the products that have 29 units left`
  - T2: `Give me the SKU of the enabled products that have between 22 and 27 units left (both included)`
  - T3: same wording, with a range that holds 10-16 SKUs
- **wa742**
  - T1: `Reduce the price of all Denim products in the Accessories category by 5%`
  - T2: `Reduce the price of all Copper products in the Apparel category that currently cost more than $140 by 5%`
  - T3: `Reduce the price of all Ceramic and Oak products in the Home category that currently cost more than $190 by 10%`
- **wca10160**
  - T1: `What is the total cost for completed orders that Noor Ueda and Emeka Tanaka purchased?`
  - T2: `… that Emeka Tanaka and Yara Jansen purchased from March through June 2026?`
  - T3: three customers, with the same window wording
- **cancel_low_stock**
  - T1: `Cancel every processing order that contains a product with fewer than 4 units left …`, ending `(if an order contains several, name any one of them).`
  - T2: `… fewer than 5 units …`, ending `(… name the one with the fewest units left)`
  - T3: `Cancel every processing order placed before August 1, 2026 that contains a product with fewer than 34 units left …`, ending `(… fewest units left)`
- **process_returns**
  - T2: `… approve it if its order is complete, its order total is at least $450 and the return was requested at most 45 days after the order date; otherwise reject …`
  - T3: `Process every pending return request with the reason "Wrong size" or "Arrived late" that was requested on or after 2026-06-22: approve it if its order is complete, its order total is at least $600 and …`
- **wa240**
  - T2 and T3: `Modify the address of every open (pending or processing) order of Carmen Ibrahim that still ships to Madrid to 642 Harbor Road, Apartment 1C, Lisbon, 92943` (tier 3 differs in the traps, not the text)
- **wa246**
  - T2: `Delete all pending negative reviews for Accessories or Outdoor products`
  - T3: `Delete all reviews written by Pablo Singh and all pending negative reviews for Apparel products`
- **wa288**
  - T2: `Get the total number of reviews of our Home products that our store received so far that mention term "disappointed"`
  - T3: `… of our Apparel products … mention term "disappointed" or "faded"`

### Infeasible instances at tiers 2-3
- wa287 / wa742: ghost nouns or materials; tier 3 has two ghosts.
- wa246: two ghost authors or categories; tier 3 has a ghost author and a ghost category.
- process_returns: the closed reason.
- wa240: the customer has open orders, but none ships to a city from their closed orders. `_REASONS`/`_CONDITIONS` now
  require the old city in the report, so "X has no open orders" fails, because it is false.

## Grader / bypass tests (tests/test_tiers_shop.py)
Tests run per template × tier on seeds 7000-7009. None use seeds 1001-1003.

**Tier mechanics and generation**
- Default tiers are recorded; the env var and the override work.
- The tier-1 hash is pinned.
- Budgets: ideal turns are monotone over tiers and ideal + 1 ≤ budget.
- Tiers 2-3 generate natural intents (no `{`, no `None`) and are as varied as tier 1.
- `_check` recomputes every tiered target set from the seeded data, independently of the sampler.

**Grader at every tier**
- These pass:
  - the full end state, written directly as a replay would;
  - "Done.";
  - retrieve answers in several formats (reordered or "and" lists, `$1,234.50`, "There are N such reviews.").
- These fail:
  - done without acting;
  - a false "not possible" claim;
  - all but one target;
  - the look-alike distractor;
  - wrong or hedged answers.
- The over-broad attempt fails at tiers 2-3, and at tier 1 where tier 1 has a condition:
  - cancel every listed order;
  - zero every product of the noun;
  - reprice the whole group;
  - re-address every open order;
  - delete twins' reviews or every category's negatives;
  - comment every open order;
  - approve every request;
  - answer with the range without the Enabled filter;
  - answer with the all-time total;
  - answer with the search total, or with an overlap counted twice.

**Tier-specific near misses (these fail)**
- wa280: the latest *pending* order instead of the latest open one.
- cancel_low_stock: a comment that names a low-stock product but not the one with the fewest units.
- process_returns: approving a request that fails only on the order total.
- wa240: re-addressing the closed or other-city order.

**Infeasible, tiers 2-3**
- The `why` report passes. A generic reason, no answer, or any write fails.

**Browser**
- The oracle solves every template × tier 1-3 and hits exactly the declared endpoints.
- The oracle's infeasible path passes at tiers 2-3.

Shop audit tests: `test_audit_shop*.py` check the tier-1 generation, so an autouse fixture now pins them to tier 1.

## Open / for the coordinator
1. **BENCH_REV bump needed.** The default generation changed: tiers 2-3, the `tier` key, and the new slots.
   `test_bench_rev_pins_generation` fails until the bump.
2. **Budget rule.** By the warm ideal, every tier is well inside its budget: ideal ≤ budget/2, except wa288 (4 of 5),
   wa257 tiers 2-3 (4 of 8) and wa240 tiers 2-3 (5 of 10).
   - By the one-action-per-call browser-only count B, several templates exceed the cold limit (3× budget) **already at
     tier 1**: cancel_low_stock 39, process_returns 33, wa284 25/24.
   - Tiers 2-3 add to that: wa284 T3 33, wa280 T3 26, cancel_low_stock T3 51, process_returns T3 36.
   - So "budget ≥ 2× browser-only steps" cannot hold for these templates without much larger budgets. They stay
     solvable through batched reads and replays or `recall fetch`, which the warm ideal counts.
   - Budgets are per template, so I raised none. That would also raise tier 1.
   - If per-tier budgets are wanted, proposed `generate.make_task` diff:
     `budget_turns=params.get("_budget", t.budget_turns)`. A sampler would then set `params["_budget"]` for tiers 2-3.
     `eval.par_turns` would read `V2[...]` per tier the same way (`SHOP_TIER_IDEAL`).
3. **Shared `_INFEASIBLE_RE`.** It misses "None of Carmen Ibrahim's open orders ships to Madrid." because "ships" is not
   in the `none (of …)` verb list. Proposed: add `ship\w*|go\w*` to that list. The wa240 tier-2/3 "why" and most
   phrasings ("has no open orders that ship to", "No open order … ships to") already pass.
4. **Shared tier mechanism.** Other sites have their own (e.g. `_nm_tier`). A shared `TIER_OVERRIDE` plus
   `generate(..., tier=)` would replace `SHOP_TIER_OVERRIDE` and `RECALLBENCH_TIER`.
5. **Fewer targets at some tiers.** wa240 and wa287 at tiers 2-3 have fewer *writes* than tier 1 (wa240: 2-3 instead
   of 3-8), but more reads and an extra condition. A neutral-prompt baseline should confirm they are harder. If not,
   wa240 tier 3 could take two customers.
6. **Not run:** the 5090 quick check (needs a coordinator sync).
7. **Shared tests that assume tier 1** (I did not edit them; proposed diffs):
   - `test_tasks_v2_chore.py::test_chore_retrieve_answers` (line 258) sums *all-time* complete orders, but wca10160
     at tier 3 asks for a month window. Diff: `per = [...]` should also keep only
     `o["id"] in sum(task.params.get("order_ids", []), [])` at tiers 2-3 (the window's orders), or wrap the
     `first("shop.wca10160...")` call in `v2.SHOP_TIER_OVERRIDE["shop.wca10160.total_completed"] = 1`.
   - `test_tasks_v2_grading.py::test_infeasible_needs_the_missing_condition_and_no_write_claim` (line 338): at
     tiers 2-3 the infeasible wa240 customer *has* open orders (none ship to the old city), so "{c} has no pending or
     processing orders" is a false claim and correctly fails. Diff: pin tier 1 for that `_infeasible(...)` call, or
     at tiers 2-3 assert `f"None of {c}'s open orders ships to {o.params['old_city']}."` (needs item 3).
   - `test_bench_rev_pins_generation` waits on item 1.
   - All other failures in the shared run (generation_fresh, chore_generated, sibling, dedup, set_answers,
     connect_wording, sibling_on_another_seed) pass on rerun at default tiers: they came from concurrent edits.
