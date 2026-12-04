# Shop audit, slice 1 (2026-12-04): cancel_low_stock, wa257, wa280, wa284

Scope: shop.chore.cancel_low_stock, shop.wa257.cancel_orders, shop.wa280.notify and shop.wa284.tracking. All four are
train templates. Findings on the other shop templates, made before the split, are in `shop-handoff.md`.

**Traces.** `runs/practice/base_s4000..base_s4030` on the GPU box, base Inkling 2 Mini, temperature 1.0. There is
1 instance per template, seed and condition, so 31 cold and 31 warm episodes per template.
- Seeds 4000-4029 are bench_rev .2 and seed 4030 is .3. For these four templates, .2 and .3 have the same generation
  and the same graders. These templates are mutate tasks with no infeasible variant, so the .3 grading fixes do not
  touch them.
- Regenerating every shop row with the current code (before my change) reproduces every intent (480/480).

**Scripts.** In `/private/tmp/claude-501/s/381429368473/scratchpad/shop/`:
- `sl.py`: row loader and trajectory printer.
- `regen.py`: checks that the traces match the current generators.
- `wa280b.py`: finds the orders each episode commented on.
- `gensweep.py`: generator sweep over 250 seeds.

## Summary table

| template | split | n cold/warm | success cold/warm | mean tool calls c/w | mean tokens c/w | failure classes (cold+warm) | verdict |
|---|---|---|---|---|---|---|---|
| shop.chore.cancel_low_stock | train | 31/31 | 0.00 / 0.39 | 91.4 / 21.5 | 373k / 68k | model 50 (out of turns); 0 grader/site/harness | needs change (too hard cold) |
| shop.wa257.cancel_orders | train | 31/31 | 0.94 / 0.97 | 26.9 / 11.3 | 176k / 13k | model 3 (out of turns) | needs change (too easy) |
| shop.wa280.notify | train | 31/31 | 0.35 / 0.45 | 30.7 / 18.8 | 260k / 43k | task-text 32 ("most recent" read as the highest order number), model 5 (out of turns) | fixed (task text); recheck difficulty |
| shop.wa284.tracking | train | 31/31 | 0.39 / 1.00 | 27.6 / 8.9 | 209k / 11k | model 19 (out of turns, all cold) | ok; warm too easy |

Each row has one instance per seed, so the success rate is also the variance across seeds. No template is seed-degenerate:
- cancel_low_stock: k ranges 2-30 and 4-12 orders.
- wa257: 5-10 orders.
- wa280: 4-6 customers.
- wa284: 5-7 orders.

## Per-template notes

### shop.wa280.notify (fixed: task text)

**Issue.** This site's order numbers are not chronological: `created` is random per order in `sites/shop/seed.py`, and
lists sort by id. The intent "most recent pending order" was therefore read as "highest order number":
- In 32 of the 37 failures the model commented on the customer's highest-numbered pending order where that is not the
  latest-dated one: 18 of 20 cold failures and 14 of 17 warm failures.
- Examples: 4001 warm (5 of 6 wrong), 4005 warm (5 of 5), 4008 cold (6 of 6), 4015 cold and warm (4 of 5),
  4027 cold and warm (4 of 5).
- In 4008 cold the model said so itself: "'Most recent' — ambiguous: by date or by order number?", then chose the number.
- On a real Magento store both readings agree. The grader is right by its definition, which is the latest date. The
  task was ambiguous because of a site quirk, so I label these task-text faults, not model faults.

**The other 5 failures are model faults** (out of turns, one action per turn): 4001 cold, 4013 cold, 4003 warm,
4004 warm, 4021 warm.

**Generator check, 60 seeds** (`tests/test_audit_shop.py`):
- The target is always the customer's unique latest-dated pending order. The customer has at least 2 pending orders and
  the latest date is strictly later than the next one.
- Customer names are unique.
- No target name is a substring of another customer's name.

**Grader:**
- Case and a trailing period in the comment are accepted.
- A duplicate comment on a target counts as collateral (fair: it is a double post).
- Commenting the highest-numbered order fails.
- No false passes: no success had every target equal to the highest-numbered order.

**Fix.** `recall_agent/tasks/v2.py:553-556`. The intent is now: `Add the order comment "{message}" to the most recent
pending order (the one with the latest order date) of each of these customers: {name}`.
- **This changes the task text, so the benchmark revision must be bumped centrally.**
  `test_bench_rev_pins_generation` now fails, as expected, until BENCH_REV and BENCH_FINGERPRINT are bumped.
- Params, targets and grading are unchanged.

**Alternatives considered, not done:**
- Make order dates monotonic in order id in `extend_v2`. This changes the data for every shop v2 template, including
  the return windows in process_returns.
- Sort the customer page by date.
- The text fix is local and keeps the date comparison as the skill being tested.

**Difficulty after the fix.** If the 32 wrong-target episodes now succeed, the rate could reach about 0.8-0.9. **Rerun
after the re-sync.** If it is at or above 0.85 in both conditions, either:
- raise to 6-9 customers, or
- use "most recent open (pending or processing) order", which mixes two statuses and still uses dates.

### shop.chore.cancel_low_stock (needs change: broken-hard cold)

**Failures are all model faults.** Grader, site and cards were re-verified. The new tests check that the targets equal
an independent SQL join on 60 seeds, and that a comment naming any low-stock product of the order passes.

**Cold: 31 of 31 out of turns:**
- 25 of 31 never used Reports › Ordered Products. They opened 24-74 order pages one by one (4000: 66; 4001: 74;
  4013: 71) and ran out of turns with 0-8 of 8-24 writes.
- The 6 that used the report (4002, 4009, 4012, 4026, 4029, cold) reached 4-14 writes, then ran out at 3-4 turns per
  order.
- Re-read loops (the same URL opened 3-5 times) occur in about 12 episodes. Compaction is secondary, as found in
  `failures-dev4.md` §2.1.

**Warm: 19 of 31 fail, none with a write replay:**
- The first lookup is always "list orders", so the report cards rarely show up.
- 10 episodes found the Ordered Products report but used their 10 turns browsing (e.g. 4001: typed into the low-stock
  form in the UI, then searched the report per SKU).
- The 12 successes took 7-10 turns.

**Proposal: 3-7 target orders instead of 4-12.** This makes 6-14 writes instead of 8-24. Cold becomes feasible at 3-4
turns per order with a 30-turn budget; warm is unchanged in kind. Exact diff:

```
v2.py (cancel_low_stock sampler)
-    cands = [c for c in combos if 4 <= len(c[2]) <= 12] or [min(combos, key=lambda c: abs(len(c[2]) - 6))]
+    cands = [c for c in combos if 3 <= len(c[2]) <= 7] or [min(combos, key=lambda c: abs(len(c[2]) - 5))]
     ... targets="3-7 orders, each canceled and commented"
tests/test_tasks_v2_chore.py:100   "shop.chore.cancel_low_stock": (8, 24)  ->  (6, 14)
```

I implemented this and then reverted it, because it needs a shared-test change:
- `test_chore_instances_vary_and_sizes` pins the size bounds (8, 24) and allows at most 1 missing instance of 6 per seed.
- Over seeds 4000-4099 and 6000-6049, 3-7 orders gives fewer than 5 distinct (status, k) instances on 34 of 155 seeds.
  So the 6-instances-per-seed rule would have to become a shortfall of 2-3 for this template.

**Alternative that keeps instance diversity:** add a category filter, e.g. "every pending order that contains an Apparel
product with fewer than k units". That gives 2 × 4 × 13 combos, smaller target sets, and a natural extra condition.

### shop.wa257.cancel_orders (needs change: too easy)

**Failures: 3, all model.**
- 4023 cold and 4029 cold ran out of turns at 9 of 10.
- 4012 warm passed the site URL as the `site` argument of recall_lookup, got "no cards", and ran out of turns at 6 of 7.

**Generator and grader check** (60 seeds):
- All ids are open orders and are all in the intent.
- The distractor (the nearest open id) is open and not a target.
- Grader: the state diff is exact, and the site refuses to cancel closed orders.
- No issues.

**Proposal** (changes the meaning, so not implemented): "Cancel orders #a, …, #j, except any whose grand total is over
${T}; leave those for manager approval."
- Sample 7-12 open orders and choose T so that 2-4 of them are above it.
- want = the orders at or below T are canceled. The distractor is an above-T order.
- Totals are on the orders list and on each order page, so warm needs one read before the cancel replays. It stays a
  natural admin chore.

### shop.wa284.tracking (ok; warm too easy)

**Failures: 19 cold, all model.**
- Out of turns at 4-6 of 5-7 orders. The model spends one action per turn: open, select, type, click.
- Examples: 4002 cold (5 of 6) and 4013 cold (5 of 7).
- Even cold successes average 23.2 of the 24 turns.

**Warm: 31 of 31 in about 3 turns.**

**Checks:**
- Generator: open orders that have no shipments, distinct ids and tracking numbers.
- "Federal Express" maps to the FedEx option, and leaving the default UPS fails (test added).
- Grader exact. No issues.

**Proposal for warm difficulty:**
- Name 2-3 of the orders indirectly, e.g. "Elena Ito's processing order dated 2026-10-04 with the DHL tracking number …".
  This needs a customer or order lookup before the shipment replay.
- Or raise to 7-10 orders.

## Changes made
- `recall_agent/tasks/v2.py:553-556`: wa280 intent clarified (task text changes; **bench rev bump needed**).
- `tests/test_audit_shop.py` (new, 244 tests, all pass):
  - generator validity on 60 non-frozen seeds for all four templates;
  - wa280: targets are the latest-dated pending orders, the highest-numbered reading fails, a double comment fails;
  - wa284: carrier mapping;
  - cancel_low_stock: targets equal the join; any low-stock name passes; cancel without a comment fails.

## Shared-code changes proposed (not made)
1. Bump `BENCH_REV[2]` and `BENCH_FINGERPRINT` in `tests/test_tasks_v2_grading.py`, for the wa280 intent text.
2. Optional, if cancel_low_stock goes to 3-7 orders: in `tests/test_tasks_v2_chore.py:100`, change the bounds to (6, 14)
   and allow a per-seed shortfall of 2-3 for this template, or add the category filter instead.
3. No harness or grader-helper change is needed for these four templates.

## Re-sync and rerun
- Re-sync `recall_agent/tasks/v2.py` to the box after the bench rev bump.
- Then rerun wa280 cold and warm on about 20 train seeds to check difficulty after the text fix:
  `--templates shop.wa280.notify`, seeds 4100+.
