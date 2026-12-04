# Shop audit handoff (from the slice-1 agent: cancel_low_stock, wa257, wa280, wa284)

What I found on the slice-2/3 templates before the split. Unverified beyond what is written here.

## Data / tooling notes (all slices)
- Train traces: base_s4000..base_s4029 are all bench_rev "2026-12-04.2" (30 seeds, 1 instance x cold/warm per template).
  The box code is now at ".3"; newer seeds (base_s4030+) will be ".3". Test traces: base_test_s6000+ only just started.
- Regenerating every shop row of base_s4000-4029 with the current code gives identical intents (0/480 mismatches), so
  .2 traces are valid instances of the current generators.
- The scratchpad /private/tmp/claude-501/s/381429368473/scratchpad is SHARED by all audit agents: someone deleted my
  `tr/` dir and there are generic load.py/show.py files from others. Use your own subdirectory. Mine: scratchpad/shop/
  (practice/ = copy of the train traces, sl.py = row loader + trajectory printer, regrade.py = re-grades retrieve and
  infeasible rows with the current grader).

## Train success (.2 traces, 30 per cell), slice 2
| template | cold | warm |
|---|---|---|
| wa287.out_of_stock | 0.80 | 0.70 |
| wa368.sku_units_left | 1.00 | 0.93 |
| wa742.adjust_price | 0.90 | 0.87 |
| wca10160.total_completed | 1.00 | 1.00 |
wa368 and wca10160 are too easy (>=85% both conditions); wa742 is borderline.

## shop.wa368.sku_units_left: set grader false negatives (shared helper set_answer_ok, v2.py ~1317-1386)
Re-grading with the CURRENT (.3) grader flips two .2 successes to failures, and one .2 failure is also a false negative:
- 4011:0 cold: "Products with exactly 4 units left: GH-4914, ST-4290, KN-2067, PB-2342. (Note ST-4290 is currently
  Disabled; the others are Enabled.)" -> fails: `_SET_HEDGE_RE` matches "others" (from "the others are Enabled").
  The answer is exactly right.
- 4018:0 warm: "... PB-5587 (page 2, sorted by quantity ascending) and KS-6912 (page 3). Total: 10 SKUs." -> fails in
  `_list_shape_ok` (most likely the trailing "Total"/"SKUs" entry read as a capitalised name that is not in the universe).
  The answer is exactly right.
- 4012:0 warm (failed in .2 too): "DR-4319 (Breeze Leather Tee), GD-1154 (...), HT-5153 (...). Verified via ...: the
  10-unit rows appear between the 9-unit row (DC-3775) and the 12-unit row (CF-6990) on page 2" -> fails because
  DC-3775/CF-6990 (in brackets, cited as boundary evidence) are counted as named entries. Debatable, but a human would pass it.
Script: scratchpad/shop/setdbg.py. These are shared-helper issues: propose diffs, do not edit alone.

## shop.wa287.out_of_stock: generator line glitch (v2.py:598)
`"noun": noun,  # "all Lamps": a "Lamp Hanger" is not one "product_ids": [p["id"] for p in ps],`
The comment swallows the `"product_ids"` key, so params have no product_ids. Nothing reads it now (grading uses _g),
but it is clearly an edit accident. Restoring it changes params and so the bench fingerprint (needs a rev bump), so it
is better done together with other changes.
Failures seen (.2): warm look-alike collateral (search "Jogger"/"Bottle"/"Tray" hits Accessories "... Hanger/Display Stand"
products; 4003, 4008, 4016, 4024, 4029); cold wrong_done with done=2/14 while the answer claims all 14 (4000, 4011, 4028;
not inspected yet: check whether Update Qty clicks landed on the right rows); warm infeasible never calls done (4007,
4013, 4020, 4021, answer None).

## shop.wa742.adjust_price
Failures (.2): warm infeasible missed with answer None (4003, 4022, 4024, 4027: the model never calls done); cold
turn_limit at 8/10 (4009, 4026, 4028). No grader issue seen.

## shop.wca10160.total_completed
30/30 cold and warm in .2. Too easy: needs a harder design (e.g. three customers, a date range, or a status mix).

## shop.chore.process_returns (slice 3), from reading code only
- The approve handler (sites/shop/app.py `decide`) writes `note=f.get("note","")` for approvals too. The approve
  form has no note field, so the browser path is fine, but an approve replay or POST that sends a note changes the
  `note` column, which the grader counts as collateral (want only allows `status` on approved rows). Probably fine
  as it is; worth one test.
- The return page shows the requested date but not the order's date or status, so the agent must open each order
  (intended, per the oracle).
No traces for test templates yet when I looked.
