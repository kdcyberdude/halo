# Audit slice shop2: wa287 out_of_stock, wa368 sku_units_left, wa742 adjust_price, wca10160 total_completed

Data: train traces base_s4000..base_s4030 (30 seeds at bench_rev .2, seed 4030 at .3; 1 instance x cold/warm per
template; base Inkling 2 Mini, temp 1.0). Generators are unchanged between .2 and .3, so every .2 row is a valid
instance. All retrieve rows were re-graded with the current (.3) grader (two wa368 rows flip, see below). Generator
sweep: 200 seeds per template (4000-4199), no errors or degenerate instances. No extra GPU runs were needed.
Scratch: /private/tmp/claude-501/s/381429368473/scratchpad/shop2/ (rows.jsonl, answers.jsonl, cmpset.py, set_grader.diff).

| template | split | n cold/warm | success cold/warm (current grader) | tool calls c/w | tokens c/w | failure classes | verdict |
|---|---|---|---|---|---|---|---|
| shop.wa287.out_of_stock | train | 31/31 | 0.81 / 0.71 | 31.8 / 16.2 | 136k / 24k | model (collateral on look-alikes 7, stale-notice misread 3, warm infeasible never calls done 4, cold turn limit 1) | ok (cosmetic code fix) |
| shop.wa368.sku_units_left | train | 31/31 | 0.97 / 0.90 (1.00 / 0.94 with the proposed shared fix) | 7.9 / 7.0 | 38k / 30k | grader 2 (shared set helper), grader-debatable 1, model 1 | needs change: shared grader fix; too easy |
| shop.wa742.adjust_price | train | 31/31 | 0.90 / 0.87 | 25.9 / 12.8 | 236k / 35k | model (warm infeasible never calls done 4, cold turn limit 3); latent grader issue (half-cent ties) | fixed |
| shop.wca10160.total_completed | train | 30/30 | 1.00 / 1.00 | 8.9 / 9.1 | 31k / 25k | none | needs change: too easy |

## shop.wa287.out_of_stock

Task text, grader, site and generator are all fine. Targets are products whose name ends in the noun (5-15). "Out of stock" means
quantity 0; every episode read it that way, and no one disabled products instead. Look-alike accessories ("Jogger
Hanger", "Backpack Display Stand", ...) count as collateral.
- Fixed (cosmetic, v2.py:602): a comment had swallowed the `"product_ids": [...]` key. I moved the comment to its own line
  and did NOT restore `product_ids`: nothing reads it, and putting it back would change params and the fingerprint.
- Failures (all model):
  - Look-alike collateral (the model marked every search hit, including Accessories look-alikes it had itself named):
    4003 w, 4008 c+w, 4016 w, 4024 c+w, 4029 w.
  - Stale notice (wrong_done, done=1-2/14). After one real "Update Qty" click, the model typed into the other qty inputs
    without clicking. The flash "Stock updated to 0" was still in the header, so the model decided that typing
    auto-submits, and then claimed all were done: 4000 c, 4011 c, 4028 c. The site behaves correctly. Optional proposal:
    name the SKU in the message (sites/shop/app.py:168, `f"Stock of {sku} updated to {qty}"`) so a stale notice reads as
    stale. Not done: it is a realism change, not a bug.
  - Warm infeasible: the model never calls done. It keeps re-searching ("Mixer", "Cook", "Shade"...) after
    "Page 1 of 1 (0 results)" until the 8-turn limit: 4007, 4013, 4020, 4021 (warm infeasible 0/4; cold infeasible 4/4).
  - Turn limit, slow UI: 4001 c.
- Minor wording nit (seed data, shared, not changed): of the LOOKALIKE suffixes, "Gift Box" is the only debatable one,
  since a "Jogger Gift Box" could be read as boxed joggers. No failure hinged on it (every collateral episode took all
  look-alike kinds). If the seed is ever regenerated, "Gift Wrap" would be unambiguous.

## shop.wa368.sku_units_left

The generator is fine (qty 1-40, 3-10 SKUs, median 4; the answer is every SKU with that stock). The site's sort-by-qty
makes this easy.
- Grader false negatives in the shared `set_answer_ok` / `_list_shape_ok` (v2.py ~1317-1390). Both answers are exactly right:
  - 4011 c: "...PB-2342. (Note ST-4290 is currently Disabled; the others are Enabled.)": `_SET_HEDGE_RE` matches "others".
  - 4018 w: "...and KS-6912 (page 3). Total: 10 SKUs.": "Total" and "10 SKUs" are read as capitalised non-name entries.
  - Proposed diff (scratch/shop2/set_grader.diff), shared helper, not applied:
    ```
    -   r"some(?:one|body)|anyone\s+else|others|etc|none|nobody)\b", re.I)
    +   r"some(?:one|body)|anyone\s+else|(?<!\bthe\s)others|etc|none|nobody)\b", re.I)
    -_FILLER = {"done", "thanks", "ok", "okay", "i"}
    +_FILLER = {"done", "thanks", "ok", "okay", "i", "total"}
         for a, b in zip(cuts[::2], cuts[1::2]):  # in _list_shape_ok
    -        if b <= first or any(a <= x < b for x in names_at):
    -            continue
    +        if b <= first or any(a <= x < b for x in names_at) or re.search(r"\d", flat[a:b]):
    +            continue  # a count ("Total: 10 SKUs") is not a name
    ```
    Verified in an isolated copy: re-grading all 181 feasible set-answer rows of every template in base_s4000-4030 flips
    only these two (both to pass). The set-related tests in test_tasks_v2_grading.py pass, and the two xfail tests in
    tests/test_audit_shop2.py XPASS. "a, b and others" still fails.
- Grader-debatable 4012 w: the right 3 SKUs, plus "(DC-3775)" and "(CF-6990)" cited in brackets as boundary evidence.
  These count as named entries, so the answer fails. Left as is: loosening bracketed names would also pass "a, b (and c)".
- Model 4023 w: N=39 sits on sort page ~6; the model paged one page at a time and hit the 8-turn limit.
- Difficulty: too easy (0.97/0.90 now, 1.00/0.94 with the fix). Proposal (changes task text, needs a rev bump): "Give me
  the SKUs of the enabled products that have {lo} to {hi} units left" with a 2-4 wide range in 10-40 and 6-12 targets,
  so the answer spans 1-2 sorted pages and needs the Status column. The oracle's `collect` would need a selector per qty
  value and an Enabled filter. Not implemented.

## shop.wa742.adjust_price

- Fixed (grading meaning, v2.py:622-629, 649): on an exact half cent (e.g. 23.16 less 12.5% = 20.265), the grader
  accepted only round-half-up. The model computes with Python `round(p*0.875, 2)` in 24 of 50 feasible episodes (3 use Decimal half-up), and that
  gives the other value whenever the float lands just under .xx5. In 300 seeds, 19% of feasible instances contain a
  tie, and round(float) disagrees on about 10% of instances. The 30 traced seeds only escaped by luck (the one tie in
  4023 rounded the same way). New `_price_ok` makes such a want `{"$any": [half_up, half_down]}`. Non-tie prices and
  `items` (the oracle) are unchanged. This changes `_g` for tie instances, so the generation fingerprint changes:
  BENCH_REV/BENCH_FINGERPRINT need the central bump (test_bench_rev_pins_generation fails until then; seed 1 has 2 tie
  instances).
- Failures (model):
  - Warm infeasible, never calls done (keeps searching "S", "Si", other materials) until the 10-turn limit: 4003, 4022,
    4024, 4027 (warm infeasible 2/6, cold 6/6).
  - Cold turn limit at 8/10 done (one edit page per product): 4009, 4026, 4028.
- Difficulty: borderline (0.90/0.87). Should fall with the neutral prompt; no change proposed now.

## shop.wca10160.total_completed

Correct, and the number grader handles every answer format seen (breakdowns plus total). 60/60 success. Too easy: the
customer page lists every order with status and total, so the task is two searches and a sum (median 4 completed
orders per customer, not the "8-25" in its targets note).
- Proposal (changes task text): "What is the total cost of the completed orders that {A}, {B} and {C} placed between
  {Month1} and {Month2} 2026?" Use three unique-name customers and a 3-5 month window, where each customer has at least
  one completed order inside and one outside the window, so both the date and status columns matter. The oracle's
  CSS-based `agg` cannot filter dates, so it would need a per-row date filter step. Not implemented.

## Cross-template observation (harness/prompt, not changed)
Warm infeasible success is 2/10 across wa287+wa742, against 10/10 cold. The model gets "0 results", distrusts it, and
re-searches until the short warm budget runs out without calling done. A last-turn "call done now" nudge in the
harness, or the neutral prompt, would decide this. It is not a task fault.

## Files changed
- recall_agent/tasks/v2.py: wa742 `_price_ok` + `ROUND_HALF_DOWN` import + want uses it (grading change, fingerprint
  change); wa287 comment line (no behaviour change).
- tests/test_audit_shop2.py (new): tie grading both ways and off-by-a-cent failing, oracle prices in want, wa287
  targets/look-alike distractor, wa368 answer set, wca10160 total, 2 xfail set-grader false negatives, plus wrong
  answers still failing.
- Box: needs a re-sync for the wa742 change.

## Test run
`uv run pytest -q tests/test_audit_shop2.py tests/test_tasks_v2_grading.py tests/test_tasks_v2.py`: 186 passed, 2 xfailed,
1 failed. The failure is test_bench_rev_pins_generation, which waits on the central BENCH_REV/fingerprint bump. It was
already failing before my wa742 edit was imported (other agents' generator changes), and the wa742 tie change alone
also changes it.
