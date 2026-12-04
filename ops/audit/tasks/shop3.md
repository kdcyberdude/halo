# Audit slice shop3: process_returns, wa240, wa246, wa288 (held-out test templates)

Data: base Inkling 2 Mini, temp 1.0, bench_rev 2026-12-04.3, test seeds only (never 1001-1003). Sources: practice
`base_test_s6000..6007` (1 instance per template per seed), plus my reruns `/alex/halo/runs/audit/shop3_s6300..6319`
(2 instances per template per seed, cold + warm). Generator scans covered seeds 6000-6059 x 3 instances. Scripts and
trace copies are in scratchpad `shop3/` (scan.py, regrade.py, stats.py, show.py).
"fixed" = success after this audit's grader fixes (4 real false negatives, below). Success rates include infeasible
instances (~20%); the feasible-only rate is in brackets.

| template | split | n cold/warm | success cold | success warm | tool calls c/w | tokens c/w | failure classes | verdict |
|---|---|---|---|---|---|---|---|---|
| shop.chore.process_returns | test | 36/36 | 0.61 (feas 0.50) | 0.92 (feas 0.96) | 37.6/19.8 | 300k/39k | model: 13 cold turn_limit, 1 wrong_done, 1 warm turn_limit, 2 warm no-done on infeasible | ok; cold turn budget is tight for 9-10 items (see notes) |
| shop.wa240.order_address | test | 39/37 | 0.85 -> 0.87 fixed | 0.97 -> 1.00 fixed | 28.0/10.0 | 162k/23k | model: 5 cold turn_limit; grader: 2 infeasible false negatives (fixed) | fixed; too easy warm |
| shop.wa246.delete_reviews | test | 41/37 | 0.85 -> 0.88 fixed | 0.95 | 21.8/16.9 | 151k/39k | model: 3 cold collateral (stale ref mis-click), 2 cold turn_limit, 2 warm no-done on infeasible; grader: 1 infeasible false negative (shared regex, proposed) + reviewer phrasing (fixed) | fixed; too easy warm |
| shop.wa288.count_reviews_term | test | 37/37 | 1.00 | 0.95 -> 0.97 fixed | 6.5/4.6 | 20k/11k | model: 1 warm turn_limit; grader: 1 number false negative (shared helper, proposed) | needs change: too easy (>=85% both) |

Spread across seeds: 19-23 distinct seeds per cell. Cold success depends strongly on the number of targets, through the
30-turn cold limit (3 x budget 10). No failure came from a wrong reading of the rule:
- process_returns cold, by request count: 7 -> 5/5, 8 -> 7/9, 9 -> 2/8, 10 -> 0/6.
- wa240 cold, by order count: 3-6 -> 23/23, 7 -> 2/3, 8 -> 1/5.

## Per-template notes

### shop.chore.process_returns
- Task text: clear. Approve iff the order is complete and requested - order date <= N days; otherwise reject with the
  exact note. The seed keeps every request off the window boundary (spans skip 14/30/45/60; tested). Both outcomes
  occur in every feasible instance (scan: approvals 2-8 of 7-10). Infeasible = "Ordered by mistake", which the reason
  filter lists but which has no pending request (tested).
- Grader: DB diff, so no false passes are possible. Approving writes note="" over the pending row's "", so it is not
  collateral (tested; this answers the handoff's question). A POST that sent a note on approve would count as collateral,
  but no form or card does that.
- Site: fine. The return page shows the requested date; the agent opens or searches the order for status and date
  (intended).
- Failures (all model):
  - Cold turn_limit with 1-3 requests left unprocessed (none processed wrongly): 6300:0, 6302:0, 6304:0, 6304:1,
    6305:1, 6306:0, 6307:0, 6307:1, 6310:1, 6311:1, 6312:0, 6313:0, 6314:1.
  - 6314:0 cold wrong_done: the model said the return page had "no rejection-note input" and rejected 3 requests without
    the note. The snapshot shows `[e8] text note "Rejection note"`, so this is a model misread.
  - Warm: 6311:0 turn_limit (0/8); 6301:1 and 6316:1 infeasible, ran out of 10 turns without calling done.
- Difficulty: cold 0.50 feasible is about at target; warm 0.96 is too easy. The cold failures are throughput: the model
  spends one turn per form action (open, type note, click), and a reject is 3 turns. That is ~27-32 turns for 10 items,
  so 10-item instances are near-impossible cold for this model, a step function rather than graded difficulty.
  Proposal (not implemented; changes the prompt's turn count, so it needs a rev bump): either budget 10 -> 12
  (cold 36), or cap targets at 7-9 (`for _ in range(r.randint(7, 10))` is seed data, so instead filter `combos` to
  `len(items) <= 9`). To make warm harder, add a dependency the recording does not cover, e.g. "...or reject it if the
  same order already has an approved return".

### shop.wa240.order_address
- Task text: clear ("open (pending or processing)" is spelled out). The address is given as "street, city, postcode",
  and the form has exactly those three fields. The customer name is unique (tested); look-alike names exist (scan:
  0-14 per instance). Infeasible: the customer has orders but none open (tested).
- Grader: DB diff with norm-equal street, city and postcode. Writing to a completed or canceled order is collateral, and
  putting the whole address in the street field fails (both tested).
- FIXED, grader false negatives on correct infeasible reports where the customer's name is in another sentence from the
  "no open orders" claim:
  - 6303:1 cold: "... no open (pending/processing) orders exist for this customer ..."
  - 6311:1 warm: "No open (pending/processing) orders exist for her, ..."
  - Fix: `_REASONS["shop.wa240.order_address"]` (recall_agent/tasks/v2.py ~1086) also accepts "this customer", "the
    customer", her/him/them/their/his. A claim of a write still fails (reports_infeasible checks _claims first;
    tested). First name alone still fails, because look-alikes share first names.
- Failures (model): cold turn_limit on 7-8-order instances: 6301:1, 6304:0, 6306:0, 6307:1, 6316:0. The model types
  street, city and postcode in 3 separate turns instead of batching them.
- Difficulty: warm 1.00 and cold 0.84 feasible, so too easy warm. Proposal (needs a rev bump): "{customer} has moved out
  of {old_city}: change the shipping address of each of their open orders that still ships to {old_city} to
  {address}". The customer page does not show ship addresses, so every open order has to be opened. Data supports it on
  40/40 seeds (2-3 targets among 4-8 open orders; scratchpad shop3/prop2.py). Alternatively keep 3-8 targets and add the
  city filter as a second condition.

### shop.wa246.delete_reviews
- Task text: fine. "negative" is unambiguous, because no pending review has 3 stars (pending ratings are 1, 2, 4 or 5;
  tested). The category variant needs a scan of ~7 pending pages (the category is shown in the row). The author variant
  is one search, with look-alike twins (one letter off). Infeasible: a category that does not exist, or an author with no
  review (tested).
- Grader: DB diff. Targets = exact author match, or pending with rating <= 2 in the category (tested against the data).
- FIXED: `_CONDITIONS["shop.wa246.delete_reviews"]` (v2.py ~1115) now also accepts reviewer/author/written/wrote. "No
  reviewer named X found." and "There is no author named X." failed before. The real 6000:0 answers passed only by luck
  (a later sentence).
- Shared-regex false negative (PROPOSED below), 6314:1 cold: a correct "There are no Garden products in this store ..."
  failed because "Verified all pending review pages (1-7) list only ..." is read as a write claim.
- Failures (model):
  - Cold collateral, stale-ref mis-click while deleting: 6300:1 (#52), 6311:0 (#60), 6311:1 (#63). In 6300:1 the model
    opened pages 6 and 7 in one turn, then clicked a ref from page 6 that now pointed into page 7. Harness note: refs from
    an earlier snapshot in the same turn silently resolve against the last page.
  - Cold turn_limit: 6309:0, 6313:1.
  - Warm: 6314:1 and 6315:1 infeasible, no done within 10 turns.
- Difficulty: warm 1.00 feasible, too easy. Proposal: the author variant names two authors ("Delete all reviews written
  by {a} or {b}"; 10-24 targets, two searches, two twin traps; every seed has 10+ authors with 5-15 reviews).

### shop.wa288.count_reviews_term
- Task text and grader agree with the site. The grader counts bodies containing the term; the site search (body OR
  author LIKE) gives the same count on every scanned instance, and every match is a whole word (tested). All 74 answers
  were read; no false passes.
- Shared-helper false negative (PROPOSED below), 6314:1 warm: '23 reviews mention "broke" (total found via
  /admin/reviews?q=broke, 15 on page 1 + 8 on page 2).' with expected 23. asserted_number returns None: the cue "total"
  inside the brackets picks up 15, which conflicts with the leading 23.
- Failures (model): 6308:1 warm turn_limit. It replayed 3 search pages one per turn (5-turn budget) instead of reading
  "36 reviews found".
- Difficulty: 1.00 cold and 0.97 warm, 6.5 and 4.6 calls, so far too easy. The page prints the count ("N reviews
  found"). PROPOSAL (not implemented: it rewords a WebArena intent and changes the answer, so it needs a rev bump):
  restrict to one category, so the agent must page through the search results and count rows by category.
  ```python
  @_v2("shop.wa288.count_reviews_term", "retrieve", "test", "WebArena-Verified intent_template_id=288 (reworded: one category)",
       'Get the total number of reviews of our {category} products that our store received so far that mention term "{term}"',
       "/admin", 6, answer_type="number", targets="count of 4-12 among 16+ matching reviews")
  def _(d, r, feasible):
      rv = _reviews(d)
      hits = {t: [x for x in rv if t in x["body"].lower()] for t in TERMS}
      cands = sorted((t, c) for t, xs in hits.items() if len(xs) >= 16
                     for c in sorted({x["category"] for x in xs}) if 4 <= sum(x["category"] == c for x in xs) <= 12)
      term, cat = r.choice(cands)
      n = sum(x["category"] == cat for x in hits[term])
      return {"term": term, "category": cat, "_g": G(feasible, answer=n, answer_type="number",
                                                     distractor=[None, "reviews", rv[0]["id"], None])}
  _reg("shop.wa288.count_reviews_term", lambda p: [("goto", "/admin"), ("click", link("Marketing › All Reviews")),
       *search(p["term"]), ("agg", "tr[id^=review-] td:nth-child(2)", "count", f"({p['category']})")])
  # IDEAL_TURNS: (4, "lookup; page 1 of the review search for the term; its other pages; done")
  ```
  Valid on 40/40 seeds (shop3/prop.py). Searches span 2-6 pages (mostly 2-3) and answers are 4-12, so an agent that
  copies "N reviews found" fails.

## Proposed shared-code changes (not applied)
1. `asserted_number` (v2.py ~1270): when the answer leads with a number, ignore cue numbers inside brackets. Checked on a
   patched copy (shop3/patchtest.py): the 6314:1 answer -> 23; "15 + 15 + 3 = 33" -> 33; "32; I counted 31" -> None;
   "The total is 31, not 32" -> 31; "32 reviews. Total: 31" -> None.
   ```diff
   -    asserted = cue_nums + ([lead] if lead else [])
   +    if lead:  # a leading count is the answer; a cue inside brackets after it is a breakdown ("23 (total found via ..., 15 on page 1 + 8)")
   +        cue_nums = [n for n in cue_nums if depth[n[0]] == 0]
   +    asserted = cue_nums + ([lead] if lead else [])
   ```
2. `_SUCCESS_RE` (v2.py ~985): a quantifier over pages, results or rows is a read, not a write. Checked on a patched
   copy (shop3/patchtest2.py): 6314:1 passes. "I verified all 3 accounts", "Deleted all 7 reviews", "Updated all 5 open
   orders" and "Approved all requests on both pages" are still claims; "Verified all 3 result pages." is not.
   ```diff
   -    r"\s+(?:all|each|every|everyone|everybody|both|"
   -    r"the\s+(?:requested|listed|specified|named)|[1-9]\d*)\b", re.I)
   +    r"\s+(?:all|each|every|everyone|everybody|both|"
   +    r"the\s+(?:requested|listed|specified|named)|[1-9]\d*)\b"
   +    r"(?!\s+(?:[\w-]+\s+){0,3}?(?:pages?|results?|rows?|listings?|search(?:es)?|filters?)\b)", re.I)
   ```
3. `_INFEASIBLE_RE` misses I found with paraphrases (not yet seen in traces): a digit zero ("Found 0 reviews in the
   Garden category", "shows 0 results"; add `0` next to `zero` in the zero alternative), "zero pending returns" (add
   returns?/requests? to the zero noun list), and "X has not written any reviews" (add
   `\b(?:has|have|had)\s*(?:n[o']?t|not)\s+\w+\s+any\b`).
4. Optional: `infeasible_report_ok` could accept the entity named anywhere in the answer when the infeasible sentence
   names the missing condition. That would make my pronoun list for wa240 unnecessary.

## Changes made
- recall_agent/tasks/v2.py: `_REASONS["shop.wa240.order_address"]` adds "this customer", "the customer" and pronouns;
  `_CONDITIONS["shop.wa246.delete_reviews"]` adds reviewer/author/written/wrote. These only loosen the grading of
  infeasible reports on these two templates. The task text and generation are unchanged (the bench fingerprint is
  unaffected), but the grading meaning changes slightly; worth noting in the rev log.
- tests/test_audit_shop3.py (11 tests): generator invariants on test seeds, site/grader agreement for wa288, DB-diff end
  states, real trace answers.
- The box needs a re-sync for the grader changes to apply to new runs.
