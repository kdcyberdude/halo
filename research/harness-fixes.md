# Harness fixes (2026-12-04)

Fixes for the bugs found in `trace-analysis-base.md` and `recall-parity.md`. Files: `recall_agent/harness/{replay,recorder,browser,agent}.py`,
`datagen/build_grpo.py`, two call sites in `eval.py`, tests in `tests/test_harness_fixes.py` and `tests/test_datagen.py`.
The tool schema (`TOOLS`) and card text format are unchanged.

## Changes

1. **Replay no longer fills omitted params with the recorded example** (`replay.py`).
   - A missing required param (or any path param) returns `error: missing required params: [...] (no request sent)`.
   - An omitted optional param is not sent. There are two exceptions. A param with an internal `default` is sent
     with that default: GraphQL/JSON-RPC protocol fields, and the defaults of create or settings forms whose URL
     has no entity id (for example a coupon's `active` select). For a form POST, if the open page holds the form
     that posts to the target URL, the form's current values fill the gaps (`_FORM_JS`, using `FormData`). On the
     demo's `RemotePage` that JS is not allowed, so the field is omitted there.
   - Why: bulk_tag wrote the sibling's phone onto every contact (warm 0.42 against cold 0.96).
2. **GET replays** return up to 3000 chars instead of 800 (`MAX_RESP_GET`). For HTML, links in `<main>` are kept as
   `text [/path]` so list pages expose ids. Writes stay at 800. A GET card passes unknown params through as extra query
   params (`page=2`, filters) instead of returning `unknown param`.
3. **Snapshot** (`browser.py`) adds a `header:` line (header/nav text outside `<main>`, ≤200 chars, for example
   `Signed in as bob`). Non-link elements show `#id`, up to a few `data-*` values, and for submit buttons
   `form=POST /path`. Example: `[e7] button "Subscribe" #sub-3`. `render_snapshot` omits the line when a producer
   sends no `header` (the extension, see below).
4. **Prompt and compaction** (`agent.py`). New rules: `check_passed: True` is authoritative, so do not verify in
   the browser; call done right after the last replay batch; never re-open a page already read. Also: req params
   must be given, omitted optional params are not sent, GET cards take extra query params. The batching rule is
   unchanged. `compact()` now replaces an elided snapshot with a one-line `digest()`:
   `[old snapshot elided] already read, do not reopen: title: … | url: … | ids: /contacts/13 #sub-3`.
5. **Slot-less card inference** (`recorder.py`, the default). Task slots are no longer used:
   - Path params: id-like segments, segments that vary across recorded calls of the same endpoint (one position at
     a time; a trailing plain word needs 3 or more values, so `/accept` and `/ignore` stay separate cards), and
     slugs the note names as `prev/seg` (`f/chess`), or as a word with sibling links on recorded pages. A word
     followed by an id is a collection name and is never a slug.
   - Params: all query params and all body fields except CSRF, with type and example.
   - Required: path params; id-named fields (`*_id`, `id`, `fooId`); fields whose value varied across recorded calls,
     unless every value was just a prefilled control value on a recorded page (the phone echoed by an edit form).
   - `build_cards(slots=..., slot_hints=True)` keeps the old slot naming and `req` marking as an optional hint.
     `eval.py` (warm recording and post-episode recording) now calls `build_cards(note=...)` without slots, so
     eval and data generation use the default. The recorder keeps 60 recent pages (was 30).
6. **GraphQL/RPC identity.** The card id hash includes `operationName` (or the JSON `method`), so different
   operations on one URL are separate cards. `operationName`/`query`/`extensions` (and `jsonrpc`/`method`/`id`
   for JSON-RPC) get a `default`, and GraphQL `variables` is required. A non-GraphQL `query` field such as a
   search string is not treated as a protocol field.
7. **GRPO reward** (`build_grpo.py`): `R = success - min(CAP, A_TURN*assistant_turns + B*gen_tokens/1k + C*tool_errors)`
   with A_TURN=0.03, B=0.02, C=0.05, CAP=0.4. All four are CLI flags (`--a-turn --b --c --cap`).
   - `gen_tokens` is the Inkling tokens of the assistant messages (text plus tool calls) only. It used to be the
     compacted completion including tool outputs.
   - `--max-tokens` now defaults to 32768 (was 8000) on the compacted prompt+completion.
   - `stats.json` adds `seq_tokens` and `generated_tokens` distributions per condition (p50/p90/p99/max, and the
     count over 8k/16k/24k/32k) and `groups_by_condition`. The min spread is still 0.02.

## Evidence

- New tests in `tests/test_harness_fixes.py`. The bulk-edit and real bulk_tag tests fail against the old
  `replay.py`; with the old code the phone was overwritten (`'+1 555-0105' == '+1 555-0107'`).
  - `test_bulk_edit_replay_has_no_collateral`: records 3 "save details" calls, then replays on 3 other contacts
    with only `{contact_id, tag}`. Phones are unchanged. A missing `contact_id` sends no request.
  - `test_real_bulk_tag_warm_replay_without_phone_succeeds`: the real network site with the eval's
    `record_sibling`. The card is `contact_id(req), phone, tag`. Replaying every target with
    `{contact_id, tag}` is graded a success with `collateral=[]`.
  - Also tested: GET excerpt over 800 chars with link ids and the extra `page=2` passed through; create-form
    default and live-form values; snapshot header, ids and form targets; slug, collection and verb inference;
    prefilled values not counting as variation; slot hints opt-in only; GraphQL and RPC operations as separate
    cards; compaction digest.
- On all 64 templates, the sibling recordings with the default inference give sensible cards (dump in the
  scratchpad, `cards_new.txt`). Examples:
  - bulk_tag: `contact_id(req); phone; tag`
  - comment reply: `post_id(req); parent_id(req); body`
  - `/f/{f_slug}` from "f/chess"
  - `/u/{u_slug}` from variation
  - coupon `active` and profile `city` get form defaults
  - entity edit forms get none
- GRPO on `mini_base-r1+r2` (1767 episodes): 329/447 groups kept with spread ≥0.02 (was about 28% with the old
  reward and the 8k filter). Compacted sequence p50/p99/max: cold 9.9k/17.5k/24.4k, warm 8.0k/14.8k/16.1k.
  So 32k drops nothing, and 8k would have dropped 633/871 cold and 442/894 warm episodes. Generated tokens p50:
  cold 1.1k, warm 0.76k.
- Test results: see the end of this file.

## Left undone / follow-ups

- `demo/extension/page_fns.js` `snapshotFn` is a copy of `_SNAPSHOT_JS` and was not updated (outside my files).
  Mirror the new `header` field, the `#id`/`data-*`/`form=POST` suffixes and the third `maxHeader` argument, or the
  demo shows the model the old snapshot shape. `render_snapshot` already accepts both.
- Existing SFT/GRPO data was collected with the old prompt, slot cards and 800-char GETs. Re-collect before training.
- Not done (not in scope):
  - live recording during cold episodes
  - enum options in cards (decline_city)
  - normalising `site` given as a URL in `recall_lookup`
  - a "turns left" nudge
  - flattening GraphQL `variables.*`
- Entity edit forms: when the model omits a field and the open page is not that form, the field is not sent. A
  site that blanks missing fields (none of ours except a forum post's `body`) then loses that field. The card
  still lists the field, so the model can pass it.

## Test results (at handback)

- `tests/test_harness.py` + `tests/test_harness_fixes.py`: 12 passed. The real bulk_tag test passed in an earlier
  run (9/9 in `test_harness_fixes.py`). It then failed to import, because `recall_agent/tasks/__init__.py` imports a
  `v2` module that the other agent has not written yet.
- `demo/bridge`: 3 passed (including the coupon replay, which relies on the form default for `active`).
- `tests/test_datagen.py` (with the new reward and build tests) and the full suite (`uv run pytest -q -x`) were
  **not run**, because the same `tasks` import error blocks collection. Re-run both once `tasks/v2.py` lands.

### Update after `tasks/v2.py` landed

- `tests/test_datagen.py`, `tests/test_harness_fixes.py` and `tests/test_harness.py`: 18 passed, 1 failed. The real
  bulk_tag test and the new reward/build tests pass.
- The failure is `test_train_guard_and_jobs_are_train_only`: `len(jobs) == 352`, but the test expects
  2*64*2*2 = 512. It counts collect jobs per train template and conflicts with the newly added v2 templates (owned
  by the tasks agent). It is not caused by the harness changes.
- The full suite was still not run.
