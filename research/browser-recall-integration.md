# browser-recall as the one recall layer (training, eval, real use)

Date: 2026-12-04. Branch `halo-integration` of `kdcyberdude/browser-recall` (pushed). Prototype client and checks:
`halo/recall_bridge/` (`mcp_client.py`, `parity.py`, `gen_golden.py`, `export_js.py`, `results/`).
No `recall_agent/` file was changed.

**Short version.** browser-recall's own MCP tools could not serve the trained model (different contract, replay from
Node, no CSRF, no success check; see `recall-parity.md`). Instead of adapting the model to them, I moved the harness's
recall contract *into* browser-recall: the daemon now builds the same endpoint cards from its CDP recordings
(a JS port of `recorder.py`) and serves `recall_lookup` / `recall_replay` over MCP from inside the daemon, so replay
runs in the recorded page over the daemon's own CDP session. On 40 v2 templates (13 test + 27 train), with both
recorders capturing the same oracle runs, **the cards match** (179 of 179 card ids; 178 identical JSON and text, the 1 difference traced to a lost page body, §3) and **the replay outputs match** (459 of 464 replay calls identical; the 5 others differ only by a timestamp second in the page text). Overhead of the attached daemon: +4% to +9% oracle time per browser action (53-60 ms → 58-62 ms headless), 14-19 ms per `recall/record`, +3-8 ms per replay. The harness can switch with
no change to the tool schema, card text or replay output the model was trained on.

---

## 1. What browser-recall is today (main @ 28ea404)

### Components

| Part | Files | What it does |
|---|---|---|
| Browser discovery | `daemon/browser-watcher.js` | Connects to a Chromium browser-level CDP WebSocket. Three modes: `wsUrl`; `port` (GET `127.0.0.1:{port}/json/version`); `userDataDir` (watches `DevToolsActivePort`, which exists only when remote debugging is on). Retries with a cooldown because every connect to an everyday Brave/Chrome can raise the "Allow remote debugging?" dialog |
| Target sessions | `daemon/target-session-manager.js` | `Target.setDiscoverTargets` + `attachToTarget(flatten)` per page/iframe (event-driven; the older `setAutoAttach` path is only used in bisect modes). Enables Page/Network/Runtime, blocks anti-devtools scripts. Skips non-default browser contexts (incognito, **and Playwright contexts**) unless `captureIncognito` |
| Capture | `network-inspector.js`, `navigation-tracker.js`, `interaction-logger.js` + `injected-script.js`, `ax-snapshotter.js`, `cookie-harvester.js`, `correlation-engine.js`, `tab-recorder.js` | Requests/responses with bodies (`Network.getResponseBody`, serialized per browser), page visits, clicks/fills/keys via an injected script, AX tree snapshots on load and after interactions, cookie jar snapshots, WebSockets, interaction→request correlations. Optional JS fetch/XHR fallback |
| Storage | `storage/db.js`, `schema.sql`, `writers/*` | SQLite (WAL). Response bodies deduplicated by content hash: a repeated body is stored once and later rows have `response_body = NULL` + `dedupe_of_response_id` |
| Knowledge | `knowledge/extractor.js`, `path-normalizer.js`, `schema-inferrer.js`, `diff-engine.js` | `api_endpoints` (domain, method, `/users/:id`, JSON schemas, auth hint, 3 examples), `ax_diffs`, `domain_knowledge` Markdown |
| MCP (stdio) | `mcp/index.js`, `mcp/server.js`, `mcp/tools/*` | Separate process reading the same DB. The daemon also spawns it as a child with piped stdio that nobody reads (no client can use that child) |
| Health | `health/server.js` | `:7331` `/health`, `/metrics` (Prometheus), `/status`, `/logs`, a small UI |

Attachment: **CDP only, no extension mode**. It needs a remote-debugging endpoint (`--remote-debugging-port` on a
non-default profile, or the in-browser remote-debugging toggle that writes `DevToolsActivePort`). Nothing in the repo
uses `chrome.debugger`, `webRequest` or native messaging.

### MCP tools on main (stdio)

| Tool | Input | Output |
|---|---|---|
| `get_current_context` | none | latest page visit, last 5 interactions, XHR/fetch of the last 30 s |
| `get_page_state` | `url?` | latest AX snapshot text (up to 50k chars) + recent form fills |
| `get_api_schema` | `domain`, `path_pattern?`, `include_examples?` | up to 50 endpoints by call count: JSON schemas + 3 raw examples each (easily tens of KB) |
| `get_domain_knowledge` | `domain` | generated Markdown summary + workflows |
| `get_dom_diff` | `interaction_id` | unified diff of AX snapshots around an interaction |
| `get_recent_interactions` | `n?`, `domain?`, `type?` | interactions with triggered requests and DOM diff previews |
| `search_history` | `query`, `domain?`, `limit?` | FTS5 over titles, AX text, response bodies |
| `get_cookies` | `domain` | cookies of the latest snapshot + a Cookie header string |
| `replay_api_call` | `endpoint_id`, `path_params`, `query_params`, `body`, `extra_headers` | Node `https.request` with snapshot cookies: raw status/headers/8 KB body |

### DB schema

Raw evidence: `browser_sessions`, `target_sessions`, `page_visits`, `network_requests`, `network_responses`,
`interactions`, `ax_snapshots`, `cookie_snapshots`/`cookies`, `websocket_sessions`/`websocket_messages`,
`correlations`, `metrics`. Derived: `api_endpoints`, `api_endpoint_examples`, `ax_diffs`, `domain_knowledge`, FTS5
tables `fts_page_visits`, `fts_ax_snapshots`, `fts_network_responses`. Added on the branch: `recall_cards`.

### Tests (Node 22.21, `npm install` then each file with `node --test`)

| File | Result |
|---|---|
| phase0 scaffold 37, phase1 connection 18, phase3 network 35, phase4 navigation 21, phase5 AX/interactions 23, phase6 correlation 16, phase7 cookies/WS 22, observability 28, bisect 12, wipe-db 1 | all pass |
| phase2 targets (22) | **3 fail** (expect `Target.setAutoAttach` / `setSkipAllPauses` / `runIfWaitingForDebugger` that the latest commit replaced with event-driven attach) and the file then **hangs** until the runner's timeout. Because `npm test` runs all files in one runner, `npm test` never finishes |
| phase8 fallback (11) | 1 fail (`stripDynamicDebuggerPrelude` expectation is stale) |
| integration, soak | not run (need a live Chromium on 9223 / 10 s soak) |
| new `recall-cards.test.js` (branch) | 7 + 10 golden-parity cases pass |

### What works and what was broken (for our use)

Works: attach to a Chromium by port, per-target capture with bodies, page HTML, cookies, the health endpoints.
Broken or missing, found while building the prototype (fixed on the branch unless noted):

1. **Form POST + redirect (PRG) was lost**: a redirect reuses the CDP requestId and the POST hop got no
   `loadingFinished`, so it was overwritten by the GET. Fixed: the hop is persisted with its 3xx and `Location`.
2. **Tracker filter dropped real endpoints** by substring: `forum` (rum), `shopping` (ping), `collections`
   (collect). On our sites the whole forum site was invisible. Fixed: patterns match host-label prefixes or whole
   path segments.
3. Large/multipart request bodies were never fetched (`getRequestPostData` not called). Fixed.
4. Playwright contexts are non-default browser contexts, so nothing was recorded until `captureIncognito=true`
   (config, not a bug).
5. Content-hash body dedupe leaves `response_body` NULL on repeats; any reader must follow `dedupe_of_response_id`
   (the card reader does).
6. MCP: `replayAllowMutations` config had no effect (`config` never passed), `replay_api_call` hard-coded
   `https://` and dropped the port. Fixed. Still out-of-browser replay with snapshot cookies (not used by us).
7. New pages are attached asynchronously after `targetCreated`; the first requests of a fresh tab can be missed.
   Mitigated for the harness: `recall/bind` waits until the page is attached and its domains are enabled.
8. Under load `Accessibility.getFullAXTree` times out (seen in the parity runs); the AX/interaction capture is not
   needed for cards (use the `network` profile in training).
9. Stale tests (phase2/phase8 above). Not fixed (owner's call whether event-driven attach stays).

---

## 2. Design: one recall layer

```
 eval/training: Playwright Chromium --remote-debugging-port=P      real use: everyday Brave (CDP toggle) or extension relay
                         \                                                     /
                          ------ browser-recall daemon (one per browser) -----
                          capture -> recall.db raw evidence (network, pages, cookies, interactions)
                          cards.js: evidence window -> endpoint cards -> recall_cards(store, id, ...)
                          MCP over HTTP :7332/mcp (in-process, has the live CDP sessions)
                              model tools : recall_lookup(site, intent), recall_replay(card_id, params)
                              harness only: recall/bind, recall/record, recall/cards, recall/stats
                                              ^
                Python harness ToolEnv  ------+  (browser_* tools stay on Playwright; python, done unchanged)
```

**The contract does not change.** The model keeps exactly the two recall tools, schemas and output strings it was
trained on (`tools.py`). They are now served by browser-recall. Everything else in the trained contract
(`browser_*`, `python`, `done`) stays in the harness.

**Sessions and stores.** An MCP session is one episode (or one real-use agent run). `recall/bind` gives it:
`target_id` (the CDP target of the episode's page; the harness gets it from `Target.getTargetInfo`), `sites`
(site name → live origin, used for card site names and to rebase a card recorded on another instance), `stores`
(which card stores it may read) and `write_store`. Stores replace the per-episode `RecallStore`: warm/library cards,
sibling cards and chain step-1 cards each go to a store and an episode reads only the stores it is given, so
parallel episodes in one browser never see each other. Real use binds no target and reads `default`; replay then
runs in the most recent tab on the card's origin.

**Recording windows and notes.** `recall/record {note}` turns the evidence since the last bind/record of the bound
page (and pages it opened) into cards. In eval the note is what the harness passes today (`task.intent` for oracle
recordings; `chain.recorder_note` for chain step 1). In real use the daemon would cut windows itself (per tab and
origin, closed by idle or leaving the origin) and build the note from page titles and clicked labels
(`interactions` + `correlations`), which is what `recall-parity.md` P0-2 asks for anyway.

**Reproducibility (owner's direction).** The public eval stays: fresh local sites, stores built only from oracle /
agent runs inside the eval, no simulated GB history. The daemon DB is per run (temp dir), card stores per episode.
Real history is used only for showcase demos, through the same daemon.

### Where each current capability lives

| Capability (today in Python) | New home | Notes |
|---|---|---|
| Capture XHR/fetch, form POSTs, query GETs, page HTML (`Recorder._on_finished`) | daemon `network-inspector.js` → `recall.db`; `knowledge/card-source.js` selects the same entries/pages | PRG and post-data fixes were required |
| Redirect landing notice (`landings`) | `card-source.js`: next hop with the same CDP requestId; `cards.notice()` | |
| Path templating, typed params, slugs from `note`/links, required/default inference (`build_cards`, `_mark`) | `knowledge/cards.js` (port) | byte parity tested |
| CSRF detection + source (meta / input / cookie) | `cards.js csrfSource` over stored HTML and live cookies (`Network.getAllCookies` at record time) | |
| `<select>` allowed values | `cards.js mark()` from stored forms | |
| Success check (status, redirect pattern, notice template, JSON bools/keys) | built in `cards.js`, checked in `daemon/recall-replay.js` | |
| Card text ≤1200 chars, BM25 top-5 lookup | `cards.js renderCard / bm25Lookup`; `recall-service.js` per store | ~2 ms per lookup on 67 cards; move to FTS5 `bm25()` for large real stores |
| Replay in page: CSRF re-read, live form values, fetch, origin rebase, param validation, options check | `daemon/recall-replay.js` over the bound page's CDP session (`Runtime.evaluate`) | in-page JS shared byte-for-byte (`daemon/replay-page-js.js`, generated from the harness) |
| Response as page text (scratch iframe render with snapshot rules), id dropping (`keep_ids`), clipping 800 / `max_resp_get` | `recall-replay.js` (`RENDER_JS` + `PAGE_JS`) | `recall/bind` takes the harness's `max_resp_get` (default 3000) |
| Store, latest-wins, sites list in "no cards" message | `recall_cards` + `RecallService` | |
| Replay counters (`n_replays`, `n_replay_failures`) | harness counts from the output (or `recall/stats`) | |
| `browser_*` snapshot/click/type/select | stay in the harness (Playwright) | `PAGE_JS` should get one source of truth shared by both |

Compactness: outputs are unchanged, so the context cost is unchanged (card ≤ ~300 tokens, top-5 lookup ≤ ~1.5k
tokens, write replay ≤ 800 chars, GET replay ≤ `max_resp_get`). The verbose history tools stay off the model's tool
list (`tools/list` returns only the two recall tools unless `?tools=all`). A session/cookie status tool is not added
to the model contract: it would be a new behaviour to train (the `logged_out` store profile in
`env-metrics-proposal.md` §2). It can be a harness-only `recall/status` first.

---

## 3. Prototype and measurements

Built on `halo-integration` (commit list in §5): `knowledge/cards.js` + `pyfmt.js` (Python-compatible `json.dumps`,
`repr`, `urlencode`), `knowledge/card-source.js`, `daemon/recall-replay.js`, `daemon/replay-page-js.js`,
`daemon/recall-service.js`, `mcp/http.js`, schema `recall_cards`, the capture fixes, `test/recall-cards.test.js`
with golden fixtures from the Python recorder.

`recall_bridge/parity.py`, per v2 template (one instance): Chromium A (no debugging port, baseline) and Chromium B
(`--remote-debugging-port`, daemon attached, `captureIncognito`, dedupe windows 0). For each task:
1. oracle-run the sibling on a fresh instance in A (baseline time) and in B with **both** recorders on the same run
   (harness `Recorder` on Playwright events, daemon over CDP; `recall/bind` before the first navigation,
   `recall/record(note=intent)` after); same for the task's own instance (a second parity sample);
2. compare cards (ids, JSON, rendered text);
3. replay the recorded write requests on fresh instances of the task, once through the harness `replay()` in
   Playwright and once through MCP `recall_replay`, and grade both instances with the task grader:
   *new params* = the sibling's requests with sibling values swapped for the task's (a naive positional map), and
   *self* = the task's own requests with recorded values. Compare the tool output strings (ports normalised).

| | test split (13) | train split (27) |
|---|---|---|
| cards (harness / daemon) | 67 / 67 | 112 / 112 |
| identical card JSON / identical card text | 67 / 67 | 111 / 111 |
| replay calls with identical output | 144 / 144 | 315 / 320 (5 differ only in a post timestamp, `15:00:44` vs `15:00:45`) |
| self replay solves the task (harness / MCP) | 12 / 12 (the 13th is a question task, no writes) | 21 / 21 (the other 6 are question tasks or runs without writes) |
| new-params replay solves the task (harness / MCP) | 1 / 1, mean partial grade 0.36 / 0.36 | 3 / 3, mean partial 0.37 / 0.37 |
| oracle time per step: baseline → daemon (full capture) | 53.3 ms → 57.9 ms (+8.5%) | 59.6 ms → 62.2 ms (+4.3%) |
| `recall/record` (flush + build cards), median | 19 ms | 14 ms |
| one replay, median (harness in-process / MCP over HTTP+CDP) | 25.5 ms / 28.6 ms | 19.2 ms / 26.5 ms |

Network-only capture profile (AX snapshots, interaction logging, WebSockets, knowledge extractor off), test split:
cards 67/67 identical, replays 144/144 identical, oracle 56.1 → 58.7 ms per step (+4.7%), record 18 ms, replay median 26.6 / 34.0 ms (harness / MCP). The difference to the full profile is within run-to-run noise at this load (headless, one episode at a time); it should matter more under concurrency, where AX snapshots were seen timing out.

`recall_lookup` over MCP-side store: 2.1 ms per call (67 cards, BM25 in JS).

Reading the numbers. The new-params task success is low for both paths for the same reason: the naive
sibling→task value map cannot know that the task has a different set of targets (e.g. 4 forums instead of 5, other
issue ids); per call the replays with new values pass their success checks (e.g. `check_passed: True … Subscribed
to f/gardening` with a forum id that only the task has). Choosing params is the model's job; what the prototype
shows is that the daemon path does exactly what the harness path does with whatever params it gets. Recording
overhead is small next to model time (an episode turn is seconds); the daemon's own CPU cost grows with AX snapshots,
which time out under load, hence the network profile for training.

The one card difference (train, `shop.wa742.adjust_price`): the daemon marked `price` as `req`, the harness did
not. Cause: the daemon failed to fetch the body of a few document GETs (`capture_success=0`: 10 of 1,872 rows on
train, 4 of 938 on test), because the oracle navigates away before the serialized `Network.getResponseBody` call
runs; with one edit page missing, the new prices were not seen as prefilled values. Fix before switching: fetch
document bodies of the bound pages without waiting in the per-browser queue (or intercept them at the response
stage with `Fetch.enable`). Speed of the model's own actions is far slower than the oracle's, so this is rarer in
real episodes, but it must be zero for parity.

DB size: 5.3 MB for 13 templates × (2 oracle runs + 4 replay runs) with full capture.

---

## 4. Switch-over plan

| Step | Files | Change | Test |
|---|---|---|---|
| 1 | `recall_agent/harness/recall_client.py` (new, from `recall_bridge/mcp_client.py`) | `RecallMCP` session client (bind/record/call), `Daemon` launcher (per-run temp DB, free ports, `network` profile) | unit test against a daemon on a local site |
| 2 | `harness/browser.py` | `BrowserPool.start` launches Chromium with `--remote-debugging-port=<free>` and starts one daemon; `new_session` returns the page's `target_id`; snapshot JS loaded from the shared in-page JS file (one source) | existing browser tests |
| 3 | `harness/tools.py` | `ToolEnv(session, recall: RecallMCP, sites)`; `recall_lookup` / `recall_replay` call MCP; counters from outputs. Output strings unchanged | new `tests/test_recall_mcp.py`: a recorded oracle run gives identical `ToolEnv` outputs through MCP and through the old path (port `parity.py`, marked slow) |
| 4 | `eval.py` | `record_sibling` / `record_library`: bind(write_store) + oracle + record(note); `run_task`: bind(target, sites, stores=[library, sibling]); chain mode: step 1 write_store = chain store + record(recorder_note), step 2 stores = [chain store] | warm/chain smoke with the oracle as agent |
| 5 | `datagen/collect.py`, `build_sft.py`, `build_grpo.py` | same store flow; trajectories unchanged in format | regenerate a small SFT set, diff against the old one |
| 6 | `browser-recall` | fix the lost document bodies (§3); run the golden test in CI; fix or retire the stale phase2/phase8 tests; split the `npm test` runner so one hanging file cannot block it | `npm test` |
| 7 | remove `harness/recorder.py`, `harness/replay.py` | after one full eval shows identical rows (success, tool outputs) on a fixed seed | the full eval |
| 8 | real use (`demo/bridge`, extension) | point the demo at the daemon's MCP; extension relay (below) | manual demo |

Effort: steps 1-4 about 2 days, step 5 half a day, step 6 half a day, step 7 a full-eval run, real-use relay 2-3
days. Total about 5-6 working days, of which ~3 are on the critical path for training/eval.

### Risks

- **Brave's "Allow remote debugging?" dialog.** The daemon on the everyday Brave needs remote debugging on and a
  click per connection (daemon or browser restart). It holds one persistent connection and already backs off to
  avoid repeated dialogs, but it is not unattended. Chromium 136+ also ignores `--remote-debugging-port` on the
  default profile. **browser-recall has no extension mode today.** It can get one cheaply because the extension
  `chrome.debugger` API speaks the same CDP: a small MV3 extension attaches `chrome.debugger` to tabs on opted-in
  origins and relays commands/events to the daemon over a localhost WebSocket; a `RelayCdpClient` in place of the
  WebSocket `CdpClient` lets `TargetSessionManager` and all capture modules run unchanged, and replay's
  `Runtime.evaluate` goes back through `chrome.debugger.sendCommand`. Cost: Chrome shows the "… started debugging
  this browser" bar while attached. A bar-free variant is the demo's `webRequest` + MAIN-world `hook.js` capture
  writing the same tables (loses document response bodies, which then come from a content script) with replay
  through `chrome.scripting`. Estimate 2-3 days for the relay, +1-2 for the bar-free capture.
- **Two implementations until step 7.** The golden test pins the JS port to `recorder.py`; regenerate fixtures
  (`gen_golden.py`) whenever the recorder changes and keep the window short.
- **Attach race.** Pages created by the agent (popups, `target=_blank`) attach after creation and can lose their
  first request; the bound page is safe because `recall/bind` waits. Training rarely opens new tabs.
- **Concurrency.** One daemon per Chromium serves all parallel episodes (bind isolates them); its body fetches are
  serialized per browser, which could become the bottleneck at c=16. Measure at the production concurrency; if
  needed run one Chromium+daemon per worker.
- **Captures the harness did not have.** Content-hash body dedupe, JSON pruning (50 items, depth 6) and HTML
  `<script>` stripping change stored bodies. No card differed in 40 templates, but a site with CSRF tokens in inline
  scripts would lose that source (the harness only reads meta/input/cookie today, so no regression).
- **Determinism of eval numbers.** Overhead adds ~5-10% to browser-action time; the turn budget is unaffected
  (wall time is not a success criterion).

---

## 5. Branch contents (`halo-integration`)

`d4cc8d4` recall layer (cards, card source, replay, service, MCP HTTP, capture fixes, tests);
`ae52c32` adds the golden fixtures (10 oracle runs, 19 cards) and the `max_resp_get` bind option.
Run the prototype: `cd halo/recall_bridge && uv run --project ../recall_agent python parity.py --split test`
(results in `recall_bridge/results/`).
