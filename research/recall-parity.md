# Recall parity audit: harness A vs browser-recall B (and the demo)

Date: 2026-12-04. Read-only audit. Files:
- A: `recall_agent/recall_agent/harness/{recorder,replay,tools,agent,browser}.py`, used by `recall_agent/eval.py`
- B: `browser-recall/{daemon,knowledge,mcp,storage}` (Node, CDP daemon + MCP over stdio)
- Demo: `demo/extension` (MV3 side panel) + `demo/bridge/server.py` (reuses A unchanged)

**Main finding.** B and A have no tool names, argument shapes, card text or result format in common. A model
trained on A cannot use B's MCP. The demo is already "A against the user's real browser": it reuses A's
`TOOLS`, `run_episode`, `Recorder.build_cards`, `render_card` and replay JS, and runs them in the live tab through
the extension. Converge on A's contract, with the extension as the runtime. Use B, if at all, as a passive
history store that feeds A-format cards. B's CDP capture cannot run unattended on the everyday Brave, because
Brave shows an "Allow remote debugging?" prompt on every connection (see memory note `brave-cdp-control`).

---

## 1. Tool-interface parity

| Aspect | A (trained) | B (MCP) |
|---|---|---|
| Tools | `browser_open/click/type/select/snapshot`, `recall_lookup`, `recall_replay`, `python`, `done` | `get_current_context`, `get_page_state`, `get_api_schema`, `get_domain_knowledge`, `get_dom_diff`, `get_recent_interactions`, `search_history`, `get_cookies`, `replay_api_call`. No browser actions, no python, no done |
| Lookup args | `recall_lookup(site: str name e.g. "shop", intent: str)` | `get_api_schema(domain: hostname, path_pattern?: exact match, include_examples?: bool)`. Takes no intent |
| Lookup semantics | BM25 over method, path words, effect (includes the recorded task intent), param names and string examples. Returns top 5 | Up to 50 endpoints sorted by `call_count DESC`. No ranking and no intent text. Each endpoint carries up to 3 raw examples (1-2 KB each), so output can run to tens of KB |
| Card id | string `"{site}-{sha1[:6]}"` | integer `api_endpoints.id` |
| Card text | about 300 tokens of plain text. `card ID: METHOD /orders/{order_id}/comments (form body)` / `params: name(source,type[,req][,slot=X],e.g. 'v'); …` / `csrf: body _csrf <- input[name="_csrf"] (auto-refreshed on replay)` / `effect: form POST from page /admin/orders/{order_id}; recorded for: "<intent>"` / `check: {"status":302,"redirect":"/admin/orders/{order_id}"}` | Pretty JSON: `{id, method, path_pattern:"/orders/:id/comments", call_count, auth_pattern, first/last_seen_at, request_schema (JSON Schema, JSON bodies only), response_schema, examples[]}` |
| Path params | named per segment: `{order_id}`, `{user_id}`, slot names | every dynamic segment is `:id`. Two ids in one path cannot get different values, because the regex replace with the `g` flag fills both |
| Query / form fields | listed one by one as params (`source` = query, form or json) | query is dropped from the pattern and the schema. Form-urlencoded and multipart bodies give no schema (only JSON is parsed) |
| Replay args | `recall_replay(card_id, params: {flat name or slot -> value})`. Unknown param gives an error listing the valid names. A missing `req` param gives an error. Unset params fall back to the recorded example | `replay_api_call(endpoint_id, path_params, query_params, body (sent as JSON), extra_headers)` |
| Replay execution | `fetch` inside the live page: real cookies (HttpOnly too), real Origin/Referer/UA. The CSRF token is re-read from meta, input or cookie, navigating to `card.page` if needed. Redirects are followed | Node `https.request` from the daemon. Uses the cookie header from the last cookie snapshot (may be stale), UA `recall-mcp/1.0`, `https://` hardcoded and the port dropped (so localhost sites fail), no CSRF, redirects not followed. POST/PUT/DELETE are blocked unless the env var `RECALL_REPLAY_ALLOW_MUTATIONS=true` is set. The config flag has no effect because `mcp/server.js` calls `handleActionTool` without `config` |
| Replay result | `status: 302  check_passed: True  final_url: …  csrf_refreshed: True\nresponse: <≤800 chars of text; HTML reduced to <main> text>`, or `error: …` | JSON `{endpoint:{method,url}, status_code, headers, body (≤8 KB raw), body_truncated}`, or `{error}`. Has no check_passed, final_url or csrf_refreshed |

**A-trained model on B, what breaks:** it calls `recall_lookup`/`recall_replay`, which are unknown tools. It passes
flat `params`, but B wants them split by location. It relies on `check_passed` to decide whether to fall back to
the browser, but B has no check and no browser tools to fall back to. It never sends a CSRF token, because A
does that for it, so B's POSTs fail on CSRF-protected sites. Its card ids are strings and B's are integers. It
expects short card text, and B's JSON with examples overflows the 40 K-char context compaction budget.

**B-style model on A, what breaks:** it would send `endpoint_id`, `path_params` and `body`, which A rejects
(`additionalProperties: false`). It would try `get_cookies`/`extra_headers`, which A does not have. It would
expect `:id` patterns and JSON Schema.

**Demo vs A, which are nominally identical.** These real-use differences remain:
- **No slots.** Training builds cards with `slots=task.params` (`eval.py:48,89`), so cards carry `req` and
  `slot=` and slugs are templated. The bridge calls `build_cards(note=text)` with no slots. In real use, query
  and body params are never `req`, `slot=` never appears, and non-ID path segments (usernames, repo slugs) stay
  hard-coded. This is a train/serve shift. It is also a safety issue: if the model omits a param, replay quietly
  sends the old recorded example value.
- `site` is a name (`shop`) in training and the netloc (`127.0.0.1:8100`) in the demo. The bridge overrides the
  `site` arg, so only card-id prefixes and the prompt differ. The training prompt also adds
  `You have at most N turns.`
- The demo adds a `blocked: the user declined…` tool output that training never shows.
- The demo store keeps the first recording per card id (`store_cards`). A's `INSERT OR REPLACE` keeps the latest.

## 2. Recording parity

| | A (Playwright `requestfinished`) | Demo extension (webRequest + MAIN-world hooks) | B (CDP `Network.*`) |
|---|---|---|---|
| When | every agent episode (eval, datagen) | only between `rec_start` and `rec_collect`, that is, only while the agent runs a task. The user's own browsing is not recorded | always, for all tabs and iframes (incognito off) |
| What becomes an endpoint | xhr/fetch, document non-GET, document GET with a query. Plain page GETs are kept only as HTML (for finding the CSRF source) | same filter in `build_cards`. Requests from other netlocs (for example `api.` subdomains) are **dropped** | XHR, Fetch, Document (**all** page GETs), WebSocket, EventSource. Static assets and **tracker substrings in the full URL** are excluded (`rum`, `ping`, `collect`, `metrics`, `segment`, `tracking` also match `forum`, `shopping`, `collections`, order tracking…) |
| Form POST + 302 (PRG) | recorded per hop, so `success.redirect` is set | recorded (`onBeforeRedirect` closes the hop) | **lost**. `_onRequestWillBeSent` ignores `redirectResponse` and overwrites the POST with the redirected GET under the same requestId |
| Request body | `post_data`. JSON dict, urlencoded, or multipart via regex (sent back as urlencoded). Top-level JSON arrays become `{}` | webRequest `formData`/raw, hooks for fetch/XHR, `submit` listener as fallback. FormData is turned into urlencoded and file fields are dropped | `request.postData` only. `Network.getRequestPostData` is never called, so large and multipart bodies are missing |
| Templating | ID_RE (digits, hex ≥8 with a digit, uuid) or a slot value, giving `{prev_singular}_id` or `{slot}`. Query and body fields are params | same as A, without slots | `:id` for numeric, uuid, hex ≥7, slug containing `[-_][0-9a-f]{4,}` (false positives such as `add-feed`), base64-like. No field-level params |
| CSRF | detected by field or header name (`csrf\|xsrf\|authenticity\|form_key\|^_token$`). The source (meta, input or `cookie:X`) is found in recent HTML or the cookie jar, and refreshed on replay. The cookie match is an exact string, so quoted cookie values (reportedly LinkedIn's `JSESSIONID`) will not match | same code | none. Only `auth_pattern` (bearer, basic, api-key, cookie) |
| Auth on replay | live page context | live page context | cookie-snapshot header plus the most recent `Authorization` header from history |
| Dedupe / identity | id = sha1(method, pattern, sorted param **names**), latest wins. **All GraphQL operations on one URL collapse into one card** (same names: `operationName, variables, query`). Nested `variables` is one opaque `object` param | same | UNIQUE(domain, method, path_pattern), schemas unioned, 3 examples kept. GraphQL collapses here too |
| Success check | status, redirect pattern, boolean JSON fields, top-level keys | same | none |

**What only B records:** your own passive browsing (A and the demo record only agent runs), WebSockets and SSE,
cross-domain APIs, iframes, interactions with their correlations (which click caused which request; this could fill
A's `effect` with something like `click "Add comment"`), AX snapshots and diffs, cookie history.

**What only A records:** PRG form POSTs (because of B's bug), query and form fields as params, CSRF provenance,
slot names, success checks, the referring page (`card.page`, used to refresh CSRF), and the task intent.

## 3. Real-browser feasibility

- **Playwright `connect_over_cdp` against the everyday Brave: not viable unattended.** It needs a remote-debugging
  endpoint, and every connection triggers the "Allow remote debugging?" prompt, which you rejected. Recent
  Chromium (136+) also ignores `--remote-debugging-port` on the default profile directory, so you would need a
  separate profile, which you also rejected. **The same blocker applies to B's daemon.** Its README says it
  "detects DevToolsActivePort automatically", but that file exists only when remote debugging is on.
- **AppleScript (`tools/brave_as.py`).** It can run any JS in a tab once "Allow JavaScript from Apple Events" is
  on, so it can run all of A's in-page pieces: `_SNAPSHOT_JS`, click, fill, `_TOKEN_JS`, `_FETCH_JS`. It
  **cannot observe network traffic.** Recording would mean re-injecting `hook.js` after each load, which misses
  the first requests and document POST bodies (except through a submit listener). It is also slow: one osascript
  call plus 0.3 s polling per action. Good as an executor fallback. Not good as the recorder.
- **Extension (`demo/extension`): viable today, and the smallest path.** It runs in the logged-in Brave, needs no
  CDP and shows no prompt. `chrome.webRequest` sees every request and redirect, and the MAIN-world `hook.js`
  captures fetch/XHR bodies and responses. `chrome.scripting` runs byte-identical copies of A's snapshot, token
  and fetch JS. `RemotePage`/`RemoteSession` adapt it to A's `ToolEnv` without changing tools. The trained model
  therefore already sees the same tool schema, card text and replay output. `chrome.debugger` is an optional
  upgrade for CDP-grade capture (document bodies, all frames). It needs no port, but it shows the "is debugging
  this browser" bar.
- **Smallest change for real use with the same format:** (a) make the extension record passively, on origins you
  opt in to, not only during agent tasks, and send the traffic to the bridge's existing `build_cards`;
  (b) infer slots when none are given (§4 P0-2). Everything else already matches.

## 4. Prioritized changes (one card format = A's `render_card` JSON/text, one tool contract = A's `TOOLS`)

| # | File | Change | Effort |
|---|---|---|---|
| P0-1 | `demo/extension/panel.js`, `demo/bridge/server.py` | Passive recording. Keep `rec` on per tab for allow-listed origins. On idle, navigation away or tab close, send `{entries,pages,cookies,origin}` to a new bridge WS/HTTP `ingest` op that calls `build_cards(note=<page title + clicked labels>)` and stores the cards. This also covers popups and new tabs (`rec.tabId` is pinned today) | 1 d |
| P0-2 | `recall_agent/harness/recorder.py` `build_cards` | When `slots` is empty, infer them: query/body values and non-ID path segments that appear verbatim in `note` become `slot=<field name>` and `req`. Also mark visible form text fields `req` (hidden inputs come from `pages` HTML), so a missing param fails loudly instead of reusing an old value. Mirror this in datagen: drop `slots` on about 30% of cards so the model learns from slot-less cards | 0.5 d + regenerate data |
| P0-3 | `recorder.py` card id / `render_card` | Add discriminators to the identity and the card header: the values of `operationName`, `queryId`, `action` and similar fields, so GraphQL and RPC endpoints do not collapse. Flatten `variables.*` into dotted params (`variables.title`) and rebuild them in `replay._replay` | 0.5 d |
| P1-1 | `demo/bridge/server.py` `build_cards` filter | Accept requests to the same registrable domain (for example `api.` subdomains), not only the same netloc. In `replay.py` `_FETCH_JS`/`fetchFn`, use `credentials:'include'` when the URL origin differs from the page origin | 0.5 d |
| P1-2 | `recorder.py` `_csrf_source` | Strip quotes and `ajax:`-style wrappers when matching token values against cookies. Also search inline `<script>` JSON in `pages` | 2 h |
| P1-3 | `browser-recall/daemon/network-inspector.js` | If B stays a recorder: on `requestWillBeSent` with `redirectResponse`, persist the previous hop (method, postData, 3xx, `location`) before overwriting. Match tracker patterns on hostname or whole path segments, not substrings. Call `Network.getRequestPostData` when `hasPostData && !postData` | 0.5 d |
| P1-4 | new `recall_agent/harness/recall_db.py` | Adapter that reads B's `recall.db` (`network_requests` + `network_responses` + Document HTML + `cookies`) into `Recorder.entries`/`pages`, then calls the unchanged `build_cards`. It can use B's `correlations` + `interactions` to set `effect` (`click "Connect" on /in/{user}`). One Python implementation of the card format. Do not port it to JS | 0.5-1 d |
| P2-1 | `browser-recall/mcp/tools/` (new `recall.js`), `mcp/server.js` | If B's MCP must serve the trained model, add `recall_lookup` and `recall_replay` with A's exact JSON schemas and output strings. Replay must run in the page (via the bridge/extension or `brave_as.py js`), **not** through Node `https`. Fix the dead-config bug (pass `config` to `handleActionTool`), the hardcoded `https://` and the lost port | 1 d |
| P2-2 | `demo/bridge/server.py` prompt | Match the training prompt: add `You have at most N turns.` and use a short site name (for example `linkedin`) consistently in the prompt and card ids | 1 h |
| P2-3 | `demo/extension/panel.js` `store_cards` | Match A's store policy (latest recording wins, or merge examples), and keep the `recorded` baseline separately | 1 h |
| P2-4 | `demo/extension` | Optional `chrome.debugger` capture mode for document bodies and iframe POSTs (it shows the debugging bar) | 1 d |

Do not adopt B's `get_api_schema`/`replay_api_call` as the model contract. They have no intent ranking, no
field-level params, no CSRF handling and no success check, and they replay outside the browser.
