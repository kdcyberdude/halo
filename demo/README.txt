DéjàWeb demo: Chrome/Brave overlay extension + local bridge
================================================================

extension/   Manifest V3, plain JS, no build step. A floating overlay (ui.js, closed shadow root, top layer) summoned
             with Alt/Option+Space or the toolbar icon: one input line with a mic, then a small status pill in a
             corner (one line: the outcome, or Allow/Deny for risky actions; click it for the full details page run.html). The engine
             (agent.js, in the background worker) holds the bridge connection and acts on the tab with
             chrome.scripting. The background also records normal browsing all the time: redacted request entries
             in chrome.storage.local per origin (redact.js: no cookies, auth headers, passwords or tokens;
             login/auth pages skipped). Options page (bar's ... menu): pause, allow/deny lists (banking, payments,
             health, sign-in sites denied by default), bridge URL, export cards as JSON, forget. The side panel is
             only a fallback for pages content scripts cannot run on (chrome://, brave://, the Web Store).
             recall_js.js is GENERATED from the eval harness (bridge/gen_recall_js.py): same snapshot and replay JS.
bridge/      FastAPI + WebSocket. Runs the eval harness agent loop (recall_agent.harness: prompt, tools, compaction,
             python recall backend = recorder.py + replay.py) against an OpenAI-compatible model and asks the extension to
             carry out each tool call. Builds cards from task traffic and from browsing entries.

1. Start a model (OpenAI-compatible, e.g. vLLM serving Inkling 2 Mini), then the bridge:
     cd demo/bridge
     RECALL_BASE_URL=http://127.0.0.1:8000/v1 RECALL_MODEL=inkling-2-mini RECALL_API_KEY=EMPTY uv run python server.py
   It listens on ws://127.0.0.1:8765/ws (change with BRIDGE_HOST / BRIDGE_PORT); only extension pages may connect.
   Other env: RECALL_MAX_TURNS (30), RECALL_MAX_TOKENS, RECALL_EXTRA_BODY (JSON), RECALL_HARNESS (as for the eval).
   Voice in Brave (no Web Speech service there): STT_BASE_URL / STT_MODEL / STT_API_KEY for an OpenAI-compatible
   /audio/transcriptions endpoint, e.g. STT_BASE_URL=https://api.mistral.ai/v1 STT_MODEL=voxtral-mini-latest.

2. Load the extension: chrome://extensions (or brave://extensions) > Developer mode > Load unpacked > demo/extension.
   On any page press Alt/Option+Space (or click the toolbar icon). The bar says "offline" when the bridge is not
   connected. Settings (... menu or the extension's options page) set the bridge URL and can clear memory.

3. Optional sample site: start the RecallBench shop and log in as admin / password:
     cd recall_agent && uv run python -c "from recall_agent.sites.server import start_sites; import time; print(start_sites(0)); time.sleep(1e9)"
   Open http://127.0.0.1:8100/admin and try "Add the comment 'Expedite shipping' to order #<id>" twice with
   different orders. Click the status pill to see the tools, outcomes and durations of each run.

Microphone: the page never gets it; an offscreen extension document records, and it cannot show the permission
prompt. On the first "not allowed" error the extension opens a tab
that asks for the microphone; allow it there and press the mic again. You can always type instead.

Safety is always on here. The following actions require confirmation. Clicks, Enter-submits, page opens and replays that look like buy/checkout/pay/delete/remove/send/message/
transfer/refund/cancel stop and ask in the overlay (Allow by click or Cmd/Ctrl+Enter; Esc or Deny declines; plain Enter does nothing). For replays the check reads the method (DELETE always
asks), URL pattern, param names, GraphQL operation / JSON-RPC method and the values sent, split into words
(camelCase too), and a card only replays on the origin of the tab. Deny or no answer in 3 minutes: not done.

After changing recall_agent/harness/browser.py or browser-recall/daemon/replay-page-js.json:
     cd demo/bridge && uv run python gen_recall_js.py     (tests/test_units.py fails until you do)

Test (shop site + headless Chromium with the unpacked extension + bridge with a scripted model):
     cd demo/bridge && uv run pytest -q
