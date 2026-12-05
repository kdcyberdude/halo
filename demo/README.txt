Recall Agent demo: Chrome/Brave side-panel extension + local bridge
===================================================================

extension/   Manifest V3, plain JS, no build step. Side panel with a voice button, a text box, a live transcript, a
             tool feed (blue = browser, green = replay) and a "time saved" counter. Acts on your current tab with
             chrome.scripting. The background worker records normal browsing all the time (panel open or closed):
             redacted request entries in chrome.storage.local per origin (redact.js: no cookies, auth headers,
             passwords or tokens; login/auth pages skipped). Gear menu: pause, allow/deny lists (banking, payments,
             health, sign-in sites denied by default), export cards as JSON, forget.
             recall_js.js is GENERATED from the eval harness (bridge/gen_recall_js.py): same snapshot and replay JS.
bridge/      FastAPI + WebSocket. Runs the eval harness agent loop (recall_agent.harness: prompt, tools, compaction,
             python recall backend = recorder.py + replay.py) against an OpenAI-compatible model and asks the panel to
             carry out each tool call. Builds cards from task traffic and from browsing entries.

1. Start a model (OpenAI-compatible, e.g. vLLM serving Inkling 2 Mini), then the bridge:
     cd demo/bridge
     RECALL_BASE_URL=http://127.0.0.1:8000/v1 RECALL_MODEL=inkling-2-mini RECALL_API_KEY=EMPTY uv run python server.py
   It listens on ws://127.0.0.1:8765/ws (change with BRIDGE_HOST / BRIDGE_PORT); only extension pages may connect.
   Other env: RECALL_MAX_TURNS (30), RECALL_MAX_TOKENS, RECALL_EXTRA_BODY (JSON), RECALL_HARNESS (as for the eval).
   Voice in Brave (no Web Speech service there): STT_BASE_URL / STT_MODEL / STT_API_KEY for an OpenAI-compatible
   /audio/transcriptions endpoint, e.g. STT_BASE_URL=https://api.mistral.ai/v1 STT_MODEL=voxtral-mini-latest.

2. Load the extension: chrome://extensions (or brave://extensions) > Developer mode > Load unpacked > demo/extension.
   Click the toolbar icon to open the side panel. The green dot means the bridge is connected. The gear menu sets
   the bridge URL and can clear remembered requests.

3. Optional sample site: start the RecallBench shop and log in as admin / password:
     cd recall_agent && uv run python -c "from recall_agent.sites.server import start_sites; import time; print(start_sites(0)); time.sleep(1e9)"
   Open http://127.0.0.1:8100/admin and try "Add the comment 'Expedite shipping' to order #<id>" twice with
   different orders. The first run clicks; the second shows a RECALLED replay and the time and tool calls saved.

Microphone: side panels cannot show the permission prompt. On the first "not allowed" error the panel opens a tab
that asks for the microphone; allow it there and press the mic again. You can always type instead.

Safety: clicks, Enter-submits, page opens and replays that look like buy/checkout/pay/delete/remove/send/message/
transfer/refund/cancel stop and ask in the panel (Allow / Deny). For replays the check reads the method (DELETE always
asks), URL pattern, param names, GraphQL operation / JSON-RPC method and the values sent, split into words
(camelCase too), and a card only replays on the origin of the tab. Deny or no answer in 3 minutes: not done.

After changing recall_agent/harness/browser.py or browser-recall/daemon/replay-page-js.json:
     cd demo/bridge && uv run python gen_recall_js.py     (tests/test_units.py fails until you do)

Test (shop site + headless Chromium with the unpacked extension + bridge with a scripted model):
     cd demo/bridge && uv run pytest -q
