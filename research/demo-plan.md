# Demo plan: Recall Agent in the owner's Brave (Dec 5, 2026)

## Install (about 1 minute; the owner does this)

1. Start the bridge in a terminal (model = any OpenAI-compatible endpoint; Inkling Mini on the 5090 box shown):
   ```
   cd ~/Desktop/proj/halo/demo/bridge
   RECALL_BASE_URL=http://192.168.195.233:30000/v1 RECALL_MODEL=mini RECALL_API_KEY=EMPTY \
   STT_BASE_URL=https://api.mistral.ai/v1 STT_MODEL=voxtral-mini-latest STT_API_KEY=$MISTRAL_API_KEY \
   uv run python server.py
   ```
   (`set -a; source ~/Desktop/proj/halo/.env; set +a` first gives the keys. The STT line is only for the mic: Brave has
   no Web Speech service, so the bridge transcribes. Typing always works.)
2. In Brave open `brave://extensions`, turn on **Developer mode** (top right), click **Load unpacked**, choose
   `~/Desktop/proj/halo/demo/extension`.
3. Pin **Recall Agent** from the puzzle-piece menu and click it: the side panel opens. Green dot = bridge connected.
4. First mic use: the panel opens a tab asking for the microphone; allow it, close the tab, press the mic again.
5. Optional: gear menu → check the deny list, add sites to never record, or switch to "only the allow list".

From then on, leave it loaded. It records request patterns of normal browsing (also with the panel closed). The red
**● rec** button in the panel pauses it (toolbar badge shows "off"). After the 10 days: gear → **Export cards (JSON)**.

## What it records, and what it never stores

- Per site origin, in `chrome.storage.local`: up to 150 redacted request entries (newest 3 per endpoint shape), 300
  origins, ~7 MB total; least recently seen sites go first.
- Never stored: cookies, Authorization / API-key headers (only content-type, accept, x-requested-with and CSRF header
  *names* are kept), passwords, tokens. Requests to login/auth/session/password/token/2FA/OAuth paths and any request
  with a password field are dropped. Secret-named or token-shaped values in URLs and bodies become `[redacted]`. JSON
  responses are cut to their first keys and booleans (all a card's success check uses). Referers keep the path only.
- Default deny: banking, brokers, crypto, PayPal/Stripe/Klarna and other payment and billing hosts, health, medical,
  insurance, government/tax, Google/Apple/Microsoft account pages, Okta/Auth0, password managers.
- Proven by `test_passive_recording_never_stores_secrets` (17 planted secrets in cookies, headers, URL, form, JSON,
  XHR, responses, login and password-change requests: none in storage or in the cards built from it).

## How the demo works

- **Task (panel):** the bridge runs the eval harness loop (same system prompt, tools, compaction, harness config,
  python recall backend). First visit: the model drives the tab (blue rows). The traffic becomes cards, noted like the
  eval's chain steps. Next similar task: `recall_lookup` → `recall_replay` (green rows, RECALLED badge), done.
- **By hand, then by voice:** anything the owner did while browsing is already a card ("seen while browsing"); the
  first spoken request can replay it, and the panel credits the owner's own time on that page as the baseline.
- **Counter:** header shows total time saved (first run, or by-hand time, minus replay time), kept across sessions.
- Measured on RecallBench shop, headless, Qwen3-30B-A3B via Nebius: first run 4 tool calls, 3 browser actions,
  7.5 s; the two repeats 1 replay each, 2.4–3.1 s (the replay itself 172 ms; the rest is model time). Inkling Mini on
  the 5090 with DSpark should be in the same range; measure before quoting.

## Demo scenarios (safe: read-only, or reversible on the owner's own accounts)

Ranking by the owner's actual browsing could not be done: macOS privacy protection blocked reading Brave's History
file from this session (see Blockers). Order below is by expected wow and safety. Re-rank after a week of recording
with gear → Export (the export lists entries per origin).

| # | Site / task | First visit (browse) | Repeat (replay) | Expected speedup | Risks |
|---|---|---|---|---|---|
| 1 | **GitHub: star / unstar a repo** | Owner stars `kdcyberdude/browser-recall` by hand (or the agent opens the repo and clicks Star). Card: `POST /{owner}/{repo}/star` with `authenticity_token` from the page form. | "Star huggingface/transformers" → 1 replay, CSRF read fresh from the repo page. Then "unstar it" (separate `/unstar` card, record once). | ~8–15 s of clicking → ~1 s replay + model turn | Needs the target repo page open for a fresh token (replay opens the card's page first). Undo = unstar. |
| 2 | **GitHub: label an issue on the owner's repo** | Add label `demo` to issue #1 of a private scratch repo. | "Label issues #2 and #3 as demo" → 2 replays in one turn. | 20–30 s → 2–3 s | GitHub may use GraphQL/`/_graphql` with persisted query ids; if the id rotates, replay fails and the agent falls back to the browser. "Remove label" asks for confirmation (word "remove"). |
| 3 | **GitHub: search issues** | Search `is:open label:bug` in a repo. | "Open bugs mentioning timeout in halo" → GET replay with new `q`, answer read from the response. | 10 s → ~1 s | Read-only. Large result pages are clipped to the harness GET limit (3000 chars). |
| 4 | **Hugging Face Hub: like a model / list your models** | Like `thinkingmachines/Inkling-2-Mini` by hand; open the owner's models page with a sort. | "Like the GLM-5.3 model" / "Which of my models were updated this week?" | 10 s → ~1 s | HF API calls are JSON with a CSRF header; reversible (unlike). Avoid anything in Settings (tokens are denied as auth paths anyway). |
| 5 | **Gmail: search and label** | Search `from:modal.com` and apply label "infra" to a thread. | "Label the latest Brev email as infra" | 15 s → 2 s if the endpoint replays | Gmail's internal endpoints use per-session ids (`ik`, `at` tokens) and batched protobuf-ish bodies: likely not replayable; then the agent drives the page (still a valid "falls back to browser" shot). Never send, reply or delete: all gated. Search only on camera. |
| 6 | **Google Calendar: what's on Thursday** | Open week view, go to next week. | "What's on my calendar next Thursday?" → GET replay or page read. | 10 s → 2 s | Read-only. Calendar JSON endpoints carry session params (redacted in storage; replay uses the live page). Do not create events on camera unless deleted after (delete asks). |
| 7 | **RecallBench shop (fallback, fully controlled)** | "Add the comment 'Expedite shipping' to order #7303" by agent. | Two more orders by voice, each ~2.5 s with one replay. | 7.5 s → 2.5 s (measured) | None: local sim. Use if a live site misbehaves during recording. |
| 8 | **RecallBench shop: risky action stops** | Owner cancels an order by hand. | "Cancel order #7309" → replay asks Allow/Deny; Deny → nothing changes. | — (safety shot) | None: local sim. Shows the gate cannot be bypassed via replay. |
| 9 | **Hacker News / Reddit: upvote or save** | Save a post by hand. | "Save the top post about Inkling" | 10 s → 1 s | Reversible (unsave). Rate limits on repeated votes; do only one or two. |

Top 3 for the video: **#1 GitHub star/unstar** (universally understood, reversible, form POST with CSRF that the
harness already handles), **#2 GitHub labels in a batch** (shows "several replays in one turn"), **#7/#8 shop** as the
controlled closer (time-saved counter climbing, then a blocked cancel).

## Shot list (2–3 minutes)

1. **0:00–0:15 Hook.** Brave with the side panel. Voiceover: "Agents click through the web like it's 2005. Ours learns
   a site once, then calls it directly." Counter shows 0 s saved.
2. **0:15–0:45 First visit.** Voice: "Star the browser-recall repo." Blue rows stream (open, look, click). ~10 s.
   Summary: "Learned 1 new endpoint card for this site."
3. **0:45–1:10 Repeat by voice.** "Now star huggingface/transformers." One green REPLAY row with RECALLED badge,
   ~1 s plus model turn; page refresh shows the star. Counter jumps.
4. **1:10–1:35 Batch.** "Label issues 2, 3 and 4 as demo" → three green replays in one turn. Cut to the issues list.
5. **1:35–1:55 Learned from normal browsing.** Text overlay: "Recorded while I browsed with the panel closed." A task
   on something done by hand yesterday replays at once; summary says "by hand while browsing: ~14 s".
6. **1:55–2:15 Safety.** "Cancel order 7309" (shop) → amber Allow/Deny card → Deny → "not done". Then gear menu:
   pause button, deny list, "never stored: cookies, auth headers, passwords, tokens".
7. **2:15–2:40 Numbers.** Overlay from logged eval runs only (pitch.md rules): tool calls, tokens, seconds first visit
   vs with recordings. Close on the counter.

Record each segment separately; reset stars/labels between takes (unstar, remove label: the latter asks Allow).

## What could go wrong

| Risk | Where it bites | Mitigation in place / to do |
|---|---|---|
| CSRF tokens | Form posts (GitHub `authenticity_token`), JSON APIs with `X-CSRF-Token` | Replay reads a fresh token from the live page each time (harness `TOKEN_JS`); passive entries keep where the token lives (`csrf_src`: meta/input/cookie) but never its value. Per-form tokens (GitHub binds tokens to the form action) may need the card's page open: replay navigates there first. |
| Expiring session / tokens | Logged out, rotated session | Replays run inside the tab with live cookies; if logged out the replay fails (`check_passed: False`) and the agent falls back or says so. The owner signs in; the agent never types passwords. |
| Changed DOM / endpoints | Site redesign, renamed params, GraphQL persisted-query ids rotating | Replay failure → browser fallback (system prompt rule 2); new traffic records a fresh card with the same id. |
| Rate limits / abuse detection | Many replays fast (stars, votes) | Demo does 1–3 replays per site; no loops. The bridge never retries a write by itself. |
| Recording on login pages | Passwords, OTPs, OAuth codes | Auth paths and hosts dropped, password fields drop the whole request, identity providers on the deny list, token-shaped values redacted, final scan drops any entry still holding a token pattern. |
| Sensitive sites | Banking, health, payments | Default deny list (deny wins over allow); allow-list mode; pause button. |
| Personal data in stored entries | Search queries, names in request bodies | Stays in the owner's browser storage; responses are cut to keys/booleans; export is a local file the owner chooses to share. Review the export before putting anything in the repo (never commit it). |
| Irreversible action by replay | A recorded cancel/delete/send replayed with new params | Gate checks method (DELETE always), URL, params, GraphQL op names, values; e2e test proves a recorded cancel replayed on another order waits and Deny leaves it unchanged. Cards only replay on the tab's own origin. |
| Gate false negatives | Icon-only buttons, obscure endpoint names (`/api/x/do`) | Gate reads live element text, aria-label, title, href and form action. Residual risk: an endpoint with no telling words. On camera, only use the scenarios above. |
| Gate false positives | "Remove label", Gmail "messages" writes | Ask is cheap; reads (GET) are only checked for verbs, so `/messages?q=` searches pass. |
| Malicious page drives the agent | A web page connecting to the bridge websocket | The bridge only accepts extension origins (`chrome-extension://`); it listens on 127.0.0.1. Page text reaching the model is a prompt-injection surface: the confirm gate is the backstop. |
| Brave specifics | No Web Speech service; Shields blocking hooks | Mic falls back to recorded clip + bridge STT (Voxtral tested). Hooks run in the page's main world at document_start; if Shields breaks a site, pause recording for it via the deny list. |
| Service worker restarts | Entries in flight lost when MV3 worker sleeps | Webrequest events wake it; at most one request's entry is lost. Not a correctness issue. |
| Storage full | 10 MB extension quota | Caps and LRU eviction at ~7 MB; usage shown in the gear menu. |
| Model behaviour | Small model forgets `done`, answers in text | Same harness as the eval, so the same failure modes; Qwen3-30B in the smoke run wrote "done" as text twice (harness reported "no tool call in 3 turns" though the work was done). Inkling's tool parser should be checked on the demo prompts before recording. |
| Bridge/model offline | 5090 box down | Green/red dot; tasks refuse with a clear message; recording continues without the bridge. |
