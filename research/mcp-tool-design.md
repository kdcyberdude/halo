# Tool interface design: browser tools + recall MCP

Decision document, 2026-12-04. No code was changed. "Read" marks sources fetched for this document; "via cua-setups" marks sources taken from `research/cua-setups.md` and not re-read. Day estimates are estimates. Examples are illustrative, not captured output.

## 0. Decisions in short

10 tools: 6 browser, 2 recall (MCP), `python`, `done`. browser-recall serves the two recall tools over MCP in training, eval and real use; none of its legacy tools reach the model. The Python loop stays, as an MCP client; pi is not used for eval or training. The eval prompt holds no strategy. Training uses no hints by default. Workflows are scripts written in `python` against two recall functions. Reports say "model steps" and "tool calls", not "turns".

## 1. Model-facing tools

Principles: few tools, prefix namespaces, capped outputs that say what was cut and how to get it, actionable errors, strict schemas (Anthropic, *Writing effective tools for agents*). Refs from an accessibility snapshot and an observation after every action (Playwright MCP, Anthropic browser toolset, browser-use, BrowserGym). A small action set: AgentOccam went from 14.2% to 25.8% on its WebArena dev split by removing actions.

### Browser tools (harness, Playwright; names follow Playwright MCP)

| Tool | Purpose | Output (cap) | Errors | Why it exists |
|---|---|---|---|---|
| `browser_navigate` | load a URL | snapshot | `error: navigation failed: <reason>` | entry point; deep links |
| `browser_navigate_back` | history back | snapshot | `error: no earlier page in this tab` | recover from a wrong page without a URL |
| `browser_snapshot` | read the page | title, url, aria tree with refs; 150 refs and 4,000 chars of text per part | `(part 4 does not exist: this page has 3 parts)` | the only observation; `part` pages long lists |
| `browser_click` | click a ref | snapshot, or changed lines only if the page stayed | `error: ref e12 is not on the current page; call browser_snapshot` | links, buttons, checkboxes |
| `browser_type` | fill a field, optional Enter | as click | same, plus `error: e12 is not a text field` | forms and search |
| `browser_select_option` | choose a dropdown option | as click | `error: no option 'X'; options: A \| B \| C` | selects cannot be typed |

Snapshot example (about 120 tokens here; a full part is about 1.5-2.5k):

```
title: Orders - Shop Admin
url: http://shop.test/admin/orders
- main:
  - heading "Orders" [level=1]
  - textbox "Search orders" [ref=e7]
  - row "1042 Ana Ruiz pending $58.00":
    - link "1042" [ref=e12]: /url: /admin/orders/1042
    - button "Cancel" [ref=e13]
(part 1 of 3: refs 1-150 of 412; browser_snapshot with part=2 shows the next)
```

The recall error strings below exist in the code today; the browser error strings above are the wording to implement.

Left out: scroll (the snapshot covers the whole page), key presses (`submit` covers Enter), tabs, hover, drag, evaluate, screenshot (§8.5).

### Recall tools (browser-recall MCP server)

| Tool | Purpose | Output (cap) | Errors (`isError: true`) | Why it exists |
|---|---|---|---|---|
| `recall_lookup` | find recorded requests for a site | up to 5 cards, each ≤1,200 chars (about 300 tokens) | `no cards recorded for site 'shop'; sites with cards: forum, forge`; `error: missing argument 'site'` | retrieval over what was recorded |
| `recall_replay` | resend one recorded request with new values | one status line plus response text: 800 chars for writes, 3,000 for reads | `error: unknown card_id 'x'`; `error: unknown param 'qty'; card params: [...]`; `error: missing required params: [...] (no request sent)`; `error: status='done' is not an allowed value; use one of [...] (no request sent)`; `error: no live page to replay in (no recorded browser tab)` | the action that replaces UI steps |

```
card shop.orders.cancel: POST /admin/orders/{order_id}/cancel (form body)
params: order_id(path,int,req,e.g. 1042); reason(body,str,one of customer|fraud|stock,e.g. 'customer')
csrf: body form_key <- input (auto-refreshed on replay)
effect: order status -> cancelled
check: {"status":302,"redirect":"/admin/orders/{order_id}","notice":"Order * cancelled"}
```
```
status: 200  check_passed: True  final_url: http://shop.test/admin/orders/1042  csrf_refreshed: True
response: notice: Order 1042 cancelled
```

Both output formats are the ones already parity-tested (`research/browser-recall-integration.md`). `recall_replay` also returns `structuredContent` (`status`, `check_passed`, `final_url`) so the harness stops parsing strings; the model sees the text block, which the spec asks for alongside.

### General tools (harness)

| Tool | Purpose | Output (cap) | Errors | Why it exists |
|---|---|---|---|---|
| `python` | run a script; recall functions predefined | stdout ≤3,000 chars, stderr ≤1,500 | `error: timed out after 60s`; `error: recall_replay call limit (50) reached`; Python traceback (last line) | computation and on-the-spot workflows (§6) |
| `done` | end the task with an answer | `episode finished` | none | explicit stop, as WebArena `stop` and BrowserGym `send_msg_to_user`; unambiguous grading |

## 2. The ten current browser-recall tools

| Tool | Verdict | Reason |
|---|---|---|
| `recall` | n/a | The server's name, not a tool in the code. Its model-facing form is `recall_lookup` + `recall_replay` |
| `get_api_schema` | merge into `recall_lookup`, hide | Same facts as cards, but up to 50 endpoints with raw examples. Beyond Browsing's cost rose 12-14x from API docs in the prompt |
| `get_domain_knowledge` | hide | Generated "workflows" are a saved workflow library by another name |
| `search_history` | hide | Raw response bodies, no redaction, no cap. A later `recall_search` only if traces show lookup misses |
| `get_recent_interactions` | hide, use in the server | Click labels and page titles label the recordings |
| `get_dom_diff` | hide | Browser actions already return the diff |
| `get_page_state` | hide | A stale duplicate of `browser_snapshot` |
| `get_current_context` | hide, harness-only | The demo may use it to seed the user message |
| `get_cookies` | remove from MCP | Returns cookie values. Harness-only `recall/status` (names and expiry, no values) replaces it |
| `replay_api_call` | replace with `recall_replay` | Sends from Node with stored cookies, takes free `body` and `extra_headers`, returns raw headers; not bound to a recording or the live tab |

Server rules. `tools/list` returns only the two recall tools on both transports (stdio still lists the legacy tools today). **Secret invariant:** before text leaves the server, every live cookie value and the current CSRF token is replaced by `[redacted]`; response headers are never returned; CSRF fields are never card params. A canary test seeds a known cookie value and asserts it appears in no tool output or trajectory; the eval reports `secret_leaks`, which must be 0. To add for spec 2025-11-25: `isError: true` on every `error:` result (validation included, so the model can self-correct), plus the annotations and `outputSchema` above.

## 3. Definitions exactly as the model sees them

Harness tools go out in OpenAI function format. The recall tools are what `tools/list` returns, passed through unchanged (no client prefix).

```json
[
 {"name": "browser_navigate",
  "description": "Load a URL in the browser tab. `url` is absolute, or relative to the current page. Returns a snapshot of the loaded page (same format as browser_snapshot).",
  "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"], "additionalProperties": false}},

 {"name": "browser_navigate_back",
  "description": "Go back one entry in the tab's history. Returns a snapshot of the page.",
  "inputSchema": {"type": "object", "additionalProperties": false}},

 {"name": "browser_snapshot",
  "description": "Read the current page as text: title, URL, then the accessibility tree. Interactive elements carry a ref such as [ref=e12], which browser_click, browser_type and browser_select_option take. Refs are valid until the page changes. A long page is split into parts; the last line says how many there are, and `part` selects one.",
  "inputSchema": {"type": "object", "properties": {"part": {"type": "integer", "minimum": 1, "description": "Which part of a long page to read. Default 1."}}, "additionalProperties": false}},

 {"name": "browser_click",
  "description": "Click the element with this ref. Returns a snapshot of the page after the click, or only the changed lines if the page stayed the same.",
  "inputSchema": {"type": "object", "properties": {"ref": {"type": "string", "description": "Element ref from the latest snapshot, e.g. e12."}}, "required": ["ref"], "additionalProperties": false}},

 {"name": "browser_type",
  "description": "Replace the content of a text field with `text`. With `submit` true, press Enter afterwards. Returns a snapshot as browser_click does.",
  "inputSchema": {"type": "object", "properties": {"ref": {"type": "string", "description": "Ref of an input or textarea from the latest snapshot."}, "text": {"type": "string"}, "submit": {"type": "boolean", "description": "Press Enter after typing. Default false."}}, "required": ["ref", "text"], "additionalProperties": false}},

 {"name": "browser_select_option",
  "description": "Choose one option of a dropdown by its label or value. Returns a snapshot as browser_click does.",
  "inputSchema": {"type": "object", "properties": {"ref": {"type": "string", "description": "Ref of a dropdown from the latest snapshot."}, "value": {"type": "string", "description": "Label or value of the option."}}, "required": ["ref", "value"], "additionalProperties": false}},

 {"name": "recall_lookup",
  "description": "Search the requests this browser sent to a site on earlier visits. Each result is a card for one recorded request: card id, method and URL pattern, parameters (name, where it goes, type, required or not, allowed values, an example), its effect, and how success is checked. Returns up to 5 cards ranked by match with `intent`, about 300 tokens each. A site with no earlier visits has no cards; the reply then lists the sites that have some. Cards never contain cookie or token values.",
  "inputSchema": {"type": "object", "properties": {"site": {"type": "string", "description": "Site name or hostname, as given in the task or the page URL."}, "intent": {"type": "string", "description": "What the request should do, in a few words, e.g. 'cancel an order'."}}, "required": ["site", "intent"], "additionalProperties": false},
  "annotations": {"readOnlyHint": true, "openWorldHint": false}},

 {"name": "recall_replay",
  "description": "Send the request of a recorded card again with new parameter values, from the open browser tab and with its signed-in session. Method and URL pattern are fixed by the card; only the card's parameters can be set, and a GET card also accepts extra query parameters (e.g. page). Optional parameters left out are not sent. Session cookies and CSRF tokens are attached automatically. Returns a status line (HTTP status, check_passed True/False/unverified, final URL) and the response as text, cut to 800 characters for writes and 3,000 for reads. This sends a real request: a card for a write changes data on the site.",
  "inputSchema": {"type": "object", "properties": {"card_id": {"type": "string", "description": "Id of a card returned by recall_lookup."}, "params": {"type": "object", "description": "Values for the card's parameters, by name.", "additionalProperties": {"type": ["string", "number", "boolean", "array", "null"]}}}, "required": ["card_id", "params"], "additionalProperties": false},
  "outputSchema": {"type": "object", "properties": {"status": {"type": ["integer", "null"]}, "check_passed": {"type": ["boolean", "null"]}, "final_url": {"type": "string"}}, "required": ["status", "check_passed"]},
  "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": true}},

 {"name": "python",
  "description": "Run a Python 3 script and return what it prints (stdout, then stderr). The standard library is available; there is no network and no file access outside a temporary folder. Two functions are predefined and do the same as the tools of the same name: recall_lookup(site, intent) -> str, and recall_replay(card_id, params) -> dict with keys status, check_passed, final_url, response. Limits: 60 seconds, 50 recall_replay calls per script, output cut to 3,000 characters. Nothing is kept between calls.",
  "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": false}},

 {"name": "done",
  "description": "End the task. `answer` is the reply to the user: the answer if the task asked a question, otherwise one line saying what was done or why it could not be done.",
  "inputSchema": {"type": "object", "properties": {"answer": {"type": "string"}}, "additionalProperties": false}}
]
```

Against today's `tools.py`: two renames (`browser_open`, `browser_select`), `browser_navigate_back` added, `python` gains the two functions and 60 s. What the system prompt said about cards (required params, omitted optionals, extra GET params) moves into `recall_replay`'s description, where tool documentation belongs.

## 4. Harness: Python loop + MCP

| Criterion | pi 1.8.0 + MCP | Python loop + MCP (chosen) |
|---|---|---|
| MCP | native (stdio, streamable HTTP); tools renamed `mcp__recall__recall_lookup` | names pass through; client exists (`recall_client.py`), parity-tested |
| Sandbox | none: bash runs with the user's rights and can read `recall.db`, which stores cookies | `python` only, no network, temp dir |
| Judges' rerun | adds Node ≥22.19, an npm install and a port of the browser tools | one `uv run`; Node only for the daemon |
| Logging | JSONL events with usage | per-step tokens, model and tool time, already in eval rows |
| Context | pi's own prompt, compaction, retries | our 32k budget and compaction, already swept |
| Extra tools | read/write/edit/bash, with no file task to serve | none |
| Migration | 4-6 days, sandbox unsolved | about 2-2.5 days |

pi's security page says it has no built-in sandbox and that the working folder is not a boundary. That alone fails the cookie requirement. Recall is a standard MCP server, so pi or Claude Desktop can still be clients in the demo.

Migration from the current loop: renames and the capped aria snapshot (0.5-1 day, already planned); `python`-to-recall bridge (0.5 day); MCP conformance and the redaction test (0.5 day); neutral prompt, re-baseline and regenerated training data (hours of work, plus run time).

## 5. Eval prompt and training hints

System prompt, identical for every model:

```
You complete tasks on websites for a user. You act only through the tools provided. The browser is already signed in.
When the task is finished, call done. If the task asks a question, put the answer in done's `answer`.
If the task cannot be done as stated, change nothing and say so in done's `answer`.
```

User message:

```
Site: shop (http://127.0.0.1:8101). The browser is open at http://127.0.0.1:8101/admin.
Task: <intent>
Limit: 30 steps. A step is one reply from you; a reply may contain several tool calls.
```

All eight strategy rules of today's `SYSTEM_PROMPT` go. Two harness behaviours stay, the same for every model: a reply with no tool call gets `Continue: call a tool, or call done when the task is finished.` (three times at most), and a textual `done(...)` is accepted.

**Hints.** The owner's plan (hint, then anneal) is sound in one form only: hints may shape which rollouts are sampled, never what a training row contains.

- A hint inside training rows ties the behaviour to the hint. Gains that come from a context disappear with it unless the model is trained to produce them without it (Snell et al.).
- Default: no hints. The reward already pays for fewer calls, tokens and time. First measure, on base practice runs, how often unhinted rollouts use recall when cards exist. If most groups of 8 hold at least one such rollout, GRPO has its contrast.
- Fallback: sample part of each group with the hint appended, store the row under the neutral prompt (context distillation; OPCD is the on-policy variant). Hinted share per collection round 50% → 25% → 0%, stepping down only when unhinted recall use on the dev slice is within 5 points of hinted (annealed guidance as in scheduled sampling and DAgger). The last round and every eval are unhinted.
- Drop hinted rollouts whose reasoning cites instructions. Tag rows `sampled_with_hint`; publish the hint text and schedule.

## 6. On-the-spot workflows

The model writes a script in `python` when a task repeats or chains requests. Nothing is saved; the next task writes its own.

```python
for oid in [1042, 1043, 1051]:
    r = recall_replay("shop.orders.cancel", {"order_id": oid, "reason": "customer"})
    print(oid, r["status"], r["check_passed"])
```

The two functions are stubs that write a JSON line to a pipe; the harness answers through the same MCP session. This is Anthropic's programmatic tool calling and *Code execution with MCP* (loops in code, intermediate results out of context) and CodeAct. Inside a script `response` is not cut (cap 100k chars); only printed text enters context.

Safety limits:

1. No network, a temp dir, a cleaned environment. The pipe is the only way out.
2. A script can send only what `recall_replay` allows: a recorded card, fixed method and URL pattern, the card's origin, validated params, no headers.
3. Cookies and tokens stay in the browser: requests are `fetch` calls inside the tab, and results pass the redactor.
4. 60 s and 50 replays per script, one at a time.
5. Browser tools are not callable from scripts.
6. Real use: the client confirms cards whose method is not GET (`destructiveHint`; the spec asks for a human in the loop). The eval auto-approves for every model.

bash and read/write/edit are rejected: they need an OS sandbox, add four tools, and bash plus curl is a path around the recorded session.

## 7. Vocabulary

An episode is one task with one user message and no follow-ups. In vendor usage a turn ends when the model stops calling tools, so every episode is one turn and the word says nothing here.

| Term | Definition | Row field |
|---|---|---|
| model step | one model request and its reply (0..n tool calls) | `model_steps` (today `n_turns`) |
| tool call | one call issued by the model | `n_tool_calls` |
| browser action | a tool call on `browser_*` | `n_browser_actions` |
| replayed request | a request sent by `recall_replay`, from a tool call or inside `python` | `n_replays` |

Headline: success, model steps, tool calls, tokens (input plus output, reasoning included, summed over steps), time (model and tool). Print replayed requests next to tool calls: a script that sends 20 requests is one tool call, and the reader must see that.

## 8. Risks and open questions

1. **Baseline shift.** Without hints, base Mini may rarely use recall. That is the honest baseline, but every number must be re-run and RL may lack contrast (§5 fallback).
2. **Third tool group.** `python` is neither browser nor recall, and it compresses tool calls. Reporting replayed requests covers the metric; the owner should confirm the grouping.
3. **Redaction is exact-match.** A secret that is not the session cookie or CSRF token (an API key in a JSON response) passes. Add pattern rules after reading traces.
4. **Protocol drift.** The spec's newest revision (2026-07-28) drops per-connection state in favour of explicit handles; our episode binding uses the `mcp-session-id` header. Pin 2025-11-25 until after the deadline.
5. **Untested on Mini.** Whether it writes correct scripts against two functions, and whether real sites need a screenshot tool. Measure on practice runs before adding anything.

## Sources

Read for this document:
- MCP specification, tools: https://modelcontextprotocol.io/specification/2025-11-25/server/tools and schema (ToolAnnotations defaults): https://modelcontextprotocol.io/specification/2025-11-25/schema
- Anthropic, Writing effective tools for agents: https://www.anthropic.com/engineering/writing-tools-for-agents
- Anthropic, Code execution with MCP: https://www.anthropic.com/engineering/code-execution-with-mcp
- Anthropic, programmatic tool calling (search summary only): https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling
- pi 1.8.0 docs: https://unpkg.com/@earendil-works/pi-coding-agent@1.8.0/docs/cli.md , `/docs/mcp.md` , `/docs/security.md` , `/docs/json.md`
- On-Policy Context Distillation (abstract): https://arxiv.org/abs/2602.12275

Via cua-setups (not re-read):
- Playwright MCP: https://github.com/microsoft/playwright-mcp
- Anthropic browser toolset: https://platform.claude.com/docs/en/agents-and-tools/tool-use/browser-use-tool
- OpenAI computer use: https://developers.openai.com/api/docs/guides/tools-computer-use ; Gemini computer use: https://aistudio.google.com/docs/computer-use
- browser-use: https://github.com/browser-use/browser-use
- BrowserGym: https://arxiv.org/abs/2412.05467 ; AgentOccam: https://arxiv.org/abs/2410.13825
- Beyond Browsing: https://arxiv.org/abs/2410.16464 ; Agent Workflow Memory: https://arxiv.org/abs/2409.07429 ; ASI: https://arxiv.org/abs/2504.06821 ; WALT: https://arxiv.org/abs/2510.01524

Cited from memory, not re-read:
- WebArena: https://arxiv.org/abs/2307.13854 ; CodeAct: https://arxiv.org/abs/2402.01030
- Learning by Distilling Context (Snell et al.): https://arxiv.org/abs/2209.15189
- Scheduled sampling: https://arxiv.org/abs/1506.03099 ; DAgger: https://arxiv.org/abs/1011.0686
