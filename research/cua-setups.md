# Proven computer-use / browser-agent setups, and what to use for Inkling-2-Mini

Researched 2026-12-04. Every claim has a source link. **(unverified)** marks claims I could not confirm from a primary source. **(measured)** marks numbers I measured locally this session (no model, no GPU).

---

## 0. Recommendation in short

1. **Observation: text first.** Use Playwright's built-in AI aria snapshot, `page.aria_snapshot(mode="ai")`. It is a YAML accessibility tree with `[ref=eN]` tags, the format Playwright MCP returns. Act on refs, not pixels. Return a fresh snapshot after every action, or a diff when only part of the page changed. Add **scoping and a hard cap with an explicit notice**, because the raw snapshot is far too large on real pages for an 8k-token training row (§4).
2. **Screenshots: on demand only.** Add one `screenshot` tool that returns the 1280x800 viewport. That is 640 image tokens for Inkling-2-Mini. Use it for content the tree does not describe. Do not attach a screenshot to every step.
3. **Actions: Playwright MCP's names and shapes**, with refs as targets: navigate, back, click, type(submit), select_option, press_key, plus `find`, and optional `evaluate` and `network_requests`. Keep several tool calls in one turn (batching), as the Anthropic and OpenAI loops do.
4. **Recorded requests stay as our own tools** (`recall_lookup`, `recall_replay`). Published hybrid browse+API agents show large gains in success and steps. The standard toolsets already expose the same hooks we build on: network reads and in-page JavaScript.
5. **Model settings:** use the model's default sampling (temperature 1.0; no published top_p). Sweep reasoning effort (low 0.2 / medium 0.7 / high 0.9), as Thinking Machines suggests. Context is 1M tokens per the card, but the training-row budget, not the model, is the limit.

---

## 1. Inkling-2-Mini itself

| Question | Answer | Source |
|---|---|---|
| Multimodal? | **Yes: text and image in, text out.** No audio ("Inkling 2 does not accept audio input"). Video is in the training data but is not a listed input. | [HF model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini); chat template in HF cache (`chat_template.jinja`, raises on audio) |
| Vision tower | 23-layer ViT (Perception-Encoder based), patch 20, `adapter_merge_size` 2 → **one LM token per 40x40 px patch** | local `config.json` (`vision_config`); [transformers Inkling 2 docs](https://huggingface.co/docs/transformers/main/en/model_doc/inkling2) ("one embedding per 40x40 pixel patch"); [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini) (23-layer ViT) |
| Image resolution / token budget | **Native resolution, no resizing.** The processor pads each image up to a multiple of 40 px and cuts it into 40x40 patches, so tokens = ceil(H/40) x ceil(W/40). 1280x800 → **640 tokens**; 1280x900 → 736; 1024x768 → 520; 1920x1080 → 1,296. The card says each image dimension should be 40–4096 px. | [`image_processing_inkling2.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2/image_processing_inkling2.py) (`_preprocess`: `rows = ceil(height/size.height)`, `size` = 40x40); [processor_config.json](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/processor_config.json); [model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| Images in tool results? | The HF chat template accepts image parts in **`user` and `tool`** messages ("Image content is only supported for user and tool messages"). **(unverified)** Whether vLLM's OpenAI server accepts image parts inside a `role: tool` message for Inkling. vLLM renders Inkling straight to token ids, not through the Jinja template. Fallback: send the image in a `user` message right after the tool result. | local `chat_template.jinja`; [vLLM Inkling renderer](https://docs.vllm.ai/en/stable/api/vllm/renderers/inkling/) ("Inkling has no Jinja chat template") |
| Agentic / tool use described? | Yes, in general terms: "designed to be used by developers building AI-powered applications, including agentic and tool-use systems". It warns: "When using tools, it is less reliable than larger models at following detailed instructions", "Run agentic workloads in a sandbox, and require confirmation before destructive or irreversible actions", and "We recommend setting limits on output tokens and agent turns." | [HF model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| Computer-use / browser guidance or harness | **None published.** The card, the TML blog, the HF blog, the vLLM recipe and the Tinker cookbook give no CUA observation/action format, screenshot size or recommended browser harness. The HF blog shows a demo of Mini plus the pi agent *building* a browser agent (Helium + Chromium). That is a coding demo, not a CUA setup. | [TML blog](https://thinkingmachines.ai/news/inkling-2-mini/); [HF blog](https://raw.githubusercontent.com/huggingface/blog/main/inkling2mini.md); [Tinker cookbook: Using Inkling](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/) |
| Harnesses TML used for its own agent evals | mini-swe-agent v2.4.6, pi v0.83.0 (Terminal Bench v2.1), stirrup, openhands, "bash only". BrowseComp and DeepSearchQA were run "with compaction" (method not described). | [TML blog](https://thinkingmachines.ai/news/inkling-2-mini/) |
| Published GUI / browser results | **ScreenSpot Pro 76.5% (original) / 87.7% (with Python)**: GUI grounding on screenshots. BrowseComp 79.0% and DeepSearchQA 85.3% (search agents, with compaction). MCP Atlas 82.7%. **No OSWorld, WebArena, WebVoyager or Mind2Web numbers.** | [HF model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini); [TML blog](https://thinkingmachines.ai/news/inkling-2-mini/) |
| Tool-call format | Tools are declared as one system message `tool_declare<|content_xml|>` holding JSON specs (sorted keys). A call renders as `<|message_model|>{name}<|content_invoke_tool_json|>{"name":…,"args":{…}}`. Results go in `<|message_tool|>{name}`. Arguments must be a parsed object, not a JSON string. On vLLM, use the `inkling` tool-call parser and `--reasoning-parser inkling`. | local `chat_template.jinja`; [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini) |
| Sampling | `generation_config.json`: `do_sample: true, temperature: 1.0`; no top_p/top_k. **No published agentic sampling recommendation** in the card, blog, recipe or cookbook. | [generation_config.json](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/generation_config.json) |
| Reasoning effort | Float 0.0–0.99. Presets: none 0.0, minimal 0.1, low 0.2, medium 0.7, **high 0.9 (default)**, xhigh/max 0.99. It is injected as a system message "Thinking effort level: X". "Setting reasoning effort to its minimum does not fully disable reasoning." TML: "We recommend sweeping learning rate and thinking effort to adapt Inkling to your use case." Train with the same effort you sample with. | local `chat_template.jinja`; [cookbook: thinking effort](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/); [cookbook: Using Inkling](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/); [tml-renderers page](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/tml-renderers/) |
| Reasoning across turns | **Not documented anywhere.** The HF Jinja template renders `reasoning_content` for *every* assistant turn that carries it, so it does not strip old reasoning. If the client drops it, it is gone. **(unverified)** What vLLM's native Inkling renderer does with a `reasoning` field on past turns. Our `agent.py:to_wire` sends it back. | local `chat_template.jinja` |
| Context length | "up to 1M tokens" (card). The vLLM recipe caps it at 262,144 on H100/DGX Spark. Our practical limit is the **~8k-token training row on a 96 GB card** (GOAL.md §2 / Halo `inkling2.md`). | [HF model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini); [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini); `halo-private/agent-docs/models/inkling2.md` |

**What this means:** Mini can see screenshots and grounds GUI elements well (ScreenSpot Pro), but there is **no tested CUA setup for it to copy**. So we copy the general-purpose standards in §2. The observation format is our choice; no "native" format exists for Mini. **(unverified)** Whether Mini's training saw Playwright MCP or Anthropic-style traces. Nothing published says so.

---

## 2. Proven setups of other computer-use / browser agents

| System | What the model observes | Resolution | When observed | Action space | Source |
|---|---|---|---|---|---|
| **Anthropic computer use** (`computer_toolset_20260801`) | Screenshots (plus `zoom` crops) | "For web applications, use 1280x800 or 1366x768"; "Avoid resolutions above 1920x1080". The API does not downscale: the long edge must be ≤2,576 px for newer models (1,568 px for earlier ones), and you scale coordinates back yourself | Not after every action by default. "Claude typically finishes a batch with `screenshot`". The app may attach a screenshot to the last result in a batch | 17 members: screenshot, zoom, left/right/middle/double/triple_click, drag, mouse_move/down/up, scroll, type, key, hold_key, wait, cursor_position; **pixel coordinates** | [Anthropic computer use docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool) |
| **Anthropic browser use** (`browser_toolset_20260801`) | **Accessibility tree as text** (`read_page`, e.g. `link "Getting started" [ref_2]`), `find` (natural-language search, ≤20 matches), `get_page_text`, plus screenshots/zoom | Viewport pixels; same image limits | "You don't need to return a screenshot after every call." Claude ends a batch with an observation call; the executor may attach one | 27 default members + 4 optional (`javascript_exec`, `file_upload`, `read_console`, **`read_network`**). Targets are **`{"type":"ref"}` or `{"type":"coordinate"}`**. `read_page` takes `filter: interactive/all`, `depth` (default 15), `ref` subtree, and a **50,000-char cap "and say so in the text"**. Guidance: "Prefer references where the page has a usable accessibility tree … read the tree before you screenshot … a tree read of a typical page often costs fewer input tokens than a screenshot" | [Anthropic browser use docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/browser-use-tool) |
| **OpenAI computer use** (CUA / `computer` tool) | Screenshots only ("processes raw pixel data") | Examples use 1440x900 and 1024x768 viewports; `detail: "original"`; scale coordinates if you downscale | After a short batch: "Execute permitted actions in order, then capture the updated screen" | click, double_click, drag, move, scroll, keypress, type, wait, screenshot; batched `actions` array. Original CUA: OSWorld 38.1%, **WebArena 58.1%**, WebVoyager 87% | [OpenAI computer use guide](https://developers.openai.com/api/docs/guides/tools-computer-use); [OpenAI CUA blog](https://openai.com/index/computer-using-agent/) |
| **Google Gemini computer use** | Screenshot + current URL after **every** action | Examples 1440x900; coordinates on a normalized 0–999 grid (the doc also says pixel coordinates in one place, so it is inconsistent) | Each action → new screenshot in the `function_result` | click/double/triple/middle/right click, type, drag_and_drop, scroll, press_key, hotkey, navigate, go_back/forward, wait, take_screenshot; per-action `safety_decision` | [Gemini computer use docs](https://aistudio.google.com/docs/computer-use) |
| **Playwright MCP** (Microsoft) | **Accessibility snapshot** ("Uses Playwright's accessibility tree, not pixel-based input", "No vision models needed"); screenshot tool available | `--viewport-size` (e.g. 1280x720) | The response to each action carries a snapshot: `--snapshot-mode` "full" (default) or "none". `--timeout-settle` waits 500 ms after each action | Core: browser_navigate, browser_navigate_back, browser_snapshot ("better than screenshot"; options `depth`, `target`, `boxes`), browser_click, browser_type, browser_fill_form, browser_select_option, browser_press_key, browser_hover, browser_drag, browser_find (text/regex search over the snapshot), browser_wait_for, browser_take_screenshot, browser_evaluate, **browser_network_requests**, browser_tabs, browser_file_upload, browser_handle_dialog. Targets are "Exact target element reference from the page snapshot". `--caps=vision` adds coordinate tools. Existing browser via **`--cdp-endpoint`** or `--extension` ("Edge/Chrome only") | [Playwright MCP README](https://github.com/microsoft/playwright-mcp) |
| **Playwright aria snapshot** (the library API under the MCP format) | `page.ariaSnapshot({mode: "ai"})` (since v1.59): YAML tree with `[ref=eN]`, refs resolved via `page.getByRef('eN')` (v1.64); `depth`, `boxes` options | n/a | On call | n/a | [Playwright Page API](https://playwright.dev/docs/api/class-page#page-aria-snapshot). Our lock has **playwright 1.65.3** (`recall_agent/uv.lock`) |
| **browser-use 1.0** | The default agent writes Python against raw CDP in a REPL. **"Ultrafast" mode acts on accessibility-tree ids**: `bu.state()` prints `[id] role "name"` lines (ids = Chrome `backendNodeId`), with new ids marked | n/a | "After a cell whose `bu` actions reached the page, the new state is printed automatically" | `bu.click(id)`, `bu.type(id, text, enter)`, plus Python/JS; connects to "the Chrome you have open" via CDP | [browser-use README](https://github.com/browser-use/browser-use); [ultrafast docs](https://docs.browser-use.com/open-source/ultrafast.md) |
| **BrowserGym / AgentLab** (ServiceNow; used for WebArena, WorkArena, VisualWebArena) | Raw DOM + **AXTree** via CDP, each element with `bid`, bbox and visibility; optional screenshot and set-of-marks; open tabs; `last_action_error` | n/a | After every step | High-level primitives keyed by `bid`, e.g. `click("169")`, `press("169","Enter")`, plus optional `mouse_click(x,y)`; a "raw" Python-Playwright mode | [BrowserGym paper](https://arxiv.org/html/2412.05467) |
| **WebVoyager** | Screenshot with set-of-marks labels + auxiliary text | **1024x768** fixed window | After each action; only the **3 most recent observations** kept, full thought/action history kept | Click/Type/Scroll [label], Wait, GoBack, Google, Answer | [WebVoyager](https://arxiv.org/html/2401.13919v4) |
| **Agent-E** | **Text only**: distilled DOM in 3 modes (`text_only`, `input_fields`, `all_fields`) | n/a | **"Change observation"** after each action (MutationObserver: e.g. a popup appeared) | Skills keyed by element `mmid` | [Agent-E](https://arxiv.org/html/2407.13032) |
| **AgentOccam** | **Text only** ("we only consider the text modality"): pruned AX-tree text, tables/lists as Markdown, selective history replay | n/a | After each step | Reduced set: removed noop, tabs and scroll; added note, stop, go_home, branch, prune | [AgentOccam](https://arxiv.org/html/2410.13825) |
| **Agent S** (desktop) | Screenshot + accessibility tree with integer tags (+OCR) | n/a | One action per step | `click(element_id)`, type, scroll, hotkey, drag_and_drop, … | [Agent S](https://arxiv.org/html/2410.08164) |

### What results show about text vs vision on web tasks

- **AX-tree text matches or beats screenshots for web tasks with 2024-era models:**
  - WorkArena paper: GPT-4o text 23.5% vs with screenshot 24.0% on WebArena; 42.7 vs 41.8 on WorkArena. The authors call the multimodal results "somewhat deceiving, with very minor performance improvements" ([WorkArena](https://arxiv.org/html/2403.07718)).
  - OSWorld: a11y tree 12.24% (GPT-4) vs screenshot-only 5.26% (GPT-4V), screenshot+tree 12.17%. Screenshot-only "exhibits the lowest performance" ([OSWorld](https://arxiv.org/html/2404.07972)).
- **Text-only agents reached state of the art by shaping the observation and action space:**
  - AgentOccam: 43.1% on WebArena, against a plain-agent baseline of 16.5%. Dropping actions took the dev split from 14.2 to 25.8%; no scrolling (load the full page) took it to 30.0%; observation pruning to 34.7% ([AgentOccam](https://arxiv.org/html/2410.13825)).
  - Agent-E (text): 73.2% on WebVoyager vs 57.1% for WebVoyager's multimodal agent ([Agent-E](https://arxiv.org/html/2407.13032)).
- **Counter-evidence (vision helps on live, visual sites):**
  - WebVoyager multimodal 59.1% vs its text-only AX-tree variant 40.1% ([WebVoyager](https://arxiv.org/html/2401.13919v4)).
  - GPT-4o beats Claude-3.5 on VisualWebArena (26.7 vs 21.0) ([BrowserGym](https://arxiv.org/html/2412.05467)).
  - Pixel-only CUA reached 58.1% on WebArena, about the 57.1% of the best text agents then ([OpenAI CUA](https://openai.com/index/computer-using-agent/)).
- **Current vendor practice is hybrid with text first:** Anthropic's browser toolset ("read the tree before you screenshot"), Playwright MCP (snapshot by default, vision opt-in) and browser-use ultrafast (AX-tree ids) all use the tree as the default observation and refs as the default target. Screenshots are kept for canvas, images and layout.

---

## 3. Hybrid browse + API agents (and recorded requests)

| Work | What | Measured benefit | Source |
|---|---|---|---|
| **Beyond Browsing: API-Based Web Agents** (CMU, ACL Findings 2025) | OpenHands/CodeAct agent calls site APIs via Python `requests`; the hybrid agent can also browse (BrowserGym actions over the AX tree). API docs come from official docs, or are generated by GPT-4o from code when missing | WebArena avg: **browsing 14.8% → API-only 29.2% → hybrid 38.9%** (GPT-4o). GitLab 12.8→44.4, Map 20.2→45.9, Reddit 10.4→51.9 (self-implemented API). **Steps unchanged** (8.4 / 7.8 / 8.5). **Cost up 12–14x** ($0.1 → $1.2 / $1.4) from long API docs in the prompt. "API quality significantly affects performance" | [arXiv 2410.16464](https://arxiv.org/html/2410.16464v3) |
| **Agent Workflow Memory** (AWM) | Induces reusable text workflows (steps with `{placeholders}`) from successful trajectories, online on WebArena; AX-tree observations | WebArena **23.5% → 35.5%** (+51.1% rel., GPT-4); **steps 7.9 → 5.9**. Mind2Web step SR 36.2 → 45.1. Workflows-as-actions (AWM-AS) were used in only 18.5% of tasks | [arXiv 2409.07429](https://arxiv.org/html/2409.07429) |
| **Agent Skill Induction** (ASI) | Induces and verifies **program** skills (code) online | **+23.5% success** vs static baseline and +11.3% vs text skills; **10.7–15.3% fewer steps** (WebArena) | [arXiv 2504.06821](https://arxiv.org/abs/2504.06821) |
| **WALT** (Salesforce, ICLR 2026) | Reverse-engineers site functionality (search, filter, sort, create) into callable tools via demonstrate-generate-validate; "URL promotion" where possible; no API docs needed | WebArena **50.1%** vs ASI 40.4%; VisualWebArena 52.9%; **1.3–1.4x fewer steps** (Classifieds: 8.9 → 6.5 steps, 57.5 → 61.5% success) | [arXiv 2510.01524](https://arxiv.org/html/2510.01524v1) |
| **SkillWeaver** | Learns Playwright functions as skills | GPT-4o 22.6 → 29.8%; GPT-4o-mini 9.2 → 14.1% (WebArena) | via [our earlier note](benchmark-for-recall-replay.md) ([arXiv 2504.07079](https://arxiv.org/abs/2504.07079)) |
| **PreAct / EchoPath** | Cold run, then a warm replay of UI actions | 8.5–13x faster replays (PreAct); >90% fewer tokens, ~60% less time (EchoPath, OSWorld) | via [our earlier note](benchmark-for-recall-replay.md) **(not re-read this session)** |
| **HAR → API client tools** (open source, not papers) | Record traffic as HAR while a human or agent does the task, then generate a direct HTTP client: reverse-api-engineer, VectorlyApp web-hacker, agent-browser "derive-client" skill, Hermes Agent "har-derived-api-client" skill | No published success/step/cost numbers found | [reverse-api-engineer](https://pypi.org/project/reverse-api-engineer/0.8.0/), [web-hacker](https://github.com/VectorlyApp/web-hacker), [agent-browser derive-client](https://tessl.io/registry/skills/github/vercel-labs/agent-browser/derive-client), [Hermes skill](https://hermes-agent.nousresearch.com/docs/user-guide/skills/optional/web-development/web-development-har-derived-api-client) |
| **Standard toolsets already expose capture/replay hooks** | Anthropic browser toolset: optional `read_network` (method, URL, status, MIME, timing) and `javascript_exec`. Playwright MCP: `browser_network_requests`, `browser_network_request`, `browser_evaluate` | n/a | [Anthropic browser use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/browser-use-tool); [Playwright MCP](https://github.com/microsoft/playwright-mcp) |
| **WebArena-Verified** grading | Scores mutate tasks from the **network trace** (HAR) and supports offline trace evaluation, so in-page replays count when they appear in the trace | n/a | [webarena-verified repo](https://github.com/ServiceNow/webarena-verified) |

**How they measured the benefit:** task success rate (all of them); steps per task (AWM, ASI, WALT, Beyond Browsing); dollar cost per task (Beyond Browsing); tokens and time (EchoPath). No paper I found reports wall-clock time for API-vs-browse on WebArena. The one cost number available (Beyond Browsing) went *up* because full API docs sat in the prompt. That argues for our short endpoint cards (~300 tokens) over doc dumps.

---

## 4. Our case: compare our renderer with Playwright's aria snapshot

### What ours does (`recall_agent/harness/browser.py`, `tools.py`)
- A flat list of visible interactive elements, `[eN] link "…" -> /path`, ref stored as a `data-ref` attribute injected into the DOM. Then `main`'s `innerText` with table rows as `a | b`, form values inline as `[value]`, a `header:` line and a `notice:` (flash/alert) line.
- Extras the standard formats lack, which recall relies on: `#id`, `data-*`, and `form=POST /path` on submit buttons. These link a UI control to the request it fires.
- Caps: `max_elements=80`, `max_text=2500` chars. **The element list stops at 80 with no notice to the model**; the text is cut with "…". Optional diff after an action (like Agent-E's change observation and browser-use's "new ids marked").
- Actions: open, click, type(submit), select, snapshot. No back, press_key, scroll, find, or screenshot.

### Playwright `aria_snapshot(mode="ai")` (= Playwright MCP's format)
- Hierarchical YAML of the accessibility tree: roles and accessible names computed by the browser (more faithful than our `label`/`aria-label`/placeholder heuristics), states (`[level=1]`, checked, expanded, disabled), `/url:` on links, `[cursor=pointer]`, and iframes. Refs resolve with `page.get_by_ref()` without changing the DOM.
- **No size cap**: it covers the whole page, including offscreen content.

### Measured sizes (measured; same 1280x900 viewport, Inkling tokenizer, script in the scratchpad, no repo edits)

| Page | Ours | aria `mode="ai"` | Screenshot (1280x900) |
|---|---|---|---|
| shop `/` (sim) | 612 tok (24 el.) | 1,227 tok | 736 tok |
| forge `/` (sim) | 413 tok | 1,207 tok | 736 tok |
| forum `/` (sim) | 1,058 tok | 2,128 tok | 736 tok |
| network `/` (sim) | 249 tok | 532 tok | 736 tok |
| news.ycombinator.com | 2,702 tok (**capped at 80 elements**) | **14,909 tok** (589 refs) | 736 tok |
| en.wikipedia.org/wiki/Web_browser | 2,737 tok (**capped**) | **45,845 tok** (995 refs) | 736 tok |

Takeaways:
- On our sim sites, the standard format costs about 2x our tokens. On real pages, the uncapped standard format overflows the ~8k-token training row, while ours silently drops most of the page.
- Every published standard handles this the same way: **scope plus cap plus an explicit notice**. Anthropic: `filter: "interactive"`, `depth` (default 15), `ref` subtree, a 50k-char cap "and say so in the text". Playwright MCP: `depth`, `target`, and `browser_find` to search the snapshot.

### Recommended concrete settings
1. **Snapshot = `page.aria_snapshot(mode="ai")`**, post-processed (all of these are reads, not new formats):
   - (a) Scope to `main` when one exists. Keep a one-line header/notice (we already do this).
   - (b) Default `depth` limit (start at ~12 and tune).
   - (c) Hard cap, e.g. ~6k chars (~2.3k tokens). Close it with a line like `[snapshot truncated at N of M refs: call browser_snapshot(target=ref) or browser_find(text)]`.
   - (d) Append our recall extras as attributes on the matching ref lines: `#id`, `form=POST /path`. These are needed for card linking.
   - Keep refs stable until navigation, and return a clear stale-ref error, as Anthropic specifies.
2. **After every action, return the observation automatically** (Playwright MCP default, browser-use ultrafast, Gemini). Return a diff when the URL and title are unchanged (we already have `diff_snapshots`; Agent-E reports the same thing as "change observation"). Keep only the latest 1–2 full snapshots in history (WebVoyager keeps 3; our compaction keeps 2).
3. **Tools** (Playwright MCP names, so the demo can also run on the real Playwright MCP server):
   - `browser_navigate(url)`, `browser_navigate_back()`, `browser_snapshot(target?, depth?)`, `browser_find(text)`
   - `browser_click(target)`, `browser_type(target, text, submit?)`, `browser_select_option(target, values)`, `browser_press_key(key)`
   - `browser_take_screenshot()`: on demand, viewport only, 1280x800 → 640 image tokens; the newest one kept
   - plus `recall_lookup`, `recall_replay`, `python`, `done`
   - Allow several calls per turn.
4. **No screenshot by default.** Evidence for web tasks favors tree text, and a per-step screenshot (640–736 tokens) roughly doubles the observation cost on our sites. Keep the tool for canvas, image and visual-layout cases. ScreenSpot Pro 76.5% suggests Mini can ground when needed.
5. **Real Brave:** Playwright `chromium.connect_over_cdp("http://127.0.0.1:9222")` works the same way as Playwright MCP's `--cdp-endpoint`. Playwright MCP's `--extension` mode lists only "Edge/Chrome", so Brave support there is **(unverified)**. Note: project memory (`brave-cdp-control.md`) says to drive the existing Brave via AppleScript with "no CDP", while GOAL.md and this request say CDP. Confirm which one holds for the demo.
6. **Model settings:**
   - Sampling: temperature 1.0 (model default; no published top_p). Local evidence (`ops/decisions.md`, 2026-12-04 13:00): temperature 0 on B200+DSpark gave 12% runaway-reasoning episodes, which did not occur at 0.8.
   - Effort: sweep 0.2 / 0.7 / 0.9, as TML recommends. The card warns that effort 0 still reasons.
   - Reasoning: keep past reasoning or drop it, but **do the same thing in sampling and training** (template behavior: kept if sent).
   - Cap output tokens and turns, as the card recommends.

### Cost and risk of switching
- Base and RL-round Mini were sampled on our format. A switch means regenerating data, and there is **no evidence that Mini was trained on Playwright-MCP-format traces** (unverified either way). So the "standard" buys reproducibility, demo compatibility (Playwright MCP / extension) and judge familiarity, not a known in-distribution boost.
- A cheap A/B (same tasks, base Mini, ours vs capped aria snapshot) settles it. Run it only when the user approves an eval run, per the 2026-12-04 13:40 decision.
- Independent of the format, fix the **silent 80-element cutoff**: on real pages the model cannot know that content is missing.
