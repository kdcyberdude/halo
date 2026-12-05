# pi harness for RecallBench

Status (2026-12-04): `eval --harness pi` works locally and on the 5090 box. The Python loop stays as
`--harness python`. Owner decision: ops/decisions.md, "pi harness, outcome-only success, functional first".

## Setup

- **Package.** pi is `@earendil-works/pi-coding-agent` 1.8.0, pinned in `pi-harness/package.json` with a lock file.
  It needs Node 22.19 or newer.
  - Local: `cd pi-harness && npm ci`.
  - Box: private Node 22.21.1 in `/alex/halo/node/current`. There is no system node change and no sudo. To install:
    `cd /alex/halo/pi-harness && PATH=/alex/halo/node/current/bin:$PATH npm ci`.
  - `runs/gpubox/sync.sh` syncs `pi-harness/` without `node_modules`.
- **Run.** `uv run python -m recall_agent.eval ... --harness pi [--pi-screenshots] [--pi-keep-dir DIR]`.
  - Set `PI_NODE=/alex/halo/node/current/bin/node` on the box; locally it uses `node` from PATH.
  - `PI_HARNESS_DIR` overrides the pi-harness location.
  - datagen/collect.py also takes `--harness pi`.
- **Files.**
  - `recall_agent/recall_agent/harness/pi_agent.py`: episode runner, MCP/API server and event converter.
  - `pi-harness/extension/halo.ts`: the pi extension. It registers the episode's MCP servers with pi's built-in MCP,
    and holds `done`, the context-window guards (v3), the newest-image filter and the request log.
  - `pi-harness/bin/recall`: the bash CLI.
  - `recall_agent/tests/test_pi_harness.py`: 11 tests, including end-to-end runs through real pi against a fake
    OpenAI server.

## Architecture

Each episode spawns `node pi/cli.js --mode rpc`. Our process sends `prompt`/`abort` as JSONL and reads pi's events.
Fixed flags:
- `--no-session --offline --no-mcp --no-context-files --no-skills --no-prompt-templates --no-themes --no-extensions`
- `--extension halo.ts` (no `--system-prompt`: pi builds its own default prompt)

Model calls go straight from pi to SGLang. The tools run in our Python process: one in-process HTTP server (uvicorn,
a random port) is shared by concurrent episodes, and each episode has its own token.

| route | used by | what |
|---|---|---|
| `/mcp/browser/<tok>` | extension (pi's MCP client, streamable HTTP) | our BrowserSession tools for this episode's tab |
| `/mcp/recall/<tok>` | extension | recall_lookup / recall_replay. It relays the browser-recall daemon's tool list and calls through the episode's RecallMCP session, so replays are counted and run in the same tab. |
| `/api/<tok>/{lookup,replay,fetch}` | `recall` CLI in bash | the same recall tools plus a raw `fetch` from the tab |

Tools the model sees (v4, as sent):
- pi's `read`, `bash`, `edit`, `write`, and our `done`;
- `mcp__browser__browser_navigate`, `…_navigate_back`, `…_snapshot`, `…_click`, `…_type`, `…_select_option`;
- `mcp__browser__browser_take_screenshot` when screenshots are on;
- `mcp__recall__recall_lookup`, `mcp__recall__recall_replay`.

**MCP through pi's built-in support (v4, owner 2026-12-05).**
- The extension calls `pi.registerMcpServer(name, {url, exposure: "direct", timeout: 180})` for each episode server.
  pi's default exposure, `codemode`, would hide the tools behind a code tool. With `direct`, pi declares them as
  `mcp__<server>__<tool>`.
- pi is started with `--no-extensions --extension builtin:mcp --extension halo.ts`. `--no-extensions` also drops
  pi's built-in MCP, so it is loaded back explicitly.
- Rows count tools under their own names: `pi_agent.tool_name` strips `mcp__<server>__` in `tool_calls_by_name` and
  `n_browser_actions`. n_replays is counted in ToolEnv, as before.
  - The trajectory and model_calls keep the names as sent.
  - chain.recorder_note and build_sft's redundancy check also strip the prefix.
- Tool results: pi's MCP cuts text over 20 KB in the middle; our tool_result cap (16000 chars) applies first.
- Images in MCP results reach the model (test: two screenshots, one image left in the last request).
- Descriptions follow research/mcp-tool-design.md §3.
  - Under pi (v5), the episode server rewrites every tool name in a description or schema to the name pi declares,
    e.g. "as mcp__browser__browser_snapshot does".
  - The shared definitions and the Python harness keep the short names.
  - A test checks that every tool named in the sent tool list exists.
- Direct MCP tools have no line in the prompt's `<tools>` section. The model reads them from the tool declarations.

**Browser tools: our BrowserSession over MCP rather than Playwright MCP.** I measured snapshot tokens with the Inkling
tokenizer:

| page | ours | Playwright MCP browser_snapshot |
|---|---|---|
| forum / | 1031 | 2164 |
| forum /f/running | 1065 | 2360 |
| shop /admin | 304 | 680 |
| shop /admin/orders | 902 | 2827 |
| forge / | 477 | 1478 |
| mail / | 1392 | 3187 |

- Ours is 2.1–3.1x smaller on a 32k window.
- Playwright MCP over CDP would attach to the shared browser, while concurrent episodes need their own contexts.
- Keeping our session also keeps grading, recall recording and replay in one tab without extra plumbing.

**Authenticated scripts.** `recall fetch URL [-X M] [-d BODY] [-H 'K: V']` runs `fetch()` inside the live tab with
`credentials: 'include'`, so session cookies attach automatically.
- Non-GET requests also get the page's CSRF token: an `X-CSRF-Token` header from the meta/input, plus the csrf field
  appended to form bodies.
- `recall lookup` and `recall replay` call the same tools as the MCP ones.
- No cookies are handed to the model, and nothing is sandboxed (functional-first, per the owner).
- The first smoke showed why automatic CSRF matters: POSTs from bash got 403 "invalid CSRF token" until it was added.

**`done`** takes `{status: success|infeasible, answer: string|number|list}`, both optional, and returns
`terminate: true`.
- Rows get `answer` as text: a list is joined with ", "; infeasible becomes "Not possible: <answer>", which existing
  graders accept.
- A plain-text "done" with no tool call is still accepted (`text_done`).

## Settings and reasons

- **Provider** (`agent/models.json`, written per episode): `openai-completions` with `baseUrl` = SGLang and model
  `mini`.
  - `reasoning: true`; `contextWindow: 32768`; `maxTokens: 8192`.
  - `samplingParams {temperature, seed}`.
  - compat: `supportsReasoningEffort: false` (SGLang Inkling has no effort knob), `supportsDeveloperRole: false`,
    `maxTokensField: "max_tokens"`.
  - `input: ["text"]`, plus `"image"` when screenshots are on.
- **Reasoning round-trip (verified).** pi replays earlier thinking under the field it arrived in:
  `reasoning_content`.
  - SGLang's Inkling template renders `reasoning_content` and ignores a `reasoning` field. Spike: the same history
    is 140 prompt tokens with `reasoning_content` and 26 with `reasoning`.
  - The end-to-end test asserts that every earlier turn's reasoning is sent back.
  - Usage carries `completion_tokens_details.reasoning_tokens`, which pi reports as `usage.reasoning`.
- **Compaction.** pi's own mechanism and prompt, unchanged; it triggers when context exceeds `contextWindow −
  reserveTokens`.
  - `reserveTokens: 16384` (pi's default) puts the trigger at 32768 − 16384 = 16384, which is the owner's ~16k.
  - `keepRecentTokens: 8000`. The default of 20000 is larger than the trigger, so it would keep everything.
  - Observed: 16–17k tokens drop to about 9.8–10.5k after compaction. The summary is a user message ("The
    conversation history before this point was compacted…").
  - Compaction model calls are counted in prompt/completion tokens and also reported as `compaction_*`.
- **Other settings.** `cacheWarming: off`; `retry: {enabled, maxRetries 3}`.
- **Step limit.** n_turns counts model steps, the same as Python. When the limit is reached we send `abort`.
- **Nudges.** If pi settles without `done`, we send one fixed message: "Continue: call a tool, or call done when the
  task is finished." After 3 nudges in a row the run ends.
- **Prompt (owner, 2026-12-05).** "Neutral" means pi's own default system prompt: preamble, `<tools>`, `<rules>`,
  `<docs>` and `<cwd>`. It is the same for every model. `PI_HARNESS_VERSION` is 5.
  - Version 2 put the facts in tool snippets and `<rules>` guidelines.
  - Since version 4 they are in tool descriptions, facts only:
    - done's description: call it when finished; the answer goes in `answer`; "infeasible" means change nothing and
      give the reason in `answer`;
    - browser_navigate's description (server side): the browser is already signed in to the task's sites;
    - recall_lookup's description (our recall relay): one sentence on the `recall` CLI.
  - Only done keeps a `promptSnippet`, its `<tools>` line.
  - harness_rev hashes `halo.ts` and the server-side tool definitions.
  - The rendered prompt starts "You are a coding assistant running inside pi…" (one run's full text was in the report
    of 2026-12-05).
  - The pi, pi2, pi_shots and pi_mc smokes below ran under version 1, the design-doc prompt passed with
    `--system-prompt`.
  - The user message gives the site, the start URL, the task, and "Limit: N steps. A step is one reply from you; a
    reply may contain several tool calls."
  - pi appends `<cwd>`. That cwd is always a neutral `/tmp/pi_ep_*/work`; `--pi-keep-dir` copies the folder at the
    end. Before this fix the kept path (`.../warm_forum.wa25.like_user_forum_4500_0/work`) leaked the template and
    condition into the pi, pi2 and pi_shots smokes below.
- **Fixed prompt overhead.** The first request is 3294 tokens with pi's default prompt (v2) and 2610 with the
  design-doc prompt (v1), vs 1702 for Python. Tool schemas alone are
  2303 vs 1066: read 235, bash 178, edit 358, write 155, done 240, browser tools 89–200 each, recall 146/175.
- **Row schema.** It is unchanged, so graders, chain mode and build_grpo keep working.
  - trajectory: OpenAI messages with `reasoning_content`.
  - Counts: n_tool_calls, n_turns, tool_calls_by_name, n_browser_actions, n_replays, n_replay_failures.
  - Tokens: prompt_tokens/completion_tokens (including compaction), reasoning_tokens (server-reported).
  - Times: model_time_s (sum of pi's per-call durationMs), tool_time_s (union of tool intervals).
  - end and error.
  - New fields: `harness.loop=pi`, `harness.pi` settings, `pi_version`, `compactions`, `n_fetches`,
    `n_screenshots`, `tools`.
  - `harness_rev` hashes `["pi", pi settings, harness config]`.

## Smoke results (box, seed 4500, temperature 0, concurrency 1, 8 train templates, cold and warm)

Templates:
- forum.wa22.upvote_newest, forum.wa25.like_user_forum
- forge.wa328.open_issue, forge.wa298.members_of_my_repo
- shop.wa257.cancel_orders, shop.wca10160.total_completed
- mail.real_gomail1.delete_brand, network.real_networkin10.connect_n

Results are in `runs/pi_smoke/{python_s4500,pi_s4500,pi2_s4500,pi_shots_s4500}` (pi2 = after the CSRF fix).
Mean per episode:

| run | cond | success | steps | tool calls | browser | replays | `recall fetch` | prompt tok | compl tok | wall s | model s | tool s | compactions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| python | cold | 0.62 | 17.4 | 24.1 | 22.1 | 0 | – | 148.7k | 4.83k | 14.0 | 11.9 | 1.8 | – |
| pi | cold | 0.75 | 18.4 | 18.4 | 8.1 | 0 | 16.9 | 175.5k | 4.71k | 16.3 | 8.9 | 1.8 | 1.1 |
| pi2 | cold | **0.88** | 15.4 | 15.4 | 5.8 | 0 | 23.8 | 139.6k | 4.95k | 18.3 | 10.0 | 2.2 | 1.1 |
| python | warm | **0.75** | 5.8 | 11.5 | 4.5 | 4.6 | – | 27.2k | 1.06k | 4.0 | 3.1 | 0.65 | – |
| pi | warm | 0.38 | 7.8 | 10.0 | 5.1 | 2.5 | 5.0 | 48.1k | 1.09k | 5.0 | 3.4 | 0.8 | 0 |
| pi2 | warm | 0.50 | 7.8 | 10.8 | 4.5 | 3.8 | 2.6 | 42.6k | 2.50k | 7.5 | 5.3 | 1.3 | 0.1 |

What the traces show, read by eye:
- **Cold: pi beats Python (7/8 vs 5/8).**
  - pi solves mail.delete_brand and network.connect_n, which Python lost to the turn limit. It does this by
    scripting `recall fetch` loops in bash, such as fetching 8 network pages in one step and grepping them.
  - Cost: raw HTML in tool output. Bash is 46–51% of the cold tool calls, with up to 52 fetches in one episode.
  - forge.open_issue fails in both harnesses.
- **Warm: pi is worse (4/8 vs 6/8). The main cause is the prompt, not the harness.**
  - The Python prompt tells the model to call recall_lookup first and to batch replays. The neutral pi prompt does
    not, so pi explores with the browser first and runs out of the small warm budgets (5–10 steps).
  - Failures were wa298 at 5 steps, wa328 at 8, connect_n at 8, and wa25 at 10, where the infeasible report was
    missed.
  - When pi does find a card it replays well, e.g. 11 replays in one step on wa22 and 9 on wa257.
  - For a harness-only comparison, run Python with the same neutral prompt.
- **Compaction is mostly sound.** It fired in 3 of 8 cold episodes (up to 4 times). The split-turn summaries kept the
  task, the progress and the element refs.
  - In the first pi run, forum.wa25 compacted 4 times and repeated the same checks after each one until the limit.
  - Peak request size stays at 13–17k vs 18k for Python, which instead shortens old snapshots.
- **Reasoning.** It is round-tripped on every turn.
  - reasoning_tokens are server-reported for pi but a tokenizer estimate for Python, so they are not comparable.
  - Completion tokens, which include reasoning, are comparable.

## Screenshots (`--pi-screenshots`)

- **Tool.** `browser_take_screenshot` returns a 1280x800 PNG of the viewport (clipped, not full page) plus one text
  line.
  - Since v4 it is on by default whenever the server takes images (research/browser-control-modality.md: optional,
    read-only, on demand). eval and collect check this once at start with a 1x1 PNG request, which a text-only
    SGLang answers with 400.
  - `--pi-screenshots` / `--no-pi-screenshots` force it on or off.
  - Only the newest image stays in context: before each model call, the extension's `context` hook replaces older
    tool-result images with "[older screenshot removed: only the newest is kept]".
  - Usage is logged per row (`n_screenshots`).
- **How pi sends it.** pi's openai-completions provider always sends tool-result images as a user message ("Attached
  image(s) from tool result:") right after the tool messages. It never puts them inside the tool message, and only
  does so when the model's `input` includes `"image"`.
- **The box servers run text-only.** Without `--enable-multimodal`, SGLang logs "Multimodal is disabled for
  inkling2_loop" and returns HTTP 400 "Model only supports text input" for any `image_url`.
  - `runs/gpus_serve.sh` now has `MM=1`, which adds `--enable-multimodal`, and `MEMFRAC`, which overrides the static
    memory fraction. The defaults are unchanged.
- **Image check** (`MM=1 MEMFRAC=0.78`, GPU 2, inside one gq job that restored the default server afterwards).
  - The test image is a 1280x800 PNG with the word PELICAN, sent after a tool call:

    | variant | prompt tokens | model read the word |
    |---|---|---|
    | text only | 136 | – |
    | image part inside the tool message | 781 (+645) | PELICAN |
    | image in a user message after the tool result | 792 (+656; the extra 11 is the text line) | PELICAN |

  - Both placements work, and usage counts the image at about 645 tokens, close to the 640 expected. pi uses the
    second placement.

**Smoke: text-only vs text+screenshots.** Same 8 templates, seed 4500, on the MM=1 server.
`runs/pi_smoke/pi_shots_s4500` is compared with `pi2_s4500`:

| run | cond | success | steps | tool calls | screenshots | prompt tok | compl tok | wall s |
|---|---|---|---|---|---|---|---|---|
| text-only (pi2) | cold | 0.88 | 15.4 | 15.4 | – | 139.6k | 4.95k | 18.3 |
| text+screenshots | cold | 1.00 | 12.8 | 12.8 | **0** | 99.2k | 2.41k | 10.5 |
| text-only (pi2) | warm | 0.50 | 7.8 | 10.8 | – | 42.6k | 2.50k | 7.5 |
| text+screenshots | warm | 0.38 | 7.6 | 9.8 | **0** | 44.9k | 1.13k | 5.1 |

- The model was offered `browser_take_screenshot` in all 16 episodes and never called it. The accessibility-tree
  snapshot was always enough for it.
- So the differences in the table (cold 8/8 vs 7/8, warm 3/8 vs 4/8, and the token and time gaps) are
  run-to-run noise. Two sources are likely: temperature 0 on SGLang is not bitwise deterministic, and the server
  config differed. The extra tool schema adds about 60 prompt tokens.
- That noise is about ±1 task in 8 per condition. Read every 8-task comparison in this file with that in mind.
- Measuring what screenshots are worth would need tasks where the text tree is not enough, or a forced-screenshot
  ablation. Neither was run.
- Not verified on the real server: the pi → SGLang image path inside a live episode. It is covered by the unit test
  (fake server) and the direct check above.

## Training data: what the model saw (closed gaps, 2026-12-04)

**Every model call is logged exactly as sent.**
- The extension's `before_provider_request` hook writes every request body to the episode's `requests.jsonl`. This
  is always on, not only with `--pi-keep-dir`.
- `model_call_segments` pairs the k-th request with the k-th assistant reply in the event stream. Failed and aborted
  calls are matched to their request and then skipped.
- The results go into `row["model_calls"]` = `{segments, n_requests, error}`, without repeating shared prefixes.
  - A segment is a run of calls where each request extends the previous one.
  - A compaction, or any other history rewrite, starts a new segment.
  - Call j saw `prompt + completion[:calls[j]]` and produced `completion[calls[j]]`.
- Text parts are joined into strings. Image parts are replaced by a marker, and the segment gets `images: true`.
- Compaction's own summary calls do not go through the hook; they stay in `row["compactions"]`.
- `row["tools"]` holds the tool schemas exactly as sent. `row["trajectory"]` stays the full, uncompacted record for
  analysis.

**build_grpo** (Halo offline GRPO: prompt + completions + rewards + tools; assistant-only loss via
`OFFLINE_GRPO_ASSISTANT_MARKER`):
- A pi episode's completion is its first segment, exactly as sent. Only the tool-call arguments become dicts;
  reasoning, nudges and text are untouched.
- Later segments start from that episode's own compaction summary, which no other sample shares. Each would be a
  singleton group with advantage 0, so they are not emitted.
- A compacted episode therefore trains its pre-compaction prefix with the whole-episode reward. Turns, tokens and
  tool errors are counted over the whole episode.
- `stats.json` reports `pi_model_calls` {in_rows, total, episodes_compacted}.
- Rows are dropped when they have no record (`pi_no_model_calls`) or an image in that segment (`pi_images`).

**build_sft:** one row per segment, exactly as sent.
- Episodes with a nudge or an image are dropped, because an exact row cannot remove the nudge turn.
- pi rows need `--max-tokens` of about 17000, since the prompt and tools alone are 2.6k tokens.

**Episode timeout.** `run_pi_episode(timeout_s=--episode-timeout)` aborts pi exactly as at the step limit.
- The partial trajectory, counts and model_calls are kept, and the episode is graded.
- `error = "episode timeout (Ns)"` maps to end class `turn_limit`, so END_CLASSES is unchanged.
- Any other exception in the loop also keeps the partial run (`error = "harness: ..."`, end class `error`).
- eval's outer `wait_for` is now a backstop at timeout + 120 s.

**`--extra-body` under pi.** collect passes it to `write_agent_dir`, which merges it into the model's
`samplingParams`. pi merges those into every request body (its keys win), as the OpenAI client's `extra_body` does for
the Python loop.

**Checked on the box** (`runs/pi_smoke/pi_mc2_s4500`, 3 cold episodes).
- Every call rebuilt from `model_calls` equals the request pi logged: 73 of 73 calls.
- Uncompacted episodes form one segment: forge.wa328 is 19 calls.
- Compacted episodes split at each compaction:
  - forum.wa25: 17 + 3 + 10 calls;
  - mail.delete_brand: 15 + 3 + 1 + 2 + 1 + 1 + 1 calls (7 compactions).
- So GRPO covers the first 50–63% of the calls of long, compacted episodes, and all calls of the rest.
- Row size is 70–110 KB.
- The first box run exposed a reply that was aborted before its request went out (the step limit was hit during
  compaction). Such replies are now dropped first when pairing.

## Isolation: keys and episode escapes (v6, 2026-12-05)

The cross-model pilot (research/xmodel-pilot.md) found two problems:
- `env` in bash showed every `*_API_KEY` of the caller.
- In 9 of 27 tier-3 episodes, Kimi found the shared Chromium's `--remote-debugging-port` with `ps aux` and drove the
  browser over CDP. That browser holds every concurrent episode's tabs. Models also read pi's config, ran `find /`,
  and curled the episode's MCP endpoint.

**Fixes:**
- **Environment allowlist.**
  - pi's process gets only PATH, LANG/LC_*, TERM, USER, LOGNAME, SHELL and the NODE_*/SSL cert variables, plus the
    provider key named by `--api-key-env` and our settings (HOME, TMPDIR, PI_CODING_AGENT_DIR, PI_OFFLINE, PI_HALO_*,
    RECALL_API).
  - bash gets less. The extension replaces pi's bash with pi's own `createBashToolDefinition` (same description and
    prompt lines) plus a `spawnHook` that keeps only PATH, HOME, TMPDIR, LANG/LC_*, TERM, USER, LOGNAME, SHELL,
    RECALL_API and pi's PI_SESSION_*/PI_MODEL variables.
  - So bash never sees the provider key or the PI_HALO_* settings. That includes the MCP URLs with the episode token.
  - Test: FOO_API_KEY, a *_TOKEN and the provider key are planted. Neither their names nor their values appear in
    bash `env` or in any request.
- **Per-episode HOME and TMPDIR** live in the episode's temp folder (`home/`, `tmp/`) and are deleted with it.
- **The debugging port: Landlock.** Every bash command runs as `bin/sandbox /bin/bash -c CMD`.
  - The sandbox applies a Landlock policy: Linux ≥ 6.7, ABI 4, unprivileged, no namespaces.
  - Files are readable only under /usr, /bin, /sbin, /lib*, /etc and pi-harness/bin, and readable and writable only
    in the episode's folder and /dev. Everything else is denied: other episodes, the repo and its .env, $HOME, and
    /proc, so `ps` fails.
  - TCP connect is allowed only to the episode's site ports and the harness API port. The browser's debugging port,
    the recall daemon, the model server and other episodes' sites are unreachable. TCP bind is denied.
  - Checked on the box (kernel 6.8, ABI 4): an allowed port answered 200 and a blocked one failed. `ps` failed (no
    /proc), `~/.bashrc` and `/alex` were denied, the episode folder was writable, and python3 and curl ran.
  - Where Landlock is missing (macOS dev, older kernels) bash runs unrestricted. Rows record `sandbox`
    ("landlock" or "none").

**Why Landlock over the other options:**
- (1) A non-TCP channel for the daemon: Chromium's only non-TCP channel is the pipe Playwright already holds. A CDP
  multiplexer over it would be a large, fragile change.
- (2) A per-episode browser context does not help. Contexts share one CDP endpoint, and a per-episode Chromium is
  just as findable with `ps`.
- (3) A network namespace or another user for bash: unprivileged user namespaces are blocked on the box
  (`apparmor_restrict_unprivileged_userns=1`), and there is no sudo.
- (4) Hiding the port from `ps` alone does not stop `ss`/`lsof` or a port scan, and Chromium has no CDP token.
- Landlock needs no privileges and blocks the port itself. It also covers files and /proc, and it leaves the daemon,
  Playwright and pi untouched: only bash is restricted.
- `recall fetch` and the site URLs keep working, because their ports are on the allowlist.

**Box runs before v6** (baseline on v3):
- gq workers and jobs have no `*KEY*`/`*TOKEN*`/`*SECRET*` variables. Jobs run `bash -lc`, and ~/.profile and
  ~/.bashrc export none. OPENAI_API_KEY=x is a dummy.
- So `env` there cannot leak a key.
- But bash is unsandboxed. It could reach the CDP port and read files such as `~/.hermes/.env` (present on the box).
  v6 closes both.

## Known gaps

- **Only the first compaction segment goes into GRPO.** Later segments start from a compaction summary that no other
  sample shares, so they cannot form a group. They are used for SFT (see "Training data" above).
- **Raw-HTML `recall fetch` is token-heavy.** Bash output is pi's own truncation (about 50 KB / 2000 lines). A
  text/markdown mode for fetch would cut prompt tokens, but it is not added: the owner said to keep pi's defaults.
- **Repetition after compaction** happened once (forum.wa25, 4 compactions).
- **No recall-first behaviour under the neutral prompt** (see the warm results). This is intended, and a matter for
  RL rather than the prompt.
- **The recall MCP is relayed** through our process rather than pi connecting to the daemon directly. The relay is
  needed for counting replays and binding the tab.
- **The Python loop still loses its trajectory on an episode timeout** (its `asyncio.wait_for`). Only pi stops
  itself at the timeout.
- **pi's default prompt is a coding-agent prompt** ("inspect files, run commands, and modify code", plus file-tool rules
  and the pi docs paths). This is the owner's choice. Its effect on web tasks is not yet measured: rerun the 8-task smoke
  under v2.
- **Screenshots need a multimodal server** (`MM=1`), which is not the default config on the box.
