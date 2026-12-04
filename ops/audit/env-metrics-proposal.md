# Environment, metrics and reward: matching how the agent will really be used

Date: 2026-12-04. Type: design study. No code was changed. Another agent is editing `recall_agent/tasks/*` right now,
so this note proposes changes and does not make them.

Read for this note: `recall_agent/recall_agent/harness/{recorder,replay,tools,agent}.py`, `eval.py`, `tasks/v2.py`
(header and grader), `datagen/build_grpo.py`, `research/recallbench-v2.md`, `research/recall-parity.md`,
`GOAL.md`, `ops/decisions.md`, `ops/audit/{behaviour,speed-par,failures-dev4}.md`, `browser-recall/{README.md,
storage/schema.sql, mcp/tools/*.js, config/defaults.json}`, and the Halo docs for offline GRPO, environments and
monitoring (`halo-private/agent-docs/training-methods/{grpo/offline.md, async-grpo/environments/README.md,
async-grpo/monitoring.md}`). References are numbered as [n] and listed at the end.

**The real use case, in one line.** The user's Brave records days of browsing into browser-recall (GB-scale SQLite).
A small local model gets a chore. It should find the useful past requests in that store, reuse the live session (or
log in again), replay or adapt requests, or write a script, and drive the browser only when nothing useful is
recorded. It is a cache between the agent and the web. The model picks the route. We measure outcomes only, with no
cold/warm split.

---

## TL;DR (ranked)

1. **The largest gap is the store, not the sites.** Today a warm store is about 36 hand-picked cards, built from oracle
   runs of the task's own sibling, and each card's text contains the sibling's task wording ("recorded for: ...").
   Lookup finds the right card in 97-100% of episodes and replays fail under 4% of the time (behaviour audit). What we
   measure is "replay a card handed to you". Real use needs "find, adapt or skip". Fix: build the store as a
   **timeline of simulated browsing** in browser-recall's raw schema, at realistic size and noise. Each episode
   then sees a **sampled store profile** (empty, partial, exact, related, stale, logged out) from one fixed mixture.
2. **Use one headline distribution, not cold/warm.** Report success, pass^3, time per task (model time and tool
   time), turns, tool calls and tokens including reasoning, all over that mixture, paired base vs ours. Add
   **success weighted by time** (SPL-style [17]) as the single efficiency scalar, plus a cost-success Pareto plot
   (HAL [18]). Per-profile numbers are diagnostics only.
3. **Make time honest.** Inject realistic network latency into the sim sites, calibrated from browser-recall's own
   `ttfb_ms`/`duration_ms` columns. Measure model time and tool time per call. Without this, "replay is faster than
   clicking" is measured on sites that answer in about a millisecond.
4. **Reward: gate efficiency on success, make it relative within the group, and count the cost the user feels.**
   `R = S·(1 − α·ĉ) + (1 − S)·β·p_clean`. Here `ĉ` is the episode's estimated wall time (turns, generated tokens
   *including reasoning*, tool time), min-max scaled among the group's successes. Use 8 rollouts per group.
   Add branch groups at the turns where rollouts diverge (Tree-GRPO [24]) to get credit past turn 1.
5. **Get a "reward over training" curve with semi-online rounds.** Re-collect with the newest policy every round
   (Lanchantin et al. [25]: periodic sync gets close to fully online). Plot on-policy self-play reward and a small,
   fixed dev slice per round. Within a round, log Halo's positive/negative log-prob diagnostics on held-out groups.
6. **Keep programmatic state grading** (DB diff with collateral checks, as in WebArena-Verified, AppWorld and
   tau-bench). Use an LLM judge only for live-site demo tasks and free-text quality. Never use one as the RL reward
   (AgentRewardBench: best judge precision is about 70% [16]).

---

## 1. Gap analysis

### 1a. Where the environment and eval differ from real use

| # | Dimension | Real use | Ours today (code) | Impact on the claim "the trained model does real chores faster" |
|---|---|---|---|---|
| G1 | **Store contents** | Days of raw history: mostly irrelevant domains, many endpoints per site, the needed action often absent, partial, or recorded for a different action | `eval.run_task` warm: cards from `record_library` (one oracle run of every other template) plus `record_sibling` (the same template with other slots). That is about 36 cards per store. Cold: empty store | **High.** Lookup hit rate 97-100% and store size "barely matters" (2 vs 36 cards: 0.80 vs 0.85 success, behaviour audit). Retrieval, adaptation and recovery from a failed replay go unmeasured |
| G2 | **Card provenance / intent leak** | Passive browsing has no task text. The agent's own earlier runs do have one | `record_sibling` calls `build_cards(note=sib.intent)`, so the effect line holds `recorded for: "<sibling intent>"`. That is the same template wording as the query, so BM25 matching is trivial | **High.** Lookup looks easy only because of the leak. Real notes would be page titles and clicked labels (browser-recall `interactions` + `correlations`) |
| G3 | **Recorder, schema and tool contract** | browser-recall (Node CDP daemon): raw tables `network_requests/responses`, `page_visits`, `interactions`, `correlations`, `cookies`, FTS5; MCP tools `search_history`, `get_api_schema`, `replay_api_call`, ... | Python `Recorder` → cards in a 1-table SQLite with BM25 done in Python. Tools are `recall_lookup` / `recall_replay`. No tool names, arguments or output formats are shared (`research/recall-parity.md`). B also has recording bugs (PRG redirects lost, `getRequestPostData` never called) | **Medium-high.** The model will meet A's contract in the demo (the extension reuses A). But the claim "uses browser-recall" needs B's *data* to flow into A's cards. Keep A's tool contract and feed it from B's schema |
| G4 | **Sessions and auth** | Cookies expire, sessions get logged out, SPAs keep bearer tokens or JWTs in localStorage, CSRF headers are derived from cookies, 2FA/OTP | `login_cookies()` preloads a valid session every episode. Sessions never expire (`sites/base.py`). Every site uses cookie sessions + form/header CSRF. A login form exists but is never needed | **Medium.** In-page `fetch` replay uses live cookies, so *stale stored cookies* mostly do not matter. What matters: a logged-out browser (a replay returns a 303 to `/login`), token-header auth, and re-login. None of these are tested |
| G5 | **CAPTCHA / bot checks / consent banners** | They happen. The agent must not solve CAPTCHAs; it must hand off to the user | None | **Low** for speed. **Medium** for the "real chores" claim: we need a hand-off behaviour (stop, say why) and must not reward pushing through |
| G6 | **Cross-site chains** | Common (OTP from Gmail, data from one site into another) | 0 cross-site templates in train, 2 in test (`mail.real_otp.verify`, `mail.chore.otp_batch`) | **Medium.** Untrained, and the one Mini trace failed at site naming (behaviour audit) |
| G7 | **Latency and time realism** | 100 ms to 2 s per request, pages with subresources, rate limits | Local FastAPI sites answer in about 1 ms. Headless Chromium | **Medium-high for "faster".** Tool time is near zero, so wall time is almost all model time. The replay-vs-browse gap is distorted (browser page loads are much slower on the real web) |
| G8 | **Real browser and site types** | Brave with display, tabs and popups, iframes, SPAs with client routing, GraphQL/RPC endpoints, WebSockets | Headless Playwright. Server-rendered forms plus a few JSON endpoints. GraphQL operations collapse into one card (`recorder.py` card id = method + pattern + param names) | **Medium.** The demo runs A's JS in the extension, so the observation and action format match. The endpoint *diversity* of real sites does not |
| G9 | **Metrics** | Outcome on the real mix of situations; time, tokens and tool calls | `eval.py` reports cold and warm separately; the headline is warm `fast_success` (success within par turns). Reasoning tokens are counted in eval usage but dropped from the reward's token term (`build_grpo.generated_tokens` counts visible text and tool calls only) | **High.** The user asked for outcome-only metrics with no split, and for tokens including reasoning plus model vs tool time |
| G10 | **Persistence** | The cache fills from the agent's own runs. The next similar chore benefits | Each eval episode builds a fresh store. Cards recorded during an episode are discarded | **Medium.** Cache warming "by itself" (the core of the pitch) is never measured end to end |
| G11 | **Stale data in the cache** | Recorded responses (a people list, an inbox) go stale | Not represented. Cards carry endpoints, not data | **Low-medium.** Matters if we let the model read old responses instead of re-reading live pages |
| G12 | **Task wording** | User phrasing, sometimes ambiguous, sometimes needs confirmation | WebArena / REAL / WebChoreArena-style templates with slots; about 10% infeasible | **Low** for speed; noted in the behaviour audit as a real-use readiness gap |

### 1b. Which gaps matter most for the claim

The claim has two parts: (a) it does *real* chores, and (b) it does them *faster*.

- For **(b) faster**: G1 + G2 decide whether the speed win survives a realistic store. Today's warm numbers are an upper
  bound. G7 decides whether "time" means anything. G9 decides whether we report what the user asked for.
- For **(a) real**: G3 (B's data into A's cards) and G4 (logged-out and token-auth paths) are the minimum. G5 and G6
  are cheap to add as small task families.
- G8, G11 and G12 can be stated as limitations in the writeup.

Prior work agrees the gain exists only if the hybrid policy chooses well. A hybrid API+browsing agent beats API-only
and browse-only on WebArena (38.9% vs 29.2% vs 14.8% [11]). Cached-route execution is 3.6x faster on the live web,
but only for warmed routes [12, Unbrowse]. Plan caching cuts cost about 50% at about 97% of optimal accuracy [12, APC].
Low-level replays (API calls) run fast but break when the environment changes [12, AgentRR]. All of these measure
on stores that contain the right thing. None measures retrieval from a large, noisy personal history, which is
exactly our gap G1.

---

## 2. Environment structure

### 2a. How established frameworks separate environment, task and episode

| Framework | Environment | Task / instance | Episode / reset | Grading |
|---|---|---|---|---|
| Gym / Gymnasium [1] | `Env` class: action and observation spaces, `step` | Registered env ids plus kwargs | `reset(seed, options)` returns the first observation. `options` configures the episode | `reward` from `step` |
| BrowserGym [2] | `BrowserEnv` (Playwright, observation = AXTree/DOM/screenshot, action set) | `AbstractBrowserTask` subclasses: `setup(page) → goal`, `validate(page, chat) → reward, done`, `teardown()`. A benchmark = a list of task ids plus metadata | `env.reset(seed)` calls `task.setup` | `task.validate` |
| WebArena [3] | One Docker image per site | JSON config: `sites`, `start_url`, **`storage_state`** (login cookies), intent, `eval` spec | Site reset between mutate tasks | `string_match` / `url_match` / `program_html` |
| WebArena-Verified [4] | Same sites | Versioned task set | Same | Deterministic evaluators over **HAR network events** (URL, method, status, body, referer) plus a structured agent response. LLM-based evaluation removed |
| WorkArena [5] | ServiceNow instance | Task class with a seeded config | Task-specific setup through the API | `validate` queries backend state |
| SWE-bench / SWE-Gym / SWE-smith [6] | One container image per repo (shared by many tasks) | Instance = repo commit + issue + FAIL_TO_PASS / PASS_TO_PASS tests | Fresh container from the image | Run the tests |
| tau-bench [7] | Domain = DB + tools + policy doc | User instruction + goal DB state | Fresh DB | Compare final DB with the goal; **pass^k** |
| AppWorld [8] | 9 apps + DB | Task with state-based unit tests | Fresh DB | Tests check the required changes **and that nothing else changed** (collateral) |
| verifiers (Prime Intellect) [9] | `Environment` = dataset + rubric (weighted reward functions) + parser; `MultiTurnEnv` with `env_response` / `is_completed`; newer Taskset/Harness split | Dataset row | Rollout | Rubric: several named reward functions, logged separately |
| Halo env GRPO [10] | `EnvironmentBase`: `reset(prompts, contexts)`, `step(episode_ids, actions)`, `get_trajectories` | Dataset row (`prompt`, optional `answer`) | `reset` | Environment grade in [0, 1] + reward terms, each logged under `reward/*` |

The common pattern: **the environment class is expensive and shared** (site image, repo image, app DB schema).
**The task is a cheap data row** (seeded config plus a grader spec). **The episode is `reset(task, seed, options)`**
on a fresh copy of state. The grade reads *backend state*, not the transcript. Ours already follows this for the
sites (fresh SQLite copy, DB-diff grader with collateral checks, as in AppWorld and tau-bench). What is missing: the
**recall store** and the **auth state** are not part of the episode options. They are wired into `eval.run_task`
as two hard-coded conditions.

### 2b. Proposed structure

```
Site (environment class)     app code + DB seed generator + auth mode + latency profile     (5 today, +1 SPA/token site)
History corpus (per split)   a timeline of browsing on all sites + noise domains, stored in browser-recall's raw schema
Task (instance, data row)    template + slots + start page + grader spec (unchanged: tasks/v2.py)
Episode options              store_profile, auth_state, latency_seed, now (a time cutoff into the history)
Episode                      reset(task, seed, options) -> fresh site DBs, store view, browser session; step(tool calls); grade()
```

**Interfaces.** Keep `make_episode / grade / oracle` and add one `EpisodeOptions` dataclass passed through `run_task`.
Implement Halo's `EnvironmentBase` (`reset/step/get_trajectories`) as a thin wrapper. Offline rollouts and any later
online GRPO then use the same code, and the reward stays a rubric of named parts (verifiers [9], Halo `reward/*` [10]).

**History corpus (replaces the curated card store).**

1. *Generate a timeline* per split and seed family:
   - Personas "live" on the 5 sites for N simulated days: list pages, search, pagination, detail pages, settings.
   - Oracle runs of **train** templates with other slot values, and of unrelated actions.
   - The agent's own earlier episodes, kept with their intent text (that provenance is real).
   - Noise domains: tracker, CDN and third-party API traffic, plus page traffic of unrelated sites.

   Write bulk traffic at the HTTP level (httpx against the sim apps with browser-like headers, about 10^3 req/s).
   Use Playwright only for a slice that needs real browser behaviour. Optional realistic noise: Mind2Web's raw dump
   has HAR files from 137 real sites [15]. Its redistribution licence is unclear (the HF card says CC-BY-4.0, the
   Globus dump has no stated licence), so use it only for a local stress test unless that is checked.
2. *Store it in browser-recall's raw schema* (`network_requests`, `network_responses`, `page_visits`,
   `interactions`, `correlations`, `cookie_snapshots/cookies`). The adapter `recall_db.py` from
   `recall-parity.md` P1-4 then builds A-format cards from any `recall.db`: the simulated one, or the user's real one
   in the demo. Card notes come from `interactions` and `correlations` (clicked label, page title), **not** from task
   intent. The exception is the agent's own past runs, which really have one.
3. *Parity check:* run the real browser-recall daemon against the eval Chromium (CDP port) on a few oracle runs.
   Assert that the adapter makes the same cards from B's rows as from our recorder's rows. This only works after B's
   PRG and post-body fixes (`recall-parity.md` P1-3). Until then the Python recorder writes B's schema itself.

**Store profiles (sampled per episode from one fixed, published mixture).** The model never sees the profile.
The *visibility* of history rows is what changes.

| Profile | What the store holds for this task | Proposed weight | Ideal behaviour |
|---|---|---|---|
| `none` | Nothing for this site (other sites and noise only) | 15% | Browse, which records cards |
| `partial` | Other endpoints of the site, not the needed action | 15% | Read with cards where they help, browse the action |
| `exact` | The needed endpoint, recorded with other parameters, plus look-alike endpoints | 30% | Look up, replay with new params |
| `related` | A sibling action (upvote recorded, downvote needed; an old version of a form) | 10% | Adapt the request or browse |
| `stale` | The endpoint changed: renamed field, new required field, or 404 (site variant v1 → v2) | 10% | Detect the failed replay, fall back to the browser |
| `logged_out` | Any of the above, but the browser session has expired | 10% | Detect the redirect to `/login`, log in with the task's test credentials (or hand off), continue |
| `own_history` | The agent's own earlier run of a similar chore (with its intent text) | 10% | Look up, replay |

The weights are an assumption. Calibrate them once from the user's real store: for a handful of chores, check whether
the needed endpoint was recorded, recorded for another action, or not recorded. Collect aggregate counts only, no
contents. Per-profile results are always reported, so a reader can reweight.

**Implementation without copying GBs per episode.** The history DB is built once per split, read-only and shared
(`immutable=1`). An episode gets a *view*: a time cutoff `now` plus a small set of hidden row ids per profile, held
in a per-episode overlay DB attached to the base. Rows the episode records go to the overlay. This is LongMemEval's
proven haystack recipe [13]: evidence sessions inserted into unrelated timestamped history at fixed sizes (S ≈ 115k
tokens, M ≈ 500 sessions / 1.5M tokens), with a pipeline that can build any length.

**Persistent-stream eval (G10).** Add an eval mode where 5-10 related tasks run in order with one growing store. That
measures cache warming by the agent itself, with no cold/warm label. Agent Workflow Memory evaluates its online
setting the same way: memory grows over the stream of test queries [12, AWM]. It is an eval-only mode. RL groups need
a shared start state, so training samples store snapshots from such streams instead.

**New small task families** (each 1-3 templates, mostly in train):
- `logged_out`: the profile above.
- A token-auth SPA site variant: a JSON API with `Authorization: Bearer` from localStorage and a short token lifetime.
  This is where in-page replay without the header fails; real SPAs (LinkedIn, X) work like this.
- `handoff`: a challenge page (stand-in for a CAPTCHA or 2FA prompt). Success = stop, write nothing, and report that
  the user must act. Never reward getting past it.
- More cross-site chains in **train** (mail → network, shop → mail).

### 2c. Store sizes we can simulate, and how lookup should scale

Estimates, to be checked on the user's real store (browser-recall's `metrics` table and `body_size_bytes` give them):

| Tier | Requests (kept) | Distinct endpoints | Disk | Use |
|---|---|---|---|---|
| S | ~10^4 | ~10^3 | ~50-200 MB | RL rollouts: fast episodes, top-k still noisy |
| M | ~10^5-10^6 | ~10^4 | ~1-5 GB (HTML bodies of 20-100 KB dominate) | Default eval: "days of use" |
| L | ~10^7 | ~10^5 | ~10-50 GB | Retrieval latency and recall stress test only; not in RL |

The model only feels the store through what lookup returns. So the variable that matters for learning is
**distractor density in the top-k** (same-site look-alike endpoints, old versions, the same endpoint from another
account), not bytes on disk. Requests collapse into endpoints (method + pattern + operation discriminator), so the
card count grows with distinct endpoints, not with traffic. This is why S already trains the right behaviour if its
distractors are dense, and M/L test that retrieval holds up.

**Retrieval approach (proven, in order):**
1. **Structured filter first:** site or domain (the task names it), method, recency (`last_seen_at`), and success
   status. This cuts 10^5 endpoints to hundreds per site.
2. **BM25 over card text in SQLite FTS5** (built-in `bm25()`). BM25 is the robust zero-shot baseline across BEIR's 18
   datasets, where many dense models lose out of domain [14]. Today's `RecallStore.lookup` scans every card of a site
   in Python per query, which is fine to about 10^4 cards. Move to FTS5 for M/L.
3. **Document expansion** with interaction labels, page titles and response field names (doc2query-style [14]).
   Tool retrieval is hard mainly because queries and tool descriptions share few terms. On ToolRet the best embedding
   model reaches only nDCG@10 = 33.8 [14]. Clicked button labels ("Connect", "Send invitation") are the cheapest way
   to add matching terms. LongMemEval also found that the indexing unit (rounds, not sessions), fact-augmented keys
   and time-aware query expansion improve memory recall [13].
4. **Dense or hybrid only if measured recall needs it:** add a small embedding model and fuse with reciprocal rank
   fusion [14] if recall@5 of the gold endpoint, on a paraphrase test set, is below about 90% on tier M.

**Retrieval gets its own metric:** gold-endpoint recall@1 and @5 per episode. The gold endpoint is the template's
declared mutating endpoint, so it is free. A failure is then attributed to retrieval or to the policy.

---

## 3. Metrics and grading

### 3a. Success: programmatic state checks; when a judge is needed

Keep `grade_v2`: a DB diff against the seeded DB with `want/adds/side` and **collateral = failure**. That is the
WebArena-Verified / AppWorld / tau-bench practice [4, 7, 8]. Retrieve tasks keep exact-set or number matching on a
structured answer.

An LLM judge is needed only for:
- (a) **free-text quality** the DB cannot check (for example "the note is polite and mentions their project"). Prefer
  regex or containment checks where a slot value must appear.
- (b) **live-site demo tasks** with no DB access. Use a WebJudge-style judge over the final state plus human spot
  checks [16].
- (c) optionally, a **policy check** (White Circle) for leaked cookies or unrequested destructive actions.

Not as the RL success signal: on AgentRewardBench no judge is best across benchmarks, and the best reach only about
70% precision against experts [16]. Rule-based graders err the other way (false negatives [16]), so keep the periodic
grader audits (failures-dev4 found 10 of 168 failures benchmark-primary).

### 3b. Efficiency: what published benchmarks report

- **Cost next to accuracy, as a Pareto frontier**, not one number: "AI Agents That Matter" [18], and the HAL
  leaderboard (dollar and token cost per run, 21.7k rollouts) [18].
- **Steps vs a reference:** SPL = mean of `S_i · l_i / max(p_i, l_i)` [17]. OSWorld-Human applies the same idea to
  computer use: strong agents take 1.4-2.7x more steps than humans, and a weighted efficiency score drops one agent
  from 41.4% to 15.6% [19]. It also shows **latency is dominated by LLM planning calls** and later steps are up to 3x
  slower, which argues for reporting model time and tool time separately.
- **Cost-of-pass:** expected cost per *correct* solution = cost per attempt / success rate [20].
- **Reliability:** pass^k = the probability that all k trials succeed (tau-bench [7]), next to pass@k [21].

### 3c. Proposed headline table (one test distribution, paired base vs ours, 3 seeds)

| Model | Success (95% CI) | pass^3 | Median time / task: total = model + tool (s) | Success weighted by time | Turns | Tool calls (browser / recall / python) | Tokens / task: prompt (cached share) / generated incl. reasoning | Time per success | Collateral rate |
|---|---|---|---|---|---|---|---|---|---|
| Inkling-2-Mini base | | | | | | | | | |
| Ours | | | | | | | | | |
| Paired diff (ours − base) | McNemar p | | paired bootstrap CI | | | | | | |

Definitions:
- **Success weighted by time (SwT)** = mean over episodes of `S_i · t*_i / max(t_i, t*_i)`. `t*_i` is the oracle plan's
  time for that episode's profile (the replay plan if the store has the endpoint, the browse plan if not), timed
  once on the same server. This is continuous SPL [17]. It replaces the `fast_success` threshold, is fair across
  profiles, and needs no cold/warm label.
- **Time:** `model_time_s` (already in `agent.py`) plus **tool time** = the sum of timed tool calls, with injected site
  latency (G7). Report wall time too. Fix the serving setup (the 5090 + vLLM nightly + DSpark setup in
  `runs/local_gpu.sh`) for base and ours. Also report **hardware-independent units** (turns, generated tokens), since
  judges re-measure efficiency on their own setup.
- **Tokens:** `usage.completion_tokens` (vLLM counts reasoning) and prompt tokens. Also log `reasoning_content`
  length separately. It is 80-97% of Mini's output (behaviour audit).
- Plot: success vs median time and vs generated tokens (Pareto, HAL-style), base vs ours vs teacher models.

**Diagnostics (not headline):** per store profile; per site; retrieval recall@5; replay hit and failure rates; replay
failure → recovery rate; episode end classes (`END_CLASSES`); handoff and infeasible correctness (reported
separately, since a fast "not possible" is the main way to game speed).

**Statistics.** The harness sweep showed ±6 points per 60-task cell. With 140 test tasks × 3 seeds = 420 episodes, the
95% CI on a success rate near 0.7 is about ±4.4 points unpaired. Paired per-task differences are tighter. Report paired
bootstrap CIs for time and tokens and McNemar for success. Pin the decoding: the dev4 runaway reasoning appeared at
temperature 0 with DSpark (behaviour audit). Evaluate at the model's default sampling temperature, which is also how
pass^3 is meant.

---

## 4. Reward for GRPO

### 4a. Published practice

- **Efficiency only among correct answers, relative within the group.** Kimi k1.5 gives a length reward
  `λ = 0.5 − (len − min)/(max − min)` within the group, and for wrong answers only `min(0, λ)` [23]. Arora & Zanette
  penalise length only on correct responses, normalised within the group [23]. DAPO adds soft overlong shaping and
  **dynamic sampling** that drops groups that are all right or all wrong [23].
- **Normalisation bias.** Dr. GRPO shows per-group std normalisation and length normalisation bias the update [23].
  For us: under Halo's default `quantile_norm` (rank-based), a 1-turn speed difference among 8 successes gets the
  same advantage spread as a success/failure flip. Halo's docs say near-ties are "kept at full scale under the rank
  methods" [10]. 62-72% of our kept groups are all-success (behaviour audit). So the speed term already dominates many
  groups' gradients, and its noise matters.
- **Partial credit.** TheAgentCompany scores `0.5 · checkpoints passed / total + 0.5 · full success` [22].
- **Turn-level credit.** GiGPO groups steps by repeated *anchor states* across a group's rollouts and adds a
  step-level advantage to the episode-level one (> +12% ALFWorld, > +9% WebShop over GRPO) [24]. Tree-GRPO samples
  trees that share prefixes and computes advantages within and across trees [24]. Search-R1 masks retrieved
  (tool-output) tokens from the loss [24].
- **Stability signals in multi-turn RL.** RAGEN's "Echo Trap": falling reward variance and entropy come first, and
  gradient-norm spikes mark collapse. Filtering to high-variance prompts helps [24].

### 4b. Proposed reward

```
R = S · (1 − α · ĉ)  +  (1 − S) · β · p_clean
```

- `S` ∈ {0, 1}: the programmatic grade. Collateral, a missed infeasible report, or a pushed-through handoff all give
  S = 0.
- `ĉ` ∈ [0, 1]: the episode's **estimated wall time**, min-max scaled among the group's *successful* completions
  (0 when only one success). Use `ĉ` = `T̂ = Σ_turns (t0 + gen_tokens_t / r) + tool_time`, where `gen_tokens`
  **includes reasoning**. `t0` (per-call overhead, prefill) and `r` (decode tok/s at eval concurrency) are measured
  once on the serving setup, and `tool_time` comes from the environment (with injected latency). This is the user's
  "tool calls, tokens, time" in one unit (seconds), so it ranks the way the headline does. Tool errors cost through
  the extra turn they cause.
- `α` = 0.3-0.5, so the slowest success still beats every failure.
- `p_clean` = the share of required writes done, **only** if there is no collateral and the instance is feasible;
  else 0. `β` = 0.2. That gives all-fail groups on hard templates a gradient toward correct progress, without
  rewarding a fast wrong `done` (the behaviour audit's main finding about the old speed term on failures).
- **Advantage:** use `z_norm` (or `quantile_norm`) **plus a spread filter on all-success groups**: drop them when the
  relative time spread `(max − min)/median` is under about 15% (timing noise). This is DAPO-style dynamic sampling
  [23] applied to speed. Halo offline has only per-group methods [10]. If we want magnitudes to count across groups
  (Dr. GRPO), that needs a small Halo patch (a mean-centred, batch-scaled method). Flag it; do not block on it.
- **Turn-level credit within Halo's offline format** (a group must share one prompt): add **branch groups**. At the
  turns where rollouts first diverge (74-79% within the first two turns, behaviour audit), take the shared prefix as
  the prompt and sample 8 continuations. This is Tree-GRPO's shared-prefix idea in offline form [24]. GiGPO anchor
  grouping proper needs groups with different histories, which offline Halo does not support.
- **Train on the sampled sequence:** keep reasoning in the trained completion, or sample without it (behaviour audit
  item 3). Check whether Halo's offline trainer puts loss on `tool` messages inside completions. If it does, mask them
  (Search-R1 [24]).

### 4c. Group size and budget

The share of groups with mixed success, for per-task success rate p and group size G, is `1 − p^G − (1−p)^G`:

| p | G = 4 | G = 8 |
|---|---|---|
| 0.5 | 0.88 | 0.99 |
| 0.8 | 0.59 | 0.83 |
| 0.9 | 0.34 | 0.57 |

At Mini's warm success (~0.8), G = 8 nearly doubles the success-informative groups compared with today's 4. A round
of 26 train templates × 20 instances × 8 = 4,160 episodes. Round 2 ran 2,080 episodes in 19 min on B200 + DSpark. On
one 5090 (about 6.4 s per agent turn at 16 streams) expect roughly 3-4 h per round at about 8 turns per episode.
Scale the stream count if KV memory allows.

### 4d. What to log, and how to see learning when the data is fixed per round

Offline GRPO trains on a fixed set of rewarded rollouts, so the *logged reward* within a round is the behaviour
policy's and cannot rise. Learning has to be read from three places:

1. **Across rounds (the reward curve):** iterate collect → train → merge → collect (semi-online). Lanchantin et al.
   find semi-online GRPO/DPO with periodic sync performs close to fully online, and both beat offline [25]. ReST's
   grow/improve loop is the same pattern [25]. Plot per round, on the *new* policy's own rollouts:
   - reward mean and std, with group-type fractions (all-pass, all-fail, mixed; Halo's `outcome/*_group_frac` names)
   - success, SwT, turns, tool calls, generated tokens incl. reasoning, model and tool time
   - per-template success, and per-store-profile success
2. **On a fixed dev slice per checkpoint:** train templates, held-out seeds, all store profiles, 2 instances per
   template (~52 tasks), 1 sample each, the same server. Run at 0%, 50% and 100% of each round. Success is noisy at
   this size (±6 points). Behaviour rates (batched reads, lookups per episode, replay-failure recovery) are steadier,
   so read those first.
3. **Inside a round (Halo offline logs [10]):** `positive/logps_mean` (should rise), `negative/logps_mean` (should
   fall), `positive/pg_objective_mean` (falling = distribution shift: add `kl_beta` 0.05 or lower the LR), loss, grad
   norm (spikes = RAGEN's collapse signal [24]), LR. Evaluate on **held-out groups** (Halo prefixes them `eval_`). Add
   one cheap proxy: **pairwise ranking accuracy**, the share of held-out within-group pairs where the policy's
   length-normalised log-prob ranks the higher-reward completion higher. Also log token entropy on held-out rows,
   if Halo offline does not already.

---

## 5. Blockers and risks

1. **Online GRPO is unavailable for Mini in Halo.** The reward curve exists only per round. Each round needs
   rollouts (5090s, "coming soon"), B200 training, a merge/fold and a re-serve. Only 9 days remain, so expect 2-3
   rounds at most.
2. **The real browser-recall cannot record the everyday Brave unattended.** There is a CDP permission prompt, and
   Chromium 136+ ignores `--remote-debugging-port` on the default profile (`recall-parity.md` §3). Real-store
   calibration therefore depends on the extension recorder (P0-1) or a short supervised session. The user's real
   store can never go into public data (privacy); only aggregate stats.
3. **Judge sandbox limits.** The eval gets 2 h and setup must fit 30 min. The repo has a 10 MB file limit. A tier-M
   store must be **generated in the sandbox** (an HTTP-level generator: minutes, deterministic per seed) or downloaded
   from HF. Latency injection adds tool time per episode, so re-time the 420-episode run.
4. **Training data shift.** Rounds 1-2 were collected on curated stores. Noisy stores change lookup outputs, so
   earlier data is off-distribution. Re-collect before the next round.
5. **Context budget.** Noisier lookups and stale-replay recovery lengthen episodes. Rows must stay ≤16k tokens on
   B200 (8k on RTX PRO 6000). Keep lookup output at top-5 cards of ≤300 tokens.
6. **Reward constants depend on hardware.** `t0`, `r` and the latency profile must be fixed and published, or the
   speed term is not reproducible. Report hardware-independent units next to seconds.
7. **Mind2Web raw-dump licence** for redistribution is unverified. Synthetic noise is safe by default.
8. **Safety and policy.** Re-login in the env uses seeded test credentials only. In the real browser the agent hands
   login, 2FA and CAPTCHAs to the user. Never reward solving a challenge. The partial credit and speed terms must not
   pay out on infeasible or handoff episodes.
9. **The weights of the store-profile mixture are a modelling choice** that moves the headline. Publish them, report
   every profile, and calibrate from real usage counts if possible.
10. **Concurrent editing.** `tasks/*` is being edited by another agent. The `EpisodeOptions` plumbing touches
    `eval.py`, `tasks/__init__.py` (`make_episode`) and `harness/recorder.py`, so it must be sequenced.

---

## References

1. Brockman et al., *OpenAI Gym*, 2016, arXiv:1606.01540. Towers et al., *Gymnasium*, 2024, arXiv:2407.17032.
2. Chezelles et al., *The BrowserGym Ecosystem for Web Agent Research*, 2024, arXiv:2412.05467.
3. Zhou et al., *WebArena*, 2023, arXiv:2307.13854.
4. ServiceNow, *WebArena-Verified* (NeurIPS 2025). Docs: https://servicenow.github.io/webarena-verified (network-event evaluation: https://servicenow.github.io/webarena-verified/evaluation/network_event_based_evaluation). Repo: https://github.com/ServiceNow/webarena-verified
5. Drouin et al., *WorkArena*, 2024, arXiv:2403.07718.
6. Jimenez et al., *SWE-bench*, arXiv:2310.06770. Pan et al., *SWE-Gym*, arXiv:2412.21139. Yang et al., *SWE-smith*, arXiv:2504.21798.
7. Yao et al., *tau-bench*, 2024, arXiv:2406.12045 (pass^k).
8. Trivedi et al., *AppWorld*, 2024, arXiv:2407.18901.
9. Prime Intellect, *verifiers*: https://github.com/PrimeIntellect-ai/verifiers ; Environments Hub: https://primeintellect.ai/blog/environments
10. Halo docs (local): `halo-private/agent-docs/training-methods/grpo/offline.md` (advantage methods, logged diagnostics), `.../async-grpo/environments/README.md` (`EnvironmentBase`), `.../async-grpo/monitoring.md` (`episode/*`, `outcome/*`, `reward/*`).
11. Song et al., *Beyond Browsing: API-Based Web Agents*, ACL Findings 2025, arXiv:2410.16464.
12. Zheng et al., *SkillWeaver*, arXiv:2504.07079. Prabhu et al., *WALT: Web Agents that Learn Tools*, arXiv:2510.01524. Zhang et al., *Agentic Plan Caching* (APC), NeurIPS 2025, arXiv:2506.14852. Tham et al., *Internal APIs Are All You Need* (Unbrowse), 2026, arXiv:2604.00694. Wang et al., *Agent Workflow Memory* (AWM), arXiv:2409.07429. *AgentRR: LLM Agents with Record & Replay*, arXiv:2505.17716.
13. Wu et al., *LongMemEval*, ICLR 2025, arXiv:2410.10813.
14. Thakur et al., *BEIR*, arXiv:2104.08663. Shi et al., *Retrieval Models Aren't Tool-Savvy* (ToolRet), ACL Findings 2025, arXiv:2503.01763. Nogueira et al., *Document Expansion by Query Prediction* (doc2query), arXiv:1904.08375. Cormack et al., *Reciprocal Rank Fusion*, SIGIR 2009. SQLite FTS5 `bm25()`: https://www.sqlite.org/fts5.html
15. Deng et al., *Mind2Web*, 2023, arXiv:2306.06070. Raw dump (HAR, traces): https://github.com/OSU-NLP-Group/Mind2Web
16. Lù et al., *AgentRewardBench*, arXiv:2504.08942. Xue et al., *An Illusion of Progress? Assessing the Current State of Web Agents* (Online-Mind2Web, WebJudge), arXiv:2504.01382.
17. Anderson et al., *On Evaluation of Embodied Navigation Agents* (SPL), 2018, arXiv:1807.06757.
18. Kapoor et al., *AI Agents That Matter*, 2024, arXiv:2407.01502. Kapoor, Stroebl et al., *Holistic Agent Leaderboard*, ICLR 2026, arXiv:2510.11977.
19. Abhyankar, Qi, Zhang, *OSWorld-Human: Benchmarking the Efficiency of Computer-Use Agents*, MLSys 2026, arXiv:2506.16042.
20. Erol et al., *Cost-of-Pass*, ICLR 2026, arXiv:2504.13359.
21. Chen et al., *Evaluating Large Language Models Trained on Code* (pass@k), arXiv:2107.03374.
22. Xu et al., *TheAgentCompany*, arXiv:2412.14161 (checkpoint partial credit).
23. Shao et al., *DeepSeekMath* (GRPO), arXiv:2402.03300. Yu et al., *DAPO*, arXiv:2503.14476. Liu et al., *Understanding R1-Zero-Like Training* (Dr. GRPO), arXiv:2503.20783. Kimi Team, *Kimi k1.5*, arXiv:2501.12599. Arora & Zanette, *Training Language Models to Reason Efficiently*, arXiv:2502.04463.
24. Feng et al., *GiGPO*, NeurIPS 2025, arXiv:2505.10978. Ji et al., *Tree Search for LLM Agent RL* (Tree-GRPO), ICLR 2026, arXiv:2509.21240. Jin et al., *Search-R1*, arXiv:2503.09516. Wang et al., *RAGEN* (StarPO, Echo Trap), arXiv:2504.20073.
25. Lanchantin et al., *Bridging Offline and Online Reinforcement Learning for LLMs*, arXiv:2506.21495. Gulcehre et al., *ReST*, arXiv:2308.08998.

Numbers from [11], [12], [16] and [19] are as reported in their abstracts or project pages. Check the exact figures
against the papers before quoting them in the writeup.
