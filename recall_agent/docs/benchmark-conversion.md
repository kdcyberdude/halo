# Which benchmark to convert into our RL training and eval environment

Researched 2026-12-04. This follows up `benchmark-for-recall-replay.md`. Template counts marked (computed) were read this session from the WebArena-Verified dataset through the [HF dataset viewer](https://datasets-server.huggingface.co/rows?dataset=AmineHA/WebArena-Verified&config=default&split=full&offset=0&length=100). REAL task counts were counted from the [agisdk repo tree](https://github.com/agi-inc/agisdk).

## Verdict

No established benchmark can be run as-is at RL scale: thousands of episodes, each on fresh state, 16–48 in parallel in one container. Two options were ruled out:

- **WebArena-Verified** cannot reset per episode cheaply.
- **REAL** keeps its state in the browser and its sites are vendor-hosted, so there is nothing to record or replay.

**Recommended approach (credible and doable in about 2 days):** port **WebArena-Verified task templates** onto our resettable Python sites. Keep the intent wording, the slot types and the source `intent_template_id`. Grade by DB state, which is what Verified says it checks for state-changing tasks. Add a "bulk lift" of N items (WebChoreArena-style tedium). For the LinkedIn-like site and a small mail site, port **REAL's NetworkIn and GoMail goals** (Apache-2.0). Split train and test **by template**. An optional real WebArena-Verified `shopping_admin` slice can serve as a supplementary external-validity check that we run ourselves.

## 1. WebArena-Verified ([repo](https://github.com/ServiceNow/webarena-verified), Apache-2.0)

### Can it run at RL scale? No.

| Site | Compressed pull ([Docker Hub API](https://hub.docker.com/v2/repositories/am1n3e/webarena-verified-gitlab/tags)) | On disk ([docs](https://servicenow.github.io/webarena-verified/latest/environments/)) | RAM / boot |
|---|---|---|---|
| shopping_admin (Magento) | 1.25 GB | 2.9 GB (orig. 19.9) | ~1.63 GiB; Docker launch 9.0 s ([WebServ](https://arxiv.org/html/2510.16252v1) Table 2, shopping) |
| shopping (Magento) | 5.42 GB | 13.3 GB (orig. 117) | similar to shopping_admin |
| reddit (Postmill) | 4.57 GB | 8.41 GB (orig. 107) | n/r |
| gitlab | 22.0 GB | 31.6 GB (orig. 155) | "Minimum 4GB RAM", "may take several minutes" to start ([gitlab page](https://servicenow.github.io/webarena-verified/latest/environments/gitlab/)) |
| map / wikipedia | 3.3 GB / 0.1 GB | +~60 GB / +~100 GB data | skip |

- **Reset tooling.** Each image runs `env-ctrl` on port 8877 with `/status`, `/init`, `/health` and `/reset` ([env control docs](https://servicenow.github.io/webarena-verified/latest/environments/environment_control/)). The docs do not say what `/reset` restores or how long it takes. The original WebArena reset is "remove the containers and re-run them". AgentLab's automatic instance reset takes **~5 min** and does not support multiple instances ([AgentLab](https://github.com/ServiceNow/AgentLab)).
- **Cost at our scale.** 48 fresh `shopping_admin` copies need about 78 GiB RAM, with a ~9 s launch plus MySQL warm-up per episode. GitLab costs minutes per reset. WebServ (Incus clones) gets 1.8 s launch and 28 MiB per clone, with 200+ concurrent copies on a 128-vCPU, 1 TiB host. However, **no code URL** is given in [the paper](https://arxiv.org/html/2510.16252v1).
- **Lighter variants.**
  - **WebArena-Lite** has 165 human-verified test tasks plus 647 train tasks ([WebRL](https://arxiv.org/pdf/2411.02337), [WebAgent-R1](https://arxiv.org/html/2505.16421v2)) on the *same* Docker sites, so it has the same reset problem.
  - **WebArena-Infinity** ([repo](https://github.com/web-arena-x/webarena-infinity), MIT; 10 envs, 1,260 tasks per [the summary](https://osu-nlp-group.github.io/GUI-Agents-Paper-List/papers/webarena-infinity-generating-browser-environments-with-verifiable-tasks-at-scale)) is lightweight, with `server.py` + `/api/reset`. But each app is a client-side SPA that `PUT`s its **whole state blob** to `/api/state`, so there are no per-action backend requests to record or replay. It does not fit the recall idea. Its gitlab-plan-and-track app has 140 tasks, mostly single-item ("Close the Safari login page blank screen bug").
- **Grading in Verified.**
  - mutate tasks: `NetworkEventEvaluator`, meaning the expected backend request must appear in the HAR.
  - retrieve tasks: `AgentResponseEvaluator`, which compares a structured answer.
  - The abstract also says it verifies backend state for state-changing tasks ([NeurIPS abstract](https://neurips.cc/virtual/2025/loc/san-diego/124576)).
  - The Hard subset has 258 tasks per the repo, but the abstract says 137 tasks and 83% cheaper.

### Template candidates that are bulk, multi-item or repeat-heavy and map onto our 4 sites (computed)

All mutate templates below are graded in Verified by `NetworkEventEvaluator` plus `AgentResponseEvaluator` (status). In our port, every one is graded by DB state plus a collateral check.

| WA id | Intent template (Verified) | WA site | Inst. | Our site / endpoint (✓ = exists today) | Bulk lift |
|---|---|---|---|---|---|
| 25 | Like all submissions created by {{user}} in forum {{forum}} | reddit | 6 | forum vote ✓ (≈ v1 `bulk_upvote_user`) | native multi |
| 1510 | DisLike all submissions created by {{user}} in forum {{forum}} | reddit | 6 (1 infeasible/retrieve) | forum vote ✓ | native multi + infeasible case |
| 24 | Thumbs down the top {{k}} post ever in {{forum}} | reddit | 5 | forum vote ✓ | "top k posts" |
| 22 | Upvote the newest post in {{forum}} forum | reddit | 5 | forum vote ✓ | newest k |
| 4 | Subscribe to the "{{forum}}" forum from the page of the {{post_selector}} post | reddit | 5 | forum subscribe ✓ | list of forums |
| 6 | Change my bio to "{{content}}" in the discussion forum | reddit | 5 | forum settings ✓ | – |
| 27 | Edit my post on {{post}} by adding a line to the body that says "{{content}}" | reddit | 5 | forum edit ✓ | all my posts in f/X |
| 19 | Post in {{forum}} forum with title "{{title}}" | reddit | 5 | forum submit ✓ | N posts |
| 330 | Follow {{account_list}} on Gitlab | gitlab | 5 | forge follow ✓ | native multi |
| 351 | Add the following users to {{repo}} as {{role}}: {{user_list}} | gitlab | 5 | forge members ✓ | native multi |
| 293 | Invite {{collaborator_account_list}} as collaborator(s) to {{repo}} repo | gitlab | 5 | forge members ✓ | native multi |
| 999 | Assign the issue regarding {{issue}} {{issue_location}} to {{account}} | gitlab | 5 | forge assignee ✓ | issues matching a label |
| 328 | Open an issue with title "{{title}}" to {{issue}} in the repository {{repo}} | gitlab | 6 | forge issue create ✓ | N issues |
| 361 | Set my gitlab status as {{status}} | gitlab | 5 | forge status ✓ | – |
| 354 | Star the top {{number}} most starred repos in Gitlab | gitlab | 5 | forge star (new, small) | native multi |
| 257 | Cancel order {{id}} | shopping_admin | 5 | shop cancel ✓ | list of ids / predicate (≈ v1 `bulk_cancel_pending`) |
| 280 | Notify {{name}} in their most recent pending order with message "{{message}}" | shopping_admin | 5 | shop order comment ✓ | each customer in list |
| 242 | Disable {{product}} from the site, they are facing some quality issues | shopping_admin | 5 | shop product status ✓ | list |
| 287 | Mark all {{product}} as out of stock | shopping_admin | 5 | shop stock ✓ | native multi (all variants) |
| 742 | {{action}} the price of {{config}} by {{amount}} | shopping_admin | 6 | shop product edit ✓ | native multi (all matching configs) |
| 246 | Delete all {{review_type}} | shopping_admin | 6 | shop reviews admin (new) | native multi |
| 284 | Update order #{{order}} with the {{service}} tracking number {{tracking}} | shopping_admin | 5 | shop tracking (new, small) | list of (order, tracking) pairs |
| 240 | Modify the address of order #{{order_id}} to {{address}} | shopping_admin | 5 | shop order address (new) | – |
| 237 / 243 | Set all {{brand}} shirts to on-sale status / Approve reviews with four stars or higher | shopping_admin | 1 / 1 | shop | native multi |

WebArena has no LinkedIn-like or mail site. For those, port the REAL goals in §2.

### Published success rates, for calibration

| Benchmark | System | SR | Source |
|---|---|---|---|
| WebArena (812) | WebTactix (DeepSeek v3.2) / OpAgent | 74.3% / 71.6% | [Steel leaderboard](https://leaderboard.steel.dev/leaderboards/webarena.md) |
| WebArena | Claude Mythos Preview / GPT-5.4 / Sonnet 4.6 / Gemini 3.1 Pro (raw models) | 68.7 / 62.3 / 59.2 / 58.4% | [awesomeagents](https://awesomeagents.ai/leaderboards/web-agent-benchmarks-leaderboard/) (via benchlm; self-reported) |
| WebArena | A3-Qwen3.5-9B / NNetNav Llama-8B / Llama3-8B-chat | 42.1 / 16.3 / 3.3% | Steel |
| WebArena-Verified | Muse Spark 1.1 / Qwen3.8-27B / LFM3-1.7B / LFM2.5-24B-A2B | 69 / 64.8 / 38.4 / 26.8% (full vs hard not stated; self-reported) | [benchlm](https://benchlm.ai/benchmarks/webarena-verified), [llm-stats](https://llm-stats.com/benchmarks/webarena-verified) |
| WebArena-Lite (165) | o3 / o4-mini / GPT-4o (prompting) | 39.4 / 36.9 / 13.9% | [WebAgent-R1](https://arxiv.org/html/2505.16421v2) |
| WebArena-Lite | Qwen2.5-3B: prompt → BC → RL | **6.1 → 20.0 → 33.9%** | WebAgent-R1 |
| WebArena-Lite | Llama3.1-8B: prompt → WebRL / WebAgent-R1 | 8.5 → 42.4 / 44.8% | WebAgent-R1 |
| WebChoreArena (532, tedious) | GPT-5 / Sonnet 4 / Gemini 2.5 Pro / GPT-4o (BrowserGym) | 48.3 / 37.4 / 36.8 / 3.4%; human 50.2% | [WebChoreArena](https://arxiv.org/html/2506.01952) Table 1 |

Calibration takeaways:

- Frontier models sit at **~60–70% on WebArena but ~37–48% on the tedious WebChoreArena variant**. Bulk/memory-heavy tasks are what keep frontier models below 100%.
- Small models start near 5–10% and RL lifts them to 30–45% (WebAgent-R1, WebRL). That is the trajectory the judges will recognise.

## 2. REAL / agisdk ([paper](https://arxiv.org/html/2504.11543v2), [repo](https://github.com/agi-inc/agisdk), Apache-2.0)

| Question | Answer |
|---|---|
| Open source / self-hostable? | **No.** The repo holds the harness, task JSONs and eval scripts only. The sites are vendor-hosted on Vercel; for example, the task file points to `https://real-networkin-…-real-sites.vercel.app/`. No site source is in the repo tree. |
| Real backend requests? | **No.** State lives in browser **localStorage**. `/finish` dumps the state diff, `/clear` resets, and `/submit` posts to REAL's API. Nothing server-side can be replayed. |
| Clones | 11: Omnizon (Amazon), DashDish (DoorDash), FlyUnified (United), Staynb (Airbnb), GoCalendar, **GoMail (Gmail)**, OpenDining (OpenTable), **NetworkIn (LinkedIn)**, Udriver (Uber), TopWork (Upwork), Zilloft (Zillow) |
| Tasks (computed) | v1: 112 (networkin 10, gomail 8). v2: 121 (networkin 10, gomail 21). Hand-written one-offs, not parameterised templates. |
| Grading | Action tasks: Python checks on the `/finish` state JSON (e.g. `eval_networkin_1.py` looks for `followedCompanies`). Retrieval tasks: rubric LLM judge. |
| Published scores (v1, 112 tasks) | Claude 3.7 Sonnet Thinking 41.1%, Gemini 2.5 Pro 38.4%, o3 34.8%, GPT-4o 14.3%, Llama-3.3-70B 10.7%, Qwen2.5-VL-32B 2.7%, Llama-3.1-8B 1.8% |

The **wording** is still useful for the network and mail sites. These are bulk goals:

- v2 networkin-1: "Follow some popular companies and also make sure to follow microsoft."
- networkin-10: "Connect with 3 new people"
- networkin-6: "Invite someone working in the tech industry living in new york…"
- gomail-1: "Mark all my emails as read and delete all amazon related emails."
- gomail-11: "Delete emails older than 2 months ago"
- gomail-17: "Archive the emails received today"
- gomail-21: "Snooze all "alerts" emails for the next 7 days"

## 3. Other benchmarks checked

| Benchmark | Fits? | Why |
|---|---|---|
| **WebChoreArena** ([site](https://webchorearena.github.io/), Apache-2.0) | Partly: **cite and borrow the task style** | 532 tedious tasks (Massive Memory, Calculation, Long-Term Memory) on the 4 WebArena sites. This is exactly the bulk/tedious framing, but it needs the same heavy Docker sites. |
| OpenApps (Meta, [paper](https://arxiv.org/html/2511.20766v1), [repo](https://github.com/facebookresearch/OpenApps)) | Lightweight, but few tasks | 6 FastHTML Python apps at <10 MB each, state-based reward, parallel runs. Only 15 simple tasks, and the license is CC-BY-NC. A possible unseen-site generalisation probe, not the main eval. |
| WebArena-Infinity | No | Client-side state blob (see §1) |
| WebArena-Lite, VisualWebArena, ST-WebAgentBench | No | Same WebArena-style Docker stacks (ST-WebAgentBench adds SuiteCRM); per-episode reset is too slow |
| TheAgentCompany ([paper](https://arxiv.org/html/2412.14161v3)) | No | 175 tasks on self-hosted GitLab, RocketChat, ownCloud and Plane; heavy. Best model 30.3%. |
| WorkArena | No | Needs a hosted ServiceNow instance |
| Online-Mind2Web, BEARCUBS, AssistantBench, WebVoyager | No | Live web: not resettable, not deterministic |
| WebLINX, Mind2Web | No | Static recordings |
| MiniWoB, WebGames | No | Toy or client-side |

## 4. Recommendation: "RecallBench-WA", WebArena-Verified templates on our resettable sites

### Why this is the credible choice

- Every test template names its WebArena-Verified `intent_template_id` (or REAL task id) and keeps the original wording, apart from site renames such as Gitlab→Forge. The task distribution is therefore borrowed from the most-cited web benchmark, not invented.
- Grading is by DB state, which is stricter than Verified's network-trace check.
- The infrastructure stays ours: fresh SQLite per episode, in-process, no Docker. This meets the SPEC's judge-rerun rule.

### Plan (~2 days)

1. **Day 1: port 30 templates.**
   - forum 8: 25, 1510, 24, 22, 4, 6, 27, 19.
   - forge 7: 330, 351, 293, 999, 328, 361, 354.
   - shop 9: 257, 280, 242, 287, 742, 246, 284, 240, 237.
   - network 3 from REAL NetworkIn: follow companies, connect with N, invite matching people.
   - mail 3 from REAL GoMail: bulk delete/archive by sender or age, plus one **cross-site OTP** template. The OTP template is modelled on WA's multi-site "read A, act on B" templates 116/117: read the OTP in mail, submit a form in network or shop.
   - Most endpoints already exist. New small endpoints: star, tracking, order address, reviews admin, and a ~150-line mail site.
   - Add a `source` field to `TaskTemplate`.
2. **Bulk lift and discrimination knobs.** Base Mini already scores cold 69% and warm 91% on v1, which is too easy.
   - N = 5–15 targets, defined by a predicate (WA style "created by {{user}}", "{{review_type}}") rather than listed ids.
   - Targets span 2–4 list pages, with near-duplicate distractors.
   - 10–15% of instances are infeasible (Verified has an explicit "not achievable" status). Correct behaviour is to report the task as impossible with no writes.
   - Collateral-write check.
   - Keep the cold budget at 3× and the warm budget tight.
3. **Day 2: calibrate, then freeze test.**
   - Run a 2-instances-per-template pilot with base Mini and one API teacher already in use (DeepSeek-V4.1-Flash or mistral-medium).
   - Drop or retune any template where both models are ≥90% or both are ≤5%.
   - Target: base Mini cold 15–35% and warm 30–50%; frontier teacher 55–75%. That is the WebChoreArena-like band, with nobody near 0 or 100.

### Split, disjoint by template

| | Templates | Instances |
|---|---|---|
| Train | 20 (forum 5, forge 5, shop 6, network 2, mail 2) | Unlimited: fresh seeds per RL episode, thousands of episodes |
| Test | 10 (forum 3, forge 2, shop 3, network 1, mail/OTP 1) | 6 per template × 3 seeds = 180 tasks (×2 for cold+warm = 360 episodes; about 45 min at the measured rate, within the 2 h rule) |

Disjointness rules:

1. Split on the source id. All variants and bulk lifts of one WA or REAL template go to the same side.
2. Each site has at least one test template whose primary mutate endpoint is **never hit by any train template**. This tests "first meet → record → replay", not memorised cards.
3. Test seeds are disjoint from train and dev seeds. Keep dev = train templates at seed 900, as now.

### Optional external-validity slice (stretch goal, supplementary only, never part of the judge rerun)

- Run real WebArena-Verified `shopping_admin`: 1.25 GB pull, 2.9 GB disk, ~1.6 GiB RAM.
- Use the original instances of ported templates 257, 280, 242, 287, 742, 246, 284 and 240. That is ~42 tasks.
- Recreate the container between templates. Run base vs. trained once and score with `webarena-verified eval-tasks`.
- First check that in-page `fetch` replays appear in the HAR that `NetworkEventEvaluator` reads, and that Magento `form_key` refresh works (both open risks in the earlier note).
- Skip GitLab (31.6 GB, minutes to boot) and Reddit unless time allows.

## Caveats

- The WA instance counts come from paged HF viewer reads. A count may be off by one where a template straddled a page boundary.
- Third-party leaderboard numbers (benchlm, llm-stats, Steel) are self-reported system results, not comparable across scaffolds.
- I could not open the WebArena-Verified paper's results table (OpenReview needs a verification check), so it has no per-model numbers here.
