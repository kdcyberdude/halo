# Benchmark choice for the "do it once in the browser, then replay the backend request" idea

Researched 2026-12-04. Numbers marked (computed) were counted from the public task files, not taken from a paper.

## The idea

An agent does a task in the browser once. Recall (`browser-recall/`) records the backend requests the UI triggered. For later similar tasks on the same site, the agent replays the recorded request with changed parameters instead of driving the UI.

## Pick: WebArena-Verified

- Repo: https://github.com/ServiceNow/webarena-verified (ServiceNow, NeurIPS 2025 SEA workshop). It is a cleaned-up version of WebArena (CMU, 2023), the most-cited web-agent benchmark.
- Browser-only, self-hosted in Docker, 812 tasks. Grading is deterministic: no LLM judge.
- Task files: `assets/dataset/webarena-verified.json` (Verified) and `config_files/test.raw.json` in web-arena-x/webarena (original).

### Tasks repeat by design (computed)

- 812 tasks come from **190 templates** (`intent_template_id`). The paper says 241; the released file has 190.
- 119 templates have exactly 5 instances. 156 templates have 3 or more, covering 768 tasks.
- Single-site tasks: shopping 187, shopping_admin 182, gitlab 180, map 109, reddit 106. Multi-site: 48.

### Task types in Verified (computed)

| Type | Tasks | How it is graded |
|---|---|---|
| mutate (changes something) | 374 | `NetworkEventEvaluator`: the expected backend request must appear in the browser's network trace |
| retrieve (answer a question) | 325 | `AgentResponseEvaluator`: structured answer match |
| navigate (end on a page) | 113 | Network trace must show the expected URL |

- Mutate tasks per site: gitlab 111, reddit 95, shopping_admin 78, shopping 61, multi-site 35.
- Single-site mutate templates: 72, of which 67 have 3+ instances (338 tasks).
- Example grader, task 470 "Cancel order 302": expects `POST __SHOPPING_ADMIN__/sales/order/cancel/order_id/302/` with response status 302. The sibling tasks differ only in the order id.

### Example repeated templates

- gitlab: "Follow {{account_list}} on Gitlab", "Invite {{name}} to the repo as a guest", "Fork {{repo}}", "Set my gitlab status as {{status}}", "Create an issue in {{repo}} with title …", "Create a milestone …".
- reddit: "Upvote the newest post in {{subreddit}}", "Change my reddit bio to …", "Create a new forum named …", "Post a review of {{book}} in r/books …".
- shopping_admin: "Cancel order {{id}}", "Update order #{{order}} with the {{service}} tracking number …", "Disable {{product}}", "Modify the address of order #{{order_id}} …", "Add a simple product named …".
- shopping: "Add {{product}} to my wish list", "Fill the contact us form for a refund on {{product}} …", "Rate my recent purchase of {{product}} with {{num_star}} stars …", "update my address".

## Prior work to cite and compare against

| Paper | What it does | WebArena result | How ours differs |
|---|---|---|---|
| Beyond Browsing: API-Based Web Agents (CMU, ACL Findings 2025, arXiv 2410.16464) | Gives the agent official API docs; hybrid browse + API | Browsing 14.8%, API 29.2%, hybrid 38.9% (GPT-4o). Reddit API agent only 18.9% because the site has almost no API | We need no API docs: requests are recorded from real UI use |
| Agent Workflow Memory (CMU/MIT, arXiv 2409.07429) | Learns text workflows from past tasks, streamed online | 35.5%, 5.9 steps vs 7.9 baseline (GPT-4). Notes WebArena tasks overlap by template; built a one-per-template subset | Text hints, still drives the UI |
| SkillWeaver (OSU, arXiv 2504.07079) | Learns Playwright functions as "skills" | GPT-4o 22.6 → 29.8%; GPT-4o-mini 9.2 → 14.1% | UI automation code, not backend requests |
| PreAct (arXiv 2606.17929) | Cold run then warm run of the same task; replays UI actions | 8.5–13x faster replays; on WebArena shopping_admin the warm run did worse | Replays UI actions |
| EchoPath (JHU + Amazon, arXiv 2609.16635) | Two-pass rerun of the same OSWorld tasks; replays UI actions | >90% fewer tokens, ~60% less time | Replays UI actions, same task not a new instance |

None of the papers read records backend requests during a UI episode and replays them with new parameters. This was not an exhaustive search.

## Other benchmarks considered

- **WorkArena** (ServiceNow, ICML 2024): 33 task types, 19,912 instances; forms, lists, service catalog. Best structural fit for "fill a similar form again", but it needs a hosted ServiceNow instance, which may break the judges' no-upload sandbox.
- **REAL** (AGI Inc.): LinkedIn/Amazon/DoorDash replicas, about 10 tasks per site, vendor-hosted. Good for a demo, not for the scored eval.
- **Mind2Web**: many tasks per site but static recordings, so nothing can be replayed.
- **OSWorld, Online-Mind2Web, ClawBench**: desktop-wide or live sites; not suitable.

## Open risks

1. Whether WebArena-Verified accepts a request replayed from inside the page (so it lands in the network trace) is not stated in its README. Read the evaluator code.
2. Replaying a state-changing request needs fresh CSRF tokens (Magento `form_key`, GitLab and Postmill tokens). The agent has to fetch these first.
3. Docker image sizes are not published ("up to 92% smaller"). The map site is the heavy one and can be skipped.
4. Competition fit: this is a post-training track, so a model must be trained with Halo and get measurably better. The record/replay system alone is not a submission.
