# recall_agent: interface spec (v0, 2026-12-04)

The goal and context are in `/Users/kd/Desktop/proj/halo/GOAL.md`. This folder holds everything outside Halo itself:
the sim web apps, the task generator and graders (RecallBench), the agent harness with its browser/recall
tools, data generation and the eval command. It's Python 3.11+, pip-installable (`pip install -e recall_agent`),
and Apache-2.0.

Hard requirements (judges rerun our eval):
- One command scores a model: `python -m recall_agent.eval --base-url $VLLM_SERVER_URL --model <name> --seed S --split test`.
- Setup (pip install plus `playwright install chromium`) takes under 30 minutes. The full eval (3 seeds, base or ours) takes **under 2 hours** against one vLLM server.
- No Docker, no external services. Everything runs in-process on localhost. Internet is used for downloads only.
- Deterministic graders: they check the app's DB state (and, for answer tasks, the agent's answer).
- A fresh-item generator: new seeds give new entities and parameters.
- A train/test split **by template**. Test templates never appear in training data.

## Layout

```
recall_agent/
  pyproject.toml            # package "recall-agent", deps: fastapi, uvicorn, jinja2, playwright, httpx, openai, pydantic
  recall_agent/
    sites/                  # OWNER: sites worker
      base.py               # Site base class, CSRF, sessions, SQLite per episode
      shop/  forge/  forum/  network/   # 4 apps, each: app.py, templates/, seed.py
      server.py             # start_sites(seed, port_base) -> {"shop": "http://127.0.0.1:PORT", ...}; stop()
    tasks/                  # OWNER: sites worker
      templates.py          # TaskTemplate registry
      generate.py           # generate(split, seed, n_per_template) -> list[Task]
      grade.py              # grade(task, site_handles, agent_answer) -> GradeResult
      oracle.py             # scripted UI runs of a task (Playwright), used to build warm-mode recordings
    harness/                # OWNER: harness worker
      tools.py              # tool schemas (OpenAI function format) + implementations
      browser.py            # Playwright wrapper, compact AX/DOM snapshot with refs
      recorder.py           # network recorder -> endpoint cards (recall-lite)
      replay.py             # in-page fetch replay with live cookies + CSRF refresh
      agent.py              # agent loop against an OpenAI-compatible endpoint; compaction; JSONL trajectory log
    eval.py                 # OWNER: harness worker. CLI above. Writes results JSONL + summary JSON
    datagen/                # later
```

## Contract between sites/tasks and harness

```python
@dataclass
class Task:
    task_id: str            # f"{template_id}:{seed}:{i}"
    template_id: str        # e.g. "shop.admin.cancel_order"
    site: str               # "shop" | "forge" | "forum" | "network"
    split: str              # "train" | "test"
    intent: str             # natural-language instruction shown to the agent
    params: dict            # slot values (order_id, username, ...)
    start_path: str         # e.g. "/admin" (relative to the site base URL)
    kind: str               # "mutate" | "retrieve"
    sibling_params: dict    # params of a sibling instance of the same template (for warm-mode recording)

@dataclass
class GradeResult:
    success: bool
    detail: str

class SiteHandle:           # one per site per episode; fresh DB per episode
    base_url: str
    db_path: str
    def login_cookies(self) -> list[dict]   # Playwright cookie dicts: the agent starts logged in
```

`tasks.generate.make_episode(task) -> Episode` starts a fresh DB for the task's site (seeded so params exist) and
returns the handles. `tasks.oracle.run(task_or_sibling, page)` drives the UI the way a human would (clicks and forms,
not direct API calls), so the recorder sees realistic traffic.

## Sites: realism requirements
- Real HTML pages, with forms that POST with a per-session CSRF token (hidden input plus header for the JSON endpoints).
- Each mutating action is reachable from the UI **and** produces a backend request (form POST or fetch JSON).
- Session cookie auth. IDs in URLs. Pagination and search on list pages. Some actions are only reachable in 2–4 clicks.
- Apps:
  - shop: storefront plus admin (Magento-like)
  - forge: GitLab-like (repos, issues, milestones, members, follow, status)
  - forum: Reddit-like (subforums, posts, votes, comments, bio)
  - network: LinkedIn/CRM-like (people, connection requests, messages, contacts, events)
- About 10 templates per site (40 total), with a mix of mutate (~70%) and retrieve (~30%). Template split: ~70% train, ~30% test, stratified by site.

## Harness tools (what the model sees)

| tool | args | returns |
|---|---|---|
| `browser_open` | url | compact snapshot |
| `browser_click` | ref | compact snapshot |
| `browser_type` | ref, text, submit(bool) | compact snapshot |
| `browser_select` | ref, value | compact snapshot |
| `browser_snapshot` | – | compact snapshot (≤ ~1.5k tokens: title, url, interactive elements with refs, main text trimmed) |
| `recall_lookup` | site, intent | up to 5 endpoint cards: id, method, url pattern, params (name/type/example/source), csrf, effect, success check (≤300 tokens each) |
| `recall_replay` | card_id, params (object) | status, trimmed response (≤800 chars), whether the effect check passed |
| `python` | code | stdout/stderr (sandboxed subprocess, 20 s timeout, no network) |
| `done` | answer (string, optional) | ends the episode |

Recording is always on in the harness. At episode end the recorder turns the network log into cards and stores them in
the recall store (SQLite). Store scope: **warm** mode preloads cards recorded from the oracle run of `sibling_params`.
**Cold** mode starts empty. In **chain** mode (demo and analysis), episode N sees the cards from episodes < N.

## Logging (every episode → one JSONL line)
task_id, template_id, site, split, condition (cold|warm), model, seed, success, grade_detail, answer,
n_turns, n_tool_calls, tool_calls_by_name, n_browser_actions, n_replays, n_replay_failures,
prompt_tokens, completion_tokens, wall_time_s, model_time_s, error, and the full trajectory (messages incl. tool calls).
`eval.py` aggregates: success rate, mean tool calls, browser actions, tokens, wall time, per condition, per site, with
mean ± std over seeds.
