"""RecallBench v3 smoke check (what `python -m recall_agent.eval --version 3 --split train|test --seed 7400
--n-per-template 1` needs): every v3 template generates on seeds 7400/7401, its oracle UI run on one instance passes
grade.grade(), and an untouched episode (done, no answer, no write) fails it, unless nothing is to be done.
Registry: v2.V3 holds every v3 template (v2.V2 stays v2-only) and eval's par is ideal + 1. Never seeds 1001-1003."""
import pytest
from playwright.sync_api import sync_playwright

from recall_agent.eval import par_turns
from recall_agent.tasks import TEMPLATES, generate, grade, make_episode
from recall_agent.tasks.oracle import run
from recall_agent.tasks.v2 import ENDPOINTS, V2, V3

SEEDS = (7400, 7401)
V3_IDS = sorted(k for k, t in TEMPLATES.items() if t.version == 3)
_TASKS: dict = {}


def tasks_by_template():
    if not _TASKS:
        for seed in SEEDS:
            for split in ("train", "test"):
                for t in generate(split, seed, 1, version=3):
                    _TASKS.setdefault(t.template_id, []).append(t)
    return _TASKS


def nothing_to_do(task) -> bool:
    g = task.params["_g"]
    return not g["feasible"] or (task.kind == "retrieve" and g["answer"] in (0, []))


def test_registry_and_par():
    assert len(V3_IDS) >= 90 and set(V3) == set(V3_IDS) and not set(V2) & set(V3)
    assert all(TEMPLATES[k].version == 2 for k in V2) and len(V2) == 40
    for tid in V3_IDS:
        t = TEMPLATES[tid]
        assert tid in ENDPOINTS and 1 < V3[tid]["ideal_turns"] < t.budget_turns and V3[tid]["plan"], tid
    for ts in tasks_by_template().values():
        assert par_turns(ts[0]) == V3[ts[0].template_id]["ideal_turns"] + 1


def test_every_template_generates():
    by = tasks_by_template()
    assert set(by) == set(V3_IDS), sorted(set(V3_IDS) - set(by))


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.mark.parametrize("tid", V3_IDS)
def test_oracle_passes_and_noop_fails(browser, tid):
    task = tasks_by_template()[tid][0]
    with make_episode(task) as ep:
        res = grade(task, ep, None, True)
        assert res.success == nothing_to_do(task), f"untouched episode: {task.intent} -> {res.detail}"
        ctx = browser.new_context()
        ctx.add_cookies(ep.handle.login_cookies())
        try:
            answer = run(task, ctx.new_page(), ep.handle.base_url)
        finally:
            ctx.close()
        res = grade(task, ep, answer, True)
    assert res.success, f"{task.task_id}: {task.intent} -> {res.detail}"
