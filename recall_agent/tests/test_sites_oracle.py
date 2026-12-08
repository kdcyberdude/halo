"""Every template, two seeds: the oracle UI run passes the grader; doing nothing fails it."""
import pytest
from playwright.sync_api import sync_playwright

from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.oracle import run

SEEDS = (1, 2)
CASES = [(tid, seed) for tid in TEMPLATES if TEMPLATES[tid].version <= 2 for seed in SEEDS]  # v3: tests/test_v3_*.py


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.mark.parametrize("tid,seed", CASES, ids=[f"{t}-s{s}" for t, s in CASES])
def test_oracle_succeeds(browser, tid, seed):
    task = make_task(TEMPLATES[tid], seed, 0)
    with make_episode(task) as ep:
        ctx = browser.new_context()
        ctx.add_cookies(ep.handle.login_cookies())
        try:
            answer = run(task, ctx.new_page(), ep.handle.base_url)
        finally:
            ctx.close()
        res = grade(task, ep.handles, answer)
    assert res.success, f"{task.intent} -> {res.detail}"


@pytest.mark.parametrize("tid,seed", CASES, ids=[f"{t}-s{s}" for t, s in CASES])
def test_noop_fails(tid, seed):
    task = make_task(TEMPLATES[tid], seed, 0)
    with make_episode(task) as ep:
        res = grade(task, ep, None)
    assert not res.success, f"{task.intent} graded success without any action: {res.detail}"
