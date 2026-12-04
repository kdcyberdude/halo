"""RecallBench v1: registry/split, data scale, versioned generation, and per template x 2 seeds: the oracle (and the
sibling oracle used for warm recordings) passes the grader, a no-op fails, a partial bulk run and a collateral change fail."""
import sqlite3
from collections import Counter

import pytest
from playwright.sync_api import sync_playwright

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, Task, generate, grade, make_episode, sibling
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.oracle import _run_sync, run, steps_for

V1 = sorted(k for k, t in TEMPLATES.items() if t.version == 1)
SEEDS = (1, 2)
CASES = [(tid, seed) for tid in V1 for seed in SEEDS]
BULK = {"shop.admin.bulk_cancel_pending": "order_ids", "forge.issue.bulk_close_label": "numbers",
        "forum.post.bulk_upvote_user": "needs", "network.connect.bulk_company": "person_ids"}


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


def _oracle(browser, task, steps=None):
    with make_episode(task) as ep:
        ctx = browser.new_context()
        ctx.add_cookies(ep.handle.login_cookies())
        try:
            page = ctx.new_page()
            ans = run(task, page, ep.handle.base_url) if steps is None else _run_sync(page, ep.handle.base_url, steps)
        finally:
            ctx.close()
        return ep, ans, grade(task, ep.handles, ans)


def test_v1_registry_split_and_budgets():
    v1 = [TEMPLATES[k] for k in V1]
    assert len(v1) == 24 and set(Counter(t.site for t in v1).values()) == {6}
    for site in ("shop", "forge", "forum", "network"):
        ts = [t for t in v1 if t.site == site]
        assert Counter(t.split for t in ts) == {"train": 4, "test": 2}
        test = [t for t in ts if t.split == "test"]
        assert any(t.sample_sibling for t in test) and any(t.id in BULK for t in test)  # >= 1 adaptation + 1 bulk in test
        assert all(9 <= t.budget_turns <= 14 for t in ts)
    assert len(generate("all", 3, version=1)) == 24 and len(generate("all", 3, version=0)) == 40
    assert len(generate("all", 3)) == 64 and {t.version for t in generate("test", 3, version=1)} == {1}
    assert Task("x:1:0", "x", "shop", "train", "i", {}, "/", "mutate").budget_turns == 30
    assert {t.budget_turns for t in generate("all", 3, version=0)} == {30}


def test_v1_data_scale_and_v0_untouched():
    assert site_data("shop", 4, 1)["products"][:48] == site_data("shop", 4)["products"]
    assert len(site_data("shop", 4, 1)["products"]) == 160 and len(site_data("shop", 4, 1)["orders"]) == 210
    assert sum(i["project_id"] > 10 for i in site_data("forge", 4, 1)["issues"]) >= 280
    assert len(site_data("forum", 4, 1)["posts"]) >= 300 and len(site_data("network", 4, 1)["users"]) == 200
    a, b = generate("all", 4, version=1), generate("all", 5, version=1)
    assert sum(x.intent != y.intent for x, y in zip(a, b)) >= 20
    for t in a:
        assert t.sibling_params and t.sibling_params != t.params and t.version == 1
        if TEMPLATES[t.template_id].sample_sibling:
            assert sibling(t).intent != t.intent and sibling(t).params["op"]


@pytest.mark.parametrize("tid,seed", CASES, ids=[f"{t}-s{s}" for t, s in CASES])
def test_v1_oracle_and_sibling_succeed(browser, tid, seed):
    task = make_task(TEMPLATES[tid], seed, 0)
    _, _, res = _oracle(browser, task)
    assert res.success, f"{task.intent} -> {res.detail}"
    sib = sibling(task)
    _, ans, res = _oracle(browser, sib)
    assert res.success, f"sibling {sib.intent} -> {res.detail}"


@pytest.mark.parametrize("tid,seed", CASES, ids=[f"{t}-s{s}" for t, s in CASES])
def test_v1_noop_fails(tid, seed):
    task = make_task(TEMPLATES[tid], seed, 0)
    with make_episode(task) as ep:
        res = grade(task, ep, None)
    assert not res.success, f"{task.intent} graded success without any action: {res.detail}"


@pytest.mark.parametrize("tid", sorted(BULK))
def test_v1_partial_bulk_fails(browser, tid):
    """A bulk run that skips its last target fails, with partial credit in the detail."""
    import re
    task = make_task(TEMPLATES[tid], 1, 0)
    steps = steps_for(task)
    last = max(i for i, st in enumerate(steps) if st[0] == "seek")  # the last target's block starts here
    _, _, res = _oracle(browser, task, steps[:last])
    partial = float(re.search(r"partial=([\d.]+)", res.detail).group(1))
    assert not res.success and 0 < partial < 1, res.detail


def test_v1_collateral_change_fails(browser):
    """A complete bulk run plus one extra (non-target) change fails."""
    task = make_task(TEMPLATES["shop.admin.bulk_disable_low_stock"], 1, 0)
    ep, _, res = _oracle(browser, task)
    assert res.success, res.detail
    other = next(p["id"] for p in site_data("shop", 1, 1)["products"] if p["id"] not in task.params["product_ids"] and p["enabled"])
    with make_episode(task) as ep2:
        c = sqlite3.connect(ep2.handle.db_path)
        c.executemany("UPDATE products SET enabled=0 WHERE id=?", [(i,) for i in task.params["product_ids"] + [other]])
        c.commit()
        c.close()
        res = grade(task, ep2)
    assert not res.success and str(other) in res.detail, res.detail
