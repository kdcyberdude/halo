"""DéjàWeb v3 ported_a (recall_agent/tasks/v3/ported_a.py): WebArena task types rebuilt on our sites. The browser oracle
passes on 5 instances x 2 seeds per template and hits only the declared endpoints; the grader fails doing nothing, partial
work, the trap/over-broad distractor and a verbatim replay of the sibling's end state. Dec 6 scale-up: every instance has
at least the scaled item floor, and budget_turns = 2 x B_MAX >= 2 x the instance's browser-only turns."""
import sqlite3

import pytest

from recall_agent.tasks import TEMPLATES, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import ENDPOINTS, V3
from recall_agent.tasks.v3 import ported_a as P
from recall_agent.tasks.v3.ported_a import PA, grade_v3

SEEDS = (7000, 7001)  # never the frozen 1001-1003


def _first(v):
    return v["$any"][0] if isinstance(v, dict) and "$any" in v else v


def write_state(db_path, g, skip=()):
    """Write a spec's wanted end state directly (what a perfect agent or a verbatim replay leaves), minus entry indices in
    `skip`. "@new:<table>" points at the row this call last added to that table."""
    c = sqlite3.connect(db_path)
    last = {}
    entries = [("want", x) for x in g["want"]] + [("add", x) for x in g["adds"]]
    for n, (kind, x) in enumerate(entries):
        if n in skip:
            continue
        if kind == "want":
            _, table, key, cols = x
            pk = [r[1] for r in c.execute(f"PRAGMA table_info({table})") if r[5]][0]
            if cols is None:
                c.execute(f"DELETE FROM {table} WHERE {pk}=?", (key,))
            elif c.execute(f"SELECT 1 FROM {table} WHERE {pk}=?", (key,)).fetchone():
                cols = {k: _first(v) for k, v in cols.items()}
                c.execute(f"UPDATE {table} SET {', '.join(f'{k}=?' for k in cols)} WHERE {pk}=?", [*cols.values(), key])
            else:
                cols = {pk: key, **{k: _first(v) for k, v in cols.items()}}
                c.execute(f"INSERT INTO {table}({','.join(cols)}) VALUES({','.join('?' * len(cols))})", list(cols.values()))
        else:
            _, table, match = x
            row = {k: (last.get(v[5:]) if isinstance(v, str) and v.startswith("@new:") else _first(v)) for k, v in match.items()}
            cur = c.execute(f"INSERT OR IGNORE INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
            last[table] = cur.lastrowid
    c.commit()
    c.close()
    return len(entries)


def touch(db_path, spec):
    _, table, key, cols = spec
    c = sqlite3.connect(db_path)
    pk = [r[1] for r in c.execute(f"PRAGMA table_info({table})") if r[5]][0]
    if cols is None:
        c.execute(f"DELETE FROM {table} WHERE {pk}=?", (key,))
    elif c.execute(f"SELECT 1 FROM {table} WHERE {pk}=?", (key,)).fetchone():
        c.execute(f"UPDATE {table} SET {', '.join(f'{k}=?' for k in cols)} WHERE {pk}=?", [*cols.values(), key])
    else:
        cols = {pk: key, **cols}
        c.execute(f"INSERT INTO {table}({','.join(cols)}) VALUES({','.join('?' * len(cols))})", list(cols.values()))
    c.commit()
    c.close()


def graded(task, edit=None, answer=None):
    with make_episode(task) as ep:
        if edit:
            edit(ep.handle.db_path)
        return grade_v3(task, ep.handles, answer)


def tasks(tid, n=5, seeds=SEEDS):
    return [make_task(TEMPLATES[tid], s, i) for s in seeds for i in range(n)]


def test_registry():
    assert len(PA) == len(set(PA)) >= 5
    for t in PA:
        tt = TEMPLATES[t]
        assert tt.version == 3 and ".v3.pa_" in t and t in ENDPOINTS
        assert 1 < V3[t]["ideal_turns"] < tt.budget_turns and not V3[t]["infeasible"]
        assert tt.budget_turns == 2 * P.B_MAX[t] and V3[t]["ideal_turns"] + 1 <= tt.budget_turns // 2


# minimum wanted rows (or added rows) per instance after the 3x scale-up (before: 4-14 per template)
FLOOR = {"shop.v3.pa_backorder_cancel": 10, "shop.v3.pa_disable_slow": 20, "forge.v3.pa_balance_assign": 10,
         "forge.v3.pa_stale_close": 10, "forum.v3.pa_lock_quiet": 15, "shop.v3.pa_loyal_flags": 15}


@pytest.mark.parametrize("tid", PA)
def test_scaled_up(tid):
    big = 0
    for task in tasks(tid, n=3, seeds=(7000, 7001, 7100, 7400)):
        g = task.params["_g"]
        n = len(g["want"]) or len(g["adds"])
        assert n >= FLOOR[tid], (task.task_id, n)
        big += n >= 1.5 * FLOOR[tid]
        assert 2 * task.params["_b"] <= task.budget_turns, (task.task_id, task.params["_b"])
    assert big >= 6, tid  # most instances sit in the preferred (larger) range


@pytest.mark.parametrize("tid", PA)
def test_grader_rejects_shortcuts(tid):
    for task in tasks(tid, n=2):
        g = task.params["_g"]
        n = len(g["want"]) + len(g["adds"])
        assert n >= 2
        assert graded(task, lambda db: write_state(db, g)).success, task.intent
        assert not graded(task).success
        assert not graded(task, lambda db: write_state(db, g, skip={n - 1})).success
        assert not graded(task, lambda db: (write_state(db, g), touch(db, g["distractor"]))).success
        sib = task.sibling_params["_g"]
        assert not graded(task, lambda db: write_state(db, sib)).success


def test_stale_close_needs_comments():
    for task in tasks("forge.v3.pa_stale_close", n=2):
        g = task.params["_g"]
        assert not graded(task, lambda db: write_state(db, {**g, "adds": []})).success


def test_balance_naive_round_robin_differs_somewhere():
    from recall_agent.sites.server import site_data
    diffs = 0
    for s in SEEDS:
        for task in tasks("forge.v3.pa_balance_assign", n=5, seeds=(s,)):
            x = P.balance_plan(site_data("forge", s, 3), task.params["project_id"])
            diffs += not x["naive_same"]
    assert diffs >= 5


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.mark.parametrize("tid", PA)
def test_oracle_in_browser(browser, tid):
    from test_sites_v2 import _oracle
    for task in tasks(tid):
        with make_episode(task) as ep:
            answer, hits = _oracle(browser, ep, task)
            res = grade_v3(task, ep.handles, answer)
            assert res.success, f"{task.task_id}: {task.intent} -> {res.detail}"
            assert hits == ENDPOINTS[tid], hits
