"""DéjàWeb v3 ported_b (recall_agent/tasks/v3/ported_b.py): every template generates on v3 data, the browser oracle
passes on 5 instances x 2 seeds, and the grader fails doing nothing, partial work, the distractor (over-broad / trap),
a verbatim replay of the sibling's end state and, for retrieve templates, confident wrong answers. Scale (Dec 6): every
instance has 15+ items (or 100+ pages to read) and the budget is >= 2x a browser-only agent's turns. Never seeds 1001-1003."""
import sqlite3

import pytest
from playwright.sync_api import sync_playwright

from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.oracle import run
from recall_agent.sites.server import site_data
from recall_agent.tasks.v2 import ENDPOINTS, V3
from recall_agent.tasks.v3 import ported_b as P
from recall_agent.tasks.v3.forge import _ctx
from recall_agent.tasks.v3.ported_b import PB

SEEDS = (7000, 7001)
MUTATE = [t for t in PB if TEMPLATES[t].kind == "mutate"]
RETRIEVE = [t for t in PB if TEMPLATES[t].kind == "retrieve"]


def _first(v):
    return v["$any"][0] if isinstance(v, dict) and "$any" in v else v


def _pk(c, table):
    return [r[1] for r in c.execute(f"PRAGMA table_info({table})") if r[5]]


def write_state(db_path, g, skip=()):
    """Write a spec's wanted end state directly (a perfect agent / verbatim replay), minus entry indices in `skip`."""
    c = sqlite3.connect(db_path)
    last = {}
    entries = [("want", x) for x in g["want"]] + [("add", x) for x in g["adds"]]
    for n, (kind, x) in enumerate(entries):
        if n in skip:
            continue
        if kind == "want":
            _, table, key, cols = x
            pk = _pk(c, table)
            keys = key if isinstance(key, list) else [key]
            where = " AND ".join(f"{k}=?" for k in pk)
            if cols is None:
                c.execute(f"DELETE FROM {table} WHERE {where}", keys)
            else:
                cols = {k: _first(v) for k, v in cols.items()}
                c.execute(f"UPDATE {table} SET {', '.join(f'{k}=?' for k in cols)} WHERE {where}", [*cols.values(), *keys])
        else:
            _, table, match = x
            row = {k: (last.get(v[5:]) if isinstance(v, str) and v.startswith("@new:") else _first(v)) for k, v in match.items()}
            cur = c.execute(f"INSERT INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
            last[table] = cur.lastrowid
    c.commit()
    c.close()
    return len(entries)


def touch(db_path, spec):
    _, table, key, cols = spec
    c = sqlite3.connect(db_path)
    pk = _pk(c, table)[0]
    c.execute(f"UPDATE {table} SET {', '.join(f'{k}=?' for k in cols)} WHERE {pk}=?", [*cols.values(), key])
    c.commit()
    c.close()


def graded(task, edit=None, answer=None, finished=True):
    with make_episode(task) as ep:
        if edit:
            edit(ep.handle.db_path)
        return grade(task, ep, answer, finished)


def tasks(tid, n=5, seeds=SEEDS):
    return [make_task(TEMPLATES[tid], s, i) for s in seeds for i in range(n)]


def test_registry():
    assert PB and len(set(PB)) == len(PB)
    for t in PB:
        tt = TEMPLATES[t]
        assert tt.version == 3 and ".v3.pb_" in t and t in ENDPOINTS and t in V3
        assert 1 < V3[t]["ideal_turns"] < tt.budget_turns


def browser_turns(t) -> tuple[int, int]:
    """(browser-only turns, items: wanted rows or pages to read) of one instance."""
    p, tid = t.params, t.template_id
    n = len(p["_g"]["want"])
    if tid == "forge.v3.pb_rebalance":
        return P._reb_turns(len(p["repos"]), n), n
    if tid == "forge.v3.pb_low_hours":
        return P._hours_turns(len(p["project_ids"]), len(p["pages"])), len(p["pages"])
    if tid == "shop.v3.pb_return_requests":
        return P._ret_turns(n), n
    if tid == "forge.v3.pb_sprint_plan":
        return P._sprint_turns(len(p["repos"]), n, sum(len({m for _, m in q["moves"]}) for q in p["repos"])), n
    if tid == "network.v3.pb_dedupe_candidates":
        return P._dup_turns(site_data("network", t.seed, 3), set(p["jobs"]), n), n
    if tid == "shop.v3.pb_reorder":
        return P._ord_turns(site_data("shop", t.seed, 3), p["k"], p["since"], n), n
    raise KeyError(tid)


@pytest.mark.parametrize("tid", PB)
def test_scale_and_budget(tid):
    for task in tasks(tid, n=3, seeds=(*SEEDS, 7400, 7401)):
        b, items = browser_turns(task)
        assert 2 * b <= task.budget_turns, (task.task_id, b)
        assert items >= (100 if TEMPLATES[tid].kind == "retrieve" else 15), (task.task_id, items)


def test_low_hours_naive_readings_fail():
    """Counting only the repos where someone is Developer/Maintainer, or gross time (ignoring removals), is wrong."""
    seen = 0
    for task in tasks("forge.v3.pb_low_hours", n=3):
        p, ans = task.params, task.params["_g"]["answer"]
        d = site_data("forge", task.seed, 3)
        c = _ctx(d)
        month = P.MONTHS.index(p["month_name"]) + 1
        pool = {u for q in p["project_ids"] for u, m in c["team"][q].items() if m["role"] in ("Developer", "Maintainer") and u != 1}
        gross = P.logged(d, c, p["project_ids"], month, gross=True)
        for wrong in (sorted(c["un"][u] for u in pool if gross[u] < p["h"] * 3600),
                      sorted(c["un"][u] for u in pool if sum(P.logged(d, c, [q], month)[u] for q in p["project_ids"]
                             if c["team"][q].get(u, {}).get("role") in ("Developer", "Maintainer")) < p["h"] * 3600)):
            if wrong != sorted(ans):
                seen += 1
                assert not graded(task, answer=", ".join(wrong)).success
    assert seen


def test_sprint_plan_one_milestone_fails():
    """Dumping every issue into the first milestone (ignoring capacity and the repos' own milestones) is wrong."""
    task = tasks("forge.v3.pb_sprint_plan", n=1)[0]
    g = task.params["_g"]
    first = g["want"][0][3]["milestone_id"]
    assert not graded(task, lambda db: write_state(db, {**g, "want": [[s, tb, k, {"milestone_id": first}] for s, tb, k, _ in g["want"]]})).success


@pytest.mark.parametrize("tid", MUTATE)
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


@pytest.mark.parametrize("tid", RETRIEVE)
def test_retrieve_answers(tid):
    for task in tasks(tid, n=2):
        ans = task.params["_g"]["answer"]
        assert graded(task, answer=", ".join(ans)).success
        assert not graded(task, answer=", ".join(ans[:-1])).success
        assert not graded(task, answer="").success
        sib = task.sibling_params["_g"]["answer"]
        if sorted(sib) != sorted(ans):
            assert not graded(task, answer=", ".join(sib)).success


def test_rebalance_static_assignment_fails():
    from recall_agent.tasks.v3 import ported_b as P
    task = next(t for t in tasks("forge.v3.pb_rebalance") if len({w[3]["assignee_id"] for w in t.params["_g"]["want"]}) > 1)
    g = task.params["_g"]
    one = g["want"][0][3]["assignee_id"]
    assert not graded(task, lambda db: write_state(db, {**g, "want": [[s, tb, k, {"assignee_id": one}] for s, tb, k, _ in g["want"]]})).success
    assert P.PB


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.mark.parametrize("tid", PB)
def test_oracle_passes(browser, tid):
    for task in tasks(tid):
        with make_episode(task) as ep:
            ctx = browser.new_context()
            ctx.add_cookies(ep.handle.login_cookies())
            try:
                answer = run(task, ctx.new_page(), ep.handle.base_url)
            finally:
                ctx.close()
            res = grade(task, ep, answer, True)
        assert res.success, f"{task.task_id}: {task.intent} -> {res.detail}"
