"""v3 hard candidates, shop (recall_agent/tasks/v3/shop.py; ops/audit/tasks/v3-shop.md): generation on v3 data, the
browser oracle passes on 5 instances x 2 seeds per template and hits only the declared endpoints, and the grader fails
doing nothing, partial work, the distractor (over-broad / look-alike / trap), a verbatim replay of the sibling's end
state and, for the retrieve template, confident wrong answers. v2 stays untouched (v2 DBs serve no v3 page)."""
import sqlite3

import httpx
import pytest

from recall_agent.sites.server import site_data, start_site
from recall_agent.tasks import TEMPLATES, generate, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import ENDPOINTS, V3
from recall_agent.tasks.v3 import shop as S
from recall_agent.tasks.v3.shop import SHOP_V3, grade_v3

SEEDS = (7000, 7001)  # never the frozen 1001-1003
MUTATE = [t for t in SHOP_V3 if TEMPLATES[t].kind == "mutate"]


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


# ------------------------------------------------------------------------------------------- registry, generation
def test_registry():
    assert len(SHOP_V3) == 14 and len(set(SHOP_V3)) == 14
    split = {TEMPLATES[t].split for t in SHOP_V3}
    assert split == {"train", "test"} and sum(TEMPLATES[t].split == "test" for t in SHOP_V3) == 5
    for t in SHOP_V3:
        tt = TEMPLATES[t]
        assert tt.version == 3 and tt.site == "shop" and t.startswith("shop.v3.") and t in ENDPOINTS
        assert 1 < V3[t]["ideal_turns"] < tt.budget_turns and not V3[t]["infeasible"]


@pytest.mark.parametrize("seed", SEEDS)
def test_generate_v3_distinct(seed):
    ts = generate("all", seed, 3, version=3)
    by = {}
    for t in ts:
        if t.template_id in SHOP_V3:
            by.setdefault(t.template_id, []).append(t)
            assert t.params["_g"]["feasible"] and t.sibling_params.get("_seed") not in (None, seed)
    assert set(by) == set(SHOP_V3)
    assert sum(len(v) for v in by.values()) >= 14 * 2


# the v3 scale-up (ops/audit/tasks/v3-scale-shop.md): every pool template has ~3x the items it had (floor per instance)
POOL = ["shop.v3.customer_merge", "shop.v3.feature_bestsellers", "shop.v3.fraud_hold", "shop.v3.refund_returns", "shop.v3.stock_count",
        "shop.v3.vip_tiers", "shop.v3.clearance", "shop.v3.moderate_reviews", "shop.v3.ship_fifo", "shop.v3.supplier_costs",
        "shop.v3.winback_coupons", "shop.v3.net_revenue"]
SCALE = {"shop.v3.refund_returns": (lambda p: len(p["memos"]), 12), "shop.v3.ship_fifo": (lambda p: len(p["order_ids"]), 12),
         "shop.v3.fraud_hold": (lambda p: len(p["holds"]), 12), "shop.v3.stock_count": (lambda p: len(p["adjust"]), 40),
         "shop.v3.clearance": (lambda p: len(p["targets"]), 12), "shop.v3.moderate_reviews": (lambda p: len(p["decisions"]), 30),
         "shop.v3.vip_tiers": (lambda p: len(p["changes"]), 10), "shop.v3.feature_bestsellers": (lambda p: p["k"], 10),
         "shop.v3.winback_coupons": (lambda p: len(p["customers"]), 12), "shop.v3.supplier_costs": (lambda p: len(p["targets"]), 25),
         "shop.v3.customer_merge": (lambda p: len(p["merges"]), 12)}


@pytest.mark.parametrize("tid", POOL)
def test_scaled_up(tid):
    tt = TEMPLATES[tid]
    assert tt.budget_turns >= 2 * V3[tid]["ideal_turns"]
    for task in tasks(tid, n=3):
        if tid == "shop.v3.net_revenue":  # 1-3 months of complete orders, every order page holds its memos
            d = site_data("shop", task.seed, 3)
            p = task.params
            n = sum(o["status"] == "complete" and p["lo"] <= o["created"] <= p["hi"] for o in d["orders"])
            assert n >= 35, (task.intent, n)
            continue
        size, floor = SCALE[tid]
        assert size(task.params) >= floor, (task.intent, size(task.params))


def test_v3_pages_only_on_v3_dbs():
    h = start_site("shop", 7000, version=2)
    try:
        cl = httpx.Client(base_url=h.base_url, cookies={c["name"]: c["value"] for c in h.login_cookies()})
        assert cl.get("/admin/policies").status_code == 404 and "Stores › Policies" not in cl.get("/admin").text
    finally:
        h.stop()
    d = site_data("shop", 7000, 3)
    assert {p["slug"] for p in d["policies"]} >= {"refunds", "fraud", "reviews", "loyalty", "markdowns", "reporting", "margins",
                                                  "counts", "shipping", "returns"}


# ------------------------------------------------------------------------------------------- grader bypasses
@pytest.mark.parametrize("tid", MUTATE)
def test_grader_rejects_shortcuts(tid):
    for task in tasks(tid, n=2):
        g = task.params["_g"]
        n = len(g["want"]) + len(g["adds"])
        assert n >= 2
        assert graded(task, lambda db: write_state(db, g)).success, task.intent              # the end state passes
        assert not graded(task).success                                                       # doing nothing
        assert not graded(task, lambda db: write_state(db, g, skip={n - 1})).success          # partial
        assert not graded(task, lambda db: (write_state(db, g), touch(db, g["distractor"]))).success  # trap / over-broad
        sib = task.sibling_params["_g"]                                                        # verbatim sibling replay
        assert not graded(task, lambda db: write_state(db, sib)).success


def test_refund_wrong_fee_or_shipping_fails():
    task = next(t for t in tasks("shop.v3.refund_returns") if any(m["shipping"] or m["adjustment"][0] for m in t.params["memos"]))
    g = task.params["_g"]

    def plain(db):  # every memo without shipping and fee (policy ignored)
        write_state(db, {**g, "adds": [[s, tb, {**m, "shipping": 0.0, "adjustment": 0.0} if tb == "creditmemos" else m]
                                      for s, tb, m in g["adds"]]})
    assert not graded(task, plain).success


def test_ship_naive_orders_fail():
    for task in tasks("shop.v3.ship_fifo"):
        p = task.params
        assert set(p["naive_date"]) != set(p["order_ids"]) or set(p["naive_stock"]) != set(p["order_ids"])


def test_net_revenue_answers():
    for task in tasks("shop.v3.net_revenue"):
        p = task.params
        right = p["answer_cents"] / 100
        assert graded(task, answer=f"The net revenue is ${right:,.2f}.").success
        x = p["parts"]
        for wrong in {x["gross"] / 100, right + 10, (p["answer_cents"] + x["ship"]) / 100} - {right}:
            assert not graded(task, answer=f"${wrong:,.2f}").success
        assert not graded(task, answer=None).success


# ------------------------------------------------------------------------------------------- oracle in the browser
@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.mark.parametrize("tid", SHOP_V3)
def test_oracle_in_browser(browser, tid):
    from test_sites_v2 import _oracle
    for task in tasks(tid):
        with make_episode(task) as ep:
            answer, hits = _oracle(browser, ep, task)
            res = grade_v3(task, ep.handles, answer)
            assert res.success, f"{task.task_id}: {task.intent} -> {res.detail}"
            assert hits == ENDPOINTS[tid], hits


def test_policy_numbers_differ_across_seeds():
    """The warm card's sibling runs on another seed, whose policy numbers usually differ (replaying its values fails)."""
    rules = [S._rules(site_data("shop", s, 3)) for s in range(7000, 7006)]
    assert len({json_key(r) for r in rules}) == 6


def json_key(r):
    import json
    return json.dumps(r, sort_keys=True)
