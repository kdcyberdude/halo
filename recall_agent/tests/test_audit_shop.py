"""Shop slice-1 audit (2026-12-04) regressions: shop.wa257.cancel_orders, shop.wa280.notify, shop.wa284.tracking,
shop.chore.cancel_low_stock. Generation is checked on many non-frozen seeds; grading on real episode DBs."""
import sqlite3

import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import _sample
from test_tasks_v2 import apply, first


@pytest.fixture(autouse=True)
def _tier1():
    """These audits checked the tier-1 (original) generation; the harder tiers are tested in test_tiers_shop.py."""
    from recall_agent.tasks import v2
    v2.SHOP_TIER_OVERRIDE["*"] = 1
    yield
    v2.SHOP_TIER_OVERRIDE.pop("*", None)


SEEDS = list(range(4000, 4040)) + list(range(6000, 6020))


def _new_id(db_path, table):
    c = sqlite3.connect(db_path)
    try:
        return c.execute(f"SELECT COALESCE(MAX(id), 0) + 1 FROM {table}").fetchone()[0]
    finally:
        c.close()


def _comment(ep, oid, body):
    apply(ep.handle.db_path, "order_comments", _new_id(ep.handle.db_path, "order_comments"),
          {"order_id": oid, "body": body, "created": "2026-12-04"})


def _shipment(ep, oid, carrier, tracking):
    apply(ep.handle.db_path, "shipments", _new_id(ep.handle.db_path, "shipments"),
          {"order_id": oid, "carrier": carrier, "tracking": tracking, "created": "2026-12-04"})


# ----------------------------------------------------------------------------------------------- wa280
def test_wa280_intent_says_which_date_counts():
    """Order numbers are not chronological on this site, so "most recent" must say it means the order date."""
    t = TEMPLATES["shop.wa280.notify"]
    assert "latest order date" in t.intent and "order comment" in t.intent


@pytest.mark.parametrize("seed", SEEDS)
def test_wa280_targets_are_the_unique_latest_dated_pending_orders(seed):
    d = site_data("shop", seed, 2)
    p = _sample(TEMPLATES["shop.wa280.notify"], seed, "0")
    names = [c["name"] for c in d["customers"]]
    assert 4 <= len(p["customer_ids"]) <= 6
    for cid, name, oid in zip(p["customer_ids"], p["customers"], p["order_ids"]):
        assert names.count(name) == 1
        pend = sorted((o for o in d["orders"] if o["customer_id"] == cid and o["status"] == "pending"), key=lambda o: o["created"])
        assert len(pend) >= 2 and pend[-1]["created"] > pend[-2]["created"] and pend[-1]["id"] == oid


def _maxid_differs(seed):
    t = first("shop.wa280.notify", seed, True)
    d = site_data("shop", seed, 2)
    top = {c: max((o for o in d["orders"] if o["customer_id"] == c and o["status"] == "pending"), key=lambda o: o["id"])["id"]
           for c in t.params["customer_ids"]}
    return t, [(oid, top[c]) for c, oid in zip(t.params["customer_ids"], t.params["order_ids"]) if top[c] != oid]


def test_wa280_grading_dates_not_ids_and_no_double_comment():
    t, diff = next((x for x in map(_maxid_differs, SEEDS) if x[1]))
    msg = t.params["message"]
    with make_episode(t) as ep:
        for oid in t.params["order_ids"]:
            _comment(ep, oid, msg.upper() + ".")  # case and a trailing period are free
        assert grade(t, ep.handles, None).success
        _comment(ep, t.params["order_ids"][0], msg)  # the same comment twice
        assert not grade(t, ep.handles, None).success
    with make_episode(t) as ep:  # "most recent" read as the highest order number
        targets = dict(diff)
        for oid in t.params["order_ids"]:
            _comment(ep, targets.get(oid, oid), msg)
        res = grade(t, ep.handles, None)
        assert not res.success and "collateral=[]" not in res.detail


# ----------------------------------------------------------------------------------------------- wa284
@pytest.mark.parametrize("seed", SEEDS)
def test_wa284_orders_are_open_distinct_and_untracked(seed):
    d = site_data("shop", seed, 2)
    p = _sample(TEMPLATES["shop.wa284.tracking"], seed, "0")
    status = {o["id"]: o["status"] for o in d["orders"]}
    tracked = {s["order_id"] for s in d["shipments"]}
    ids = [i["order_id"] for i in p["items"]]
    assert len(set(ids)) == len(ids) and 5 <= len(ids) <= 7
    assert all(status[i] in ("pending", "processing") and i not in tracked for i in ids)
    assert len({i["tracking"] for i in p["items"]}) == len(ids)


def test_wa284_carrier_names_map_to_the_select_options():
    t = next(x for x in (first("shop.wa284.tracking", s, True) for s in SEEDS)
             if any(i["service"] == "Federal Express" for i in x.params["items"]))
    fx = next(i for i in t.params["items"] if i["service"] == "Federal Express")
    assert "Federal Express" in t.intent and fx["carrier"] == "FedEx"
    with make_episode(t) as ep:
        for i in t.params["items"]:
            _shipment(ep, i["order_id"], i["carrier"], i["tracking"])
        assert grade(t, ep.handles, None).success
    with make_episode(t) as ep:  # default carrier left on UPS
        for i in t.params["items"]:
            _shipment(ep, i["order_id"], "UPS" if i is fx else i["carrier"], i["tracking"])
        assert not grade(t, ep.handles, None).success


# ----------------------------------------------------------------------------------------------- wa257
@pytest.mark.parametrize("seed", SEEDS)
def test_wa257_orders_are_open_and_distractor_is_open(seed):
    d = site_data("shop", seed, 2)
    p = _sample(TEMPLATES["shop.wa257.cancel_orders"], seed, "0")
    status = {o["id"]: o["status"] for o in d["orders"]}
    dis = p["_g"]["distractor"][2]
    assert 5 <= len(p["order_ids"]) <= 10 and all(status[i] in ("pending", "processing") for i in p["order_ids"])
    assert dis not in p["order_ids"] and status[dis] in ("pending", "processing")
    assert all(f"#{i}" in p["id"] for i in p["order_ids"])


# ------------------------------------------------------------------------------------------ cancel_low_stock
@pytest.mark.parametrize("seed", SEEDS)
def test_cancel_low_stock_targets_are_exactly_the_join(seed):
    d = site_data("shop", seed, 2)
    p = _sample(TEMPLATES["shop.chore.cancel_low_stock"], seed, "0")
    stock = {x["id"]: x["stock"] for x in d["products"]}
    name = {x["id"]: x["name"] for x in d["products"]}
    status = {o["id"]: o["status"] for o in d["orders"]}
    want = {}
    for it in d["order_items"]:
        if status[it["order_id"]] == p["status"] and stock[it["product_id"]] < p["k"]:
            want.setdefault(it["order_id"], set()).add(name[it["product_id"]])
    assert {x["order_id"]: set(x["products"]) for x in p["orders"]} == want and 4 <= len(want) <= 12
    dis = p["_g"]["distractor"][2]
    assert dis not in want and status[dis] in ("pending", "processing")


def test_cancel_low_stock_any_low_stock_name_and_both_writes():
    t = next(x for x in (first("shop.chore.cancel_low_stock", s, True) for s in SEEDS)
             if any(len(o["products"]) > 1 for o in x.params["orders"]))
    with make_episode(t) as ep:  # the last low-stock product of a multi-product order is fine too
        for o in t.params["orders"]:
            apply(ep.handle.db_path, "orders", o["order_id"], {"status": "canceled"})
            _comment(ep, o["order_id"], f"canceled: {o['products'][-1]} is low on stock.")
        assert grade(t, ep.handles, None).success
    with make_episode(t) as ep:  # canceled, but no comments
        for o in t.params["orders"]:
            apply(ep.handle.db_path, "orders", o["order_id"], {"status": "canceled"})
        assert not grade(t, ep.handles, None).success
