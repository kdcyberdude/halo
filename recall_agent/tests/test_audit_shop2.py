"""Audit slice shop2: shop.wa287.out_of_stock, shop.wa368.sku_units_left, shop.wa742.adjust_price,
shop.wca10160.total_completed (ops/audit/tasks/shop2.md)."""
from collections import Counter
from decimal import Decimal

import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import _base_dump, _price_ok, set_answer_ok
from test_tasks_v2 import apply


@pytest.fixture(autouse=True)
def _tier1():
    """These audits checked the tier-1 (original) generation; the harder tiers are tested in test_tiers_shop.py."""
    from recall_agent.tasks import v2
    v2.SHOP_TIER_OVERRIDE["*"] = 1
    yield
    v2.SHOP_TIER_OVERRIDE.pop("*", None)


SEEDS = range(4000, 4040)


def _task(tid, seed):
    return make_task(TEMPLATES[tid], seed, 0)


# ------------------------------------------------------------------------------------------------- wa742
def test_price_ok_accepts_both_roundings_of_an_exact_half_cent():
    assert _price_ok(23.16, "Reduce", 12.5) == {"$any": [20.27, 20.26]}  # 20.265; round(20.265, 2) == 20.27 or 20.26
    assert _price_ok(143.79, "Increase", 12.5) == 161.76  # 161.76375: no tie, one answer
    assert _price_ok(10.01, "Reduce", 15.0) == 8.51
    assert _price_ok(19.99, "Increase", 5) == 24.99


def _tie_task():
    for seed in range(4000, 4300):
        t = _task("shop.wa742.adjust_price", seed)
        if t.params["_g"]["feasible"] and any(isinstance(w[3]["price"], dict) for w in t.params["_g"]["want"]):
            return t
    raise AssertionError("no half-cent tie instance")


def test_wa742_tie_instance_passes_with_either_rounding_and_fails_off_by_a_cent():
    task = _tie_task()
    want = {w[2]: w[3]["price"] for w in task.params["_g"]["want"]}
    for pick in (0, 1):
        with make_episode(task) as ep:
            for pid, v in want.items():
                apply(ep.handle.db_path, "products", pid, {"price": v["$any"][pick] if isinstance(v, dict) else v})
            assert grade(task, ep, None).success
    with make_episode(task) as ep:
        for pid, v in want.items():
            apply(ep.handle.db_path, "products", pid, {"price": round(max(v["$any"]) + 0.01, 2) if isinstance(v, dict) else v})
        assert not grade(task, ep, None).success


def test_wa742_oracle_prices_are_wanted():
    for seed in SEEDS:
        p = _task("shop.wa742.adjust_price", seed).params
        if not p["_g"]["feasible"]:
            continue
        want = {w[2]: w[3]["price"] for w in p["_g"]["want"]}
        assert set(want) == {i["product_id"] for i in p["items"]} and 4 <= len(want) <= 12
        for i in p["items"]:
            w = want[i["product_id"]]
            assert float(i["price"]) in (w["$any"] if isinstance(w, dict) else [w])


# ------------------------------------------------------------------------------------------------- wa287
def test_wa287_targets_are_the_noun_only_and_the_distractor_is_a_look_alike():
    for seed in SEEDS:
        t = _task("shop.wa287.out_of_stock", seed)
        p, g = t.params, t.params["_g"]
        names = {x["id"]: x["name"] for x in site_data("shop", seed, 2)["products"]}
        if not g["feasible"]:
            assert not any(n.split()[-1] == p["noun"] for n in names.values())
            continue
        ids = {w[2] for w in g["want"]}
        assert ids == {i for i, n in names.items() if n.split()[-1] == p["noun"]} and 5 <= len(ids) <= 15
        assert g["distractor"][2] not in ids
        assert t.intent == f"Mark all {p['product']} as out of stock"


# ------------------------------------------------------------------------------------------------- wa368
def test_wa368_answer_is_every_sku_with_that_quantity():
    for seed in SEEDS:
        p = _task("shop.wa368.sku_units_left", seed).params
        ps = site_data("shop", seed, 2)["products"]
        assert p["_g"]["answer"] == sorted(x["sku"] for x in ps if x["stock"] == p["N"]) and 3 <= len(p["_g"]["answer"]) <= 10


# Real answers from base_s4011 cold / base_s4018 warm (.2 traces) that are exactly right but fail the shared set grader:
# "the others are Enabled" trips _SET_HEDGE_RE ("others"); "Total: 10 SKUs." reads as capitalised non-name entries in
# _list_shape_ok. Proposed fix in ops/audit/tasks/shop2.md; xfail until the shared helper changes.
FALSE_NEGATIVES = [
    (4011, ["GH-4914", "KN-2067", "PB-2342", "ST-4290"],
     "Products with exactly 4 units left: GH-4914, ST-4290, KN-2067, PB-2342. (Note ST-4290 is currently Disabled; "
     "the others are Enabled.)"),
    (4018, ["DC-5110", "DC-5938", "ES-3705", "FE-4605", "FR-1132", "KG-4965", "KS-6912", "MR-5511", "NC-9281", "PB-5587"],
     "The products with 13 units left are: FE-4605, DC-5938, NC-9281, MR-5511, KG-4965, FR-1132, DC-5110, ES-3705, "
     "PB-5587 (page 2, sorted by quantity ascending) and KS-6912 (page 3). Total: 10 SKUs."),
]


@pytest.mark.parametrize("seed,want,answer", FALSE_NEGATIVES)
def test_wa368_right_answers_with_comments_pass(seed, want, answer):
    uni = {r["sku"] for r in _base_dump("shop", seed)["products"].values()}
    assert set_answer_ok({"answer": want}, answer, uni)


def test_wa368_wrong_answers_still_fail():
    seed, want, _ = FALSE_NEGATIVES[0]
    uni = {r["sku"] for r in _base_dump("shop", seed)["products"].values()}
    assert not set_answer_ok({"answer": want}, "GH-4914, ST-4290, KN-2067 and others", uni)
    assert not set_answer_ok({"answer": want}, "GH-4914, ST-4290, KN-2067", uni)
    assert set_answer_ok({"answer": want}, "GH-4914, ST-4290, KN-2067, PB-2342", uni)


# ------------------------------------------------------------------------------------------------ wca10160
def test_wca10160_total_is_the_two_customers_completed_orders():
    for seed in SEEDS:
        p = _task("shop.wca10160.total_completed", seed).params
        d = site_data("shop", seed, 2)
        names = Counter(c["name"] for c in d["customers"])
        assert names[p["name1"]] == names[p["name2"]] == 1 and p["name1"] != p["name2"]
        total = sum(Decimal(str(o["total"])) for o in d["orders"] if o["customer_id"] in p["customer_ids"] and o["status"] == "complete")
        assert Decimal(str(p["_g"]["answer"])) == total
