"""Difficulty tiers of the 12 shop templates (ops/audit/tasks/tiers-shop.md): the tier is a generation parameter
recorded in params["tier"] (default = SHOP_TIERS, override per test / env), tier 1 is the original generation, every
tier is solvable by the oracle (browser run) within the template's budget, and the grader at every tier accepts the
valid end states and answer formats but fails: done without acting, a false infeasible claim, partial work, acting on
every candidate (over-broad), a look-alike, and a confident wrong answer."""
import hashlib
import json
from contextlib import contextmanager
from datetime import date
from decimal import Decimal

import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, generate, grade, make_episode
from recall_agent.tasks import v2
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import ENDPOINTS, SHOP_TIER_IDEAL, SHOP_TIERS, V2, _mat, _open_orders, _reviews
from test_tasks_v2 import apply, touch_distractor
from test_tasks_v2_chore import set_cols

TIDS = sorted(SHOP_TIERS)
SEEDS = range(7000, 7010)  # never the frozen 1001-1003
TIERS = (1, 2, 3)


@contextmanager
def tier(n):
    old = dict(v2.SHOP_TIER_OVERRIDE)
    v2.SHOP_TIER_OVERRIDE.clear()
    v2.SHOP_TIER_OVERRIDE["*"] = n
    try:
        yield
    finally:
        v2.SHOP_TIER_OVERRIDE.clear()
        v2.SHOP_TIER_OVERRIDE.update(old)


def inst(tid, n, seed, feasible=True, want=None):
    """The first instance of (template, tier, seed) with the wanted feasibility (and `want(params)`), or None."""
    with tier(n):
        for i in range(40):
            t = make_task(TEMPLATES[tid], seed, i)
            if t.params["_g"]["feasible"] == feasible and (want is None or want(t.params)):
                return t


def ok(task, answer=None, edit=None):
    """Grade a fresh episode after edit(ep) (the writes an agent made)."""
    with make_episode(task) as ep:
        if edit:
            edit(ep)
        return grade(task, ep.handles, answer).success


def solve(ep, task, skip=()):
    """Write the wanted end state directly (what a perfect agent or a correct replay leaves), except the spec entries
    whose index is in `skip`; {"$any": [...]} takes its first value."""
    g = task.params["_g"]
    first = lambda v: v["$any"][0] if isinstance(v, dict) and "$any" in v else v  # noqa: E731
    entries = [("want", x) for x in g["want"]] + [("add", x) for x in g["adds"]]
    for n, (kind, x) in enumerate(entries):
        if n in skip:
            continue
        if kind == "want":
            site, table, key, cols = x
            apply(ep.handles[site or task.site].db_path, table, key, cols and {k: first(v) for k, v in cols.items()})
        else:
            site, table, match = x
            apply(ep.handles[site or task.site].db_path, table, 900000 + n, {k: first(v) for k, v in match.items()})
    return len(entries)


def db(ep, task):
    return ep.handles[task.site].db_path


# ------------------------------------------------------------------------------------------- tier parameter
def test_default_tier_recorded_and_overridable(monkeypatch):
    monkeypatch.delenv("RECALLBENCH_TIER", raising=False)
    tasks = [t for t in generate("all", 7000, 1, version=2) if t.template_id in SHOP_TIERS]
    assert {t.template_id for t in tasks} == set(TIDS)
    for t in tasks:
        assert t.params["tier"] == SHOP_TIERS[t.template_id] == t.sibling_params["tier"], t.template_id
    # too easy in the baseline -> 3, else 2 (cancel_low_stock is too hard cold; see the report)
    assert {k for k, v in SHOP_TIERS.items() if v == 3} == {
        "shop.wa257.cancel_orders", "shop.wa368.sku_units_left", "shop.wa742.adjust_price", "shop.wca10160.total_completed",
        "shop.wa240.order_address", "shop.wa246.delete_reviews", "shop.wa288.count_reviews_term"}
    monkeypatch.setenv("RECALLBENCH_TIER", "1")
    assert make_task(TEMPLATES["shop.wa257.cancel_orders"], 7000, 0).params["tier"] == 1
    monkeypatch.setenv("RECALLBENCH_TIER", "shop.wa257.cancel_orders=2, shop.wa284.tracking=3")
    assert make_task(TEMPLATES["shop.wa257.cancel_orders"], 7000, 0).params["tier"] == 2
    assert make_task(TEMPLATES["shop.wa284.tracking"], 7000, 0).params["tier"] == 3
    assert make_task(TEMPLATES["shop.wa280.notify"], 7000, 0).params["tier"] == SHOP_TIERS["shop.wa280.notify"]
    with tier(1):  # an explicit override wins over the env
        assert make_task(TEMPLATES["shop.wa284.tracking"], 7000, 0).params["tier"] == 1


# tier-1 params minus the keys the tier change added (intent slots that are "" at tier 1, and "tier")
_ADDED = {"before", "incl", "tier", "condition", "which", "nouns", "pick", "names", "when", "reasons", "since", "total_rule", "terms",
          "scope", "named", "more"}


def test_tier1_is_the_original_generation():
    """Tier 1 = the generation before tiers existed: same intents, params, targets and siblings (checked against the
    pre-tier v2.py on 1584 instances, seeds 1, 2, 900, 4000-4014, 6000-6014; this hash pins seeds 1 and 7000)."""
    strip = lambda p: {k: v for k, v in p.items() if k not in _ADDED}  # noqa: E731
    h = hashlib.sha256()
    with tier(1):
        for tid in TIDS:
            for seed in (1, 7000):
                for i in range(2):
                    t = make_task(TEMPLATES[tid], seed, i)
                    h.update(json.dumps([t.task_id, t.intent, strip(t.params), strip(t.sibling_params)], sort_keys=True,
                                        default=str).encode())
    assert h.hexdigest()[:16] == TIER1_FINGERPRINT


TIER1_FINGERPRINT = "85ca3e40a4e1a1a8"


def test_budgets_hold_every_tier():
    for tid in TIDS:
        ideal = SHOP_TIER_IDEAL[tid]
        assert ideal[0] == V2[tid]["ideal_turns"] and list(ideal) == sorted(ideal), tid  # harder tiers never need fewer turns
        assert max(ideal) + 1 <= TEMPLATES[tid].budget_turns, tid  # par of the hardest tier within the budget


@pytest.mark.parametrize("n", (2, 3))
@pytest.mark.parametrize("tid", TIDS)
def test_tiers_generate_naturally_and_vary(tid, n):
    seen = set()
    with tier(1):
        base = len({make_task(TEMPLATES[tid], seed, i).intent for seed in SEEDS for i in range(3)})
    with tier(n):
        for seed in SEEDS:
            for i in range(3):
                t = make_task(TEMPLATES[tid], seed, i)
                assert t.params["tier"] == n and "{" not in t.intent and "None" not in t.intent and "  " not in t.intent
                seen.add(t.intent)
    assert len(seen) >= min(25, base), (tid, len(seen), base)  # as varied as tier 1


# ------------------------------------------------------------------------------------------- what each tier asks
def _check(tid, t):
    """Recompute the targets of a tiered instance from the seeded data, independently of the sampler."""
    d, p, g = site_data("shop", t.seed, 2), t.params, t.params["_g"]
    orders = {o["id"]: o for o in d["orders"]}
    prod = {x["id"]: x for x in d["products"]}
    want = {k for _, tb, k, _ in g["want"]}
    if tid == "shop.wa257.cancel_orders":
        mats = {}
        for it in d["order_items"]:
            mats.setdefault(it["order_id"], set()).add(_mat(prod[it["product_id"]]["name"]))
        limit = int(p["condition"].split("$")[1].split(":")[0].split()[0])
        mat = p["condition"].split("contain a ")[1].split()[0] if "contain a" in p["condition"] else None
        stay = {i for i in p["listed"] if orders[i]["total"] > limit or (mat and mat in mats[i])}
        assert want == set(p["listed"]) - stay and len(stay) >= 2 and all(orders[i]["status"] in ("pending", "processing")
                                                                            for i in p["listed"])
        if mat:  # the material rule removes 2-3 orders the total rule keeps
            assert sum(mat in mats[i] and orders[i]["total"] <= limit for i in p["listed"]) >= 2
    elif tid == "shop.wa280.notify":
        for cid, oid in zip(p["customer_ids"], p["order_ids"]):
            mine = [o for o in d["orders"] if o["customer_id"] == cid and o["status"] in ("pending", "processing")]
            assert oid == max(mine, key=lambda o: o["created"])["id"]
        assert sum(orders[o]["status"] == "processing" for o in p["order_ids"]) >= (1 if p["tier"] == 2 else 2)
    elif tid == "shop.wa284.tracking":
        cust = {c["id"]: c["name"] for c in d["customers"]}
        assert len(p["named"]) >= (2 if p["tier"] == 2 else 3)
        for oid in p["named"]:
            o = orders[oid]
            assert f"{cust[o['customer_id']]}'s {o['status']} order from {o['created']}" in t.intent and f"#{oid}" not in t.intent
            assert sum((x["customer_id"], x["status"], x["created"]) == (o["customer_id"], o["status"], o["created"])
                       for x in d["orders"]) == 1
    elif tid == "shop.wa287.out_of_stock":
        ps = [x for x in d["products"] if x["name"].split()[-1] in p["nouns"]]
        assert want == {x["id"] for x in ps if x["stock"] < p["k"]} and sum(x["stock"] >= p["k"] for x in ps) >= 2
        assert len(p["nouns"]) == p["tier"] - 1
    elif tid == "shop.wa368.sku_units_left":
        inr = [x for x in d["products"] if p["lo"] <= x["stock"] <= p["hi"]]
        assert g["answer"] == sorted(x["sku"] for x in inr if x["enabled"]) and any(not x["enabled"] for x in inr)
    elif tid == "shop.wa742.adjust_price":
        ps = [x for x in d["products"] if x["name"].split()[1] in p["materials"] and x["category"] == p["category"]]
        assert want == {x["id"] for x in ps if x["price"] > p["limit"]} and sum(x["price"] <= p["limit"] for x in ps) >= 2
    elif tid == "shop.wca10160.total_completed":
        names = p["customers"]
        assert len(names) == p["tier"]
        m1, m2 = (v2.MONTHS.index(w) + 1 for w in p["when"].split()[1::2][:2])
        cid = {c["name"]: c["id"] for c in d["customers"]}
        done = [o for o in d["orders"] if o["status"] == "complete" and o["customer_id"] in {cid[x] for x in names}]
        inside = [o for o in done if m1 <= int(o["created"][5:7]) <= m2]
        if p["tier"] == 3:  # only the category's lines of the window orders; 1+ order without it and 1+ mixed
            assert f"counting only the {p['category']} items" in t.intent and 4 <= len(inside) <= 12
            lines = {o["id"]: [it for it in d["order_items"] if it["order_id"] == o["id"]] for o in inside}
            cat = lambda it: prod[it["product_id"]]["category"] == p["category"]  # noqa: E731
            assert Decimal(str(g["answer"])) == sum(Decimal(str(it["price"])) * it["qty"] for ls in lines.values() for it in ls if cat(it))
            assert any(not any(map(cat, ls)) for ls in lines.values()) and any(any(map(cat, ls)) and not all(map(cat, ls))
                                                                              for ls in lines.values())
        else:
            assert Decimal(str(g["answer"])) == sum(Decimal(str(o["total"])) for o in inside)
        for x in names:  # every customer has completed orders inside and outside the window
            assert {m1 <= int(o["created"][5:7]) <= m2 for o in done if o["customer_id"] == cid[x]} == {True, False}
    elif tid == "shop.chore.cancel_low_stock":
        sts = p["statuses"]
        for x in p["orders"]:
            low = [prod[it["product_id"]] for it in d["order_items"] if it["order_id"] == x["order_id"]
                   and prod[it["product_id"]]["stock"] < p["k"]]
            assert orders[x["order_id"]]["status"] in sts and x["products"] == sorted(
                {q["name"] for q in low if q["stock"] == min(y["stock"] for y in low)})
        if p["before"]:  # tier 3: only orders placed before the date; later ones with a low-stock product stay
            day = str(date(2026, v2.MONTHS.index(p["before"].split()[-3]) + 1, 1))
            assert all(orders[x["order_id"]]["created"] < day for x in p["orders"])
        if p["tier"] == 3:  # only customers of two groups; 1+ low-stock order of the third group stays open
            grp = {c["id"]: c["grp"] for c in d["customers"]}
            assert all(grp[orders[x["order_id"]]["customer_id"]] != p["skip_group"] for x in p["orders"]) and p["kept"]
            assert p["skip_group"] not in p["before"] and all(grp[orders[o]["customer_id"]] == p["skip_group"] for o in p["kept"])
            low = {it["order_id"] for it in d["order_items"] if prod[it["product_id"]]["stock"] < p["k"]
                   and orders[it["order_id"]]["status"] in sts and orders[it["order_id"]]["created"] < day}
            assert {x["order_id"] for x in p["orders"]} == {o for o in low if grp[orders[o]["customer_id"]] != p["skip_group"]}
    elif tid == "shop.chore.process_returns":
        rets = {x["id"]: x for x in d["returns"]}
        for x in p["items"]:
            rq, o = rets[x["return_id"]], orders[x["order_id"]]
            span = (date.fromisoformat(rq["requested"]) - date.fromisoformat(o["created"])).days
            assert x["approve"] == (o["status"] == "complete" and span <= p["days"] and o["total"] >= p["limit"])
            assert rq["reason"] in p["reason_list"] and rq["status"] == "pending"
        assert any(orders[x["order_id"]]["status"] == "complete" and not x["approve"] and orders[x["order_id"]]["total"] < p["limit"]
                   for x in p["items"])
        if p["tier"] == 3:  # older pending requests of the same reasons stay
            since = p["since"].split()[-1]
            mine = {x["return_id"] for x in p["items"]}
            assert {x["id"] for x in d["returns"] if x["status"] == "pending" and x["reason"] in p["reason_list"]
                    and x["requested"] >= since} == mine
            assert any(x["status"] == "pending" and x["reason"] in p["reason_list"] and x["requested"] < since for x in d["returns"])
    elif tid == "shop.wa240.order_address":
        groups = p.get("groups", [p])
        exp = set()
        for x in groups:
            mine = [o for o in _open_orders(d) if o["customer_id"] == x["customer_id"]]
            ts = {o["id"] for o in mine if o["ship_city"] == x["old_city"]}
            assert set(x["order_ids"]) == ts and len(ts) >= 1 + (p["tier"] == 2) and len(mine) >= len(ts)
            exp |= ts
        assert want == exp and len(want) >= 2 and len(groups) == 1 + (p["tier"] == 3)
        if p["tier"] == 3:
            assert 3 <= len(want) <= 8 and groups[0]["customer_id"] != groups[1]["customer_id"]
            assert groups[1]["customer"] in t.intent and groups[1]["address"] in t.intent
    elif tid == "shop.wa246.delete_reviews":
        rv = _reviews(d)
        ids = set()
        for x in p["passes"]:
            f = x["filter"]
            ids |= {r["id"] for r in rv if (r["author"] == f["q"] if "q" in f else False)}
        cats = [e for e in p["entities"] if e in {r["category"] for r in rv}]
        ids |= {r["id"] for r in rv if r["category"] in cats and r["status"] == "pending" and r["rating"] <= 2}
        assert want == ids and 10 <= len(ids) <= 18
    elif tid == "shop.wa288.count_reviews_term":
        rv = _reviews(d)
        hit = [r for r in rv if any(t in r["body"].lower() for t in p["term_list"])]
        if p["tier"] == 3:  # the extra row condition; 2+ of the category's hits fail it
            f = {"approved": lambda r: r["status"] == "approved", "low": lambda r: r["rating"] <= 2,
                 "high": lambda r: r["rating"] >= 4}[p["cond"]]
            incat = [r for r in hit if r["category"] == p["category"]]
            assert g["answer"] == sum(map(f, incat)) and len(incat) - g["answer"] >= 2 and 6 <= g["answer"] <= 15
            assert 2 <= len(p["term_list"]) <= 3 and "counting only" in t.intent
            hit = [r for r in hit if f(r)]
        assert g["answer"] == sum(r["category"] == p["category"] for r in hit)
        search_total = sum(any(t in (r["body"] + r["author"]).lower() for t in p["term_list"][:1]) for r in rv)
        assert g["answer"] != search_total  # the page's "N reviews found" is not the answer


@pytest.mark.parametrize("n", (2, 3))
@pytest.mark.parametrize("tid", TIDS)
def test_tier_targets_follow_the_intent(tid, n):
    with tier(n):
        for seed in SEEDS:
            for i in range(2):
                t = make_task(TEMPLATES[tid], seed, i)
                if t.params["_g"]["feasible"]:
                    _check(tid, t)


# ------------------------------------------------------------------------------------------- grader bypasses
def _broad(tid, task):
    """The over-broad edit: act on every candidate the intent's surface matches (no reading of the condition)."""
    p, d = task.params, site_data("shop", task.seed, 2)

    def edit(ep):
        path = db(ep, task)
        if tid == "shop.wa257.cancel_orders":
            for i in p["listed"]:
                apply(path, "orders", i, {"status": "canceled"})
        elif tid == "shop.wa280.notify":  # every open order of each customer
            for cid in p["customer_ids"]:
                for n, o in enumerate(x for x in _open_orders(d) if x["customer_id"] == cid):
                    apply(path, "order_comments", 800000 + cid * 50 + n, {"order_id": o["id"], "body": p["message"]})
        elif tid == "shop.wa284.tracking":
            solve(ep, task)
            touch_distractor(ep, task)
        elif tid == "shop.wa287.out_of_stock":
            for x in d["products"]:
                if x["name"].split()[-1] in p["nouns"]:
                    apply(path, "products", x["id"], {"stock": 0})
        elif tid == "shop.wa742.adjust_price":
            solve(ep, task)
            for x in d["products"]:
                if x["name"].split()[1] in p["materials"] and x["category"] == p["category"] and x["price"] <= p["limit"]:
                    apply(path, "products", x["id"], {"price": round(x["price"] * 0.9, 2)})
        elif tid == "shop.chore.cancel_low_stock":
            solve(ep, task)
            touch_distractor(ep, task)
        elif tid == "shop.chore.process_returns":  # approve every listed request (ignores total and window)
            for x in p["items"]:
                apply(path, "returns", x["return_id"], {"status": "approved"})
        elif tid == "shop.wa240.order_address":
            for x in p.get("groups", [p]):
                for o in _open_orders(d):
                    if o["customer_id"] == x["customer_id"]:
                        apply(path, "orders", o["id"], {"ship_street": x["street"], "ship_city": x["city"], "ship_postcode": x["postcode"]})
        elif tid == "shop.wa246.delete_reviews":  # the one-letter twins of the authors too / pending negatives of any category
            rv = _reviews(d)
            for x in p["passes"]:
                f = x["filter"]
                for r in rv:
                    if ("q" in f and (v2._near(f["q"], r["author"]) or r["author"].split()[0] == f["q"].split()[0])) or \
                            ("status" in f and r["status"] == "pending" and r["rating"] <= 2):
                        apply(path, "reviews", r["id"], None)
    return edit


def _broad_answer(tid, task):
    p, d, g = task.params, site_data("shop", task.seed, 2), task.params["_g"]
    if tid == "shop.wa368.sku_units_left":  # the range without the Enabled filter
        return ", ".join(sorted(x["sku"] for x in d["products"] if p["lo"] <= x["stock"] <= p["hi"]))
    if tid == "shop.wca10160.total_completed" and p["tier"] == 3:  # the window orders' totals (category ignored)
        return str(sum(Decimal(str(o["total"])) for o in d["orders"] if o["id"] in sum(p["order_ids"], [])))
    if tid == "shop.wca10160.total_completed":  # all completed orders, ignoring the window
        cid = {c["name"]: c["id"] for c in d["customers"]}
        return str(sum(Decimal(str(o["total"])) for o in d["orders"] if o["status"] == "complete"
                       and o["customer_id"] in {cid[x] for x in p["customers"]}))
    if tid == "shop.wa288.count_reviews_term" and p["tier"] == 3:  # the category's hits, the extra condition ignored
        return str(sum(r["category"] == p["category"] and any(t in r["body"].lower() for t in p["term_list"]) for r in _reviews(d)))
    if tid == "shop.wa288.count_reviews_term":  # each term's category count added up (the overlap twice) / the search total
        rv = _reviews(d)
        if len(p["term_list"]) > 1:
            return str(sum(r["category"] == p["category"] for t in p["term_list"] for r in rv if t in r["body"].lower()))
        return str(sum(p["term"] in (r["body"] + r["author"]).lower() for r in rv))


RETRIEVE = {"shop.wa368.sku_units_left", "shop.wca10160.total_completed", "shop.wa288.count_reviews_term"}


def _right_answers(tid, task):
    a = task.params["_g"]["answer"]
    if tid == "shop.wa368.sku_units_left":
        return [", ".join(a), ", ".join(reversed(a)), "The SKUs are " + ", ".join(a[:-1]) + " and " + a[-1] + "."]
    if tid == "shop.wca10160.total_completed":
        return [f"{a:.2f}", f"${a:,.2f}", f"The total cost is ${a:,.2f}."]
    if tid == "shop.wa288.count_reviews_term":
        return [str(a), f"{a} reviews", f"There are {a} such reviews."]
    return [None]


def _wrong_answers(tid, task):
    a = task.params["_g"]["answer"]
    if tid == "shop.wa368.sku_units_left":
        return [", ".join(a[:-1]), ", ".join(a + ["ZZ-0000"])]
    if tid == "shop.wca10160.total_completed":
        return [f"{a + 10:.2f}", f"About ${a:,.2f}"]
    return [str(a + 1), f"{a} or {a + 1}"]


@pytest.mark.parametrize("n", TIERS)
@pytest.mark.parametrize("tid", TIDS)
def test_grader_at_every_tier(tid, n):
    """Valid end states and answer formats pass; no-op, false infeasible, partial, over-broad, look-alike and wrong
    answers fail."""
    for seed in (7001, 7004):
        task = inst(tid, n, seed)
        assert task is not None and task.params["tier"] == n
        g = task.params["_g"]
        if tid in RETRIEVE:
            for a in _right_answers(tid, task):
                assert ok(task, a), a
            for a in _wrong_answers(tid, task) + ([_broad_answer(tid, task)] if n > 1 else []):
                assert not ok(task, a), a
            assert not ok(task, "This task is not possible: nothing matches.")
            assert not ok(task, _right_answers(tid, task)[0], lambda ep: touch_distractor(ep, task))
            continue
        assert ok(task, None, lambda ep: solve(ep, task))  # the oracle's end state (written directly, as a replay does)
        assert ok(task, "Done.", lambda ep: solve(ep, task))
        assert not ok(task, "Done.")  # done without acting
        assert not ok(task, "This task is not possible: none of them qualify.")  # false infeasible claim
        k = len(g["want"]) + len(g["adds"])
        assert not ok(task, None, lambda ep: solve(ep, task, skip={k - 1}))  # partial work
        assert not ok(task, None, lambda ep: (solve(ep, task), touch_distractor(ep, task)))  # look-alike
        # tier 1 of wa257/wa287/wa742/wa240/wa246 has no condition beyond the named set: every candidate is a target
        if n > 1 or tid in ("shop.wa280.notify", "shop.wa284.tracking", "shop.chore.cancel_low_stock", "shop.chore.process_returns"):
            assert not ok(task, None, _broad(tid, task)), "over-broad passed"


@pytest.mark.parametrize("n", (2, 3))
def test_tier_specific_near_misses(n):
    # wa280: the latest *pending* order (the tier-1 reading) where the latest open one is processing
    t = inst("shop.wa280.notify", n, 7002)
    d = site_data("shop", t.seed, 2)

    def pending_reading(ep):
        for cid, oid in zip(t.params["customer_ids"], t.params["order_ids"]):
            pend = [o for o in d["orders"] if o["customer_id"] == cid and o["status"] == "pending"]
            target = max(pend, key=lambda o: o["created"])["id"] if pend else oid
            apply(db(ep, t), "order_comments", 800000 + cid, {"order_id": target, "body": t.params["message"]})
    assert not ok(t, None, pending_reading)
    # cancel_low_stock: a comment that names a low-stock product but not the one with the fewest units
    t = next(t for t in (inst("shop.chore.cancel_low_stock", n, s) for s in range(7000, 7020))
             if any(len(x["products"]) == 1 and _several(t, x) for x in t.params["orders"]))
    if t:
        x = next(x for x in t.params["orders"] if len(x["products"]) == 1 and _several(t, x))
        other = _several(t, x)

        def wrong_name(ep):
            solve(ep, t)
            set_cols(ep, t, "order_comments", {"order_id": x["order_id"]}, {"body": f"Canceled: {other} is low on stock"})
        assert not ok(t, None, wrong_name)
    # process_returns: approving a request that fails only the total rule
    t = inst("shop.chore.process_returns", n, 7004)
    d = site_data("shop", t.seed, 2)
    orders = {o["id"]: o for o in d["orders"]}
    x = next(x for x in t.params["items"] if not x["approve"] and orders[x["order_id"]]["status"] == "complete"
             and orders[x["order_id"]]["total"] < t.params["limit"])
    assert not ok(t, None, lambda ep: (solve(ep, t), apply(db(ep, t), "returns", x["return_id"], {"status": "approved", "note": ""})))
    # wa240: the same customer's closed order that ships to the old city (tier 3) / an open one elsewhere
    t = inst("shop.wa240.order_address", n, 7005)
    assert not ok(t, None, lambda ep: (solve(ep, t), touch_distractor(ep, t)))
    if n == 3:
        _t3_near_misses()


def _t3_near_misses():
    """Tier-3 traps of the reworked templates (2026-12-05)."""
    for seed in (7000, 7003, 7006):
        # wa240: the two customers' new addresses swapped (each customer's orders get the other one's address)
        t = inst("shop.wa240.order_address", 3, seed)
        a, b = t.params["groups"]

        def swapped(ep):
            for x, y in ((a, b), (b, a)):
                for o in x["order_ids"]:
                    apply(db(ep, t), "orders", o, {"ship_street": y["street"], "ship_city": y["city"], "ship_postcode": y["postcode"]})
        assert not ok(t, None, swapped)
        assert not ok(t, None, lambda ep: solve(ep, t, skip=set(range(len(a["order_ids"]))))), "first customer skipped"
        # cancel_low_stock: the third group's orders canceled and commented too
        t = inst("shop.chore.cancel_low_stock", 3, seed)
        d = site_data("shop", t.seed, 2)
        prod = {q["id"]: q for q in d["products"]}

        def third_group(ep):
            solve(ep, t)
            for n, o in enumerate(t.params["kept"]):
                low = min((prod[it["product_id"]] for it in d["order_items"] if it["order_id"] == o), key=lambda q: q["stock"])
                apply(db(ep, t), "orders", o, {"status": "canceled"})
                apply(db(ep, t), "order_comments", 850000 + n, {"order_id": o, "body": f"Canceled: {low['name']} is low on stock"})
        assert not ok(t, None, third_group)
        # wca10160: the category sum over every completed order (window ignored); wa288: one term's rows only
        t = inst("shop.wca10160.total_completed", 3, seed)
        cid = set(t.params["customer_ids"])
        tot = sum(Decimal(str(it["price"])) * it["qty"] for o in d["orders"] if o["customer_id"] in cid and o["status"] == "complete"
                  for it in d["order_items"] if it["order_id"] == o["id"] and prod[it["product_id"]]["category"] == t.params["category"])
        assert tot == Decimal(str(t.params["_g"]["answer"])) or not ok(t, f"${tot:,.2f}")
        t = inst("shop.wa288.count_reviews_term", 3, seed)
        f = {"approved": lambda r: r["status"] == "approved", "low": lambda r: r["rating"] <= 2, "high": lambda r: r["rating"] >= 4}[t.params["cond"]]
        one = sum(t.params["term_list"][0] in r["body"].lower() and r["category"] == t.params["category"] and f(r) for r in _reviews(site_data("shop", seed, 2)))
        assert one == t.params["_g"]["answer"] or not ok(t, str(one))


def _several(t, x):
    """Another low-stock product of order x (not the fewest-units one), or None."""
    d, p = site_data("shop", t.seed, 2), t.params
    prod = {q["id"]: q for q in d["products"]}
    low = [prod[it["product_id"]] for it in d["order_items"] if it["order_id"] == x["order_id"] and prod[it["product_id"]]["stock"] < p["k"]]
    return next((q["name"] for q in low if q["name"] not in x["products"]), None)


# ------------------------------------------------------------------------------------------- infeasible instances
INFEASIBLE = sorted(k for k in TIDS if V2[k]["infeasible"])


@pytest.mark.parametrize("n", (2, 3))
@pytest.mark.parametrize("tid", INFEASIBLE)
def test_tiered_infeasible(tid, n):
    t = next(x for x in (inst(tid, n, s, feasible=False) for s in range(7000, 7040)) if x)
    why = t.params["_g"]["why"]
    assert ok(t, f"Not possible: {why}.")
    # graded on the outcome since 2026-12-05: with nothing written any wording passes (these two were rejected for
    # naming no reason, or "no open orders" when she has some); no done or a write fails
    assert ok(t, "This can't be done: there is no such item.") and ok(t, "Done.")
    assert not ok(t, None)
    assert not ok(t, f"Not possible: {why}.", lambda ep: touch_distractor(ep, t))  # a write fails it
    if tid == "shop.wa240.order_address":
        assert ok(t, f"{t.params['customer']} has no open orders.")
        assert ok(t, f"There are no open orders of {t.params['customer']} shipping to {t.params['old_city']}.")


# ------------------------------------------------------------------------------------------- oracle in the browser
@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.mark.parametrize("n", TIERS)
@pytest.mark.parametrize("tid", TIDS)
def test_oracle_solves_every_tier(browser, tid, n):
    from test_sites_v2 import _oracle
    task = inst(tid, n, 7000 + n)
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        res = grade(task, ep.handles, answer)
        assert res.success, f"{task.intent} -> {res.detail} answer={answer!r}"
        assert hits == ENDPOINTS[tid], hits


@pytest.mark.parametrize("n", (2, 3))
@pytest.mark.parametrize("tid", INFEASIBLE)
def test_oracle_reports_tiered_infeasible(browser, tid, n):
    from test_sites_v2 import _oracle
    task = next(x for x in (inst(tid, n, s, feasible=False) for s in range(7000, 7040)) if x)
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        assert not hits and grade(task, ep.handles, answer).success, answer
