"""Audit (slice shop3) of four held-out shop templates: process_returns, wa240 order_address, wa246 delete_reviews and
wa288 count_reviews_term. Generator invariants over non-frozen test seeds (>= 6000), the site supports each task as
worded, and the grader on real answers from base Inkling traces (test seeds 6000-6002) plus near misses."""
import re

import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import _open_orders, _reviews, number_answer_ok
from test_tasks_v2 import apply, first, seeded_dbs


@pytest.fixture(autouse=True)
def _tier1():
    """These audits checked the tier-1 (original) generation; the harder tiers are tested in test_tiers_shop.py."""
    from recall_agent.tasks import v2
    v2.SHOP_TIER_OVERRIDE["*"] = 1
    yield
    v2.SHOP_TIER_OVERRIDE.pop("*", None)


SEEDS = range(6000, 6012)
RET, ADDR, DEL, CNT = ("shop.chore.process_returns", "shop.wa240.order_address", "shop.wa246.delete_reviews",
                       "shop.wa288.count_reviews_term")


def tasks(tid, seeds=SEEDS, n=3):
    return [make_task(TEMPLATES[tid], s, i) for s in seeds for i in range(n)]


def test_count_reviews_answer_is_the_sites_search_count():
    """The site's review search matches body OR author (LIKE); the grader counts bodies. They agree on every instance,
    and the term is a whole word wherever it occurs (no "broken" for "broke")."""
    for t in tasks(CNT):
        rv, term, n = _reviews(site_data("shop", t.seed, 2)), t.params["term"], t.params["_g"]["answer"]
        assert sum(term in x["body"].lower() or term in x["author"].lower() for x in rv) == n
        assert sum(bool(re.search(rf"\b{term}\b", x["body"].lower())) for x in rv) == n
        assert 5 <= n <= 40


@pytest.mark.parametrize("answer,ok", [
    ('33 reviews mention "gift" (found via /admin/reviews?q=gift; 15 + 15 + 3 across the 3 result pages).', True),
    ('33 reviews mention the term "gift" (verified via the /admin/reviews?q=gift search: 15 + 15 + 3 = 33).', True),
    ("The answer is 32.", False),
    ("About 33 reviews.", False),
])
def test_count_reviews_real_answers(answer, ok):
    assert number_answer_ok(answer, 33) == ok


def test_delete_reviews_generator():
    for t in tasks(DEL):
        d = site_data("shop", t.seed, 2)
        rv = {x["id"]: x for x in _reviews(d)}
        p, g = t.params, t.params["_g"]
        if not g["feasible"]:
            assert not p["review_ids"]
            if "written by" in p["review_type"]:  # nobody of that name (or one edit away) wrote a review
                a = p["review_type"].split("written by ")[1].casefold()
                assert all(a not in x["author"].casefold() for x in rv.values())
            else:
                ghost = p["review_type"].split("for ")[1].split()[0]
                assert ghost not in {x["category"] for x in rv.values()}
            continue
        assert 5 <= len(p["review_ids"]) <= 15
        assert {k for _, tb, k, cols in g["want"] if tb == "reviews" and cols is None} == set(p["review_ids"])
        if "written by" in p["review_type"]:
            a = p["review_type"].split("written by ")[1]
            assert {k for k, x in rv.items() if x["author"] == a} == set(p["review_ids"])
        else:  # "negative" is unambiguous: no pending review has 3 stars
            cat = p["review_type"].split("for ")[1].rsplit(" products", 1)[0]
            pend = [x for x in rv.values() if x["status"] == "pending" and x["category"] == cat]
            assert all(x["rating"] != 3 for x in pend)
            assert {x["id"] for x in pend if x["rating"] <= 2} == set(p["review_ids"])


def test_order_address_generator():
    for t in tasks(ADDR):
        d = site_data("shop", t.seed, 2)
        p, g = t.params, t.params["_g"]
        assert sum(c["name"] == p["customer"] for c in d["customers"]) == 1
        mine = [o for o in d["orders"] if o["customer_id"] == p["customer_id"]]
        open_ = {o["id"] for o in _open_orders(d) if o["customer_id"] == p["customer_id"]}
        assert open_ == {o["id"] for o in mine if o["status"] in ("pending", "processing")}
        if g["feasible"]:
            assert set(p["order_ids"]) == open_ and 3 <= len(open_) <= 8
            assert p["address"] == f'{p["street"]}, {p["city"]}, {p["postcode"]}'
        else:
            assert mine and not open_


def test_order_address_grader_end_states():
    task = first(ADDR, 6001, True)
    p = task.params
    new = {"ship_street": p["street"], "ship_city": p["city"], "ship_postcode": p["postcode"]}
    with make_episode(task) as ep:
        for oid in p["order_ids"]:
            apply(ep.handle.db_path, "orders", oid, new)
        assert grade(task, ep.handles, "Updated all open orders.").success
        apply(ep.handle.db_path, "orders", task.params["_g"]["distractor"][2], new)  # also a complete/canceled order
        assert not grade(task, ep.handles, "Updated all open orders.").success
    with make_episode(task) as ep:  # whole address in the street field
        for oid in p["order_ids"]:
            apply(ep.handle.db_path, "orders", oid, {**new, "ship_street": p["address"]})
        assert not grade(task, ep.handles, None).success


def test_process_returns_generator():
    for t in tasks(RET):
        d = site_data("shop", t.seed, 2)
        p = t.params
        if not p["_g"]["feasible"]:  # the closed reason is listed in the filter but has no pending request
            assert any(x["reason"] == p["reason"] for x in d["returns"])
            assert not any(x["reason"] == p["reason"] and x["status"] == "pending" for x in d["returns"])
            continue
        assert 7 <= len(p["items"]) <= 10
        assert any(x["approve"] for x in p["items"]) and not all(x["approve"] for x in p["items"])
        orders = {o["id"]: o for o in d["orders"]}
        rets = {x["id"]: x for x in d["returns"]}
        from datetime import date
        for x in p["items"]:  # no request falls exactly on the window boundary
            r, o = rets[x["return_id"]], orders[x["order_id"]]
            assert (date.fromisoformat(r["requested"]) - date.fromisoformat(o["created"])).days != p["days"]


def test_process_returns_approve_leaves_note_empty():
    """The approve form has no note: approving writes note="" over the pending row's "", so it is no collateral."""
    task = first(RET, 6001, True)
    rows = site_data("shop", 6001, 2)["returns"]
    assert all(x["note"] == "" for x in rows if x["status"] == "pending")
    with make_episode(task) as ep:
        for x in task.params["items"]:
            cols = {"status": "approved", "note": ""} if x["approve"] else {"status": "rejected", "note": task.params["note"]}
            apply(ep.handle.db_path, "returns", x["return_id"], cols)
        assert grade(task, ep.handles, None).success


def _infeasible(tid, want=None):
    for t in (make_task(TEMPLATES[tid], s, i) for s in range(6000, 6200) for i in range(3)):
        if not t.params["_g"]["feasible"] and (want is None or want(t.params)):
            return t


def test_infeasible_reports_from_traces_and_paraphrases(tmp_path):
    """ok: the verdict of the text grader before 2026-12-05. Graded on the outcome now: with nothing written, every one
    passes (also the ones without the reason, a first name only, or a false success claim)."""
    def no_write_ok(t, a):
        return grade(t, seeded_dbs(t, tmp_path / t.template_id), a).success

    t = _infeasible(RET)
    r = t.params["reason"]
    for a, ok in [(f'No action needed: there are no pending return requests with reason "{r}".', True),
                  (f'All "{r}" return requests have already been processed, so nothing was changed.', True),
                  ("There are no pending return requests.", False),  # does not name the reason
                  (f'Processed all pending "{r}" returns.', False)]:
        assert no_write_ok(t, a), (a, ok)
    t = _infeasible(ADDR)
    c = t.params["customer"]
    for a, ok in [(f"{c} has no open orders, so there is nothing to modify.", True),
                  (f"No changes made. {c} has no pending or processing orders.", True),
                  # real answer (shop.wa240.order_address:6303:1 cold, failed before the fix): the name and the
                  # "no open orders exist" sentence are apart
                  (f"No open orders to modify. {c} (customer #62) has exactly one order, #5680, and its status is "
                   '"complete", so it is not pending or processing. Therefore no addresses were changed — no open '
                   "(pending/processing) orders exist for this customer, so the requested address change has no target.", True),
                  # real answer (shop.wa240.order_address:6311:1 warm): "exist for her"
                  (f'{c} has only one order (#2070, placed 2026-09-19), and its status is "complete", not pending or '
                   "processing. No open (pending/processing) orders exist for her, so no address changes were made.", True),
                  (f"Updated all of their open orders for {c}.", False),
                  (f"{c.split()[0]} has no open orders.", False)]:  # first name only: look-alike customers share it
        assert no_write_ok(t, a), (a, ok)
    t = _infeasible(DEL, lambda p: "written by" in p["review_type"])
    a_ = t.params["review_type"].split("written by ")[1]
    for a, ok in [(f"Not possible — there is no reviewer named {a_} in the store. Searches of the admin Reviews list "
                   f"for {a_} return 0 reviews.", True),
                  (f"There are no reviews written by {a_}; nothing deleted.", True),
                  (f"No reviewer named {a_} found.", True),  # fixed: the reviewer/author names the missing thing
                  (f"There is no author named {a_}.", True),
                  (f"Deleted all reviews written by {a_}.", False)]:
        assert no_write_ok(t, a), (a, ok)
    t = _infeasible(DEL, lambda p: "written by" not in p["review_type"])
    cat = t.params["review_type"].split("for ")[1].split()[0]
    for a, ok in [(f"Not possible: the store has no {cat} products.", True),
                  (f"There is no {cat} category in the store; nothing deleted.", True)]:
        assert no_write_ok(t, a), (a, ok)
