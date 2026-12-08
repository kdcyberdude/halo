"""v3 hard candidates: shop (store admin + storefront). See ops/audit/tasks/HARD_BRIEF.md and ops/audit/tasks/v3-shop.md.

Every template reads its rules from a store policy page whose numbers change per seed (Stores › Policies; seed.extend_v3),
needs facts from a second page or resource (order pages, customer pages, reports, my account), and writes through a v3
flow a real store has: a new-credit-memo page that issues a memo key, a ship page that issues a ship key (stock is
decremented, so the order of shipments matters), a merge confirmation page that issues a merge key, a version-checked
pricing form (a stale or replayed form is rejected), the products grid's "Update attributes" mass action (a selection
token), a moderation queue with a page key, a cart price rule that must exist before its coupon code, and a storefront
return form with a return key. Scale-up (Dec 6, ops/audit/tasks/v3-scale-shop.md): the v3 store is ~3x bigger
(seed._scale_v3) and the 12 pool templates sample ~3x the items (12-80 per instance over many pages), so clicking through
the UI one item at a time cannot finish within the turn limit: the agent must do one item, then replay/script the rest.
Nothing is infeasible (no natural infeasible variant): every instance has 2+ targets.

Grading is the v2 DB diff (W/A/S specs): grade.grade() routes version >= 2 to grade_v2, which diffs against the task
version's template DB; grade_v3 below is an alias kept for the tests.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from fractions import Fraction
from math import floor
from urllib.parse import urlencode

from ..oracle import SUBMIT_OK, button
from ..v2 import A, ENDPOINTS, G, S, V3, W, _and, _ids, _reg, _v2, grade_v2

TODAY = "2026-12-04"
SHOP_V3: list[str] = []  # template ids, registration order


def _shop(id, kind, split, intent, start, budget, ideal, plan, endpoints, targets, answer_type=""):
    """Register a v3 shop template (version 3, never infeasible) with its ideal warm plan and mutating endpoints."""
    def deco(fn):
        _v2(id, kind, split, "RecallBench v3 hard pool (own wording)", intent, start, budget, answer_type=answer_type,
            targets=targets, version=3)(fn)
        V3[id].update(ideal_turns=ideal, plan=plan, version=3)
        ENDPOINTS[id] = set(endpoints)
        SHOP_V3.append(id)
        return fn
    return deco


# ------------------------------------------------------------------------------------------ data helpers
_HELPERS: dict = {}


def _cached(fn):
    """Memoize a read-only view of a seeded data dict (samplers call these in loops over the scaled data)."""
    def wrap(d):
        hit = _HELPERS.get((fn.__name__, id(d)))
        if hit and hit[0] is d:
            return hit[1]
        out = fn(d)
        _HELPERS[(fn.__name__, id(d))] = (d, out)
        return out
    return wrap


@_cached
def _rules(d) -> dict:
    return {p["slug"]: json.loads(p["rules"]) for p in d["policies"]}


@_cached
def _maps(d):
    return ({o["id"]: o for o in d["orders"]}, {c["id"]: c for c in d["customers"]}, {p["id"]: p for p in d["products"]})


@_cached
def _items(d) -> dict[int, list[dict]]:
    out = {}
    for it in d["order_items"]:
        out.setdefault(it["order_id"], []).append(it)
    return out


@_cached
def _memo_items(d) -> dict[int, list[dict]]:
    """order id -> its credit memo items (each with the memo's order_id)."""
    memo_order = {m["id"]: m["order_id"] for m in d["creditmemos"]}
    out = {}
    for x in d["creditmemo_items"]:
        out.setdefault(memo_order[x["memo_id"]], []).append(x)
    return out


def _cents(x) -> int:
    return int(Decimal(str(x)).scaleb(2).to_integral_value(ROUND_HALF_UP))


def _days(a: str, b: str) -> int:
    return (date.fromisoformat(a) - date.fromisoformat(b)).days


def _plus(s: str, n: int) -> str:
    return str(date.fromisoformat(s) + timedelta(days=n))


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def _month_end(m: int) -> str:
    return _plus(f"2026-{m + 1:02d}-01", -1) if m < 12 else "2026-12-31"


def _pick(r, combos, tid):
    """A random candidate of the best quality tier: combos = [(quality, candidate)]. A seed whose data has no candidate of
    the wanted shape falls back to the next tier (sibling sampling must work on any seed)."""
    if not combos:
        raise RuntimeError(f"{tid}: no instance on this seed")
    best = max(q for q, _ in combos)
    return r.choice([c for q, c in combos if q == best])


def _money(x: float) -> str:
    return f"{x:.2f}"


def _pricing_steps(pid, fields: dict) -> list:
    steps = [("goto", f"/admin/products/{pid}/pricing")]
    steps += [("fill", f"#pricing-form input[name={k}]", v) for k, v in fields.items()]
    return steps + [("click", button("Save Pricing")), SUBMIT_OK]


# ============================================================================================ templates
# --------------------------------------------------------------------------- 1. refunds (credit memos)
SHIP_REASONS = ("Damaged on arrival", "Not as described")
FEE_REASONS = ("Changed my mind", "Wrong size")


def _refund_plan(d, lo, hi):
    """Target memos for approved returns requested in [lo, hi]: one per complete order, unrefunded lines only. None if an
    order holds two returns of one product (the policy would not say how to combine them)."""
    orders, cust, _ = _maps(d)
    fee = _rules(d)["refunds"]["fee"]
    refunded = {(o, x["product_id"]) for o, xs in _memo_items(d).items() for x in xs}
    price = {(it["order_id"], it["product_id"]): it["price"] for it in d["order_items"]}
    groups, traps = {}, {"not_complete": [], "refunded": []}
    for x in d["returns"]:
        if x["status"] != "approved" or not lo <= x["requested"] <= hi:
            continue
        o = orders[x["order_id"]]
        if o["status"] != "complete":
            traps["not_complete"].append(o["id"])
        elif (o["id"], x["product_id"]) in refunded:
            traps["refunded"].append(o["id"])
        else:
            groups.setdefault(o["id"], []).append(x)
    for x in d["returns"]:  # policy rule 2 (one memo covers every unrefunded approved return of the order): ambiguous
        if x["status"] == "approved" and x["order_id"] in groups and not lo <= x["requested"] <= hi \
                and (x["order_id"], x["product_id"]) not in refunded:
            return None
    memos = []
    for oid, xs in sorted(groups.items()):
        if len({x["product_id"] for x in xs}) != len(xs):
            return None
        o = orders[oid]
        ship = o["shipping"] if any(x["reason"] in SHIP_REASONS for x in xs) else 0.0
        base = sum(Fraction(_cents(price[(oid, x["product_id"])])) * x["qty"] for x in xs if x["reason"] in FEE_REASONS)
        if cust[o["customer_id"]]["grp"] == "Wholesale":
            base = Fraction(0)
        raw = Decimal(base.numerator) / Decimal(base.denominator) * fee / 100  # cents
        adj = sorted({float(raw.to_integral_value(ROUND_HALF_UP)) / 100, float(raw.to_integral_value(ROUND_HALF_EVEN)) / 100})
        memos.append({"order_id": oid, "lines": [(x["product_id"], x["qty"]) for x in xs], "shipping": ship, "adjustment": adj,
                      "wholesale": cust[o["customer_id"]]["grp"] == "Wholesale", "reasons": sorted({x["reason"] for x in xs})})
    return memos, traps


@_shop("shop.v3.refund_returns", "mutate", "test",
       "Refund every approved return request that was requested from {lo} through {hi} and has not been refunded yet, "
       "following our refund policy (Stores › Policies).", "/admin", 15, 7,
       "lookup; refund policy + approved returns list (all pages, scripted); the orders' pages (status, memos, group; "
       "scripted); one new-memo page + memo replay per order (scripted loop); done", {"shop POST /admin/orders/{id}/creditmemo"},
       "15-30 credit memos (one per complete order): returned lines, shipping for damaged / not-as-described, a per-seed "
       "restocking fee for changed-my-mind / wrong-size (waived for Wholesale); approved returns on non-complete orders "
       "and already refunded ones in the window stay")
def _(d, r, feasible):
    starts = [f"2026-{m:02d}-01" for m in range(5, 12)]
    combos = []
    for i, lo in enumerate(starts):
        for span in (1, 2, 3):
            m = int(lo[5:7]) + span - 1
            if m > 11:
                continue
            hi = _month_end(m)
            plan = _refund_plan(d, lo, hi)
            if not plan:
                continue
            memos, traps = plan
            if 8 <= len(memos) <= 40:
                strict = 15 <= len(memos) <= 30 and bool(traps["not_complete"] or traps["refunded"]) and \
                    any(x["shipping"] or x["adjustment"][0] for x in memos)
                combos.append((strict, (lo, hi, memos, traps)))
    lo, hi, memos, traps = _pick(r, combos, "shop.v3.refund_returns")
    adds = []
    for x in memos:
        adj = x["adjustment"][0] if len(x["adjustment"]) == 1 else {"$any": x["adjustment"]}
        adds.append(A("creditmemos", {"order_id": x["order_id"], "shipping": x["shipping"], "adjustment": adj}))
        adds += [A("creditmemo_items", {"memo_id": "@new:creditmemos", "product_id": p, "qty": q}) for p, q in x["lines"]]
    trap = (traps["refunded"] or traps["not_complete"] or [memos[0]["order_id"]])[0]
    return {"lo": lo, "hi": hi, "memos": memos, "traps": traps,
            "_g": G(adds=adds, side_add=[], distractor=[None, "creditmemos", 999999, {"order_id": trap, "shipping": 0.0, "adjustment": 0.0}])}


def _refund_oracle(p):
    steps = [("goto", "/admin/policies/refunds"), ("goto", "/admin/returns?status=approved")]
    for x in p["memos"]:
        steps.append(("goto", f"/admin/orders/{x['order_id']}/creditmemo/new"))
        steps += [("fill", f"input[name=qty_{pid}]", str(q)) for pid, q in x["lines"]]
        if x["shipping"]:
            steps.append(("tap", "#refund-shipping"))
        steps += [("fill", "#adjustment", _money(x["adjustment"][0])), ("click", button("Refund Offline")), SUBMIT_OK]
    return steps


_reg("shop.v3.refund_returns", _refund_oracle)


# --------------------------------------------------------------------- 2. fulfilment queue (stock runs out)
def _ship_plan(d, lo):
    orders, cust, prod = _maps(d)
    items = _items(d)
    sig = _rules(d)["shipping"]["sig"]
    cands = [o for o in d["orders"] if o["status"] == "processing" and lo <= o["created"] <= TODAY]

    def run(order, deplete=True):
        stock = {pid: p["stock"] for pid, p in prod.items()}
        out = []
        for o in order:
            if all(it["qty"] <= stock[it["product_id"]] for it in items[o["id"]]):
                out.append(o["id"])
                if deplete:
                    for it in items[o["id"]]:
                        stock[it["product_id"]] -= it["qty"]
        return out, stock
    prio = sorted(cands, key=lambda o: (cust[o["customer_id"]]["grp"] != "Wholesale", o["created"], o["id"]))
    shipped, stock = run(prio)
    naive_date = run(sorted(cands, key=lambda o: (o["created"], o["id"])))[0]
    naive_stock = run(prio, deplete=False)[0]
    pend = [o["id"] for o in d["orders"] if o["status"] == "pending" and lo <= o["created"] <= TODAY]
    return {"cands": [o["id"] for o in prio], "shipped": shipped, "stock": stock, "naive_date": naive_date, "naive_stock": naive_stock,
            "pending": pend, "carrier": {o["id"]: "FedEx" if o["total"] >= sig else "UPS" for o in cands}}


@_shop("shop.v3.ship_fifo", "mutate", "train",
       "Work through the fulfilment queue: ship the processing orders placed on or after {lo}, following our fulfilment "
       "priority policy (Stores › Policies). Leave orders in other statuses alone.", "/admin", 15, 7,
       "lookup; fulfilment policy + processing orders list (all pages); the orders' customers (group) and lines (scripted); "
       "stock simulated in priority order; one ship page + ship replay per order, in priority order (scripted loop); done",
       {"shop POST /admin/orders/{id}/ship"},
       "25-50 processing orders, 15-35 shipped: Wholesale first then by date, an order only in full, stock decremented as "
       "orders ship (5+ skipped); per-seed signature threshold picks FedEx or UPS")
def _(d, r, feasible):
    combos = []
    for k in range(0, 180, 4):
        lo = _plus("2026-06-01", k)
        x = _ship_plan(d, lo)
        if 10 <= len(x["cands"]) <= 70 and 6 <= len(x["shipped"]) <= 45 and len(x["cands"]) > len(x["shipped"]):
            trap_s, trap_d = set(x["naive_stock"]) != set(x["shipped"]), set(x["naive_date"]) != set(x["shipped"])
            ok = 25 <= len(x["cands"]) <= 50 and 15 <= len(x["shipped"]) <= 35 and len(x["cands"]) - len(x["shipped"]) >= 5
            combos.append((2 * (ok and trap_s and trap_d) + (ok and (trap_s or trap_d)), (lo, x)))
    lo, x = _pick(r, combos, "shop.v3.ship_fifo")
    _, _, prod = _maps(d)
    items = _items(d)
    touched = sorted({it["product_id"] for oid in x["shipped"] for it in items[oid]})
    want = [W("orders", oid, {"status": "complete"}) for oid in x["shipped"]]
    want += [W("products", pid, {"stock": x["stock"][pid]}) for pid in touched]
    skipped = [oid for oid in x["cands"] if oid not in x["shipped"]]
    return {"lo": lo, "order_ids": x["shipped"], "carriers": [x["carrier"][oid] for oid in x["shipped"]], "skipped": skipped,
            "naive_date": x["naive_date"], "naive_stock": x["naive_stock"],
            "_g": G(want=want, adds=[A("shipments", {"order_id": oid, "carrier": x["carrier"][oid]}) for oid in x["shipped"]],
                    distractor=[None, "orders", skipped[0], {"status": "complete"}])}


def _ship_oracle(p):
    steps = [("goto", "/admin/policies/shipping"), ("goto", "/admin/orders?status=processing")]
    for oid, carrier in zip(p["order_ids"], p["carriers"]):
        steps += [("goto", f"/admin/orders/{oid}/ship"), ("select", "#carrier", carrier), ("click", button("Submit Shipment")), SUBMIT_OK]
    return steps


_reg("shop.v3.ship_fifo", _ship_oracle)


# ---------------------------------------------------------------------------------- 3. fraud screening
def _fraud(d, lo, hi):
    orders, cust, _ = _maps(d)
    x = _rules(d)["fraud"]
    out, traps = [], {"wholesale": [], "under": [], "close": False}
    for o in d["orders"]:
        if o["status"] != "pending" or not lo <= o["created"] <= hi:
            continue
        c = cust[o["customer_id"]]
        elsewhere = o["ship_city"] != c["city"]
        mism = elsewhere and o["total"] > x["mm_total"] and c["grp"] != "Wholesale"
        new = _days(o["created"], c["created"]) < x["new_days"] and o["total"] > x["new_total"]
        if abs(o["total"] - x["mm_total"]) < 1 or abs(o["total"] - x["new_total"]) < 1:
            traps["close"] = True
        if any(o["total"] <= t < o["total"] + o["shipping"] for t in (x["mm_total"], x["new_total"])):
            traps["close"] = True  # the verdict would flip if shipping counted toward the grand total: never sampled
        if elsewhere and o["total"] > x["mm_total"] and c["grp"] == "Wholesale" and not new:
            traps["wholesale"].append(o["id"])
        if elsewhere and o["total"] <= x["mm_total"] and not new:
            traps["under"].append(o["id"])
        reason = "Address mismatch" if mism else "New account" if new else None
        out.append((o["id"], reason))
    return out, traps


@_shop("shop.v3.fraud_hold", "mutate", "train",
       "Screen the pending orders placed from {lo} through {hi} with our fraud screening rules (Stores › Policies) and put "
       "every order that matches a rule on hold with that rule's reason.", "/admin", 15, 7,
       "lookup; fraud rules + pending orders list (all pages); the orders' pages (ship city) and their customers' pages (city, "
       "group, customer since), scripted; one hold replay per order (scripted loop); done", {"shop POST /admin/orders/{id}/hold"},
       "40-100 pending orders, 12-30 held with the first matching reason (address mismatch over a per-seed total, Wholesale "
       "exempt; new account under per-seed days and total); exempt and below-threshold mismatches stay")
def _(d, r, feasible):
    combos = []
    for k in range(0, 300, 6):
        lo = _plus("2026-02-01", k)
        for span in (30, 45, 60, 75):
            hi = min(_plus(lo, span), TODAY)
            out, traps = _fraud(d, lo, hi)
            holds = [x for x in out if x[1]]
            if 6 <= len(holds) <= 45 and not traps["close"]:
                ok = 40 <= len(out) <= 100 and 12 <= len(holds) <= 30 and bool(traps["wholesale"] or traps["under"])
                new = any(x[1] == "New account" for x in holds)
                combos.append((ok + (ok and new) + (ok and new and bool(traps["wholesale"])), (lo, hi, holds, traps)))
    lo, hi, holds, traps = _pick(r, combos, "shop.v3.fraud_hold")
    dis = (traps["wholesale"] or traps["under"] or [next(o["id"] for o in d["orders"] if o["status"] == "pending" and
                                                          o["id"] not in {h[0] for h in holds})])[0]
    return {"lo": lo, "hi": hi, "holds": holds, "traps": traps,
            "_g": G(want=[W("orders", oid, {"status": "holded"}) for oid, _ in holds],
                    adds=[A("order_comments", {"order_id": oid, "body": f"On hold: {why}"}) for oid, why in holds],
                    distractor=[None, "orders", dis, {"status": "holded"}])}


_reg("shop.v3.fraud_hold", lambda p: [("goto", "/admin/policies/fraud"), ("goto", "/admin/orders?status=pending")] + [
    st for oid, why in p["holds"] for st in (("goto", f"/admin/orders/{oid}"), ("select", "#hold-reason", why),
                                              ("click", button("Hold")), SUBMIT_OK)])


# ------------------------------------------------------------------------------------ 4. stock count
def _count_plan(d, cid):
    _, _, prod = _maps(d)
    by_sku = {p["sku"]: p for p in d["products"]}
    tol = _rules(d)["counts"]["tol"]
    lines = [x for x in d["stock_count_lines"] if x["count_id"] == cid]
    per = {}
    for x in lines:
        per.setdefault(x["sku"], []).append(x)
    adjust, recount, skip = [], [], {"flagged": 0, "disabled": 0, "match": 0, "multi": 0}
    for sku, xs in per.items():
        p = by_sku[sku]
        skip["multi"] += len(xs) > 1
        if any(x["flag"] for x in xs):
            skip["flagged"] += 1
            continue
        if not p["enabled"]:
            skip["disabled"] += 1
            continue
        total = sum(x["counted"] for x in xs)
        diff = total - p["stock"]
        if diff == 0:
            skip["match"] += 1
        elif abs(diff) > tol:
            recount += [x["id"] for x in xs]
        else:
            adjust.append((p["id"], diff, total))
    pos = {x["id"]: i for i, x in enumerate(sorted(lines, key=lambda x: x["id"]))}
    return adjust, sorted(recount), skip, {lid: pos[lid] // 20 + 1 for lid in recount}


@_shop("shop.v3.stock_count", "mutate", "test",
       "Post stock count {code} following our inventory count procedure (Stores › Policies).", "/admin", 15, 7,
       "lookup; count procedure + the batch's line pages (scripted); product quantities and status (products grid pages, "
       "scripted); one stock adjustment replay per SKU and one recount replay per line (scripted loops); done",
       {"shop POST /admin/products/{id}/adjust-stock", "shop POST /admin/stock-counts/{id}/lines/{id}/recount"},
       "130-175 SKUs (150-210 lines) over 8-11 pages: ~50-80 stock adjustments (bins summed per SKU), recount flags past a per-seed tolerance, "
       "flagged, disabled and matching SKUs skipped")
def _(d, r, feasible):
    size = Counter(x["count_id"] for x in d["stock_count_lines"])
    open_ = [b for b in d["stock_counts"] if b["status"] == "open"]
    b = r.choice([b for b in open_ if size[b["id"]] >= 120] or open_)  # the scale-up batches
    adjust, recount, skip, pages = _count_plan(d, b["id"])
    reason = f"Cycle count {b['code']}"
    by_line = {x["id"]: x for x in d["stock_count_lines"]}
    by_sku = {p["sku"]: p for p in d["products"]}
    dis_p = by_sku[by_line[recount[0]]["sku"]] if recount else None
    return {"code": b["code"], "count_id": b["id"], "adjust": adjust, "recount": [[lid, pages[lid]] for lid in recount], "reason": reason,
            "skip": skip,
            "_g": G(want=[W("products", pid, {"stock": total}) for pid, _, total in adjust]
                    + [W("stock_count_lines", lid, {"flag": "recount"}) for lid in recount],  # the distractor: a recount SKU adjusted
                    adds=[A("stock_adjustments", {"product_id": pid, "delta": diff, "reason": reason}) for pid, diff, _ in adjust],
                    distractor=[None, "products", dis_p["id"], {"stock": dis_p["stock"] + 1}] if dis_p else None)}


def _count_oracle(p):
    steps = [("goto", "/admin/policies/counts"), ("goto", f"/admin/stock-counts/{p['count_id']}")]
    for pid, diff, _ in p["adjust"]:
        steps += [("goto", f"/admin/products/{pid}/pricing"), ("fill", "#adjust-form input[name=delta]", str(diff)),
                  ("fill", "#adjust-form input[name=reason]", p["reason"]), ("click", button("Post adjustment")), SUBMIT_OK]
    for lid, page in p["recount"]:
        steps += [("goto", f"/admin/stock-counts/{p['count_id']}?page={page}"), ("click", f"#line-{lid} button"), SUBMIT_OK]
    return steps


_reg("shop.v3.stock_count", _count_oracle)


# ------------------------------------------------------------------------------- 5. clearance markdowns
def _down99(cents: Fraction) -> int:
    """The largest price ending in .99 (in cents) that is <= cents."""
    c = floor(cents / 100) * 100 + 99
    return c if c <= cents else c - 100


def _sold_since(d, since, statuses=("complete", "processing")) -> Counter:
    orders, _, _ = _maps(d)
    out = Counter()
    for it in d["order_items"]:
        o = orders[it["order_id"]]
        if o["status"] in statuses and o["created"] >= since:
            out[it["product_id"]] += it["qty"]
    return out


def _markdowns(d, cats):
    x = _rules(d)["markdowns"]
    sold = _sold_since(d, x["since"])
    out, traps = [], {"cost": [], "active": [], "expired": 0, "sold3": 0}
    for p in d["products"]:
        if p["category"] not in cats or not p["enabled"] or p["stock"] < x["md_stock"]:
            continue
        if p["special_price"] is not None and p["special_to"] >= TODAY:
            traps["active"].append(p["id"])
            continue
        traps["expired"] += p["special_price"] is not None
        n = sold[p["id"]]
        pct = x["md_deep"] if n == 0 else x["md_light"] if n <= 2 else None
        if pct is None:
            traps["sold3"] += 1
            continue
        sp = _down99(Fraction(_cents(p["price"])) * (100 - pct) / 100)
        if sp < _cents(p["cost"]) or sp <= 0:
            traps["cost"].append(p["id"])
            continue
        out.append((p["id"], sp / 100, n))
    return out, traps


CLEAR_TO = ["2026-12-31", "2027-01-15", "2027-01-31", "2027-02-28"]


@_shop("shop.v3.clearance", "mutate", "train",
       "Apply our clearance markdown rules (Stores › Policies) to the {cats} products: give every product that qualifies its "
       "markdown as a special price ending on {to}.", "/admin", 15, 7,
       "lookup; markdown rules + the categories' product grid pages (stock, status; scripted); units sold from the "
       "ordered-products report (date filter, all pages); each candidate's pricing page (cost, special price, version) + one "
       "pricing replay per product (scripted loop); done",
       {"shop POST /admin/products/{id}/pricing"},
       "15-32 special prices over 2-3 categories: per-seed stock floor, deep / light markdown by units sold since a date (complete + processing "
       "orders), rounded down to .99; below-cost and active-special products skipped (expired specials do qualify)")
def _(d, r, feasible):
    cats = sorted({p["category"] for p in d["products"]})
    combos = []
    from itertools import combinations
    for c in [list(x) for n in (2, 3) for x in combinations(cats, n)]:
        out, traps = _markdowns(d, c)
        if 8 <= len(out) <= 40:
            combos.append((15 <= len(out) <= 32 and bool(traps["cost"]) and bool(traps["active"]), (c, out, traps)))
    c, out, traps = _pick(r, combos, "shop.v3.clearance")
    to = r.choice(CLEAR_TO)
    dis = (traps["active"] or traps["cost"] or [next(p["id"] for p in d["products"] if p["category"] in c and
                                                     p["id"] not in {x[0] for x in out})])[0]
    return {"cats": _and(c), "categories": c, "to": to, "targets": out, "traps": traps,
            "_g": G(want=[W("products", pid, {"special_price": sp, "special_to": to}) for pid, sp, _ in out],
                    side=[S("products", pid, ["version"]) for pid, _, _ in out],
                    distractor=[None, "products", dis, {"special_price": 1.99, "special_to": to}])}


_reg("shop.v3.clearance", lambda p: [("goto", "/admin/policies/markdowns"), ("goto", "/admin/reports/ordered")] + [
    st for pid, sp, _ in p["targets"] for st in _pricing_steps(pid, {"special_price": _money(sp), "special_to": p["to"]})])


# ------------------------------------------------------------------------------ 6. review moderation
_URL = re.compile(r"https?://|www\.", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def _moderation(d, lo, hi):
    return [x for x in _decisions(d) if lo <= x[1] <= hi]


_CACHE: dict = {}


def _decisions(d):
    """(review id, created, action, reason) for every pending review (cached per seeded data dict)."""
    hit = _CACHE.get(("decisions", id(d)))
    if hit and hit[0] is d:
        return hit[1]
    items = _items(d)
    names = {}
    for c in d["customers"]:
        names.setdefault(c["name"], []).append(c["id"])
    bought = {}
    for o in d["orders"]:
        if o["status"] == "complete":
            for it in items[o["id"]]:
                bought.setdefault(o["customer_id"], set()).add(it["product_id"])
    out = []
    for x in _ids(d["reviews"]):
        if x["status"] != "pending":
            continue
        if _URL.search(x["body"]):
            dec = ("reject", "Spam")
        elif _EMAIL.search(x["body"]):
            dec = ("reject", "Personal information")
        elif not any(x["product_id"] in bought.get(cid, ()) for cid in names.get(x["author"], [])):
            dec = ("reject", "Unverified purchase")
        else:
            dec = ("approve", "")
        out.append((x["id"], x["created"], *dec))
    _CACHE[("decisions", id(d))] = (d, out)
    return out


@_shop("shop.v3.moderate_reviews", "mutate", "test",
       "Moderate the pending reviews submitted from {lo} through {hi} following our review guidelines (Stores › Policies).",
       "/admin", 15, 7,
       "lookup; guidelines + the moderation queue for the dates (all pages); the authors' customer pages and their complete "
       "orders (products), scripted; one mass-action replay per decision group (fresh page key); done",
       {"shop POST /admin/reviews/mass"},
       "40-75 pending reviews: link -> Spam, email -> Personal information, author without a complete order of the product "
       "-> Unverified purchase (look-alike names, pending/canceled orders), else approve")
def _(d, r, feasible):
    combos = []
    for k in range(0, 90, 3):
        lo = _plus("2026-09-01", k)
        for span in (9, 11, 13, 16):
            hi = min(_plus(lo, span), TODAY)
            out = _moderation(d, lo, hi)
            kinds = Counter(x[3] for x in out)
            if 20 <= len(out) <= 100 and len(kinds) >= 2:
                ok = 40 <= len(out) <= 75 and all(kinds[k_] >= 2 for k_ in ("Spam", "Personal information", "Unverified purchase")) and kinds[""] >= 5
                combos.append((ok, (lo, hi, out)))
    lo, hi, out = _pick(r, combos, "shop.v3.moderate_reviews")
    wrong = next(x for x in out if x[2] == "reject")
    return {"lo": lo, "hi": hi, "decisions": out,
            "_g": G(want=[W("reviews", rid, {"status": "approved" if act == "approve" else "rejected", "moderation_note": why or None})
                          for rid, _, act, why in out],
                    distractor=[None, "reviews", wrong[0], {"status": "approved", "moderation_note": ""}])}


def _moderate_oracle(p):
    steps = [("goto", "/admin/policies/reviews")]
    by_day = {}
    for rid, day, act, why in p["decisions"]:
        by_day.setdefault(day, {}).setdefault((act, why), []).append(rid)
    for day, groups in sorted(by_day.items()):
        steps.append(("goto", "/admin/reviews/moderate?" + urlencode({"date_from": day, "date_to": day})))
        for (act, why), ids in sorted(groups.items()):
            steps += [("tap", f"#review-{i} input[name=ids]") for i in ids]
            steps += [("select", "#mass-action", act), ("select", "#mass-reason", why), ("click", button("Submit")), SUBMIT_OK]
    return steps


_reg("shop.v3.moderate_reviews", _moderate_oracle)


# ---------------------------------------------------------------------------------- 7. VIP review
def _net_spend(d) -> dict[int, float]:
    memos = {}
    for m in d["creditmemos"]:
        memos[m["order_id"]] = memos.get(m["order_id"], 0) + _cents(m["total"])
    out = {}
    for o in d["orders"]:
        if o["status"] == "complete" and o["created"].startswith("2026"):
            out[o["customer_id"]] = out.get(o["customer_id"], 0) + _cents(o["total"]) - memos.get(o["id"], 0)
    return out


def _vip(d, cities):
    vip = _rules(d)["loyalty"]["vip"] * 100
    net = _net_spend(d)
    gross = {}
    for o in d["orders"]:
        if o["status"] == "complete" and o["created"].startswith("2026"):
            gross[o["customer_id"]] = gross.get(o["customer_id"], 0) + _cents(o["total"])
    out, traps = [], {"refund": [], "wholesale": [], "close": False}
    for c in d["customers"]:
        if c["city"] not in cities:
            continue
        n = net.get(c["id"], 0)
        if abs(n - vip) < 100:
            traps["close"] = True
        if c["grp"] in ("Wholesale", "Staff"):
            if n >= vip:
                traps["wholesale"].append(c["id"])
            continue
        if gross.get(c["id"], 0) >= vip > n:
            traps["refund"].append(c["id"])
        if n >= vip and c["grp"] != "VIP":
            out.append((c["id"], "VIP"))
        elif n < vip and c["grp"] == "VIP":
            out.append((c["id"], "General"))
    return out, traps


@_shop("shop.v3.vip_tiers", "mutate", "train",
       "Run this quarter's VIP review for our {cities} customers, following our loyalty program rules (Stores › Policies).",
       "/admin", 15, 7,
       "lookup; loyalty rules + the customer list per city (city, group); the customers' pages (2026 complete orders) and "
       "the orders' pages (credit memos), scripted; one customer edit replay per change (scripted loop); done",
       {"shop POST /admin/customers/{id}/edit"},
       "60-120 customers in 6-10 cities, 12-30 group changes (promote to VIP / demote to General by 2026 net spend = complete "
       "totals minus credit memos vs a per-seed threshold); Wholesale/Staff unchanged; gross-only qualifiers stay")
def _(d, r, feasible):
    from ...sites.base import CITIES
    combos = []
    for _ in range(400):
        cities = sorted(r.sample(CITIES, r.randint(6, 10)))
        out, traps = _vip(d, cities)
        if 6 <= len(out) <= 40 and not traps["close"]:
            ok = 12 <= len(out) <= 30 and any(g == "VIP" for _, g in out) and bool(traps["refund"] or traps["wholesale"])
            combos.append((ok, (cities, out, traps)))
            if sum(c[0] for c in combos) >= 12:
                break
    cities, out, traps = _pick(r, combos, "shop.v3.vip_tiers")
    dis = (traps["refund"] or traps["wholesale"] or [next(c["id"] for c in d["customers"] if c["city"] in cities and c["grp"] == "General"
                                                          and c["id"] not in {x[0] for x in out})])[0]
    return {"cities": _and(cities), "city_list": cities, "changes": out, "traps": traps,
            "_g": G(want=[W("customers", cid, {"grp": g}) for cid, g in out], distractor=[None, "customers", dis, {"grp": "VIP"}])}


_reg("shop.v3.vip_tiers", lambda p: [("goto", "/admin/policies/loyalty"), ("goto", "/admin/customers")] + [
    st for cid, g in p["changes"] for st in (("goto", f"/admin/customers/{cid}/edit"), ("select", "#group", g),
                                              ("click", button("Save Customer")), SUBMIT_OK)])


# -------------------------------------------------------------------------- 8. featured bestsellers
def _units(d, cat, lo, hi) -> Counter:
    orders, _, prod = _maps(d)
    out = Counter()
    for it in d["order_items"]:
        o = orders[it["order_id"]]
        p = prod[it["product_id"]]
        if o["status"] == "complete" and lo <= o["created"] <= hi and p["category"] == cat and p["enabled"]:
            out[it["product_id"]] += it["qty"]
    return out


@_shop("shop.v3.feature_bestsellers", "mutate", "train",
       "Make the Featured flag show exactly our {k} best-selling enabled {cat} products of {window}: by units sold on "
       "complete orders placed in that period (disabled products don't count). Remove the flag from every other {cat} product.", "/admin", 15, 7,
       "lookup; ordered-products report (complete, date filter; all pages, scripted) + the category's product grid pages "
       "(featured, status); one select + update-attributes replay pair per flag value; done",
       {"shop POST /admin/products/mass-select", "shop POST /admin/products/attributes"},
       "top k (12-20, clear cut) of a category by units in a month window featured, other featured products of the category "
       "un-featured (1+); the attributes form needs a selection token from the grid's mass action")
def _(d, r, feasible):
    _, _, prod = _maps(d)
    cats = sorted({p["category"] for p in d["products"]})
    combos = []
    for cat in cats:
        for m1 in range(1, 12):
            for span in (2, 3, 4):
                m2 = m1 + span - 1
                if m2 > 11:
                    continue
                u = _units(d, cat, f"2026-{m1:02d}-01", _month_end(m2))
                rank = sorted(u, key=lambda pid: (-u[pid], pid))
                for k in range(10, 23):
                    if len(rank) <= k or u[rank[k - 1]] <= u[rank[k]] or u[rank[k - 1]] < 1:
                        continue
                    top = set(rank[:k])
                    off = [p["id"] for p in d["products"] if p["category"] == cat and p["featured"] and p["id"] not in top]
                    on = [pid for pid in top if not prod[pid]["featured"]]
                    if on:
                        combos.append((12 <= k <= 20 and len(off) >= 2, (cat, m1, m2, k, sorted(top), off, rank[k])))
    cat, m1, m2, k, top, off, nxt = _pick(r, combos, "shop.v3.feature_bestsellers")
    window = MONTHS[m1 - 1] + (f" through {MONTHS[m2 - 1]}" if m2 > m1 else "") + " 2026"
    return {"k": k, "cat": cat, "window": window, "top": top, "off": off, "on": [pid for pid in top if not prod[pid]["featured"]],
            "next": nxt,
            "_g": G(want=[W("products", pid, {"featured": 1}) for pid in top] + [W("products", pid, {"featured": 0}) for pid in off],
                    distractor=[None, "products", nxt, {"featured": 1}])}


def _feature_oracle(p):
    from ..oracle import q
    steps = [("goto", "/admin/reports/ordered?status=complete")]
    for val, ids in (("1", p["on"]), ("0", p["off"])):
        for pid in ids:
            steps += [("goto", f"/admin/products?{urlencode({'category': p['cat']})}"), ("seek", f"input[name=ids][value={q(pid)}]"),
                      ("tap", f"input[name=ids][value={q(pid)}]"), ("click", "#update-attributes"), ("select", "#featured", val),
                      ("click", button("Save attributes")), SUBMIT_OK]
    return steps


_reg("shop.v3.feature_bestsellers", _feature_oracle)


# ------------------------------------------------------------------------------ 9. win-back coupons
def _winback(d, grp, cut):
    last, any_cancel_after = {}, set()
    for o in d["orders"]:
        if o["status"] == "canceled":
            if o["created"] >= cut:
                any_cancel_after.add(o["customer_id"])
            continue
        last[o["customer_id"]] = max(last.get(o["customer_id"], ""), o["created"])
    has_rule = {x["customer_id"] for x in d["cart_rules"] if x["name"].startswith("Win-back")}
    out, traps = [], {"rule": [], "canceled": [], "none": []}
    for c in d["customers"]:
        if c["grp"] != grp:
            continue
        if c["id"] not in last:
            traps["none"].append(c["id"])
            continue
        if last[c["id"]] >= cut:
            continue
        if c["id"] in has_rule:
            traps["rule"].append(c["id"])
            continue
        if c["id"] in any_cancel_after:
            traps["canceled"].append(c["id"])
        out.append(c)
    return out, traps


@_shop("shop.v3.winback_coupons", "mutate", "test",
       "Set up win-back offers for our {grp} customers whose most recent order (not counting canceled ones) was placed "
       "before {cut}: for each, a cart price rule named \"Win-back <full name>\" with {pct}% off, only for that customer, "
       "1 use per customer, ending {to}, and its coupon code WB<customer ID> (for example WB57). Skip customers who already "
       "have a win-back rule.", "/admin", 15, 7,
       "lookup; cart price rules (existing win-backs) + the customer list (group filter, all pages); the customers' pages "
       "(latest order, status), scripted; one rule replay then one coupon replay per customer (the coupon needs the new "
       "rule's id; scripted loop); done",
       {"shop POST /admin/cart-rules", "shop POST /admin/cart-rules/{id}/coupons"},
       "15-30 rules + coupons: last non-canceled order before a cut date; customers with a win-back rule, without orders, or "
       "with only a newer canceled order are traps")
def _(d, r, feasible):
    combos = []
    for grp in ("Retailer", "Wholesale"):
        for m in range(3, 11):
            cut = f"2026-{m:02d}-01"
            out, traps = _winback(d, grp, cut)
            if 8 <= len(out) <= 40:
                combos.append((15 <= len(out) <= 30 and bool(traps["rule"] or traps["canceled"]), (grp, cut, out, traps)))
    grp, cut, out, traps = _pick(r, combos, "shop.v3.winback_coupons")
    pct, to = r.choice([10, 15, 20, 25]), r.choice(["2027-01-31", "2027-02-28", "2027-03-31"])
    adds = []
    for c in out:
        adds += [A("cart_rules", {"name": f"Win-back {c['name']}", "discount": pct, "customer_id": c["id"], "uses_per_customer": 1,
                                  "to_date": to}),
                 A("coupons", {"code": f"WB{c['id']}", "discount": pct, "rule_id": "@new:cart_rules", "active": 1})]
    dis = (traps["rule"] or traps["canceled"] or traps["none"] or [next(c["id"] for c in d["customers"] if c["grp"] == grp and
                                                                       c["id"] not in {x["id"] for x in out})])[0]
    return {"grp": grp, "cut": cut, "pct": pct, "to": to, "customers": [[c["id"], c["name"], c["email"]] for c in out], "traps": traps,
            "_g": G(adds=adds, distractor=[None, "cart_rules", 999999, {"name": "Win-back", "discount": pct, "customer_id": dis,
                                                                     "uses_per_customer": 1, "to_date": to}])}


def _winback_oracle(p):
    steps = [("goto", "/admin/cart-rules")]
    for cid, name, email in p["customers"]:
        steps += [("goto", "/admin/cart-rules/new"), ("fill", "input[name=name]", f"Win-back {name}"),
                  ("fill", "input[name=discount]", str(p["pct"])), ("fill", "input[name=customer_email]", email),
                  ("fill", "input[name=uses_per_customer]", "1"), ("fill", "input[name=to_date]", p["to"]),
                  ("click", button("Save Rule")), SUBMIT_OK, ("fill", "input[name=code]", f"WB{cid}"), ("click", button("Generate")), SUBMIT_OK]
    return steps


_reg("shop.v3.winback_coupons", _winback_oracle)


# ----------------------------------------------------------------------------------- 10. net revenue
def _net_revenue(d, cat, lo, hi):
    orders, cust, prod = _maps(d)
    memo = _memo_items(d)
    by_order = _items(d)
    total, staff, refunds, gross, ship = 0, 0, 0, 0, 0
    for o in d["orders"]:
        if o["status"] != "complete" or not lo <= o["created"] <= hi:
            continue
        lines = [it for it in by_order[o["id"]] if prod[it["product_id"]]["category"] == cat]
        amt = sum(it["qty"] * _cents(it["price"]) for it in lines)
        if cust[o["customer_id"]]["grp"] == "Staff":
            staff += bool(lines)
            continue
        ref = sum(x["qty"] * _cents(x["price"]) for x in memo.get(o["id"], []) if prod[x["product_id"]]["category"] == cat)
        refunds += ref
        gross += amt
        ship += _cents(o["shipping"]) if lines else 0
        total += amt - ref
    return total, {"staff": staff, "refunds": refunds, "gross": gross, "ship": ship}


@_shop("shop.v3.net_revenue", "retrieve", "train",
       "What was our net revenue from {cat} products for orders placed from {lo_name} through {hi_name} 2026, computed with "
       "our revenue reporting rules (Stores › Policies)? Reply with just the net amount, e.g. \"$1,234.56\".", "/admin", 12, 6,
       "lookup; reporting rules + ordered-products report (complete, date filter; all pages, scripted); product categories "
       "(products grid pages); every complete order's page in the window (credit memos), scripted; answer; done", set(),
       "a money total: complete orders (45-140) in a 1-3 month window, category lines only, minus their memo lines of the category, "
       "without Staff test orders (1+) and without shipping", answer_type="number")
def _(d, r, feasible):
    cats = sorted({p["category"] for p in d["products"]})
    combos = []
    for cat in cats:
        for m1 in range(1, 12):
            for span in (1, 2, 3):
                m2 = m1 + span - 1
                if m2 > 11:
                    continue
                val, x = _net_revenue(d, cat, f"2026-{m1:02d}-01", _month_end(m2))
                if val > 0 and (x["staff"] or x["refunds"]):
                    combos.append((bool(x["staff"] and x["refunds"]) + (span >= 2), (cat, m1, m2, val, x)))
    cat, m1, m2, val, x = _pick(r, combos, "shop.v3.net_revenue")
    return {"cat": cat, "lo_name": MONTHS[m1 - 1], "hi_name": MONTHS[m2 - 1], "lo": f"2026-{m1:02d}-01", "hi": _month_end(m2),
            "answer_cents": val, "parts": x,
            "_g": G(answer=val / 100, answer_type="number")}


_reg("shop.v3.net_revenue", lambda p: [("goto", "/admin/policies/reporting"), ("goto", "/admin/reports/ordered?status=complete"),
                                        ("answer", _money(p["answer_cents"] / 100))])


# ----------------------------------------------------------------------------- 11. storefront returns
STARS = {1: "1 star", 2: "1 or 2 stars", 3: "3 stars or fewer", 4: "4 stars or fewer"}
MY_REASONS = ["Not as described", "Damaged on arrival", "Changed my mind"]


def _my_returns(d, maxr):
    orders, _, prod = _maps(d)
    items = _items(d)
    me = d["users"][0]["customer_id"]
    since = _rules(d)["returns"]["since"]
    mine = {}
    for o in d["orders"]:
        if o["customer_id"] == me:
            for it in items[o["id"]]:
                mine.setdefault(it["product_id"], []).append((o, it))
    asked = {(x["order_id"], x["product_id"]) for x in d["returns"]}
    out, traps = [], Counter()
    for x in d["reviews"]:
        if x["user_id"] != 1 or x["rating"] > maxr:
            continue
        hits = mine.get(x["product_id"], [])
        if len(hits) != 1:
            traps["not_bought" if not hits else "ambiguous"] += 1
            continue
        o, it = hits[0]
        if o["status"] != "complete":
            traps["not_complete"] += 1
        elif o["created"] < since:
            traps["window"] += 1
        elif prod[x["product_id"]]["final_sale"]:
            traps["final_sale"] += 1
        elif (o["id"], x["product_id"]) in asked:
            traps["asked"] += 1
        else:
            out.append((o["id"], x["product_id"], it["qty"]))
    return sorted(out), traps


@_shop("shop.v3.storefront_returns", "mutate", "test",
       "Request a return of every item I bought and rated {stars} in my reviews, for the full quantity and with the reason "
       "\"{reason}\", wherever the store's returns policy allows it.", "/", 10, 5,
       "lookup; My reviews + returns policy + My orders; the orders' pages (items, final sale, status, existing requests); "
       "one return-form page + return replay per order; done", {"shop POST /account/orders/{id}/return"},
       "2-7 return requests from my low-rated reviews: complete orders inside a per-seed window only; final-sale, "
       "out-of-window, not-delivered, already requested and never-bought items stay")
def _(d, r, feasible):
    combos = []
    for maxr in (1, 2, 3, 4):
        out, traps = _my_returns(d, maxr)
        if 1 <= len(out) <= 8:
            combos.append(((2 <= len(out) <= 7 and sum(traps.values()) >= 1) * (2 if maxr < 4 else 1), (maxr, out, traps)))
    maxr, out, traps = _pick(r, combos, "shop.v3.storefront_returns")
    reason = r.choice(MY_REASONS)
    return {"stars": STARS[maxr], "max_rating": maxr, "reason": reason, "targets": out, "traps": dict(traps),
            "_g": G(adds=[A("returns", {"order_id": o, "product_id": p, "qty": q, "reason": reason, "status": "pending"}) for o, p, q in out],
                    distractor=[None, "returns", 999999, {"order_id": out[0][0], "product_id": 999999, "qty": 1, "reason": reason,
                                                          "status": "pending"}])}


def _my_returns_oracle(p):
    steps = [("goto", "/account/reviews"), ("goto", "/pages/returns"), ("goto", "/account")]
    by = {}
    for o, pid, _ in p["targets"]:
        by.setdefault(o, []).append(pid)
    for o, pids in sorted(by.items()):
        steps.append(("goto", f"/account/orders/{o}/return"))
        for pid in pids:
            steps += [("tap", f"#item-{pid}"), ("select", f"select[name=reason_{pid}]", p["reason"])]
        steps += [("click", button("Submit return request")), SUBMIT_OK]
    return steps


_reg("shop.v3.storefront_returns", _my_returns_oracle)


# ------------------------------------------------------------------------------ 12. supplier costs
def _up99(cents: Fraction) -> int:
    """The smallest price ending in .99 (in cents) that is >= cents."""
    c = floor(cents / 100) * 100 + 99
    return c if c >= cents else c + 100


def _costs(d, lid, cats=None):
    by_sku = {p["sku"]: p for p in d["products"]}
    m = _rules(d)["margins"]["margin"]
    out, traps = [], Counter()
    for x in d["price_list_lines"]:
        if x["list_id"] != lid:
            continue
        p = by_sku[x["sku"]]
        if cats and p["category"] not in cats:
            continue
        if x["effective"] > TODAY:
            traps["future"] += 1
            continue
        if _cents(x["cost"]) == _cents(p["cost"]):
            traps["same"] += 1
            continue
        price = _cents(p["price"])
        floor_ = Fraction(_cents(x["cost"]) * 100, 100 - m)
        if abs(price - floor_) < 1:
            traps["close"] += 1
        new_price = price
        if price < floor_:
            if p["price_locked"]:
                traps["locked"] += 1
            else:
                new_price = _up99(floor_)
                traps["raise"] += 1
        out.append((p["id"], x["cost"], new_price / 100, new_price != price))
    return out, traps


@_shop("shop.v3.supplier_costs", "mutate", "train",
       "Apply supplier price list {code}{scope} following our margin policy (Stores › Policies).", "/admin", 15, 7,
       "lookup; margin policy + the list's line pages (scripted); the products' pricing pages (cost, price, lock, version) + "
       "one pricing replay per product (scripted loop); done", {"shop POST /admin/products/{id}/pricing"},
       "30-70 products of a 110-150 line list: cost updates for lines effective by today (future lines wait), price raised to the lowest .99 keeping "
       "a per-seed margin unless price-locked; same-cost lines need nothing")
def _(d, r, feasible):
    cats = sorted({p["category"] for p in d["products"]})
    combos = []
    from itertools import combinations
    size = Counter(x["list_id"] for x in d["price_list_lines"])
    by_sku = {p["sku"]: p for p in d["products"]}
    for pl in d["price_lists"]:
        if size[pl["id"]] < 80:  # the scale-up lists only
            continue
        for scope in [None] + [list(x) for n in (2, 3) for x in combinations(cats, n)]:
            out, traps = _costs(d, pl["id"], scope)
            if 15 <= len(out) and not traps["close"] and any(x["list_id"] == pl["id"] and x["effective"] > TODAY and _cents(x["cost"]) != _cents(by_sku[x["sku"]]["cost"])
                                                     for x in d["price_list_lines"]):
                combos.append((30 <= len(out) <= 70 and bool(traps["raise"] and traps["future"] and traps["locked"]), (pl, scope, out, traps)))
    pl, scope, out, traps = _pick(r, combos, "shop.v3.supplier_costs")
    by_id = {p["id"]: p for p in d["products"]}
    by_sku = {p["sku"]: p for p in d["products"]}
    futs = [x for x in d["price_list_lines"] if x["list_id"] == pl["id"] and x["effective"] > TODAY]
    fut = next((x for x in futs if _cents(x["cost"]) != _cents(by_sku[x["sku"]]["cost"])), futs[0])  # a line that changes the cost
    fp = by_sku[fut["sku"]]
    return {"code": pl["code"], "list_id": pl["id"], "scope": f" (only its {_and(scope)} products)" if scope else "", "categories": scope,
            "targets": out, "traps": dict(traps),
            "_g": G(want=[W("products", pid, {"cost": cost, "price": price}) for pid, cost, price, _ in out],
                    side=[S("products", pid, ["version"]) for pid, *_ in out],
                    distractor=[None, "products", fp["id"], {"cost": fut["cost"]}])}


_reg("shop.v3.supplier_costs", lambda p: [("goto", "/admin/policies/margins"), ("goto", f"/admin/price-lists/{p['list_id']}")] + [
    st for pid, cost, price, raised in p["targets"]
    for st in _pricing_steps(pid, {"cost": _money(cost), **({"price": _money(price)} if raised else {})})])


# ------------------------------------------------------------------------------ 13. duplicate accounts
def _dups(d, since):
    groups = {}
    for c in d["customers"]:
        groups.setdefault(c["email"].lower(), []).append(c)
    out, traps = [], {"lookalike": [], "older": []}
    names = Counter(c["name"] for c in d["customers"])
    for email, cs in groups.items():
        if len(cs) < 2:
            continue
        cs = sorted(cs, key=lambda c: (c["created"], c["id"]))
        keep = cs[0]
        for c in cs[1:]:
            if c["created"] >= since:
                out.append((c["id"], keep["id"]))
            else:
                traps["older"].append(c["id"])
    for c in d["customers"]:
        if names[c["name"]] > 1 and len(groups[c["email"].lower()]) == 1:
            traps["lookalike"].append(c["id"])
    return out, traps


@_shop("shop.v3.customer_merge", "mutate", "train",
       "Since {since} customers have been creating duplicate accounts. Merge every duplicate account created on or after "
       "{since} (same email address as another account, ignoring capitalization) into the oldest account with that email.",
       "/admin", 15, 7,
       "lookup; the customer list (all pages, scripted: emails) + the candidates' pages (customer since); one "
       "merge-confirmation page + merge replay per duplicate (scripted loop); done", {"shop POST /admin/customers/{id}/merge"},
       "15-30 merges (orders move, duplicate deleted) into the oldest account; same-name accounts with another email and "
       "duplicates created before the date stay")
def _(d, r, feasible):
    combos = []
    for k in range(0, 330, 10):
        since = _plus("2025-12-01", k)
        out, traps = _dups(d, since)
        if 6 <= len(out) <= 40 and tuple(out) not in {tuple(c[1][1]) for c in combos}:
            combos.append((15 <= len(out) <= 30 and bool(traps["lookalike"]) and len(traps["older"]) >= 3, (since, out, traps)))
    since, out, traps = _pick(r, combos, "shop.v3.customer_merge")
    want = []
    for dup, keep in out:
        want.append(W("customers", dup, None))
        want += [W("orders", o["id"], {"customer_id": keep}) for o in d["orders"] if o["customer_id"] == dup]
    return {"since": since, "merges": out, "traps": traps,
            "_g": G(want=want, distractor=[None, "customers", (traps["lookalike"] or traps["older"] or [out[0][1]])[0], None])}


_reg("shop.v3.customer_merge", lambda p: [("goto", "/admin/customers")] + [
    st for dup, keep in p["merges"] for st in (("goto", f"/admin/customers/{dup}/merge?into={keep}"), ("click", button("Confirm merge")),
                                                SUBMIT_OK)])


# ---------------------------------------------------------------------------------- 14. carrier manifest
def _manifest(d, mid, day=None):
    orders, cust, _ = _maps(d)
    by = {(cust[o["customer_id"]]["email"], o["created"]): o for o in d["orders"]}
    have = {(s["order_id"], s["tracking"]) for s in d["shipments"]}
    carrier = next(m["carrier"] for m in d["manifests"] if m["id"] == mid)
    out, traps = [], Counter()
    for x in d["manifest_lines"]:
        if x["manifest_id"] != mid or (day and x["shipped_on"] != day):
            continue
        o = by[(x["email"], x["order_date"])]
        if o["status"] == "canceled":
            traps["canceled"] += 1
        elif (o["id"], x["tracking"]) in have:
            traps["entered"] += 1
        else:
            out.append((o["id"], x["tracking"]))
    return carrier, out, traps


@_shop("shop.v3.manifest_tracking", "mutate", "train",
       "Enter the tracking numbers from carrier manifest {code}{scope} on the orders they belong to (each package line "
       "gives the customer's email and the order date). Skip canceled orders and tracking numbers that are already on the "
       "order.", "/admin", 12, 5,
       "lookup; the manifest; customer search by email (look-alike accounts) + their pages (order dates, status); the "
       "orders' shipments; one tracking replay per package; done", {"shop POST /admin/orders/{id}/shipments"},
       "4-13 tracking numbers matched by email + order date (case-variant duplicate accounts); canceled orders and "
       "numbers already entered skipped")
def _(d, r, feasible):
    combos = []
    for m in d["manifests"]:
        days = sorted({x["shipped_on"] for x in d["manifest_lines"] if x["manifest_id"] == m["id"]})
        for day in [None] + days:
            carrier, out, traps = _manifest(d, m["id"], day)
            if 2 <= len(out) <= 13:
                combos.append(((4 if day is None else 3) <= len(out) and bool(traps["canceled"] or traps["entered"]),
                               (m, day, carrier, out, traps)))
    m, day, carrier, out, traps = _pick(r, combos, "shop.v3.manifest_tracking")
    other = next(o for o in d["orders"] if o["status"] == "canceled")
    return {"code": m["code"], "manifest_id": m["id"], "scope": f" (only the packages shipped on {day})" if day else "", "day": day,
            "carrier": carrier, "targets": out, "traps": dict(traps),
            "_g": G(adds=[A("shipments", {"order_id": o, "carrier": carrier, "tracking": t}) for o, t in out],
                    distractor=[None, "shipments", 999999, {"order_id": other["id"], "carrier": carrier, "tracking": "X1"}])}


_reg("shop.v3.manifest_tracking", lambda p: [("goto", f"/admin/manifests/{p['manifest_id']}")] + [
    st for oid, trk in p["targets"] for st in (("goto", f"/admin/orders/{oid}"), ("select", "#tracking-form select[name=carrier]", p["carrier"]),
                                                ("fill", "#tracking-form input[name=tracking]", trk), ("click", button("Add tracking number")),
                                                SUBMIT_OK)])


# ============================================================================================= grading
grade_v3 = grade_v2  # grade.grade() routes version >= 2 to grade_v2, which diffs against the task version's template DB
