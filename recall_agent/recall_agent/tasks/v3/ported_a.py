"""DéjàWeb v3: templates adapted from ideas in existing web-agent benchmarks (see ops/audit/tasks/LOOP_BRIEF.md). No site code here: uses existing v2+v3 site data and routes.

Source task types (WebArena shopping-admin / GitLab / Reddit): bulk order cancellation under a stock-allocation policy, bulk
product disabling by a multi-condition sales query, issue assignment with load balancing, stale-issue sweeps, thread
locking with exceptions. Each one is rebuilt on our sites with the data and routes they already have (v2 + v3).

Dec 6 scale-up (ops/audit/tasks/v3-scale-ported_a.md): every template has about 3x the items (two categories, three repos,
a whole repo's backlog, a lower spend bar or a later cut on the 3x site data), so working them one by one through the UI
no longer fits; the agent must find the request behind one item and loop it. Each instance records `_b`, the browser-only
turn count (one turn per list/report page, detail pages read 5 per turn, one turn per write, plus lookup and done);
B_MAX holds its maximum over the audited seeds and budget_turns = 2 x B_MAX (tests check both).
"""
from __future__ import annotations

from collections import Counter
from datetime import date
from itertools import combinations

from ..oracle import SUBMIT_OK, button
from ..v2 import ENDPOINTS, IDEAL_TURNS, V3, A, G, S, W, _reg, _v2, grade_v2

PA: list[str] = []  # template ids, registration order
B_MAX: dict[str, int] = {}  # template id -> largest browser-only turn count `_b` over the audited seeds (tests check)
grade_v3 = grade_v2  # grade.grade() routes version >= 2 to grade_v2


def _pa(id, kind, split, intent, start, b_max, ideal, plan, endpoints, targets, answer_type=""):
    budget = 2 * b_max
    B_MAX[id] = b_max

    def deco(fn):
        _v2(id, kind, split, "DéjàWeb v3 ported (WebArena task type, own wording)", intent, start, budget,
            answer_type=answer_type, targets=targets, version=3)(fn)
        V3[id].update(ideal_turns=ideal, plan=plan, tier="v3")
        IDEAL_TURNS[id] = (ideal, plan)
        ENDPOINTS[id] = set(endpoints)
        PA.append(id)
        return fn
    return deco


def _pick(r, combos, tid):
    """A random candidate of the best quality tier: combos = [(quality, candidate)]."""
    if not combos:
        raise RuntimeError(f"{tid}: no instance on this seed")
    best = max(q for q, _ in combos)
    return r.choice([c for q, c in combos if q == best])


def _long(d: str) -> str:
    x = date.fromisoformat(d)
    return f"{x.strftime('%B')} {x.day}, {x.year}"


def _pages(n: int, per: int) -> int:
    return max(1, -(-n // per))


def _and(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" and {xs[-1]}"


# ============================================================================ shop 1. backorder cancellation (allocation)
def backorder_plan(d, cats):
    """Pending orders to cancel under the allocation policy for the lines of categories `cats`, plus trap info."""
    cats = set(cats)
    prod = {p["id"]: p for p in d["products"]}
    lines: dict[int, Counter] = {}
    for it in d["order_items"]:
        if prod[it["product_id"]]["category"] in cats:
            lines.setdefault(it["order_id"], Counter())[it["product_id"]] += it["qty"]
    orders = [o for o in d["orders"] if o["id"] in lines]
    left = {pid: p["stock"] for pid, p in prod.items() if p["category"] in cats}
    for o in orders:
        if o["status"] == "processing":
            for pid, q in lines[o["id"]].items():
                left[pid] -= q
    pend = sorted((o for o in orders if o["status"] == "pending"), key=lambda o: (o["created"], o["id"]))
    total = Counter()
    for o in pend:
        total.update(lines[o["id"]])
    cancel, kept, why = [], [], {}
    for o in pend:
        ls = lines[o["id"]]
        if any(not prod[pid]["enabled"] for pid in ls):
            cancel.append(o["id"])
            why[o["id"]] = "disabled"
        elif all(q <= left[pid] for pid, q in ls.items()):
            kept.append(o["id"])
            for pid, q in ls.items():
                left[pid] -= q
        else:
            cancel.append(o["id"])
            why[o["id"]] = "short"
    proc_need = Counter()
    for o in orders:
        if o["status"] == "processing":
            proc_need.update(lines[o["id"]])
    # naive rules: (a) cancel any pending order holding a product whose open demand exceeds the shelf stock;
    # (b) allocate pending orders but forget the processing orders
    naive_a = {o["id"] for o in pend if any(not prod[p]["enabled"] or total[p] + proc_need[p] > prod[p]["stock"]
                                              for p in lines[o["id"]])}
    shelf = {pid: prod[pid]["stock"] for pid in left}
    naive_b = set()
    for o in pend:
        ls = lines[o["id"]]
        if any(not prod[p]["enabled"] for p in ls) or any(q > shelf[p] for p, q in ls.items()):
            naive_b.add(o["id"])
        else:
            for p, q in ls.items():
                shelf[p] -= q
    over = sorted(naive_a - set(cancel))
    # browser-only turns: lookup, the categories' product grids, the Ordered Products report for pending and for
    # processing orders (it has no category filter), one cancel per target, done
    st = {o["id"]: o["status"] for o in d["orders"]}
    rows = Counter(st[it["order_id"]] for it in d["order_items"])
    b = 1 + sum(_pages(sum(p["category"] == c for p in d["products"]), 15) for c in cats) \
        + _pages(rows["pending"], 20) + _pages(rows["processing"], 20) + len(cancel) + 1
    return {"cancel": cancel, "kept": kept, "why": why, "over": over, "naive_b_ok": naive_b == set(cancel), "b": b}


@_pa("shop.v3.pa_backorder_cancel", "mutate", "train",
     "We can't fill every open order for our {cats_text} products. Allocate their stock the way we always do: processing "
     "orders were already promised, so their {cats_text} quantities come off the stock (the Qty in the product grid) "
     "first. Then go through the pending orders that include any {cats_or} products from oldest to newest (order date, "
     "then order number): keep each one whose {cats_text} items can all still be covered by what's left, and set that "
     "stock aside for it. Cancel every pending order that can't be fully covered, and every pending order that includes "
     "any {cats_or} product we've disabled (a canceled order holds no stock). Only {cats_text} items matter here.",
     "/admin", 100, 7,
     "lookup; product grids of the categories (stock, enabled); Ordered Products report of pending and of processing "
     "orders; one script over the report rows to run the allocation; a loop of cancels (recorded POST per order); verify; "
     "done", {"shop POST /admin/orders/{id}/cancel"},
     "22-42 pending orders to cancel over two or three categories (short after allocation, or holding a disabled product) among "
     "~180 pending and ~100 processing orders; an order with lines in both categories needs both covered; pending orders "
     "that a naive 'total demand > stock' rule would cancel stay open; processing orders are never touched")
def _(d, r, feasible):
    combos = []
    allc = sorted({p["category"] for p in d["products"]})
    for cats in [*combinations(allc, 2), *combinations(allc, 3)]:
        x = backorder_plan(d, cats)
        n = len(x["cancel"])
        if 12 <= n <= 50:
            short = sum(v == "short" for v in x["why"].values())
            combos.append(((22 <= n <= 42) + bool(x["over"]) + (short >= 4) + (not x["naive_b_ok"]), (cats, x)))
    cats, x = _pick(r, combos, "shop.v3.pa_backorder_cancel")
    dis = (x["over"] or x["kept"])[0]
    return {"cats": list(cats), "cats_text": _and(cats), "cats_or": " or ".join(cats), "order_ids": x["cancel"], "why": x["why"], "over": x["over"],
            "_b": x["b"],
            "_g": G(want=[W("orders", i, {"status": "canceled"}) for i in x["cancel"]],
                    distractor=[None, "orders", dis, {"status": "canceled"}])}


_reg("shop.v3.pa_backorder_cancel", lambda p: [
    *[("goto", f"/admin/products?category={c}") for c in p["cats"]], ("goto", "/admin/reports/ordered?status=pending"),
    *[st for i in p["order_ids"] for st in (("goto", f"/admin/orders/{i}"), ("click", button("Cancel Order")), SUBMIT_OK)]])


# ============================================================================ shop 2. disable slow sellers
_SALES: dict = {}


def _window_sales(d, lo, hi):
    """Per-product units in [lo, hi] (memoized per data dict and window: samplers call this many times)."""
    key = (id(d), lo, hi)
    hit = _SALES.get(key)
    if hit and hit[0] is d:
        return hit[1]
    orders = {o["id"]: o for o in d["orders"]}
    memo_order = {m["id"]: m["order_id"] for m in d["creditmemos"]}
    sold, gross, any_status, rows = Counter(), Counter(), Counter(), 0
    holders: dict[int, set] = {}  # product -> complete orders in the window (a person checks these for credit memos)
    for it in d["order_items"]:
        o = orders[it["order_id"]]
        if not lo <= o["created"] <= hi:
            continue
        any_status[it["product_id"]] += it["qty"]
        if o["status"] in ("complete", "processing"):
            sold[it["product_id"]] += it["qty"]
            gross[it["product_id"]] += it["qty"]
            rows += 1
        if o["status"] == "complete":
            holders.setdefault(it["product_id"], set()).add(o["id"])
    for x in d["creditmemo_items"]:
        o = orders[memo_order[x["memo_id"]]]
        if lo <= o["created"] <= hi and o["status"] in ("complete", "processing"):
            sold[x["product_id"]] -= x["qty"]
    if len(_SALES) > 64:
        _SALES.clear()
    _SALES[key] = (d, (sold, gross, any_status, holders, rows))
    return _SALES[key][1]


def unsold_plan(d, cats, lo, hi, k):
    cats = {cats} if isinstance(cats, str) else set(cats)
    sold, gross, any_status, holders, rows = _window_sales(d, lo, hi)
    cands = [p for p in d["products"] if p["category"] in cats and p["enabled"]]
    targets = [p["id"] for p in cands if sold[p["id"]] < k and not p["featured"]]
    traps = {"featured": [p["id"] for p in cands if sold[p["id"]] < k and p["featured"]],
             "refund": [p["id"] for p in cands if sold[p["id"]] < k <= gross[p["id"]] and not p["featured"]],
             "status": [p["id"] for p in cands if gross[p["id"]] < k <= any_status[p["id"]] and not p["featured"]],
             "edge": [p["id"] for p in cands if sold[p["id"]] == k]}
    # browser-only turns: lookup, the categories' grids, the report (complete + processing, date-filtered), the complete
    # orders of candidates at or over the bar before refunds (memo check, 5 order pages per turn), one toggle per target, done
    memo_pages = len(set().union(*[holders.get(p["id"], set()) for p in cands if not p["featured"] and gross[p["id"]] >= k]))
    b = 1 + sum(_pages(sum(p["category"] == c for p in d["products"]), 15) for c in cats) + _pages(rows, 20) \
        + -(-memo_pages // 5) + len(targets) + 1
    return targets, traps, b


WINDOWS = [(f"2026-{a:02d}-01", f"2026-{b:02d}-{e}") for a, b, e in
           ((1, 11, 30), (2, 11, 30), (1, 10, 31), (3, 11, 30), (2, 10, 31))]


@_pa("shop.v3.pa_disable_slow", "mutate", "test",
     "Disable our slow-selling {cats_text} products: every enabled product in those categories that sold fewer than {k} "
     "units on orders placed from {lo_text} through {hi_text}. Count units on complete and processing orders only, and "
     "subtract units we refunded on those orders' credit memos. Featured products stay enabled whatever they sold.",
     "/admin", 200, 7,
     "lookup; product grids of both categories (enabled, featured); date-filtered Ordered Products report (complete, "
     "processing) by script; credit memos on the order pages by script; a loop of status toggles (recorded POST); verify; "
     "done", {"shop POST /admin/api/products/{id}/status"},
     "30-55 products of 130-200 in two categories; traps: featured slow sellers, units only on canceled/pending orders, "
     "refunds that pull a product under the bar, products exactly at the bar")
def _(d, r, feasible):
    combos = []
    for cats in combinations(sorted({p["category"] for p in d["products"]}), 2):
        for lo, hi in WINDOWS:
            for k in (3, 4, 5, 6, 7):
                t, tr, b = unsold_plan(d, cats, lo, hi, k)
                if 20 <= len(t) <= 60:
                    q = (30 <= len(t) <= 55) + bool(tr["featured"]) + bool(tr["refund"]) + bool(tr["status"]) + bool(tr["edge"])
                    combos.append((q, (cats, lo, hi, k, t, tr, b)))
    cats, lo, hi, k, t, tr, b = _pick(r, combos, "shop.v3.pa_disable_slow")
    dis = (tr["featured"] or tr["refund"] or tr["status"] or tr["edge"])[0]
    sku = {p["id"]: p["sku"] for p in d["products"]}
    return {"cats": list(cats), "cats_text": _and(cats), "k": k, "lo": lo, "hi": hi, "lo_text": _long(lo), "hi_text": _long(hi),
            "product_ids": t, "traps": tr, "skus": [(i, sku[i]) for i in t], "_b": b,
            "_g": G(want=[W("products", i, {"enabled": 0}) for i in t], distractor=[None, "products", dis, {"enabled": 0}])}


def _slow_oracle(p):
    steps = [*[("goto", f"/admin/products?category={c}") for c in p["cats"]], ("goto", "/admin/reports/ordered?status=complete")]
    for i, sku in p["skus"]:
        steps += [("goto", f"/admin/products?q={sku}"), ("api", f"#status-{i} + button")]
    return steps


_reg("shop.v3.pa_disable_slow", _slow_oracle)


# ============================================================================ forge 1. load-balanced assignment
FORGE_TODAY = "2026-12-01"
BIG = (11, 12, 13, 14)


def balance_plan(d, pid, label=None):
    """The repo's unassigned open issues (of `label`, or all of them when None) dealt out by running load."""
    users = {u["id"]: u for u in d["users"]}
    devs = sorted((m["user_id"] for m in d["members"] if m["project_id"] == pid and m["role"] == "Developer"
                   and users[m["user_id"]]["state"] == "active" and (not m["expires_at"] or m["expires_at"] > FORGE_TODAY)),
                  key=lambda u: users[u]["username"])
    labs = {lab["id"]: lab["name"] for lab in d["labels"]}
    il: dict[int, set] = {}
    for x in d["issue_labels"]:
        il.setdefault(x["issue_id"], set()).add(labs[x["label_id"]])
    if not devs:
        return {"devs": [], "plan": [], "conf": [], "start": {}, "users": users, "naive_same": True, "spread": 0, "b": 0}
    issues = [i for i in d["issues"] if i["project_id"] == pid]
    load = Counter({u: 0 for u in devs})
    for i in issues:
        if i["state"] == "open" and i["assignee_id"] in load:
            load[i["assignee_id"]] += 1
    start = dict(load)
    todo = sorted((i for i in issues if i["state"] == "open" and not i["assignee_id"]
                   and (label is None or label in il.get(i["id"], ()))), key=lambda i: i["number"])
    conf = [i for i in todo if i["confidential"]]
    todo = [i for i in todo if not i["confidential"]]
    plan = []
    for i in todo:
        u = min(devs, key=lambda u: (load[u], users[u]["username"]))
        plan.append((i["id"], i["number"], u))
        load[u] += 1
    # naive: round robin over devs in username order, ignoring current load
    naive = [(i["id"], devs[n % len(devs)]) for n, i in enumerate(todo)] if devs else []
    # browser-only turns: lookup, members page, one assignee-filtered list per Developer (its open count), the unassigned
    # open list (20 per page), one assignment per issue, done
    b = 1 + 1 + len(devs) + _pages(len(todo) + len(conf), 20) + len(plan) + 1
    return {"devs": devs, "plan": plan, "conf": conf, "start": start, "users": users,
            "naive_same": naive == [(a, u) for a, _, u in plan], "spread": len({u for *_, u in plan}), "b": b}


@_pa("forge.v3.pa_balance_assign", "mutate", "train",
     "Share out every open issue of the {repo} repo that nobody is assigned to among the repo's Developers, one issue at "
     "a time in order of issue number: each goes to the Developer who has the fewest open issues assigned to them in "
     "{repo} at that moment (count the ones you've just handed out too; on a tie, the username that comes first "
     "alphabetically). Leave confidential issues unassigned. Blocked accounts and Developers whose access has expired "
     "don't get issues.", "/", 38, 7,
     "lookup; members page (Developers, blocked, expiry); open issues per Developer (assignee filter); the unassigned "
     "open issues (confidential flag); one script to deal them out by running load; a loop of assignments (recorded POST "
     "with each issue's lock_version); verify; done",
     {"forge POST /api/projects/{id}/issues/{id}/assignee"},
     "14-26 issues (a repo's whole unassigned backlog) over 2-6 Developers with unequal current loads; confidential "
     "unassigned issues stay; round robin without the loads gives a different split")
def _(d, r, feasible):
    pnames = {p["id"]: p["name"] for p in d["projects"]}
    combos = []
    for pid in BIG:
        x = balance_plan(d, pid)
        n = len(x["plan"])
        if len(x["devs"]) >= 2 and 10 <= n <= 30:
            q = (14 <= n <= 26) + (not x["naive_same"]) + (x["spread"] >= 2) + bool(x["conf"]) + (len(x["devs"]) >= 3)
            combos.append((q, (pid, x)))
    pid, x = _pick(r, combos, "forge.v3.pa_balance_assign")
    un = {u: x["users"][u]["username"] for u in x["devs"]}
    want = [W("issues", iid, {"assignee_id": u}) for iid, _, u in x["plan"]]
    if x["conf"]:
        dis = [None, "issues", x["conf"][0]["id"], {"assignee_id": x["devs"][0]}]
    else:
        iid, _, u = x["plan"][0]
        dis = [None, "issues", iid, {"assignee_id": next(v for v in x["devs"] if v != u)}]
    return {"repo": pnames[pid], "project_id": pid,
            "assign": [(n, un[u]) for _, n, u in x["plan"]], "_b": x["b"],
            "_g": G(want=want, side=[S("issues", iid, ["lock_version"]) for iid, *_ in x["plan"]], distractor=dis)}


_reg("forge.v3.pa_balance_assign", lambda p: [
    ("goto", f"/projects/{p['project_id']}/members"),
    *[st for n, u in p["assign"] for st in (("goto", f"/projects/{p['project_id']}/issues/{n}"),
                                             ("select", "#assignee-select", u), ("api", "#assign-btn"))]])


# ============================================================================ forge 2. stale issue sweep
STALE_TEXT = "Closing this as stale: no time has been logged on it since {cut}. Reopen it if it is still needed."


def stale_plan(d, pid, cut):
    ms = {m["id"]: m for m in d["milestones"]}
    last_log: dict[int, str] = {}
    for t in d["timelogs"]:
        last_log[t["issue_id"]] = max(last_log.get(t["issue_id"], ""), t["spent_on"])
    out, traps = [], {"milestone": [], "confidential": [], "recent": [], "closed_ms": []}
    for i in d["issues"]:
        if i["project_id"] != pid or i["state"] != "open" or i["created"] >= cut:
            continue
        if last_log.get(i["id"], "") >= cut:
            continue
        m = ms.get(i["milestone_id"])
        if i["confidential"]:
            traps["confidential"].append(i["id"])
        elif m and m["state"] == "active":
            traps["milestone"].append(i["id"])
        else:
            out.append(i)
            if m:
                traps["closed_ms"].append(i["id"])
    for i in d["issues"]:
        if i["project_id"] == pid and i["state"] == "open" and i["created"] < cut and cut <= last_log.get(i["id"], "") < cut[:8] + "32":
            traps["recent"].append(i["id"])
    return sorted(out, key=lambda i: i["number"]), traps


def stale_turns(d, pids, n_targets):
    """Browser-only turns: lookup; per repo its milestones page, its open-issue list (20 per page) and every open issue's
    page (opened date and time log, 5 pages per turn); a comment and a close per target; done."""
    b = 1
    for pid in pids:
        n_open = sum(1 for i in d["issues"] if i["project_id"] == pid and i["state"] == "open")
        b += 1 + _pages(n_open, 20) + -(-n_open // 5)
    return b + 2 * n_targets + 1


CUTS = ["2026-08-01", "2026-08-15", "2026-09-01", "2026-09-15", "2026-10-01", "2026-10-15", "2026-11-01"]


@_pa("forge.v3.pa_stale_close", "mutate", "test",
     "Sweep the stale issues of the {repos_text} repos: in each, every open issue opened before {cut_text} on which "
     "nobody has logged time for any day from {cut_text} on (an issue with no time logged at all counts as stale too). "
     "Leave confidential issues and issues in a milestone that is still active open. On each stale issue, first comment "
     "exactly \"{text}\", then close it.", "/", 150, 7,
     "lookup; each repo's milestones page (active or closed) and open issues (opened date, milestone, confidential) with "
     "each one's time tracking on its page, by script; a loop of comment + close (recorded POSTs); verify; done",
     {"forge POST /projects/{id}/issues/{id}/comments", "forge POST /projects/{id}/issues/{id}/state"},
     "20-35 issues over 3-4 repos of ~130-220 open ones: time-log dates only on each issue's page; issues in an active "
     "milestone, confidential ones and ones logged in the cut month stay; issues in a closed milestone are swept")
def _(d, r, feasible):
    pnames = {p["id"]: p["name"] for p in d["projects"]}
    combos = []
    for cut in CUTS:
        per = {pid: stale_plan(d, pid, cut) for pid in BIG}
        for pids in [*combinations(BIG, 3), BIG]:
            out = [i for pid in pids for i in per[pid][0]]
            tr = {k: [x for pid in pids for x in per[pid][1][k]] for k in per[pids[0]][1]}
            if 12 <= len(out) <= 40 and all(per[pid][0] for pid in pids):
                q = (20 <= len(out) <= 35) + bool(tr["milestone"]) + bool(tr["recent"]) + bool(tr["closed_ms"]) + bool(tr["confidential"])
                combos.append((q, (pids, cut, out, tr)))
    pids, cut, out, tr = _pick(r, combos, "forge.v3.pa_stale_close")
    text = STALE_TEXT.format(cut=cut)
    dis = (tr["milestone"] or tr["recent"] or tr["confidential"])[0]
    want = [W("issues", i["id"], {"state": "closed"}) for i in out]
    adds = [A("issue_comments", {"issue_id": i["id"], "body": text}) for i in out]
    return {"repos_text": _and(pnames[pid] for pid in pids), "cut": cut, "cut_text": _long(cut), "text": text,
            "repos": [(pid, [i["number"] for i in out if i["project_id"] == pid]) for pid in pids],
            "_b": stale_turns(d, pids, len(out)),
            "_g": G(want=want, adds=adds, side=[S("issues", i["id"], ["lock_version"]) for i in out],
                    distractor=[None, "issues", dis, {"state": "closed"}])}


_reg("forge.v3.pa_stale_close", lambda p: [
    st for pid, nums in p["repos"] for st in (
        ("goto", f"/projects/{pid}/milestones"),
        *[st for n in nums for st in (("goto", f"/projects/{pid}/issues/{n}"), ("fill", "textarea[name=body]", p["text"]),
                                      ("click", button("Comment")), SUBMIT_OK, ("click", button("Close issue")), SUBMIT_OK)])])


# ============================================================================ forum 1. lock quiet threads
_BY_POST: dict = {}


def quiet_plan(d, fid, k, cut):
    if _BY_POST.get("d") is not d:
        _BY_POST.clear()
        _BY_POST["d"], _BY_POST["m"] = d, {}
        for c in d["comments"]:
            _BY_POST["m"].setdefault(c["post_id"], []).append(c)
    by_post = _BY_POST["m"]
    out, traps = [], {"removed": [], "pinned": [], "locked": [], "self_bump": [], "self_count": [], "edge": []}
    for p in d["posts"]:
        if p["forum_id"] != fid:
            continue
        cs = by_post.get(p["id"], [])
        others = [c for c in cs if c["author_id"] != p["author_id"]]
        quiet = len(others) >= k and max(c["created"][:10] for c in others) < cut
        if quiet:
            if p["status"] == "removed":
                traps["removed"].append(p["id"])
            elif p["pinned"]:
                traps["pinned"].append(p["id"])
            elif p["locked"]:
                traps["locked"].append(p["id"])
            else:
                out.append(p["id"])
                if any(c["created"][:10] >= cut for c in cs):
                    traps["self_bump"].append(p["id"])
        elif p["status"] != "removed" and not p["pinned"] and not p["locked"]:
            if len(others) < k <= len(cs) and cs and max(c["created"][:10] for c in cs) < cut:
                traps["self_count"].append(p["id"])
            if len(others) >= k and max(c["created"][:10] for c in others) == cut:
                traps["edge"].append(p["id"])
    return sorted(out), traps


def quiet_turns(d, fid, k, cut, n_targets):
    """Browser-only turns: lookup; the forum listing (newest first, 10 per page) down to the last post created before the
    cut; the pages of the posts created before the cut with >= k comments (5 per turn); one lock per target; done."""
    by_post = _BY_POST["m"]
    posts = [p for p in d["posts"] if p["forum_id"] == fid]
    newer = sum(p["created"][:10] >= cut for p in posts)
    cand = sum(1 for p in posts if p["created"][:10] < cut and len(by_post.get(p["id"], [])) >= k)
    return 1 + _pages(len(posts), 10) - newer // 10 + -(-cand // 5) + n_targets + 1


@_pa("forum.v3.pa_lock_quiet", "mutate", "train",
     "Lock the threads in f/{forum} that have gone quiet: every post that is still up and has at least {k} comments from "
     "people other than the post's author, none of which was written on or after {cut_text}. Comments by the post's own "
     "author don't count either way, and removed comments count like any other. Leave announcements (pinned posts) and "
     "posts that are already locked alone.", "/", 110, 7,
     "lookup; f/<forum> listing (all pages) by script; each candidate post's page (comment authors and dates) by script; "
     "a loop of locks (recorded POST); verify; done", {"forum POST /api/mod/posts/{id}/lock"},
     "24-45 posts of 470-600; traps: removed or pinned quiet posts, posts the author bumped after the cut, posts with k "
     "comments only counting the author's, posts whose last outside comment is on the cut day")
def _(d, r, feasible):
    fname = {f["id"]: f["name"] for f in d["forums"]}
    mine = sorted(m["forum_id"] for m in d["moderators"] if m["user_id"] == 1)
    days = sorted({c["created"][:10] for c in d["comments"]})
    cuts = [x for x in days if "2026-11-05" <= x <= "2026-11-26"]
    combos = []
    for fid in mine:
        for k in (3, 4, 5, 6):
            for cut in cuts[::2]:
                out, tr = quiet_plan(d, fid, k, cut)
                if 15 <= len(out) <= 60:
                    q = (24 <= len(out) <= 45) + bool(tr["self_bump"]) + bool(tr["self_count"]) + bool(tr["removed"] or tr["pinned"]) \
                        + bool(tr["edge"])
                    combos.append((q, (fid, k, cut, out, tr)))
    fid, k, cut, out, tr = _pick(r, combos, "forum.v3.pa_lock_quiet")
    dis = (tr["self_count"] or tr["edge"] or tr["removed"] or tr["pinned"] or [None])[0]
    if dis is None:
        dis = next(p["id"] for p in d["posts"] if p["forum_id"] == fid and p["id"] not in out and not p["locked"])
    return {"forum": fname[fid], "k": k, "cut": cut, "cut_text": _long(cut), "post_ids": out, "traps": tr,
            "_b": quiet_turns(d, fid, k, cut, len(out)),
            "_g": G(want=[W("posts", i, {"locked": 1}) for i in out],
                    side_add=[A("modlog", {"forum_id": fid, "mod_id": 1, "post_id": i}) for i in out for _ in range(2)], distractor=[None, "posts", dis, {"locked": 1}])}


_reg("forum.v3.pa_lock_quiet", lambda p: [
    ("goto", f"/f/{p['forum']}"),
    *[st for i in p["post_ids"] for st in (("goto", f"/posts/{i}"), ("api", "#lock-btn"))]])


# ============================================================================ shop 3. loyal-customer order flags
LOYAL_TEXT = "Priority: loyal customer, ship first."


def loyal_plan(d, grp, amount):
    """Customers of `grp` whose complete orders minus their credit-memo refunds reach `amount` (cents), with open orders."""
    refunded = Counter()
    for m in d["creditmemos"]:
        refunded[m["order_id"]] += round(m["total"] * 100)
    gross, net, open_ = Counter(), Counter(), {}
    cust = {c["id"]: c for c in d["customers"]}
    for o in d["orders"]:
        if cust[o["customer_id"]]["grp"] != grp:
            continue
        if o["status"] == "complete":
            gross[o["customer_id"]] += round(o["total"] * 100)
            net[o["customer_id"]] += round(o["total"] * 100) - refunded[o["id"]]
        elif o["status"] in ("pending", "processing"):
            open_.setdefault(o["customer_id"], []).append(o["id"])
    qual = sorted(c for c in open_ if net[c] >= amount)
    traps = {"refund": sorted(c for c in open_ if gross[c] >= amount > net[c]),
             "close": sorted(c for c in open_ if amount * 0.9 <= net[c] < amount)}
    # browser-only turns: lookup; the group's customer grid (15 per page); the pages of its customers with open orders
    # (5 per turn); the complete-order pages (memos) of those at or over the bar before refunds (5 per turn); one comment
    # per open order of a qualifying customer; done
    n_grp = sum(c["grp"] == grp for c in d["customers"])
    memo = sum(1 for o in d["orders"] if o["status"] == "complete" and o["customer_id"] in open_ and gross[o["customer_id"]] >= amount)
    b = 1 + _pages(n_grp, 15) + -(-len(open_) // 5) + -(-memo // 5) + sum(len(open_[c]) for c in qual) + 1
    return qual, {c: sorted(open_[c]) for c in open_}, traps, b


@_pa("shop.v3.pa_loyal_flags", "mutate", "test",
     "Flag the open orders of our loyal {grp} customers: every customer in the {grp} group whose complete orders add up "
     "to at least ${amount_text}, after subtracting what we refunded on those orders (credit memos), should get the order "
     "comment \"{text}\" on each of their pending and processing orders.", "/admin", 90, 7,
     "lookup; customers grid filtered by group; each customer's page (orders, totals, statuses) by script; complete "
     "orders' pages (credit memos) by script; a loop of order comments (recorded POST); verify; done",
     {"shop POST /admin/api/orders/{id}/comments"},
     "10-25 customers, 25-45 open orders; traps: customers over the bar only before refunds, customers just under it, "
     "canceled/holded orders that must not count or be flagged")
def _(d, r, feasible):
    combos = []
    for grp in ("General", "Retailer", "Wholesale"):
        for amount in range(50000, 400001, 25000):
            qual, opens, tr, b = loyal_plan(d, grp, amount)
            n = sum(len(opens[c]) for c in qual)
            if 6 <= len(qual) <= 30 and 15 <= n <= 60:
                q = (10 <= len(qual) <= 25) + bool(tr["refund"]) + bool(tr["close"]) + (25 <= n <= 45)
                combos.append((q, (grp, amount, qual, opens, tr, b)))
    grp, amount, qual, opens, tr, b = _pick(r, combos, "shop.v3.pa_loyal_flags")
    oids = [o for c in qual for o in opens[c]]
    trap_c = (tr["refund"] or tr["close"] or [None])[0]
    trap_o = opens[trap_c][0] if trap_c else next(o for c, os in opens.items() if c not in qual for o in os)
    return {"grp": grp, "amount": amount, "amount_text": f"{amount // 100:,}", "text": LOYAL_TEXT, "customers": qual,
            "order_ids": oids, "_b": b,
            "_g": G(adds=[A("order_comments", {"order_id": o, "body": LOYAL_TEXT}) for o in oids],
                    distractor=[None, "order_comments", 999999, {"order_id": trap_o, "body": LOYAL_TEXT, "created": "2026-12-04"}])}


_reg("shop.v3.pa_loyal_flags", lambda p: [
    ("goto", f"/admin/customers?grp={p['grp']}"),
    *[("goto", f"/admin/customers/{c}") for c in p["customers"]],
    *[st for o in p["order_ids"] for st in (("goto", f"/admin/orders/{o}"), ("fill", "#comment-text", p["text"]),
                                            ("api", "#add-comment"))]])
