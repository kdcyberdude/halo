"""RecallBench v1 (version=1): 6 templates per site on the larger v1 data (sites/*/seed.py:extend).

Kinds: bulk (5-15 targets over paginated lists), chains (find A, act on B), adaptation (the warm recording is a related
but different action: single -> bulk, assign -> unassign, close -> reopen, other field via the same endpoint) and
aggregation retrieves. Bulk graders need every target done and nothing else touched (collateral changes fail);
GradeResult.detail carries `partial=` credit. budget_turns is generous for replay loops / python, tight for naive
one-click-per-turn browsing.
"""
from __future__ import annotations

from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from urllib.parse import quote, urlencode

from .grade import CHECKS_V1, _same
from .oracle import ORACLES, SUBMIT_OK, _contact, _forge_issue, _forum_post, _project, button, link, search
from .templates import TEMPLATES, TaskTemplate, _by, _phrase


def _v1(id, kind, split, intent, start_path, budget, answer_type="", sibling_intent="", sibling=None):
    def deco(fn):
        TEMPLATES[id] = TaskTemplate(id, id.split(".")[0], kind, split, intent, start_path, fn, answer_type, version=1,
                                     budget_turns=budget, sibling_intent=sibling_intent, sample_sibling=sibling)
        return fn
    return deco


def _reg(id, oracle, check):
    ORACLES[id], CHECKS_V1[id] = oracle, check


def _href(path) -> str:
    return f'a[href="{path}"]'


def _quoted(xs) -> str:
    xs = [f'"{x}"' for x in xs]
    return ", ".join(xs[:-1]) + " and " + xs[-1]


# ------------------------------------------------------------------------------------------ grading helpers
def _live(c, table, key="id", where="1=1", args=()):
    return {r[key]: dict(r) for r in c.execute(f"SELECT * FROM {table} WHERE {where}", args)}


def _changed(base_rows, live, cols, key="id") -> set:
    """(key, col) pairs that differ from the seeded rows, plus (key, None) for rows added since seeding."""
    out = {(b[key], col) for b in base_rows for col in cols if col in b and live.get(b[key], {}).get(col) != b[col]}
    return out | {(k, None) for k in set(live) - {b[key] for b in base_rows}}


def _verdict(targets, done, collateral) -> tuple[bool, str]:
    targets, done, collateral = set(targets), set(done) & set(targets), sorted(set(collateral), key=str)
    partial = max(0.0, (len(done) - len(collateral)) / len(targets))
    missing = sorted(targets - done, key=str)
    return (not missing and not collateral,
            f"partial={partial:.2f} done={len(done)}/{len(targets)} missing={missing[:10]} collateral={collateral[:10]}")


def _single(ok, detail) -> tuple[bool, str]:
    return bool(ok), f"sibling: {detail}"


def _c2(x: float) -> float:
    return float(Decimal(str(x)).quantize(Decimal("0.01"), ROUND_HALF_UP))


# ================================================================================================ shop
PRODUCT_COLS = ("name", "category", "price", "stock", "enabled")


def _shop_products(d, cat=None):
    return [p for p in d["products"] if cat in (None, p["category"])]


def _product_collateral(c, b, targets, allowed_cols):
    return {k for k, col in _changed(b["products"], _live(c, "products"), PRODUCT_COLS)
            if not (k in targets and col in allowed_cols)}


def _order_check(c, p, b):
    live = _live(c, "orders")
    targets = set(p["order_ids"])
    done = {o for o in targets if live[o]["status"] == "canceled"}
    return _verdict(targets, done, {k for k, _ in _changed(b["orders"], live, ("status", "total", "customer_id")) if k not in targets})


@_v1("shop.admin.bulk_disable_low_stock", "mutate", "train",
     "In the shop admin, disable every enabled product in the {category} category that has fewer than {n} units in stock.",
     "/admin", 10)
def _(d, r):
    cands = [(cat, n, ids) for cat in sorted({p["category"] for p in d["products"]}) for n in range(10, 65, 5)
             if 5 <= len(ids := [p["id"] for p in _shop_products(d, cat) if p["enabled"] and p["stock"] < n]) <= 15]
    cat, n, ids = r.choice(cands)
    return {"category": cat, "n": n, "product_ids": ids}


_reg("shop.admin.bulk_disable_low_stock",
     lambda p: [("goto", "/admin"), ("click", link("Catalog › Products")), ("click", f"#category-filter {link(p['category'])}"),
                *[st for i in p["product_ids"] for st in (("seek", f"#product-{i}"), ("api", f"#product-{i} {button('Disable')}"))]],
     lambda c, p, b: _verdict(p["product_ids"], {i for i in p["product_ids"] if _live(c, "products")[i]["enabled"] == 0},
                              _product_collateral(c, b, set(p["product_ids"]), {"enabled"})))


@_v1("shop.admin.bulk_cancel_pending", "mutate", "test", "Cancel every pending order that was placed before {date}.", "/admin", 14)
def _(d, r):
    pend = sorted((o for o in d["orders"] if o["status"] == "pending"), key=lambda o: (o["created"], o["id"]))
    k = r.choice([k for k in range(5, 16) if k < len(pend) and pend[k - 1]["created"] < pend[k]["created"]])
    return {"date": pend[k]["created"], "order_ids": [o["id"] for o in pend[:k]]}


_reg("shop.admin.bulk_cancel_pending",
     lambda p: [("goto", "/admin"), ("click", link("Sales › Orders")), ("click", link("pending")),
                *[st for o in p["order_ids"] for st in (("seek", link(f"#{o}")), ("click", link(f"#{o}")),
                                                         ("click", button("Cancel Order")), SUBMIT_OK,
                                                         ("goto", "/admin/orders?status=pending"))]],
     _order_check)


def _restock_sibling(d, r):
    p = r.choice(d["products"])
    return {"op": "single", "product_id": p["id"], "sku": p["sku"], "qty": r.choice([q for q in range(0, 301, 5) if q != p["stock"]])}


@_v1("shop.admin.restock_skus", "mutate", "test", "Set the quantity in stock to {qty} for each of these SKUs: {skus}.", "/admin", 12,
     sibling_intent="Set the quantity in stock for SKU {sku} to {qty}.", sibling=_restock_sibling)
def _(d, r):
    ps = r.sample(d["products"], r.randint(5, 8))
    qty = r.choice([q for q in range(20, 301, 10) if all(p["stock"] != q for p in ps)])
    return {"skus": ", ".join(p["sku"] for p in ps), "qty": qty, "items": [{"product_id": p["id"], "sku": p["sku"]} for p in ps]}


def _restock_check(c, p, b):
    live = _live(c, "products")
    if p.get("op"):
        return _single(live[p["product_id"]]["stock"] == p["qty"], f"stock={live[p['product_id']]['stock']}")
    targets = {i["product_id"] for i in p["items"]}
    return _verdict(targets, {t for t in targets if live[t]["stock"] == p["qty"]}, _product_collateral(c, b, targets, {"stock"}))


_reg("shop.admin.restock_skus",
     lambda p: [st for i in (p["items"] if not p.get("op") else [p]) for st in (
         ("goto", "/admin"), ("click", link("Catalog › Products")), *search(i["sku"]),
         ("fill", f"#stock-{i['product_id']}", str(p["qty"])), ("api", f"#product-{i['product_id']} {button('Update Qty')}"))],
     _restock_check)


def _discount_sibling(d, r):
    p = r.choice(d["products"])
    return {"op": "single", "product_id": p["id"], "sku": p["sku"], "name": p["name"],
            "price": f"{round(p['price'] * r.choice([0.6, 0.75, 0.85, 1.1, 1.25]), 2):.2f}"}


@_v1("shop.admin.discount_products", "mutate", "train",
     "Apply a {pct}% discount to the price of each of these products (round to the cent): {names}.", "/admin", 12,
     sibling_intent='Change the price of the product "{name}" to ${price}.', sibling=_discount_sibling)
def _(d, r):
    ps, pct = r.sample(d["products"], r.randint(4, 7)), r.choice([10, 15, 20, 25, 30])
    return {"pct": pct, "names": _quoted(p["name"] for p in ps),
            "items": [{"product_id": p["id"], "sku": p["sku"], "name": p["name"], "price": f"{_c2(p['price'] * (100 - pct) / 100):.2f}"}
                      for p in ps]}


def _discount_check(c, p, b):
    live = _live(c, "products")
    items = [p] if p.get("op") else p["items"]
    done = {i["product_id"] for i in items if abs(live[i["product_id"]]["price"] - float(i["price"])) < 0.0101}
    if p.get("op"):
        return _single(done, f"price={live[p['product_id']]['price']}")
    targets = {i["product_id"] for i in items}
    return _verdict(targets, done, _product_collateral(c, b, targets, {"price"}))


_reg("shop.admin.discount_products",
     lambda p: [st for i in (p["items"] if not p.get("op") else [p]) for st in (
         ("goto", "/admin"), ("click", link("Catalog › Products")), *search(i["sku"]),
         ("click", f"#product-{i['product_id']} {link('Edit')}"), ("fill", "input[name=price]", i["price"]),
         ("click", button("Save Product")), SUBMIT_OK)],
     _discount_check)


@_v1("shop.admin.cancel_customer_open_orders", "mutate", "train",
     "Order #{order_id} was flagged as fraudulent. Cancel every pending or processing order placed by the same customer, "
     "including #{order_id}.", "/admin", 12)
def _(d, r):
    by = {}
    for o in d["orders"]:
        if o["status"] in ("pending", "processing"):
            by.setdefault(o["customer_id"], []).append(o["id"])
    cid = r.choice(sorted(k for k, v in by.items() if 3 <= len(v) <= 8))
    return {"order_id": r.choice(by[cid]), "customer_id": cid, "customer": _by(d["customers"], "id", cid)["name"],
            "order_ids": sorted(by[cid])}


_reg("shop.admin.cancel_customer_open_orders",
     lambda p: [("goto", "/admin"), ("click", link("Sales › Orders")), *search(p["order_id"]), ("click", link(f"#{p['order_id']}")),
                ("click", link(p["customer"])),
                *[st for o in p["order_ids"] for st in (("click", link(f"#{o}")), ("click", button("Cancel Order")), SUBMIT_OK,
                                                         ("goto", f"/admin/customers/{p['customer_id']}"))]],
     _order_check)


@_v1("shop.admin.category_stock_total", "retrieve", "train",
     "What is the total quantity in stock across all {category} products in the catalog (enabled and disabled)? "
     "Answer with just the number.", "/admin", 10, "number")
def _(d, r):
    return {"category": r.choice(sorted({p["category"] for p in d["products"]}))}


_reg("shop.admin.category_stock_total",
     lambda p: [("goto", "/admin"), ("click", link("Catalog › Products")), ("click", f"#category-filter {link(p['category'])}"),
                ("agg", "input[id^=stock-]", "sum")],
     lambda c, p, b: c.execute("SELECT SUM(stock) FROM products WHERE category=?", (p["category"],)).fetchone()[0])


# =============================================================================================== forge
ISSUE_COLS = ("state", "assignee_id", "milestone_id", "title")


def _v1_issues(d):
    """(project, issue, label names) for the labeled v1 projects."""
    labels = {lab["id"]: lab["name"] for lab in d["labels"]}
    by_issue = {}
    for il in d["issue_labels"]:
        by_issue.setdefault(il["issue_id"], set()).add(labels[il["label_id"]])
    pids = {lab["project_id"] for lab in d["labels"]}
    return [(_by(d["projects"], "id", i["project_id"]), i, by_issue.get(i["id"], set())) for i in d["issues"] if i["project_id"] in pids]


def _groups(d, key, cond, lo, hi):
    """{(project_id, key value): [issue numbers]} for groups of issues matching cond, sized lo..hi."""
    g = {}
    for p, i, labs in _v1_issues(d):
        if cond(i, labs):
            for v in key(i, labs):
                g.setdefault((p["id"], v), []).append(i["number"])
    return {k: sorted(v) for k, v in sorted(g.items()) if lo <= len(v) <= hi}


def _proj_params(d, pid):
    return {"project_id": pid, "project": _by(d["projects"], "id", pid)["name"]}


def _issue_check(want: dict):
    """Bulk check on issues: every target number has `want` (col -> value or callable(params)); nothing else changed."""
    def check(c, p, b):
        if p.get("op"):
            return SINGLE_ISSUE[p["op"]](c, p)
        live = _live(c, "issues", where="project_id=?", args=(p["project_id"],))
        num = {i["number"]: k for k, i in live.items()}
        vals = {col: v(c, p) if callable(v) else v for col, v in want.items()}
        targets = {num[n] for n in p["numbers"]}
        done = {t for t in targets if all(live[t][col] == v for col, v in vals.items())}
        base = [i for i in b["issues"] if i["project_id"] == p["project_id"]]
        coll = {live[k]["number"] if k in live else k for k, col in _changed(base, live, ISSUE_COLS) if not (k in targets and col in vals)}
        return _verdict({live[t]["number"] for t in targets}, {live[t]["number"] for t in done}, coll)
    return check


def _issue_row(c, p):
    return c.execute("SELECT i.*, u.username FROM issues i LEFT JOIN users u ON u.id=i.assignee_id WHERE project_id=? AND number=?",
                     (p["project_id"], p["number"])).fetchone()


SINGLE_ISSUE = {"assign": lambda c, p: _single(_issue_row(c, p)["username"] == p["username"], f"assignee={_issue_row(c, p)['username']}"),
                "close": lambda c, p: _single(_issue_row(c, p)["state"] == "closed", f"state={_issue_row(c, p)['state']}")}


def _filtered(p, **f):
    return f"/projects/{p['project_id']}/issues?{urlencode(f)}"


def _each_issue(p, back, action):
    return [st for n in p["numbers"] for st in (("seek", _href(f"/projects/{p['project_id']}/issues/{n}")),
                                                ("click", _href(f"/projects/{p['project_id']}/issues/{n}")), *action, ("goto", back))]


def _uid(c, username):
    return c.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()[0]


@_v1("forge.issue.bulk_close_label", "mutate", "test", 'Close every open issue labeled "{label}" in the {project} project.', "/", 14)
def _(d, r):
    (pid, label), nums = r.choice(list(_groups(d, lambda i, labs: labs, lambda i, labs: i["state"] == "open", 5, 15).items()))
    return {**_proj_params(d, pid), "label": label, "numbers": nums}


_reg("forge.issue.bulk_close_label",
     lambda p: [*_project(p, "issues"), ("select", "#filter-label", p["label"]), ("click", "#filter-btn"),
                *_each_issue(p, _filtered(p, state="open", label=p["label"]), [("click", button("Close issue")), SUBMIT_OK])],
     _issue_check({"state": "closed"}))


@_v1("forge.issue.bulk_assign_milestone", "mutate", "train",
     'Assign every open, unassigned issue in the "{milestone}" milestone of the {project} project to {username}.', "/", 14)
def _(d, r):
    titles = {m["id"]: m["title"] for m in d["milestones"]}
    (pid, mid), nums = r.choice(list(_groups(d, lambda i, labs: [i["milestone_id"]],
                                             lambda i, labs: i["state"] == "open" and i["milestone_id"] and not i["assignee_id"], 4, 12).items()))
    team = sorted(m["user_id"] for m in d["members"] if m["project_id"] == pid and m["user_id"] != 1)
    return {**_proj_params(d, pid), "milestone": titles[mid], "numbers": nums,
            "username": _by(d["users"], "id", r.choice(team))["username"]}


_reg("forge.issue.bulk_assign_milestone",
     lambda p: [*_project(p, "issues"), ("select", "#filter-milestone", p["milestone"]), ("select", "#filter-assignee", "none"),
                ("click", "#filter-btn"),
                *_each_issue(p, _filtered(p, state="open", assignee="none", milestone=p["milestone"]),
                             [("select", "#assignee-select", p["username"]), ("api", "#assign-btn")])],
     _issue_check({"assignee_id": lambda c, p: _uid(c, p["username"])}))


def _assign_sibling(d, r):
    p, i, _ = r.choice(_v1_issues(d))
    team = [m["user_id"] for m in d["members"] if m["project_id"] == p["id"] and m["user_id"] not in (1, i["assignee_id"])]
    return {"op": "assign", **_proj_params(d, p["id"]), "number": i["number"], "title": i["title"],
            "username": _by(d["users"], "id", r.choice(team))["username"]}


@_v1("forge.issue.unassign_user", "mutate", "test",
     "{username} is leaving the {project} project. Unassign them from every open issue in that project that is assigned to "
     "them (leave closed issues as they are).", "/", 14,
     sibling_intent="Assign issue #{number} in the {project} project to {username}.", sibling=_assign_sibling)
def _(d, r):
    (pid, uid), nums = r.choice(list(_groups(d, lambda i, labs: [i["assignee_id"]],
                                             lambda i, labs: i["state"] == "open" and i["assignee_id"], 4, 12).items()))
    return {**_proj_params(d, pid), "username": _by(d["users"], "id", uid)["username"], "numbers": nums}


_reg("forge.issue.unassign_user",
     lambda p: [*_forge_issue(p), ("select", "#assignee-select", p["username"]), ("api", "#assign-btn")] if p.get("op") else
     [*_project(p, "issues"), ("select", "#filter-assignee", p["username"]), ("click", "#filter-btn"),
      *_each_issue(p, _filtered(p, state="open", assignee=p["username"]),
                   [("select_label", "#assignee-select", "Unassigned"), ("api", "#assign-btn")])],
     _issue_check({"assignee_id": None}))


def _close_sibling(d, r):
    p, i, _ = r.choice([x for x in _v1_issues(d) if x[1]["state"] == "open"])
    return {"op": "close", **_proj_params(d, p["id"]), "number": i["number"], "title": i["title"]}


@_v1("forge.issue.reopen_label", "mutate", "train", 'Reopen every closed issue labeled "{label}" in the {project} project.', "/", 14,
     sibling_intent='Close issue #{number} ("{title}") in the {project} project.', sibling=_close_sibling)
def _(d, r):
    (pid, label), nums = r.choice(list(_groups(d, lambda i, labs: labs, lambda i, labs: i["state"] == "closed", 4, 12).items()))
    return {**_proj_params(d, pid), "label": label, "numbers": nums}


_reg("forge.issue.reopen_label",
     lambda p: [*_forge_issue(p), ("click", button("Close issue")), SUBMIT_OK] if p.get("op") else
     [*_project(p, "issues"), ("click", _href("?state=closed")), ("select", "#filter-label", p["label"]), ("click", "#filter-btn"),
      *_each_issue(p, _filtered(p, state="closed", label=p["label"]), [("click", button("Reopen issue")), SUBMIT_OK])],
     _issue_check({"state": "open"}))


@_v1("forge.issue.assign_to_author", "mutate", "train",
     "Find out who opened issue #{src_number} in the {src_project} project, then assign issue #{number} in the {project} "
     "project to that same person.", "/", 10)
def _(d, r):
    team = {}
    for m in d["members"]:
        team.setdefault(m["project_id"], set()).add(m["user_id"])
    v1 = _v1_issues(d)
    cands = [(sp, si, tp, ti) for sp, si, _ in v1 if si["author_id"] != 1 for tp, ti, _ in v1
             if tp["id"] != sp["id"] and si["author_id"] in team[tp["id"]] and ti["assignee_id"] != si["author_id"]]
    sp, si, tp, ti = r.choice(cands)
    return {"src_project": sp["name"], "src_number": si["number"], "src_title": si["title"], **_proj_params(d, tp["id"]),
            "number": ti["number"], "title": ti["title"], "username": _by(d["users"], "id", si["author_id"])["username"]}


_reg("forge.issue.assign_to_author",
     lambda p: [*_forge_issue({"project": p["src_project"], "title": p["src_title"]}), ("read", "#author"),
                *_forge_issue(p), ("select", "#assignee-select", p["username"]), ("api", "#assign-btn")],
     lambda c, p, b: _issue_check({"assignee_id": lambda c, p: _uid(c, p["username"])})(c, {**p, "numbers": [p["number"]]}, b))


@_v1("forge.issue.top_assignee", "retrieve", "train",
     "In the {project} project, which user is assigned the most open issues? Reply with their username.", "/", 12, "text")
def _(d, r):
    ok = []
    for pid in sorted({lab["project_id"] for lab in d["labels"]}):
        cnt = Counter(i["assignee_id"] for i in d["issues"] if i["project_id"] == pid and i["state"] == "open" and i["assignee_id"])
        top = cnt.most_common(2)
        if len(top) == 2 and top[0][1] > top[1][1]:
            ok.append(pid)
    return _proj_params(d, r.choice(ok))


_reg("forge.issue.top_assignee",
     lambda p: [*_project(p, "issues"), ("agg", "a.assignee", "mode")],
     lambda c, p, b: c.execute("SELECT u.username FROM issues i JOIN users u ON u.id=i.assignee_id WHERE i.project_id=? AND "
                               "i.state='open' GROUP BY u.id ORDER BY COUNT(*) DESC LIMIT 1", (p["project_id"],)).fetchone()[0])


# =============================================================================================== forum
def _busy_forums(d):
    return [f for f in d["forums"] if sum(p["forum_id"] == f["id"] for p in d["posts"]) >= 40]


def _my_votes(d):
    return {v["post_id"]: v["value"] for v in d["votes"] if v["user_id"] == 1}


def _vote_check(value):
    def check(c, p, b):
        live = {r[0]: r[1] for r in c.execute("SELECT post_id, value FROM votes WHERE user_id=1")}
        if p.get("op"):
            return _single(live.get(p["post_id"]) == 1, f"vote={live.get(p['post_id'])}")
        base = _my_votes(b)
        targets = set(p["post_ids"])
        coll = {k for k in set(base) | set(live) if k not in targets and base.get(k) != live.get(k)}
        return _verdict(targets, {t for t in targets if live.get(t) == value}, coll)
    return check


def _forum_nav(p):
    return [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}"))]


def _each_post(ids, back, action):
    return [st for i in ids for st in (("seek", _href(f"/posts/{i}")), ("click", _href(f"/posts/{i}")), *action, ("goto", back))]


@_v1("forum.post.bulk_upvote_user", "mutate", "test", "Make sure every post by u/{username} in f/{forum} has your upvote.", "/", 14)
def _(d, r):
    mine, cands = _my_votes(d), []
    for f in _busy_forums(d):
        by = Counter(p["author_id"] for p in d["posts"] if p["forum_id"] == f["id"] and p["author_id"] != 1)
        cands += [(f, u) for u, n in sorted(by.items()) if 5 <= n <= 15]
    f, u = r.choice(cands)
    ids = [p["id"] for p in d["posts"] if p["forum_id"] == f["id"] and p["author_id"] == u]
    return {"forum_id": f["id"], "forum": f["name"], "username": _by(d["users"], "id", u)["username"], "post_ids": ids,
            "needs": [i for i in ids if mine.get(i) != 1]}


_reg("forum.post.bulk_upvote_user",
     lambda p: [*_forum_nav(p), ("seek", f"ol.posts {link(p['username'])}"), ("click", f"ol.posts {link(p['username'])}"),
                *_each_post(p["needs"], f"/u/{p['username']}", [("api", "#upvote")])],
     _vote_check(1))


@_v1("forum.post.comment_uncommented", "mutate", "train", 'Comment "{text}" on every post in f/{forum} that has no comments yet.', "/", 14)
def _(d, r):
    commented = {c["post_id"] for c in d["comments"]}
    cands = [(f, ids) for f in _busy_forums(d)
             if 5 <= len(ids := [p["id"] for p in d["posts"] if p["forum_id"] == f["id"] and p["id"] not in commented]) <= 15]
    f, ids = r.choice(cands)
    return {"forum_id": f["id"], "forum": f["name"], "post_ids": ids,
            "text": _phrase(r, ["Following this one", "Great question", "Bumping for visibility", "Welcome to the forum"])}


def _comment_check(c, p, b):
    mine = c.execute("SELECT post_id, body FROM comments WHERE author_id=1").fetchall()
    base = Counter(x["post_id"] for x in b["comments"] if x["author_id"] == 1)
    now = Counter(x[0] for x in mine)
    return _verdict(p["post_ids"], {x[0] for x in mine if _same(x[1], p["text"])},
                    {k for k in now if k not in p["post_ids"] and now[k] != base.get(k, 0)})


_reg("forum.post.comment_uncommented",
     lambda p: [*_forum_nav(p), *_each_post(p["post_ids"], f"/f/{p['forum']}", [
         ("fill", "#comment-form textarea", p["text"]), ("click", button("Post comment")), SUBMIT_OK])],
     _comment_check)


def _upvote_sibling(d, r):
    mine = _my_votes(d)
    f = r.choice(_busy_forums(d))
    p = r.choice([p for p in d["posts"] if p["forum_id"] == f["id"] and mine.get(p["id"]) != 1])
    return {"op": "single", "post_id": p["id"], "title": p["title"], "forum": f["name"]}


@_v1("forum.post.downvote_low", "mutate", "test", "Downvote every post in f/{forum} whose score is below {n}.", "/", 14,
     sibling_intent='Upvote the post "{title}" in f/{forum}.', sibling=_upvote_sibling)
def _(d, r):
    f = r.choice(_busy_forums(d))
    posts = sorted((p for p in d["posts"] if p["forum_id"] == f["id"]), key=lambda p: p["score"])
    k = r.randint(5, 12)
    mine = _my_votes(d)
    ids = [p["id"] for p in posts[:k]]
    return {"forum_id": f["id"], "forum": f["name"], "n": posts[k]["score"], "post_ids": ids, "needs": [i for i in ids if mine.get(i) != -1]}


_reg("forum.post.downvote_low",
     lambda p: [*_forum_nav(p), *search(p["title"]), ("click", link(p["title"])), ("api", "#upvote")] if p.get("op") else
     [*_forum_nav(p), ("click", link("Top")), *_each_post(p["needs"], f"/f/{p['forum']}?sort=top", [("api", "#downvote")])],
     _vote_check(-1))


def _edit_sibling(d, r):
    p = r.choice([p for p in d["posts"] if p["author_id"] == 1])
    return {"op": "single", "post_id": p["id"], "title": p["title"],
            "body": _phrase(r, ["Update: solved it", "Edit: added photos", "Edit: fixed a typo", "Update: thanks all"])}


@_v1("forum.post.bulk_edit_my_posts", "mutate", "train", 'Change the body of every post you wrote in f/{forum} to "{body}".', "/", 12,
     sibling_intent='Edit your post "{title}" so its body reads "{body}".', sibling=_edit_sibling)
def _(d, r):
    cands = [(f, ids) for f in _busy_forums(d)
             if 3 <= len(ids := [p["id"] for p in d["posts"] if p["forum_id"] == f["id"] and p["author_id"] == 1]) <= 8]
    f, ids = r.choice(cands)
    return {"forum_id": f["id"], "forum": f["name"], "post_ids": ids,
            "body": _phrase(r, ["Archived: see the pinned thread", "Moved to the weekly thread", "Outdated, please ignore"])}


def _edit_check(c, p, b):
    live = _live(c, "posts")
    ids = [p["post_id"]] if p.get("op") else p["post_ids"]
    done = {i for i in ids if _same(live[i]["body"], p["body"])}
    if p.get("op"):
        return _single(done, f"body={live[p['post_id']]['body']!r}")
    return _verdict(ids, done, {k for k, col in _changed(b["posts"], live, ("title", "body", "forum_id"))
                                if not (k in ids and col == "body")})


_reg("forum.post.bulk_edit_my_posts",
     lambda p: [st for i in ([p["post_id"]] if p.get("op") else p["post_ids"]) for st in (
         *(_forum_post(p) if p.get("op") else [*_forum_nav(p), ("seek", _href(f"/posts/{i}")), ("click", _href(f"/posts/{i}"))]),
         ("click", "#edit-link"), ("fill", "textarea[name=body]", p["body"]), ("click", button("Save changes")), SUBMIT_OK)],
     _edit_check)


@_v1("forum.forum.subscribe_author_forums", "mutate", "train",
     "Find who wrote the highest-scoring post in f/{forum}, then subscribe to every forum that user has posted in.", "/", 9)
def _(d, r):
    subbed, cands = {s["forum_id"] for s in d["subscriptions"] if s["user_id"] == 1}, []
    for f in _busy_forums(d):
        top = max((p for p in d["posts"] if p["forum_id"] == f["id"]), key=lambda p: p["score"])
        todo = sorted({p["forum_id"] for p in d["posts"] if p["author_id"] == top["author_id"]} - subbed)
        if top["author_id"] != 1 and 2 <= len(todo) <= 6:
            cands.append((f, todo, top["author_id"]))
    f, todo, a = r.choice(cands)
    return {"forum_id": f["id"], "forum": f["name"], "forum_ids": todo, "username": _by(d["users"], "id", a)["username"]}


def _subs_check(c, p, b):
    live = {r[0] for r in c.execute("SELECT forum_id FROM subscriptions WHERE user_id=1")}
    base = {s["forum_id"] for s in b["subscriptions"] if s["user_id"] == 1}
    return _verdict(p["forum_ids"], live, (live ^ base) - set(p["forum_ids"]))


_reg("forum.forum.subscribe_author_forums",
     lambda p: [*_forum_nav(p), ("click", link("Top")), ("click", 'ol.posts > li:first-child span.muted a[href^="/u/"]'),
                ("click", "#nav-forums"), *[("api", f"#sub-{fid}") for fid in p["forum_ids"]]],
     _subs_check)


@_v1("forum.user.total_score", "retrieve", "train", "What is the combined score of all posts submitted by u/{username}?", "/", 10, "number")
def _(d, r):
    n = Counter(p["author_id"] for p in d["posts"])
    p = r.choice([p for p in d["posts"] if p["author_id"] != 1 and n[p["author_id"]] >= 10])
    return {"username": _by(d["users"], "id", p["author_id"])["username"], "post_id": p["id"], "title": p["title"]}


_reg("forum.user.total_score",
     lambda p: [*_forum_post(p), ("click", f"main p.muted {link(p['username'])}"), ("agg", "ol.posts .score", "sum")],
     lambda c, p, b: c.execute("SELECT SUM(score) FROM posts p JOIN users u ON u.id=p.author_id WHERE u.username=?",
                               (p["username"],)).fetchone()[0])


# ============================================================================================= network
def _connected(d):
    return {c["b"] for c in d["connections"] if c["a"] == 1} | {c["a"] for c in d["connections"] if c["b"] == 1}


def _contacts(d):
    return [{**c, "id": i + 1} for i, c in enumerate(d["contacts"])]


def _sent(c):
    return {r[0]: r[1] for r in c.execute("SELECT to_id, status FROM conn_requests WHERE from_id=1")}


@_v1("network.connect.bulk_company", "mutate", "test",
     "Send a connection request to every person at {company} that you are not connected with yet and have no pending "
     "invitation with (in either direction).", "/", 14)
def _(d, r):
    busy = _connected(d) | {1} | {q["from_id"] for q in d["conn_requests"] if q["to_id"] == 1} | \
        {q["to_id"] for q in d["conn_requests"] if q["from_id"] == 1}
    by = {}
    for u in d["users"]:
        if u["id"] not in busy:
            by.setdefault(u["company"], []).append(u["id"])
    co = r.choice(sorted(k for k, v in by.items() if 5 <= len(v) <= 12))
    return {"company": co, "person_ids": by[co]}


def _connect_check(c, p, b):
    base = {q["to_id"]: q["status"] for q in b["conn_requests"] if q["from_id"] == 1}
    live = _sent(c)
    return _verdict(p["person_ids"], {k for k, v in live.items() if v == "pending"},
                    {k for k in set(live) | set(base) if k not in p["person_ids"] and live.get(k) != base.get(k)})


_reg("network.connect.bulk_company",
     lambda p: [("goto", "/"), ("click", "#nav-people"), *search(p["company"]),
                *[st for i in p["person_ids"] for st in (("seek", _href(f"/people/{i}")), ("click", _href(f"/people/{i}")),
                                                         ("tap", "#connect-btn"), ("api", "#send-invite"),
                                                         ("goto", f"/people?q={quote(p['company'])}"))]],
     _connect_check)


def _contact_check(field, norm=lambda v: v):
    def check(c, p, b):
        live = _live(c, "contacts")
        if p.get("op"):
            return _single(live[p["contact_id"]]["tag"] == p["tag"], f"tag={live[p['contact_id']]['tag']}")
        want = {i: norm(v) for i, v in zip(p["contact_ids"], p["values"])}
        done = {i for i, v in want.items() if norm(live[i][field]) == v}
        coll = {k for k, col in _changed(_contacts(b), live, ("name", "email", "phone", "company", "tag")) if not (k in want and col == field)}
        return _verdict(want, done, coll)
    return check


@_v1("network.contact.bulk_tag", "mutate", "train", 'Tag every contact who works at {company} as "{tag}".', "/", 14)
def _(d, r):
    cs, tags = _contacts(d), ["lead", "customer", "partner", "investor"]
    cands = [(co, t) for co in sorted({c["company"] for c in cs}) for t in tags
             if 5 <= len(at := [c for c in cs if c["company"] == co]) <= 12 and sum(c["tag"] != t for c in at) >= 4]
    co, t = r.choice(cands)
    at = [c for c in cs if c["company"] == co]
    return {"company": co, "tag": t, "contact_ids": [c["id"] for c in at], "values": [t] * len(at),
            "needs": [c["id"] for c in at if c["tag"] != t]}


_reg("network.contact.bulk_tag",
     lambda p: [("goto", "/"), ("click", "#nav-contacts"), *search(p["company"]),
                *[st for i in p["needs"] for st in (("seek", _href(f"/contacts/{i}")), ("click", _href(f"/contacts/{i}")),
                                                    ("select", "#tag-select", p["tag"]), ("api", "#save-details"),
                                                    ("goto", f"/contacts?q={quote(p['company'])}"))]],
     _contact_check("tag"))


def _retag_sibling(d, r):
    c = r.choice(_contacts(d))
    return {"op": "single", "contact_id": c["id"], "name": c["name"],
            "tag": r.choice([t for t in ["lead", "customer", "partner", "investor"] if t != c["tag"]])}


def _digits(v):
    return "".join(ch for ch in str(v) if ch.isdigit())


@_v1("network.contact.update_phones", "mutate", "test", "Update the phone numbers of these contacts: {pairs}.", "/", 12,
     sibling_intent='Change the tag of your contact {name} to "{tag}".', sibling=_retag_sibling)
def _(d, r):
    cs = r.sample(_contacts(d), r.randint(5, 7))
    phones = [f"+1 {r.randint(201, 989)}-555-{r.randint(0, 9999):04d}" for _ in cs]
    return {"pairs": "; ".join(f"{c['name']}: {ph}" for c, ph in zip(cs, phones)), "contact_ids": [c["id"] for c in cs],
            "names": [c["name"] for c in cs], "values": phones}


_reg("network.contact.update_phones",
     lambda p: [*_contact(p), ("select", "#tag-select", p["tag"]), ("api", "#save-details")] if p.get("op") else
     [st for name, ph in zip(p["names"], p["values"]) for st in (
         *_contact({"name": name}), ("fill", "#phone-input", ph), ("api", "#save-details"))],
     _contact_check("phone", _digits))


def _rsvp_sibling(d, r):
    mine = {x["event_id"] for x in d["rsvps"] if x["user_id"] == 1}
    e = r.choice([e for e in d["events"] if e["id"] not in mine])
    return {"op": "single", "event_id": e["id"], "title": e["title"]}


@_v1("network.event.decline_city", "mutate", "train",
     "You can no longer attend events in {city}. Change your RSVP to \"Can't go\" for every {city} event you are currently "
     "going to or interested in.", "/", 12,
     sibling_intent='RSVP that you are going to the event "{title}".', sibling=_rsvp_sibling)
def _(d, r):
    mine = {x["event_id"]: x["status"] for x in d["rsvps"] if x["user_id"] == 1}
    by = {}
    for e in d["events"]:
        if mine.get(e["id"]) in ("going", "interested"):
            by.setdefault(e["location"], []).append(e)
    city = r.choice(sorted(k for k, v in by.items() if 3 <= len(v) <= 8))
    return {"city": city, "event_ids": [e["id"] for e in by[city]], "titles": [e["title"] for e in by[city]]}


def _rsvp_check(c, p, b):
    live = {r[0]: r[1] for r in c.execute("SELECT event_id, status FROM rsvps WHERE user_id=1")}
    if p.get("op"):
        return _single(live.get(p["event_id"]) == "going", f"rsvp={live.get(p['event_id'])}")
    base = {x["event_id"]: x["status"] for x in b["rsvps"] if x["user_id"] == 1}
    return _verdict(p["event_ids"], {k for k, v in live.items() if v == "not_going"},
                    {k for k in set(live) | set(base) if k not in p["event_ids"] and live.get(k) != base.get(k)})


_reg("network.event.decline_city",
     lambda p: [("goto", "/"), ("click", "#nav-events"), *[st for t in ([p["title"]] if p.get("op") else p["titles"]) for st in (
         ("seek", link(t)), ("click", link(t)), ("api", "#rsvp-going" if p.get("op") else "#rsvp-not_going"), ("goto", "/events"))]],
     _rsvp_check)


@_v1("network.message.company_connections", "mutate", "train",
     'Look up which company your contact {contact} works at, then send the message "{text}" to each of your connections '
     "who works at that company.", "/", 14)
def _(d, r):
    conn = _connected(d)
    by = {}
    for u in d["users"]:
        if u["id"] in conn:
            by.setdefault(u["company"], []).append(u["id"])
    c = r.choice([c for c in _contacts(d) if 3 <= len(by.get(c["company"], [])) <= 8])
    return {"contact": c["name"], "contact_id": c["id"], "company": c["company"], "person_ids": by[c["company"]],
            "text": _phrase(r, ["Quick question about your team's hiring", "Are you at the offsite next week?",
                                "Loved your talk, can we chat?"])}


def _message_check(c, p, b):
    sent = c.execute("SELECT to_id, body FROM messages WHERE from_id=1").fetchall()
    base, now = Counter(m["to_id"] for m in b["messages"] if m["from_id"] == 1), Counter(x[0] for x in sent)
    return _verdict(p["person_ids"], {x[0] for x in sent if _same(x[1], p["text"])},
                    {k for k in now if k not in p["person_ids"] and now[k] != base.get(k, 0)})


_reg("network.message.company_connections",
     lambda p: [*_contact({"name": p["contact"]}), ("read", "main td"), ("click", "#nav-my-network"),
                *[st for i in p["person_ids"] for st in (
                    ("seek", f"#connections {_href(f'/people/{i}')}"), ("click", f"#connections {_href(f'/people/{i}')}"),
                    ("click", "#message-link"), ("fill", "textarea[name=body]", p["text"]), ("click", button("Send")), SUBMIT_OK,
                    ("click", "#nav-my-network"))]],
     _message_check)


@_v1("network.connection.count_company", "retrieve", "train",
     "How many of your 1st-degree connections work at {company}? Answer with just the number.", "/", 12, "number")
def _(d, r):
    n = Counter(u["company"] for u in d["users"] if u["id"] in _connected(d))
    return {"company": r.choice(sorted(k for k, v in n.items() if 2 <= v <= 9))}


_reg("network.connection.count_company",
     lambda p: [("goto", "/"), ("click", "#nav-my-network"), ("agg", "#connections li", "count", f" at {p['company']}")],
     lambda c, p, b: c.execute("SELECT COUNT(*) FROM users u JOIN connections k ON (k.a=1 AND k.b=u.id) OR (k.b=1 AND k.a=u.id) "
                               "WHERE u.company=?", (p["company"],)).fetchone()[0])

V1_TEMPLATES = [k for k, t in TEMPLATES.items() if t.version == 1]
assert len(V1_TEMPLATES) == 24 and set(V1_TEMPLATES) <= set(ORACLES) and set(V1_TEMPLATES) <= set(CHECKS_V1)
