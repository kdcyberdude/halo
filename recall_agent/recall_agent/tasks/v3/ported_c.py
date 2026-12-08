"""DéjàWeb v3: templates adapted from ideas in existing web-agent benchmarks (see ops/audit/tasks/LOOP_BRIEF.md). No site code here: uses existing v2+v3 site data and routes.

Module ported_c: AssistantBench (computed answers over many pages), BrowseComp ("the one item that satisfies many
conditions", every condition needed), Mind2Web/Online-Mind2Web and REAL (cross-site lookups a person really does).
All templates are retrieve tasks graded on the answer alone (no write may happen). Their hard part survives the
"script the site's API" strategy: the facts live on detail pages of many records (profiles, orders, user pages), the
obvious list view or search only covers part of the truth (people search only matches current employers, the orders
list shows the customer, not where the order was shipped), and the answer needs a join or date arithmetic.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from datetime import date, timedelta

from ..v2 import ENDPOINTS as ENDPOINTS_V2, V3, G, _reg, _v2
from ...sites import server
from ...sites.server import site_data

# helpers copied from tasks/v3/cross.py (that module is another agent's; copying keeps this one stable)


def _seed_of(d) -> tuple[int, int]:
    for (_, seed, ver), (data, _) in list(server._seed_cache.items()):
        if data is d:
            return seed, ver
    raise RuntimeError("cross-site sampler got data that is not a cached site_data() result")


def _other(d, site: str) -> dict:
    seed, ver = _seed_of(d)
    return site_data(site, seed, ver)


def _net_people(n) -> dict[str, dict]:
    """LinkUp profiles by full name (names are unique on LinkUp), without you (id 1)."""
    return {u["name"]: u for u in n["users"] if u["id"] != 1}


def _money(x: float) -> str:
    return f"${x:,.2f}"


def _pick(r, cands, key=lambda c: 0, slack=0):
    if not cands:
        raise IndexError("no candidate")
    best = min(key(c) for c in cands)
    return r.choice([c for c in cands if key(c) <= best + slack])


def _on(day: str) -> str:
    x = date.fromisoformat(day)
    return f"{x:%B} {x.day}, {x.year}"

V3_PC: dict[str, dict] = {}  # template id -> {"levers", "ideal_turns", "plan", "source"}
TODAY = "2026-12-04"


def _meta(tid, levers, ideal, plan, source):
    V3_PC[tid] = {"levers": levers, "ideal_turns": ideal, "plan": plan, "source": source}
    V3[tid].update(ideal_turns=ideal, plan=plan, tier="v3")


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _answer_steps(start, text):
    return [("goto", start), ("answer", text)]


# ===================================================================== 1. LinkUp: former colleagues (AssistantBench)
WHO = {"": "", "otw": " who are open to work right now", "new": " who are not among my connections yet"}


def _overlaps(d, company, start, end):
    """{user_id: True if a stint at `company` shares at least one day with [start, end]; False if the closest stint
    misses it by 31 days or less (an ambiguous near miss)}, for everyone but you."""
    out = {}
    for x in d["experience"]:
        if x["user_id"] == 1 or x["company"] != company:
            continue
        s, e = _d(x["start"]), _d(x["end"] or TODAY)
        if s <= end and e >= start:
            out[x["user_id"]] = True
        elif (start - e).days <= 31 and (s - end).days <= 31:
            out.setdefault(x["user_id"], False)
    return out


def _and(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


FC_MIN = 10  # scale: the count floor. Preferred: all my previous employers at once (25-48 people on most seeds); one
# employer (11-28) and smaller counts only keep sparse sibling seeds samplable


@_v2("network.v3.pc_former_colleagues", "retrieve", "train",
     "ported_c: AssistantBench-style computed count over many profile pages (own wording)",
     "How many people on LinkUp{who} were my colleagues at {scope}? A colleague is anyone whose time at that company "
     "overlapped my own time there by at least one day, going by the Experience sections of their profiles and mine "
     "(my dates are on my profile), whether or not they still work there.{once} Give the number.", "/", 16,
     answer_type="number",
     targets="a count of 10-48 people over my previous employers (each read from ~500 profile pages); "
             "most have left those companies (people search only matches current employers)",
     site="network", version=3)
def _(d, r, feasible):
    conn = {c["b"] for c in d["connections"] if c["a"] == 1} | {c["a"] for c in d["connections"] if c["b"] == 1}
    otw = {x["user_id"] for x in d["profile_meta"] if x["open_to_work"]}
    users = {u["id"]: u for u in d["users"]}
    past = sorted((x for x in d["experience"] if x["user_id"] == 1 and x["end"]), key=lambda x: x["start"])
    hits = {e["company"]: {u for u, ok in _overlaps(d, e["company"], _d(e["start"]), _d(e["end"])).items() if ok} for e in past}
    scopes = [(e["company"],) for e in past] + ([tuple(e["company"] for e in past)] if len(past) >= 2 else [])
    cands = []
    for cos in scopes:
        hit = set().union(*(hits[c] for c in cos))
        for who, keep in (("", lambda u: True), ("otw", lambda u: u in otw), ("new", lambda u: u not in conn)):
            sel = sorted(u for u in hit if keep(u))
            left = [u for u in sel if users[u]["company"] not in cos]
            tier = (len(cos) < len(past)) + 2 * (len(sel) < FC_MIN)
            if 2 <= len(sel) <= 60 and len(left) >= 1:
                cands.append((cos, who, sel, tier))
    cos, who, sel, _ = _pick(r, cands, key=lambda c: c[3])
    many = len(cos) > 1
    return {"scope": (f"either of my two previous employers, {_and(list(cos))}" if len(cos) == 2 else
                      f"any of my previous employers, {_and(list(cos))}" if many else f"my previous employer {cos[0]}"),
            "who": WHO[who], "once": " Count each person once, even if they overlapped with me at more than one of "
                                    "those companies." if many else "",
            "companies": list(cos), "who_key": who, "people": sel,
            "_g": G(True, answer=len(sel), answer_type="number")}


_reg("network.v3.pc_former_colleagues", lambda p: _answer_steps("/people", str(p["_g"]["answer"])))
_meta("network.v3.pc_former_colleagues", "H2 H3 H6", 6,
      "lookup; my own profile (my dates at each company); every profile's Experience (people list pages + one profile "
      "per person, ~500, scripted); overlaps per company, each person once; count; done", "AssistantBench")


# ============================================================ 2. Shop: units delivered to a region (AssistantBench)
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November"]
# sales regions over the shop's ship-to cities (sites/base.CITIES); the intent names every city, so no geography is needed
REGIONS = [("the US", ("Austin", "Boston", "Chicago", "Denver", "Seattle")), ("Canada", ("Montreal", "Toronto")),
           ("Spain and Portugal", ("Lisbon", "Madrid", "Porto", "Valencia")),
           ("Central Europe", ("Berlin", "Prague", "Warsaw", "Zurich")), ("Africa", ("Cairo", "Lagos", "Nairobi")),
           ("Asia-Pacific", ("Melbourne", "Osaka", "Seoul"))]
CU_ORDERS = ((15, 45), (8, 45), (2, 60))  # scale tiers (orders counted); the last keeps sparse sibling seeds samplable


def _city_index(d):
    """Per order: {category: (units ordered, units net of credit memos)}; and the orders by id."""
    pcat = {p["id"]: p["category"] for p in d["products"]}
    memo_order = {m["id"]: m["order_id"] for m in d["creditmemos"]}
    refunded = Counter()
    for x in d["creditmemo_items"]:
        refunded[(memo_order[x["memo_id"]], x["product_id"])] += x["qty"]
    qty = Counter()
    for it in d["order_items"]:
        qty[(it["order_id"], it["product_id"])] += it["qty"]
    per = {}
    for (oid, pid), q in qty.items():
        g, n = per.setdefault(oid, {}).get(pcat[pid], (0, 0))
        per[oid][pcat[pid]] = (g + q, n + q - refunded[(oid, pid)])
    return per, sorted(set(pcat.values()))


def _city_list(cities):
    return ", ".join(cities[:-1]) + " or " + cities[-1]


@_v2("shop.v3.pc_city_units", "retrieve", "train",
     "ported_c: AssistantBench-style computed quantity (order pages x product catalog x credit memos; own wording)",
     "For our regional sales report: how many units of {cat} products did we deliver to {region} on completed orders "
     "placed from {lo_text} through {hi_text} 2026? That means orders shipped to an address in {city_list}. Count by "
     "the address each order was shipped to, and leave out any units we refunded afterwards on a credit memo. Give the "
     "number.", "/admin", 16, answer_type="number",
     targets="a unit count over 15-45 orders (out of 100-300 complete orders in the window, each order page read for "
             "its ship-to city and memos); orders of customers who live in the region but shipped elsewhere (and the "
             "reverse), other statuses and refunded units as traps", site="shop", version=3)
def _(d, r, feasible):
    cust = {c["id"]: c for c in d["customers"]}
    per, cats = _city_index(d)
    present = {o["ship_city"] for o in d["orders"] if o["ship_city"]}
    regions = [(name, tuple(c for c in cs if c in present)) for name, cs in REGIONS]
    regions = [(name, cs) for name, cs in regions if len(cs) >= 2]
    cands = []
    for a in range(len(MONTHS)):
        for b in range(a + 1, min(a + 7, len(MONTHS))):
            lo, hi = f"2026-{a + 1:02d}-01", (date(2026, b + 2, 1) - timedelta(days=1)).isoformat()
            window = [o for o in d["orders"] if lo <= o["created"] <= hi]
            for cat in cats:
                with_cat = [o for o in window if cat in per.get(o["id"], {})]
                for name, cities in regions:
                    used = [o for o in with_cat if o["status"] == "complete" and o["ship_city"] in cities]
                    tier = next((i for i, (x, y) in enumerate(CU_ORDERS) if x <= len(used) <= y), None)
                    if tier is None:
                        continue
                    units = sum(per[o["id"]][cat][1] for o in used)
                    full = sum(per[o["id"]][cat][0] for o in used)
                    # traps: a complete order with cat items by a customer living in the region but shipped elsewhere
                    # (or the reverse), an open/canceled order shipped there, and refunded units
                    trap = any(o["status"] == "complete" and (cust[o["customer_id"]]["city"] in cities) != (o["ship_city"] in cities)
                               for o in with_cat)
                    other = any(o["status"] != "complete" and o["ship_city"] in cities for o in with_cat)
                    miss = (not trap) * 2 + (not other) + (full == units)
                    cands.append((cat, name, cities, a, b, lo, hi, units, sorted(o["id"] for o in used), 10 * tier + miss))
    cat, name, cities, a, b, lo, hi, units, used, _ = _pick(r, cands, key=lambda c: c[9])
    return {"cat": cat, "region": name, "city_list": _city_list(list(cities)), "cities": list(cities), "lo": lo, "hi": hi,
            "lo_text": MONTHS[a], "hi_text": MONTHS[b], "order_ids": used,
            "_g": G(True, answer=units, answer_type="number")}


_reg("shop.v3.pc_city_units", lambda p: _answer_steps("/admin/reports/ordered", str(p["_g"]["answer"])))
_meta("shop.v3.pc_city_units", "H2 H3 H6", 6,
      "lookup; ordered-products report (complete, date range; all pages, scripted); product catalog filtered by "
      "category; each candidate order's page (ship-to city, credit memos; 100-300 pages, scripted); the sum; done",
      "AssistantBench")


# ======================================================== 3. Shop x LinkUp: job changers' orders (REAL / Mind2Web)
ORDER_SETS = [("completed", ("complete",)), ("open (pending or processing)", ("pending", "processing"))]
JC_CUSTOMERS = ((10, 25), (6, 25), (2, 30))  # scale tiers (customer accounts with orders); the last keeps sparse sibling seeds samplable


@_v2("cross.v3.pc_job_changers", "retrieve", "test",
     "ported_c: REAL / Online-Mind2Web-style cross-site lookup (shop orders x LinkUp Experience; own wording)",
     "Our sales team wants to follow up with customers who changed jobs. What is the combined value of the "
     "{which} shop orders placed in 2026 by customers whose current position on LinkUp started on or after {since_text}? "
     "Match customers to LinkUp profiles by full name (people who only appear in my LinkUp Contacts don't count) and use "
     "the start date of the current (present) entry in their Experience section. If a person has more than one "
     "shop account, count the orders of all of them. Use the orders' grand totals (ignore any later refunds).", "/admin", 16, answer_type="number",
     extra_sites=("network",),
     targets="a money total over 10-25 customer accounts (15-60 orders; every one of ~320 shop customers looked up on "
             "LinkUp); customers whose current job started just before the date, and their other-status orders, as traps",
     site="shop", version=3)
def _(d, r, feasible):
    n = _other(d, "network")
    people = _net_people(n)
    cur = {}
    for x in n["experience"]:
        if not x["end"]:
            cur[x["user_id"]] = max(cur.get(x["user_id"], ""), x["start"])
    # every shop account whose name matches a LinkUp profile counts (two accounts with one name are one person)
    linked = [c for c in d["customers"] if c["name"] in people and people[c["name"]]["id"] in cur]
    start = {c["id"]: _d(cur[people[c["name"]]["id"]]) for c in linked}
    cands = []
    for y in range(2014, 2026):
        for m in range(1, 13):
            since = date(y, m, 1)
            if since > date(2026, 10, 1) or any(abs((s - since).days) <= 20 for s in start.values()):
                continue
            new = {c["id"] for c in linked if start[c["id"]] >= since}
            for which, sts in ORDER_SETS:
                os = [o for o in d["orders"] if o["customer_id"] in new and o["status"] in sts and o["created"] >= "2026-01-01"]
                k = len({o["customer_id"] for o in os})
                tier = next((i for i, (lo, hi) in enumerate(JC_CUSTOMERS) if lo <= k <= hi), None)
                if tier is None:
                    continue
                old = [c for c in linked if start[c["id"]] < since and any(o["customer_id"] == c["id"] and o["status"] in sts
                                                                           for o in d["orders"])]
                cands.append((which, since, os, 10 * tier + (not old)))
    which, since, os, _ = _pick(r, cands, key=lambda c: c[3])
    total = round(sum(o["total"] for o in os), 2)
    return {"which": which, "since": since.isoformat(), "since_text": _on(since.isoformat()),
            "order_ids": sorted(o["id"] for o in os), "_g": G(True, answer=total, answer_type="number")}


_reg("cross.v3.pc_job_changers", lambda p: _answer_steps("/admin/customers", _money(p["_g"]["answer"])))
_meta("cross.v3.pc_job_changers", "H2 H3 H6", 6,
      "lookup; shop customers (all pages, scripted); LinkUp people search per customer name + profile Experience "
      "(scripted); the matching customers' orders (status, date, total); the sum; done", "REAL / Online-Mind2Web")


# ===================================================================== 4. Forum: the member (BrowseComp)
def _forum_features(fo):
    forums = {f["id"]: f["name"] for f in fo["forums"]}
    mods = {m["user_id"] for m in fo["moderators"]}
    posted, removed, commented, top = {}, {}, {}, Counter()
    post_forum = {p["id"]: p["forum_id"] for p in fo["posts"]}
    for p in fo["posts"]:
        posted.setdefault(p["author_id"], set()).add(forums[p["forum_id"]])
        if p["status"] == "removed":
            removed.setdefault(p["author_id"], set()).add(forums[p["forum_id"]])
        top[p["author_id"]] = max(top[p["author_id"]], p["score"])
    for c in fo["comments"]:
        commented.setdefault(c["author_id"], set()).add(forums[post_forum[c["post_id"]]])
    users = [u for u in fo["users"] if u["id"] != 1 and u["id"] not in mods]
    return users, posted, removed, commented, top, sorted(forums.values())


def _conds(u, posted, removed, commented, top, fnames, r):
    """Every fact about u a clue can state: (kind, value, test)."""
    uid = u["id"]
    out = [("joined", u["joined"][:4], lambda v: v["joined"][:4] == u["joined"][:4])]
    for f in sorted(posted.get(uid, ())):
        out.append(("posted", f, lambda v, f=f: f in posted.get(v["id"], ())))
    for f in sorted(removed.get(uid, ())):
        out.append(("removed", f, lambda v, f=f: f in removed.get(v["id"], ())))
    for f in sorted(commented.get(uid, ())):
        if f not in posted.get(uid, ()):
            out.append(("commented_only", f, lambda v, f=f: f in commented.get(v["id"], ()) and f not in posted.get(v["id"], ())))
    for f in fnames:
        if f not in posted.get(uid, ()) and f not in commented.get(uid, ()):
            out.append(("never", f, lambda v, f=f: f not in posted.get(v["id"], ()) and f not in commented.get(v["id"], ())))
    t = top[uid]
    if t >= 20:
        lo = t // 10 * 10
        out.append(("top", lo, lambda v, lo=lo: top[v["id"]] >= lo))
    return out


CLUE = {"joined": "they joined the forum in {v}", "posted": "they have submitted at least one post to f/{v}",
        "removed": "one of their posts in f/{v} was removed by the moderators",
        "commented_only": "they have commented in f/{v} but never submitted a post there",
        "never": "they have never posted or commented in f/{v}",
        "top": "their best-scoring submission has a score of at least {v}"}


@_v2("forum.v3.pc_needle_member", "retrieve", "test",
     "ported_c: BrowseComp-style 'the one item satisfying many conditions' (own wording)",
     "I'm trying to find a member of this forum whose username I forgot. Here is what I remember: {clues}. Moderators "
     "are not it. What is their username?", "/", 14, answer_type="set",
     targets="exactly one member; for every clue, other members match all the other clues", site="forum", version=3)
def _(d, r, feasible):
    users, posted, removed, commented, top, fnames = _forum_features(d)
    order = list(users)
    r.shuffle(order)
    for u in order:
        cs = _conds(u, posted, removed, commented, top, fnames, r)
        kinds = Counter(k for k, _, _ in cs)
        if len(cs) < 4 or not kinds["removed"] and not kinds["commented_only"]:
            continue
        for _ in range(40):
            pick = r.sample(cs, r.choice((4, 5)) if len(cs) >= 5 else 4)
            if len({k for k, _, _ in pick}) < 3 or sum(k == "never" for k, _, _ in pick) > 1:
                continue
            match = [v for v in users if all(t(v) for _, _, t in pick)]
            if [v["id"] for v in match] != [u["id"]]:
                continue
            # every clue is needed: without it, someone else would match too
            if all(len([v for v in users if all(t(v) for j, (_, _, t) in enumerate(pick) if j != i)]) >= 2
                   for i in range(len(pick))):
                clues = [CLUE[k].format(v=v) for k, v, _ in pick]
                return {"clues": "; ".join(clues), "clue_list": clues, "user": u["username"],
                        "_g": G(True, answer=[u["username"]], answer_type="set",
                                universe=[None, "SELECT username FROM users"])}
    raise IndexError("no unique member")


_reg("forum.v3.pc_needle_member", lambda p: _answer_steps("/forums", p["user"]))
_meta("forum.v3.pc_needle_member", "H2 H3", 5,
      "lookup; the forums' listings (authors) or each member's page (joined, submissions with [removed] tags) and "
      "comments page; filter by every clue; done", "BrowseComp")


# ===================================================================== 5. Shop: the product (BrowseComp)
def _product_facts(d):
    pcat = {p["id"]: p for p in d["products"]}
    orders = {o["id"]: o for o in d["orders"]}
    cities, months, reasons, stars = {}, {}, {}, {}
    for it in d["order_items"]:
        o = orders[it["order_id"]]
        cities.setdefault(it["product_id"], set()).add(o["ship_city"])
        months.setdefault(it["product_id"], set()).add(int(o["created"][5:7]))
    for x in d["returns"]:
        reasons.setdefault(x["product_id"], set()).add(x["reason"])
    for x in d["reviews"]:
        stars.setdefault(x["product_id"], set()).add(x["rating"])
    return pcat, cities, months, reasons, stars


PCLUE = {"cat": "it's in our {v} category", "city": "it was on at least one order shipped to an address in {v} (any order status)",
         "month": "it was on at least one order placed in {v} 2026 (any order status)", "reason": 'a customer asked to return it with the reason "{v}"',
         "star": "it has a {v}-star review (any review status)", "nostar": "it has no {v}-star review (any review status)",
         "under": "its regular price is under ${v}", "over": "its regular price is over ${v}"}


@_v2("shop.v3.pc_needle_product", "retrieve", "train",
     "ported_c: BrowseComp-style 'the one item satisfying many conditions' (catalog x orders x returns x reviews; own wording)",
     "A customer called about one of our products but couldn't remember its name. From the call: {clues}. Which product "
     "is it? Give its SKU.", "/admin", 14, answer_type="set",
     targets="exactly one SKU; for every clue, other products match all the other clues", site="shop", version=3)
def _(d, r, feasible):
    pcat, cities, months, reasons, stars = _product_facts(d)
    prods = [p for p in d["products"] if p["id"] in cities]  # disabled products too: "one of our products"
    live = {p["id"] for p in prods if p["enabled"]}

    def facts(p):
        pid = p["id"]
        out = [("cat", p["category"], lambda q: q["category"] == p["category"])]
        out += [("city", c, lambda q, c=c: c in cities.get(q["id"], ())) for c in sorted(cities.get(pid, ()))]
        out += [("month", m, lambda q, m=m: m in months.get(q["id"], ())) for m in sorted(months.get(pid, ())) if m <= 11]
        out += [("reason", x, lambda q, x=x: x in reasons.get(q["id"], ())) for x in sorted(reasons.get(pid, ()))]
        out += [("star", s, lambda q, s=s: s in stars.get(q["id"], ())) for s in sorted(stars.get(pid, ()))]
        out += [("nostar", s, lambda q, s=s: s not in stars.get(q["id"], ())) for s in (1, 5) if s not in stars.get(pid, ())]
        hi = (int(p["price"]) // 20 + 1) * 20
        lo = int(p["price"]) // 20 * 20
        out.append(("under", hi, lambda q, hi=hi: q["price"] < hi))
        if lo >= 20:
            out.append(("over", lo, lambda q, lo=lo: q["price"] > lo))
        return out

    order = list(prods)
    r.shuffle(order)
    for p in order:
        if p["id"] not in live:
            continue
        fs = facts(p)
        if not reasons.get(p["id"]) or not stars.get(p["id"]):
            continue
        for t in range(200):
            pick = r.sample(fs, 5 if len(fs) >= 5 else 4)
            kinds = [k for k, _, _ in pick]
            if len(set(kinds)) < len(pick) or ("under" in kinds and "over" in kinds):
                continue
            match = [q for q in prods if all(t(q) for _, _, t in pick)]
            if [q["id"] for q in match] != [p["id"]]:
                continue
            # no shortcut: no single clue narrows the catalog below 8 products, no pair of clues below 3
            # and no three clues together leave fewer than 3 candidates, so no short list makes a lucky guess likely
            if any(len([q for q in prods if t(q)]) < 8 for _, _, t in pick) or \
                    any(len([q for q in prods if all(t(q) for _, _, t in sub)]) < 3
                        for sub in combinations(pick, 2)) or \
                    any(len([q for q in prods if all(t(q) for _, _, t in sub)]) < 3
                        for sub in combinations(pick, 3) if len(pick) == 5):
                continue
            if all(len([q for q in prods if all(t(q) for j, (_, _, t) in enumerate(pick) if j != i)]) >= 2
                   for i in range(len(pick))):
                clues = [PCLUE[k].format(v=MONTHS[v - 1] if k == "month" else v) for k, v, _ in pick]
                return {"clues": "; ".join(clues), "clue_list": clues, "sku": p["sku"],
                        "_g": G(True, answer=[p["sku"]], answer_type="set", universe=[None, "SELECT sku FROM products"])}
    raise IndexError("no unique product")


_reg("shop.v3.pc_needle_product", lambda p: _answer_steps("/admin/products", p["sku"]))
_meta("shop.v3.pc_needle_product", "H2 H3", 5,
      "lookup; returns list (reason filter); the candidates' product pages (price, reviews) and the ordered-products "
      "report / order pages (ship-to city, month); filter by every clue; done", "BrowseComp")


# ===================================================================== 6. Forge: the merge request (BrowseComp)
MCLUE = {"opened": "it is still open", "merged": "it has been merged", "closed": "it was closed without being merged",
         "draft": "it is marked as a draft", "dir": "it changes at least one file in {v}/",
         "stale": "@{v} approved it, but that approval was reset by newer commits",
         "fresh": "@{v} has approved its latest commit", "thread": "@{v} has an unresolved thread on it",
         "pipeline": "the latest pipeline of its source branch has the status {v}",
         "month": "it was opened in {v} 2026", "conflicts": "it has merge conflicts", "target": "it targets {v}"}


def _mr_facts(f, m):
    users = {u["id"]: u["username"] for u in f["users"]}
    files = [x["path"] for x in f["mr_files"] if x["mr_id"] == m["id"]]
    pls = [p for p in f["pipelines"] if p["project_id"] == m["project_id"] and p["ref"] == m["source_branch"]]
    out = [(m["state"], None)]
    out += [("dir", x) for x in sorted({p.rsplit("/", 1)[0] for p in files if "/" in p})]
    for a in f["mr_approvals"]:
        if a["mr_id"] == m["id"]:
            out.append(("fresh" if a["sha"] == m["head_sha"] else "stale", users[a["user_id"]]))
    out += [("thread", users[t["author_id"]]) for t in f["mr_threads"] if t["mr_id"] == m["id"] and not t["resolved"]]
    if pls:
        out.append(("pipeline", max(pls, key=lambda p: p["id"])["status"]))
    out.append(("month", MONTHS[int(m["created"][5:7]) - 1] if int(m["created"][5:7]) <= 11 else "December"))
    if m["draft"]:
        out.append(("draft", None))
    if m["has_conflicts"]:
        out.append(("conflicts", None))
    if m["target_branch"] != "main":
        out.append(("target", m["target_branch"]))
    return sorted(set(out), key=str)


@_v2("forge.v3.pc_needle_mr", "retrieve", "train",
     "ported_c: BrowseComp-style 'the one item satisfying many conditions' over merge requests of four repos (own wording)",
     "There's a merge request in one of the {repos} repos that I need to follow up on, but I can't find it again. What "
     "I remember: {clues}. Who opened it? Give their username.", "/", 14, answer_type="set",
     targets="exactly one merge request across four repos; for every clue, other merge requests match all the others",
     site="forge", version=3)
def _(d, r, feasible):
    users = {u["id"]: u["username"] for u in d["users"]}
    pids = sorted({m["project_id"] for m in d["merge_requests"]})
    pname = {p["id"]: p["name"] for p in d["projects"]}
    mrs = [m for m in d["merge_requests"] if m["project_id"] in pids]
    facts = {m["id"]: set(_mr_facts(d, m)) for m in mrs}
    order = list(mrs)
    r.shuffle(order)
    for strict, m in [(True, m) for m in order] + [(False, m) for m in order]:  # 2nd pass: 5 clues, any kinds
        fs = sorted(facts[m["id"]], key=str)
        if len(fs) < 5 or strict and not any(k in ("stale", "thread", "fresh") for k, _ in fs):
            continue
        for _ in range(60 if strict else 150):
            pick = r.sample(fs, 4 if strict else r.choice((4, 5)))
            kinds = [k for k, _ in pick]
            if len(set(kinds)) < 3 or strict and not set(kinds) & {"stale", "thread", "fresh", "pipeline"}:
                continue
            match = [x for x in mrs if set(pick) <= facts[x["id"]]]
            if [x["id"] for x in match] != [m["id"]]:
                continue
            if all(len([x for x in mrs if set(pick[:i] + pick[i + 1:]) <= facts[x["id"]]]) >= 2 for i in range(len(pick))):
                clues = [MCLUE[k].format(v=v) for k, v in pick]
                return {"repos": ", ".join(pname[p] for p in pids[:-1]) + " and " + pname[pids[-1]], "clues": "; ".join(clues),
                        "clue_list": clues, "mr": [m["project_id"], m["iid"]], "author": users[m["author_id"]],
                        "_g": G(True, answer=[users[m["author_id"]]], answer_type="set",
                                universe=[None, "SELECT username FROM users"])}
    raise IndexError("no unique merge request")


_reg("forge.v3.pc_needle_mr", lambda p: _answer_steps(f"/projects/{p['mr'][0]}/merge_requests/{p['mr'][1]}", p["author"]))
_meta("forge.v3.pc_needle_mr", "H2 H3", 5,
      "lookup; each repo's merge request lists (all states); every candidate's page (files, approvals by commit, "
      "threads, pipeline); filter by every clue; done", "BrowseComp")


# ======================================================== 7. LinkUp: hires from no-poach companies (Mind2Web / REAL)
NP_PEOPLE = ((12, 30), (8, 30), (2, 30))  # scale tiers (people to count); the last keeps sparse sibling seeds samplable


@_v2("network.v3.pc_nopoach_hires", "retrieve", "train",
     "ported_c: Online-Mind2Web / REAL-style compliance lookup (hires list x profiles x no-poach list; own wording)",
     "Compliance check: how many of the people we hired with a start date from {m1} through {m2} 2026 have ever worked at "
     "a company on our no-poach list? Go by the Experience section of each hire's LinkUp profile (past and present "
     "entries both count; the Hires page lists names, so look each hire up on LinkUp). Give the number.", "/", 16, answer_type="number",
     targets="a count of 12-30 people out of 40-115 hires in the window (one people search + profile each); hires with "
             "no-poach entries just outside the window as traps",
     site="network", version=3)
def _(d, r, feasible):
    co = {c["id"]: c["name"] for c in d["companies"]}
    my = next(c["id"] for c in d["companies"] if c["name"] == d["users"][0]["company"])
    jobs = {j["id"]: j for j in d["jobs"]}
    banned = {co[x["company_id"]] for x in d["no_poach"]}
    hires = [a for a in d["applications"] if a["stage"] == "Hired" and jobs[a["job_id"]]["company_id"] == my and a["start_date"]]
    tainted = {e["user_id"] for e in d["experience"] if e["company"] in banned}
    cands = []
    for a in range(11):
        for b in range(a + 2, 11):
            lo, hi = f"2026-{a + 1:02d}-01", (date(2026, b + 2, 1) - timedelta(days=1)).isoformat()
            inn = [h for h in hires if lo <= h["start_date"] <= hi]
            who = sorted({h["user_id"] for h in inn if h["user_id"] in tainted})  # people, not applications
            out = any(h["user_id"] in tainted and h["user_id"] not in who for h in hires)
            tier = next((i for i, (x, y) in enumerate(NP_PEOPLE) if x <= len(who) <= y), None)
            if tier is not None and len({h["user_id"] for h in inn}) >= 3 * len(who):
                cands.append((a, b, who, 10 * tier + (not out)))
    a, b, who, _ = _pick(r, cands, key=lambda c: c[3])
    return {"m1": MONTHS[a], "m2": MONTHS[b], "people": who, "_g": G(True, answer=len(who), answer_type="number")}


_reg("network.v3.pc_nopoach_hires", lambda p: _answer_steps("/hiring/hires", str(p["_g"]["answer"])))
_meta("network.v3.pc_nopoach_hires", "H2 H3 H6", 6,
      "lookup; Hiring > Hires (all pages, start dates; scripted); Hiring > No-poach list; one people search + profile per "
      "hire in the window (40-115, scripted; Experience); count; done", "Online-Mind2Web / REAL")


# Mutating endpoints each oracle hits ("site METHOD path"), as in v2.ENDPOINTS: none (retrieve only).
ENDPOINTS = {tid: set() for tid in V3_PC}
PC_IDS = sorted(ENDPOINTS)
ENDPOINTS_V2.update(ENDPOINTS)
