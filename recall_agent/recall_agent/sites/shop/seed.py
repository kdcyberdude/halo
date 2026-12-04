from datetime import date, timedelta
from random import Random

from ..base import CITIES, FIRST, LAST, PASSWORD, WORDS, unique

SCHEMA = """
CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT, name TEXT);
CREATE TABLE products(id INTEGER PRIMARY KEY, sku TEXT UNIQUE, name TEXT UNIQUE, category TEXT, price REAL,
  stock INTEGER, enabled INTEGER, description TEXT);
CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, email TEXT, city TEXT, grp TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, total REAL, created TEXT);
CREATE TABLE order_items(id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, qty INTEGER, price REAL);
CREATE TABLE order_comments(id INTEGER PRIMARY KEY, order_id INTEGER, body TEXT, created TEXT);
CREATE TABLE coupons(id INTEGER PRIMARY KEY, code TEXT UNIQUE, discount INTEGER, active INTEGER);
CREATE TABLE reviews(id INTEGER PRIMARY KEY, product_id INTEGER, user_id INTEGER, author TEXT, rating INTEGER, body TEXT);
CREATE TABLE cart(id INTEGER PRIMARY KEY, user_id INTEGER, product_id INTEGER, qty INTEGER);
"""
ADJ = "Classic Urban Alpine Coastal Nordic Vintage Compact Deluxe Everyday Trail Studio Midnight Summit Breeze".split()
MATERIAL = "Cotton Leather Bamboo Steel Wool Linen Canvas Ceramic Oak Denim Merino Copper".split()
NOUN = {"Apparel": "Hoodie Jacket Tee Scarf Beanie Jogger".split(),
        "Home": "Mug Lamp Planter Throw Vase Tray".split(),
        "Outdoor": "Backpack Bottle Hammock Lantern Daypack".split(),
        "Accessories": "Wallet Watch Belt Tote Keyring".split()}
STATUSES = ["pending", "processing", "complete", "complete", "canceled"]


def build(seed: int) -> dict:
    r = Random(f"shop:{seed}")
    users = [{"id": 1, "username": "admin", "password": PASSWORD, "name": f"{r.choice(FIRST)} {r.choice(LAST)}"}]
    cats = list(NOUN)
    def product():
        c = r.choice(cats)
        return f"{r.choice(ADJ)} {r.choice(MATERIAL)} {r.choice(NOUN[c])}", c  # nouns are disjoint per category
    names = unique(r, product, 48)
    skus = unique(r, lambda: f"{r.choice('ABCDEFGHJKMNPRSTW')}{r.choice('ABCDEFGHJKMNPRSTW')}-{r.randint(1000, 9999)}", len(names))
    products = [{"id": i + 1, "sku": skus[i], "name": n, "category": c, "price": round(r.uniform(6, 240), 2),
                 "stock": r.randint(0, 250), "enabled": int(r.random() > 0.1),
                 "description": f"A {n.lower()} from our {c.lower()} line."} for i, (n, c) in enumerate(names)]
    cnames = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 30)
    customers = [{"id": i + 1, "name": n, "email": f"{n.split()[0].lower()}.{n.split()[1].lower()}@example.com",
                  "city": r.choice(CITIES), "grp": r.choice(["General", "Wholesale", "Retailer"])}
                 for i, n in enumerate(cnames)]
    first_order = 1000 + r.randint(0, 80) * 100
    orders, items, comments = [], [], []
    for k in range(70):
        oid = first_order + k
        lines = r.sample(products, r.randint(1, 3))
        total = 0.0
        for p in lines:
            q = r.randint(1, 4)
            items.append({"order_id": oid, "product_id": p["id"], "qty": q, "price": p["price"]})
            total += q * p["price"]
        orders.append({"id": oid, "customer_id": r.choice(customers)["id"], "status": r.choice(STATUSES),
                       "total": round(total, 2), "created": str(date(2026, 1, 1) + timedelta(days=r.randint(0, 320)))})
        if r.random() < 0.2:
            comments.append({"order_id": oid, "body": r.choice(["Called customer about delivery window.",
                             "Address verified.", "Customer asked for an invoice copy."]), "created": orders[-1]["created"]})
    coupons = [{"code": f"{w.upper()}{r.randint(5, 30)}", "discount": r.choice([5, 10, 15, 20]), "active": 1}
               for w in r.sample(WORDS, 4)]
    reviews = [{"product_id": p["id"], "user_id": None, "author": r.choice(cnames), "rating": r.randint(2, 5),
                "body": r.choice(["Great value.", "Does the job.", "Would buy again.", "Smaller than expected."])}
               for p in products for _ in range(r.randint(0, 2))]
    return {"users": users, "products": products, "customers": customers, "orders": orders, "order_items": items,
            "order_comments": comments, "coupons": coupons, "reviews": reviews}


def extend(seed: int, d: dict) -> dict:
    """v1 data: v0 rows unchanged plus 112 products (160 total), 50 customers (8 of them frequent buyers), 140 orders."""
    r = Random(f"shop:{seed}:v1")
    d = {k: list(v) for k, v in d.items()}
    def product():
        c = r.choice(list(NOUN))
        return f"{r.choice(ADJ)} {r.choice(MATERIAL)} {r.choice(NOUN[c])}", c
    names = unique(r, product, 112, {(p["name"], p["category"]) for p in d["products"]})
    skus = unique(r, lambda: f"{r.choice('ABCDEFGHJKMNPRSTW')}{r.choice('ABCDEFGHJKMNPRSTW')}-{r.randint(1000, 9999)}", 112,
                  {p["sku"] for p in d["products"]})
    n0 = len(d["products"])
    d["products"] += [{"id": n0 + i + 1, "sku": skus[i], "name": n, "category": c, "price": round(r.uniform(6, 240), 2),
                       "stock": r.randint(0, 45) if r.random() < 0.3 else r.randint(46, 250), "enabled": int(r.random() > 0.08),
                       "description": f"A {n.lower()} from our {c.lower()} line."} for i, (n, c) in enumerate(names)]
    cnames = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 50, {c["name"] for c in d["customers"]})
    c0 = len(d["customers"])
    d["customers"] += [{"id": c0 + i + 1, "name": n, "email": f"{n.split()[0].lower()}.{n.split()[1].lower()}@example.com",
                        "city": r.choice(CITIES), "grp": r.choice(["General", "Wholesale", "Retailer"])} for i, n in enumerate(cnames)]
    heavy = r.sample(range(c0 + 1, c0 + 51), 8)
    oid = max(o["id"] for o in d["orders"])
    for _ in range(140):
        oid += 1
        total = 0.0
        for p in r.sample(d["products"], r.randint(1, 3)):
            q = r.randint(1, 4)
            d["order_items"].append({"order_id": oid, "product_id": p["id"], "qty": q, "price": p["price"]})
            total += q * p["price"]
        d["orders"].append({"id": oid, "customer_id": r.choice(heavy) if r.random() < 0.55 else r.choice(d["customers"])["id"],
                            "status": r.choice(STATUSES), "total": round(total, 2),
                            "created": str(date(2026, 1, 1) + timedelta(days=r.randint(0, 320)))})
    return d


# ------------------------------------------------------------------------------------------ RecallBench v2
SCHEMA_V2 = """
CREATE TABLE site_meta(version INTEGER);
ALTER TABLE reviews ADD COLUMN status TEXT DEFAULT 'approved';
ALTER TABLE reviews ADD COLUMN created TEXT DEFAULT '';
ALTER TABLE orders ADD COLUMN ship_street TEXT DEFAULT '';
ALTER TABLE orders ADD COLUMN ship_city TEXT DEFAULT '';
ALTER TABLE orders ADD COLUMN ship_postcode TEXT DEFAULT '';
CREATE TABLE shipments(id INTEGER PRIMARY KEY, order_id INTEGER, carrier TEXT, tracking TEXT, created TEXT);
"""
STREETS = "Oak Maple Birch Cedar Elm Harbor Mill Station Park River Willow Union".split()
LOOKALIKE = ["Care Kit", "Gift Box", "Hanger", "Repair Patch", "Display Stand"]
REVIEW_POS = ["Very comfortable and well made.", "Great gift for my sister.", "Exactly as pictured, love it.",
              "Comfortable enough for daily use.", "Sturdy and looks great.", "Arrived early, great value."]
REVIEW_NEG = ["Disappointed, it broke after a week.", "Smaller than expected and feels cheap.",
              "Requested a refund, the seams came apart.", "Color faded after one wash, disappointed.",
              "Broke on day two. Asking for a refund.", "Not as described, very disappointed."]
SPAM = ["Check my profile for cheap deals!!!", "Best prices at my store, link in bio", "Click here for a free gift card"]


def _address(r):
    return (f"{r.randint(10, 9899)} {r.choice(STREETS)} {r.choice(['Street', 'Avenue', 'Lane', 'Road'])}",
            r.choice(CITIES), f"{r.randint(10000, 99999)}")


def extend_v2(seed: int, d: dict) -> dict:
    """v2 data on top of v1: 140 more products (incl. look-alike accessories such as "Hoodie Care Kit"), shipping
    addresses on every order, 60 more open orders for 8 frequent buyers (+ look-alike customer names), review
    moderation (status, ~260 more reviews incl. 3 spam authors with look-alike names) and planted low-stock counts."""
    r = Random(f"shop:{seed}:v2")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 2}]
    taken = {p["name"] for p in d["products"]}

    def product():
        c = r.choice(list(NOUN))
        return f"{r.choice(ADJ)} {r.choice(MATERIAL)} {r.choice(NOUN[c])}", c
    names = unique(r, product, 110, {(n, None) for n in taken})
    names = [(n, c) for n, c in names if n not in taken][:110]
    nouns = [n for ns in NOUN.values() for n in ns]
    look = unique(r, lambda: (f"{r.choice(ADJ)} {r.choice(nouns)} {r.choice(LOOKALIKE)}", "Accessories"), 30, {(n, None) for n in taken})
    skus = unique(r, lambda: f"{r.choice('ABCDEFGHJKMNPRSTW')}{r.choice('ABCDEFGHJKMNPRSTW')}-{r.randint(1000, 9999)}",
                  len(names) + len(look), {p["sku"] for p in d["products"]})
    n0 = len(d["products"])
    for i, (n, c) in enumerate(names + look):
        d["products"].append({"id": n0 + i + 1, "sku": skus[i], "name": n, "category": c, "price": round(r.uniform(6, 240), 2),
                              "stock": r.randint(0, 45) if r.random() < 0.3 else r.randint(46, 250),
                              "enabled": int(r.random() > 0.08), "description": f"A {n.lower()} from our {c.lower()} line."})
    for qty in r.sample(range(3, 40), 6):  # "products that have N units left": a few N values shared by 4-8 products
        for p in r.sample(d["products"], r.randint(4, 8)):
            p["stock"] = qty
    # customers: look-alike names of the frequent buyers
    counts = {}
    for o in d["orders"]:
        counts[o["customer_id"]] = counts.get(o["customer_id"], 0) + 1
    heavy = sorted(counts, key=lambda k: (-counts[k], k))[:8]
    cust = {c["id"]: c for c in d["customers"]}
    have = {c["name"] for c in d["customers"]}
    for cid in heavy:
        first, last = cust[cid]["name"].split()
        for n in (f"{first} {r.choice(LAST)}", f"{r.choice(FIRST)} {last}"):
            if n not in have:
                have.add(n)
                d["customers"].append({"id": len(d["customers"]) + 1, "name": n,
                                       "email": f"{n.split()[0].lower()}.{n.split()[1].lower()}@example.com",
                                       "city": r.choice(CITIES), "grp": r.choice(["General", "Wholesale", "Retailer"])})
    oid = max(o["id"] for o in d["orders"])
    for _ in range(60):
        oid += 1
        total = 0.0
        for p in r.sample(d["products"], r.randint(1, 3)):
            q = r.randint(1, 4)
            d["order_items"].append({"order_id": oid, "product_id": p["id"], "qty": q, "price": p["price"]})
            total += q * p["price"]
        d["orders"].append({"id": oid, "customer_id": r.choice(heavy) if r.random() < 0.7 else r.choice(d["customers"])["id"],
                            "status": r.choice(["pending", "pending", "processing", "complete", "canceled"]),
                            "total": round(total, 2), "created": str(date(2026, 1, 1) + timedelta(days=r.randint(0, 330)))})
    for o in d["orders"]:
        o["ship_street"], o["ship_city"], o["ship_postcode"] = _address(r)
    d["shipments"] = [{"order_id": o["id"], "carrier": r.choice(["UPS", "DHL", "FedEx"]), "tracking": f"{r.randint(10**9, 10**10 - 1)}",
                       "created": o["created"]} for o in d["orders"] if o["status"] == "complete" and r.random() < 0.3]
    # reviews: all existing ones approved; new ones pending/approved, some negative, 3 spam authors + look-alikes
    for x in d["reviews"]:
        x["status"], x["created"] = "approved", "2026-06-01"
    cnames = [c["name"] for c in d["customers"]]
    spammers = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 3, set(cnames))
    twins = [f"{s.split()[0]} {s.split()[1][:-1] if len(s.split()[1]) > 4 else s.split()[1] + 's'}" for s in spammers]

    def review(author, rating, body, status):
        p = r.choice(d["products"])
        d["reviews"].append({"product_id": p["id"], "user_id": None, "author": author, "rating": rating, "body": body,
                             "status": status, "created": str(date(2026, 9, 1) + timedelta(days=r.randint(0, 90)))})
    for _ in range(200):
        neg = r.random() < 0.35
        review(r.choice(cnames), r.choice([1, 2]) if neg else r.choice([4, 5]), r.choice(REVIEW_NEG if neg else REVIEW_POS),
               "pending" if r.random() < 0.45 else "approved")
    for s, t in zip(spammers, twins):
        for _ in range(r.randint(5, 12)):
            review(s, r.choice([1, 5]), r.choice(SPAM), r.choice(["pending", "approved"]))
        for _ in range(r.randint(2, 4)):
            review(t, r.choice([4, 5]), r.choice(REVIEW_POS), "approved")
    return _chore(seed, d)


# ------------------------------------------------------------------------------- RecallBench v2 chore tier
SCHEMA_V2 += """
CREATE TABLE returns(id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, qty INTEGER, reason TEXT, status TEXT,
  requested TEXT, note TEXT DEFAULT '');
"""
RETURN_REASONS = ["Damaged on arrival", "Wrong size", "Changed my mind", "Not as described", "Arrived late"]
RETURN_CLOSED_REASON = "Ordered by mistake"  # every request with this reason has already been processed
RETURN_WINDOWS = (14, 30, 45, 60)  # return-policy windows (days) the tasks use; no request falls exactly on one


def _chore(seed: int, d: dict) -> dict:
    """Chore-tier data: return requests (a new table only; every other v2 row stays as it was). Each request is for
    one line of an order: ~70% of the orders are complete, and the request came 3-79 days after the order date."""
    r = Random(f"shop:{seed}:chore")
    items = {}
    for it in d["order_items"]:
        items.setdefault(it["order_id"], []).append(it)
    done = [o for o in d["orders"] if o["status"] == "complete"]
    rest = [o for o in d["orders"] if o["status"] != "complete"]
    spans = [(3, 13), (15, 29), (31, 44), (46, 59), (61, 79)]
    rows = []

    def add(reason, status):
        while True:  # no request is dated after the sim day (2026-12-04)
            o = r.choice(done) if r.random() < 0.7 else r.choice(rest)
            lo, hi = r.choices(spans, [30, 25, 20, 15, 10])[0]
            requested = str(date.fromisoformat(o["created"]) + timedelta(days=r.randint(lo, hi)))
            if requested <= "2026-12-03":
                break
        it = r.choice(items[o["id"]])
        rows.append({"order_id": o["id"], "product_id": it["product_id"], "qty": r.randint(1, it["qty"]), "reason": reason,
                     "status": status, "requested": requested, "note": "Outside our return policy" if status == "rejected" else ""})
    for reason in RETURN_REASONS:
        for _ in range(r.randint(7, 10)):
            add(reason, "pending")
        for _ in range(r.randint(2, 4)):
            add(reason, r.choice(["approved", "rejected"]))
    for _ in range(r.randint(4, 6)):
        add(RETURN_CLOSED_REASON, r.choice(["approved", "rejected"]))
    r.shuffle(rows)
    d["returns"] = [{"id": 7001 + i, **x} for i, x in enumerate(rows)]
    return d
