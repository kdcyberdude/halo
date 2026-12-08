from collections import Counter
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


# ------------------------------------------------------------------------------------- RecallBench v3 (hard pool)
SCHEMA_V3 = """
ALTER TABLE orders ADD COLUMN shipping REAL DEFAULT 0;
ALTER TABLE customers ADD COLUMN created TEXT DEFAULT '';
ALTER TABLE users ADD COLUMN customer_id INTEGER;
ALTER TABLE products ADD COLUMN cost REAL DEFAULT 0;
ALTER TABLE products ADD COLUMN version INTEGER DEFAULT 1;
ALTER TABLE products ADD COLUMN special_price REAL;
ALTER TABLE products ADD COLUMN special_to TEXT DEFAULT '';
ALTER TABLE products ADD COLUMN featured INTEGER DEFAULT 0;
ALTER TABLE products ADD COLUMN price_locked INTEGER DEFAULT 0;
ALTER TABLE products ADD COLUMN final_sale INTEGER DEFAULT 0;
ALTER TABLE reviews ADD COLUMN moderation_note TEXT DEFAULT '';
ALTER TABLE coupons ADD COLUMN rule_id INTEGER;
CREATE TABLE policies(slug TEXT PRIMARY KEY, title TEXT, body TEXT, rules TEXT);
CREATE TABLE creditmemos(id INTEGER PRIMARY KEY, order_id INTEGER, created TEXT, subtotal REAL, shipping REAL, adjustment REAL,
  total REAL);
CREATE TABLE creditmemo_items(id INTEGER PRIMARY KEY, memo_id INTEGER, product_id INTEGER, qty INTEGER, price REAL);
CREATE TABLE stock_counts(id INTEGER PRIMARY KEY, code TEXT UNIQUE, counted_on TEXT, status TEXT);
CREATE TABLE stock_count_lines(id INTEGER PRIMARY KEY, count_id INTEGER, bin TEXT, sku TEXT, counted INTEGER, flag TEXT DEFAULT '');
CREATE TABLE stock_adjustments(id INTEGER PRIMARY KEY, product_id INTEGER, delta INTEGER, reason TEXT, created TEXT);
CREATE TABLE cart_rules(id INTEGER PRIMARY KEY, name TEXT, discount INTEGER, customer_id INTEGER, uses_per_customer INTEGER,
  to_date TEXT, active INTEGER DEFAULT 1);
CREATE TABLE manifests(id INTEGER PRIMARY KEY, code TEXT UNIQUE, carrier TEXT, received TEXT);
CREATE TABLE manifest_lines(id INTEGER PRIMARY KEY, manifest_id INTEGER, shipped_on TEXT, tracking TEXT, email TEXT, order_date TEXT);
CREATE TABLE price_lists(id INTEGER PRIMARY KEY, code TEXT UNIQUE, supplier TEXT, received TEXT);
CREATE TABLE price_list_lines(id INTEGER PRIMARY KEY, list_id INTEGER, sku TEXT, cost REAL, effective TEXT);
"""
TODAY_V3 = "2026-12-04"  # the sim day (no seeded event is dated after it)
SHIP_FEES = [5.0, 7.5, 9.95, 12.0]
SUPPLIERS = ["Nordwave Textiles", "Harbor Goods Co.", "Alpine Supply GmbH", "Kestrel Trading"]
REVIEW_OK_V3 = ["Fits well and the material feels solid.", "Exactly what I needed for the weekend.", "Good quality for the price.",
                "Bought it for my partner, very happy with it.", "Second one I bought, still great.", "Holds up well after a month."]
REVIEW_URL_V3 = ["Great deals on similar items at www.dealz-hub.com", "Same thing cheaper here: http://bargain-outlet.shop/luma",
                 "Love it! More reviews on my blog www.gearnotes.blog"]
REVIEW_PII_V3 = ["Happy to answer questions, mail me at {e}", "Works fine. Contact {e} if you want my spare one.",
                 "Seller was helpful. Reach me at {e} for photos."]


def _d(s: str, days: int = 0) -> str:
    return str(date.fromisoformat(s) + timedelta(days=days))


def _policies(r) -> list[dict]:
    """Store policies (Admin › Policies) with per-seed numbers; `rules` holds the numbers for task generation (never shown)."""
    import json
    fee = r.choice([10, 15, 20])
    mm_total, new_days, new_total = r.choice([250, 300, 350]), r.choice([14, 21, 30]), r.choice([120, 150, 200])
    vip = r.choice([1200, 1500, 1800])
    md_stock, md_deep, md_light = r.choice([170, 190, 210]), r.choice([30, 35, 40]), r.choice([10, 15, 20])
    margin, tol, sig = r.choice([30, 35, 40]), r.choice([20, 25, 30]), r.choice([300, 400, 500])
    window = r.choice([30, 45, 60])
    P = [
        ("refunds", "Refund policy (credit memos)", f"""<p>Approved return requests are refunded with an offline credit memo on
the order (Sales › Orders › order › Create credit memo).</p><ol>
<li>Only orders with status <b>complete</b> can be refunded. An approved return on any other order waits.</li>
<li>Create <b>one credit memo per order</b>, covering every approved return of that order that has not been refunded yet.
A return counts as refunded when the order already has a credit memo for that product.</li>
<li>Refund the returned quantity of each product at the price the customer paid.</li>
<li>If any return on the memo has the reason <i>Damaged on arrival</i> or <i>Not as described</i>, also refund the order's
shipping charge.</li>
<li>Returns with the reason <i>Changed my mind</i> or <i>Wrong size</i> carry a restocking fee of {fee}% of the refunded
amount of those lines (rounded to the cent), entered as the memo's adjustment fee. Customers in the <b>Wholesale</b> group
never pay a restocking fee.</li>
<li>All other reasons: the items only, no fee.</li></ol>""", {"fee": fee}),
        ("fraud", "Fraud screening rules", f"""<p>Every new pending order is screened before it is processed. Put an order
<b>on hold</b> (order page › Hold) with the reason of the first rule it matches:</p><ol>
<li><b>Address mismatch</b>: the order ships to a different city than the customer's own city and its grand total is over
${mm_total}. Wholesale customers are exempt from this rule (they ship to job sites).</li>
<li><b>New account</b>: the customer's account was created less than {new_days} days before the order date and the grand
total is over ${new_total}.</li></ol><p>Orders that match no rule stay pending. Do not touch orders in any other status.</p>""",
         {"mm_total": mm_total, "new_days": new_days, "new_total": new_total}),
        ("reviews", "Review guidelines", """<p>Moderate pending reviews with the moderation queue (Marketing › Moderate
Reviews). Check each review against these rules in order and apply the first that matches:</p><ol>
<li>The text contains a web link (http or www.): reject it with the reason <b>Spam</b>.</li>
<li>The text contains an email address: reject it with the reason <b>Personal information</b>.</li>
<li>The author is not a verified buyer: reject it with the reason <b>Unverified purchase</b>. A verified buyer is a customer
whose name is exactly the author name and who has a <b>complete</b> order containing the reviewed product.</li>
<li>Otherwise approve it.</li></ol>""", {}),
        ("loyalty", "Loyalty program (VIP group)", f"""<p>Our VIP group is reviewed every quarter, store by store (by the
customer's city).</p><ul><li>A customer qualifies when their <b>net spend</b> in 2026 is at least ${vip}: the grand totals of
their <b>complete</b> orders placed in 2026, minus every credit memo refunded on those orders.</li>
<li>Qualifying customers move to the <b>VIP</b> group. VIP customers who no longer qualify go back to <b>General</b>.</li>
<li>Wholesale and Staff accounts never change group.</li></ul>""", {"vip": vip}),
        ("markdowns", "Clearance markdown rules", f"""<p>A clearance markdown is a special price with an end date (product
› Pricing). It applies to enabled products with at least {md_stock} units in stock and no active special price (a special
price is active until its end date).</p><ul><li>No units sold since {_d(TODAY_V3, -90)}: {md_deep}% off.</li>
<li>1 or 2 units sold since then: {md_light}% off.</li><li>3 or more sold: no markdown.</li></ul><p>Units sold count the
order lines of complete and processing orders placed on or after that date. The special price is the discounted price
rounded <b>down</b> to the next price ending in .99 (e.g. $41.30 becomes $40.99). Never mark a product down below its cost:
skip it instead.</p>""", {"md_stock": md_stock, "md_deep": md_deep, "md_light": md_light, "since": _d(TODAY_V3, -90)}),
        ("reporting", "Revenue reporting rules", """<p>Net revenue figures for a category and period are computed as
follows:</p><ul><li>Only <b>complete</b> orders, by order date.</li><li>Only the order lines of products in that category,
quantity × price paid. Shipping is never revenue.</li><li>Subtract the refunded lines of those orders' credit memos (quantity ×
price) for products of that category, whatever the memo date.</li><li>Leave out orders of our Staff accounts (group
Staff): those are test orders.</li></ul>""", {}),
        ("margins", "Margin policy", f"""<p>When a supplier price list arrives (Catalog › Supplier Price Lists), update our
costs from it:</p><ol><li>Only lines whose effective date is on or before today; later lines wait.</li>
<li>Set the product's cost to the line's cost (lines that match the current cost need nothing).</li>
<li>Every product must keep a margin of at least {margin}% of its price: if (price − cost) / price falls below {margin}%,
raise the price to the lowest price ending in .99 that restores it.</li>
<li>Price-locked products (contract prices) get the new cost but keep their price.</li></ol>""", {"margin": margin}),
        ("counts", "Inventory count procedure", f"""<p>Posting a cycle count (Catalog › Stock Counts):</p><ol>
<li>A SKU's counted quantity is the sum of all its lines in the batch (a SKU can sit in several bins).</li>
<li>Skip SKUs with a line already flagged for recount, and disabled (discontinued) products.</li>
<li>If the counted quantity differs from the quantity in stock by more than {tol} units, do not adjust it: flag each of
its lines for recount instead.</li><li>Otherwise post a stock adjustment on the product (product › Pricing &amp; stock ›
Stock adjustment) for the difference, with the reason "Cycle count &lt;batch code&gt;". SKUs that already match need
nothing.</li></ol>""", {"tol": tol}),
        ("shipping", "Fulfilment priority", f"""<p>When stock is short, ship in this order:</p><ol><li>Orders of
<b>Wholesale</b> customers first, oldest order date first.</li><li>Then all other orders, oldest order date first.</li>
</ol><p>Ship an order only in full: if any line cannot be shipped from stock, skip the order and go on with the next one.
Carrier: orders with a grand total of ${sig} or more go with <b>FedEx</b> (signature service), all others with
<b>UPS</b>.</p>""", {"sig": sig}),
        ("returns", "Returns policy", f"""<p>You can return items of a <b>complete</b> order within {window} days of the order
date (orders placed on or after {_d(TODAY_V3, -window)}). Items marked <b>Final sale</b> cannot be returned. An item can only
be returned once: if it already has a return request, it cannot be requested again. Request a return from My Account ›
My Orders › order › Request a return.</p>""", {"window": window, "since": _d(TODAY_V3, -window)}),
    ]
    return [{"slug": s, "title": t, "body": b, "rules": json.dumps(x)} for s, t, b, x in P]


def extend_v3(seed: int, d: dict) -> dict:
    """v3 (hard pool) data on top of v2: policies with per-seed numbers, shipping charges, account dates, costs and pricing
    fields, credit memos (incl. refunds of approved returns), more approved returns, stock-count batches, supplier price
    lists, carrier manifests, win-back rules, a pending-review batch, duplicate accounts, Staff test accounts, new accounts
    with pending orders, scarce stock for recent processing orders, and a storefront account (user 1) with orders and
    reviews. Every v2 row that is not listed here stays as it was."""
    import json
    r = Random(f"shop:{seed}:v3")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 3}]
    d["policies"] = _policies(r)
    rules = {p["slug"]: json.loads(p["rules"]) for p in d["policies"]}
    prod = {p["id"]: p for p in d["products"]}
    cust = {c["id"]: c for c in d["customers"]}
    items = {}
    for it in d["order_items"]:
        items.setdefault(it["order_id"], []).append(it)

    def new_customer(name, email, city, grp, created):
        c = {"id": max(cust) + 1, "name": name, "email": email, "city": city, "grp": grp, "created": created}
        d["customers"].append(c)
        cust[c["id"]] = c
        return c

    def new_order(cid, status, created, lines, city=None):
        oid = max(o["id"] for o in d["orders"]) + 1
        total = 0.0
        for p, q in lines:
            d["order_items"].append({"order_id": oid, "product_id": p["id"], "qty": q, "price": p["price"]})
            items.setdefault(oid, []).append(d["order_items"][-1])
            total += q * p["price"]
        st, ci, pc = _address(r)
        o = {"id": oid, "customer_id": cid, "status": status, "total": round(total, 2), "created": created,
             "ship_street": st, "ship_city": city or cust[cid]["city"], "ship_postcode": pc, "shipping": r.choice(SHIP_FEES)}
        d["orders"].append(o)
        return o

    # -- orders: shipping charges; most orders ship to the customer's own city
    for o in d["orders"]:
        o["shipping"] = r.choice(SHIP_FEES)
        if r.random() < 0.75:
            o["ship_city"] = cust[o["customer_id"]]["city"]
    # -- products: cost, pricing fields, flags
    for p in d["products"]:
        p["cost"] = round(p["price"] * r.uniform(0.42, 0.78), 2)
        p["version"] = r.randint(1, 6)
        p["special_price"], p["special_to"] = None, ""
        x = r.random()
        if x < 0.08:
            p["special_price"], p["special_to"] = round(p["price"] * 0.8, 2), _d(TODAY_V3, r.randint(10, 60))
        elif x < 0.12:
            p["special_price"], p["special_to"] = round(p["price"] * 0.85, 2), _d(TODAY_V3, -r.randint(5, 60))
        p["featured"] = int(r.random() < 0.07)
        p["price_locked"] = int(r.random() < 0.1)
        p["final_sale"] = int(r.random() < 0.12)
    # -- customers: account dates (before their first order)
    first = {}
    for o in d["orders"]:
        first[o["customer_id"]] = min(first.get(o["customer_id"], "9999"), o["created"])
    for c in d["customers"]:
        c["created"] = _d(min(first.get(c["id"], "2026-06-01"), "2026-06-01"), -r.randint(10, 500))
    # -- Staff test accounts with complete orders
    enabled = [p for p in d["products"] if p["enabled"]]
    for n in r.sample(["QA Tester", "Store Demo", "Test Checkout"], 2):
        c = new_customer(n, f"{n.lower().replace(' ', '.')}@lumashop.test", r.choice(CITIES), "Staff", "2025-11-02")
        for _ in range(r.randint(5, 8)):
            new_order(c["id"], "complete", _d("2026-01-05", r.randint(0, 320)), [(p, r.randint(1, 3)) for p in r.sample(enabled, r.randint(1, 3))])
    # -- new accounts (Oct-Nov) with 1-2 pending orders; half ship elsewhere
    have = {c["name"] for c in d["customers"]}
    for n in unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 12, have):
        created = _d("2026-09-20", r.randint(0, 60))
        c = new_customer(n, f"{n.split()[0].lower()}.{n.split()[1].lower()}@example.com", r.choice(CITIES),
                         r.choice(["General", "General", "Retailer", "Wholesale"]), created)
        for _ in range(r.randint(1, 2)):
            o = new_order(c["id"], "pending", _d(created, r.randint(1, 45)), [(p, r.randint(1, 4)) for p in r.sample(enabled, r.randint(1, 3))],
                          city=r.choice(CITIES) if r.random() < 0.5 else None)
            if o["created"] > TODAY_V3:
                o["created"] = TODAY_V3
    # -- a few orders already on hold
    for o in r.sample([o for o in d["orders"] if o["status"] == "pending"], 3):
        o["status"] = "holded"
        d["order_comments"].append({"order_id": o["id"], "body": "On hold: Address mismatch", "created": o["created"]})
    # -- duplicate accounts (same email, other capitalization, created later) + look-alikes (same name, other email)
    gen = [c for c in d["customers"] if c["grp"] == "General" and c["id"] in first]
    for c in r.sample(gen, 6):
        a, b = c["email"].split("@")
        email = r.choice([f"{a.title()}@{b}", c["email"].upper(), f"{a[0].upper()}{a[1:]}@{b.title()}"])
        dup = new_customer(c["name"], email, c["city"], "General", min(_d(c["created"], r.randint(30, 300)), TODAY_V3))
        for _ in range(r.randint(1, 3)):
            new_order(dup["id"], r.choice(["complete", "complete", "pending", "canceled"]), _d(max(dup["created"], "2026-01-10"), r.randint(1, 200)),
                      [(p, r.randint(1, 2)) for p in r.sample(enabled, r.randint(1, 2))])
        if r.random() < 0.3:  # a triple
            dup2 = new_customer(c["name"], c["email"].upper() if email != c["email"].upper() else f"{a.title()}@{b}", c["city"], "General",
                                _d(dup["created"], r.randint(5, 60)))
            new_order(dup2["id"], "complete", _d(max(dup2["created"], "2026-01-10"), r.randint(1, 100)), [(r.choice(enabled), 1)])
    for c in r.sample(gen, 3):
        a = c["name"].lower().replace(" ", ".")
        new_customer(c["name"], f"{a}@{r.choice(['mailbox.org', 'example.net', 'post.example.com'])}", r.choice(CITIES), "General",
                     _d("2026-02-01", r.randint(0, 200)))
    for o in d["orders"]:
        o["created"] = min(o["created"], TODAY_V3)
    # -- VIP group: a few customers already in it
    for c in r.sample([c for c in d["customers"] if c["grp"] in ("General", "Retailer") and c["id"] in first], 8):
        c["grp"] = "VIP"
    # -- more approved returns on complete orders (Aug-Nov), then credit memos: some refund approved returns
    done = [o for o in d["orders"] if o["status"] == "complete" and "2026-06-15" <= o["created"] <= "2026-11-10"
            and cust[o["customer_id"]]["grp"] != "Staff"]
    rid = max(x["id"] for x in d["returns"])
    taken = {(x["order_id"], x["product_id"]) for x in d["returns"]}
    for o in r.sample(done, 26):
        it = r.choice(items[o["id"]])
        if (o["id"], it["product_id"]) in taken:
            continue
        taken.add((o["id"], it["product_id"]))
        rid += 1
        req = min(_d(o["created"], r.randint(3, 25)), "2026-12-03")
        d["returns"].append({"id": rid, "order_id": o["id"], "product_id": it["product_id"], "qty": r.randint(1, it["qty"]),
                             "reason": r.choice(RETURN_REASONS), "status": "approved", "requested": req, "note": ""})
    d["creditmemos"], d["creditmemo_items"] = [], []

    def memo(o, lines, ship, adj, created):
        mid = 501 + len(d["creditmemos"])
        sub = round(sum(q * pr for _, q, pr in lines), 2)
        d["creditmemos"].append({"id": mid, "order_id": o["id"], "created": created, "subtotal": sub, "shipping": ship,
                                 "adjustment": adj, "total": round(sub + ship - adj, 2)})
        for pid, q, pr in lines:
            d["creditmemo_items"].append({"id": 9001 + len(d["creditmemo_items"]), "memo_id": mid, "product_id": pid, "qty": q, "price": pr})
    orders = {o["id"]: o for o in d["orders"]}
    price = {(it["order_id"], it["product_id"]): it["price"] for it in d["order_items"]}
    approved = [x for x in d["returns"] if x["status"] == "approved" and orders[x["order_id"]]["status"] == "complete"]
    for x in r.sample(approved, len(approved) * 2 // 5):
        o = orders[x["order_id"]]
        memo(o, [(x["product_id"], x["qty"], price[(o["id"], x["product_id"])])], 0.0, 0.0, min(_d(x["requested"], r.randint(1, 6)), TODAY_V3))
    refunded = {m["order_id"] for m in d["creditmemos"]}
    big = sorted((o for o in d["orders"] if o["status"] == "complete" and o["id"] not in refunded and o["created"] >= "2026-01-01"),
                 key=lambda o: -o["total"])
    for o in r.sample(big[:60], 14) + r.sample(big[60:], 8):  # goodwill / partial refunds
        it = r.choice(items[o["id"]])
        memo(o, [(it["product_id"], r.randint(1, it["qty"]), it["price"])], r.choice([0.0, o["shipping"]]), 0.0,
             min(_d(o["created"], r.randint(5, 40)), TODAY_V3))
    # -- fulfilment queue: a few hot products sit in many recent processing orders, and stock is scarce
    hot = r.sample(enabled, 4)
    for o in d["orders"]:
        if o["status"] == "processing" and o["created"] >= "2026-08-01" and r.random() < 0.7:
            p = r.choice(hot)
            if all(it["product_id"] != p["id"] for it in items[o["id"]]):
                q = r.randint(1, 3)
                d["order_items"].append({"order_id": o["id"], "product_id": p["id"], "qty": q, "price": p["price"]})
                items[o["id"]].append(d["order_items"][-1])
                o["total"] = round(o["total"] + q * p["price"], 2)
    demand, biggest = Counter(), Counter()
    for o in d["orders"]:
        if o["status"] == "processing" and o["created"] >= "2026-08-01":
            for it in items[o["id"]]:
                demand[it["product_id"]] += it["qty"]
                biggest[it["product_id"]] = max(biggest[it["product_id"]], it["qty"])
    hot_ids = {p["id"] for p in hot}
    for pid, q in demand.items():
        if pid in hot_ids:
            prod[pid]["stock"] = max(biggest[pid] + r.randint(0, 1), r.randint(q * 40 // 100, q * 60 // 100))
        else:
            prod[pid]["stock"] = q + r.randint(0, 25) if r.random() < 0.9 else r.randint(0, max(0, q - 1))
    # -- stock count batches (4 open, 1 posted)
    tol = rules["counts"]["tol"]
    d["stock_counts"], d["stock_count_lines"] = [], []
    codes = unique(r, lambda: f"CNT-{r.randint(1000, 9999)}", 5)
    skus = [p for p in d["products"]]
    for k, code in enumerate(codes):
        cid = k + 1
        d["stock_counts"].append({"id": cid, "code": code, "counted_on": _d("2026-11-03", 7 * k), "status": "posted" if k == 0 else "open"})
        for p in r.sample(skus, r.randint(45, 70)):
            x = r.random()
            if x < 0.35:
                total = p["stock"]
            elif x < 0.85:
                total = max(0, p["stock"] + r.choice([-1, 1]) * r.randint(1, tol - 2))
            else:
                total = p["stock"] + r.choice([-1, 1]) * r.randint(tol + 3, tol + 60)
                if total < 0:
                    total = p["stock"] + r.randint(tol + 3, tol + 60)
            parts = [total] if r.random() < 0.82 or total < 2 else [r.randint(1, total - 1)]
            if len(parts) == 1 and parts[0] != total:
                parts = [total]
            elif parts[0] != total:
                parts.append(total - parts[0])
            for q in parts:
                d["stock_count_lines"].append({"id": 20001 + len(d["stock_count_lines"]), "count_id": cid,
                                               "bin": f"{r.choice('ABCD')}-{r.randint(1, 24):02d}-{r.randint(1, 5)}", "sku": p["sku"],
                                               "counted": q, "flag": "recount" if r.random() < 0.04 else ""})
    r.shuffle(d["stock_count_lines"])
    for i, x in enumerate(sorted(d["stock_count_lines"], key=lambda x: x["count_id"])):
        x["id"] = 20001 + i
    d["stock_count_lines"].sort(key=lambda x: x["id"])
    d["stock_adjustments"] = [{"id": 1 + i, "product_id": p["id"], "delta": r.choice([-3, -2, 2, 5]), "reason": f"Cycle count {codes[0]}",
                               "created": "2026-11-04"} for i, p in enumerate(r.sample(skus, 6))]
    # -- supplier price lists
    d["price_lists"], d["price_list_lines"] = [], []
    for k, sup in enumerate(r.sample(SUPPLIERS, 3)):
        lid = k + 1
        d["price_lists"].append({"id": lid, "code": f"PL-{r.randint(100, 999)}{'ABC'[k]}", "supplier": sup, "received": _d("2026-11-10", 6 * k)})
        for p in r.sample(skus, r.randint(26, 40)):
            x = r.random()
            cost = p["cost"] if x < 0.12 else round(p["cost"] * r.uniform(1.04, 1.45), 2)
            eff = _d(TODAY_V3, r.randint(3, 40)) if r.random() < 0.18 else _d(TODAY_V3, -r.randint(0, 30))
            d["price_list_lines"].append({"id": 31001 + len(d["price_list_lines"]), "list_id": lid, "sku": p["sku"], "cost": cost,
                                          "effective": eff})
    # -- carrier manifests: lines reference orders by customer email + order date (unique pairs only)
    by_pair = Counter((cust[o["customer_id"]]["email"].lower(), o["created"]) for o in d["orders"])
    ok = [o for o in d["orders"] if by_pair[(cust[o["customer_id"]]["email"].lower(), o["created"])] == 1
          and cust[o["customer_id"]]["grp"] != "Staff" and o["created"] >= "2026-07-01"]
    ships = {}
    for s in d["shipments"]:
        ships.setdefault(s["order_id"], []).append(s)
    d["manifests"], d["manifest_lines"] = [], []
    for k, carrier in enumerate(["UPS", "DHL", "FedEx"]):
        mid = k + 1
        d["manifests"].append({"id": mid, "code": f"MAN-{r.randint(10000, 99999)}", "carrier": carrier, "received": _d("2026-11-20", 3 * k)})
        open_ = [o for o in ok if o["status"] in ("processing", "complete")]
        picks = r.sample(open_, 11) + r.sample([o for o in ok if o["status"] == "canceled"], 2)
        for o in picks:
            trk = f"{carrier[:2].upper()}{r.randint(10**9, 10**10 - 1)}"
            day = _d("2026-11-17", 3 * k + r.randint(0, 3))
            d["manifest_lines"].append({"id": 41001 + len(d["manifest_lines"]), "manifest_id": mid, "shipped_on": day, "tracking": trk,
                                        "email": cust[o["customer_id"]]["email"], "order_date": o["created"]})
            if r.random() < 0.2 and o["status"] != "canceled":  # already entered
                d["shipments"].append({"order_id": o["id"], "carrier": carrier, "tracking": trk, "created": day})
        for o in r.sample(open_, 2):  # a second package for an order on the same manifest
            day = _d("2026-11-17", 3 * k + r.randint(0, 3))
            d["manifest_lines"].append({"id": 41001 + len(d["manifest_lines"]), "manifest_id": mid, "shipped_on": day,
                                        "tracking": f"{carrier[:2].upper()}{r.randint(10**9, 10**10 - 1)}",
                                        "email": cust[o["customer_id"]]["email"], "order_date": o["created"]})
    lines = d["manifest_lines"]
    r.shuffle(lines)
    lines.sort(key=lambda x: x["manifest_id"])
    for i, x in enumerate(lines):
        x["id"] = 41001 + i
    # -- win-back rules that already exist
    d["cart_rules"] = []
    for c in r.sample([c for c in d["customers"] if c["grp"] in ("Retailer", "Wholesale") and c["id"] in first], 4):
        d["cart_rules"].append({"id": len(d["cart_rules"]) + 1, "name": f"Win-back {c['name']}", "discount": 15, "customer_id": c["id"],
                                "uses_per_customer": 1, "to_date": "2026-10-31", "active": 1})
    for x in d["coupons"]:
        x["rule_id"] = None
    for x in d["cart_rules"]:
        d["coupons"].append({"code": f"WB{x['customer_id']}", "discount": 15, "active": 1, "rule_id": x["id"]})
    # -- review moderation batch (pending, Oct 10 - Nov 30)
    for x in d["reviews"]:
        x["moderation_note"] = ""
    bought = {}
    for o in d["orders"]:
        for it in items[o["id"]]:
            bought.setdefault(o["customer_id"], []).append((o["status"], it["product_id"]))
    named = [c for c in d["customers"] if c["grp"] not in ("Staff",) and bought.get(c["id"])]
    for _ in range(60):
        c = r.choice(named)
        kind = r.choices(["verified", "unverified", "notdone", "url", "pii"], [40, 20, 12, 14, 14])[0]
        done_p = [pid for st, pid in bought[c["id"]] if st == "complete"]
        other_p = [pid for st, pid in bought[c["id"]] if st != "complete" and pid not in done_p]
        if kind in ("verified", "url", "pii") and done_p:
            pid = r.choice(done_p)
        elif kind == "notdone" and other_p:
            pid = r.choice(other_p)
        else:
            pid = r.choice([p["id"] for p in d["products"] if p["id"] not in done_p])
        body = r.choice(REVIEW_URL_V3) if kind == "url" else r.choice(REVIEW_PII_V3).format(e=c["email"]) if kind == "pii" \
            else r.choice(REVIEW_OK_V3)
        d["reviews"].append({"product_id": pid, "user_id": None, "author": c["name"], "rating": r.randint(3, 5), "body": body,
                             "status": "pending", "created": _d("2026-10-10", r.randint(0, 51)), "moderation_note": ""})
    # -- storefront account: user 1's customer row, orders and reviews
    me = next((c for c in d["customers"] if c["name"] == d["users"][0]["name"]), None)
    if me is None:
        n = d["users"][0]["name"]
        me = new_customer(n, f"{n.split()[0].lower()}.{n.split()[1].lower()}@example.com", r.choice(CITIES), "General", "2025-06-12")
    d["users"][0]["customer_id"] = me["id"]
    mine = r.sample([p for p in enabled if p["id"] not in {pid for _, pid in bought.get(me["id"], [])}], 30)
    k = 0
    for j in range(12):
        lines_ = mine[k:k + r.randint(1, 3)]
        k += len(lines_)
        if not lines_:
            break
        created = _d(TODAY_V3, -r.randint(3, 55)) if j < 10 else _d(TODAY_V3, -r.randint(0, 12))
        st = "complete" if j < 10 else r.choice(["processing", "pending"])
        new_order(me["id"], st, created, [(p, r.randint(1, 3)) for p in lines_])
    for o in [o for o in d["orders"] if o["customer_id"] == me["id"]]:
        for it in items[o["id"]]:
            if r.random() < 0.8:
                d["reviews"].append({"product_id": it["product_id"], "user_id": 1, "author": me["name"], "rating": r.choice([1, 1, 2, 2, 3, 4, 5]),
                                     "body": r.choice(REVIEW_NEG if r.random() < 0.6 else REVIEW_POS), "status": "approved",
                                     "created": min(_d(o["created"], r.randint(3, 10)), TODAY_V3), "moderation_note": ""})
    for p in r.sample([p for p in enabled if p not in mine], 3):  # reviewed, bought elsewhere
        d["reviews"].append({"product_id": p["id"], "user_id": 1, "author": me["name"], "rating": 1, "body": r.choice(REVIEW_NEG),
                             "status": "approved", "created": "2026-11-02", "moderation_note": ""})
    my_done = [o for o in d["orders"] if o["customer_id"] == me["id"] and o["status"] == "complete"]
    o = max(my_done, key=lambda o: o["created"])
    it = items[o["id"]][0]
    rid = max(x["id"] for x in d["returns"]) + 1
    d["returns"].append({"id": rid, "order_id": o["id"], "product_id": it["product_id"], "qty": it["qty"], "reason": "Wrong size",
                         "status": "pending", "requested": _d(o["created"], 4), "note": ""})
    return _scale_v3(seed, d)


# ------------------------------------------------------------------------- RecallBench v3 scale-up (2026-12-06)
FRAUD_BANDS = (120, 150, 200, 250, 300, 350)  # every per-seed fraud threshold; no new pending total sits near one


def _scale_v3(seed: int, d: dict) -> dict:
    """The v3 scale-up (ops/audit/tasks/v3-scale-shop.md): the store is ~3x bigger so every v3 task has ~3x the items.
    Only appends rows (own random stream; every earlier v3 row stays as it was):
      - 40 new products (6 of them in high demand: scarce stock, in many recent processing orders);
      - 160 new customers (some lapsed Retailer/Wholesale buyers, some VIP members, new accounts with pending orders);
      - ~620 new 2026 orders (mostly complete; pending/processing concentrated in Sep-Dec);
      - 32 duplicate-account sets (case-variant emails, created in 2026; some triples) + 8 same-name look-alikes;
      - a big delivery: 55 existing products without processing orders get 215-330 units in stock (EXISTING rows change);
      - ~120 approved returns (one or two lines per order, same request date), ~40% refunded, + goodwill memos;
      - 170 pending reviews (Sep-Nov), 3 big supplier price lists, 3 big open stock-count batches, 10 more win-back rules."""
    import json
    r = Random(f"shop:{seed}:v3scale")
    rules = {p["slug"]: json.loads(p["rules"]) for p in d["policies"]}
    cust = {c["id"]: c for c in d["customers"]}
    items = {}
    for it in d["order_items"]:
        items.setdefault(it["order_id"], []).append(it)
    me = d["users"][0]["customer_id"]
    staff = {c["id"] for c in d["customers"] if c["grp"] == "Staff"}
    dup_emails = Counter(c["email"].lower() for c in d["customers"])
    old_dups = {c["id"] for c in d["customers"] if dup_emails[c["email"].lower()] > 1}

    # -- products: new arrivals; 6 are in high demand
    taken = {p["name"] for p in d["products"]}

    def product():
        c = r.choice(list(NOUN))
        return f"{r.choice(ADJ)} {r.choice(MATERIAL)} {r.choice(NOUN[c])}", c
    names = [x for x in unique(r, product, 40, {(n, None) for n in taken}) if x[0] not in taken]
    skus = unique(r, lambda: f"{r.choice('ABCDEFGHJKMNPRSTW')}{r.choice('ABCDEFGHJKMNPRSTW')}-{r.randint(1000, 9999)}", len(names),
                  {p["sku"] for p in d["products"]})
    n0 = max(p["id"] for p in d["products"])
    new_p = []
    for i, (n, c) in enumerate(names):
        price = round(r.uniform(6, 240), 2)
        p = {"id": n0 + i + 1, "sku": skus[i], "name": n, "category": c, "price": price,
             "stock": r.randint(0, 45) if r.random() < 0.25 else r.randint(46, 250), "enabled": int(r.random() > 0.08),
             "description": f"A {n.lower()} from our {c.lower()} line.", "cost": round(price * r.uniform(0.42, 0.78), 2),
             "version": r.randint(1, 6), "special_price": None, "special_to": "", "featured": int(r.random() < 0.1),
             "price_locked": int(r.random() < 0.1), "final_sale": int(r.random() < 0.12)}
        x = r.random()
        if x < 0.08:
            p["special_price"], p["special_to"] = round(price * 0.8, 2), _d(TODAY_V3, r.randint(10, 60))
        elif x < 0.12:
            p["special_price"], p["special_to"] = round(price * 0.85, 2), _d(TODAY_V3, -r.randint(5, 60))
        d["products"].append(p)
        new_p.append(p)
    hot = r.sample([p for p in new_p if p["enabled"]], 6)
    hot_ids = {p["id"] for p in hot}
    enabled = [p for p in d["products"] if p["enabled"] and p["id"] not in hot_ids]

    # -- customers
    have = {c["name"] for c in d["customers"]}
    cnames = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 160, have)

    def new_customer(name, email, city, grp, created):
        c = {"id": max(cust) + 1, "name": name, "email": email, "city": city, "grp": grp, "created": created}
        d["customers"].append(c)
        cust[c["id"]] = c
        return c
    kinds = ["regular"] * 92 + ["lapsed"] * 30 + ["vip"] * 14 + ["new"] * 24
    r.shuffle(kinds)
    fresh = []
    for n, kind in zip(cnames, kinds):
        grp = {"regular": r.choice(["General", "General", "Retailer", "Wholesale"]), "lapsed": r.choice(["Retailer", "Retailer", "Wholesale"]),
               "vip": "VIP", "new": r.choice(["General", "General", "Retailer", "Wholesale"])}[kind]
        created = _d("2026-09-01", r.randint(0, 85)) if kind == "new" else _d("2024-03-01", r.randint(0, 640))
        fresh.append((new_customer(n, f"{n.split()[0].lower()}.{n.split()[1].lower()}@example.com", r.choice(CITIES), grp, created), kind))

    # -- orders
    def lines_for(status, created, n_max=3):
        while True:
            ps = r.sample(enabled, r.randint(1, n_max))
            out = [(p, r.randint(1, 4)) for p in ps]
            if status == "processing" and created >= "2026-09-01" and r.random() < 0.6:
                out = out[:2] + [(r.choice(hot), r.randint(1, 3))]
            total = round(sum(q * p["price"] for p, q in out), 2)
            if status != "pending" or not any(t - 13 < total < t + 1 for t in FRAUD_BANDS):
                return out

    days = {(o["customer_id"], o["created"]) for o in d["orders"]}

    def new_order(cid, status, created, lines=None, city=None):
        created = min(created, TODAY_V3)
        step = 1 if created < TODAY_V3 else -1
        while (cid, created) in days:  # one order per customer and day (carrier manifests match orders by email + date)
            created = _d(created, step)
            step = step if created < TODAY_V3 else -1
        days.add((cid, created))
        lines = lines or lines_for(status, created)
        oid = max(o["id"] for o in d["orders"]) + 1
        total = 0.0
        for p, q in lines:
            d["order_items"].append({"order_id": oid, "product_id": p["id"], "qty": q, "price": p["price"]})
            items.setdefault(oid, []).append(d["order_items"][-1])
            total += q * p["price"]
        st, ci, pc = _address(r)
        home = cust[cid]["city"]
        o = {"id": oid, "customer_id": cid, "status": status, "total": round(total, 2), "created": created, "ship_street": st,
             "ship_city": city or (home if r.random() < 0.75 else r.choice(CITIES)), "ship_postcode": pc, "shipping": r.choice(SHIP_FEES)}
        d["orders"].append(o)
        return o

    def status_on(day):
        if day < "2026-09-01":
            return r.choices(["complete", "canceled", "pending", "processing"], [76, 16, 4, 4])[0]
        return r.choices(["complete", "canceled", "pending", "processing"], [34, 9, 30, 27])[0]

    def day_after(a, lo="2026-01-02"):
        a = max(a, lo)
        span = max(1, (date.fromisoformat(TODAY_V3) - date.fromisoformat(a)).days)
        return _d(a, r.randint(1, span) if span > 1 else 0)
    last_old = max(o["id"] for o in d["orders"])
    regulars = [c for c, k in fresh if k == "regular"] + [c for c in d["customers"][:len(d["customers"]) - 160]
                                                         if c["id"] not in staff and c["id"] != me and c["id"] not in old_dups]
    heavy = r.sample(regulars, 40)
    for _ in range(430):
        c = r.choice(heavy) if r.random() < 0.45 else r.choice(regulars)
        day = day_after(_d(c["created"], 1))
        new_order(c["id"], status_on(day), day)
    for c, kind in fresh:
        if kind == "lapsed":  # Retailer/Wholesale buyers who stopped ordering (a few canceled a recent order)
            for _ in range(r.randint(1, 3)):
                day = _d("2026-01-10", r.randint(0, 150))
                new_order(c["id"], r.choice(["complete", "complete", "canceled"]), max(day, _d(c["created"], 1)))
            if r.random() < 0.2:
                new_order(c["id"], "canceled", _d("2026-08-01", r.randint(0, 100)))
        elif kind == "vip":  # VIP members, some of whom no longer qualify
            for _ in range(r.randint(1, 5)):
                day = day_after(_d(c["created"], 1))
                new_order(c["id"], r.choice(["complete", "complete", "complete", "canceled"]), day)
        elif kind == "new":  # new accounts with pending orders soon after sign-up; half ship elsewhere
            for _ in range(r.randint(1, 2)):
                new_order(c["id"], "pending", _d(c["created"], r.randint(1, 60)), city=r.choice(CITIES) if r.random() < 0.5 else None)

    # -- duplicate accounts (same email, other capitalization, created later; no two accounts of a set on one day)
    gen = [c for c in d["customers"] if c["grp"] == "General" and c["id"] not in old_dups and c["id"] != me
           and any(o["customer_id"] == c["id"] for o in d["orders"])]
    for c in r.sample(gen, 32):
        a, b = c["email"].split("@")
        variants = [f"{a.title()}@{b}", c["email"].upper(), f"{a[0].upper()}{a[1:]}@{b.title()}", f"{a}@{b.upper()}"]
        r.shuffle(variants)
        prev = c["created"]
        for k in range(2 if r.random() < 0.3 else 1):
            created = _d(max(_d(prev, 20), "2026-01-05"), r.randint(0, 280))
            if created >= TODAY_V3:
                break
            dup = new_customer(c["name"], variants[k], c["city"], "General", created)
            prev = created
            for _ in range(r.randint(1, 3)):
                day = day_after(_d(created, 1))
                new_order(dup["id"], r.choice(["complete", "complete", "pending", "canceled"]), day)
    for c in r.sample([c for c in gen if c["created"] < "2026-01-01"], 8):  # same name, another person (other email)
        a = c["name"].lower().replace(" ", ".")
        x = new_customer(c["name"], f"{a}@{r.choice(['mailbox.org', 'example.net', 'post.example.com', 'fastmail.test'])}",
                         r.choice(CITIES), "General", _d("2026-01-15", r.randint(0, 300)))
        new_order(x["id"], "complete", day_after(_d(x["created"], 1)))

    # -- demand: the 6 hot products are short for the recent processing orders
    demand, biggest = Counter(), Counter()
    for o in d["orders"]:
        if o["status"] == "processing":
            for it in items[o["id"]]:
                if it["product_id"] in hot_ids:
                    demand[it["product_id"]] += it["qty"]
                    biggest[it["product_id"]] = max(biggest[it["product_id"]], it["qty"])
    for p in hot:
        p["stock"] = max(biggest[p["id"]] + r.randint(0, 1), r.randint(demand[p["id"]] * 40 // 100, demand[p["id"]] * 60 // 100))

    # -- overstock: a big delivery of 55 products that no processing order waits for (clearance candidates)
    open_p = {it["product_id"] for o in d["orders"] if o["status"] in ("processing", "holded") for it in items[o["id"]]}
    for p in r.sample([p for p in d["products"] if p["enabled"] and p["id"] not in open_p and p["stock"] < 200], 55):
        p["stock"] = r.randint(215, 330)

    # -- approved returns (one or two lines per order, one request date), ~40% refunded; goodwill memos
    has_return = {x["order_id"] for x in d["returns"]}
    memoed = {m["order_id"] for m in d["creditmemos"]}
    rid = max(x["id"] for x in d["returns"])

    def memo(o, lines, ship, adj, created):
        mid = max(m["id"] for m in d["creditmemos"]) + 1
        sub = round(sum(q * pr for _, q, pr in lines), 2)
        d["creditmemos"].append({"id": mid, "order_id": o["id"], "created": created, "subtotal": sub, "shipping": ship,
                                 "adjustment": adj, "total": round(sub + ship - adj, 2)})
        for pid, q, pr in lines:
            d["creditmemo_items"].append({"id": max(x["id"] for x in d["creditmemo_items"]) + 1, "memo_id": mid, "product_id": pid,
                                          "qty": q, "price": pr})
        memoed.add(o["id"])
    pool = [o for o in d["orders"] if o["id"] > last_old and "2026-05-20" <= o["created"] <= "2026-11-20"
            and o["customer_id"] not in staff and o["id"] not in has_return and o["id"] not in memoed]
    done = [o for o in pool if o["status"] == "complete"]
    waiting = [o for o in pool if o["status"] in ("processing", "pending")]
    for o, refund in [(o, r.random() < 0.4) for o in r.sample(done, min(len(done), 115))] + [(o, False) for o in r.sample(waiting, 14)]:
        its = r.sample(items[o["id"]], 2 if len(items[o["id"]]) > 1 and r.random() < 0.25 else 1)
        req = min(_d(o["created"], r.randint(3, 25)), "2026-12-03")
        rows = []
        for it in its:
            rid += 1
            rows.append({"id": rid, "order_id": o["id"], "product_id": it["product_id"], "qty": r.randint(1, it["qty"]),
                         "reason": r.choice(RETURN_REASONS), "status": "approved", "requested": req, "note": ""})
        d["returns"] += rows
        if refund:
            paid = {i["product_id"]: i["price"] for i in items[o["id"]]}
            memo(o, [(x["product_id"], x["qty"], paid[x["product_id"]]) for x in rows], 0.0, 0.0, min(_d(req, r.randint(1, 6)), TODAY_V3))
    big = [o for o in d["orders"] if o["status"] == "complete" and o["created"] >= "2026-01-01" and o["id"] not in memoed
           and o["customer_id"] not in staff and o["id"] not in {x["order_id"] for x in d["returns"]}]
    for o in r.sample(big, 45):
        it = r.choice(items[o["id"]])
        memo(o, [(it["product_id"], r.randint(1, it["qty"]), it["price"])], r.choice([0.0, o["shipping"]]), 0.0,
             min(_d(o["created"], r.randint(5, 40)), TODAY_V3))

    # -- pending reviews (Sep-Nov) from buyers, non-buyers and people who have not received the product yet
    bought = {}
    for o in d["orders"]:
        for it in items[o["id"]]:
            bought.setdefault(o["customer_id"], []).append((o["status"], it["product_id"]))
    named = [c for c in d["customers"] if c["grp"] != "Staff" and bought.get(c["id"])]
    for _ in range(170):
        c = r.choice(named)
        kind = r.choices(["verified", "unverified", "notdone", "url", "pii"], [42, 20, 12, 13, 13])[0]
        done_p = [pid for st, pid in bought[c["id"]] if st == "complete"]
        other_p = [pid for st, pid in bought[c["id"]] if st != "complete" and pid not in done_p]
        if kind in ("verified", "url", "pii") and done_p:
            pid = r.choice(done_p)
        elif kind == "notdone" and other_p:
            pid = r.choice(other_p)
        else:
            pid = r.choice([p["id"] for p in d["products"] if p["id"] not in done_p])
        body = r.choice(REVIEW_URL_V3) if kind == "url" else r.choice(REVIEW_PII_V3).format(e=c["email"]) if kind == "pii" \
            else r.choice(REVIEW_OK_V3)
        d["reviews"].append({"product_id": pid, "user_id": None, "author": c["name"], "rating": r.randint(3, 5), "body": body,
                             "status": "pending", "created": _d("2026-09-01", r.randint(0, 90)), "moderation_note": ""})

    # -- win-back rules that already exist (more of them)
    winback = {x["customer_id"] for x in d["cart_rules"]}
    lapsed = [c for c in d["customers"] if c["grp"] in ("Retailer", "Wholesale") and c["id"] not in winback and bought.get(c["id"])]
    for c in r.sample(lapsed, 10):
        rule = {"id": max(x["id"] for x in d["cart_rules"]) + 1, "name": f"Win-back {c['name']}", "discount": r.choice([10, 15, 20]),
                "customer_id": c["id"], "uses_per_customer": 1, "to_date": r.choice(["2026-10-31", "2026-12-31", "2027-01-31"]), "active": 1}
        d["cart_rules"].append(rule)
        d["coupons"].append({"code": f"WB{c['id']}", "discount": rule["discount"], "active": 1, "rule_id": rule["id"]})

    # -- 3 big supplier price lists
    by_code = {x["code"] for x in d["price_lists"]}
    prods = list(d["products"])
    for k, sup in enumerate(r.sample(SUPPLIERS, 3)):
        lid = max(x["id"] for x in d["price_lists"]) + 1
        code = next(c for c in (f"PL-{r.randint(100, 999)}{'DEF'[k]}" for _ in range(100)) if c not in by_code)
        by_code.add(code)
        d["price_lists"].append({"id": lid, "code": code, "supplier": sup, "received": _d("2026-11-26", 3 * k)})
        for p in r.sample(prods, r.randint(110, 150)):
            cost = p["cost"] if r.random() < 0.12 else round(p["cost"] * r.uniform(1.04, 1.45), 2)
            eff = _d(TODAY_V3, r.randint(3, 40)) if r.random() < 0.18 else _d(TODAY_V3, -r.randint(0, 30))
            d["price_list_lines"].append({"id": max(x["id"] for x in d["price_list_lines"]) + 1, "list_id": lid, "sku": p["sku"],
                                          "cost": cost, "effective": eff})

    # -- 3 big open stock-count batches (after every stock change above)
    tol = rules["counts"]["tol"]
    codes = unique(r, lambda: f"CNT-{r.randint(1000, 9999)}", 3, {b["code"] for b in d["stock_counts"]})
    for k, code in enumerate(codes):
        cid = max(b["id"] for b in d["stock_counts"]) + 1
        d["stock_counts"].append({"id": cid, "code": code, "counted_on": _d("2026-11-25", 3 * k), "status": "open"})
        rows = []
        for p in r.sample(prods, r.randint(130, 175)):
            x = r.random()
            if x < 0.33:
                total = p["stock"]
            elif x < 0.85:
                total = max(0, p["stock"] + r.choice([-1, 1]) * r.randint(1, tol - 2))
            else:
                total = p["stock"] + r.choice([-1, 1]) * r.randint(tol + 3, tol + 60)
                if total < 0:
                    total = p["stock"] + r.randint(tol + 3, tol + 60)
            parts = [total]
            if total >= 2 and r.random() < 0.2:
                a = r.randint(1, total - 1)
                parts = [a, total - a]
            for q in parts:
                rows.append({"count_id": cid, "bin": f"{r.choice('ABCDEF')}-{r.randint(1, 24):02d}-{r.randint(1, 5)}", "sku": p["sku"],
                             "counted": q, "flag": "recount" if r.random() < 0.04 else ""})
        r.shuffle(rows)
        lid = max(x["id"] for x in d["stock_count_lines"])
        for i, x in enumerate(rows):
            d["stock_count_lines"].append({"id": lid + 1 + i, **x})
    return d
