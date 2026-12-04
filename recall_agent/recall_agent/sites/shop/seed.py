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
