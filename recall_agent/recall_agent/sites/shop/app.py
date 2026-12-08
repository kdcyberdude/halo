"""shop: a Magento-like storefront plus admin panel."""
from pathlib import Path

from fastapi import Request

from ..base import Site, one
from ..hard import is_hard


def create_app(db_path: str):
    s = Site("shop", "Luma Shop", db_path, Path(__file__).parent / "templates",
             nav=[("Store", "/"), ("Cart", "/cart"), ("Admin", "/admin")])
    app = s.app

    # -- storefront ---------------------------------------------------------------------------
    @app.get("/")
    def home(request: Request, q: str = "", category: str = ""):
        s.user(request)
        where, args = ["enabled=1"], []
        if q:
            where.append("(name LIKE ? OR sku LIKE ?)")
            args += [f"%{q}%"] * 2
        if category:
            where.append("category=?")
            args.append(category)
        with s.db() as c:
            rows, pager = s.paginate(request, c, f"SELECT * FROM products WHERE {' AND '.join(where)} ORDER BY name", args, 12)
            cats = [x[0] for x in c.execute("SELECT DISTINCT category FROM products ORDER BY 1")]
        return s.render(request, "home.html", products=rows, pager=pager, q=q, cats=cats, category=category)

    @app.get("/product/{pid}")
    def product(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = one(c, "SELECT * FROM products WHERE id=? AND enabled=1", (pid,))
            reviews = c.execute("SELECT * FROM reviews WHERE product_id=? ORDER BY id DESC", (pid,)).fetchall()
        return s.render(request, "product.html", p=p, reviews=reviews)

    @app.post("/cart/add")
    async def cart_add(request: Request):
        u = s.user(request)
        f = await s.form(request)
        pid, qty = int(f.get("product_id", 0)), int(f.get("qty") or 1)
        with s.db() as c:
            p = one(c, "SELECT * FROM products WHERE id=? AND enabled=1", (pid,))
            if qty < 1 or qty > p["stock"]:
                return s.redirect(request, f"/product/{pid}", f"Only {p['stock']} in stock", err=True)
            row = c.execute("SELECT id FROM cart WHERE user_id=? AND product_id=?", (u["id"], pid)).fetchone()
            if row:
                c.execute("UPDATE cart SET qty=qty+? WHERE id=?", (qty, row["id"]))
            else:
                c.execute("INSERT INTO cart(user_id, product_id, qty) VALUES(?,?,?)", (u["id"], pid, qty))
        return s.redirect(request, "/cart", f"Added {qty} x {p['name']} to your cart")

    @app.get("/cart")
    def cart(request: Request):
        u = s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT cart.qty, p.* FROM cart JOIN products p ON p.id=cart.product_id WHERE user_id=?",
                             (u["id"],)).fetchall()
        return s.render(request, "cart.html", rows=rows, total=round(sum(x["qty"] * x["price"] for x in rows), 2))

    @app.get("/product/{pid}/review")
    def review_form(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = one(c, "SELECT * FROM products WHERE id=?", (pid,))
        return s.render(request, "review.html", p=p)

    @app.post("/product/{pid}/review")
    async def review_post(request: Request, pid: int):
        u = s.user(request)
        f = await s.form(request)
        rating = int(f.get("rating") or 0)
        if not (1 <= rating <= 5) or not f.get("body"):
            return s.redirect(request, f"/product/{pid}/review", "Rating and review text are required", err=True)
        with s.db() as c:
            one(c, "SELECT id FROM products WHERE id=?", (pid,))
            c.execute("INSERT INTO reviews(product_id, user_id, author, rating, body) VALUES(?,?,?,?,?)",
                      (pid, u["id"], u["name"], rating, f["body"]))
        return s.redirect(request, f"/product/{pid}", "Thanks, your review was submitted")

    # -- admin --------------------------------------------------------------------------------
    @app.get("/admin")
    def admin(request: Request):
        s.user(request)
        with s.db() as c:
            stats = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("orders", "products", "customers")}
            pending = c.execute("SELECT COUNT(*) FROM orders WHERE status='pending'").fetchone()[0]
        return s.render(request, "admin.html", stats=stats, pending=pending)

    @app.get("/admin/orders")
    def orders(request: Request, q: str = "", status: str = ""):
        s.user(request)
        where, args = ["1=1"], []
        if q:
            where.append("(CAST(o.id AS TEXT) LIKE ? OR c.name LIKE ?)")
            args += [f"%{q.lstrip('#')}%", f"%{q}%"]
        if status:
            where.append("o.status=?")
            args.append(status)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT o.*, c.name AS customer FROM orders o JOIN customers c "
                                     f"ON c.id=o.customer_id WHERE {' AND '.join(where)} ORDER BY o.id DESC", args, 15)
        return s.render(request, "orders.html", rows=rows, pager=pager, q=q, status=status)

    @app.get("/admin/orders/{oid}")
    def order(request: Request, oid: int):
        s.user(request)
        with s.db() as c:
            o = one(c, "SELECT o.*, c.name AS customer FROM orders o JOIN customers c ON c.id=o.customer_id WHERE o.id=?", (oid,))
            items = c.execute("SELECT i.*, p.name, p.sku FROM order_items i JOIN products p ON p.id=i.product_id "
                              "WHERE order_id=?", (oid,)).fetchall()
            comments = c.execute("SELECT * FROM order_comments WHERE order_id=? ORDER BY id", (oid,)).fetchall()
            ships = c.execute("SELECT * FROM shipments WHERE order_id=? ORDER BY id", (oid,)).fetchall() if s.v2 else []
            v3 = {"memos": _v3_memos(c, oid)} if getattr(s, "v3", False) else {}
        return s.render(request, "order.html", o=o, items=items, comments=comments, ships=ships, **v3)

    @app.post("/admin/orders/{oid}/cancel")
    async def order_cancel(request: Request, oid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            o = one(c, "SELECT * FROM orders WHERE id=?", (oid,))
            if o["status"] not in ("pending", "processing"):
                return s.redirect(request, f"/admin/orders/{oid}", f"Order #{oid} cannot be canceled", err=True)
            c.execute("UPDATE orders SET status='canceled' WHERE id=?", (oid,))
        return s.redirect(request, f"/admin/orders/{oid}", f"Order #{oid} was canceled")

    @app.post("/admin/api/orders/{oid}/comments")
    async def order_comment(request: Request, oid: int):
        s.user(request)
        body = (await s.json(request)).get("comment", "").strip()
        if not body:
            return s.error("Comment text is required")
        with s.db() as c:
            one(c, "SELECT id FROM orders WHERE id=?", (oid,))
            cur = c.execute("INSERT INTO order_comments(order_id, body, created) VALUES(?,?,date('now'))", (oid, body))
        return s.ok("Comment added", id=cur.lastrowid)

    @app.get("/admin/products")
    def products(request: Request, q: str = "", category: str = ""):
        s.user(request)
        where, args = ["1=1"], []
        if q:
            where.append("(name LIKE ? OR sku LIKE ?)")
            args += [f"%{q}%"] * 2
        if category:
            where.append("category=?")
            args.append(category)
        order = "stock, id" if s.v2 and request.query_params.get("sort") == "qty" else "id"
        with s.db() as c:
            rows, pager = s.paginate(request, c, f"SELECT * FROM products WHERE {' AND '.join(where)} ORDER BY {order}", args, 15)
            cats = [x[0] for x in c.execute("SELECT DISTINCT category FROM products ORDER BY 1")]
        return s.render(request, "products.html", rows=rows, pager=pager, q=q, cats=cats, category=category,
                        sort=request.query_params.get("sort", ""))

    @app.post("/admin/api/products/{pid}/stock")
    async def product_stock(request: Request, pid: int):
        s.user(request)
        try:
            qty = int((await s.json(request)).get("qty"))
        except (TypeError, ValueError):
            return s.error("qty must be an integer")
        if qty < 0:
            return s.error("qty must be >= 0")
        with s.db() as c:
            one(c, "SELECT id FROM products WHERE id=?", (pid,))
            c.execute("UPDATE products SET stock=? WHERE id=?", (qty, pid))
        return s.ok(f"Stock updated to {qty}", qty=qty)

    @app.post("/admin/api/products/{pid}/status")
    async def product_status(request: Request, pid: int):
        s.user(request)
        enabled = 1 if (await s.json(request)).get("enabled") else 0
        with s.db() as c:
            one(c, "SELECT id FROM products WHERE id=?", (pid,))
            c.execute("UPDATE products SET enabled=? WHERE id=?", (enabled, pid))
        return s.ok("Product enabled" if enabled else "Product disabled", enabled=enabled)

    @app.get("/admin/products/{pid}/edit")
    def product_edit(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = one(c, "SELECT * FROM products WHERE id=?", (pid,))
            cats = [x[0] for x in c.execute("SELECT DISTINCT category FROM products ORDER BY 1")]
        return s.render(request, "product_edit.html", p=p, cats=cats)

    @app.post("/admin/products/{pid}/edit")
    async def product_save(request: Request, pid: int):
        s.user(request)
        f = await s.form(request)
        try:
            price = round(float(f.get("price", "").lstrip("$")), 2)
        except ValueError:
            return s.redirect(request, f"/admin/products/{pid}/edit", "Price must be a number", err=True)
        with s.db() as c:
            p = one(c, "SELECT * FROM products WHERE id=?", (pid,))
            c.execute("UPDATE products SET name=?, category=?, price=? WHERE id=?",
                      (f.get("name") or p["name"], f.get("category") or p["category"], price, pid))
        return s.redirect(request, f"/admin/products/{pid}/edit", "Product saved")

    @app.get("/admin/customers")
    def customers(request: Request, q: str = "", city: str = "", grp: str = ""):
        s.user(request)
        if not getattr(s, "v3", False):  # v1/v2: name/email search only (unchanged)
            args = [f"%{q}%"] * 2 if q else []
            with s.db() as c:
                rows, pager = s.paginate(request, c, "SELECT * FROM customers" + (" WHERE name LIKE ? OR email LIKE ?" if q else "")
                                         + " ORDER BY name", args, 15)
            return s.render(request, "customers.html", rows=rows, pager=pager, q=q)
        where, args = ["1=1"], []  # v3: the grid also filters by city and group
        if q:
            where.append("(name LIKE ? OR email LIKE ?)")
            args += [f"%{q}%"] * 2
        for col, v in (("city", city), ("grp", grp)):
            if v:
                where.append(f"{col}=?")
                args.append(v)
        with s.db() as c:
            rows, pager = s.paginate(request, c, f"SELECT * FROM customers WHERE {' AND '.join(where)} ORDER BY name", args, 15)
            cities = [r[0] for r in c.execute("SELECT DISTINCT city FROM customers ORDER BY city")]
            grps = [r[0] for r in c.execute("SELECT DISTINCT grp FROM customers ORDER BY grp")]
        return s.render(request, "customers.html", rows=rows, pager=pager, q=q, v3f={"city": city, "grp": grp, "cities": cities, "grps": grps})

    @app.get("/admin/customers/{cid}")
    def customer(request: Request, cid: int):
        s.user(request)
        with s.db() as c:
            cu = one(c, "SELECT * FROM customers WHERE id=?", (cid,))
            rows = c.execute("SELECT * FROM orders WHERE customer_id=? ORDER BY id DESC", (cid,)).fetchall()
        return s.render(request, "customer.html", cu=cu, orders=rows)

    @app.get("/admin/coupons")
    def coupons(request: Request):
        s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT * FROM coupons ORDER BY id").fetchall()
        return s.render(request, "coupons.html", rows=rows)

    @app.get("/admin/coupons/new")
    def coupon_new(request: Request):
        s.user(request)
        return s.render(request, "coupon_new.html")

    @app.post("/admin/coupons")
    async def coupon_create(request: Request):
        s.user(request)
        f = await s.form(request)
        code = f.get("code", "").upper()
        try:
            discount = int(f.get("discount", ""))
        except ValueError:
            discount = 0
        if not code or not (1 <= discount <= 100):
            return s.redirect(request, "/admin/coupons/new", "Code and a discount of 1-100% are required", err=True)
        with s.db() as c:
            if c.execute("SELECT 1 FROM coupons WHERE code=?", (code,)).fetchone():
                return s.redirect(request, "/admin/coupons/new", f"Coupon {code} already exists", err=True)
            c.execute("INSERT INTO coupons(code, discount, active) VALUES(?,?,?)", (code, discount, int(f.get("active") == "1")))
        return s.redirect(request, "/admin/coupons", f"Coupon {code} created")

    if s.v2:
        _v2_routes(s)
    if _is_v3(db_path):  # RecallBench v3 (hard pool): only v3 DBs (site_meta.version 3) reach these pages
        s.v3 = True
        s.nav = s.nav + [("My Account", "/account")]
        _v3_routes(s)
    if is_hard(db_path):  # hard set (version 4 DBs only): photos, collections (sites/shop/hard.py)
        from .hard import register
        register(s)
    return app


CARRIERS = ["UPS", "DHL", "FedEx", "USPS"]


def _v2_routes(s: Site) -> None:
    """RecallBench v2 admin pages: order shipping address, tracking numbers and review moderation."""
    app = s.app

    @app.get("/admin/orders/{oid}/address")
    def address_form(request: Request, oid: int):
        s.user(request)
        with s.db() as c:
            o = one(c, "SELECT o.*, c.name AS customer FROM orders o JOIN customers c ON c.id=o.customer_id WHERE o.id=?", (oid,))
        return s.render(request, "order_address.html", o=o)

    @app.post("/admin/orders/{oid}/address")
    async def address_save(request: Request, oid: int):
        s.user(request)
        f = await s.form(request)
        if not all(f.get(k) for k in ("street", "city", "postcode")):
            return s.redirect(request, f"/admin/orders/{oid}/address", "Street, city and postcode are required", err=True)
        with s.db() as c:
            one(c, "SELECT id FROM orders WHERE id=?", (oid,))
            c.execute("UPDATE orders SET ship_street=?, ship_city=?, ship_postcode=? WHERE id=?",
                      (f["street"], f["city"], f["postcode"], oid))
        return s.redirect(request, f"/admin/orders/{oid}", f"Shipping address of order #{oid} updated")

    @app.post("/admin/orders/{oid}/shipments")
    async def shipment_add(request: Request, oid: int):
        s.user(request)
        f = await s.form(request)
        if f.get("carrier") not in CARRIERS or not f.get("tracking"):
            return s.redirect(request, f"/admin/orders/{oid}", "Choose a carrier and enter a tracking number", err=True)
        with s.db() as c:
            one(c, "SELECT id FROM orders WHERE id=?", (oid,))
            c.execute("INSERT INTO shipments(order_id, carrier, tracking, created) VALUES(?,?,?,date('now'))",
                      (oid, f["carrier"], f["tracking"]))
        return s.redirect(request, f"/admin/orders/{oid}", f"Tracking number added to order #{oid}")

    @app.get("/admin/reviews")
    def reviews(request: Request, q: str = "", status: str = "", rating: str = ""):
        s.user(request)
        where, args = ["1=1"], []
        if q:
            where.append("(r.body LIKE ? OR r.author LIKE ?)")
            args += [f"%{q}%"] * 2
        if status:
            where.append("r.status=?")
            args.append(status)
        if rating.isdigit():
            where.append("r.rating=?")
            args.append(int(rating))
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT r.*, p.name AS product, p.category FROM reviews r JOIN products p "
                                     f"ON p.id=r.product_id WHERE {' AND '.join(where)} ORDER BY r.id DESC", args, 15)
        return s.render(request, "reviews.html", rows=rows, pager=pager, q=q, status=status, rating=rating)

    @app.post("/admin/reviews/{rid}/delete")
    async def review_delete(request: Request, rid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            one(c, "SELECT id FROM reviews WHERE id=?", (rid,))
            c.execute("DELETE FROM reviews WHERE id=?", (rid,))
        back = request.headers.get("referer") or "/admin/reviews"
        return s.redirect(request, back if "/admin/reviews" in back else "/admin/reviews", f"Review #{rid} deleted")

    _chore_routes(s)


def _chore_routes(s: Site) -> None:
    """RecallBench v2 chore tier: two read-only reports (low stock, ordered products) and return requests."""
    app = s.app

    @app.get("/admin/reports/low-stock")
    def low_stock(request: Request, below: str = "10"):
        s.user(request)
        n = int(below) if below.isdigit() else 10
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT * FROM products WHERE stock < ? ORDER BY stock, name", (n,), 20)
        return s.render(request, "report_low_stock.html", rows=rows, pager=pager, below=n)

    @app.get("/admin/reports/ordered")
    def ordered(request: Request, q: str = "", status: str = "", date_from: str = "", date_to: str = ""):
        s.user(request)
        where, args = ["1=1"], []
        v3f = None
        if getattr(s, "v3", False):  # v3: the report also filters by order date (v1/v2 unchanged)
            v3f = {"date_from": date_from, "date_to": date_to}
            if date_from:
                where.append("o.created>=?")
                args.append(date_from)
            if date_to:
                where.append("o.created<=?")
                args.append(date_to)
        if q:
            where.append("(p.sku LIKE ? OR p.name LIKE ?)")
            args += [f"%{q}%"] * 2
        if status:
            where.append("o.status=?")
            args.append(status)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT i.id, i.qty, i.price, o.id AS order_id, o.created, o.status, p.sku, p.name "
                                     "FROM order_items i JOIN orders o ON o.id=i.order_id JOIN products p ON p.id=i.product_id "
                                     f"WHERE {' AND '.join(where)} ORDER BY o.id DESC, i.id", args, 20)
        return s.render(request, "report_ordered.html", rows=rows, pager=pager, q=q, status=status, v3f=v3f)

    @app.get("/admin/returns")
    def returns(request: Request, status: str = "", reason: str = ""):
        s.user(request)
        where, args = ["1=1"], []
        if status:
            where.append("r.status=?")
            args.append(status)
        if reason:
            where.append("r.reason=?")
            args.append(reason)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT r.*, p.name AS product FROM returns r JOIN products p ON p.id=r.product_id "
                                     f"WHERE {' AND '.join(where)} ORDER BY r.id DESC", args, 15)
            reasons = [x[0] for x in c.execute("SELECT DISTINCT reason FROM returns ORDER BY 1")]
        return s.render(request, "returns.html", rows=rows, pager=pager, status=status, reason=reason, reasons=reasons)

    def _return(c, rid):
        return one(c, "SELECT r.*, p.name AS product, p.sku, c.name AS customer FROM returns r JOIN products p ON p.id=r.product_id "
                      "JOIN orders o ON o.id=r.order_id JOIN customers c ON c.id=o.customer_id WHERE r.id=?", (rid,))

    @app.get("/admin/returns/{rid}")
    def return_page(request: Request, rid: int):
        s.user(request)
        with s.db() as c:
            x = _return(c, rid)
        return s.render(request, "return.html", x=x)

    def decide(status):
        async def handler(request: Request, rid: int):
            s.user(request)
            f = await s.form(request)
            with s.db() as c:
                x = _return(c, rid)
                if x["status"] != "pending":
                    return s.redirect(request, f"/admin/returns/{rid}", f"Return #{rid} was already {x['status']}", err=True)
                c.execute("UPDATE returns SET status=?, note=? WHERE id=?", (status, f.get("note", "")[:200], rid))
            return s.redirect(request, f"/admin/returns/{rid}", f"Return #{rid} {status}")
        return handler

    app.post("/admin/returns/{rid}/approve")(decide("approved"))
    app.post("/admin/returns/{rid}/reject")(decide("rejected"))


# ------------------------------------------------------------------------------------- RecallBench v3 (hard pool)
def _v3_memos(c, oid) -> list[dict]:
    memos = [dict(m) for m in c.execute("SELECT * FROM creditmemos WHERE order_id=? ORDER BY id", (oid,))]
    for m in memos:
        m["items"] = [dict(x) for x in c.execute("SELECT m.*, p.sku, p.name FROM creditmemo_items m JOIN products p ON p.id=m.product_id "
                                                  "WHERE memo_id=? ORDER BY m.id", (m["id"],))]
    return memos


def _is_v3(db_path: str) -> bool:
    import sqlite3
    c = sqlite3.connect(db_path)
    try:
        return c.execute("SELECT 1 FROM sqlite_master WHERE name='policies'").fetchone() is not None
    finally:
        c.close()


HOLD_REASONS = ["Address mismatch", "New account", "Customer request"]
REJECT_REASONS = ["Spam", "Personal information", "Unverified purchase", "Off topic"]
GROUPS = ["General", "Wholesale", "Retailer", "VIP", "Staff"]
RETURN_REASONS_V3 = ["Damaged on arrival", "Wrong size", "Changed my mind", "Not as described", "Arrived late"]


def _v3_routes(s: Site) -> None:
    """v3 admin flows real stores have: credit memos (new-memo page issues a memo key), shipments (ship page issues a ship
    key; stock is decremented), order holds, customer edit and merge (confirmation page issues a merge key), product
    pricing with a version check (a stale form is rejected), stock adjustments, stock-count batches, supplier price
    lists, carrier manifests, cart price rules with per-customer coupons, a review moderation queue (mass action with a
    page key), the products grid's "Update attributes" mass action (selection token), policies, and a storefront account
    (my orders, my reviews, return requests through a return form key)."""
    import hashlib
    import hmac
    app = s.app

    def tok(request, *parts) -> str:
        return hmac.new(request.state.sess["csrf"].encode(), "|".join(map(str, parts)).encode(), hashlib.sha256).hexdigest()[:20]

    def money(x, default=None):
        try:
            return round(float(str(x).strip().lstrip("$").replace(",", "")), 2)
        except (TypeError, ValueError):
            return default

    def intval(x, default=None):
        try:
            return int(str(x).strip())
        except (TypeError, ValueError):
            return default

    # -- policies ------------------------------------------------------------------------------
    @app.get("/admin/policies")
    def policies(request: Request):
        s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT slug, title FROM policies ORDER BY title").fetchall()
        return s.render(request, "v3_policies.html", rows=rows)

    @app.get("/admin/policies/{slug}")
    def policy(request: Request, slug: str):
        s.user(request)
        with s.db() as c:
            p = one(c, "SELECT slug, title, body FROM policies WHERE slug=?", (slug,))
        return s.render(request, "v3_policy.html", p=p)

    @app.get("/pages/returns")
    def returns_policy(request: Request):
        with s.db() as c:
            p = one(c, "SELECT slug, title, body FROM policies WHERE slug='returns'")
        return s.render(request, "v3_policy.html", p=p)

    # -- orders: credit memos, shipments, holds -----------------------------------------------
    def _order(c, oid):
        return one(c, "SELECT o.*, c.name AS customer, c.grp FROM orders o JOIN customers c ON c.id=o.customer_id WHERE o.id=?", (oid,))

    def _lines(c, oid):
        rows = [dict(x) for x in c.execute("SELECT i.*, p.name, p.sku, p.stock FROM order_items i JOIN products p ON p.id=i.product_id "
                                           "WHERE order_id=? ORDER BY i.rowid", (oid,))]
        refunded = dict(c.execute("SELECT m.product_id, SUM(m.qty) FROM creditmemo_items m JOIN creditmemos cm ON cm.id=m.memo_id "
                                  "WHERE cm.order_id=? GROUP BY m.product_id", (oid,)).fetchall())
        for x in rows:
            x["refunded"] = refunded.get(x["product_id"], 0)
        return rows

    @app.get("/admin/orders/{oid}/creditmemo/new")
    def memo_new(request: Request, oid: int):
        s.user(request)
        with s.db() as c:
            o, lines = _order(c, oid), _lines(c, oid)
        if o["status"] != "complete":
            return s.redirect(request, f"/admin/orders/{oid}", "Only complete orders can be refunded", err=True)
        return s.render(request, "v3_memo_new.html", o=o, lines=lines, memo_key=tok(request, "memo", oid))

    @app.post("/admin/orders/{oid}/creditmemo")
    async def memo_create(request: Request, oid: int):
        s.user(request)
        f = await s.form(request)
        back = f"/admin/orders/{oid}/creditmemo/new"
        if f.get("memo_key") != tok(request, "memo", oid):
            return s.redirect(request, back, "Your memo form expired: open the new credit memo page again", err=True)
        with s.db() as c:
            o, lines = _order(c, oid), _lines(c, oid)
            if o["status"] != "complete":
                return s.redirect(request, f"/admin/orders/{oid}", "Only complete orders can be refunded", err=True)
            out = []
            for x in lines:
                q = intval(f.get(f"qty_{x['product_id']}") or 0)
                if q is None or q < 0 or q > x["qty"] - x["refunded"]:
                    return s.redirect(request, back, f"Invalid quantity to refund for {x['sku']}", err=True)
                if q:
                    out.append((x, q))
            adj = money(f.get("adjustment") or 0)
            if not out or adj is None or adj < 0:
                return s.redirect(request, back, "Enter a quantity to refund (and a valid adjustment fee)", err=True)
            ship = o["shipping"] if f.get("refund_shipping") == "1" else 0.0
            sub = round(sum(q * x["price"] for x, q in out), 2)
            cur = c.execute("INSERT INTO creditmemos(order_id, created, subtotal, shipping, adjustment, total) VALUES(?,date('now'),?,?,?,?)",
                            (oid, sub, ship, adj, round(sub + ship - adj, 2)))
            for x, q in out:
                c.execute("INSERT INTO creditmemo_items(memo_id, product_id, qty, price) VALUES(?,?,?,?)", (cur.lastrowid, x["product_id"], q, x["price"]))
        return s.redirect(request, f"/admin/orders/{oid}", f"Credit memo #{cur.lastrowid} refunded offline")

    @app.get("/admin/orders/{oid}/ship")
    def ship_form(request: Request, oid: int):
        s.user(request)
        with s.db() as c:
            o, lines = _order(c, oid), _lines(c, oid)
        if o["status"] not in ("pending", "processing"):
            return s.redirect(request, f"/admin/orders/{oid}", f"Order #{oid} cannot be shipped", err=True)
        return s.render(request, "v3_ship.html", o=o, lines=lines, ship_key=tok(request, "ship", oid), carriers=CARRIERS)

    @app.post("/admin/orders/{oid}/ship")
    async def ship(request: Request, oid: int):
        s.user(request)
        f = await s.form(request)
        if f.get("ship_key") != tok(request, "ship", oid):
            return s.redirect(request, f"/admin/orders/{oid}/ship", "Your shipment form expired: open the ship page again", err=True)
        if f.get("carrier") not in CARRIERS:
            return s.redirect(request, f"/admin/orders/{oid}/ship", "Choose a carrier", err=True)
        with s.db() as c:
            o, lines = _order(c, oid), _lines(c, oid)
            if o["status"] not in ("pending", "processing"):
                return s.redirect(request, f"/admin/orders/{oid}", f"Order #{oid} cannot be shipped", err=True)
            short = [x for x in lines if x["qty"] > x["stock"]]
            if short:
                return s.redirect(request, f"/admin/orders/{oid}/ship", "Not enough stock: " + ", ".join(
                    f"{x['sku']} ({x['stock']} left, {x['qty']} ordered)" for x in short), err=True)
            for x in lines:
                c.execute("UPDATE products SET stock=stock-? WHERE id=?", (x["qty"], x["product_id"]))
            c.execute("INSERT INTO shipments(order_id, carrier, tracking, created) VALUES(?,?,?,date('now'))", (oid, f["carrier"], f.get("tracking", "")))
            c.execute("UPDATE orders SET status='complete' WHERE id=?", (oid,))
        return s.redirect(request, f"/admin/orders/{oid}", f"Order #{oid} shipped with {f['carrier']}")

    @app.post("/admin/orders/{oid}/hold")
    async def hold(request: Request, oid: int):
        s.user(request)
        f = await s.form(request)
        if f.get("reason") not in HOLD_REASONS:
            return s.redirect(request, f"/admin/orders/{oid}", "Choose a hold reason", err=True)
        with s.db() as c:
            o = _order(c, oid)
            if o["status"] not in ("pending", "processing"):
                return s.redirect(request, f"/admin/orders/{oid}", f"Order #{oid} cannot be put on hold", err=True)
            c.execute("UPDATE orders SET status='holded' WHERE id=?", (oid,))
            c.execute("INSERT INTO order_comments(order_id, body, created) VALUES(?,?,date('now'))", (oid, f"On hold: {f['reason']}"))
        return s.redirect(request, f"/admin/orders/{oid}", f"Order #{oid} is on hold")

    # -- customers: edit, merge ---------------------------------------------------------------
    @app.get("/admin/customers/{cid}/edit")
    def customer_edit(request: Request, cid: int):
        s.user(request)
        with s.db() as c:
            cu = one(c, "SELECT * FROM customers WHERE id=?", (cid,))
        return s.render(request, "v3_customer_edit.html", cu=cu, groups=GROUPS)

    @app.post("/admin/customers/{cid}/edit")
    async def customer_save(request: Request, cid: int):
        s.user(request)
        f = await s.form(request)
        if f.get("group") not in GROUPS or not f.get("name") or "@" not in f.get("email", ""):
            return s.redirect(request, f"/admin/customers/{cid}/edit", "Name, a valid email and a group are required", err=True)
        with s.db() as c:
            one(c, "SELECT id FROM customers WHERE id=?", (cid,))
            c.execute("UPDATE customers SET name=?, email=?, grp=? WHERE id=?", (f["name"], f["email"], f["group"], cid))
        return s.redirect(request, f"/admin/customers/{cid}", "Customer saved")

    @app.get("/admin/customers/{cid}/merge")
    def merge_form(request: Request, cid: int, into: str = ""):
        s.user(request)
        with s.db() as c:
            cu = one(c, "SELECT * FROM customers WHERE id=?", (cid,))
            target = c.execute("SELECT * FROM customers WHERE id=?", (intval(into, 0),)).fetchone() if into else None
            if into and (target is None or target["id"] == cid):
                return s.redirect(request, f"/admin/customers/{cid}/merge", "Choose another existing customer ID", err=True)
            orders = c.execute("SELECT * FROM orders WHERE customer_id=? ORDER BY id", (cid,)).fetchall()
        return s.render(request, "v3_merge.html", cu=cu, target=target, orders=orders,
                        merge_key=tok(request, "merge", cid, target["id"]) if target else "")

    @app.post("/admin/customers/{cid}/merge")
    async def merge(request: Request, cid: int):
        s.user(request)
        f = await s.form(request)
        into = intval(f.get("into"), 0)
        if f.get("merge_key") != tok(request, "merge", cid, into):
            return s.redirect(request, f"/admin/customers/{cid}/merge", "Confirm the merge on the confirmation page", err=True)
        with s.db() as c:
            cu = one(c, "SELECT * FROM customers WHERE id=?", (cid,))
            one(c, "SELECT id FROM customers WHERE id=?", (into,))
            n = c.execute("UPDATE orders SET customer_id=? WHERE customer_id=?", (into, cid)).rowcount
            c.execute("DELETE FROM customers WHERE id=?", (cid,))
        return s.redirect(request, f"/admin/customers/{into}", f"Merged {cu['name']} ({cu['email']}) into this account: {n} orders moved")

    # -- catalog: pricing (version-checked), stock adjustments, mass attribute update ----------
    @app.get("/admin/products/{pid}/pricing")
    def pricing(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = one(c, "SELECT * FROM products WHERE id=?", (pid,))
            adj = c.execute("SELECT * FROM stock_adjustments WHERE product_id=? ORDER BY id DESC", (pid,)).fetchall()
        return s.render(request, "v3_pricing.html", p=p, adj=adj)

    @app.post("/admin/products/{pid}/pricing")
    async def pricing_save(request: Request, pid: int):
        s.user(request)
        f = await s.form(request)
        back = f"/admin/products/{pid}/pricing"
        cost, price = money(f.get("cost")), money(f.get("price"))
        sp = money(f["special_price"]) if f.get("special_price") else None
        if cost is None or price is None or price <= 0 or (f.get("special_price") and sp is None):
            return s.redirect(request, back, "Cost, price and special price must be numbers", err=True)
        with s.db() as c:
            p = one(c, "SELECT * FROM products WHERE id=?", (pid,))
            if intval(f.get("version")) != p["version"]:
                return s.redirect(request, back, "This product was changed since you opened it (version "
                                  f"{p['version']}): reload the page and enter your changes again", err=True)
            c.execute("UPDATE products SET cost=?, price=?, special_price=?, special_to=?, version=version+1 WHERE id=?",
                      (cost, price, sp, f.get("special_to", "") if sp is not None else "", pid))
        return s.redirect(request, back, "Pricing saved")

    @app.post("/admin/products/{pid}/adjust-stock")
    async def adjust(request: Request, pid: int):
        s.user(request)
        f = await s.form(request)
        back = f"/admin/products/{pid}/pricing"
        delta = intval(f.get("delta"))
        if not delta or not f.get("reason"):
            return s.redirect(request, back, "Enter a non-zero quantity change and a reason", err=True)
        with s.db() as c:
            p = one(c, "SELECT * FROM products WHERE id=?", (pid,))
            if p["stock"] + delta < 0:
                return s.redirect(request, back, f"Stock cannot go below 0 ({p['stock']} in stock)", err=True)
            c.execute("UPDATE products SET stock=stock+? WHERE id=?", (delta, pid))
            c.execute("INSERT INTO stock_adjustments(product_id, delta, reason, created) VALUES(?,?,?,date('now'))", (pid, delta, f["reason"]))
        return s.redirect(request, back, f"Stock adjusted by {delta:+d} to {p['stock'] + delta}")

    def _sel_ids(request, sel):
        ids, _, sig = (sel or "").partition(".")
        if not ids or sig != tok(request, "sel", ids):
            return None
        return [int(x) for x in ids.split("-")]

    @app.post("/admin/products/mass-select")
    async def mass_select(request: Request):
        s.user(request)
        await s.form(request)
        ids = sorted({int(x) for x in (await request.form()).getlist("ids") if str(x).isdigit()})
        if not ids:
            return s.redirect(request, request.headers.get("referer") or "/admin/products", "Select at least one product", err=True)
        key = "-".join(map(str, ids))
        return s.redirect(request, f"/admin/products/attributes?sel={key}.{tok(request, 'sel', key)}")

    @app.get("/admin/products/attributes")
    def attributes(request: Request, sel: str = ""):
        s.user(request)
        ids = _sel_ids(request, sel)
        if ids is None:
            return s.redirect(request, "/admin/products", "Select products on the grid first", err=True)
        with s.db() as c:
            rows = c.execute(f"SELECT * FROM products WHERE id IN ({','.join('?' * len(ids))}) ORDER BY id", ids).fetchall()
        return s.render(request, "v3_attributes.html", rows=rows, sel=sel)

    @app.post("/admin/products/attributes")
    async def attributes_save(request: Request):
        s.user(request)
        f = await s.form(request)
        ids = _sel_ids(request, f.get("sel"))
        if ids is None:
            return s.redirect(request, "/admin/products", "Your selection expired: select the products again", err=True)
        if f.get("featured") not in ("0", "1"):
            return s.redirect(request, f"/admin/products/attributes?sel={f.get('sel')}", "Choose a value for Featured", err=True)
        with s.db() as c:
            c.execute(f"UPDATE products SET featured=? WHERE id IN ({','.join('?' * len(ids))})", [int(f["featured"]), *ids])
        return s.redirect(request, "/admin/products", f"Updated attributes of {len(ids)} product(s)")

    # -- stock counts, supplier price lists, carrier manifests --------------------------------
    @app.get("/admin/stock-counts")
    def counts(request: Request):
        s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT s.*, (SELECT COUNT(*) FROM stock_count_lines l WHERE l.count_id=s.id) AS n FROM stock_counts s "
                             "ORDER BY id DESC").fetchall()
        return s.render(request, "v3_counts.html", rows=rows)

    @app.get("/admin/stock-counts/{cid}")
    def count(request: Request, cid: int):
        s.user(request)
        with s.db() as c:
            b = one(c, "SELECT * FROM stock_counts WHERE id=?", (cid,))
            rows, pager = s.paginate(request, c, "SELECT * FROM stock_count_lines WHERE count_id=? ORDER BY id", (cid,), 20)
        return s.render(request, "v3_count.html", b=b, rows=rows, pager=pager)

    @app.post("/admin/stock-counts/{cid}/lines/{lid}/recount")
    async def recount(request: Request, cid: int, lid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            one(c, "SELECT id FROM stock_count_lines WHERE id=? AND count_id=?", (lid, cid))
            c.execute("UPDATE stock_count_lines SET flag='recount' WHERE id=?", (lid,))
        back = request.headers.get("referer") or f"/admin/stock-counts/{cid}"
        return s.redirect(request, back if f"/admin/stock-counts/{cid}" in back else f"/admin/stock-counts/{cid}", f"Line {lid} flagged for recount")

    @app.get("/admin/price-lists")
    def price_lists(request: Request):
        s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT * FROM price_lists ORDER BY id DESC").fetchall()
        return s.render(request, "v3_price_lists.html", rows=rows)

    @app.get("/admin/price-lists/{lid}")
    def price_list(request: Request, lid: int):
        s.user(request)
        with s.db() as c:
            b = one(c, "SELECT * FROM price_lists WHERE id=?", (lid,))
            rows, pager = s.paginate(request, c, "SELECT * FROM price_list_lines WHERE list_id=? ORDER BY id", (lid,), 20)
        from .seed import TODAY_V3
        return s.render(request, "v3_price_list.html", b=b, rows=rows, pager=pager, today=TODAY_V3)

    @app.get("/admin/manifests")
    def manifests(request: Request):
        s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT * FROM manifests ORDER BY id DESC").fetchall()
        return s.render(request, "v3_manifests.html", rows=rows)

    @app.get("/admin/manifests/{mid}")
    def manifest(request: Request, mid: int):
        s.user(request)
        with s.db() as c:
            b = one(c, "SELECT * FROM manifests WHERE id=?", (mid,))
            rows = c.execute("SELECT * FROM manifest_lines WHERE manifest_id=? ORDER BY id", (mid,)).fetchall()
        return s.render(request, "v3_manifest.html", b=b, rows=rows)

    # -- marketing: cart price rules, review moderation queue ---------------------------------
    @app.get("/admin/cart-rules")
    def rules(request: Request):
        s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT r.*, c.name AS customer, c.email FROM cart_rules r LEFT JOIN customers c ON c.id=r.customer_id "
                             "ORDER BY r.id DESC").fetchall()
        return s.render(request, "v3_rules.html", rows=rows)

    @app.get("/admin/cart-rules/new")
    def rule_new(request: Request):
        s.user(request)
        return s.render(request, "v3_rule_new.html")

    @app.post("/admin/cart-rules")
    async def rule_create(request: Request):
        s.user(request)
        f = await s.form(request)
        disc, uses = intval(f.get("discount")), intval(f.get("uses_per_customer") or 0)
        if not f.get("name") or disc is None or not 1 <= disc <= 100 or uses is None or uses < 0:
            return s.redirect(request, "/admin/cart-rules/new", "A name and a discount of 1-100% are required", err=True)
        with s.db() as c:
            cid = None
            if f.get("customer_email"):
                e = f["customer_email"].strip()
                hit = c.execute("SELECT id FROM customers WHERE email=?", (e,)).fetchall() or \
                    c.execute("SELECT id FROM customers WHERE lower(email)=lower(?)", (e,)).fetchall()
                if len(hit) != 1:
                    return s.redirect(request, "/admin/cart-rules/new", f"No single customer with the email {e}", err=True)
                cid = hit[0]["id"]
            cur = c.execute("INSERT INTO cart_rules(name, discount, customer_id, uses_per_customer, to_date, active) VALUES(?,?,?,?,?,1)",
                            (f["name"], disc, cid, uses, f.get("to_date", "")))
        return s.redirect(request, f"/admin/cart-rules/{cur.lastrowid}", "Rule saved: now generate its coupon code")

    @app.get("/admin/cart-rules/{rid}")
    def rule_page(request: Request, rid: int):
        s.user(request)
        with s.db() as c:
            x = one(c, "SELECT r.*, c.name AS customer, c.email FROM cart_rules r LEFT JOIN customers c ON c.id=r.customer_id WHERE r.id=?", (rid,))
            codes = c.execute("SELECT * FROM coupons WHERE rule_id=? ORDER BY id", (rid,)).fetchall()
        return s.render(request, "v3_rule.html", x=x, codes=codes)

    @app.post("/admin/cart-rules/{rid}/coupons")
    async def rule_coupon(request: Request, rid: int):
        s.user(request)
        f = await s.form(request)
        code = f.get("code", "").strip().upper()
        with s.db() as c:
            x = one(c, "SELECT * FROM cart_rules WHERE id=?", (rid,))
            if not code or c.execute("SELECT 1 FROM coupons WHERE code=?", (code,)).fetchone():
                return s.redirect(request, f"/admin/cart-rules/{rid}", f"Enter a new coupon code ({code or 'empty'} is taken or empty)", err=True)
            c.execute("INSERT INTO coupons(code, discount, active, rule_id) VALUES(?,?,1,?)", (code, x["discount"], rid))
        return s.redirect(request, f"/admin/cart-rules/{rid}", f"Coupon {code} generated")

    @app.get("/admin/reviews/moderate")
    def moderate(request: Request, date_from: str = "", date_to: str = ""):
        s.user(request)
        where, args = ["r.status='pending'"], []
        if date_from:
            where.append("r.created >= ?")
            args.append(date_from)
        if date_to:
            where.append("r.created <= ?")
            args.append(date_to)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT r.*, p.name AS product, p.sku FROM reviews r JOIN products p ON p.id=r.product_id "
                                     f"WHERE {' AND '.join(where)} ORDER BY r.created, r.rowid", args, 20)
        return s.render(request, "v3_moderate.html", rows=rows, pager=pager, date_from=date_from, date_to=date_to,
                        mass_key=tok(request, "reviews-mass"), reasons=REJECT_REASONS)

    @app.post("/admin/reviews/mass")
    async def moderate_mass(request: Request):
        s.user(request)
        f = await s.form(request)
        back = request.headers.get("referer") or "/admin/reviews/moderate"
        back = back if "/admin/reviews/moderate" in back else "/admin/reviews/moderate"
        if f.get("mass_key") != tok(request, "reviews-mass"):
            return s.redirect(request, back, "The moderation form expired: reload the queue", err=True)
        ids = sorted({int(x) for x in (await request.form()).getlist("ids") if str(x).isdigit()})
        action, reason = f.get("action"), f.get("reason", "")
        if not ids or action not in ("approve", "reject") or (action == "reject" and reason not in REJECT_REASONS):
            return s.redirect(request, back, "Select reviews, an action and (to reject) a reason", err=True)
        with s.db() as c:
            q = ','.join('?' * len(ids))
            if c.execute(f"SELECT COUNT(*) FROM reviews WHERE rowid IN ({q}) AND status='pending'", ids).fetchone()[0] != len(ids):
                return s.redirect(request, back, "Only pending reviews can be moderated", err=True)
            c.execute(f"UPDATE reviews SET status=?, moderation_note=? WHERE rowid IN ({q})",
                      ["approved" if action == "approve" else "rejected", "" if action == "approve" else reason, *ids])
        return s.redirect(request, back, f"{len(ids)} review(s) {'approved' if action == 'approve' else 'rejected'}")

    # -- storefront account: my orders, my reviews, return requests ---------------------------
    def _me(c, request):
        u = s.user(request)
        if not u.get("customer_id"):
            return None
        return one(c, "SELECT * FROM customers WHERE id=?", (u["customer_id"],))

    @app.get("/account")
    def account(request: Request):
        with s.db() as c:
            me = _me(c, request)
            rows = c.execute("SELECT * FROM orders WHERE customer_id=? ORDER BY created DESC, id DESC", (me["id"],)).fetchall()
        return s.render(request, "v3_account.html", acct=me, rows=rows)

    @app.get("/account/reviews")
    def my_reviews(request: Request):
        with s.db() as c:
            _me(c, request)
            rows = c.execute("SELECT r.*, p.name AS product FROM reviews r JOIN products p ON p.id=r.product_id WHERE r.user_id=1 "
                             "ORDER BY r.created DESC, r.rowid DESC").fetchall()
        return s.render(request, "v3_my_reviews.html", rows=rows)

    def _my_order(c, request, oid):
        me = _me(c, request)
        o = one(c, "SELECT * FROM orders WHERE id=? AND customer_id=?", (oid, me["id"]))
        lines = [dict(x) for x in c.execute("SELECT i.*, p.name, p.sku, p.final_sale FROM order_items i JOIN products p ON "
                                            "p.id=i.product_id WHERE order_id=? ORDER BY i.rowid", (oid,))]
        asked = {x[0] for x in c.execute("SELECT product_id FROM returns WHERE order_id=?", (oid,))}
        for x in lines:
            x["returned"] = x["product_id"] in asked
        return o, lines

    @app.get("/account/orders/{oid}")
    def my_order(request: Request, oid: int):
        with s.db() as c:
            o, lines = _my_order(c, request, oid)
        return s.render(request, "v3_my_order.html", o=o, lines=lines)

    @app.get("/account/orders/{oid}/return")
    def return_form(request: Request, oid: int):
        with s.db() as c:
            o, lines = _my_order(c, request, oid)
        if o["status"] != "complete":
            return s.redirect(request, f"/account/orders/{oid}", "Only delivered (complete) orders can be returned", err=True)
        return s.render(request, "v3_return_form.html", o=o, lines=lines, rma_key=tok(request, "rma", oid), reasons=RETURN_REASONS_V3)

    @app.post("/account/orders/{oid}/return")
    async def return_create(request: Request, oid: int):
        f = await s.form(request)
        back = f"/account/orders/{oid}/return"
        if f.get("rma_key") != tok(request, "rma", oid):
            return s.redirect(request, back, "Your return form expired: open it again", err=True)
        with s.db() as c:
            o, lines = _my_order(c, request, oid)
            if o["status"] != "complete":
                return s.redirect(request, f"/account/orders/{oid}", "Only delivered (complete) orders can be returned", err=True)
            out = []
            for x in lines:
                if f.get(f"item_{x['product_id']}") != "1":
                    continue
                q, reason = intval(f.get(f"qty_{x['product_id']}")), f.get(f"reason_{x['product_id']}")
                if x["returned"] or q is None or not 1 <= q <= x["qty"] or reason not in RETURN_REASONS_V3:
                    return s.redirect(request, back, f"Check the quantity and reason for {x['name']} (or it was already requested)", err=True)
                out.append((x, q, reason))
            if not out:
                return s.redirect(request, back, "Select at least one item to return", err=True)
            for x, q, reason in out:
                c.execute("INSERT INTO returns(order_id, product_id, qty, reason, status, requested, note) VALUES(?,?,?,?,'pending',date('now'),'')",
                          (oid, x["product_id"], q, reason))
        return s.redirect(request, f"/account/orders/{oid}", f"Return requested for {len(out)} item(s)")
