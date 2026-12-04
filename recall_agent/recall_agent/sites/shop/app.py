"""shop: a Magento-like storefront plus admin panel."""
from pathlib import Path

from fastapi import Request

from ..base import Site, one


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
        return s.render(request, "order.html", o=o, items=items, comments=comments, ships=ships)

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
    def customers(request: Request, q: str = ""):
        s.user(request)
        args = [f"%{q}%"] * 2 if q else []
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT * FROM customers" + (" WHERE name LIKE ? OR email LIKE ?" if q else "")
                                     + " ORDER BY name", args, 15)
        return s.render(request, "customers.html", rows=rows, pager=pager, q=q)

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
    def ordered(request: Request, q: str = "", status: str = ""):
        s.user(request)
        where, args = ["1=1"], []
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
        return s.render(request, "report_ordered.html", rows=rows, pager=pager, q=q, status=status)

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
