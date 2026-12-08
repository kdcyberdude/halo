"""shop: hard-set rows and pages (version 4; see sites/hard.py).

Data (all seeded from the seed alone):
  - 36 canvas totes and 12 mugs whose print (1-3 motifs) exists only in the product photo; merchants upload photos,
    the catalog has no "design" attribute. Collections (Catalog › Collections) group products by theme; a few already
    hold a matching tote or mug.
  - 30 snack bars whose nutrition facts exist only on the photographed wrapper (the listing has name and price).
  - Three product lines (Pantry, Cleaning, Bath) whose weekly cover chart is emailed by Inventory Insights (mail site);
    chart_lines() is the one source both sites build from.
Pages: product photos on the storefront list and product page, /admin/collections (add a product by SKU, remove)."""
from __future__ import annotations

from random import Random

from fastapi import Request

from ..base import WORDS, one
from ..hard import SCHEMA_MEDIA, Media, add_media_route, next_id

SCHEMA = SCHEMA_MEDIA + """
ALTER TABLE products ADD COLUMN photo TEXT;
CREATE TABLE collections(id INTEGER PRIMARY KEY, name TEXT UNIQUE, created TEXT);
CREATE TABLE collection_items(collection_id INTEGER, product_id INTEGER, added TEXT, PRIMARY KEY(collection_id, product_id));
"""

MOTIFS = ("cassette tape", "bicycle", "anchor", "cactus", "sun", "umbrella", "fish", "house")
COLLECTIONS = {"cassette tape": "Retro Picks", "bicycle": "Bike Week", "anchor": "Harbor Days", "cactus": "Desert Bloom",
               "sun": "Sunshine Edit", "umbrella": "Rainy Day", "fish": "Gone Fishing", "house": "Home Sweet Home"}
FABRICS = [((70, 90, 120), (245, 240, 230)), ((226, 210, 180), (30, 30, 30)), ((40, 40, 45), (240, 220, 120)),
           ((180, 60, 60), (250, 245, 235)), ((120, 150, 110), (25, 35, 25)), ((235, 235, 228), (40, 60, 140))]
BG = [(235, 228, 220), (225, 232, 236), (238, 234, 226), (228, 226, 236)]
BRANDS = ["Trailmix Co", "Peak Fuel", "Oatlands", "Granite Bar", "NutriCrate", "Summit Bites"]
FLAVORS = ["Dark Chocolate Sea Salt", "Peanut Butter Crunch", "Almond Coconut", "Blueberry Oat", "Lemon Cashew",
           "Cookie Dough", "Salted Caramel", "Cinnamon Roll", "Mocha Hazelnut", "Apple Pie", "Double Chocolate",
           "Maple Pecan"]
WRAPS = [(120, 40, 90), (30, 90, 150), (190, 90, 30), (40, 120, 80), (90, 60, 140), (160, 40, 40)]
LINES = {"Pantry": ("PAN", ["Rolled Oats 1 kg", "Basmati Rice 2 kg", "Olive Oil 750 ml", "Penne Pasta 500 g", "Wildflower Honey 340 g",
                            "Chickpeas 400 g", "Peanut Butter 500 g", "Ground Coffee 250 g", "Green Lentils 1 kg",
                            "Tomato Passata 700 g", "Sea Salt 500 g", "Brown Sugar 1 kg"]),
         "Cleaning": ("CLN", ["Dish Soap 500 ml", "Laundry Liquid 2 L", "Glass Cleaner 750 ml", "Sponges 6-pack", "Bleach 1 L",
                              "Floor Cleaner 1 L", "Microfibre Cloths 4-pack", "Bin Bags 30-pack", "Oven Cleaner 500 ml",
                              "Descaler 500 ml", "Fabric Softener 1 L", "Scrub Brush"]),
         "Bath": ("BTH", ["Shampoo 400 ml", "Conditioner 400 ml", "Body Wash 500 ml", "Hand Soap 300 ml", "Toothpaste 100 ml",
                          "Bath Salts 1 kg", "Cotton Pads 100-pack", "Shower Gel 250 ml", "Face Wash 150 ml",
                          "Bamboo Toothbrush 4-pack", "Body Lotion 400 ml", "Lip Balm 3-pack"])}
REORDER = {"Pantry": 3, "Cleaning": 4, "Bath": 2}


def chart_lines(seed: int) -> dict:
    """Per line: products [(sku, name, stock)], reorder point and the bars of weeks 47 and 48 [(sku, name, weeks)]."""
    r = Random(f"hard:chart:{seed}")
    out = {}
    for line, (pre, names) in LINES.items():
        nums = r.sample(range(1000, 9999), len(names))
        prods = [(f"{pre}-{n}", nm, r.randint(6, 90)) for n, nm in zip(nums, names)]
        line_x = REORDER[line]
        weeks = {}
        for wk in (47, 48):
            shown = r.sample(prods, r.randint(9, 11))
            low = set(r.sample(range(len(shown)), r.randint(3, 5)))
            bars = []
            for k, (sku, nm, _) in enumerate(sorted(shown)):
                v = round(r.uniform(0.3, line_x - 0.7), 1) if k in low else round(r.uniform(line_x + 0.7, 9.6), 1)
                bars.append((sku, nm, v))
            weeks[wk] = bars
        out[line] = {"products": prods, "reorder": line_x, "weeks": weeks}
    return out


def _name_pool(r: Random, taken: set, n: int, fmt) -> list[str]:
    out = []
    while len(out) < n:
        x = fmt(r)
        if x not in taken:
            taken.add(x)
            out.append(x)
    return out


def extend(seed: int, d: dict) -> dict:
    r = Random(f"hard:shop:{seed}")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    media = Media("shop", seed)
    prods = d["products"]
    names, skus = {p["name"] for p in prods}, {p["sku"] for p in prods}
    pid = [next_id(prods)]

    def add(sku, name, cat, price, stock, desc, photo=None):
        p = {"id": pid[0], "sku": sku, "name": name, "category": cat, "price": price, "stock": stock, "enabled": 1,
             "description": desc, "cost": round(price * 0.55, 2), "version": 1, "special_price": None, "special_to": "",
             "featured": 0, "price_locked": 0, "final_sale": 0, "photo": photo}
        assert sku not in skus
        skus.add(sku)
        prods.append(p)
        pid[0] += 1
        return p

    # -- totes and mugs: every motif is the main motif of 3-6 totes, and also appears on others' multi-motif prints
    adj = [w.capitalize() for w in WORDS]
    tote_names = _name_pool(r, names, 36, lambda r: f"{r.choice(adj)} {r.choice(['Canvas', 'Cotton', 'Jute', 'Denim'])} Tote")
    mug_names = _name_pool(r, names, 12, lambda r: f"{r.choice(adj)} Stoneware Mug")
    prints = []
    for k in range(36):
        n = r.choice((1, 1, 2, 2, 3))
        prints.append(r.sample(MOTIFS, n))
    for m in MOTIFS:  # each motif on at least 3 totes
        while sum(m in x for x in prints) < 3:
            k = r.randrange(36)
            if m not in prints[k] and len(prints[k]) < 3:
                prints[k].append(m)
    totes = []
    for k, (nm, mot) in enumerate(zip(tote_names, prints)):
        fab, ink = r.choice(FABRICS)
        url = media.add("tote", {"motifs": mot, "bg": list(r.choice(BG)), "fabric": list(fab), "ink": list(ink), "item": "tote"})
        totes.append((add(f"TOT-{2000 + 37 * k + r.randint(0, 30)}", nm, "Tote Bags", round(r.randrange(1400, 3500, 50) / 100, 2),
                          r.randint(4, 60), "Heavy cotton tote with a screen-printed design (see photo).", url), mot))
    mugs = []
    for k, nm in enumerate(mug_names):
        m = MOTIFS[k % len(MOTIFS)] if k < len(MOTIFS) else r.choice(MOTIFS)
        fab, ink = r.choice(FABRICS[1:2] + FABRICS[5:])
        url = media.add("tote", {"motifs": [m], "bg": list(r.choice(BG)), "fabric": list(fab), "ink": list(ink), "item": "mug"})
        mugs.append((add(f"MUG-{3000 + 41 * k + r.randint(0, 30)}", nm, "Mugs", round(r.randrange(900, 2200, 50) / 100, 2),
                         r.randint(4, 40), "Stoneware mug with a printed design (see photo).", url), [m]))
    d["collections"] = [{"id": i + 1, "name": COLLECTIONS[m], "created": "2026-10-01"} for i, m in enumerate(MOTIFS)]
    items = []
    for i, m in enumerate(MOTIFS):  # some collections already hold one matching tote and a matching mug
        if r.random() < 0.6:
            items.append({"collection_id": i + 1, "product_id": r.choice([p for p, mot in totes if m in mot])["id"], "added": "2026-10-15"})
        mug = [p for p, mot in mugs if m in mot]
        if mug and r.random() < 0.7:
            items.append({"collection_id": i + 1, "product_id": mug[0]["id"], "added": "2026-10-16"})
    d["collection_items"] = items

    # -- snack bars: nutrition facts only on the wrapper photo
    bar_names = _name_pool(r, names, 30, lambda r: f"{r.choice(BRANDS)} {r.choice(FLAVORS)} Bar")
    prot_lo, prot_hi = [8, 9, 10, 11, 12, 13], [16, 17, 21, 22, 24, 25, 26, 28]
    for k, nm in enumerate(bar_names):
        brand = next(b for b in BRANDS if nm.startswith(b))
        flavor = nm[len(brand) + 1:-4]
        protein = r.choice(prot_hi if r.random() < 0.55 else prot_lo)
        sugar = r.choice([2, 3, 4, 5, 6, 9, 10, 11, 12, 14, 15, 17])
        fat, carbs = r.randint(5, 14), r.randint(14, 32)
        grams = r.choice([45, 50, 55, 60, 65])
        spec = {"brand": brand, "flavor": flavor, "weight": f"{grams / 28.35:.1f} oz ({grams} g)", "wrap": list(r.choice(WRAPS)),
                "grams": grams, "kcal": 4 * (protein + carbs) + 9 * fat, "fat": fat, "sodium": r.randrange(60, 260, 10),
                "carbs": carbs, "fiber": r.randint(1, 9), "sugar": sugar, "protein": protein}
        add(f"BAR-{4000 + 29 * k + r.randint(0, 25)}", nm, "Snack Bars", round(r.randrange(149, 400, 10) / 100, 2),
            r.randint(8, 80), "Single bar. Nutrition facts are printed on the wrapper (see photo).", media.add("bar_pack", spec))
    seen = set()  # no two bars at one price (no ties for "the cheapest"); uses no randomness, so later rows are unchanged
    for p in d["products"]:
        if p["category"] == "Snack Bars":
            while p["price"] in seen:
                p["price"] = round(p["price"] + 0.05, 2)
            seen.add(p["price"])

    # -- chart product lines (stock lives here; the weekly charts are mailed, see chart_lines)
    for line, x in chart_lines(seed).items():
        for sku, nm, stock in x["products"]:
            add(sku, f"{nm} ({line})" if f"{nm} ({line})" not in names else f"{nm} ({line}, {sku})", line,
                round(r.randrange(199, 1999, 10) / 100, 2), stock, f"{nm} from our {line.lower()} range.")
    d["hard_media"] = media.rows
    return d


def nutrition(d: dict) -> dict[int, dict]:
    """product id -> the wrapper spec drawn in its photo (for samplers and tests; never served)."""
    import json
    specs = {f"/media/{m['token']}.png": json.loads(m["spec"]) for m in d["hard_media"] if m["kind"] == "bar_pack"}
    return {p["id"]: specs[p["photo"]] for p in d["products"] if p.get("photo") in specs}


def prints(d: dict) -> dict[int, list[str]]:
    """product id -> motifs of its print (totes and mugs)."""
    import json
    specs = {f"/media/{m['token']}.png": json.loads(m["spec"]) for m in d["hard_media"] if m["kind"] == "tote"}
    return {p["id"]: specs[p["photo"]]["motifs"] for p in d["products"] if p.get("photo") in specs}


def register(s) -> None:
    s.hard = True
    add_media_route(s)
    app = s.app

    @app.get("/admin/collections")
    def collections(request: Request):
        s.user(request)
        with s.db() as c:
            rows = [dict(x) for x in c.execute("SELECT co.*, (SELECT COUNT(*) FROM collection_items ci WHERE "
                                                "ci.collection_id=co.id) AS n FROM collections co ORDER BY name")]
        return s.render(request, "hard_collections.html", rows=rows)

    @app.get("/admin/collections/{cid}")
    def collection(request: Request, cid: int):
        s.user(request)
        with s.db() as c:
            co = one(c, "SELECT * FROM collections WHERE id=?", (cid,))
            items = [dict(x) for x in c.execute("SELECT p.*, ci.added FROM collection_items ci JOIN products p ON "
                                                 "p.id=ci.product_id WHERE ci.collection_id=? ORDER BY p.name", (cid,))]
        return s.render(request, "hard_collection.html", co=co, items=items)

    @app.post("/admin/collections/{cid}/items")
    async def collection_add(request: Request, cid: int):
        s.user(request)
        f = await s.form(request)
        sku = f.get("sku", "").strip().upper()
        with s.db() as c:
            co = one(c, "SELECT * FROM collections WHERE id=?", (cid,))
            p = c.execute("SELECT * FROM products WHERE upper(sku)=?", (sku,)).fetchone()
            if not p:
                return s.redirect(request, f"/admin/collections/{cid}", f"No product with SKU {sku or '(empty)'}", err=True)
            if c.execute("SELECT 1 FROM collection_items WHERE collection_id=? AND product_id=?", (cid, p["id"])).fetchone():
                return s.redirect(request, f"/admin/collections/{cid}", f"{p['name']} is already in {co['name']}", err=True)
            c.execute("INSERT INTO collection_items(collection_id, product_id, added) VALUES(?,?,date('now'))", (cid, p["id"]))
        return s.redirect(request, f"/admin/collections/{cid}", f"Added {p['name']} to {co['name']}")

    @app.post("/admin/collections/{cid}/items/{pid}/remove")
    async def collection_remove(request: Request, cid: int, pid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            co = one(c, "SELECT * FROM collections WHERE id=?", (cid,))
            n = c.execute("DELETE FROM collection_items WHERE collection_id=? AND product_id=?", (cid, pid)).rowcount
        return s.redirect(request, f"/admin/collections/{cid}", f"Removed from {co['name']}" if n else "Not in this collection",
                          err=not n)
