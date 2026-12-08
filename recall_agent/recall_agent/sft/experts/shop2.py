"""Experts for the shop train templates (second half)."""
from __future__ import annotations

import re

from ..core import T_HELPER, card_note, expert, link, parse_cards, ref


def _card(cards, tail):
    """The recorded POST whose path ends with `tail` (e.g. /pricing), or None."""
    return next((x for x in cards if x.method == "POST" and x.path.endswith(tail)), None)


def _key(card):
    """The name of a card's path parameter: /admin/customers/{customer_id}/edit -> customer_id."""
    return re.search(r"\{(\w+)\}", card.path).group(1)


def _names(s):
    """'A, B and C' as written in the task text -> ['A', 'B', 'C']."""
    return re.split(r", | and ", s)


def _join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _check(out, n, what):
    """The 'item | read-back' lines of a change script; raises unless there are n and no error (the script itself
    raises on a wrong read-back)."""
    lines = [x for x in out.splitlines() if " | " in x]
    if len(lines) != n or "Error" in out:
        raise RuntimeError(f"{what} read-back failed ({len(lines)} of {n}): {out[-300:]}")
    return lines


@expert("shop.v3.vip_tiers", browser_first=True)
def vip_tiers(c):
    cities = _names(c.p["cities"])
    home = (yield c.browse("Find the store policies and customer list.", "/admin"))[-1]
    pol = link(home, "Stores . Policies")
    custs = link(home, "Customers . All Customers")
    orders = link(home, "Sales . Orders")
    policy = (yield c.browse("Find the loyalty policy.", pol))[-1]
    loyalty = link(policy, r"Loyalty program \(VIP group\)")
    out = yield c.first("Read the loyalty policy and sample the customer and order listings.",
                        f'print(view("{loyalty}"))\nprint(view("{custs}")[:700])\nprint(view("{orders}")[:900])')
    year, vip = re.search(r"net spend in (\d{4}) is at least \$(\d+)", out).groups()
    cust = re.search(r"\[(/admin/customers/\d+)\]", out).group(1)
    order = re.search(r"\[(/admin/orders/\d+)\] \| \S+ \| [^|]+ \| complete", out).group(1)
    out = yield c.py("Read a customer detail and a complete order to find how refunds are shown.",
                     f'print(view("{cust}"))\nprint(view("{order}")[:700])')
    seen = "Memo #" in out
    if not seen:
        code = f'''print(view("{custs}?city={cities[0]}")[:500])
for o in rows(pages("{orders}?status=complete"), 5):
    if "[" in o[0]:
        v = view(re.search(r"\\[(\\S+)\\]", o[0]).group(1))
        if "No credit memos" not in v:
            print(v[:500])
            break'''
        out = yield c.py("Find one refunded order and inspect the city filter.", code)
        if "refunded $" not in out:
            raise RuntimeError("no order with a credit memo found")
    out = yield c.py(
        f"For {year}, subtract refunds from complete-order totals. Move qualifying customers to VIP at ${vip} and "
        "VIP customers below the threshold to General. Keep Wholesale and Staff unchanged. Calculate the changes by city.",
        f'''ch = []
for city in {cities!r}:
    for c in rows(pages("{custs}?city=" + city), 4):
        if "[" not in c[0] or c[3] in ("Wholesale", "Staff"):
            continue
        name, url = re.match(r"(.+) \\[(\\S+)\\]", c[0]).groups()
        net = 0
        for o in rows(view(url), 4):
            if o[2] == "complete" and o[1].startswith("{year}"):
                v = view(re.search(r"\\[(\\S+)\\]", o[0]).group(1))
                net += float(o[3].strip("$")) - sum(float(x) for x in re.findall(r"refunded \\$([\\d.]+)", v))
        new = "VIP" if round(net, 2) >= {vip} else "General" if c[3] == "VIP" else c[3]
        if new != c[3]:
            ch.append([url.split("/")[-1], name, c[1], new])
            print(ch[-1][0], name, city, c[3], round(net, 2), "->", new)
json.dump(ch, open("changes.json", "w"))
print(len(ch), "customers to change")''')
    n = int(re.search(r"(\d+) customers to change", out).group(1))
    if not n:
        yield c.reply("The existing groups match the policy.", "No customer in those cities needs a group change.")
        return
    targets = re.findall(r"^(\d+) .+ -> (VIP|General)$", out, re.M)
    if len(targets) != n:
        raise RuntimeError("Customer list was incomplete")

    def edit_group(cid, group, thought):
        customer = (yield c.browse(thought, f"{custs}/{cid}"))[-1]
        edit = (yield c.browse("Open the customer's edit form.", link(customer, "Edit")))[-1]
        yield c.act(f"Set Group to {group} and save; keep the name and email as shown.",
                    ("select", "Group", ref(edit, "combobox", "Group"), group),
                    ("click", "Save Customer", ref(edit, "button", "Save Customer"), None))

    cid, group = targets[0]
    yield from edit_group(cid, group, f"{n} customers need changes. Open customer {cid} and update the first one in the browser.")
    look = yield c.lookup("change a customer's group", think="Find the request the Save Customer button just sent.")
    card = _card(parse_cards(look), "/edit")
    start = 1
    verify = f'''new = re.search(r"group (\\w+)", view("{custs}/" + cid)).group(1)
    if new != grp:
        print("STOP", cid, new)
        break
    print(cid, "|", new)'''
    if card and {"name", "email", "group"}.issubset(card.params):
        out = yield c.py(
            card_note(card, "saves the customer") + " Check the first change, then use each customer's own name and email for the rest.",
            f'''for i, (cid, name, email, grp) in enumerate(json.load(open("changes.json"))):
    if i:
        try:
            replay("{card.id}", {_key(card)}=int(cid), name=name, email=email, group=grp)
        except IndexError:
            print("Replay returned no response for", cid)
    {verify}''')
        start = len(re.findall(r"^\d+ \| (?:VIP|General)$", out, re.M))
    if start < n:
        for cid, group in targets[start:]:
            yield from edit_group(cid, group, f"Open customer {cid} and apply the remaining change through the form.")
        out = yield c.py("Verify the group on each customer page.",
                         f'''for cid, name, email, grp in json.load(open("changes.json")):
    {verify}''')
    verified = _check(out, n, "group")
    ups = sum(x.endswith("VIP") for x in verified)
    yield c.reply(f"Verified the saved group for all {n} customers.",
                  f"Moved {ups} customers to VIP and {n - ups} back to General.")


FIELDS = r'dict(re.findall(r"\{(\w+)=([^}]*)\}", %s))'  # the form fields of a pricing page view


@expert("shop.v3.clearance")
def clearance(c):
    cats, to = _names(c.p["cats"]), c.p["to"]
    cards = parse_cards((yield c.lookup("set a product's special price")))
    card = _card(cards, "/pricing")
    out = yield c.first(card_note(card, "saves a product's pricing") + " " + T_HELPER.format(page="admin"), 'print(view("/admin"))')
    admin = out
    pol = re.search(r"Stores › Policies \[(\S+)\]", out).group(1)
    prods = re.search(r"Catalog › Products \[(\S+)\]", out).group(1)
    report = re.search(r"Reports › Ordered Products \[(\S+)\]", out).group(1)
    out = yield c.py("Read policies page and the products list.", f'print(view("{pol}"))\nprint(view("{prods}")[:900])')
    rules = re.search(r"Clearance markdown rules \[(\S+)\]", out).group(1)
    pricing = re.search(r"Pricing & stock \[(\S+)\]", out).group(1)
    out = yield c.py("Read markdown rules, one pricing page and the ordered products report.",
                     f'print(view("{rules}"))\nprint(view("{pricing}"))\nprint(view("{report}")[:800])')
    stock = re.search(r"at least (\d+) units in stock", out).group(1)
    since, deep = re.search(r"No units sold since (\S+): (\d+)% off", out).groups()
    light = re.search(r"1 or 2 units sold since then: (\d+)% off", out).group(1)
    lists = re.search(r"Catalog › Supplier Price Lists \[(\S+)\]", admin).group(1)
    out = yield c.py(
        f"Rules: enabled, stock >= {stock}, no active special price (active until its end date). "
        f"0 units sold since {since}: {deep}% off. 1 or 2: {light}% off. 3 or more: none.\n"
        "Units sold = lines of complete and processing orders placed on or after that date. "
        "Special price = discounted price rounded down to .99. Below cost: skip.\n"
        "No date of today on these pages. Let me look for it on a supplier price list page.",
        f'l = view("{lists}")\nprint(l[:250])\nprint(view(re.search(r"\\[({lists}/\\d+)\\]", l).group(1))[:200])')
    today = re.search(r"today is (\d{4}-\d\d-\d\d)", out)
    if not today:
        raise RuntimeError("no page shows today's date")
    today = today.group(1)
    out = yield c.py(
        f"Today is {today}. Grid has category and status; pricing page has version, cost, price, special price, end date, stock; "
        "report has a date filter. "
        f"Let me count units sold, get the {_join(cats)} products and their pricing pages, and apply the rules.",
        f"""sold, marks = {{}}, []
for c in rows(pages("{report}?date_from={since}"), 6):
    if c[2] in ("complete", "processing"):
        sold[c[3]] = sold.get(c[3], 0) + int(c[5])
for cat in {cats!r}:
    for c in rows(pages("{prods}?category=" + cat), 10):
        n = sold.get(c[1], 0)
        if not c[6].startswith("Enabled") or n > 2:
            continue
        p = view("{prods}/%s/pricing" % c[0])
        f = {FIELDS % "p"}
        stock = int(re.search(r"In stock: (\\d+)", p).group(1))
        if stock < {stock} or (f["special_price"] and not f["special_to"] < "{today}"):
            continue
        d = round(float(f["price"]) * 100) * (100 - ({deep} if n == 0 else {light})) // 100
        sp = d // 100 * 100 + 99
        if sp > d:
            sp -= 100
        if sp < round(float(f["cost"]) * 100):
            continue
        marks.append([c[0], f["version"], f["cost"], f["price"], "%.2f" % (sp / 100)])
        print(c[0], c[1], cat, "stock", stock, "sold", n, "cost", f["cost"], "price", f["price"], "->", marks[-1][4])
json.dump(marks, open("marks.json", "w"))
print(len(marks), "products to mark down")""")
    n = int(re.search(r"(\d+) products to mark down", out).group(1))
    act = (f'replay("{card.id}", {_key(card)}=int(pid), version=ver, cost=cost, price=price, special_price=sp, special_to="{to}")' if card
           else f'post("{prods}/%s/pricing" % pid, version=ver, cost=cost, price=price, special_price=sp, special_to="{to}")')
    how = f"with card {card.id}" if card else "with the pricing form"
    if not n:
        yield c.done("No products match. Done.", f"No {_join(cats)} product qualifies for a clearance markdown.")
        return
    out = yield c.py(
        f"Now set the special price of the {n} products {how} and verify.",
        f"""for pid, ver, cost, price, sp in json.load(open("marks.json")):
    {act}
    f = {FIELDS % f'view("{prods}/%s/pricing" % pid)'}
    print(pid, "|", f["special_price"], f["special_to"])
    if f["special_price"] != sp or f["special_to"] != "{to}":
        raise RuntimeError(pid + " special price is not " + sp)""")
    _check(out, n, "special price")
    yield c.done(f"All {n} marked down. Done.",
                 f"Gave {n} {_join(cats)} products their clearance markdown as a special price ending on {to}.")


@expert("shop.v3.ship_fifo")
def ship_fifo(c):
    lo = c.p["lo"]
    cards = parse_cards((yield c.lookup("ship an order")))
    card = _card(cards, "/ship")
    out = yield c.first(card_note(card, "ships an order") + " " + T_HELPER.format(page="admin"), 'print(view("/admin"))')
    pol = re.search(r"Stores › Policies \[(\S+)\]", out).group(1)
    orders = re.search(r"Sales › Orders \[(\S+)\]", out).group(1)
    out = yield c.py("Read policies page and the orders list.", f'print(view("{pol}"))\nprint(view("{orders}")[:500])')
    rules = re.search(r"Fulfilment priority \[(\S+)\]", out).group(1)
    out = yield c.py("Read fulfilment priority, the processing orders list and one processing order page.",
                     f'print(view("{rules}"))\nl = view("{orders}?status=processing")\nprint(l[:600])\n'
                     f'print(view(re.search(r"\\[({orders}/\\d+)\\]", l).group(1))[:600])')
    sig, big = re.search(r"grand total of \$(\d+) or more go with (\w+)", out).groups()
    small = re.search(r"all others with\s+(\w+)", out).group(1)
    cust = re.search(r"Placed \S+ by .*? \[(\S+)\]", out).group(1)
    ship = re.search(r"Ship \[(\S+)\]", out).group(1)
    out = yield c.py(
        "Rules:\n1. Orders of Wholesale customers first, oldest order date first.\n2. Then all other orders, oldest order date first.\n"
        f"Only in full: any line short of stock, skip the order. Carrier: grand total >= ${sig} {big}, else {small}.\n"
        "Let me look at the order's customer page and its ship page.",
        f'print(view("{cust}")[:300])\nprint(view("{ship}"))')
    act = (f'replay("{card.id}", {_key(card)}=oid, ship_key=key, carrier=carrier, tracking="")' if card
           else f'post("{orders}/%s/ship" % oid, ship_key=key, carrier=carrier, tracking="")')
    out = yield c.py(
        "Customer page has group; ship page has lines (qty to ship, in stock), ship_key, carrier, tracking. "
        f"Let me get all processing orders placed on or after {lo} with their customer group and ship page, "
        "and simulate the stock in priority order.",
        f'''q = []
for c in rows(pages("{orders}?status=processing"), 5):
    if not c[0].startswith("#") or c[1] < "{lo}":
        continue
    oid = re.search(r"orders/(\\d+)", c[0]).group(1)
    cust = view(re.search(r"\\[(/admin/customers/\\d+)\\]", view("{orders}/" + oid)).group(1))
    lines = [[x[0], int(x[2]), int(x[3])] for x in rows(view("{orders}/%s/ship" % oid), 4) if x[2].isdigit()]
    q.append([re.search(r"group (\\w+)", cust).group(1) != "Wholesale", c[1], int(oid), float(c[4].strip("$")), lines])
stock, ships = {{}}, []
for other, day, oid, total, lines in sorted(q):
    for sku, qty, have in lines:
        stock.setdefault(sku, have)
    if all(qty <= stock[sku] for sku, qty, have in lines):
        for sku, qty, have in lines:
            stock[sku] -= qty
        ships.append([oid, "{big}" if total >= {sig} else "{small}"])
        print(oid, day, "other" if other else "Wholesale", total, ships[-1][1])
json.dump(ships, open("ships.json", "w"))
print(len(ships), "orders to ship,", len(q) - len(ships), "skipped")''')
    n = int(re.search(r"(\d+) orders to ship", out).group(1))
    how = f"with card {card.id}" if card else "with the ship form"
    if not n:
        yield c.done("No orders match. Done.", f"No processing order placed on or after {lo} can be shipped in full.")
        return
    out = yield c.py(
        f"Now ship the {n} orders in priority order {how} and verify.",
        f'''for oid, carrier in json.load(open("ships.json")):
    key = re.search(r"ship_key=(\\w+)", view("{orders}/%s/ship" % oid)).group(1)
    {act}
    o = view("{orders}/%s" % oid)
    status, sent = re.search(r"Status: (.+)", o).group(1), o.split("Shipments\\n")[1].split("\\nFORM")[0]
    print(oid, "|", status, sent.replace("\\n", ", "))
    if status == "processing" or carrier not in sent:
        raise RuntimeError("%s is not shipped with %s" % (oid, carrier))''')
    done = _check(out, n, "ship")
    ids = ", ".join("#" + x.split()[0] for x in done)
    yield c.done(f"All {n} shipped. Done.",
                 f"Shipped {n} processing orders placed on or after {lo} in priority order (Wholesale first, then by date; "
                 f"{big} from ${sig}, else {small}): {ids}.")


@expert("shop.v3.supplier_costs")
def supplier_costs(c):
    full = c.p["code"] + c.p["scope"]  # "{code}{scope}" in the task text: the split between the two fields is not fixed
    code = full.split(" (")[0]
    scope = re.search(r"only its (.+) products", full)
    cats = _names(scope.group(1)) if scope else []
    cards = parse_cards((yield c.lookup("update a product's cost and price")))
    card = _card(cards, "/pricing")
    out = yield c.first(card_note(card, "saves a product's pricing") + " " + T_HELPER.format(page="admin"), 'print(view("/admin"))')
    pol = re.search(r"Stores › Policies \[(\S+)\]", out).group(1)
    prods = re.search(r"Catalog › Products \[(\S+)\]", out).group(1)
    lists = re.search(r"Catalog › Supplier Price Lists \[(\S+)\]", out).group(1)
    out = yield c.py("Read policies page, the supplier price lists and the products list.",
                     f'print(view("{pol}"))\nprint(view("{lists}"))\nprint(view("{prods}")[:900])')
    rules = re.search(r"Margin policy \[(\S+)\]", out).group(1)
    plist = re.search(rf"{re.escape(code)} \[(\S+)\]", out).group(1)
    pricing = re.search(r"Pricing & stock \[(\S+)\]", out).group(1)
    out = yield c.py(f"Read margin policy, price list {code} and one pricing page.",
                     f'print(view("{rules}"))\nprint(view("{plist}")[:500])\nprint(view("{pricing}"))')
    margin = re.search(r"margin of at least (\d+)%", out).group(1)
    today = re.search(r"today is (\S+)", out).group(1)
    only = f" or g[3] not in {tuple(cats)!r}" if cats else ""
    out = yield c.py(
        f"Rules: only lines effective on or before today ({today}). Cost = line's cost; same cost: nothing.\n"
        f"Margin (price − cost) / price < {margin}%: raise price to the lowest .99 that restores it. Price-locked: new cost, keep price.\n"
        f"Let me get the products grid (SKU, id, category), the lines of {code}"
        + (f" for {_join(cats)}" if cats else "") + " and their pricing pages, and list the cost changes with the products' flags.",
        f"""sku = {{c[1]: c for c in rows(pages("{prods}"), 10) if c[0].isdigit()}}
ups, flags = [], set()
for c in rows(pages("{plist}"), 3):
    g = sku.get(c[0].split(" [")[0])
    if not g or c[2] > "{today}"{only}:
        continue
    p = view("{prods}/%s/pricing" % g[0])
    f = {FIELDS % "p"}
    cost, old = round(float(c[1].strip("$")) * 100), round(float(f["price"]) * 100)
    if cost == round(float(f["cost"]) * 100):
        continue
    price = old
    if (old - cost) * 100 < {margin} * old:
        price = old // 100 * 100 + 99
        while (price - cost) * 100 < {margin} * price:
            price += 100
    flag = re.search(r"SKU \\S+ · (.+)", p).group(1).split(" · ", 1)[1]
    flags.add(flag)
    ups.append([g[0], f["version"], "%.2f" % (cost / 100), f["price"], "%.2f" % (price / 100), f["special_price"], f["special_to"], flag])
    if len(ups) <= 40:
        print(g[0], g[1], g[3], "cost", f["cost"], "->", ups[-1][2], "price", f["price"], "->", ups[-1][4])
json.dump(ups, open("costs.json", "w"))
print(len(ups), "products to update")
print("flags:", sorted(flags))""")
    n = int(re.search(r"(\d+) products to update", out).group(1))
    if not n:
        yield c.done("No products match. Done.", f"No line of price list {full} changes a cost today.")
        return
    lock = re.search(r"Price locked[^·'\]]*", out.rsplit("flags:", 1)[1])
    lock = lock.group(0).strip() if lock else ""
    keep = f'\n    if "{lock}" in flag:\n        price = old' if lock else ""
    note = f"Locked products show {lock}: keep their price. " if lock else "No price-locked product among them. "
    act = (f'replay("{card.id}", {_key(card)}=int(pid), version=ver, cost=cost, price=price, special_price=sp, special_to=to)' if card
           else f'post("{prods}/%s/pricing" % pid, version=ver, cost=cost, price=price, special_price=sp, special_to=to)')
    how = f"with card {card.id}" if card else "with the pricing form"
    out = yield c.py(
        note + f"Now update the {n} products {how} and verify.",
        f"""for pid, ver, cost, old, price, sp, to, flag in json.load(open("costs.json")):{keep}
    {act}
    f = {FIELDS % f'view("{prods}/%s/pricing" % pid)'}
    print(pid, "|", f["cost"], f["price"])
    if f["cost"] != cost or f["price"] != price:
        raise RuntimeError("%s is not %s %s" % (pid, cost, price))""")
    _check(out, n, "pricing")
    yield c.done(f"All {n} updated. Done.",
                 f"Applied price list {full}: updated the cost of {n} products and raised prices where the margin fell below {margin}%.")


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


@expert("shop.v3.net_revenue", browser_first=True)
def net_revenue(c):
    import calendar
    cat, year = c.p["cat"], re.search(r"through \w+ (\d{4})", c.intent).group(1)
    m1, m2 = MONTHS.index(c.p["lo_name"]) + 1, MONTHS.index(c.p["hi_name"]) + 1
    lo, hi = f"{year}-{m1:02d}-01", f"{year}-{m2:02d}-{calendar.monthrange(int(year), m2)[1]}"
    cards = parse_cards((yield c.lookup("net revenue report")))
    admin = (yield c.browse(("No cards." if not cards else "No card for this.") +
                            " Let me open the admin page.", "/admin"))[-1]
    pol = link(admin, "Stores . Policies")
    prods = link(admin, "Catalog . Products")
    custs = link(admin, "Customers . All Customers")
    report = link(admin, "Reports . Ordered Products")
    policies = (yield c.browse("Let me open store policies.", pol))[-1]
    rules = link(policies, "Revenue reporting rules")
    policy = (yield c.browse("Read the revenue reporting rules.", rules))[-1]
    if "Staff" not in policy:
        raise RuntimeError("Revenue reporting rules did not show the Staff exclusion")
    out = yield c.first("Let me read the report, product and customer filter options.",
                        f'print(view("{report}")[:800])\nprint(view("{prods}")[:700])\n'
                        f'print(next(x for x in view("{custs}").splitlines() if x.startswith("Group ")))')
    applied = re.search(r"complete \[(\?[^\]]+)\]", out).group(1)
    date_from, date_to = re.search(r"Order date from \{(\w+)=.*?\}\s+to \{(\w+)=", out).groups()
    category = re.search(rf"{re.escape(cat)} \[(\?[^\]]+)\]", out).group(1)
    group = re.search(r"^Group \{(\w+)=.*?Staff", out, re.M).group(1)
    order = re.search(r"\[(/admin/orders/\d+)\] \| \S+ \| complete", out).group(1)
    details = (yield c.browse("Let me open one complete order.", order))[-1]
    seen = "Memo #" in details
    q = f"{report}{applied}&{date_from}={lo}&{date_to}={hi}"
    staff_url = f"{custs}?{group}=Staff"
    cat_url = f"{prods}{category}"
    code = f'print([x[0] for x in rows(view("{staff_url}"), 4)])'
    if not seen:
        code += f'''
for o in rows(pages("{q}"), 6):
    if "[" in o[0]:
        v = view(re.search(r"\\[(\\S+)\\]", o[0]).group(1))
        if "No credit memos" not in v:
            print(v[:500])
            break'''
    out = yield c.py(
        "Rules: complete orders only, by order date. Lines of products in the category, quantity × price paid; shipping is never revenue.\n"
        "Subtract refunded lines of those orders' credit memos (quantity × price) for products of the category. Leave out orders of Staff accounts.\n"
        "Let me look at the Staff customers" + ("." if seen else " and one order with a credit memo."), code)
    if not seen and "Memo #" not in out:
        raise RuntimeError("no order with a credit memo found")
    out = yield c.py(
        "Memo line has qty × SKU per refunded line. "
        f"Let me get the Staff customers, the {cat} SKUs, the complete orders placed {lo} through {hi} with {cat} lines, "
        "and compute net revenue from their pages.",
        f'''staff = set(re.findall(r"\\[({custs}/\\d+)\\]", pages("{staff_url}")))
cat = {{c[1] for c in rows(pages("{cat_url}"), 10)}}
urls = sorted({{re.search(r"\\[(\\S+)\\]", c[0]).group(1) for c in rows(pages("{q}"), 6) if c[3] in cat}})
gross = refunds = skipped = 0
for u in urls:
    v = view(u)
    if re.search(r"by .* \\[(\\S+)\\]", v).group(1) in staff:
        skipped += 1
        continue
    price = {{}}
    for x in rows(v, 4):
        if x[0] in cat:
            price[x[0]] = round(float(x[3].strip("$")) * 100)
            gross += int(x[2]) * price[x[0]]
    for n, sku in re.findall(r"(\\d+) × (\\S+)", v):
        if sku in cat:
            refunds += int(n) * price[sku]
print(len(urls), "orders,", skipped, "of Staff skipped")
print("gross", gross / 100, "refunds", refunds / 100)
print("net ${{:,.2f}}".format((gross - refunds) / 100))''')
    net = re.search(r"net (\$[\d,]+\.\d\d)", out).group(1)
    yield c.reply("Use the computed net revenue.", net)
