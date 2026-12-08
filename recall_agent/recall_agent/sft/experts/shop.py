"""Experts for the shop (Luma Shop admin) train templates."""
from __future__ import annotations

import re

from ..core import card_note, expert, find_card, link, parse_cards, ref


@expert("shop.v3.fraud_hold", browser_first=True)
def fraud_hold(c):
    lo, hi = c.p["lo"], c.p["hi"]
    intent = "put an order on hold"
    hold = find_card(parse_cards((yield c.lookup(intent))), "POST", "/hold")
    a = (yield c.browse(card_note(hold, "puts an order on hold") + " Let me open the admin page.", "/admin"))[-1]
    pol, orders = link(a, "Stores . Policies"), link(a, "Sales . Orders")
    b = (yield c.browse("Read the store policies.", pol))[-1]
    d = (yield c.browse("Read the fraud screening rules.", link(b, "Fraud screening rules")))[-1]
    mm = re.search(r"different city .*? over \$(\d+)", d).group(1)
    days, new = re.search(r"less than (\d+) days .*? over \$(\d+)", d).groups()
    out = yield c.first(
        f"Rules:\n1. Address mismatch: ships to a different city than the customer's own city AND grand total > ${mm}. "
        f"Wholesale customers exempt.\n2. New account: account created < {days} days before order date AND grand total > ${new}.\n"
        "First match wins. Let me write a helper script and look at the top of the orders list.",
        f'print("\\n".join(view("{orders}").splitlines()[:6]))')
    pending = re.search(r"pending \[(\?status=pending)\]", out).group(1)
    first = re.search(r"\[(/admin/orders/\d+)\]", out).group(1)
    f = (yield c.browse("Rows are order | date | customer | status | total, with a pending filter. Let me open one order.", first))[-1]
    cust = re.search(r"/url: (/admin/customers/\d+)", f).group(1)
    yield c.browse("Order page has ship-to city and the customer link. Let me open the customer.", cust)
    out = yield c.py(
        f"Customer page has city, group, customer since. Let me get all pending orders placed {lo} through {hi}, "
        "read each order and its customer, and apply the rules.",
        f'''from datetime import date
holds = []
for c in rows(pages("{orders}{pending}"), 5):
    if not "{lo}" <= c[1] <= "{hi}":
        continue
    oid = re.search(r"orders/(\\d+)", c[0]).group(1)
    total = float(c[4].strip("$"))
    o = view("/admin/orders/" + oid)
    ship = re.search(r"Ship to: .*, (.+) \\d+", o).group(1)
    cust = view(re.search(r"\\[(/admin/customers/\\d+)\\]", o).group(1))
    city, group, since = re.search(r"· (.+) · group (\\w+) · customer since (\\S+)", cust).groups()
    age = (date.fromisoformat(c[1]) - date.fromisoformat(since)).days
    if ship != city and total > {mm} and group != "Wholesale":
        holds.append([oid, "Address mismatch"])
    elif age < {days} and total > {new}:
        holds.append([oid, "New account"])
    else:
        continue
    print(oid, c[1], total, ship, city, group, age, holds[-1][1])
json.dump(holds, open("holds.json", "w"))
print(len(holds), "orders to hold")''')
    found = [x.split() for x in out.splitlines() if re.match(r"\d+ \d{4}-", x)]
    n = int(re.search(r"(\d+) orders to hold", out).group(1))
    if not n:
        yield c.reply("No orders match. ", "No pending orders matched the fraud rules.")
        return
    targets = [(x[0], " ".join(x[-2:])) for x in found]

    def put_on_hold(oid, reason, note):
        page = (yield c.browse(note, f"/admin/orders/{oid}"))[-1]
        if "Status: pending" not in page:
            raise RuntimeError(f"Order #{oid} is no longer pending")
        combo, button = ref(page, "combobox"), ref(page, "button", "Hold")
        result = yield c.act(f"Select {reason} and click Hold.",
                             ("select", "Hold reason", combo, reason), ("click", "Hold button", button, None))
        if any(x.lstrip().startswith(("error:", "### Error")) for x in result):
            raise RuntimeError(f"Could not hold order #{oid} through the page")

    start = 0
    if hold is None:
        oid, reason = targets[0]
        yield from put_on_hold(oid, reason, f"{n} orders to hold. Let me hold #{oid} on its order page.")
        look = yield c.lookup(intent, think="Clicked Hold. Let me check recall for the request it made.")
        hold = find_card(parse_cards(look), "POST", "/hold")
        start = 1
    if hold and {"order_id", "reason"}.issubset(hold.params):
        out = yield c.py(
            card_note(hold, "puts an order on hold") + " Let me verify each order as I go.",
            rf"""first = None
for i, (oid, reason) in enumerate(json.load(open("holds.json"))):
    if i >= {start}:
        try:
            replay("{hold.id}", order_id=int(oid), reason=reason)
        except IndexError:
            print("Replay returned no response for", oid)
    st = re.search(r"Status: (\w+)", view("/admin/orders/" + oid)).group(1)
    if st == "pending" or (first is not None and st != first):
        print("STOP", oid, st)
        break
    print("VERIFIED", oid, st)
    first = first or st""")
        # Continue only from the first order that still needs action. The browser will recheck its state.
        start = max(start, len(re.findall(r"^VERIFIED \d+ \w+$", out, re.M)))
        stop = re.search(r"^STOP \d+ (\w+)$", out, re.M)
        if stop and stop.group(1) != "pending":
            raise RuntimeError("Order read back an unexpected state")
        verified = re.findall(r"^VERIFIED \d+ (\w+)$", out, re.M)
    else:
        verified = []
    for oid, reason in targets[start:]:
        yield from put_on_hold(oid, reason, f"Let me hold #{oid} through its order page.")
    if start < n:
        out = yield c.py("Let me read back every order.", r"""for oid, reason in json.load(open("holds.json")):
    o = view("/admin/orders/" + oid)
    st = re.search(r"Status: (\w+)", o).group(1)
    print("VERIFIED", oid, st)
    if st == "pending":
        raise RuntimeError(oid + " is still pending")""")
        verified = re.findall(r"^VERIFIED \d+ (\w+)$", out, re.M)
    if len(verified) != n or len(set(verified)) != 1:
        raise RuntimeError(f"Hold read-back failed for {n - len(verified)} of {n} orders")
    status = verified[0]
    ids = ", ".join("#" + x[0] for x in found)
    yield c.reply(f"Confirmed all {n} holds.",
                 f"Put {n} pending orders placed {lo} through {hi} on hold with the reason of the rule they match: {ids}.")
