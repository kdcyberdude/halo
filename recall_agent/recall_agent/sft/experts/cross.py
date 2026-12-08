"""Experts for the cross train templates."""
from __future__ import annotations

import re
from datetime import datetime

from ..core import T_HELPER, Turn, card_note, expert, find_card, parse_cards  # noqa: F401

NAVIGATE = "mcp__browser__browser_navigate"


# recall fetch runs in the open browser tab and the sites send no CORS headers, so a script can only read the site the
# tab is on: before the first read of another site (and before going back) the trace navigates the tab there.
T_TAB = "Let me open {site} in the tab."  # GUIDE fixed phrase
T_HOME = "Let me look at the {site} home page."


def _goto(c, facts: str, site: str, name: str) -> Turn:
    return Turn((facts + " " if facts else "") + T_TAB.format(site=name), [(NAVIGATE, {"url": c.sites[site]})])


def _opened(c, site: str, out: str) -> None:
    if f"Page URL: {c.sites[site]}" not in out:
        raise RuntimeError(f"the tab did not open {site}: {out[:300]!r}")


def _f(pat: str, out: str, flags=0):
    """re.search that raises with the text it did not find the pattern in (server.log shows it)."""
    m = re.search(pat, out, flags)
    if not m:
        raise RuntimeError(f"pattern {pat!r} not found in: {out[:1500]!r}")
    return m


def _iso(day: str) -> str:
    """'September 9, 2026' (the task text) -> '2026-09-09' (the pages)."""
    return datetime.strptime(day, "%B %d, %Y").date().isoformat()


@expert("cross.v3.b2b_order_comments")
def b2b_order_comments(c):
    since = _iso(c.p["since"])
    sts = sorted(set(re.findall(r"pending|processing", c.p["status"])))
    cards = parse_cards((yield c.lookup("add an order comment")))
    card = find_card(cards, "POST", "/comments")
    out = yield c.first(card_note(card, "adds an order comment") + " " + T_HELPER.format(page="admin"), 'print(view("/admin"))')
    orders = _f(r"Sales › Orders \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the orders list and one order page.",
                     f'v = view("{orders}")\nprint(v[:420])\nprint(view(re.search(r"\\[({orders}/\\d+)\\]", v).group(1)))')
    for st in sts:
        if f"[?status={st}]" not in out:
            raise RuntimeError(f"no {st} filter on the orders list")
    _f(r"Order \| Date \| Customer \| Status \| Total", out)
    _f(r"Comments history", out)
    if not card:
        _f(r"JS api /admin/api/orders/\d+/comments \{comment:", out)
    body = ('if c[0][0] == "#" and c[1] >= "%s":\n' % since
            + '        orders.append([re.search(r"orders/(\\d+)", c[0]).group(1), c[1], c[2]])')
    if len(sts) == 1:
        loop = f'for c in rows(pages("{orders}?status={sts[0]}"), 5):\n    ' + body
    else:
        loop = f'for st in {sts!r}:\n    for c in rows(pages("{orders}?status=" + st), 5):\n        ' + body.replace("\n", "\n    ")
    out = yield c.py(
        "Orders list: Order | Date | Customer | Status | Total, with a status filter. Order page has Comments history"
        + ("" if card else " and the comment api (comment)") + ".\n"
        f"Let me get all {' and '.join(sts)} orders placed on or after {since}.",
        f"""orders = []
{loop}
json.dump(sorted(orders), open("orders.json", "w"))
print(len(orders), "orders from", len({{o[2] for o in orders}}), "customers")""")
    m = _f(r"^(\d+) orders from (\d+) customers$", out, re.M)
    out = yield _goto(c, f"{m.group(1)} orders from {m.group(2)} customers.", "network", "LinkUp")
    _opened(c, "network", out)
    out = yield c.py(T_HOME.format(site="LinkUp"), 'print(view("/", NETWORK, tag="body")[:330])')
    people = _f(r"People \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the People page.", f'print(view("{people}", NETWORK)[:300])')
    _f(r"\{q=\} Search\n.+ \[/people/\d+\] .+ at .+ · ", out)
    out = yield c.py(
        "People page has a search (q); lines are name, role at company · city. Profiles are here, not in Contacts.\n"
        "Let me search LinkUp for each customer.",
        f"""orders = json.load(open("orders.json"))
co = {{}}
for name in sorted({{o[2] for o in orders}}):
    v = view("{people}?" + urlencode({{"q": name}}), NETWORK)
    m = re.search("(?m)^" + name + r" \\[\\S+\\] .+? at (.+) · ", v)
    if m:
        co[name] = m.group(1)
todo = []
for oid, day, name in orders:
    if name in co:
        todo.append([oid, "B2B: " + co[name]])
        print(oid, day, name, "|", co[name])
json.dump(todo, open("todo.json", "w"))
print(len(co), "customers on LinkUp,", len(todo), "orders to comment")""")
    n = int(_f(r"(\d+) orders to comment", out).group(1))
    want = {x.split()[0]: "B2B: " + x.split(" | ")[1] for x in out.splitlines() if " | " in x}
    if len(want) != n:
        raise RuntimeError(f"{len(want)} order lines for {n} orders")
    if n == 0:
        yield c.done("No orders match. Done.",
                     f"No {' or '.join(sts)} order placed on or after {since} is from a customer with a LinkUp profile.")
        return
    out = yield _goto(c, f"{n} orders to comment.", "shop", "the shop")
    _opened(c, "shop", out)
    act = (f'replay("{card.id}", order_id=int(oid), comment=body)' if card
           else 'api("/admin/api/orders/%s/comments" % oid, comment=body)')
    how = f"with card {card.id}" if card else "with the comment api"
    out = yield c.py(
        f"Now add the {n} comment{'s' * (n > 1)} {how} and verify.",
        f"""for oid, body in json.load(open("todo.json")):
    {act}
    h = view("{orders}/" + oid).split("Comments history")[1].split("Comment Submit")[0].strip()
    last = h.split("\\n")[-1]
    print(oid, "|", last)
    if not last.endswith(body):
        raise RuntimeError(oid + " has no comment " + body)""")
    got = [x for x in out.splitlines() if " | " in x]
    bad = [x for x in got if not x.endswith(": " + want.get(x.split()[0], "?"))]
    if bad or len(got) != n or "RuntimeError" in out:
        raise RuntimeError(f"comment read-back failed: {bad[:3]} ({len(got)} of {n})")
    yield c.done(f"All {n} added, each order's last comment is its B2B line. Done.",
                 f"Added a B2B company comment to {n} {' and '.join(sts)} order{'s' * (n > 1)} placed on or after {since}: "
                 + ", ".join(f"#{x.split()[0]} ({want[x.split()[0]][5:]})" for x in got) + ".")


@expert("cross.v3.connection_coupons")
def connection_coupons(c):
    pct, amount = c.p["pct"], c.p["amount"]
    amt = amount.strip("$").replace(",", "")
    amt = amt[:-3] if amt.endswith(".00") else amt
    cards = parse_cards((yield c.lookup("create a coupon")))
    card = find_card(cards, "POST", "/admin/coupons")
    out = yield c.first(card_note(card, "creates a coupon") + " " + T_HELPER.format(page="admin"), 'print(view("/admin"))')
    orders = _f(r"Sales › Orders \[(\S+)\]", out).group(1)
    coupons = _f(r"Marketing › Coupons \[(\S+)\]", out).group(1)
    form = "" if card else (f'new = re.search(r"\\[({coupons}/\\w+)\\]", v).group(1)\nprint(view(new))\n'
                            'print(re.findall(r"<option[^>]*>[^<]*", recall("fetch", BASE + new)))')
    out = yield c.py("Let me look at the orders list and the coupons page" + ("." if card else " with its new coupon form."),
                     f'print(view("{orders}")[:420])\nv = view("{coupons}")\nprint(v[:120])\n' + form)
    _f(r"\[\?status=complete\]", out)
    _f(r"Order \| Date \| Customer \| Status \| Total", out)
    _f(r"Code \| Discount \| Active\n\S+ \| \d+% \| (Yes|No)", out)
    if card:
        act = f'replay("{card.id}", code=x, discount={pct}, active="1")'
        how, note = f"with card {card.id}", ""
        if not re.search(r"active\([^)]*\b1\b", card.text):
            raise RuntimeError(f"the card does not show the active values: {card.text[:300]}")
    else:
        path = _f(r"FORM (\S+)\nCoupon code \{code=\}\nDiscount \(%\) \{discount=\}\nActive \{active=\} Yes / No /", out).group(1)
        yes = _f(r"""<option value="(\w+)">Yes""", out).group(1)
        act = f'post("{path}", code=x, discount={pct}, active={yes})'
        how = "with the coupon form"
        note = f" Coupon form: code, discount, active ({yes} = Yes)."
    out = yield c.py(
        "Orders list: Order | Date | Customer | Status | Total, with a status filter. Coupons page: Code | Discount | Active."
        + note + f"\nLet me sum the complete orders per customer name and keep the names with at least {amount}.",
        f"""tot = {{}}
for c in rows(pages("{orders}?status=complete"), 5):
    if c[0][0] == "#":
        tot[c[2]] = tot.get(c[2], 0) + float(c[4].strip("$"))
big = {{k: round(v, 2) for k, v in sorted(tot.items()) if round(v, 2) >= {amt}}}
json.dump(big, open("spend.json", "w"))
print(len(tot), "customer names with complete orders,", len(big), "with at least {amt}")""")
    nbig = int(_f(r"(\d+) with at least", out).group(1))
    if nbig == 0:
        yield c.done("No customers match. Done.",
                     f"No shop customer has completed orders that add up to at least {amount}, so there is no coupon to create.", "infeasible")
        return
    out = yield _goto(c, f"{nbig} customer names with at least {amount}.", "network", "LinkUp")
    _opened(c, "network", out)
    out = yield c.py(T_HOME.format(site="LinkUp"), 'print(view("/", NETWORK, tag="body")[:330])')
    net = _f(r"My Network \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at My Network.", f'n = view("{net}", NETWORK)\nprint(n[:480])\nprint("...")\nprint(n[-900:])')
    sent = _f(r"Sent invitations \[(\S+)\]", out).group(1)
    n_inv, n_con = _f(r"Invitations \((\d+)\)", out).group(1), _f(r"Connections \((\d+)\)", out).group(1)
    n_pg = _f(r"Page 1 of (\d+)", out).group(1)
    _f(r"Next \[\S+\]\s*$", out)
    out = yield c.py(f"My Network has {n_inv} invitations and {n_con} connections ({n_pg} pages), each a name with a people link. "
                     "Let me look at Sent invitations.", f's = view("{sent}", NETWORK)\nprint(s[:330])\nprint("...")\nprint(s[-120:])')
    n_sent = _f(r"Sent invitations \((\d+)\)", out).group(1)
    _f(r"To \| Headline \| Sent", out)
    out = yield c.py(
        f"{n_sent} sent invitations, same name links, with a Next link. "
        "Let me get every name in my network and match the customer names.",
        f"""net = set(re.findall(r"(?m)^(.+?) \\[/people/\\d+\\]", pages("{net}", NETWORK) + "\\n" + pages("{sent}", NETWORK)))
spend = json.load(open("spend.json"))
todo = []
for name in sorted(spend):
    if name in net:
        todo.append("THANKS-" + name.upper().replace(" ", "-"))
        print(name, spend[name], todo[-1])
json.dump(todo, open("todo.json", "w"))
print(len(net), "people in my network,", len(todo), "coupons to create")""")
    n = int(_f(r"(\d+) coupons to create", out).group(1))
    codes = [x.split()[-1] for x in out.splitlines() if " THANKS-" in x]
    if len(codes) != n or int(_f(r"(\d+) people in my network", out).group(1)) > int(n_inv) + int(n_con) + int(n_sent):
        raise RuntimeError(f"{len(codes)} coupon lines for {n} coupons, or more names than the pages count: {out[-200:]!r}")
    if n == 0:
        yield c.done("No customers match. Done.",
                     f"No shop customer in my LinkUp network has completed orders that add up to at least {amount}, "
                     "so there is no coupon to create.", "infeasible")
        return
    out = yield _goto(c, f"{n} coupons to create.", "shop", "the shop")
    _opened(c, "shop", out)
    out = yield c.py(
        f"Now create the {n} coupon{'s' * (n > 1)} {how} and verify.",
        f"""for x in json.load(open("todo.json")):
    {act}
    row = [c for c in rows(view("{coupons}"), 3) if c[0] == x]
    print(x, "|", row[0][1:] if row else "missing")
    if not row or row[0][1:] != ["{pct}%", "Yes"]:
        raise RuntimeError(x + " is not an active {pct}% coupon")""")
    got = [x for x in out.splitlines() if " | " in x]
    bad = [x for x in got if not x.endswith(f"| ['{pct}%', 'Yes']")]
    if bad or [x.split()[0] for x in got] != codes or "RuntimeError" in out:
        raise RuntimeError(f"coupon read-back failed: {bad[:3]} ({len(got)} of {n})")
    yield c.done(f"All {n} created, each {pct}% and active Yes. Done.",
                 f"Created {n} active {pct}% coupon{'s' * (n > 1)}: " + ", ".join(codes) + ".")


@expert("cross.v3.access_review")
def access_review(c):
    to, keep = c.p["to"], [x.strip() for x in re.split(r", | or ", c.p["keep"]) if x.strip()]
    cards = parse_cards((yield c.lookup("change a member's role")))
    card = find_card(cards, "POST", "/edit")
    out = yield c.first(card_note(card, "changes a member's role") + " " + T_HELPER.format(page="home"),
                        'print(view("/", tag="body"))')
    me = _f(r"Signed in as (\S+)", out).group(1)
    n_pg = _f(r"Page 1 of (\d+)", out).group(1)
    proj = _f(r"^.+ \[(/projects/\d+)\] \| ", out, re.M).group(1)
    _f(r"Project \| Owner \| Visibility \| Open issues \| Stars", out)
    out = yield c.py(f"Signed in as {me}. Projects list has {n_pg} pages. Let me look at one project page.", f'print(view("{proj}"))')
    members = _f(r"Members \[(" + proj + r"/\w+)\]", out).group(1)
    out = yield c.py("Let me look at its members page.", f'print(view("{members}"))')
    _f(r"User \| Name \| Role \| Last activity \| Access expires \|", out)
    edit = _f(r"\| Edit \[(" + members + r"/\d+/edit)\]", out).group(1)
    out = yield c.py("Members page: User | Name | Role | Last activity | Access expires, with an Edit link per member "
                     "(none for the Owner). Let me look at one Edit page.", f'print(view("{edit}"))')
    _f(r"FORM " + edit + r"\nRole \{access_level=\} .*\b" + to + r" /.*\nAccess expiration date \{expires_at=", out)
    out = yield c.py(
        "Edit form: access_level, expires_at.\nLet me get the members of every project and keep the Developers and Maintainers "
        f"of the projects where {me} is Owner or Maintainer.",
        f"""me, mine, cands = "{me}", 0, []
for p in rows(pages("/"), 5):
    m = re.search(r"(.+) \\[(/projects/\\d+)\\]", p[0])
    if not m:
        continue
    mem = [x.split(" | ") for x in view(m.group(2) + "/members").splitlines() if x.count(" | ") >= 4]
    if [c[2] for c in mem if c[0].split()[0] == me and c[2] in ("Owner", "Maintainer")]:
        mine += 1
        for c in mem:
            if c[2] in ("Developer", "Maintainer") and c[0].split()[0] != me:
                cands.append([m.group(1), re.search(r"\\[(\\S+/edit)\\]", c[5]).group(1), c[0].split()[0], c[1], c[2]])
json.dump(cands, open("cands.json", "w"))
print(mine, "projects,", len(cands), "Developer/Maintainer memberships,", len({{c[3] for c in cands}}), "names")""")
    m = _f(r"^(\d+) projects, (\d+) Developer/Maintainer memberships, (\d+) names$", out, re.M)
    n_names = m.group(3)
    if int(m.group(2)) == 0:
        raise RuntimeError("no Developer/Maintainer memberships found")
    out = yield _goto(c, f"{m.group(2)} Developer/Maintainer memberships in {m.group(1)} projects, {n_names} names.",
                      "network", "LinkUp")
    _opened(c, "network", out)
    out = yield c.py(T_HOME.format(site="LinkUp"), 'print(view("/", NETWORK, tag="body")[:330])')
    people = _f(r"People \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the People page.", f'print(view("{people}", NETWORK)[:300])')
    _f(r"\{q=\} Search\n.+ \[/people/\d+\] .+ at .+ · ", out)
    out = yield c.py(
        "People page has a search (q); lines are name, role at company · city.\n"
        f"Let me search LinkUp for each name and mark the members whose role is not {c.p['keep']}.",
        f"""cands = json.load(open("cands.json"))
keep = {keep!r}
role = {{}}
for name in sorted({{c[3] for c in cands}}):
    v = view("{people}?" + urlencode({{"q": name}}), NETWORK)
    m = re.search("(?m)^" + name + r" \\[\\S+\\] (.+?) at ", v)
    if m:
        role[name] = m.group(1)
todo = []
for proj, edit, user, name, r in cands:
    if name in role:
        act = "keep" if role[name] in keep else "change"
        print(proj, user, r, "|", role[name], "|", act)
        if act == "change":
            todo.append([proj, edit, user])
json.dump(todo, open("todo.json", "w"))
print(len(role), "of {n_names} names on LinkUp,", len(todo), "members to change")""")
    n = int(_f(r"(\d+) members to change", out).group(1))
    want = [" ".join(x.split()[:2]) for x in out.splitlines() if x.endswith("| change")]
    if len(want) != n or [x for x in out.splitlines() if x.endswith("| keep") and x.split(" | ")[1] not in keep]:
        raise RuntimeError(f"{len(want)} change lines for {n} members")
    if n == 0:
        yield c.done("No members match. Done.",
                     f"Every Developer or Maintainer of my projects who has a LinkUp profile is a {c.p['keep']}, so no role changes.",
                     "infeasible")
        return
    out = yield _goto(c, f"{n} members to change.", "forge", "Forge")
    _opened(c, "forge", out)
    if card:
        pp = re.findall(r"\{(\w+)\}", card.path)
        if len(pp) != 2 or not {"access_level", "expires_at"} <= set(card.params):
            raise RuntimeError(f"unexpected edit card: {card.text[:300]}")
        act = f'replay("{card.id}", {pp[0]}=int(pid), {pp[1]}=int(uid), access_level="{to}", expires_at=exp)'
        ids, how = '\n    pid, uid = re.findall(r"\\d+", edit)', f"with card {card.id}"
    else:
        act, ids = f'post(edit, access_level="{to}", expires_at=exp)', ""
        how = "with the Edit form"
    out = yield c.py(
        f"Now change the {n} member{'s' * (n > 1)} to {to} {how}, keeping each expiry, and verify.",
        f"""for proj, edit, user in json.load(open("todo.json")):
    exp = re.search(r"\\{{expires_at=(.*?)\\}}", view(edit)).group(1){ids}
    {act}
    c = [x.split(" | ") for x in view(edit.rsplit("/", 2)[0]).splitlines() if x.startswith(user + " ")][0]
    print(proj, user, "|", "expiry", exp or "Never", "|", c[2], c[4])
    if c[2] != "{to}" or c[4] != (exp or "Never"):
        raise RuntimeError(user + " in " + proj + " is " + c[2] + " " + c[4])""")
    got = [x for x in out.splitlines() if " | " in x]
    bad = [x for x in got if not re.search(r"\| expiry (\S+) \| " + to + r" \1$", x)]
    if bad or [" ".join(x.split()[:2]) for x in got] != want or "RuntimeError" in out:
        raise RuntimeError(f"role read-back failed: {bad[:3]} ({len(got)} of {n})")
    yield c.done(f"All {n} changed, role {to}, expiry kept. Done.",
                 f"Changed {n} member{'s' * (n > 1)} to {to}: " + ", ".join(f"{x.split()[1]} in {x.split()[0]}" for x in got) + ".")


@expert("cross.v3.connect_mail_friends")
def connect_mail_friends(c):
    since, dom = _iso(c.p["since"]), c.p["domain"]
    cards = parse_cards((yield c.lookup("send an invitation to connect")))
    inv, acc = find_card(cards, "POST", "/api/invitations"), find_card(cards, "POST", "/accept")
    note = "No cards." if not (inv or acc) else " ".join(
        card_note(x, does) for x, does in ((inv, "sends a connection request"), (acc, "accepts an invitation")) if x)
    out = yield c.first(note + " " + T_HELPER.format(page="home"), 'print(view("/", tag="body")[:330])')
    net = _f(r"My Network \[(\S+)\]", out).group(1)
    people = _f(r"People \[(\S+)\]", out).group(1)
    out = yield _goto(c, "", "mail", "Mail")
    _opened(c, "mail", out)
    out = yield c.py(T_HOME.format(site="Mail"), 'v = view("/", MAIL)\nprint(v[:260])\nprint("...")\nprint(v[-3300:])')
    arch = _f(r"Archive \[(\S+)\]", out).group(1)
    _f(r"\| From \| Subject \| Labels \| Date\n\{ids=\d+\} \| .+ <\S+@\S+> \| .* \| \S+\n", out)
    n_pg = _f(r"Page 1 of (\d+)", out).group(1)
    _f(r"Today is \d{4}-\d\d-\d\d\.", out)
    out = yield c.py(
        f"Inbox has {n_pg} pages; lines are ids | name <email> | subject | labels | date (a time for today's mail).\n"
        f"Let me get the senders at mailbox.io or {dom} since {since} from the inbox and the archive.",
        f"""last = {{}}
for folder in ["/", "{arch}"]:
    v = pages(folder, MAIL)
    today = re.search(r"Today is (\\S+)\\.", v).group(1)
    for name, email, day in re.findall(r"(?m)^\\{{ids=\\d+\\}} \\| (.+?) <(\\S+)> \\| .* \\| (\\S+)$", v):
        day = day if len(day) == 10 else today
        if email.split("@")[1] in ("mailbox.io", "{dom}") and day >= "{since}":
            last[name] = max(day, last.get(name, ""))
json.dump(sorted(last), open("senders.json", "w"))
print(len(last), "senders")""")
    n_send = int(_f(r"^(\d+) senders$", out, re.M).group(1))
    if n_send == 0:
        raise RuntimeError("no senders found")
    out = yield _goto(c, f"{n_send} senders.", "network", "LinkUp")
    _opened(c, "network", out)
    out = yield c.py("Let me look at My Network.", f'n = view("{net}")\nprint(n[:480])\nprint("...")\nprint(n[-900:])')
    sent = _f(r"Sent invitations \[(\S+)\]", out).group(1)
    n_inv, n_con = _f(r"Invitations \((\d+)\)", out).group(1), _f(r"Connections \((\d+)\)", out).group(1)
    n_pg = _f(r"Page 1 of (\d+)", out).group(1)
    _f(r"FORM /network/invitations/\d+/accept Accept", out)
    _f(r" · connected on ", out)
    out = yield c.py(f"My Network has {n_inv} invitations (each with an accept form) and {n_con} connections ({n_pg} pages), "
                     "each a name with a people link. Let me look at Sent invitations and the People page.",
                     f's = view("{sent}")\nprint(s[:330])\nprint("...")\nprint(s[-120:])\nprint(view("{people}")[:300])')
    n_sent = _f(r"Sent invitations \((\d+)\)", out).group(1)
    _f(r"\{q=\} Search\n.+ \[/people/\d+\] .+ at .+ · ", out)
    out = yield c.py(
        f"{n_sent} sent invitations, same name links, with a Next link. People page has a search (q).\n"
        "Let me search LinkUp for each sender and check invitations, connections and sent invitations.",
        f"""n = pages("{net}")
conn = set(re.findall(r"(?m)^(.+?) \\[/people/\\d+\\] .* · connected on ", n))
inv, cur = {{}}, None
for x in n.split("Connections (")[0].splitlines():
    m = re.match(r"(.+?) \\[/people/\\d+\\]", x)
    if m:
        cur = m.group(1)
    elif x.endswith("/accept Accept"):
        inv[cur] = x.split()[1]
sent = set(re.findall(r"(?m)^(.+?) \\[/people/\\d+\\]", pages("{sent}")))
todo = []
for name in json.load(open("senders.json")):
    m = re.search("(?m)^" + name + r" \\[(/people/\\d+)\\]", view("{people}?" + urlencode({{"q": name}})))
    if not m:
        continue
    act = "connected" if name in conn else "accept" if name in inv else "invited" if name in sent else "invite"
    print(name, m.group(1), act)
    if act in ("accept", "invite"):
        todo.append([name, m.group(1), act, inv.get(name, "")])
json.dump(todo, open("todo.json", "w"))
print(len(conn), "connections,", len(inv), "invitations,", len(sent), "sent;", len(todo), "people to connect with")""")
    m = _f(r"^(\d+) connections, (\d+) invitations, (\d+) sent; (\d+) people to connect with$", out, re.M)
    if (m.group(1), m.group(2), m.group(3)) != (n_con, n_inv, n_sent):
        raise RuntimeError(f"network counts differ from the pages: {m.group(0)} vs {n_con}, {n_inv}, {n_sent}")
    n = int(m.group(4))
    want = [x.rsplit(" ", 2) for x in out.splitlines() if x.endswith((" accept", " invite"))]
    if len(want) != n:
        raise RuntimeError(f"{len(want)} lines for {n} people")
    if n == 0:
        yield c.done("No people match. Done.", "Every sender with a LinkUp profile is already connected or invited; "
                     "nothing to send or accept.", "infeasible")
        return
    n_acc = sum(x[2] == "accept" for x in want)
    first = next((x for x in want if x[2] == "invite"), want[0])
    out = yield c.py(f"{n} people to connect with: {n - n_acc} to invite, {n_acc} to accept. Let me look at one profile page.",
                     f'v = view("{first[1]}")\nprint(v[:330])\nprint("...")\nprint(v[-200:])')
    if first[2] == "invite":
        _f(r"\nConnect\n", out)
    if not inv and n > n_acc:
        _f(r"JS api /api/invitations \{recipient_id:\d+,message:", out)
    if inv:
        if not {"recipient_id", "message"} <= set(inv.params):
            raise RuntimeError(f"unexpected invitation card: {inv.text[:300]}")
        a_inv = f'replay("{inv.id}", recipient_id=int(p.split("/")[-1]), message="")'
    else:
        a_inv = 'api("/api/invitations", recipient_id=int(p.split("/")[-1]), message="")'
    if acc:
        pp = re.findall(r"\{(\w+)\}", acc.path)
        if len(pp) != 1:
            raise RuntimeError(f"unexpected accept card: {acc.text[:300]}")
        a_acc = f'replay("{acc.id}", {pp[0]}=int(form.split("/")[-2]))'
    else:
        a_acc = "post(form)"
    jobs = []
    if n - n_acc:
        jobs.append(f"send the {n - n_acc} request{'s' * (n - n_acc > 1)} with " + (f"card {inv.id}" if inv else
                                                               "the invitation api"))
    if n_acc:
        jobs.append(f"accept the {n_acc} invitation{'s' * (n_acc > 1)} with " + (f"card {acc.id}" if acc else "the accept form"))
    _f(r"\nOpen to work: \w+\n.+\n", out)
    out = yield c.py(
        "Profile page has its state on the line after Open to work"
        + ("" if inv else ", and the invitation api (recipient_id, message)") + f".\nNow {' and '.join(jobs)} and verify.",
        f"""for name, p, act, form in json.load(open("todo.json")):
    was = re.search(r"Open to work: .*\\n(.*)", view(p)).group(1)
    {a_inv} if act == "invite" else {a_acc}
    now = re.search(r"Open to work: .*\\n(.*)", view(p)).group(1)
    print(name, "|", act, "|", was.split(" · ")[0], "->", now.split(" · ")[0])
    if now == was:
        raise RuntimeError(name + " is still " + was)""")
    got = [x for x in out.splitlines() if " -> " in x]
    states = sorted({x.rsplit(" -> ", 1)[1].strip() for x in got})
    bad = [x for x in got if x.split(" | ")[2].split(" -> ")[0] == x.rsplit(" -> ", 1)[1]]
    if bad or [x.split(" | ")[0] for x in got] != [x[0] for x in want] or "RuntimeError" in out or len(states) > 2:
        raise RuntimeError(f"connection read-back failed: {bad[:3]} ({len(got)} of {n})")
    did = "invited" if not n_acc else "accepted" if n == n_acc else "invited or accepted"
    yield c.done(f"All {n} {did}, now {' / '.join(states)}. Done.",
                 f"Sent {n - n_acc} connection request{'s' * (n - n_acc != 1)} and accepted {n_acc} invitation{'s' * (n_acc != 1)}: "
                 + ", ".join(x[0] for x in want) + ".")
