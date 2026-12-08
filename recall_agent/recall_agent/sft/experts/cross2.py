"""Experts for the cross train templates (second half)."""
from __future__ import annotations

import re
from datetime import datetime

from ..core import T_HELPER, Turn, card_note, expert, find_card, parse_cards  # noqa: F401

NAV = "mcp__browser__browser_navigate"
# `recall fetch` runs in the open tab and the sites are different origins, so a script can only read the site the tab
# is on: one browser_navigate turn moves the tab (its result is 8 short lines, the snapshot goes to a file).
T_TAB = "Let me open {site} in the tab."


def _orders(orders: str, sts: list[str]) -> str:
    """The script expression for the order rows of the status filters (one call for one status)."""
    one = [f'pages("{orders}?status={st}", SHOP)' for st in sts]
    return "rows(" + ' + "\\n" + '.join(one) + ", 5)"


def _s(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _open(c, site: str, name: str, facts: str = "") -> Turn:
    return Turn((facts + " " if facts else "") + T_TAB.format(site=name), [(NAV, {"url": c.sites[site]})])


def _opened(c, site: str, out: str) -> None:
    if f"Page URL: {c.sites[site]}" not in out:
        raise RuntimeError(f"the tab did not open {site}: {out[:300]!r}")


def _iso(day: str) -> str:
    """'June 1, 2026' (as the task text writes a date) -> '2026-06-01'."""
    return datetime.strptime(day.strip(), "%B %d, %Y").strftime("%Y-%m-%d")


def _f(pat: str, out: str, flags=0):
    """re.search that raises with the text it did not find the pattern in (server.log shows it)."""
    m = re.search(pat, out, flags)
    if not m:
        raise RuntimeError(f"pattern {pat!r} not found in: {out[:1500]!r}")
    return m


def _money(x: str) -> str:
    return f"${float(x):,.2f}"


@expert("cross.v3.connections_orders_total")
def connections_orders_total(c):
    which, since = c.p["which"], c.p["since"]
    cards = parse_cards((yield c.lookups(("network", "shop orders total of my network")))[0])
    note = "No card for this." if cards else card_note(None, "")
    out = yield c.first(note + " " + T_HELPER.format(page="home"), 'print(view("/"))')
    net = _f(r"pending invitations \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at My Network.", f'n = view("{net}")\nprint(n[:480])\nprint("...")\nprint(n[-1100:])')
    sent = _f(r"Sent invitations \[(\S+)\]", out).group(1)
    n_inv = _f(r"Invitations \((\d+)\)", out).group(1)
    n_con, n_pg = _f(r"Connections \((\d+)\)", out).group(1), _f(r"Page 1 of (\d+)", out).group(1)
    out = yield c.py(
        f"My Network has {n_inv} invitations and {n_con} connections ({n_pg} pages), each a name with a people link. "
        "Let me look at Sent invitations.", f'print(view("{sent}")[:330])')
    n_sent = _f(r"Sent invitations \((\d+)\)", out).group(1)
    out = yield c.py(
        f"{n_sent} sent invitations, same name links. Let me get every name in my network and save them.",
        f"""net = sorted(set(re.findall(r"^(.+?) \\[/people/\\d+\\]", pages("{net}") + "\\n" + pages("{sent}"), re.M)))
json.dump(net, open("net.json", "w"))
print(len(net), "people in my network")""")
    n_net = _f(r"^(\d+) people in my network", out, re.M).group(1)
    out = yield _open(c, "shop", "the shop", f"{n_net} people in my network.")
    _opened(c, "shop", out)
    out = yield c.py("Let me look at the shop home page.", 'print(view("/", SHOP, "body")[:90])')
    admin = _f(r"Admin \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the shop admin page.", f'print(view("{admin}", SHOP))')
    orders = _f(r"Sales › Orders \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the orders list.", f'print(view("{orders}", SHOP)[:520])')
    sts = [s for s in re.findall(r"\[\?status=(\w+)\]", out) if s in which]
    _f(r"Order \| Date \| Customer \| Status \| Total", out)
    if not sts:
        raise RuntimeError(f"orders list: no status filter for {which!r}")
    day = _iso(since.split("on or after")[1]) if since else ""
    cond = f'c[1] < "{day}" or c[2] not in net' if day else "c[2] not in net"
    out = yield c.py(
        "Orders list: Order | Date | Customer | Status | Total, with a status filter. "
        f"Let me get the {' and '.join(sts)} orders" + (f" since {day}" if day else "")
        + " of the names in my network and sum the totals.",
        f"""net = set(json.load(open("net.json")))
tot = {{}}
for c in {_orders(orders, sts)}:
    if {cond}:
        continue
    tot.setdefault(c[2], []).append(float(c[4].strip("$")))
for name in sorted(tot):
    print(name, len(tot[name]), round(sum(tot[name]), 2))
print(sum(len(x) for x in tot.values()), "orders from", len(tot), "customers, total", round(sum(sum(x) for x in tot.values()), 2))""")
    m = _f(r"^(\d+) orders from (\d+) customers, total ([\d.]+)$", out, re.M)
    if int(m.group(1)) == 0:
        raise RuntimeError(f"no order found: {out[-300:]!r}")
    total = _money(m.group(3))
    yield c.done(f"Answer: {total}. Done.", total)


def _num(amount: str) -> str:
    """'$1,950.00' (task text) -> '1950' (a script literal)."""
    x = float(amount.replace("$", "").replace(",", ""))
    return str(int(x)) if x == int(x) else str(x)


@expert("cross.v3.crm_import_customers")
def crm_import_customers(c):
    grps, amount = c.p["grp"].split(" or "), c.p["amount"]
    amt = _num(amount)
    cards = parse_cards((yield c.lookups(("network", "add a contact")))[0])
    add = next((k for k in cards if k.method == "POST" and k.path == "/contacts"), None)
    out = yield c.first(card_note(add, "creates a contact") + " " + T_HELPER.format(page="home"), 'print(view("/"))')
    contacts = _f(r"contacts \[(\S+)\]", out).group(1)
    people = _f(r"Find people \[(\S+)\]", out).group(1)
    out = yield _open(c, "shop", "the shop")
    _opened(c, "shop", out)
    out = yield c.py("Let me look at the shop home page.", 'print(view("/", SHOP, "body")[:90])')
    admin = _f(r"Admin \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the shop admin page.", f'print(view("{admin}", SHOP))')
    custs = _f(r"All Customers \[(\S+)\]", out).group(1)
    orders = _f(r"Sales › Orders \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the customers list, one customer page and the order statuses.",
                     f'v = view("{custs}", SHOP)\nprint(v[:760])\n'
                     f'print(view(re.search(r"\\[({custs}/\\d+)\\]", v).group(1), SHOP)[:420])\n'
                     f'print(view("{orders}", SHOP)[:160])')
    _f(r"Group \{grp=\}", out)
    _f(r"Name \| Email \| City \| Group", out)
    _f(r"Order \| Date \| Status \| Total", out)
    done = [x for x in re.findall(r"\[\?status=(\w+)\]", out) if x in "completed"]
    if len(done) != 1:
        raise RuntimeError(f"no completed status among the order statuses: {done}")
    lists = ' + "\\n" + '.join(f'pages("{custs}?grp={g}", SHOP)' for g in grps)
    out = yield c.py(
        "Customers list: Name | Email | City | Group, with a group filter (grp). Customer page lists the orders with "
        f"status and total; completed orders have status {done[0]}.\n"
        f"Let me get the {' and '.join(grps)} customers, sum each one's {done[0]} orders, and keep those over {amount}.",
        f"""keep = []
for c in rows({lists}, 4):
    m = re.search(r"(.+) \\[({custs}/\\d+)\\]", c[0])
    if not m:
        continue
    tot = round(sum(float(o[3].strip("$")) for o in rows(view(m.group(2), SHOP), 4) if o[2] == "{done[0]}"), 2)
    if tot > {amt}:
        keep.append([m.group(1), c[1], tot])
        print(m.group(1), c[1], tot)
json.dump(keep, open("cust.json", "w"))
print(len(keep), "customers over {amt}")""")
    n_c = int(_f(r"^(\d+) customers over", out, re.M).group(1))
    if not n_c:
        raise RuntimeError("no customer over the amount")
    out = yield _open(c, "network", "LinkUp", f"{n_c} customers over {amount}.")
    _opened(c, "network", out)
    out = yield c.py("Let me look at my contacts, the people list and one profile.",
                     f'print(view("{contacts}")[:420])\np = view("{people}")\nprint(p[:330])\n'
                     f'print(view(re.search(r"\\[({people}/\\d+)\\]", p).group(1))[:200])')
    new = _f(r"New contact \[(\S+)\]", out).group(1)
    _f(r"Name \| Company \| Email \| Tag", out)
    _f(r"\{q=\} Search", out)
    _f(r"Company: .+ ·", out)
    out = yield c.py(
        "Contacts list: Name | Company | Email | Tag. People search takes q; a profile has Company.\n"
        "Let me read the new contact form, drop the customers already in my contacts and get each one's LinkUp company.",
        f"""print(view("{new}"))
have = set(re.findall(r"^(.+?) \\[{contacts}/\\d+\\]", pages("{contacts}"), re.M))
new = []
for name, email, tot in json.load(open("cust.json")):
    if name in have:
        print(name, "already in contacts")
        continue
    m = re.search(r"^%s \\[({people}/\\d+)\\]" % re.escape(name), view("{people}?" + urlencode({{"q": name}})), re.M)
    company = re.search(r"Company: (.*?) ·", view(m.group(1))).group(1) if m else ""
    new.append([name, email, company])
    print(name, "|", email, "|", company)
json.dump(new, open("new.json", "w"))
print(len(new), "contacts to add")""")
    form = _f(r"FORM (\S+)\n.*\{name=\}\n.*\{email=\}\n.*\{phone=\}\n.*\{company=\}\n.*\{tag=\} (.*)", out)
    if "customer /" not in form.group(2):
        raise RuntimeError(f"the new contact form has no customer tag: {form.group(0)!r}")
    n = int(_f(r"^(\d+) contacts to add", out, re.M).group(1))
    todo = [[a, b, d.strip()] for a, b, d in re.findall(r"^(.+?) \| (\S+@\S+) \|(.*)$", out, re.M)]
    if len(todo) != n or not n:
        raise RuntimeError(f"{len(todo)} contact lines for {n} contacts to add")
    act = (f'replay("{add.id}", name=name, email=email, company=company, tag="customer")' if add
           else f'post("{form.group(1)}", name=name, email=email, company=company, tag="customer")')
    how = f"with card {add.id}" if add else "with the new contact form"
    out = yield c.py(
        f"Now add the {_s(n, 'contact')} {how} and verify.",
        f"""for name, email, company in json.load(open("new.json")):
    {act}
    row = [x for x in view("{contacts}?" + urlencode({{"q": name}})).splitlines() if x.startswith(name + " [")]
    print(" ; ".join(row))
    if len(row) != 1 or not row[0].endswith(email + " | customer") or company not in row[0]:
        raise RuntimeError(name + " was not added as sent")""")
    got = [x for x in out.splitlines() if x.strip()]
    bad = []
    for (name, email, company), line in zip(todo, got):
        want = " ".join(f"{company} | {email} | customer".split())
        if not re.fullmatch(r"%s \[%s/\d+\] \| %s" % (re.escape(name), re.escape(contacts), re.escape(want)), " ".join(line.split())):
            bad.append(line)
    if bad or len(got) != n:
        raise RuntimeError(f"contact read-back failed: {bad[:3]} ({len(got)} of {n})")
    yield c.done(f"All {n} added, tag customer. Done.",
                 f"Added {_s(n, 'customer')} ({' or '.join(grps)}, completed orders over {amount}) to my LinkUp contacts, "
                 'tagged "customer", with their shop email and LinkUp company.')


def _names(text: str) -> list[str]:
    """'a, b and c' (task text) -> ['a', 'b', 'c']."""
    return [x.strip() for x in re.split(r", | and ", text) if x.strip()]


@expert("cross.v3.forge_invite_by_role")
def forge_invite_by_role(c):
    roles, projects = c.p["roles"].split(" or "), _names(c.p["projects"])
    cards = parse_cards((yield c.lookups(("forge", "add a project member")))[0])
    add = next((k for k in cards if k.method == "POST" and re.fullmatch(r"/projects/\{\w+\}/members", k.path)), None)
    out = yield c.first(card_note(add, "adds a project member") + " " + T_HELPER.format(page="projects"),
                        'print(view("/", tag="body")[:560])')
    users = _f(r"Users \[(\S+)\]", out).group(1)
    _f(r"\{q=\} Search", out)
    out = yield _open(c, "network", "LinkUp")
    _opened(c, "network", out)
    out = yield c.py("Let me look at the LinkUp home page.", 'print(view("/", NETWORK, "body")[:60])')
    people = _f(r"People \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the people list.", f'print(view("{people}", NETWORK)[:330])')
    _f(r"\{q=\} Search", out)
    _f(r"\[%s/\d+\] .+ at .+ · " % re.escape(people), out)
    out = yield c.py(
        "People list: name, then headline (role at company) and city; search takes q. "
        "Let me search each role and save the names whose headline role is exactly that role.",
        f"""names = {{}}
for role in {roles!r}:
    for name, head in re.findall(r"^(.+?) \\[{people}/\\d+\\] (.+) · ", pages("{people}?" + urlencode({{"q": role}}), NETWORK), re.M):
        if head.split(" at ")[0] == role:
            names[name] = role
    print(role, sum(r == role for r in names.values()))
json.dump(names, open("roles.json", "w"))
print(len(names), "people with these roles")""")
    n_p = int(_f(r"^(\d+) people with these roles", out, re.M).group(1))
    out = yield _open(c, "forge", "Forge", f"{n_p} people with these roles.")
    _opened(c, "forge", out)
    out = yield c.py(
        f"Let me find the {c.p['projects']} repositories.",
        f"""print(view("{users}")[:300])
for q in {projects!r}:
    print([x for x in view("/?" + urlencode({{"q": q}})).splitlines() if x.startswith(q + " [")])""")
    pid = {}
    for q in projects:
        pid[q] = _f(r"\['%s \[(/projects/\d+)\] \|" % re.escape(q), out).group(1)
    _f(r"^\S+ \[%s/\d+\] \S+" % re.escape(users), out, re.M)
    out = yield c.py("Let me look at one members page.", f'print(view("{pid[projects[0]]}/members"))')
    _f(r"User \| Name \| Role \|", out)
    form = _f(r"FORM (/projects/\d+/members)\n.*\{username=\}\n.*\{access_level=\} (.*)", out)
    if "Developer /" not in form.group(2):
        raise RuntimeError("the invite form has no Developer role")
    out = yield c.py(
        "Members page: User (badges after the username) | Name | Role, and the invite form (username, access_level).\n"
        "Let me read every project's members page, save them and count the badges.",
        f"""mem, badges = {{}}, {{}}
for p in sorted(set(re.findall(r"^.+? \\[(/projects/\\d+)\\] \\| ", pages("/"), re.M))):
    mem[p] = {{}}
    for u, b, role in re.findall(r"^(\\S+) \\[{users}/\\d+\\](.*?) \\| .+? \\| (\\w+) \\| ", view(p + "/members"), re.M):
        mem[p][u] = [b.strip(), role]
        badges.setdefault(b.strip(), set()).add(u)
json.dump(mem, open("mem.json", "w"))
print(len(mem), "projects")
for b in sorted(badges):
    print(repr(b), len(badges[b]), "users")""")
    seen = re.findall(r"^'(.*)' \d+ users", out, re.M)
    if "Blocked" not in " ".join(seen):
        raise RuntimeError(f"no Blocked badge on any members page: {seen}")
    plist = [[q, pid[q]] for q in projects]
    out = yield c.py(
        "Badges: " + ", ".join(x or "none" for x in seen) + ". Blocked accounts carry the Blocked badge.\n"
        "Let me get the users with those names, skip the Blocked ones and list the memberships missing.",
        f"""names, mem = json.load(open("roles.json")), json.load(open("mem.json"))
todo, n, skipped = [], 0, 0
for u, name in re.findall(r"^(\\S+) \\[{users}/\\d+\\] (.+)$", pages("{users}"), re.M):
    if name not in names:
        continue
    badge = " ".join(sorted(set(m[u][0] for m in mem.values() if u in m)))
    if "Blocked" in badge:
        skipped += 1
        print(u, "|", name, "|", names[name], "| skipped:", badge)
        continue
    n += 1
    print(u, "|", name, "|", names[name], "|", badge)
    for q, p in {plist!r}:
        if u in mem[p]:
            print(" ", q, "already", mem[p][u][1])
        else:
            todo.append([q, p, u])
json.dump(todo, open("todo.json", "w"))
print(n, "users,", skipped, "blocked skipped,", len(todo), "memberships to add")""")
    n_c, n_b, n = map(int, _f(r"^(\d+) users, (\d+) blocked skipped, (\d+) memberships to add", out, re.M).groups())
    fact = f"{_s(n_c, 'user')}, {n_b} blocked skipped. "
    if n <= 0:
        yield c.done("No memberships match. Done.",
                     f"Nothing to add: every Forge user with the role {c.p['roles']} is already a member of {c.p['projects']}.")
        return
    par = re.search(r"\{(\w+)\}", add.path).group(1) if add else ""
    act = (f'replay("{add.id}", {par}=int(p.split("/")[-1]), username=u, access_level="Developer")' if add
           else 'post(p + "/members", username=u, access_level="Developer")')
    how = f"with card {add.id}" if add else "with the invite form"
    out = yield c.py(
        fact + f"Now add the {_s(n, 'member')} as Developer {how} and verify.",
        f"""for q, p, u in json.load(open("todo.json")):
    {act}
    row = re.search(r"^%s \\[.*? \\| .+? \\| (\\w+) \\| " % re.escape(u), view(p + "/members"), re.M)
    print(q, u, "|", row and row.group(1))
    if not row or row.group(1) != "Developer":
        raise RuntimeError(u + " is not a Developer of " + q)""")
    got = [x for x in out.splitlines() if x.strip()]
    bad = [x for x in got if not x.rstrip().endswith("| Developer")]
    if bad or len(got) != n:
        raise RuntimeError(f"member read-back failed: {bad[:3]} ({len(got)} of {n})")
    yield c.done(f"All {n} added, role Developer. Done.",
                 f"Added {_s(n, 'membership')} as Developer in {c.p['projects']} for the Forge users whose LinkUp role is {c.p['roles']}.")


def _par(card) -> str:
    return re.search(r"\{(\w+)\}", card.path).group(1)


@expert("cross.v3.customer_outreach")
def customer_outreach(c):
    which, tpl = c.p["which"], c.p["msg_tpl"]
    day = _iso(c.p["since"])
    cards = parse_cards((yield c.lookups(("network", "message, accept or invite a person")))[0])
    msg = next((k for k in cards if k.method == "POST" and re.fullmatch(r"/messages/\{\w+\}", k.path)), None)
    acc = next((k for k in cards if k.method == "POST" and re.fullmatch(r"/network/invitations/\{\w+\}/accept", k.path)), None)
    inv = next((k for k in cards if k.method == "POST" and k.path == "/api/invitations"), None)
    notes = [card_note(k, does) for k, does in ((msg, "sends a message"), (acc, "accepts an invitation"),
                                                (inv, "sends an invitation")) if k]
    out = yield c.first((" ".join(notes) or "No cards.") + " " + T_HELPER.format(page="home"), 'print(view("/"))')
    net = _f(r"pending invitations \[(\S+)\]", out).group(1)
    people = _f(r"Find people \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at My Network and the people list.",
                     f'n = view("{net}")\nprint(n[:480])\nprint("...")\nprint(n[-1100:])\nprint(view("{people}")[:150])')
    sent = _f(r"Sent invitations \[(\S+)\]", out).group(1)
    n_inv = _f(r"Invitations \((\d+)\)", out).group(1)
    n_con, n_pg = _f(r"Connections \((\d+)\)", out).group(1), _f(r"Page 1 of (\d+)", out).group(1)
    _f(r"FORM \S+/ignore Ignore\nFORM \S+/accept Accept", out)
    _f(r"People\n\{q=\} Search", out)
    c1 = _f(r"^.+? \[(%s/\d+)\] .* · connected on" % re.escape(people), out, re.M).group(1)
    out = yield c.py(
        f"My Network has {n_inv} invitations (each with an accept form) and {n_con} connections ({n_pg} pages); "
        "people search takes q. Let me look at Sent invitations and one connection's profile.",
        f'print(view("{sent}")[:330])\nprint(view("{c1}")[:300])')
    n_sent = _f(r"Sent invitations \((\d+)\)", out).group(1)
    s1 = _f(r"^.+? \[(%s/\d+)\] \| " % re.escape(people), out, re.M).group(1)
    th1 = _f(r"1st-degree connection .* Message \[(\S+)\]", out).group(1)
    out = yield c.py(
        f"{n_sent} sent invitations, same name links. A connection's profile says 1st-degree connection and links the "
        "message thread.\nLet me save who invited me (with the accept form), my connections and who I invited, "
        "then look at that thread and the profile of someone I invited.",
        f"""n = pages("{net}")
inv = {{a: [b, d] for a, b, d in re.findall(r"^(.+?) \\[({people}/\\d+)\\] .*\\n(?:“.*\\n)?FORM \\S+ Ignore\\nFORM (\\S+) Accept", n, re.M)}}
conn = {{}}
for part in n.split("\\nConnections (")[1:]:
    conn.update(re.findall(r"^(.+?) \\[({people}/\\d+)\\]", part.split("\\nPage ")[0], re.M))
sent = sorted(set(re.findall(r"^(.+?) \\[{people}/\\d+\\]", pages("{sent}"), re.M)))
json.dump([inv, conn, sent], open("net.json", "w"))
print(len(inv), "invited me,", len(conn), "connections,", len(sent), "invited by me")
print(view("{th1}")[-120:])
print(view("{s1}")[:260])""")
    m = _f(r"^(\d+) invited me, (\d+) connections, (\d+) invited by me", out, re.M)
    if m.group(1) != n_inv or m.group(2) != n_con or m.group(3) != n_sent:
        raise RuntimeError(f"network counts differ from the page headings: {m.group(0)}")
    tf = _f(r"FORM (/messages/\d+)\n.*\{body=\}", out)
    if tf.group(1) != th1:
        raise RuntimeError("the thread form does not post to the thread's own path")
    _f(r"^Invitation pending$", out, re.M)
    out = yield _open(c, "shop", "the shop", "Thread form posts body; an invited person's profile says Invitation pending.")
    _opened(c, "shop", out)
    out = yield c.py("Let me look at the shop home page.", 'print(view("/", SHOP, "body")[:90])')
    admin = _f(r"Admin \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the shop admin page.", f'print(view("{admin}", SHOP))')
    orders = _f(r"Sales › Orders \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the orders list.", f'print(view("{orders}", SHOP)[:520])')
    sts = [s for s in re.findall(r"\[\?status=(\w+)\]", out) if s in which]
    _f(r"Order \| Date \| Customer \| Status \| Total", out)
    if not sts:
        raise RuntimeError(f"orders list: no status filter for {which!r}")
    out = yield c.py(
        "Orders list: Order | Date | Customer | Status | Total, with a status filter. "
        f"Let me get the customers with a {' or '.join(sts)} order since {day} and save them.",
        f"""cust = set()
for c in {_orders(orders, sts)}:
    if c[0][0] == "#" and c[1] >= "{day}":
        cust.add(c[2])
json.dump(sorted(cust), open("cust.json", "w"))
print(len(cust), "customers")""")
    n_c = int(_f(r"^(\d+) customers", out, re.M).group(1))
    if not n_c:
        raise RuntimeError("no customer found")
    out = yield _open(c, "network", "LinkUp", f"{_s(n_c, 'customer')}.")
    _opened(c, "network", out)
    out = yield c.py(
        "Let me plan each customer: connection -> message (thread link from the profile), invited me -> accept, "
        "invited by me -> skip, otherwise search the profile -> invite. Then look at the script of one profile to invite.",
        f"""inv, conn, sent = json.load(open("net.json"))
plan = []
for name in json.load(open("cust.json")):
    if name in conn:
        plan.append([name, "message", conn[name], re.search(r"Message \\[(\\S+)\\]", view(conn[name])).group(1)])
    elif name in inv:
        plan.append([name, "accept", *inv[name]])
    elif name in sent:
        print(name, "| already invited")
        continue
    else:
        m = re.search(r"^%s \\[({people}/\\d+)\\]" % re.escape(name), view("{people}?" + urlencode({{"q": name}})), re.M)
        if not m:
            continue
        plan.append([name, "invite", m.group(1), ""])
    print(" | ".join(plan[-1]))
json.dump(plan, open("plan.json", "w"))
print(len(plan), "people to reach")
for x in [x for x in plan if x[1] == "invite"][:1]:
    print(x[2], [y for y in view(x[2]).splitlines() if y.startswith("JS api")])""")
    n = int(_f(r"^(\d+) people to reach", out, re.M).group(1))
    plan = re.findall(r"^(.+?) \| (message|accept|invite) \| (%s/\d+) \|(.*)$" % re.escape(people), out, re.M)
    if len(plan) != n:
        raise RuntimeError(f"{len(plan)} plan lines for {n} people")
    if not n:
        yield c.done("No customers match. Done.", "No shop customer with such an order has a LinkUp profile to reach.")
        return
    k = {a: sum(1 for x in plan if x[1] == a) for a in ("message", "accept", "invite")}
    branch = []
    if k["message"]:
        act = f'replay("{msg.id}", {_par(msg)}=int(x.split("/")[-1]), body=text)' if msg else "post(x, body=text)"
        branch.append(f"""    if act == "message":
        {act}
        back = [y for y in view(x).splitlines() if text in y][-1:]""")
    if k["accept"]:
        act = f'replay("{acc.id}", {_par(acc)}=int(x.split("/")[-2]))' if acc else "post(x)"
        branch.append(f"""    if act == "accept":
        {act}
        back = re.findall(r"1st-degree connection", view(path))""")
    if k["invite"]:
        a = _f(r"^(%s/(\d+)) \[.*JS api (/api/invitations) \{recipient_id:(\d+),message:" % re.escape(people), out, re.M)
        if a.group(2) != a.group(4):
            raise RuntimeError("recipient_id is not the profile's id")
        act = (f'replay("{inv.id}", recipient_id=int(path.split("/")[-1]), message=text)' if inv
               else f'api("{a.group(3)}", recipient_id=int(path.split("/")[-1]), message=text)')
        branch.append(f"""    if act == "invite":
        {act}
        back = re.findall(r"Invitation pending", view(path))""")
    used = [x.id for x, a in ((msg, "message"), (acc, "accept"), (inv, "invite")) if x and k[a]]
    todo = ", ".join(f"{a} {k[a]}" for a in ("message", "accept", "invite") if k[a])
    how = (f"with cards {', '.join(used)}" if len(used) > 1 else f"with card {used[0]}" if used
           else "with the " + ", ".join(w for a, w in (("message", "thread form"), ("accept", "accept form"),
                                                        ("invite", "invitation script")) if k[a]))
    fact = "Profile script sends recipient_id (the profile's id) and message. " if k["invite"] else ""
    out = yield c.py(
        fact + f"Now {todo} {'person' if n == 1 else 'people'} {how} and verify.",
        f"""for name, act, path, x in json.load(open("plan.json")):
    text = {tpl!r}.replace("<first name>", name.split()[0])
""" + "\n".join(branch) + """
    print(name, "|", act, "|", " ".join(back))
    if not back:
        raise RuntimeError(name + ": " + act + " not done")""")
    got = [x for x in out.splitlines() if x.strip()]
    ok = {"message": tpl.split("<first name>")[-1], "accept": "1st-degree connection", "invite": "Invitation pending"}
    bad = [g for g, p in zip(got, plan) if not (g.startswith(f"{p[0]} | {p[1]} | ") and g.rstrip().endswith(ok[p[1]]))]
    if bad or len(got) != n:
        raise RuntimeError(f"outreach read-back failed: {bad[:3]} ({len(got)} of {n})")
    parts = [x for x in (k["message"] and f"{k['message']} messaged",
                         k["accept"] and f"{_s(k['accept'], 'invitation')} accepted",
                         k["invite"] and f"{_s(k['invite'], 'connection request')} sent") if x]
    yield c.done(f"All {n} reached. Done.",
                 f"Reached out to {_s(n, 'shop customer')} on LinkUp: {', '.join(parts)}.")
