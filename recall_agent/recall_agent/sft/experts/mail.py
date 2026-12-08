"""Experts for the mail train templates."""
from __future__ import annotations

import re

from ..core import T_HELPER, card_note, expert, find_card, parse_cards  # noqa: F401

MAIN = '.split("Search help [/search-help]\\n")[1]'  # the page after the sidebar (seen on the first page)


def notes(*pairs) -> str:
    """The card sentences of an expert with several actions: one per card found, 'No cards.' if none was."""
    found = [card_note(card, does) for card, does in pairs if card]
    return " ".join(found) if found else card_note(None, "")


def card_with(cards, method: str, path_part: str, param: str):
    """The first card of that endpoint whose params include `param` (the /bulk cards differ: ids or all + scope)."""
    return next((x for x in cards if x.method == method and path_part in x.path and param in x.params), None)


def path_param(card) -> str:
    return re.search(r"\{(\w+)\}", card.path).group(1)


def pl(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def names(text: str) -> list[str]:
    """'A, B and C' -> ['A', 'B', 'C'] (quotes dropped)."""
    return [x.strip().strip('"') for x in re.split(r", | and ", text) if x.strip()]


@expert("mail.v3.bill_snooze")
def bill_snooze(c):
    billers = names(c.p["billers"])
    k = int(c.p["k_text"].split()[0])
    cards = parse_cards((yield c.lookup("snooze, star or archive a bill")))
    snooze = find_card(cards, "POST", "/snooze")
    star = find_card(cards, "POST", "/star")
    arch = find_card(cards, "POST", "/archive")
    out = yield c.first(notes((snooze, "snoozes an email"), (star, "stars an email"), (arch, "archives an email")) + " "
                        + T_HELPER.format(page="inbox"), 'print(view("/", tag="body"))')
    today = re.search(r"Today is (\d{4})-(\d\d)-(\d\d)\.", out).groups()
    help_ = re.search(r"Search help \[(\S+)\]", out).group(1)
    out = yield c.py("Read search help.", f'print(view("{help_}"){MAIN})')
    if "from:" not in out or "in:inbox" not in out:
        raise RuntimeError("search help does not list from: and in:inbox")
    out = yield c.py(
        "Let me search one biller's inbox mail and every biller's payment confirmations.",
        f'''v = view("/?" + urlencode({{"q": 'from:"{billers[0]}" in:inbox'}}))
print(v[v.index("| From |"):])
for b in {billers!r}:
    for x in pages("/?" + urlencode({{"q": 'from:"%s" payment' % b}})).splitlines():
        if x.startswith("{{ids="):
            print(x)''')
    inbox = out.split("Today is")[0]
    first = next(i for s, i in re.findall(r"> \| (?:● )?(.*) \[/m/(\d+)\]", inbox) if "Payment received" not in s)
    if not re.search(r"Payment received for bill B-\d+", out):
        raise RuntimeError("no payment confirmation in the search results")
    out = yield c.py(
        'Payment confirmations have the subject "Payment received for bill B-<number>". Let me look at one bill page.',
        f'print(view("/m/{first}"){MAIN})')
    if not re.search(r"Bill B-\d+\. .*Due date: \w+ \d+, \d{4}", out):
        raise RuntimeError(f"message {first} is not a bill")
    acts = {
        "archive": (f'replay("{arch.id}", {path_param(arch)}=int(mid))' if arch else 'post("/m/%s/archive" % mid)'),
        "star": (f'replay("{star.id}", {path_param(star)}=int(mid), starred=True)' if star
                 else 'api("/api/messages/%s/star" % mid, starred=True)'),
        "snooze": (f'replay("{snooze.id}", {path_param(snooze)}=int(mid), until=until)' if snooze
                   else 'api("/api/messages/%s/snooze" % mid, until=until)'),
    }
    out = yield c.py(
        f"Bill page has the bill number and due date. Today is {'-'.join(today)}.\nRules: paid -> archive; due date - "
        f"{c.p['k_text']} <= today -> star; else snooze until that day.\nLet me read every biller's inbox bills and decide.",
        f'''from datetime import date, datetime, timedelta
today = date({int(today[0])}, {int(today[1])}, {int(today[2])})
plan = []
for b in {billers!r}:
    paid = re.findall(r"Payment received for bill (B-\\d+)", pages("/?" + urlencode({{"q": 'from:"%s" payment' % b}})))
    for mid in re.findall(r"\\{{ids=(\\d+)\\}}", pages("/?" + urlencode({{"q": 'from:"%s" in:inbox' % b}}))):
        m = re.search(r"Bill (B-\\d+)\\. .*Due date: (\\w+ \\d+, \\d+)", view("/m/" + mid))
        if not m:
            continue
        until = datetime.strptime(m.group(2), "%B %d, %Y").date() - timedelta(days={k})
        act = "archive" if m.group(1) in paid else "star" if until <= today else "snooze"
        plan.append([mid, act, str(until)])
        print(mid, b, m.group(1), "due", m.group(2), "->", act, until if act == "snooze" else "")
json.dump(plan, open("plan.json", "w"))
n = [sum(p[1] == a for p in plan) for a in ("archive", "star", "snooze")]
print(len(plan), "bills: archive %d, star %d, snooze %d" % tuple(n))''')
    n = int(re.search(r"(\d+) bills:", out).group(1))
    na, ns, nz = (int(x) for x in re.search(r"bills: archive (\d+), star (\d+), snooze (\d+)", out).groups())
    want = {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(r"^(\d+) .* -> (archive|star|snooze) ?(\S*)$", out, re.M)}
    used = [x for x in (arch, star, snooze) if x]
    how = ("with cards " + ", ".join(x.id for x in used) if len(used) == 3 else
           "with the archive form and the star and snooze api calls" if not used else
           "with " + ", ".join("card " + x.id for x in used) + " and the page's own requests for the rest")
    if not n:
        yield c.done("No bills match. Done.", f"No {c.p['billers']} bills are in the inbox.")
        return
    does = [x for x, k_ in ((f"archive the {na} paid", na), (f"star {ns}", ns), (f"snooze {nz}", nz)) if k_]
    does = does[0] if len(does) == 1 else ", ".join(does[:-1]) + " and " + does[-1]
    out = yield c.py(
        f"Now sort the {pl(n, 'bill')} ({does}) {how} and verify.",
        f'''for mid, act, until in json.load(open("plan.json")):
    was = re.search(r"\\nIn (.*)", view("/m/" + mid)).group(1)
    if act == "archive":
        {acts["archive"]}
    elif act == "star":
        {acts["star"]}
    else:
        {acts["snooze"]}
    now = re.search(r"\\nIn (.*)", view("/m/" + mid)).group(1)
    print(mid, act, "|", now)
    if now == was or (act == "snooze" and until not in now):
        raise RuntimeError(mid + " was not changed: " + now)''')
    lines = [x for x in out.splitlines() if " | " in x]
    bad = [x for x in lines if want.get(x.split()[0], ("",))[0] != x.split()[1]
           or (x.split()[1] == "snooze" and want[x.split()[0]][1] not in x.split(" | ", 1)[1])]
    if bad or len(lines) != n or len(want) != n or "RuntimeError" in out:
        raise RuntimeError(f"bill read-back failed: {bad[:3]} ({len(lines)} of {n})")
    yield c.done(f"All {n} sorted: {na} archived, {ns} starred, {nz} snoozed. Done.",
                 f"Sorted the {n} {c.p['billers']} bills in the inbox: archived {na} paid, starred {ns}, snoozed {nz} "
                 f"until {c.p['k_text']} before the due date.")


def ymd(text: str, today: str) -> str:
    """'July 31' or 'July 31, 2026' -> '2026-07-31' (the year of today's date when the text has none)."""
    from datetime import datetime
    text = text if re.search(r"\d{4}", text) else f"{text}, {today[:4]}"
    return datetime.strptime(text, "%B %d, %Y").date().isoformat()


BUTTONS = '''print(re.findall(r"<button[^>]*>[^<]*", recall("fetch", BASE + "/").split('action="/bulk"')[1])[:10])'''


@expert("mail.v3.newsletter_purge")
def newsletter_purge(c):
    lists = names(c.p["lists"])
    cards = parse_cards((yield c.lookup("delete selected emails in bulk")))
    bulk = card_with(cards, "POST", "/bulk", "ids")
    out = yield c.first(card_note(bulk, "acts on the selected emails") + " " + T_HELPER.format(page="inbox"),
                        'print(view("/", tag="body"))')
    today = re.search(r"Today is (\S+)\.", out).group(1)
    help_ = re.search(r"Search help \[(\S+)\]", out).group(1)
    sent = re.search(r"Sent \[(\S+)\]", out).group(1)
    before = ymd(c.p["cut_text"], today).replace("-", "/")
    out = yield c.py("Read search help and the Sent page.", f'print(view("{help_}"){MAIN})\nprint(view("{sent}"){MAIN})')
    if "list:" not in out or "before:" not in out:
        raise RuntimeError("search help does not list list: and before:")
    fwd = re.search(r"\| Fwd: .* \[(/drafts/\d+)\]", out)
    if not fwd or not re.search(r"Next \[\S+\]", out):
        raise RuntimeError("no forward on the first Sent page")
    q = f"""'list:"%s" before:{before}' % b"""
    out = yield c.py(
        'Sent lists forwards as "Fwd: <subject>" with a link to the sent message. Let me look at one forward and one '
        "newsletter's search" + ("." if bulk else ", and the bulk form's buttons."),
        f'''print(view("{fwd.group(1)}"){MAIN})
b = "{lists[0]}"
v = view("/?" + urlencode({{"q": {q}}}))
print(v[v.index("| From |"):][:900])''' + ("" if bulk else "\n" + BUTTONS))
    if not re.search(r"Forward of: .* \[/m/\d+\]", out):
        raise RuntimeError("the forward page does not link the forwarded email")
    if not bulk and 'name="action" value="trash"' not in out:
        raise RuntimeError("no trash button in the bulk form")
    out = yield c.py(
        "Forward page links the forwarded email (Forward of). List rows have the user labels in [brackets]"
        + ("" if bulk else '; Delete is button action=trash') + f".\nLet me get both newsletters' forwards from Sent "
        f"and their issues before {before}, keeping the labeled and forwarded ones.",
        f'''fwd = set()
for c in rows(pages("{sent}"), 3):
    if c[1].startswith(("Fwd: {lists[0]} #", "Fwd: {lists[1]} #")):
        d = view(re.search(r"\\[(/drafts/\\d+)\\]", c[1]).group(1))
        fwd.add(re.search(r"Forward of: .* \\[/m/(\\d+)\\]", d).group(1))
ids = []
for b in {lists!r}:
    for x in pages("/?" + urlencode({{"q": {q}}})).splitlines():
        if not x.startswith("{{ids=") or " | %s <" % b not in x:
            continue
        mid = re.search(r"ids=(\\d+)", x).group(1)
        labels = re.findall(r"\\[(.*?)\\]", x.split("[/m/%s]" % mid)[1])
        if labels or mid in fwd:
            print(mid, "keep", labels or "forwarded")
        else:
            ids.append(mid)
            if len(ids) <= 40:
                print(mid, x.split(" | ")[-1])
json.dump(ids, open("ids.json", "w"))
print(len(fwd), "forwards;", len(ids), "issues to trash")''')
    n = int(re.search(r"(\d+) issues to trash", out).group(1))
    kept = len(re.findall(r"^\d+ keep ", out, re.M))
    act = (f'for i in ids:\n    replay("{bulk.id}", action="trash", ids=int(i))' if bulk else
           'recall("fetch", BASE + "/bulk", "-X", "POST", "-d", urlencode({"action": "trash", "back": "/", "ids": ids}, doseq=True))')
    how = f"with card {bulk.id} (one id per replay)" if bulk else "with the bulk form"
    if not n:
        yield c.done("No issues match. Done.", f"No {c.p['lists']} issue received before {c.p['cut_text']} had to be deleted.")
        return
    out = yield c.py(
        f"Now trash the {pl(n, 'issue')} {how} and verify.",
        f'''ids = json.load(open("ids.json"))
{act}
left = []
for b in {lists!r}:
    left += re.findall(r"\\{{ids=(\\d+)\\}} \\| %s <" % b, pages("/?" + urlencode({{"q": {q}}})))
still = [i for i in ids if i in left]
print(len(still), "of", len(ids), "still listed |", len(left), "left:", " ".join(left))
if still:
    raise RuntimeError("not trashed: " + " ".join(still))''')
    m = re.search(r"^0 of (\d+) still listed \| (\d+) left:", out, re.M)
    if not m or int(m.group(1)) != n or int(m.group(2)) != kept:
        raise RuntimeError(f"trash read-back failed: {out[:200]} (want {n} trashed, {kept} kept)")
    yield c.done(f"All {n} trashed, {kept} kept. Done.",
                 f"Moved {n} {c.p['lists']} issues received before {c.p['cut_text']} to Trash; kept the {kept} labeled "
                 "or forwarded ones.")


def is_coming(text: str) -> bool:
    """Whether a reply text says the person comes (the model reads the distinct reply texts; this stands in for it)."""
    t = text.lower()
    if re.search(r"can't|cannot|sorry|unfortunately|\bno\b|\bpass\b|away|maybe|not sure|will let you know", t):
        return False
    if re.search(r"\byes\b|count me in|i'll be there|happy to join|can come|see you there|i'm in\b", t):
        return True
    raise RuntimeError(f"cannot classify the reply {text!r}")


FORMS = '''print("\\n".join(re.findall(r"<form[^>]*>", recall("fetch", BASE + "/contacts"))))'''


@expert("mail.v3.rsvp_group")
def rsvp_group(c):
    group, event = c.p["group"], c.p["event"]
    cards = parse_cards((yield c.lookup("add contacts to a new contact group")))
    contact = next((x for x in cards if x.method == "POST" and x.path == "/contacts"), None)
    grp = next((x for x in cards if x.method == "POST" and x.path.endswith("/groups")), None)
    member = next((x for x in cards if x.method == "POST" and x.path.endswith("/members")), None)
    warm = bool(contact and grp and member)
    out = yield c.first(notes((contact, "creates a contact"), (grp, "creates a contact group"),
                              (member, "adds contacts to a group")) + " " + T_HELPER.format(page="inbox"),
                        'print(view("/", tag="body"))')
    help_ = re.search(r"Search help \[(\S+)\]", out).group(1)
    contacts = re.search(r"Contacts \[(\S+)\]", out).group(1)
    out = yield c.py(
        "Read search help and the contacts page.",
        f'print(view("{help_}"){MAIN})\nv = view("{contacts}"){MAIN}\nprint(v[:1100])\nprint(v[v.index("\\nPage "):])'
        + ("" if warm else "\n" + FORMS))
    if "subject:" not in out or "in:sent" not in out:
        raise RuntimeError("search help does not list subject: and in:sent")
    if not warm and not ("FORM /contacts/groups {name=}" in out and re.search(r"FORM /contacts\n.*\{name=\}\n.*\{email=\}", out)
                         and "'/contacts/groups/'+document.getElementById('group-select').value+'/members'" in out):
        raise RuntimeError("the contacts page does not show the three forms")
    q = f'subject:"RSVP: {event}"'
    out = yield c.py(
        "Contacts list has ids, names and emails"
        + ("" if warm else "; forms: new contact (name, email), new group (name), and the selected ids are posted to "
           "the group's members form") + ".\nLet me search the RSVP thread and my own reply in Sent, and look at the "
        "thread page.",
        f'''q = '{q}'
v = view("/?" + urlencode({{"q": q}}))
print(v[v.index("| From |"):][:500])
print(v[v.index("\\nPage "):])
s = view("/?" + urlencode({{"q": q + " in:sent"}}))
print(s[s.index("| From |"):])
print(view(re.search(r"\\[(/m/\\d+)\\]", v).group(1)){MAIN}[:2600])''')
    me = re.search(r"\{ids=\d+\} \| .*? <(\S+)> \| .*\(sent\)", out)
    thread = re.search(r"\{ids=(\d+)\}", out).group(1)
    n_msgs = re.search(r"Conversation \((\d+) messages\)", out)
    if not me or not n_msgs or not re.search(r"From: .* < \S+ > · \S+ \S+", out):
        raise RuntimeError("the RSVP thread or my reply was not found")
    me = me.group(1)
    out = yield c.py(
        f"Thread page has all {n_msgs.group(1)} messages in time order: From name <email>, To, then the text; the first "
        f"is the invitation. My reply is from {me}.\nLet me take each person's latest reply (not mine) and count the "
        "distinct reply texts.",
        f'''t = view("/m/{thread}")
last = {{}}
for name, email, body in re.findall(r"From: (.*?) < (\\S+) > · .*\\nTo: .*\\n(.*)\\n", t)[1:]:
    if email != "{me}":
        last[email.lower()] = [name, body.rsplit(" - ", 1)[0]]
json.dump(last, open("last.json", "w"))
texts = [b for n, b in last.values()]
for b in sorted(set(texts)):
    print(texts.count(b), b)
print(len(last), "people replied")''')
    texts = re.findall(r"^\d+ (.+)$", out.split("people replied")[0], re.M)
    yes = [t for t in texts if is_coming(t)]
    if not yes or len(yes) == len(texts):
        raise RuntimeError(f"reply texts not understood: {texts}")
    out = yield c.py(
        "Coming: " + ", ".join(f'"{t}"' for t in yes) + ". The other texts are no or maybe.\nLet me list who is coming "
        "and match them with my contacts by email.",
        f'''yes = {yes!r}
ids = {{e.lower(): i for i, e in re.findall(r"\\{{ids=(\\d+)\\}} \\| .* \\| (\\S+@\\S+)", pages("{contacts}"))}}
going = []
for email, (name, body) in sorted(json.load(open("last.json")).items()):
    if body in yes:
        going.append([name, email, ids.get(email)])
        print(name, "|", email, "|", ids.get(email, "new"))
json.dump(going, open("going.json", "w"))
print(len(going), "coming:", sum(1 for g in going if not g[2]), "new contacts")''')
    n, new = (int(x) for x in re.search(r"(\d+) coming: (\d+) new contacts", out).groups())
    mk = f'replay("{contact.id}", name=name, email=email)' if warm else 'post("/contacts", name=name, email=email)'
    slug = lambda card: 'item_slug="contacts", ' if "item_slug" in card.params else ""  # noqa: E731
    mg = f'replay("{grp.id}", {slug(grp)}name="{group}")' if warm else f'post("/contacts/groups", name="{group}")'
    gp = [x for x in re.findall(r"\{(\w+)\}", member.path) if x != "item_slug"][0] if warm else ""
    add = (f'for i in ids:\n    replay("{member.id}", {slug(member)}{gp}=int(gid), ids=int(i))' if warm else
           'recall("fetch", BASE + "/contacts/groups/%s/members" % gid, "-X", "POST", "-d", urlencode({"ids": ids}, doseq=True))')
    how = (f"with card {contact.id}, create the group with card {grp.id}, add all {n} with card {member.id} (one id per replay)"
           if warm else f"with the new contact form, create the group with the new group form, add all {n} with the members form")
    if not n:
        yield c.done("No people match. Done.", f"Nobody else is coming to the {event} by the latest replies; no group was created.")
        return
    out = yield c.py(
        f"Now add the {pl(new, 'new contact')} {how} and verify.",
        f'''going = json.load(open("going.json"))
for name, email, cid in going:
    if not cid:
        {mk}
{mg}
v = pages("{contacts}")
gid = v.split("{group} [/contacts?group=")[1].split("]")[0]
ids = {{e.lower(): i for i, e in re.findall(r"\\{{ids=(\\d+)\\}} \\| .* \\| (\\S+@\\S+)", v)}}
for name, email, cid in going:
    if not cid:
        print(name, "|", email, "| contact", ids.get(email))
    if email not in ids:
        raise RuntimeError(email + " is not in contacts")
ids = [ids[email] for name, email, cid in going]
{add}
m = re.findall(r"\\{{ids=(\\d+)\\}}", pages("/contacts?group=" + gid))
print("group", gid, "|", len(m), "members,", len(set(ids) - set(m)), "missing")
if len(m) != len(ids) or set(ids) - set(m):
    raise RuntimeError("group members differ")''')
    made = re.findall(r"^.* \| \S+@\S+ \| contact \d+$", out, re.M)
    ok = re.search(rf"^group \d+ \| {n} members, 0 missing", out, re.M)
    if len(made) != new or not ok:
        raise RuntimeError(f"group read-back failed: {out[-300:]} ({len(made)} of {new} contacts)")
    yield c.done(f"All {n} added, group has {pl(n, 'member')}. Done.",
                 f'Created the contact group "{group}" with the {n} people coming to the {event}; {new} of them were '
                 "added as new contacts first.")


@expert("mail.v3.unsubscribe_stale")
def unsubscribe_stale(c):
    cards = parse_cards((yield c.lookup("unsubscribe from a newsletter and trash its emails")))
    unsub = find_card(cards, "POST", "/unsubscribe")
    bulk = card_with(cards, "POST", "/bulk", "all")
    warm = bool(unsub and bulk)
    out = yield c.first(notes((unsub, "unsubscribes from a mailing list"), (bulk, "acts on the selected emails")) + " "
                        + T_HELPER.format(page="inbox"), 'print(view("/", tag="body"))')
    today = re.search(r"Today is (\S+)\.", out).group(1)
    help_ = re.search(r"Search help \[(\S+)\]", out).group(1)
    subs = re.search(r"Subscriptions \[(\S+)\]", out).group(1)
    if not re.search(r"\{scope=.*\} \{sel=\w+\}\n\{all=1\} Select all", out):
        raise RuntimeError("the inbox does not show the select-all fields")
    cut = ymd(c.p["cut_text"], today).replace("-", "/")
    out = yield c.py("Read search help and the subscriptions page.",
                     f'print(view("{help_}"){MAIN})\nprint(view("{subs}"){MAIN}[:900])')
    if not all(x in out for x in ("from:", "after:", "is:read", "is:starred")):
        raise RuntimeError("search help does not list from:, after:, is:read and is:starred")
    first = re.search(r"\| subscribed \| latest email \[(/m/\d+)\]", out).group(1)
    out = yield c.py(
        "Subscriptions lists each newsletter's address, email count, status and latest email.\nLet me look at one latest "
        "email and its unsubscribe page" + ("." if warm else ", and the bulk form's buttons."),
        f'''e = view("{first}"){MAIN}
print(e)
print(view(re.search(r"\\[(/lists/\\S+)\\]", e).group(1)){MAIN})''' + ("" if warm else "\n" + BUTTONS))
    if not re.search(r"\[/lists/\d+/unsubscribe\?t=\w+\]", out) or not re.search(r"FORM /lists/\d+/unsubscribe \{t=\w+\}", out):
        raise RuntimeError("no unsubscribe link or form")
    if not warm and 'name="action" value="trash"' not in out:
        raise RuntimeError("no trash button in the bulk form")
    out = yield c.py(
        "Email page has the Unsubscribe link with the list id and a token t; the unsubscribe form posts t"
        + ("" if warm else "; Delete is button action=trash") + f".\nLet me count each subscribed newsletter's emails "
        f"since {cut}, the read ones among them, and its starred ones.",
        f'''def count(q):
    return int(re.search(r"\\((\\d+) results\\)", view("/?" + urlencode({{"q": q}}))).group(1))

todo = []
for name, addr, n, status, latest in rows(view("{subs}"), 5):
    if status != "subscribed":
        continue
    since = count("from:%s after:{cut}" % addr)
    if not since or count("from:%s after:{cut} is:read" % addr):
        continue
    star = count("from:%s is:starred" % addr)
    print(name, "|", since, "since, 0 read,", star, "starred ->", "keep" if star else "unsubscribe")
    if not star:
        todo.append([name, addr, re.search(r"\\[(\\S+)\\]", latest).group(1)])
json.dump(todo, open("todo.json", "w"))
print(len(todo), "newsletters to unsubscribe")''')
    n = int(re.search(r"(\d+) newsletters to unsubscribe", out).group(1))
    a1 = (f'replay("{unsub.id}", {path_param(unsub)}=int(lid), t=tok)' if warm else 'post("/lists/%s/unsubscribe" % lid, t=tok)')
    a2 = (f'replay("{bulk.id}", action="trash", all="1", scope=scope, sel=sel)' if warm else
          'post("/bulk", action="trash", all="1", scope=scope, sel=sel, back="/")')
    how = (f"with card {unsub.id}, trash all their emails with card {bulk.id}" if warm else
           "with the unsubscribe form, trash all their emails with the bulk form (all=1, scope, sel)")
    if not n:
        yield c.done("No newsletters match. Done.", f"No subscribed newsletter has only unread issues since {c.p['cut_text']} and no starred issue.")
        return
    out = yield c.py(
        f"Now unsubscribe from the {pl(n, 'newsletter')} {how} and verify.",
        f'''for name, addr, latest in json.load(open("todo.json")):
    lid, tok = re.search(r"\\[/lists/(\\d+)/unsubscribe\\?t=(\\w+)\\]", view(latest)).groups()
    {a1}
    scope, sel = re.search(r"\\{{scope=(.*?)\\}} \\{{sel=(\\w+)\\}}", view("/?" + urlencode({{"q": "from:" + addr}}))).groups()
    {a2}
    row = [x for x in rows(view("{subs}"), 5) if x[0] == name][0]
    print(name, "|", row[2], "emails |", row[3])
    if row[3] == "subscribed" or row[2] != "0":
        raise RuntimeError(name + " is not done")''')
    lines = [x for x in out.splitlines() if " | " in x]
    status = {x.rsplit(" | ", 1)[1].strip() for x in lines}
    bad = [x for x in lines if "| 0 emails |" not in x]
    if bad or len(lines) != n or len(status) != 1 or "RuntimeError" in out:
        raise RuntimeError(f"unsubscribe read-back failed: {bad[:3]} ({len(lines)} of {n})")
    yield c.done(f"All {n} {status.pop()}, 0 emails left. Done.",
                 f"Unsubscribed from {n} newsletters with no issue read since {c.p['cut_text']} and moved all their "
                 "emails to Trash: " + ", ".join(x.split(" | ")[0] for x in lines) + ".")


@expert("mail.v3.forward_invoices")
def forward_invoices(c):
    month = c.p["month"]
    skip = names(c.p["vendors"].split("except ", 1)[1]) if "except " in c.p["vendors"] else []
    cards = parse_cards((yield c.lookup("forward an email and send the draft")))
    draft = next((x for x in cards if x.method == "POST" and x.path == "/drafts" and "forward_of" in x.params), None)
    send = next((x for x in cards if x.method == "POST" and x.path.endswith("/send") and "send_at" not in x.params), None)
    warm = bool(draft and send)
    out = yield c.first(notes((draft, "saves a draft"), (send, "sends a draft")) + " " + T_HELPER.format(page="inbox"),
                        'print(view("/", tag="body"))')
    year = re.search(r"Today is (\d{4})-", out).group(1)
    help_ = re.search(r"Search help \[(\S+)\]", out).group(1)
    drafts = re.search(r"Drafts \[(\S+)\]", out).group(1)
    out = yield c.py("Read search help.", f'print(view("{help_}"){MAIN})')
    if "subject:" not in out:
        raise RuntimeError("search help does not list subject:")
    out = yield c.py(
        "Let me find the expense policy email and search the invoice emails.",
        f"""v = view("/?" + urlencode({{"q": 'subject:"expense policy"'}}))
print(view(re.search(r"\\[(/m/\\d+)\\]", v).group(1)){MAIN})
v = view("/?" + urlencode({{"q": "subject:invoice"}}))
print(v[v.index("| From |"):][:900])
print(v[v.index("\\nPage "):])""")
    flat = " ".join(out.split())
    to = re.search(r"Forward each business invoice email to (\S+@[\w.-]*\w)", flat)
    need = ("forward only the most recent email for that invoice number", "Credit notes against business invoices are forwarded too",
            "billed to you personally are not ours", "belong to the month of the date printed on them")
    if not to or not all(x in flat for x in need):
        raise RuntimeError("the expense policy does not read as expected")
    to = to.group(1)
    one = re.search(r"\| (?:● )?(?:Invoice INV-\S+ from|Reminder: invoice INV-\S+ is due).* \[/m/(\d+)\]", out)
    if not one:
        raise RuntimeError("no vendor invoice on the first search page")
    out = yield c.py(
        f"Policy: forward business invoices to {to}, not the ones billed to me personally; for a re-sent invoice only "
        "the most recent email of that invoice number; credit notes against business invoices too.\nMonth = the date "
        "printed on the invoice or credit note, not the email date.\nLet me look at one invoice email and its forward "
        "form, one credit note email and one existing draft.",
        f"""print(view("/m/{one.group(1)}"){MAIN}.split("Conversation")[1])
print(view("/compose?mode=forward&msg={one.group(1)}"){MAIN})
v = view("/?" + urlencode({{"q": 'subject:"credit note"'}}))
print(v[v.index("| From |"):][:300])
print(view(re.search(r"\\[(/m/\\d+)\\]", v).group(1)){MAIN}.split("Conversation")[1][:330])
d = view("{drafts}"){MAIN}
print(d[:400])
print(view(re.search(r"\\[(/drafts/\\d+)\\]", d).group(1)){MAIN})""")
    if not (re.search(r"Invoice INV-\d+ dated \w+ \d+, \d{4}\. Bill to: .* \((business|personal) account\)", out)
            and "FORM /drafts\n" in out and "{forward_of=" in out and "{to=}" in out and re.search(r"\{subject=Fwd: ", out)
            and re.search(r"Credit note CN-\d+ dated \w+ \d+, \d{4} against invoice INV-\d+\. Bill to: ", out)
            and re.search(r"Status: draft\n", out) and re.search(r"FORM /drafts/\d+/send \{rev=\d+\} Send now", out)):
        raise RuntimeError("the invoice, credit note, forward form or draft page is not as expected")
    out = yield c.py(
        "Invoice and credit note bodies have the number, the printed date and Bill to (business or personal account). "
        "Forward form posts to, subject and forward_of; a draft's Send now form posts its rev.\n"
        f"Let me read every invoice and credit note email and pick the {month} {year} business ones"
        + (" (not from " + ", ".join(skip) + ")" if skip else "") + ", latest email per invoice number.",
        f"""inv, todo = {{}}, []
for q in ("subject:invoice", 'subject:"credit note"'):
    for mid in re.findall(r"\\{{ids=(\\d+)\\}}", pages("/?" + urlencode({{"q": q}}))):
        m = re.search(r"From: (.*?) < \\S+ > · (\\S+ \\S+)\\nTo: .*\\n(Invoice|Credit note) (\\S+) dated (\\w+ \\d+), (\\d+).*?\\. Bill to: (.*?)\\. ", view("/m/" + mid))
        if not m:
            continue
        name, at, kind, num, day, year, bill = m.groups()
        if name in {skip!r} or not day.startswith("{month} ") or year != "{year}" or "(business account)" not in bill:
            continue
        row = [at, int(mid), name, num, day]
        if kind == "Credit note":
            todo.append(row)
        elif row > inv.get(num, []):
            inv[num] = row
todo = sorted(todo + list(inv.values()), key=lambda r: r[1])
for at, mid, name, num, day in todo:
    print(mid, "|", name, "|", num, "|", day, "| received", at)
json.dump(todo, open("todo.json", "w"))
print(len(todo), "emails to forward")""")
    n = int(re.search(r"(\d+) emails to forward", out).group(1))
    if not n:
        yield c.done("No invoices match. Done.", f"No {month} business invoice or credit note email had to be forwarded.")
        return
    extra = "".join(f', {k}=""' for k in ("cc", "body", "reply_to_id") if warm and k in draft.params)
    mk = (f'replay("{draft.id}", to="{to}", subject=subj, forward_of=mid{extra})' if warm else
          f'post("/drafts", to="{to}", subject=subj, forward_of=mid)')
    sd = (f'replay("{send.id}", {path_param(send)}=int(did), rev=rev)' if warm else 'post("/drafts/%s/send" % did, rev=rev)')
    how = f"with cards {draft.id} and {send.id}" if warm else "with the forward form and the draft's send form"
    out = yield c.py(
        f"Now forward the {pl(n, 'email')} {how} and verify.",
        f"""for at, mid, name, num, day in json.load(open("todo.json")):
    subj = re.search(r"\\{{subject=(.*?)\\}}", view("/compose?mode=forward&msg=%s" % mid)).group(1)
    did = re.search(r"/drafts/(\\d+)", {mk}).group(1)
    rev = re.search(r"/send \\{{rev=(\\d+)\\}}", view("/drafts/" + did)).group(1)
    {sd}
    d = view("/drafts/" + did)
    status, to = re.search(r"Status: (\\w+)", d).group(1), re.search(r"\\nTo: (\\S+)", d).group(1)
    of = re.search(r"Forward of: .* \\[/m/(\\d+)\\]", d).group(1)
    print(mid, num, "| draft", did, "|", status, "to", to, "| forward of", of)
    if status == "draft" or to != "{to}" or of != str(mid):
        raise RuntimeError("draft %s was not sent" % did)""")
    lines = [x for x in out.splitlines() if " | " in x]
    status = {x.split(" | ")[2].split()[0] for x in lines if len(x.split(" | ")) == 4}
    bad = [x for x in lines if f" to {to} | forward of {x.split()[0]}" not in x]
    if bad or len(lines) != n or len({x.split()[0] for x in lines}) != n or len(status) != 1 or "RuntimeError" in out:
        raise RuntimeError(f"forward read-back failed: {bad[:3]} ({len(lines)} of {n})")
    yield c.done(f"All {n} forwarded, status {status.pop()}. Done.",
                 f"Forwarded the {n} {month} business invoice and credit note emails{c.p['vendors']} to {to} "
                 "(latest email per invoice number).")


@expert("mail.v3.retention_cleanup")
def retention_cleanup(c):
    cards = parse_cards((yield c.lookup("move selected emails to trash in bulk")))
    bulk = card_with(cards, "POST", "/bulk", "ids")
    out = yield c.first(card_note(bulk, "acts on the selected emails") + " " + T_HELPER.format(page="inbox"),
                        'print(view("/", tag="body"))')
    today = re.search(r"Today is (\S+)\.", out).group(1)
    help_ = re.search(r"Search help \[(\S+)\]", out).group(1)
    if not re.search(r"FORM /bulk\n\{back=", out) or "{ids=" not in out:
        raise RuntimeError("the inbox does not show the bulk form fields")
    before = ymd(c.p["cut_text"], today).replace("-", "/")
    out = yield c.py("Read search help.", f'print(view("{help_}"){MAIN})')
    if not all(x in out for x in ("has:attachment", "before:", "subject:", "is:starred", "in:trash")):
        raise RuntimeError("search help does not list the operators needed")
    q = f"has:attachment before:{before}"
    out = yield c.py(
        "Let me find the retention rules email and search the emails with attachments received before " + before + ".",
        f"""v = view("/?" + urlencode({{"q": 'subject:"retention rules"'}}))
print(view(re.search(r"\\[(/m/\\d+)\\]", v).group(1)){MAIN})
v = view("/?" + urlencode({{"q": "{q}"}}))
print(v[v.index("| From |"):][:800])
print(v[v.index("\\nPage "):])""")
    flat = " ".join(out.split())
    mb = re.search(r"attachment larger than (\d+) MB", flat)
    need = ("anything you have starred", "anything labeled Legal or Contracts (sublabels of them count too)",
            "attachment whose file name starts with INV-")
    if not mb or not all(x in flat for x in need):
        raise RuntimeError("the retention rules do not read as expected")
    mb = mb.group(1)
    out = yield c.py(
        f"Rules: trash every email with an attachment larger than {mb} MB.\nKeep: starred; labeled Legal or Contracts "
        "(or a sublabel of them); any attachment whose file name starts with INV-.\nLet me look at the attachments of the "
        "first emails of the search and at its starred rows" + ("." if bulk else ", and the bulk form's buttons."),
        f"""v = view("/?" + urlencode({{"q": "{q}"}}))
for mid in re.findall(r"\\{{ids=(\\d+)\\}}", v)[:14]:
    print(mid, [x for x in view("/m/" + mid).splitlines() if "📎" in x])
v = view("/?" + urlencode({{"q": "{q} is:starred"}}))
print(v[v.index("| From |"):][:600])""" + ("" if bulk else "\n" + BUTTONS))
    if not re.search(r"📎 \S+ \( [\d.]+ MB \)", out) or not re.search(r"📎 \S+ \( \d+ KB \)", out):
        raise RuntimeError("no MB and KB attachment lines on the first email pages")
    if not re.search(r"\{ids=\d+\} ★ \|", out) or not re.search(r"\| [^|\n]*\[[^\]\n]+\][^|\n]*\| \S+\n", out):
        raise RuntimeError("no starred or labeled row in the starred search")
    if not bulk and 'name="action" value="trash"' not in out:
        raise RuntimeError("no trash button in the bulk form")
    out = yield c.py(
        "Email page lists each attachment with its size (MB or KB). List rows have ★ after the id for starred and the "
        "labels in [brackets]" + ("" if bulk else "; Delete is button action=trash") + ".\nLet me read every email of the "
        "search and apply the rules.",
        f"""ids, kept = [], 0
for x in pages("/?" + urlencode({{"q": "{q}"}})).splitlines():
    if not x.startswith("{{ids="):
        continue
    mid = re.search(r"ids=(\\d+)", x).group(1)
    files = re.findall(r"📎 (\\S+) \\( ([\\d.]+) (MB|KB) \\)", view("/m/" + mid))
    if not any(u == "MB" and float(s) > {mb} for f, s, u in files):
        continue
    labels = re.findall(r"\\[(.*?)\\]", x.split("[/m/%s]" % mid)[1])
    if x.startswith("{{ids=%s}} ★" % mid) or any(f.startswith("INV-") for f, s, u in files) or any(
            l.split("/")[0] in ("Legal", "Contracts") for l in labels):
        kept += 1
        continue
    ids.append(mid)
    if len(ids) <= 40:
        print(mid, max(float(s) for f, s, u in files if u == "MB"), "MB", x.split()[-1])
json.dump(ids, open("ids.json", "w"))
print(kept, "large ones kept;", len(ids), "emails to trash")""")
    n = int(re.search(r"(\d+) emails to trash", out).group(1))
    if not n:
        yield c.done("No emails match. Done.", f"No email received before {c.p['cut_text']} had to be moved to Trash.")
        return
    act = (f'for i in ids:\n    replay("{bulk.id}", action="trash", ids=int(i))' if bulk else
           'recall("fetch", BASE + "/bulk", "-X", "POST", "-d", urlencode({"action": "trash", "back": "/", "ids": ids}, doseq=True))')
    how = f"with card {bulk.id} (one id per replay)" if bulk else "with the bulk form"
    out = yield c.py(
        f"Now trash the {pl(n, 'email')} {how} and verify.",
        f"""ids = json.load(open("ids.json"))
{act}
left = re.findall(r"\\{{ids=(\\d+)\\}}", pages("/?" + urlencode({{"q": "{q}"}})))
gone = re.findall(r"\\{{ids=(\\d+)\\}}", pages("/?" + urlencode({{"q": "{q} in:trash"}})))
still = [i for i in ids if i in left or i not in gone]
print(len(still), "of", len(ids), "not in Trash |", len([i for i in ids if i in gone]), "in Trash")
if still:
    raise RuntimeError("not trashed: " + " ".join(still[:20]))""")
    if not re.search(rf"^0 of {n} not in Trash \| {n} in Trash", out, re.M):
        raise RuntimeError(f"trash read-back failed: {out[:200]} (want {n} trashed)")
    yield c.done(f"All {n} trashed, {n} in Trash. Done.",
                 f"Moved {n} emails received before {c.p['cut_text']} with an attachment over {mb} MB to Trash; starred, "
                 "Legal/Contracts-labeled and INV- invoice emails were kept.")
