"""mail seed (RecallBench v2 only): one inbox of ~200 emails from brands, look-alike brands, friends and services,
plus the LinkUp one-time-code emails shared with the network site (network.seed.security_mail)."""
from datetime import date, datetime, timedelta
from random import Random
from types import SimpleNamespace

from ..base import CITIES, FIRST, LAST, PASSWORD, WORDS
from ..network.seed import security_mail

SCHEMA = """
CREATE TABLE site_meta(version INTEGER);
CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT, name TEXT, email TEXT);
CREATE TABLE messages(id INTEGER PRIMARY KEY, sender_name TEXT, sender_email TEXT, subject TEXT, body TEXT, received TEXT,
  folder TEXT, label TEXT, is_read INTEGER, snoozed_until TEXT);
"""
TODAY = "2026-12-04"
LABELS = ["alerts", "finance", "promotions", "social", "travel", "updates"]
# brand, domain, look-alike brand, look-alike domain, labels the brand's mail gets
BRANDS = [("Parcelo", "parcelo.com", "Parcela", "parcela.io", ["updates", "promotions"]),
          ("Streamly", "streamly.tv", "Streamlo", "streamlo.net", ["promotions", "updates"]),
          ("Bankly", "bankly.com", "Banklyn", "banklyn.org", ["finance", "alerts"]),
          ("Fooddash", "fooddash.app", "Foodash", "foodash.biz", ["promotions", "updates"]),
          ("Ridewise", "ridewise.co", "Ridewize", "ridewize.com", ["updates", "travel"]),
          ("TripNest", "tripnest.com", "TripNests", "tripnests.net", ["travel", "promotions"]),
          ("Gymbo", "gymbo.fit", "Gymboo", "gymboo.club", ["promotions", "alerts"]),
          ("Readwell", "readwell.io", "Readwel", "readwel.co", ["updates", "promotions"])]
SUBJECTS = {"updates": ["Your order has shipped", "Your receipt", "Account update", "Delivery scheduled for {d}"],
            "promotions": ["{p}% off this weekend only", "New arrivals picked for you", "Your coupon expires soon"],
            "finance": ["Your monthly statement is ready", "Payment received", "Autopay scheduled"],
            "alerts": ["Unusual sign-in attempt", "Low balance alert", "Price drop alert"],
            "travel": ["Trip confirmation", "Check-in is now open", "Your itinerary changed"]}
FRIEND = ["Lunch on Friday?", "Photos from the weekend", "Re: book club pick", "Quick favor", "Happy birthday!",
          "Notes from today's call", "Re: apartment viewing", "Running group schedule"]


def build(seed: int) -> dict:
    r = Random(f"mail:{seed}")
    me = f"{r.choice(FIRST)} {r.choice(LAST)}"
    users = [{"id": 1, "username": "me", "password": PASSWORD, "name": me, "email": f"{me.split()[0].lower()}@mailbox.io"}]
    t_end = datetime(2026, 12, 4, 12, 0)
    msgs = []

    def add(name, email, subject, body, label, when=None, folder="inbox"):
        when = when or str(t_end - timedelta(minutes=r.randint(200, 90 * 24 * 60)))[:16]
        msgs.append({"sender_name": name, "sender_email": email, "subject": subject, "body": body, "received": when,
                     "folder": folder, "label": label, "is_read": int(r.random() < 0.6), "snoozed_until": None})

    absent = set(r.sample(range(len(BRANDS)), 2))  # brands with no mail at all this seed (their look-alikes do mail you)
    for i, (brand, dom, twin, tdom, labels) in enumerate(BRANDS):
        for name, d, n in ((brand, dom, 0 if i in absent else r.randint(4, 14)), (twin, tdom, r.randint(2, 5))):
            for _ in range(n):
                label = r.choice(labels)
                subj = r.choice(SUBJECTS[label]).format(d=f"Dec {r.randint(5, 20)}", p=r.choice([10, 20, 30]))
                add(name, f"{r.choice(['no-reply', 'orders', 'deals', 'hello'])}@{d}", subj,
                    f"{subj}. Thanks for being a {name} customer. Manage your preferences at {d}.", label)
    for _ in range(45):
        f = f"{r.choice(FIRST)} {r.choice(LAST)}"
        s = r.choice(FRIEND)
        add(f, f"{f.split()[0].lower()}.{f.split()[1].lower()}@mailbox.io", s, f"{s} Let me know what you think. - {f.split()[0]}",
            r.choice(["social", "social", ""]), folder="archive" if r.random() < 0.3 else "inbox")
    for _ in range(25):  # newsletters and service mail
        label = r.choice(LABELS)
        add("The Weekly Byte", "news@weeklybyte.news", f"Issue #{r.randint(100, 400)}: what's new", "This week's links and notes.",
            label, folder=r.choice(["inbox", "inbox", "archive", "trash"]))
    for e in security_mail(seed)["emails"]:
        add(e["sender_name"], e["sender_email"], e["subject"], e["body"], "", when=e["received"])
    for m in r.sample([m for m in msgs if m["folder"] == "inbox" and m["sender_email"].endswith("weeklybyte.news")], 3):
        m["snoozed_until"] = "2026-12-09"
    for m in msgs:  # labels only on mail that is visibly in the inbox, so "all <label> emails" is unambiguous
        if m["folder"] != "inbox" or m["snoozed_until"]:
            m["label"] = ""
    msgs.sort(key=lambda m: m["received"])
    for i, m in enumerate(msgs):
        m["id"] = i + 1
    return {"site_meta": [{"version": 2}], "users": users, "messages": msgs}



# ================================================================================================ v3 (hard pool)
# v3 only (server.site_data(..., version=3)): the v2 mailbox plus Gmail features the hard candidates need: threads
# (thread_id, To/Cc), user labels (nested "A/B"), attachments, filters, drafts / scheduled sends, contacts and contact
# groups, mailing lists with unsubscribe, phishing reports and blocked senders, and settings (vacation responder).
# The v2 rows keep their values; v3 adds columns (NULL-free: set below) and rows. See ops/audit/tasks/v3-mail.md.
SCHEMA_V3 = """
ALTER TABLE messages ADD COLUMN thread_id INTEGER;
ALTER TABLE messages ADD COLUMN to_addr TEXT;
ALTER TABLE messages ADD COLUMN cc TEXT;
ALTER TABLE messages ADD COLUMN starred INTEGER DEFAULT 0;
ALTER TABLE messages ADD COLUMN list_id INTEGER;
ALTER TABLE messages ADD COLUMN reported TEXT;
CREATE TABLE ulabels(id INTEGER PRIMARY KEY, name TEXT UNIQUE);
CREATE TABLE msg_labels(message_id INTEGER, label_id INTEGER, PRIMARY KEY(message_id, label_id));
CREATE TABLE attachments(id INTEGER PRIMARY KEY, message_id INTEGER, filename TEXT, size_kb INTEGER);
CREATE TABLE filters(id INTEGER PRIMARY KEY, from_q TEXT, to_q TEXT, subject_q TEXT, has_words TEXT, label_id INTEGER,
  skip_inbox INTEGER, mark_read INTEGER, star INTEGER, matched TEXT, version INTEGER);
CREATE TABLE drafts(id INTEGER PRIMARY KEY, to_addr TEXT, cc TEXT, subject TEXT, body TEXT, reply_to_id INTEGER,
  forward_of INTEGER, status TEXT, send_at TEXT, rev INTEGER);
CREATE TABLE contacts(id INTEGER PRIMARY KEY, name TEXT, email TEXT, company TEXT, birthday TEXT, tz TEXT);
CREATE TABLE cgroups(id INTEGER PRIMARY KEY, name TEXT UNIQUE);
CREATE TABLE cgroup_members(group_id INTEGER, contact_id INTEGER, PRIMARY KEY(group_id, contact_id));
CREATE TABLE lists(id INTEGER PRIMARY KEY, name TEXT, sender_email TEXT, status TEXT, token TEXT, unsubscribed TEXT);
CREATE TABLE blocked(id INTEGER PRIMARY KEY, email TEXT UNIQUE);
CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT);
"""
NOW = "2026-12-04 12:00"
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]
COMPANIES = ["kestrel", "harbor", "juniper", "summit", "lantern", "cedar", "falcon", "meadow"]
PROJECT_TOPICS = ["timeline", "budget review", "vendor shortlist", "design review notes", "staffing for Q1",
                  "launch checklist", "customer feedback round-up", "security review", "demo prep", "risk register"]
QUESTIONS = ["Can you confirm the numbers by Friday?", "Could you sign off on this version?",
             "Do you have time to review the draft this week?", "Can you send me the latest figures?",
             "Would Tuesday work for a follow-up call?", "Can you check the open items on your side?"]
FYI = ["Sharing the notes from today, nothing needed from you.", "FYI, the deck is updated in the shared folder.",
       "Looping in the wider group for visibility.", "Quick update: we are on track."]
MY_LINES = ["Thanks, I'll take a look.", "Sounds good to me.", "Done, see the updated version.",
            "Works for me, thanks!"]
FRIEND_TOPICS = ["Dinner next week?", "Moving day help", "Ski trip planning", "Concert tickets", "Your plant cuttings",
                 "Board game night", "Recipe you asked for", "Weekend hike"]
# canonical label, its duplicates (typos, singular/plural), a look-alike that is not one, and a sublabel
LABEL_FAMILIES = [("Receipts", ["Reciepts", "Receipt", "Recipts"], "Recipes", "Receipts/2025"),
                  ("Travel", ["Travle", "Trave", "Travels"], "Travel Insurance", "Travel/Japan"),
                  ("Clients", ["Cleints", "Client", "Clents"], "Clinics", "Clients/Archive"),
                  ("Taxes", ["Taxs", "Tax", "Taxe"], "Texas Trip", "Taxes/2025")]
FILTER_LABELS = {"Parcelo": "Deliveries", "Streamly": "Streaming", "Bankly": "Banking", "Fooddash": "Food orders",
                 "Ridewise": "Rides", "TripNest": "Bookings", "Gymbo": "Fitness", "Readwell": "Books"}
NEWSLETTERS = ["Pixel Digest", "Garden Notes", "Indie Founder", "Market Minute", "Trail Mix Weekly", "Cooking Corner",
               "Design Sprint", "Data Points", "City Events", "Podcast Picks", "Remote Work Roundup", "Frontend Focus",
               "Book Nook", "Fit Friday", "Travel Deals Daily", "Chess Corner"]
FILE_KINDS = [("photos-{w}.zip", 8000, 60000), ("{w}-walkthrough.mov", 15000, 90000), ("{w}-deck.pptx", 2000, 30000),
              ("{w}-report.pdf", 200, 16000), ("scan-{n}.pdf", 300, 14000), ("backup-{w}.iso", 40000, 200000),
              ("notes-{w}.txt", 2, 40), ("{w}-plan.xlsx", 50, 12000)]
VENDORS = [("Officely", "billing@officely.com"), ("CloudCart", "invoices@cloudcart.io"), ("PrintHub", "billing@printhub.co"),
           ("Deskpro Supply", "ar@deskprosupply.com"), ("Brewly Coffee", "orders@brewly.coffee"),
           ("SoftSeat", "billing@softseat.io")]
BILLERS = [("Voltix Energy", "billing@voltix.energy"), ("AquaCity Water", "bills@aquacity.org"),
           ("Fibernet", "billing@fibernet.net"), ("Mobi Mobile", "billing@mobimobile.com"),
           ("HomeShield Insurance", "billing@homeshield.com"), ("Civic Parking", "notices@civicparking.org")]
EVENTS = ["Team offsite", "Holiday dinner", "Hackathon weekend", "Book club social"]
RSVP_YES = ["Count me in!", "I'll be there.", "Yes, see you there.", "Wouldn't miss it, yes!", "Happy to join."]
RSVP_NO = ["Sorry, can't make it.", "I'm away that week, so no.", "Unfortunately I have to pass this time."]
RSVP_MAYBE = ["Maybe, I'll confirm next week.", "Not sure yet, will let you know."]
CONTACT_GROUPS = ["Family", "Close friends", "Running club", "Neighbours"]
HOME_TZS = ["Europe/Berlin", "America/New_York", "Europe/London"]
CONTACT_TZS = ["America/Los_Angeles", "America/New_York", "Europe/London", "Asia/Tokyo", "Asia/Kolkata",
               "Australia/Sydney", "Pacific/Auckland", "America/Sao_Paulo", "Asia/Singapore"]
PHISH_SUBJECTS = ["Action required: verify your account", "Your {b} account has been locked",
                  "Payment failed: update your card", "Unusual sign-in attempt on your {b} account"]


def _fmt_day(d) -> str:
    return f"{MONTH_NAMES[d.month - 1]} {d.day}, {d.year}"


def extend_v3(seed: int, d: dict) -> dict:
    r = Random(f"mail3:{seed}")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 3}]
    me = d["users"][0]
    my, my_name = me["email"], me["name"]
    msgs = d["messages"]
    for m in msgs:
        m.update(thread_id=m["id"], to_addr=my, cc="", starred=0, list_id=None, reported=None)
    now = datetime(2026, 12, 4, 12, 0)
    nid = [max(m["id"] for m in msgs)]
    labels, msg_labels, atts, drafts = [], set(), [], []

    def lab(name):
        for x in labels:
            if x["name"] == name:
                return x["id"]
        labels.append({"id": len(labels) + 1, "name": name})
        return len(labels)

    def tag(m, name):
        msg_labels.add((m["id"], lab(name)))

    def when(lo, hi):  # a time lo..hi days ago
        return str(now - timedelta(minutes=r.randint(int(lo * 1440), int(hi * 1440))))[:16]

    def add(name, email, subject, body, at, folder="inbox", thread=None, to=None, cc="", read=None, starred=0, cat="",
            list_id=None):
        nid[0] += 1
        m = {"id": nid[0], "sender_name": name, "sender_email": email, "subject": subject, "body": body, "received": at,
             "folder": folder, "label": cat, "is_read": int(r.random() < 0.6) if read is None else read,
             "snoozed_until": None, "thread_id": thread or nid[0], "to_addr": my if to is None else to, "cc": cc,
             "starred": starred, "list_id": list_id, "reported": None}
        msgs.append(m)
        return m

    def attach(m, filename, kb):
        atts.append({"id": len(atts) + 1, "message_id": m["id"], "filename": filename, "size_kb": kb})

    present = sorted({b for b, bd, *_ in BRANDS if any(m["sender_email"].endswith("@" + bd) for m in msgs)})
    with_twin = [x for x in BRANDS if x[0] in present and any(m["sender_email"].endswith("@" + x[3]) for m in msgs)]
    broken = r.sample(with_twin, min(3, len(with_twin)))  # brands whose filter is too broad (catches the look-alike)
    taken = {my_name}

    def person():
        while True:
            n = f"{r.choice(FIRST)} {r.choice(LAST)}"
            if n not in taken:
                taken.add(n)
                return n
    co = r.choice(COMPANIES)
    dom, company = f"{co}labs.com", f"{co.capitalize()} Labs"
    colleagues = [(n, f"{n.split()[0].lower()}.{n.split()[1].lower()}@{dom}") for n in (person() for _ in range(16))]
    friends = [(n, f"{n.split()[0].lower()}.{n.split()[1].lower()}@mailbox.io") for n in (person() for _ in range(24))]
    outsiders = [(n, f"{n.split()[0].lower()}{r.randint(1, 99)}@{r.choice(['inbox.me', 'post.net', 'mailbox.io'])}")
                 for n in (person() for _ in range(14))]
    it_person = colleagues[0]

    # -- contacts: most colleagues and friends, a few outsiders; birthdays on ~70%
    contacts = []
    for n, e in colleagues[1:13] + friends[:20] + outsiders[:4]:
        bd = None
        if r.random() < 0.7:
            bd = f"{r.randint(1965, 2001)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
        contacts.append({"id": len(contacts) + 1, "name": n, "email": e,
                         "company": company if e.endswith(dom) else "", "birthday": bd})
    # birthdays near today for the birthday template: force ~14 contacts into Nov 28 - Jan 31
    near = r.sample(contacts, 16)
    for c in near:
        day = date(2026, 11, 28) + timedelta(days=r.randint(0, 64))
        c["birthday"] = f"{r.randint(1965, 2001)}-{day.month:02d}-{day.day:02d}"
    groups = [{"id": i + 1, "name": g} for i, g in enumerate(CONTACT_GROUPS)]
    members = set()
    for g in groups:
        for c in r.sample(contacts, r.randint(7, 12)):
            members.add((g["id"], c["id"]))

    # -- project threads (labels "Project X"): reply-all and unanswered-mail candidates
    projects = [f"Project {w.capitalize()}" for w in r.sample(WORDS, 3)]
    for p in projects:
        for topic in r.sample(PROJECT_TOPICS, r.randint(6, 9)):
            people = r.sample(colleagues[1:], r.randint(2, 4))
            kind = r.choices(["to_me", "cc_me", "mine"], [45, 25, 30])[0]
            n_msgs = r.randint(2, 4)
            t0 = now - timedelta(days=r.uniform(3, 24))
            thread, prev = None, None
            for k in range(n_msgs):
                last = k == n_msgs - 1
                at = str(t0 + timedelta(hours=k * r.uniform(2, 20)))[:16]
                subj = f"{p}: {topic}" if k == 0 else f"Re: {p}: {topic}"
                mine = (last and kind == "mine") or (not last and k % 2 == 1 and r.random() < 0.5)
                if mine:
                    to = ", ".join(e for _, e in people[:2])
                    cc = ", ".join(e for _, e in people[2:])
                    m = add(my_name, my, subj, r.choice(MY_LINES), at, "sent", thread, to=to, cc=cc, read=1)
                else:
                    n, e = people[k % len(people)] if not last else r.choice(people)
                    others = [x for _, x in people if x != e]
                    if last and kind == "cc_me":
                        to, cc = ", ".join(others[:1] or [e]), ", ".join(others[1:] + [my])
                    else:
                        to = ", ".join([my] + others[:1])
                        cc = ", ".join(others[1:])
                    body = r.choice(QUESTIONS) if last and kind == "to_me" else r.choice(FYI)
                    m = add(n, e, subj, f"Hi all, {body} - {n.split()[0]}", at, "inbox" if r.random() < 0.8 else "archive",
                            thread, to=to, cc=cc)
                thread = thread or m["id"]
                tag(m, p)
                prev = m

    # -- friend threads with and without my reply
    for topic in FRIEND_TOPICS + r.sample(FRIEND_TOPICS, 4):
        n, e = r.choice(friends)
        t0 = now - timedelta(days=r.uniform(0.5, 20))
        m = add(n, e, topic, f"{topic}? Let me know. - {n.split()[0]}", str(t0)[:16])
        if r.random() < 0.5:
            add(my_name, my, f"Re: {topic}", r.choice(MY_LINES), str(t0 + timedelta(hours=r.uniform(1, 30)))[:16], "sent",
                m["id"], to=e, read=1)
            if r.random() < 0.4:
                add(n, e, f"Re: {topic}", f"Great, thanks! - {n.split()[0]}",
                    str(t0 + timedelta(hours=r.uniform(31, 60)))[:16], thread=m["id"])

    # -- attachments (retention memo): ~130 emails with files, 5-200 days old
    for i in range(130):
        n, e = r.choice(colleagues[1:] + friends + outsiders)
        files = []
        for _ in range(r.choice([1, 1, 1, 2, 2, 3])):
            fn, lo, hi = r.choice(FILE_KINDS)
            kb = r.randint(lo, hi)
            if 9500 <= kb <= 11000:
                kb = r.choice([kb - 2000, kb + 2000])
            files.append((fn.format(w=r.choice(WORDS), n=r.randint(100, 999)), kb))
        if r.random() < 0.08:
            files.append((f"INV-{r.randint(1000, 9999)}.pdf", r.randint(10500, 18000)))
        subj = r.choice(["Files from {w}", "{W} materials", "Here are the files", "Scans", "{W} photos", "Backup copy"])
        w = r.choice(WORDS)
        m = add(n, e, subj.format(w=w, W=w.capitalize()), "Attached, as promised.", when(5, 200),
                r.choices(["inbox", "archive", "trash"], [45, 45, 10])[0], starred=int(r.random() < 0.12))
        for fn, kb in files:
            attach(m, fn, kb)
        x = r.random()
        if m["folder"] != "trash" and x < 0.14:
            tag(m, r.choice(["Legal", "Legal/Contracts", "Contracts"]))
        elif m["folder"] != "trash" and x < 0.25:
            tag(m, r.choice(["Photos", "Work", "Legally Blonde Fan Club"]))
    add(*it_person, "Mailbox storage: retention rules", (
        "Hi all, our mailboxes are close to the storage limit. Please move to Trash every email that carries an "
        "attachment larger than 10 MB. Keep these even if they are large: anything you have starred; anything labeled "
        "Legal or Contracts (sublabels of them count too); and invoices, meaning any email with an attachment whose file "
        "name starts with INV-. Emails already in Trash can stay there. Thanks! - IT Service Desk"),
        when(2, 3), to=f"everyone@{dom}", read=1)

    # -- vendor invoices + expense policy
    finance = colleagues[1]
    inv_no = r.sample(range(1000, 9999), 60)
    for vname, vmail in VENDORS:
        for _ in range(r.randint(3, 5)):
            num = f"INV-{inv_no.pop()}"
            day = date(2026, 9, 1) + timedelta(days=r.randint(0, 88))
            business = r.random() < 0.65
            bill_to = f"{company} (business account)" if business else f"{my_name} (personal account)"
            sent = datetime(day.year, day.month, day.day, 9) + timedelta(days=r.choice([0, 0, 1, 2, 3]), minutes=r.randint(0, 600))
            amount = r.randint(20, 900) + r.choice([0, 0.5, 0.99, 0.25])
            body = f"Invoice {num} dated {_fmt_day(day)}. Bill to: {bill_to}. Amount: ${amount:.2f}."
            m = add(vname, vmail, f"Invoice {num} from {vname}", body, str(sent)[:16], r.choice(["inbox", "archive"]), cat="finance")
            attach(m, f"{num}.pdf", r.randint(80, 900))
            if r.random() < 0.3:  # re-sent later (the same invoice)
                m2 = add(vname, vmail, f"Reminder: invoice {num} is due", body, str(sent + timedelta(days=r.randint(5, 20)))[:16],
                         "inbox", cat="finance")
                attach(m2, f"{num}.pdf", r.randint(80, 900))
            if r.random() < 0.2:  # a credit note against it
                cday = min(day + timedelta(days=r.randint(3, 25)), date(2026, 12, 3))  # never after today
                cn = f"CN-{num[4:]}"
                cm = add(vname, vmail, f"Credit note {cn} from {vname}",
                         f"Credit note {cn} dated {_fmt_day(cday)} against invoice {num}. Bill to: {bill_to}. "
                         f"Credit: ${r.randint(5, 60):.2f}.", f"{cday} 10:{r.randint(10, 59)}", "inbox", cat="finance")
                attach(cm, f"{cn}.pdf", r.randint(50, 300))
    add(*finance, "Expense policy: vendor invoices", (
        f"Hi team, a reminder of how vendor invoices reach accounting. Forward each business invoice email to "
        f"accounts@{dom}. If a vendor sent the same invoice more than once (a reminder), forward only the most recent "
        f"email for that invoice number. Credit notes against business invoices are forwarded too. Invoices billed to "
        f"you personally are not ours: do not forward them. Invoices and credit notes belong to the month of the date "
        f"printed on them, not the day the email arrived. Thanks, {finance[0].split()[0]} (Finance)"),
        when(1, 2), to=f"everyone@{dom}", read=1)

    # -- label families (duplicates / typos to merge)
    pool = [m for m in msgs if m["folder"] in ("inbox", "archive") and not m["list_id"]]
    for canon, variants, trap, sub in LABEL_FAMILIES:
        for name, lo, hi in [(canon, 5, 12)] + [(v, 6, 14) for v in r.sample(variants, 2)] + [(trap, 3, 6), (sub, 3, 7)]:
            for m in r.sample(pool, r.randint(lo, hi)):
                tag(m, name)
                if name in variants and r.random() < 0.25:
                    tag(m, canon)

    # -- scheduled sends, drafts, sent history
    for _ in range(r.randint(18, 24)):
        k = r.randint(1, 2)
        to = [e for _, e in r.sample(colleagues[1:] + friends[:10], k)]
        day = date(2026, 12, 5) + timedelta(days=r.randint(0, 7))
        hm = f"{r.randint(7, 19):02d}:{r.choice(['00', '15', '30', '45'])}"
        drafts.append({"to_addr": ", ".join(sorted(to)), "cc": "", "subject": r.choice(
            ["Following up", "Weekly update", "Reminder: {w} notes", "Quick question about {w}", "Agenda for {w} sync",
             "Thanks again", "Re: {w}"]).format(w=r.choice(WORDS)), "body": "Hi, just following up on this. Best,",
            "reply_to_id": None, "forward_of": None, "status": "scheduled", "send_at": f"{day} {hm}", "rev": r.randint(1, 3)})
    for _ in range(4):
        drafts.append({"to_addr": r.choice(friends)[1], "cc": "", "subject": "Unfinished note", "body": "Hi,",
                       "reply_to_id": None, "forward_of": None, "status": "draft", "send_at": None, "rev": 1})

    # -- newsletters (mailing lists): v2's Weekly Byte plus ~14 more
    lists = [{"id": 1, "name": "The Weekly Byte", "sender_email": "news@weeklybyte.news", "status": "subscribed",
              "token": f"{r.getrandbits(48):012x}", "unsubscribed": None}]
    for m in msgs:
        if m["sender_email"] == "news@weeklybyte.news":
            m["list_id"] = 1
    for name in r.sample(NEWSLETTERS, 14):
        slug = name.lower().replace(" ", "")
        lists.append({"id": len(lists) + 1, "name": name, "sender_email": f"{r.choice(['news', 'hello', 'digest'])}@{slug}.news",
                      "status": "subscribed", "token": f"{r.getrandbits(48):012x}", "unsubscribed": None})
    engagement = [0.0, 0.0, 0.0, 0.1, 0.1] + [r.choice([0.3, 0.5, 0.8]) for _ in lists[6:]]
    r.shuffle(engagement)
    for li, engage in zip(lists[1:], engagement):
        stop = None
        if r.random() < 0.15:
            stop = now - timedelta(days=r.randint(70, 110))
            li["status"], li["unsubscribed"] = "unsubscribed", str(stop)[:10]
        n_iss = r.randint(8, 22)
        for k in range(n_iss):
            at = now - timedelta(days=120 * (k + r.random()) / n_iss)
            if stop and at > stop:
                continue
            m = add(li["name"], li["sender_email"], f"{li['name']} #{100 + n_iss - k}: {r.choice(WORDS)} and {r.choice(WORDS)}",
                    f"This issue: {r.choice(WORDS)}, {r.choice(WORDS)} and more. Read online at https://{li['sender_email'].split('@')[1]}/issues. "
                    "Unsubscribe any time.", str(at)[:16], r.choices(["inbox", "archive"], [80, 20])[0],
                    read=int(r.random() < engage), starred=int(r.random() < 0.03), cat="updates", list_id=li["id"])
            if r.random() < 0.06:
                tag(m, r.choice(["Reading list", "Ideas"]))
            if r.random() < 0.05:
                drafts.append({"to_addr": r.choice(friends)[1], "cc": "", "subject": f"Fwd: {m['subject']}",
                               "body": "Thought you'd like this one.", "reply_to_id": None, "forward_of": m["id"],
                               "status": "sent", "send_at": str(datetime.fromisoformat(m["received"]) + timedelta(hours=3))[:16],
                               "rev": 1})

    # -- phishing and legit sign-in mail, plus the security memo
    for b, bd, twin, tdom, _ in BRANDS:
        for _ in range(r.randint(1, 3)):
            link = r.choice([f"https://{bd}/account", f"https://accounts.{bd}/signin", f"https://help.{bd}/security"])
            add(b, f"no-reply@{bd}", r.choice([f"Please confirm your {b} sign-in", f"Review your {b} security settings"]),
                f"To keep your account safe, sign in and review your settings: {link}", when(1, 80), cat="alerts")
        if r.random() < 0.5:
            add(twin, f"hello@{tdom}", f"Sign in to see your {twin} rewards", f"Sign in at https://{tdom}/rewards to claim them.",
                when(1, 80), cat="promotions")
    for _ in range(r.randint(12, 16)):  # (not the broken-filter brands: their filter would have caught these too)
        b, bd, *_ = r.choice([x for x in BRANDS if x not in broken])
        stem = bd.split(".")[0]
        kind = r.choices(["lookalike", "support", "spoof"], [45, 30, 25])[0]
        sender = {"lookalike": f"security@secure-{bd}", "support": f"help@{stem}-support.net", "spoof": f"no-reply@{bd}"}[kind]
        link = r.choice([f"https://{stem}.account-verify.co/login", f"https://{stem}-login.com/verify",
                         f"https://secure-{bd}.signin-check.net/"])
        m = add(b, sender, r.choice(PHISH_SUBJECTS).format(b=b), f"We noticed a problem with your account. Sign in to "
                f"verify your details within 24 hours or it will be suspended: {link}", when(0.5, 70),
                r.choices(["inbox", "archive", "spam"], [70, 20, 10])[0], cat="alerts")
        if m["folder"] == "spam":
            m["reported"] = "phishing"
    sec = colleagues[2]
    add(*sec, "How to spot and report phishing", (
        "Hi all, a quick guide. Treat an email as phishing when it asks you to sign in, verify your account or update "
        "payment details, and its link goes to a domain other than the sender's own domain (a subdomain of the sender's "
        "domain, like help.example.com for example.com, is fine). Use Report phishing on each one. Then block the sender, "
        "except when the email claims to come from a company's real address (a spoofed sender): blocking that address "
        "would also block the company's genuine mail, so only report those. Mail you already reported can stay in Spam. "
        f"Thanks, {sec[0].split()[0]} (Security)"), when(4, 5), to=f"everyone@{dom}", read=1)

    # -- RSVP threads
    for ev in r.sample(EVENTS, 3):
        org_n, org_e = r.choice(colleagues[1:] + friends[:8])
        day = date(2026, 12, 12) + timedelta(days=r.randint(0, 20))
        t0 = now - timedelta(days=r.uniform(8, 14))
        head = add(org_n, org_e, f"RSVP: {ev} on {_fmt_day(day)}", f"Hi everyone, please reply to this thread to let me "
                   f"know if you can come to the {ev.lower()} on {_fmt_day(day)}. - {org_n.split()[0]}", str(t0)[:16],
                   to=", ".join([my] + [e for _, e in r.sample(colleagues, 4)]))
        repliers = r.sample([x for x in colleagues[1:] + friends + outsiders if x[0] != org_n], r.randint(13, 20))
        at = t0
        replies = []
        for n, e in repliers:
            at += timedelta(hours=r.uniform(1, 10))
            ans = r.choices(["yes", "no", "maybe"], [55, 30, 15])[0]
            replies.append((n, e, ans, at))
        for n, e, ans, _ in r.sample(replies, r.randint(2, 4)):  # changed their mind later
            at += timedelta(hours=r.uniform(1, 10))
            new = {"yes": "no", "no": "yes", "maybe": r.choice(["yes", "no"])}[ans]
            replies.append((n, e, new + "!", at))
        for n, e, ans, t in replies:
            if ans.endswith("!"):
                body = ("Update: plans changed, I can come after all!" if ans == "yes!" else
                        "Update: something came up, I can't come after all. Sorry!")
            else:
                body = r.choice({"yes": RSVP_YES, "no": RSVP_NO, "maybe": RSVP_MAYBE}[ans])
            add(n, e, f"Re: {head['subject']}", f"{body} - {n.split()[0]}", str(t)[:16], thread=head["id"], to=org_e)
        add(my_name, my, f"Re: {head['subject']}", "Looking forward to it!", str(t0 + timedelta(hours=2))[:16], "sent",
            head["id"], to=org_e, read=1)

    # -- TripNest itineraries (vacation responder)
    for city in r.sample(CITIES, 3):
        ref = f"TN-{r.randint(10000, 99999)}"
        out = date(2026, 12, 8) + timedelta(days=r.randint(0, 40))
        back = out + timedelta(days=r.randint(3, 9))
        sent = now - timedelta(days=r.uniform(10, 40))

        def itin(o, b):
            ci = o + timedelta(days=r.choice([0, 1]))
            return (f"Booking {ref}. Outbound flight to {city}: {_fmt_day(o)}, departs {r.randint(6, 21):02d}:{r.choice(['05', '25', '40'])}. "
                    f"Hotel check-in: {_fmt_day(ci)}. Hotel check-out: {_fmt_day(b)}. Return flight: {_fmt_day(b)}.")
        add("TripNest", "trips@tripnest.com", f"Trip confirmation: {city} ({ref})", itin(out, back), str(sent)[:16], cat="travel")
        if r.random() < 0.6:
            out2 = out + timedelta(days=r.choice([-2, -1, 1, 2, 3]))
            back2 = back + timedelta(days=r.choice([0, 1, 2, -1]))
            if back2 <= out2:
                back2 = out2 + timedelta(days=2)
            add("TripNest", "trips@tripnest.com", f"Your itinerary changed: {city} ({ref})", itin(out2, back2),
                str(sent + timedelta(days=r.uniform(1, 8)))[:16], cat="travel")
    add("TripNests", "deals@tripnests.net", "Trip confirmation template: your next getaway", "Book by Friday and save.",
        when(2, 20), cat="promotions")

    # -- Ridewise receipts and refunds (Oct-Nov), Ridewize look-alike receipts
    rides = []
    for _ in range(r.randint(32, 44)):
        t = datetime(2026, 10, 1) + timedelta(minutes=r.randint(0, 61 * 1440 - 1))
        if r.random() < 0.08:  # late on a month's last day: the receipt arrives the next day
            last = (date(t.year, t.month + 1, 1) if t.month < 12 else date(t.year + 1, 1, 1)) - timedelta(days=1)
            t = datetime(last.year, last.month, last.day, 23, r.randint(10, 50))
        fare, tip = r.randint(700, 4500) / 100, r.choice([0, 0, 1, 2, 3.5, 5])
        prof = r.choice(["Business", "Personal"])
        trip = f"RW-{r.randint(10000, 99999)}"
        rides.append((trip, t, round(fare + tip, 2)))
        add("Ridewise", "receipts@ridewise.co", f"Your {t.strftime('%A')} ride with Ridewise",
            f"Trip {trip} on {_fmt_day(t)} at {t:%H:%M}. Profile: {prof}. Fare ${fare:.2f}, tip ${tip:.2f}. "
            f"Total charged: ${fare + tip:.2f}.", str(t + timedelta(minutes=r.randint(25, 90)))[:16], r.choice(["inbox", "archive"]),
            cat="travel")
    for trip, t, total in r.sample(rides, r.randint(4, 7)):
        amt = total if r.random() < 0.5 else round(r.randint(200, int(total * 60)) / 100, 2)
        add("Ridewise", "support@ridewise.co", f"Refund for trip {trip}",
            f"We've refunded ${amt:.2f} to your card for trip {trip} on {_fmt_day(t)}.",
            str(t + timedelta(days=r.randint(1, 9)))[:16], cat="travel")
    for _ in range(r.randint(5, 8)):
        t = datetime(2026, 10, 1) + timedelta(minutes=r.randint(0, 61 * 1440 - 1))
        fare = r.randint(700, 4500) / 100
        add("Ridewize", "receipts@ridewize.com", f"Your {t.strftime('%A')} ride with Ridewize",
            f"Trip RZ-{r.randint(10000, 99999)} on {_fmt_day(t)} at {t:%H:%M}. Profile: {r.choice(['Business', 'Personal'])}. "
            f"Fare ${fare:.2f}, tip $0.00. Total charged: ${fare:.2f}.", str(t + timedelta(minutes=40))[:16], cat="travel")

    # -- bills and payment confirmations
    for bname, bmail in BILLERS:
        for _ in range(r.randint(1, 3)):
            num = f"B-{r.randint(100000, 999999)}"
            due = date(2026, 12, 4) + timedelta(days=r.randint(-1, 35))
            got = now - timedelta(days=r.uniform(2, 25))
            amt = r.randint(1500, 30000) / 100
            m = add(bname, bmail, r.choice([f"Your {bname} bill is ready", f"New statement from {bname}"]),
                    f"Bill {num}. Amount due: ${amt:.2f}. Due date: {_fmt_day(due)}.", str(got)[:16], cat="finance",
                    read=int(r.random() < 0.5))
            if r.random() < 0.3:
                add(bname, bmail, f"Payment received for bill {num}", f"Thanks! We received ${amt:.2f} for bill {num}.",
                    str(got + timedelta(days=r.uniform(0.2, 1.8)))[:16], r.choice(["inbox", "archive"]), cat="finance")
            elif r.random() < 0.15:
                m["folder"] = "archive"

    # -- filters: a few too-broad ones (brand stem catches the look-alike), plus correct ones
    filters = []
    def matches(f, m):
        hay_from = f"{m['sender_name']} <{m['sender_email']}>".lower()
        return (not f["from_q"] or f["from_q"].lower() in hay_from) and \
            (not f["subject_q"] or f["subject_q"].lower() in m["subject"].lower())
    for b, bd, twin, tdom, _ in broken:
        stem = next(b[:i] for i in range(len(b), 0, -1) if twin.lower().startswith(b[:i].lower())).lower()
        for _ in range(r.randint(2, 4)):  # more of the look-alike's mail, so there is something to undo
            subj = r.choice(SUBJECTS["promotions"]).format(p=r.choice([10, 20, 30]), d="Dec 9")
            add(twin, f"deals@{tdom}", subj, f"{subj}. Thanks for being a {twin} customer.", when(1, 60), cat="promotions")
        filters.append({"from_q": stem, "to_q": "", "subject_q": "", "has_words": "", "label_id": lab(FILTER_LABELS[b]),
                        "skip_inbox": 1, "mark_read": 0, "star": 0, "version": r.randint(1, 3)})
    filters.append({"from_q": "@weeklybyte.news", "to_q": "", "subject_q": "", "has_words": "", "label_id": lab("Newsletters"),
                    "skip_inbox": 0, "mark_read": 0, "star": 0, "version": 1})
    for i, f in enumerate(filters):
        f["id"] = i + 1
        hit = [m for m in msgs if matches(f, m)]
        f["matched"] = ",".join(str(m["id"]) for m in sorted(hit, key=lambda m: m["id"]))
        for m in hit:
            if m["folder"] in ("inbox", "archive"):
                tag(m, next(x["name"] for x in labels if x["id"] == f["label_id"]))
                if f["skip_inbox"] and m["folder"] == "inbox":
                    m["folder"] = "archive"
    settings = [{"key": k, "value": v} for k, v in [
        ("vacation_enabled", "0"), ("vacation_start", ""), ("vacation_end", ""), ("vacation_subject", ""),
        ("vacation_body", ""), ("vacation_contacts_only", "0"), ("signature", f"{my_name}"), ("company_domain", dom)]]
    # -- time zones (own RNG so the draws above stay as they were): the account's zone in Settings, each contact's
    # zone on the contact page (most share mine); a few birthday emails I already scheduled
    rt = Random(f"mail3tz:{seed}")
    home = rt.choice(HOME_TZS)
    settings.append({"key": "timezone", "value": home})
    for c in contacts:
        c["tz"] = home if rt.random() < 0.45 else rt.choice([z for z in CONTACT_TZS if z != home])
    soon = [c for c in contacts if c["birthday"] and (date(2026, 12, 5) <= date(2026, int(c["birthday"][5:7]),
            int(c["birthday"][8:10])) <= date(2026, 12, 31) or int(c["birthday"][5:7]) == 1)]
    for c in rt.sample(soon, min(3, len(soon))):
        mo, dd = int(c["birthday"][5:7]), int(c["birthday"][8:10])
        y = 2027 if mo == 1 else 2026
        drafts.append({"to_addr": c["email"], "cc": "", "subject": f"Happy birthday, {c['name'].split()[0]}!",
                       "body": rt.choice(["Happy birthday!! Have a great one.", "Many happy returns, enjoy your day!"]),
                       "reply_to_id": None, "forward_of": None, "status": "scheduled",
                       "send_at": f"{y}-{mo:02d}-{dd:02d} {rt.choice(['08:00', '09:00', '10:30'])}", "rev": 2})
    _scale_v3(seed, SimpleNamespace(
        add=add, tag=tag, attach=attach, msgs=msgs, labels=labels, filters=filters, matches=matches, drafts=drafts,
        contacts=contacts, groups=groups, members=members, lists=lists, taken=taken, now=now, my=my, my_name=my_name,
        dom=dom, company=company, colleagues=colleagues, friends=friends, outsiders=outsiders, projects=projects,
        broken=broken, home=home))
    for i, x in enumerate(drafts):
        x["id"] = i + 1
    msgs.sort(key=lambda m: m["id"])
    d.update(ulabels=labels, msg_labels=[{"message_id": a, "label_id": b} for a, b in sorted(msg_labels)],
             attachments=atts, filters=filters, drafts=drafts, contacts=contacts, cgroups=groups,
             cgroup_members=[{"group_id": a, "contact_id": b} for a, b in sorted(members)], lists=lists, blocked=[],
             settings=settings)
    return d



# ================================================================================================ v3 scale-up (Dec 6)
# ~3x the items of the pool templates (ops/audit/tasks/v3-scale-mail.md): more project conversations, direct mail,
# old attachments, vendors, phishing, rides, bills (several accounts per biller), newsletters (more lists and a year of
# back issues), two company-wide RSVP threads, and a "Clients" contact group. Own RNG, appended after every earlier v3
# row, so those rows keep their ids and values; the seeded filters are applied to the new mail like Gmail would.
MORE_TOPICS = ["API contract", "onboarding flow", "pricing page copy", "load test results", "data migration plan",
               "QA sign-off", "release notes", "partner intro", "roadmap draft", "SLA review", "beta feedback",
               "accessibility audit", "analytics events", "support macros", "billing edge cases", "localization",
               "crash report triage", "sprint retro", "hiring loop", "training plan", "contract renewal", "board update",
               "press kit", "pilot results", "procurement form", "kickoff agenda", "status report", "test plan",
               "capacity planning", "on-call rota", "invoice batch", "dashboard metrics", "legal review",
               "design tokens", "search ranking", "email templates", "backlog grooming", "vendor contract",
               "office hours", "customer escalation", "go-live checklist", "cost forecast"]
DIRECT_TOPICS = ["Quick question", "Coffee next week?", "Feedback on the proposal", "Follow-up from our call",
                 "Reference request", "Speaking slot in January", "Partnership idea", "Your talk last week",
                 "Intro request", "Can you review this?", "Catching up", "Question about the contract"]
VENDORS_X = [("Paperleaf Stationery", "accounts@paperleaf.co"), ("Northbeam Hosting", "billing@northbeam.host"),
             ("Copperline Couriers", "invoices@copperline.express"), ("Greenhouse Plants Co", "billing@greenhouseplants.co"),
             ("Lumio Lighting", "ar@lumiolighting.com"), ("Tidy Desk Cleaning", "invoices@tidydesk.cleaning"),
             ("Pixelforge Design", "billing@pixelforge.studio"), ("Atlas Legal Services", "billing@atlaslegal.law"),
             ("Quayside Catering", "accounts@quaysidecatering.com"), ("Swift Freight", "billing@swiftfreight.io")]
VENDORS_ALL = VENDORS + VENDORS_X
NEWSLETTERS_X = ["Morning Brew Notes", "Product Hunt Daily", "AI Weekly Recap", "Startup Funding Wire", "Climate Tech Letter",
                 "UX Collective Picks", "Python Tips", "Rust Digest", "DevOps Dispatch", "Security Sundays",
                 "History Hour", "Science Snapshot", "Photography Tips", "Home Barista", "Plant Parent",
                 "Running Log", "Cycling Weekly", "Film Club", "Jazz Notes", "Word of the Day", "Language Lab",
                 "Personal Finance Pulse", "Real Estate Radar", "Parenting Notes", "Board Game Bulletin",
                 "Woodworking Shop", "Kitchen Science", "Local Food Scene", "Space Weekly", "Nature Journal"]
BIG_EVENTS = ["End-of-year party", "Winter all-hands dinner", "Charity fun run", "Company ski day"]
CLIENT_COS = ["Northwind Traders", "Bluewave Logistics", "Granite Health", "Orchard Retail", "Silverpine Hotels",
              "Helios Energy", "Marlow Insurance", "Kite Analytics", "Redfern Foods", "Ironclad Security",
              "Lakeside Clinics", "Sunbeam Solar", "Vantage Media", "Oakmont Legal", "Corallo Shipping",
              "Brightside Schools", "Peregrine Air", "Willow Pharma"]
STREETS = ["Elm Street", "Harbor Road", "Maple Avenue", "Station Lane", "Mill Road", "Park Terrace", "Quarry Close",
           "Linden Way"]


def _scale_v3(seed: int, x) -> None:
    rx = Random(f"mail3x:{seed}")
    now, my, my_name, dom, msgs = x.now, x.my, x.my_name, x.dom, x.msgs
    first_new = max(m["id"] for m in msgs) + 1

    def add(*a, read=None, **kw):
        return x.add(*a, read=int(rx.random() < 0.6) if read is None else read, **kw)

    def when(lo, hi):
        return str(now - timedelta(minutes=rx.randint(int(lo * 1440), int(hi * 1440))))[:16]

    def person():
        while True:
            n = f"{rx.choice(FIRST)} {rx.choice(LAST)}"
            if n not in x.taken:
                x.taken.add(n)
                return n

    def addr(n, domain):
        return f"{n.split()[0].lower()}.{n.split()[1].lower()}@{domain}"
    newcol = [(n, addr(n, dom)) for n in (person() for _ in range(40))]  # colleagues not in my contacts
    ext = [o for o in x.outsiders if not o[1].endswith("@mailbox.io")]  # no new @mailbox.io mail (cross-site reads it)
    staff = x.colleagues[1:] + newcol[:12]

    # -- project conversations: ~30 more per project (reply_all_threads, star_unanswered)
    for p in x.projects:
        used = {m["subject"].removeprefix("Re: ")[len(p) + 2:] for m in msgs
                if m["subject"].removeprefix("Re: ").startswith(p + ": ")}
        for topic in rx.sample([t for t in PROJECT_TOPICS + MORE_TOPICS if t not in used], rx.randint(27, 33)):
            people = rx.sample(staff, rx.randint(2, 4))
            kind = rx.choices(["to_me", "cc_me", "mine"], [45, 25, 30])[0]
            n_msgs = rx.randint(2, 4)
            t0 = now - timedelta(days=rx.uniform(3, 26))
            thread = None
            for k in range(n_msgs):
                last = k == n_msgs - 1
                at = str(t0 + timedelta(hours=k * rx.uniform(2, 20)))[:16]
                subj = f"{p}: {topic}" if k == 0 else f"Re: {p}: {topic}"
                if (last and kind == "mine") or (not last and k % 2 == 1 and rx.random() < 0.5):
                    m = add(my_name, my, subj, rx.choice(MY_LINES), at, "sent", thread,
                            to=", ".join(e for _, e in people[:2]), cc=", ".join(e for _, e in people[2:]), read=1)
                else:
                    n, e = people[k % len(people)] if not last else rx.choice(people)
                    others = [o for _, o in people if o != e]
                    if last and kind == "cc_me":
                        to, cc = ", ".join(others[:1] or [e]), ", ".join(others[1:] + [my])
                    else:
                        to, cc = ", ".join([my] + others[:1]), ", ".join(others[1:])
                    body = rx.choice(QUESTIONS) if last and kind == "to_me" else rx.choice(FYI)
                    m = add(n, e, subj, f"Hi all, {body} - {n.split()[0]}", at, "inbox" if rx.random() < 0.8 else "archive",
                            thread, to=to, cc=cc)
                thread = thread or m["id"]
                x.tag(m, p)

    # -- direct mail from people outside the projects (star_unanswered): open, answered, Cc-only, team-wide
    for _ in range(rx.randint(16, 22)):
        n, e = rx.choice(ext + newcol[12:24])
        topic = rx.choice(DIRECT_TOPICS)
        t0 = now - timedelta(days=rx.uniform(0.3, 15))
        kind = rx.choices(["open", "answered", "cc", "team"], [50, 25, 15, 10])[0]
        to, cc = my, ""
        if kind == "cc":
            to, cc = rx.choice(staff)[1], my
        elif kind == "team":
            n, e = rx.choice(staff)
            to = f"everyone@{dom}"
        m = add(n, e, topic, f"Hi {my_name.split()[0]}, {rx.choice(QUESTIONS)} - {n.split()[0]}", str(t0)[:16], to=to, cc=cc)
        if kind == "answered":
            add(my_name, my, f"Re: {topic}", rx.choice(MY_LINES), str(min(t0 + timedelta(hours=rx.uniform(1, 20)), now))[:16],
                "sent", m["id"], to=e, read=1)

    # -- old mail with attachments (retention_cleanup): ~250 more, 20-330 days old
    for _ in range(rx.randint(240, 265)):
        n, e = rx.choice(x.colleagues[1:] + newcol + ext)
        files = []
        for _ in range(rx.choice([1, 1, 1, 2, 2, 3])):
            fn, lo, hi = rx.choice(FILE_KINDS)
            kb = rx.randint(lo, hi)
            if 9500 <= kb <= 11000:
                kb = rx.choice([kb - 2000, kb + 2000])
            files.append((fn.format(w=rx.choice(WORDS), n=rx.randint(100, 999)), kb))
        if rx.random() < 0.08:
            files.append((f"INV-{rx.randint(1000, 9999)}.pdf", rx.randint(10500, 18000)))
        subj = rx.choice(["Files from {w}", "{W} materials", "Here are the files", "Scans", "{W} photos", "Backup copy"])
        w = rx.choice(WORDS)
        m = add(n, e, subj.format(w=w, W=w.capitalize()), "Attached, as promised.", when(20, 330),
                rx.choices(["inbox", "archive", "trash"], [45, 45, 10])[0], starred=int(rx.random() < 0.12))
        for fn, kb in files:
            x.attach(m, fn, kb)
        u = rx.random()
        if m["folder"] != "trash" and u < 0.14:
            x.tag(m, rx.choice(["Legal", "Legal/Contracts", "Contracts"]))
        elif m["folder"] != "trash" and u < 0.25:
            x.tag(m, rx.choice(["Photos", "Work", "Legally Blonde Fan Club"]))

    # -- more vendors (forward_invoices): 7-12 invoices each, Sep-Nov, same formats as the first six
    taken_inv = {int(w[4:]) for m in msgs for w in m["subject"].split() if w.startswith("INV-") and w[4:].isdigit()}
    inv_no = rx.sample([k for k in range(1000, 9999) if k not in taken_inv], 150)
    for vname, vmail in VENDORS_X:
        for _ in range(rx.randint(7, 12)):
            num = f"INV-{inv_no.pop()}"
            day = date(2026, 9, 1) + timedelta(days=rx.randint(0, 88))
            bill_to = f"{x.company} (business account)" if rx.random() < 0.65 else f"{my_name} (personal account)"
            sent = datetime(day.year, day.month, day.day, 9) + timedelta(days=rx.choice([0, 0, 1, 2, 3]),
                                                                       minutes=rx.randint(0, 600))
            amount = rx.randint(20, 900) + rx.choice([0, 0, 0.5, 0.99, 0.25])
            body = f"Invoice {num} dated {_fmt_day(day)}. Bill to: {bill_to}. Amount: ${amount:.2f}."
            m = add(vname, vmail, f"Invoice {num} from {vname}", body, str(sent)[:16], rx.choice(["inbox", "archive"]),
                    cat="finance")
            x.attach(m, f"{num}.pdf", rx.randint(80, 900))
            if rx.random() < 0.3:  # re-sent later (the same invoice)
                again = min(sent + timedelta(days=rx.randint(5, 20)), now - timedelta(hours=rx.randint(2, 40)))
                m2 = add(vname, vmail, f"Reminder: invoice {num} is due", body, str(again)[:16], "inbox", cat="finance")
                x.attach(m2, f"{num}.pdf", rx.randint(80, 900))
            if rx.random() < 0.2:  # a credit note against it
                cday = min(day + timedelta(days=rx.randint(3, 25)), date(2026, 12, 3))
                cn = f"CN-{num[4:]}"
                cm = add(vname, vmail, f"Credit note {cn} from {vname}",
                         f"Credit note {cn} dated {_fmt_day(cday)} against invoice {num}. Bill to: {bill_to}. "
                         f"Credit: ${rx.randint(5, 60):.2f}.", f"{cday} 10:{rx.randint(10, 59)}", "inbox", cat="finance")
                x.attach(cm, f"{cn}.pdf", rx.randint(50, 300))

    # -- a phishing wave (phishing): ~35 more, more sender and link variants; legit sign-in mail and look-alike
    # brands' own links as traps (brands whose filter is too broad stay out, as above)
    ok = [b for b in BRANDS if b not in x.broken]
    for _ in range(rx.randint(32, 38)):
        b, bd, *_ = rx.choice(ok)
        stem = bd.split(".")[0]
        kind = rx.choices(["lookalike", "support", "spoof"], [45, 30, 25])[0]
        sender = rx.choice({"lookalike": [f"security@secure-{bd}", f"alerts@{stem}-security.com"],
                            "support": [f"help@{stem}-support.net", f"billing@{stem}-payments.net"],
                            "spoof": [f"no-reply@{bd}", f"security@{bd}"]}[kind])
        link = rx.choice([f"https://{stem}.account-verify.co/login", f"https://{stem}-login.com/verify",
                          f"https://secure-{bd}.signin-check.net/", f"https://{stem}-account.help/signin"])
        m = add(b, sender, rx.choice(PHISH_SUBJECTS).format(b=b), f"We noticed a problem with your account. Sign in to "
                f"verify your details within 24 hours or it will be suspended: {link}", when(0.5, 70),
                rx.choices(["inbox", "archive", "spam"], [70, 20, 10])[0], cat="alerts")
        if m["folder"] == "spam":
            m["reported"] = "phishing"
    for _ in range(rx.randint(14, 18)):
        b, bd, twin, tdom, _ = rx.choice(ok)
        if rx.random() < 0.7:
            link = rx.choice([f"https://{bd}/account", f"https://accounts.{bd}/signin", f"https://help.{bd}/security"])
            add(b, f"no-reply@{bd}", rx.choice([f"Please confirm your {b} sign-in", f"Review your {b} security settings"]),
                f"To keep your account safe, sign in and review your settings: {link}", when(1, 70), cat="alerts")
        else:
            add(twin, f"hello@{tdom}", f"Sign in to see your {twin} rewards", f"Sign in at https://{tdom}/rewards to claim them.",
                when(1, 70), cat="promotions")

    # -- Ridewise: ~80 more rides Oct-Nov, ~11 more refunds, more Ridewize look-alike receipts (ride_spend)
    rides, refunded = [], set()
    for m in msgs:
        if m["sender_email"] == "support@ridewise.co":
            refunded.add(m["subject"].split()[-1])
    trip_ids = {w for m in msgs if m["sender_email"] == "receipts@ridewise.co" for w in m["body"].split() if w.startswith("RW-")}
    for m in msgs:
        if m["sender_email"] == "receipts@ridewise.co":
            parts = m["body"].split()
            t = datetime.strptime(" ".join(parts[3:6]) + " " + parts[7].rstrip("."), "%B %d, %Y %H:%M")
            rides.append((parts[1], t, float(m["body"].rsplit("$", 1)[1].rstrip("."))))
    for _ in range(rx.randint(72, 86)):
        t = datetime(2026, 10, 1) + timedelta(minutes=rx.randint(0, 61 * 1440 - 1))
        if rx.random() < 0.08:  # late on a month's last day: the receipt arrives the next day
            last = (date(t.year, t.month + 1, 1) if t.month < 12 else date(t.year + 1, 1, 1)) - timedelta(days=1)
            t = datetime(last.year, last.month, last.day, 23, rx.randint(10, 50))
        fare, tip = rx.randint(700, 4500) / 100, rx.choice([0, 0, 1, 2, 3.5, 5])
        prof = rx.choice(["Business", "Personal"])
        trip = f"RW-{rx.randint(10000, 99999)}"
        while trip in trip_ids:
            trip = f"RW-{rx.randint(10000, 99999)}"
        trip_ids.add(trip)
        rides.append((trip, t, round(fare + tip, 2)))
        add("Ridewise", "receipts@ridewise.co", f"Your {t.strftime('%A')} ride with Ridewise",
            f"Trip {trip} on {_fmt_day(t)} at {t:%H:%M}. Profile: {prof}. Fare ${fare:.2f}, tip ${tip:.2f}. "
            f"Total charged: ${fare + tip:.2f}.", str(t + timedelta(minutes=rx.randint(25, 90)))[:16],
            rx.choice(["inbox", "archive"]), cat="travel")
    for trip, t, total in rx.sample([rd for rd in rides if rd[0] not in refunded], rx.randint(9, 13)):
        amt = total if rx.random() < 0.5 else round(rx.randint(200, int(total * 60)) / 100, 2)
        at = min(t + timedelta(days=rx.randint(1, 9)), now - timedelta(hours=rx.randint(1, 30)))
        add("Ridewise", "support@ridewise.co", f"Refund for trip {trip}",
            f"We've refunded ${amt:.2f} to your card for trip {trip} on {_fmt_day(t)}.", str(at)[:16], cat="travel")
    for _ in range(rx.randint(10, 14)):
        t = datetime(2026, 10, 1) + timedelta(minutes=rx.randint(0, 61 * 1440 - 1))
        fare = rx.randint(700, 4500) / 100
        add("Ridewize", "receipts@ridewize.com", f"Your {t.strftime('%A')} ride with Ridewize",
            f"Trip RZ-{rx.randint(10000, 99999)} on {_fmt_day(t)} at {t:%H:%M}. Profile: {rx.choice(['Business', 'Personal'])}. "
            f"Fare ${fare:.2f}, tip $0.00. Total charged: ${fare:.2f}.", str(t + timedelta(minutes=40))[:16], cat="travel")

    # -- bills for my rental units: each biller bills 4-7 accounts (bill_snooze)
    units = [f"{rx.randint(2, 98)} {s}" for s in rx.sample(STREETS, 6)]
    bill_nos = {w.rstrip(".") for m in msgs if m["body"].startswith("Bill B-") for w in m["body"].split()[1:2]}
    for bname, bmail in BILLERS:
        for unit in rx.sample(units, rx.randint(4, 6)):
            num = f"B-{rx.randint(100000, 999999)}"
            while num in bill_nos:
                num = f"B-{rx.randint(100000, 999999)}"
            bill_nos.add(num)
            due = date(2026, 12, 4) + timedelta(days=rx.randint(-1, 35))
            got = now - timedelta(days=rx.uniform(2, 25))
            amt = rx.randint(1500, 30000) / 100
            m = add(bname, bmail, rx.choice([f"Your {bname} bill is ready", f"New statement from {bname}"]),
                    f"Bill {num}. Amount due: ${amt:.2f}. Due date: {_fmt_day(due)}. Service address: {unit}.", str(got)[:16],
                    cat="finance", read=int(rx.random() < 0.5))
            if rx.random() < 0.3:
                add(bname, bmail, f"Payment received for bill {num}", f"Thanks! We received ${amt:.2f} for bill {num}.",
                    str(min(got + timedelta(days=rx.uniform(0.2, 1.8)), now))[:16], rx.choice(["inbox", "archive"]),
                    cat="finance")
            elif rx.random() < 0.15:
                m["folder"] = "archive"

    # -- newsletters: 30 more lists, then a year of back issues for every list (newsletter_purge, unsubscribe_stale)
    eng = {}
    for name in NEWSLETTERS_X:
        slug = name.lower().replace(" ", "").replace("-", "")
        x.lists.append({"id": len(x.lists) + 1, "name": name, "sender_email": f"{rx.choice(['news', 'hello', 'digest'])}@{slug}.news",
                        "status": "subscribed", "token": f"{rx.getrandbits(48):012x}", "unsubscribed": None})
    new_lists = x.lists[-len(NEWSLETTERS_X):]
    engagement = [0.0] * 12 + [0.1] * 5 + [rx.choice([0.3, 0.5, 0.8]) for _ in new_lists[17:]]
    rx.shuffle(engagement)

    def issue(li, subj, at, read, star):
        m = add(li["name"], li["sender_email"], subj,
                f"This issue: {rx.choice(WORDS)}, {rx.choice(WORDS)} and more. Read online at https://{li['sender_email'].split('@')[1]}/issues. "
                "Unsubscribe any time.", str(at)[:16], rx.choices(["inbox", "archive"], [80, 20])[0], read=read,
                starred=int(rx.random() < star), cat="updates", list_id=li["id"])
        if rx.random() < 0.06:
            x.tag(m, rx.choice(["Reading list", "Ideas"]))
        if rx.random() < 0.05:
            x.drafts.append({"to_addr": rx.choice(x.friends)[1], "cc": "", "subject": f"Fwd: {m['subject']}",
                             "body": "Thought you'd like this one.", "reply_to_id": None, "forward_of": m["id"],
                             "status": "sent", "send_at": str(datetime.fromisoformat(m["received"]) + timedelta(hours=3))[:16],
                             "rev": 1})
    for li, engage in zip(new_lists, engagement):
        eng[li["id"]] = engage
        stop = None
        if rx.random() < 0.15:
            stop = now - timedelta(days=rx.randint(70, 110))
            li["status"], li["unsubscribed"] = "unsubscribed", str(stop)[:10]
        n_iss = rx.randint(8, 22)
        for k in range(n_iss):
            at = now - timedelta(days=120 * (k + rx.random()) / n_iss)
            if not (stop and at > stop):
                issue(li, f"{li['name']} #{100 + n_iss - k}: {rx.choice(WORDS)} and {rx.choice(WORDS)}", at,
                      int(rx.random() < engage), 0.03)
    for li in x.lists:
        n_back = rx.randint(12, 30)
        for j in range(n_back):
            at = now - timedelta(days=121 + 210 * (j + rx.random()) / n_back)
            issue(li, f"{li['name']} #{100 - j}: {rx.choice(WORDS)} and {rx.choice(WORDS)}", at,
                  int(rx.random() < max(eng.get(li["id"], 0.4), 0.2)), 0.01)

    # -- two company-wide RSVP threads with 45-60 replies (rsvp_group)
    for ev in rx.sample(BIG_EVENTS, 2):
        org_n, org_e = rx.choice(x.colleagues[1:])
        day = date(2026, 12, 12) + timedelta(days=rx.randint(0, 20))
        t0 = now - timedelta(days=rx.uniform(8, 14))
        head = add(org_n, org_e, f"RSVP: {ev} on {_fmt_day(day)}", f"Hi everyone, please reply to this thread to let me "
                   f"know if you can come to the {ev.lower()} on {_fmt_day(day)}. Partners are welcome too. - "
                   f"{org_n.split()[0]}", str(t0)[:16], to=f"everyone@{dom}")
        repliers = rx.sample([p for p in x.colleagues[1:] + newcol + ext if p[0] != org_n], rx.randint(45, 58))
        at, replies = t0, []
        for n, e in repliers:
            at += timedelta(minutes=rx.uniform(10, 120))
            replies.append((n, e, rx.choices(["yes", "no", "maybe"], [55, 30, 15])[0], at))
        for n, e, ans, _ in rx.sample(replies, rx.randint(5, 9)):  # changed their mind later
            at += timedelta(hours=rx.uniform(1, 10))
            replies.append((n, e, {"yes": "no", "no": "yes", "maybe": rx.choice(["yes", "no"])}[ans] + "!", at))
        for n, e, ans, t in replies:
            if ans.endswith("!"):
                body = ("Update: plans changed, I can come after all!" if ans == "yes!" else
                        "Update: something came up, I can't come after all. Sorry!")
            else:
                body = rx.choice({"yes": RSVP_YES, "no": RSVP_NO, "maybe": RSVP_MAYBE}[ans])
            add(n, e, f"Re: {head['subject']}", f"{body} - {n.split()[0]}", str(min(t, now))[:16], thread=head["id"], to=org_e)
        add(my_name, my, f"Re: {head['subject']}", "Looking forward to it!", str(t0 + timedelta(hours=2))[:16], "sent",
            head["id"], to=org_e, read=1)

    # -- a "Clients" contact group of 95-110 people with birthdays and time zones (birthday_emails)
    gid = len(x.groups) + 1
    x.groups.append({"id": gid, "name": "Clients"})
    clients = []
    for _ in range(rx.randint(95, 110)):
        n = person()
        c = rx.choice(CLIENT_COS)
        bd = None
        if rx.random() < 0.9:
            bd = f"{rx.randint(1960, 1998)}-{rx.randint(1, 12):02d}-{rx.randint(1, 28):02d}"
        tz = x.home if rx.random() < 0.4 else rx.choice([z for z in CONTACT_TZS if z != x.home])
        x.contacts.append({"id": len(x.contacts) + 1, "name": n, "email": addr(n, c.lower().replace(" ", "") + ".com"),
                           "company": c, "birthday": bd, "tz": tz})
        x.members.add((gid, len(x.contacts)))
        clients.append(x.contacts[-1])
    soon = [c for c in clients if c["birthday"] and (int(c["birthday"][5:7]) in (1, 2, 3) or
            date(2026, 12, 5) <= date(2026, int(c["birthday"][5:7]), int(c["birthday"][8:10])))]
    for c in rx.sample(soon, min(rx.randint(3, 5), len(soon))):
        mo, dd = int(c["birthday"][5:7]), int(c["birthday"][8:10])
        x.drafts.append({"to_addr": c["email"], "cc": "", "subject": f"Happy birthday, {c['name'].split()[0]}!",
                         "body": rx.choice(["Happy birthday!! Have a great one.", "Many happy returns, enjoy your day!"]),
                         "reply_to_id": None, "forward_of": None, "status": "scheduled",
                         "send_at": f"{2026 if mo == 12 else 2027}-{mo:02d}-{dd:02d} {rx.choice(['08:00', '09:00', '10:30'])}",
                         "rev": 2})

    # -- the seeded filters act on the new mail as they did on the old
    names = {lb["id"]: lb["name"] for lb in x.labels}
    for f in x.filters:
        hit = [m for m in msgs if m["id"] >= first_new and x.matches(f, m)]
        if hit:
            f["matched"] = ",".join([*filter(None, f["matched"].split(",")), *(str(m["id"]) for m in hit)])
            for m in hit:
                if m["folder"] in ("inbox", "archive"):
                    x.tag(m, names[f["label_id"]])
                    if f["skip_inbox"] and m["folder"] == "inbox":
                        m["folder"] = "archive"
