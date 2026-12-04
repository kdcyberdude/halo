"""mail seed (RecallBench v2 only): one inbox of ~200 emails from brands, look-alike brands, friends and services,
plus the LinkUp one-time-code emails shared with the network site (network.seed.security_mail)."""
from datetime import datetime, timedelta
from random import Random

from ..base import FIRST, LAST, PASSWORD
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

