from datetime import date, timedelta
from random import Random

from ..base import CITIES, FIRST, LAST, PASSWORD, WORDS, unique

SCHEMA = """
CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT, name TEXT UNIQUE, headline TEXT,
  company TEXT, city TEXT);
CREATE TABLE connections(a INTEGER, b INTEGER, PRIMARY KEY(a, b));
CREATE TABLE conn_requests(id INTEGER PRIMARY KEY, from_id INTEGER, to_id INTEGER, note TEXT, status TEXT, created TEXT);
CREATE TABLE messages(id INTEGER PRIMARY KEY, from_id INTEGER, to_id INTEGER, body TEXT, created TEXT);
CREATE TABLE contacts(id INTEGER PRIMARY KEY, owner_id INTEGER, name TEXT, email TEXT, phone TEXT, company TEXT, tag TEXT);
CREATE TABLE events(id INTEGER PRIMARY KEY, title TEXT UNIQUE, date TEXT, location TEXT, description TEXT);
CREATE TABLE rsvps(event_id INTEGER, user_id INTEGER, status TEXT, PRIMARY KEY(event_id, user_id));
"""
ROLES = ["Product Manager", "Data Scientist", "Software Engineer", "Recruiter", "Designer", "Sales Lead",
         "Founder", "Marketing Manager", "Account Executive", "Engineering Manager"]
CO_SUFFIX = ["Labs", "Systems", "Analytics", "Health", "Logistics", "Capital", "Robotics", "Studio"]
EVENT_KINDS = ["Meetup", "Summit", "Workshop", "Mixer", "Demo Night", "Career Fair", "Roundtable"]
EVENT_TOPICS = ["AI", "Climate Tech", "Fintech", "Design", "Product", "Data", "Startup", "Security"]
MSGS = ["Great to connect!", "Thanks for the intro.", "Are you going to the meetup next week?", "Let's catch up soon."]


def build(seed: int) -> dict:
    r = Random(f"network:{seed}")
    companies = [f"{w.title()} {r.choice(CO_SUFFIX)}" for w in r.sample(WORDS, 14)]
    names = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 60)
    users = []
    for i, n in enumerate(names):
        co = r.choice(companies)
        users.append({"id": i + 1, "username": n.lower().replace(" ", "."), "password": PASSWORD, "name": n,
                      "headline": f"{r.choice(ROLES)} at {co}", "company": co, "city": r.choice(CITIES)})
    others = list(range(2, len(users) + 1))
    r.shuffle(others)
    conns, incoming, outgoing = others[:16], others[16:22], others[22:25]
    connections = [{"a": 1, "b": b} for b in conns] + [{"a": a, "b": b} for a, b in
                                                        {tuple(sorted(r.sample(others, 2))) for _ in range(60)}]
    reqs = [{"from_id": u, "to_id": 1, "note": r.choice(["", "Hi! Would love to connect.", "We met at the summit."]),
             "status": "pending", "created": str(date(2026, 11, 1) + timedelta(days=r.randint(0, 30)))} for u in incoming]
    reqs += [{"from_id": 1, "to_id": u, "note": "", "status": "pending", "created": "2026-11-20"} for u in outgoing]
    messages = []
    for u in r.sample(conns, 8):
        for k in range(r.randint(1, 3)):
            a, b = (1, u) if k % 2 else (u, 1)
            messages.append({"from_id": a, "to_id": b, "body": r.choice(MSGS), "created": f"2026-11-{10 + k:02d} 09:00"})
    cnames = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 30, taken=set(names))
    contacts = [{"owner_id": 1, "name": n, "email": f"{n.split()[0][0].lower()}{n.split()[1].lower()}@{co.split()[0].lower()}.com",
                 "phone": f"+1 {r.randint(201, 989)}-555-{r.randint(0, 9999):04d}", "company": co,
                 "tag": r.choice(["lead", "customer", "partner", "investor"])}
                for n, co in ((n, r.choice(companies)) for n in cnames)]
    titles = unique(r, lambda: f"{r.choice(EVENT_TOPICS)} {r.choice(EVENT_KINDS)} {r.choice(CITIES)}", 10)
    events = [{"id": i + 1, "title": t, "date": str(date(2026, 12, 10) + timedelta(days=r.randint(0, 90))),
               "location": t.split()[-1], "description": f"Join peers for the {t}."} for i, t in enumerate(titles)]
    rsvps = [{"event_id": e["id"], "user_id": u, "status": r.choice(["going", "going", "interested"])}
             for e in events for u in r.sample(others, r.randint(3, 25))]
    rsvps += [{"event_id": e["id"], "user_id": 1, "status": "going"} for e in r.sample(events, 2)]
    return {"users": users, "connections": connections, "conn_requests": reqs, "messages": messages,
            "contacts": contacts, "events": events, "rsvps": rsvps}
