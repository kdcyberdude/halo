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


def extend(seed: int, d: dict) -> dict:
    """v1 data: v0 rows unchanged plus 140 people (6 new large employers), ~45 more connections and some invitations
    for you, 100 more CRM contacts, and 20 more events (most in 2 cities, many with your RSVP)."""
    r = Random(f"network:{seed}:v1")
    d = {k: list(v) for k, v in d.items()}
    old_cos = sorted({u["company"] for u in d["users"]})
    words = [w for w in WORDS if w.title() not in {c.split()[0] for c in old_cos}]
    new_cos = [f"{w.title()} {r.choice(CO_SUFFIX)}" for w in r.sample(words, 6)]
    names = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 140,
                   {u["name"] for u in d["users"]} | {c["name"] for c in d["contacts"]})
    u0 = len(d["users"])
    for i, n in enumerate(names):
        co = r.choice(new_cos) if r.random() < 0.6 else r.choice(old_cos + new_cos)
        d["users"].append({"id": u0 + i + 1, "username": n.lower().replace(" ", "."), "password": PASSWORD, "name": n,
                           "headline": f"{r.choice(ROLES)} at {co}", "company": co, "city": r.choice(CITIES)})
    fresh = list(range(u0 + 1, u0 + 141))
    r.shuffle(fresh)
    conns, incoming, outgoing = fresh[:45], fresh[45:51], fresh[51:54]
    d["connections"] += [{"a": 1, "b": b} for b in conns] + [{"a": a, "b": b} for a, b in
                                                             {tuple(sorted(r.sample(fresh, 2))) for _ in range(80)}]
    d["conn_requests"] += [{"from_id": u, "to_id": 1, "note": r.choice(["", "Hi! Would love to connect."]), "status": "pending",
                            "created": str(date(2026, 11, 1) + timedelta(days=r.randint(0, 30)))} for u in incoming]
    d["conn_requests"] += [{"from_id": 1, "to_id": u, "note": "", "status": "pending", "created": "2026-11-25"} for u in outgoing]
    cnames = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 100, {u["name"] for u in d["users"]} | {c["name"] for c in d["contacts"]})
    for n in cnames:
        co = r.choice(old_cos + new_cos)
        d["contacts"].append({"owner_id": 1, "name": n, "email": f"{n.split()[0][0].lower()}{n.split()[1].lower()}@{co.split()[0].lower()}.com",
                              "phone": f"+1 {r.randint(201, 989)}-555-{r.randint(0, 9999):04d}", "company": co,
                              "tag": r.choice(["lead", "customer", "partner", "investor"])})
    focus = r.sample(CITIES, 2)
    titles, seen = [], {e["title"] for e in d["events"]}
    for i in range(20):  # 7 events in each focus city, 6 elsewhere
        city = focus[i % 2] if i < 14 else r.choice(CITIES)
        titles += unique(r, lambda: f"{r.choice(EVENT_TOPICS)} {r.choice(EVENT_KINDS)} {city}", 1, seen)
        seen.add(titles[-1])
    e0 = len(d["events"])
    for i, t in enumerate(titles):
        eid = e0 + i + 1
        d["events"].append({"id": eid, "title": t, "date": str(date(2026, 12, 10) + timedelta(days=r.randint(0, 90))),
                            "location": t.split()[-1], "description": f"Join peers for the {t}."})
        d["rsvps"] += [{"event_id": eid, "user_id": u, "status": r.choice(["going", "going", "interested"])}
                       for u in r.sample(fresh, r.randint(3, 25))]
        if r.random() < (0.75 if t.split()[-1] in focus else 0.3):
            d["rsvps"].append({"event_id": eid, "user_id": 1, "status": r.choice(["going", "going", "interested"])})
    return d


# ------------------------------------------------------------------------------------------ RecallBench v2
SCHEMA_V2 = """
CREATE TABLE site_meta(version INTEGER);
CREATE TABLE companies(id INTEGER PRIMARY KEY, name TEXT UNIQUE, industry TEXT, followers INTEGER, about TEXT);
CREATE TABLE company_follows(user_id INTEGER, company_id INTEGER, PRIMARY KEY(user_id, company_id));
CREATE TABLE verifications(id INTEGER PRIMARY KEY, user_id INTEGER, purpose TEXT, detail TEXT, code TEXT, status TEXT,
  requested TEXT);
"""
INDUSTRIES = ["Software", "Healthcare", "Finance", "Logistics", "Media", "Energy"]
PURPOSES = ["Approve a sign-in from a new device", "Confirm your new email address", "Turn on two-step verification",
            "Download a copy of your data", "Change your password", "Add a recovery phone number"]
DEVICES = ["Pixel 9", "iPhone 17", "Galaxy S26", "ThinkPad X1", "MacBook Air", "Surface Pro"]


def security_mail(seed: int) -> dict:
    """One-time codes shared by network (pending verifications) and mail (the code emails), consistent per seed.
    For each of the 6 purposes: 2 expired codes and 1 valid (newest) code are emailed by LinkUp, except for one
    purpose per seed whose valid code never arrived. Plus 2 phishing look-alikes and 3 codes from other services."""
    r = Random(f"network:{seed}:otp")
    codes = unique(r, lambda: f"{r.randint(100000, 999999)}", 6 * 3 + 5)
    missing = r.randrange(len(PURPOSES))
    details = [f"{r.choice(DEVICES)} in {r.choice(CITIES)}", f"{r.choice(FIRST).lower()}.{r.choice(LAST).lower()}@mailbox.io",
               "Authenticator app or SMS", "Full archive (zip)", "Requested from Settings", f"+1 {r.randint(201, 989)}-555-{r.randint(0, 9999):04d}"]
    slots = r.sample(range(7 * 60, 11 * 60 + 50, 3), 6 * 3 + 5)  # distinct minutes on the sim day (2026-12-04)
    hm = [f"2026-12-04 {m // 60:02d}:{m % 60:02d}" for m in sorted(slots)]
    order = r.sample(range(6 * 3), 6 * 3)  # interleave the purposes' emails in time
    verifications, emails = [], []
    for i, purpose in enumerate(PURPOSES):
        times = sorted(hm[order[3 * i + k]] for k in range(3))
        for k in range(3):
            if k == 2 and i == missing:
                continue
            emails.append({"sender_name": "LinkUp", "sender_email": "security@linkup.com", "received": times[k],
                           "subject": f"{codes[3 * i + k]} is your LinkUp verification code",
                           "body": f"Hi, use code {codes[3 * i + k]} to finish this request on LinkUp: {purpose} "
                                   f"({details[i]}). The code expires in 15 minutes. If you didn't ask for it, ignore this email."})
        verifications.append({"id": i + 1, "user_id": 1, "purpose": purpose, "detail": details[i], "code": codes[3 * i + 2],
                              "status": "pending", "requested": times[2]})
    extra = [hm[j] for j in range(len(hm)) if j not in order]
    for k in range(2):
        p = r.randrange(len(PURPOSES))
        emails.append({"sender_name": "LinkUp Security", "sender_email": "alerts@linkup-security.net", "received": extra[k],
                       "subject": f"{codes[18 + k]} is your LinkUp verification code",
                       "body": f"URGENT: use code {codes[18 + k]} to finish this request on LinkUp: {PURPOSES[p]}. "
                               f"Reply with your password to keep your account active."})
    for k, (name, dom) in enumerate([("Forge", "forge.dev"), ("Luma Shop", "lumashop.com"), ("Postmill", "postmill.org")]):
        emails.append({"sender_name": name, "sender_email": f"no-reply@{dom}", "received": extra[2 + k],
                       "subject": f"Your {name} verification code", "body": f"Your {name} verification code is {codes[20 + k]}."})
    return {"verifications": verifications, "emails": emails, "missing": missing}


def extend_v2(seed: int, d: dict) -> dict:
    """v2 data on top of v1: 130 more people (6 role+city clusters of 6-12 people, with connected / pending
    look-alikes), a company directory (industry, followers; you already follow 8) and pending security verifications."""
    r = Random(f"network:{seed}:v2")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 2}]
    cos = sorted({u["company"] for u in d["users"]})
    names = unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 130,
                   {u["name"] for u in d["users"]} | {c["name"] for c in d["contacts"]})
    clusters = unique(r, lambda: (r.choice(ROLES), r.choice(CITIES)), 6)
    u0 = len(d["users"])
    for i, n in enumerate(names):
        role, city = clusters[i % 6] if i < 60 else (r.choice(ROLES), r.choice(CITIES))
        if i >= 60 and r.random() < 0.5:  # look-alikes: same role elsewhere, or same city other role
            c_role, c_city = r.choice(clusters)
            role, city = (c_role, r.choice(CITIES)) if r.random() < 0.5 else (r.choice(ROLES), c_city)
        co = r.choice(cos)
        d["users"].append({"id": u0 + i + 1, "username": n.lower().replace(" ", "."), "password": PASSWORD, "name": n,
                           "headline": f"{role} at {co}", "company": co, "city": city})
    new = list(range(u0 + 1, u0 + 131))
    picked = r.sample(new, 30)
    d["connections"] += [{"a": 1, "b": b} for b in picked[:14]]
    d["conn_requests"] += [{"from_id": u, "to_id": 1, "note": "", "status": "pending", "created": "2026-11-28"} for u in picked[14:22]]
    d["conn_requests"] += [{"from_id": 1, "to_id": u, "note": "", "status": "pending", "created": "2026-11-29"} for u in picked[22:30]]
    extra = unique(r, lambda: f"{r.choice(WORDS).title()} {r.choice(CO_SUFFIX)}", 40, set(cos))
    allc = sorted(cos + extra)
    followers = r.sample(range(120, 60000), len(allc))
    d["companies"] = [{"id": i + 1, "name": n, "industry": r.choice(INDUSTRIES), "followers": f,
                       "about": f"{n} is a {r.choice(['fast-growing', 'global', 'family-owned', 'venture-backed'])} company."}
                      for i, (n, f) in enumerate(zip(allc, followers))]
    d["company_follows"] = [{"user_id": 1, "company_id": c} for c in r.sample(range(1, len(allc) + 1), 8)]
    d["verifications"] = security_mail(seed)["verifications"]
    return _chore(seed, d)


# ------------------------------------------------------------------------------- RecallBench v2 chore tier
SCHEMA_V2 += """
CREATE TABLE company_leaders(company_id INTEGER, user_id INTEGER, title TEXT, PRIMARY KEY(company_id, user_id));
"""
COFOUNDER_TITLES = ["Co-founder & CEO", "Co-founder & CTO", "Co-founder & CPO"]
EXEC_TITLES = ["COO", "CFO", "VP Sales", "Founding Engineer", "Chief of Staff", "Head of People"]
STAFF_HEADS = {"Engineering Manager": "Head of Engineering", "Sales Lead": "Head of Sales", "Marketing Manager": "Head of Marketing"}


def _chore(seed: int, d: dict) -> dict:
    """Chore-tier data: a leadership list for every company in the directory. Companies that already have people on
    LinkUp list their "Founder at ..." people as co-founders (plus sometimes a non-founder head of a team); the
    other ~40 directory companies get 2-3 co-founders and 1-2 other executives as new people (headline "CEO at X").
    A few of the new people are already connected with you or have a pending invitation with you. The new people
    never share a headline role with the older ones and at most two of them share a role and a city."""
    r = Random(f"network:{seed}:chore")
    staff = {}
    for u in d["users"]:
        staff.setdefault(u["company"], []).append(u)
    names = iter(unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 220,
                        {u["name"] for u in d["users"]} | {c["name"] for c in d["contacts"]}))
    cities, n_role = r.sample(CITIES, len(CITIES)), {}
    leaders, fresh = [], []
    for co in d["companies"]:
        if co["name"] in staff:
            people = staff[co["name"]]
            leaders += [{"company_id": co["id"], "user_id": u["id"], "title": "Co-founder"} for u in people
                        if u["id"] != 1 and u["headline"].startswith("Founder at ")]
            heads = [u for u in people if u["id"] != 1 and u["headline"].split(" at ")[0] in STAFF_HEADS]
            if heads and r.random() < 0.7:
                u = r.choice(heads)
                leaders.append({"company_id": co["id"], "user_id": u["id"], "title": STAFF_HEADS[u["headline"].split(" at ")[0]]})
            continue
        for title in COFOUNDER_TITLES[: r.randint(2, 3)] + r.sample(EXEC_TITLES, r.randint(1, 2)):
            role, name, uid = title.split(" & ")[-1], next(names), len(d["users"]) + 1
            n_role[role] = n_role.get(role, 0) + 1
            d["users"].append({"id": uid, "username": name.lower().replace(" ", "."), "password": PASSWORD, "name": name,
                               "headline": f"{role} at {co['name']}", "company": co["name"],
                               "city": cities[n_role[role] % len(cities)]})
            leaders.append({"company_id": co["id"], "user_id": uid, "title": title})
            fresh.append(uid)
    picked = r.sample(fresh, min(len(fresh), 22))
    d["connections"] += [{"a": 1, "b": b} for b in picked[:12]]
    d["conn_requests"] += [{"from_id": u, "to_id": 1, "note": "", "status": "pending", "created": "2026-11-30"} for u in picked[12:16]]
    d["conn_requests"] += [{"from_id": 1, "to_id": u, "note": "", "status": "pending", "created": "2026-12-01"} for u in picked[16:22]]
    d["company_leaders"] = leaders
    return d
