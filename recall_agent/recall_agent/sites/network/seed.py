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


# ------------------------------------------------------------------------------------------ RecallBench v3 (hard pool)
SCHEMA_V3 = """
CREATE TABLE v3_meta(secret TEXT, promo_budget INTEGER);
CREATE TABLE profile_meta(user_id INTEGER PRIMARY KEY, open_to_work INTEGER);
CREATE TABLE experience(id INTEGER PRIMARY KEY, user_id INTEGER, company TEXT, title TEXT, start TEXT, end TEXT);
CREATE TABLE skills(id INTEGER PRIMARY KEY, user_id INTEGER, name TEXT, pos INTEGER);
CREATE TABLE endorsements(skill_id INTEGER, endorser_id INTEGER, created TEXT, PRIMARY KEY(skill_id, endorser_id));
CREATE TABLE endorse_requests(id INTEGER PRIMARY KEY, from_id INTEGER, skill_id INTEGER, created TEXT, status TEXT);
CREATE TABLE connection_since(user_id INTEGER PRIMARY KEY, since TEXT);
CREATE TABLE profile_views(id INTEGER PRIMARY KEY, viewer_id INTEGER, viewed TEXT);
CREATE TABLE prefs(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE resumes(id INTEGER PRIMARY KEY, name TEXT, uploaded TEXT);
CREATE TABLE jobs(id INTEGER PRIMARY KEY, company_id INTEGER, title TEXT, role TEXT, level TEXT, city TEXT, workplace TEXT,
  salary_min INTEGER, salary_max INTEGER, years INTEGER, sponsorship INTEGER, posted TEXT, status TEXT, questions TEXT,
  recruiter_id INTEGER, priority INTEGER, panel TEXT, version INTEGER, promoted_until TEXT);
CREATE TABLE applications(id INTEGER PRIMARY KEY, job_id INTEGER, user_id INTEGER, status TEXT, stage TEXT, source TEXT,
  referrer_id INTEGER, created TEXT, years INTEGER, sponsorship INTEGER, salary INTEGER, answers TEXT, resume TEXT,
  reason TEXT, version INTEGER, start_date TEXT, end_date TEXT);
CREATE TABLE scorecards(id INTEGER PRIMARY KEY, application_id INTEGER, interviewer_id INTEGER, rating INTEGER,
  recommendation TEXT, submitted INTEGER, created TEXT);
CREATE TABLE slots(id INTEGER PRIMARY KEY, interviewer_id INTEGER, start TEXT, application_id INTEGER);
CREATE TABLE referral_requests(id INTEGER PRIMARY KEY, from_id INTEGER, job_id INTEGER, note TEXT, created TEXT, status TEXT);
CREATE TABLE referrals(id INTEGER PRIMARY KEY, job_id INTEGER, candidate_id INTEGER, referrer_id INTEGER, created TEXT);
CREATE TABLE promotions(id INTEGER PRIMARY KEY, job_id INTEGER, days INTEGER, cost INTEGER, created TEXT);
CREATE TABLE recruiters(user_id INTEGER PRIMARY KEY, office TEXT, joined TEXT);
CREATE TABLE no_poach(company_id INTEGER PRIMARY KEY);
CREATE TABLE groups(id INTEGER PRIMARY KEY, name TEXT UNIQUE, about TEXT, question TEXT, industries TEXT, version INTEGER);
CREATE TABLE group_members(group_id INTEGER, user_id INTEGER, role TEXT, status TEXT, joined TEXT, PRIMARY KEY(group_id, user_id));
CREATE TABLE group_requests(id INTEGER PRIMARY KEY, group_id INTEGER, user_id INTEGER, answer TEXT, created TEXT, status TEXT);
CREATE TABLE group_posts(id INTEGER PRIMARY KEY, group_id INTEGER, author_id INTEGER, body TEXT, created TEXT, status TEXT);
CREATE TABLE hosted_events(id INTEGER PRIMARY KEY, title TEXT UNIQUE, date TEXT, city TEXT, capacity INTEGER,
  competitors TEXT, version INTEGER);
CREATE TABLE registrations(id INTEGER PRIMARY KEY, event_id INTEGER, user_id INTEGER, status TEXT, created TEXT);
CREATE TABLE contact_meta(contact_id INTEGER PRIMARY KEY, added TEXT, bounced INTEGER);
CREATE TABLE talent_pools(id INTEGER PRIMARY KEY, name TEXT UNIQUE, created TEXT);
CREATE TABLE pool_members(pool_id INTEGER, user_id INTEGER, added TEXT, PRIMARY KEY(pool_id, user_id));
"""
TODAY3 = date(2026, 12, 4)  # the sim day
SKILLS = ["Python", "SQL", "Machine Learning", "Product Strategy", "Recruiting", "Sales", "UX Design", "Data Analysis",
          "Project Management", "Leadership", "Kubernetes", "Marketing", "Negotiation", "Public Speaking", "Java", "Figma"]
QUESTIONS = {"years_python": "How many years of Python experience do you have?",
             "years_sql": "How many years of SQL experience do you have?",
             "years_ml": "How many years of machine learning experience do you have?",
             "years_management": "How many years of people management experience do you have?",
             "sponsorship": "Will you now or in the future require visa sponsorship?",
             "notice_weeks": "What is your notice period, in weeks?",
             "salary": "What is your expected base salary (USD per year)?",
             "relocate": "Are you willing to relocate for this job?"}
YESNO_QUESTIONS = ("sponsorship", "relocate")
LEVELS = {"L3": "", "L4": "", "L5": "Senior ", "L6": "Staff "}
STAGES = ["Applied", "Phone Screen", "Interview", "Offer", "Hired", "Rejected", "Withdrawn"]
REJECT_REASONS = ["Work authorization", "Experience", "Compensation", "Interview", "Position filled", "Other"]
RECOMMENDATIONS = ["Strong no", "No", "Yes", "Strong yes"]
PROMO_RATES = {"L3": 15, "L4": 20, "L5": 30, "L6": 40}  # USD per day of promotion
BONUS = {"L3": 1000, "L4": 2000, "L5": 3000, "L6": 5000}
GROUP_TOPICS = ["Data Leaders", "Product Circle", "Design Guild", "Climate Builders", "Fintech Founders", "Health Tech Forum",
                "Logistics Network", "Media Makers"]
GROUP_QUESTION = "What do you work on, and what do you hope to get from the group?"
ANSWERS = ["I lead a small analytics team and want to learn from peers.", "Building data products; here for best practices.",
           "I run growth experiments and want feedback.", "Hiring for my team and keen to meet people.",
           "Working on ML infrastructure, looking for a community.", "Product design in healthcare; curious about others' work."]
CLEAN_POSTS = ["What metrics do you track for onboarding?", "Sharing our lessons from migrating to a new warehouse.",
               "Anyone at the meetup in {city} next week?", "How do you run design critiques remotely?",
               "Book recommendation: a great read on team topologies.", "We just shipped our Q4 roadmap review, AMA."]
LINK_POSTS = ["New blog post on our data stack: https://blog.{dom}.com/stack", "Slides from my talk: https://slides.{dom}.io/q4",
              "Our open-source tool is out, try it: https://github.com/{dom}/kit"]
PROMO_POSTS = ["Use promo code GROW20 for 20% off our analytics course!", "DM me for a discount on our consulting package.",
               "Limited discount this week on our hiring toolkit."]
EVENT_NAMES = ["Data Breakfast", "Product Night", "Design Jam", "Founders Dinner", "Hiring Mixer", "AI Roundtable", "Ops Summit"]


def _iso(x: date) -> str:
    return x.isoformat()


def _between(r, a: date, b: date) -> date:
    return a + timedelta(days=r.randint(0, (b - a).days))


def extend_v3(seed: int, d: dict) -> dict:
    """v3 data on top of v2 (the hard candidate pool, tasks/v3/network.py): you are the Head of Talent at your company
    (recruiting team, postings, applicants, scorecards, interview slots, referral requests and bonuses, a promotion
    budget), a job seeker (job board, Easy Apply drafts, preferences), a group admin (requests, moderation queue), an
    event host (capacity, waitlists), plus profiles (experience, skills, endorsement requests, open to work), dated
    connections, profile views, sent invitations, contact duplicates and talent pools."""
    r = Random(f"network:{seed}:v3")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 3}]
    cos = {c["name"]: c for c in d["companies"]}
    me = d["users"][0]
    my_co = me["company"]
    me["headline"] = f"Head of Talent at {my_co}"
    d["v3_meta"] = [{"secret": f"{r.getrandbits(64):016x}", "promo_budget": r.choice([1500, 1800, 2000, 2400])}]
    names = iter(unique(r, lambda: f"{r.choice(FIRST)} {r.choice(LAST)}", 40,
                        {u["name"] for u in d["users"]} | {c["name"] for c in d["contacts"]}))
    # -- recruiting team: 6 recruiters in 3 offices (you are the lead, in your own city)
    offices = r.sample([c for c in CITIES if c != me["city"]], 3)
    d["recruiters"] = [{"user_id": 1, "office": me["city"], "joined": "2021-06-01"}]
    for k in range(6):
        n, uid = next(names), len(d["users"]) + 1
        d["users"].append({"id": uid, "username": n.lower().replace(" ", "."), "password": PASSWORD, "name": n,
                           "headline": f"Recruiter at {my_co}", "company": my_co, "city": offices[k % 3]})
        d["recruiters"].append({"user_id": uid, "office": offices[k % 3], "joined": _iso(date(2022, 1, 10) + timedelta(days=97 * k + r.randint(0, 60)))})
    team = [x["user_id"] for x in d["recruiters"]]
    users = d["users"]
    people = [u for u in users if u["id"] != 1 and u["company"] != my_co]
    staff = [u for u in users if u["id"] != 1 and u["company"] == my_co]
    # -- profiles: experience (current + 0-2 past), skills, open to work
    exp, skills = [], []
    comp_names = sorted(cos)
    for u in users:
        role = u["headline"].split(" at ")[0]
        if u["id"] == 1:
            past = r.sample([c for c in comp_names if c != my_co], 2)
            exp += [{"user_id": 1, "company": past[0], "title": "Recruiter", "start": "2016-03-01", "end": "2019-02-28"},
                    {"user_id": 1, "company": past[1], "title": "Senior Recruiter", "start": "2019-03-01", "end": "2021-05-31"},
                    {"user_id": 1, "company": my_co, "title": "Head of Talent", "start": "2021-06-01", "end": ""}]
            continue
        start = _between(r, date(2014, 1, 1), date(2025, 6, 1)).replace(day=1)
        exp.append({"user_id": u["id"], "company": u["company"], "title": role, "start": _iso(start), "end": ""})
        end = start - timedelta(days=1)
        for _ in range(r.randint(0, 2)):
            s = (end - timedelta(days=r.randint(400, 1600))).replace(day=1)
            exp.append({"user_id": u["id"], "company": r.choice(comp_names), "title": role if r.random() < 0.6 else r.choice(ROLES),
                        "start": _iso(s), "end": _iso(end)})
            end = s - timedelta(days=1)
    for u in users:
        for k, s in enumerate(r.sample(SKILLS, 6 if u["id"] == 1 else r.randint(3, 5))):
            skills.append({"user_id": u["id"], "name": s, "pos": k + 1})
    d["profile_meta"] = [{"user_id": u["id"], "open_to_work": int(r.random() < 0.35)} for u in users if u["id"] != 1]
    # -- connections get a "connected on" date; ~half of them over 90 days ago
    mine = sorted({c["b"] for c in d["connections"] if c["a"] == 1} | {c["a"] for c in d["connections"] if c["b"] == 1})
    d["connection_since"] = [{"user_id": u, "since": _iso(_between(r, date(2023, 1, 1), date(2026, 12, 1)))} for u in mine]
    # -- endorsement requests to you (last 60 days): requesters with and without overlapping tenure at your companies
    my_exp = [e for e in exp if e["user_id"] == 1]
    my_skills = [s["name"] for s in skills if s["user_id"] == 1]
    req_people = r.sample(people, 60)
    reqs = []
    for k, u in enumerate(req_people):
        kind = k % 4  # 0: overlapping tenure, 1: same company but not at the same time, 2: overlap, 3: never worked together
        e = my_exp[k % 3]
        es, ee = date.fromisoformat(e["start"]), date.fromisoformat(e["end"] or _iso(TODAY3))
        if kind in (0, 2):
            s = _between(r, es - timedelta(days=700), ee - timedelta(days=200)).replace(day=1)
            exp.append({"user_id": u["id"], "company": e["company"], "title": u["headline"].split(" at ")[0],
                        "start": _iso(s), "end": _iso(min(ee, s + timedelta(days=r.randint(300, 900))))})
        elif kind == 1 and e["end"]:
            s = (ee + timedelta(days=r.randint(30, 300))).replace(day=1)
            exp.append({"user_id": u["id"], "company": e["company"], "title": u["headline"].split(" at ")[0],
                        "start": _iso(s), "end": _iso(s + timedelta(days=r.randint(200, 500)))})
        elif kind == 1:
            s = (es - timedelta(days=r.randint(900, 1500))).replace(day=1)
            exp.append({"user_id": u["id"], "company": e["company"], "title": u["headline"].split(" at ")[0],
                        "start": _iso(s), "end": _iso(es - timedelta(days=r.randint(40, 300)))})
        theirs = [s for s in skills if s["user_id"] == u["id"]]
        shared = [s for s in theirs if s["name"] in my_skills]
        pick = r.choice(shared if shared and r.random() < 0.7 else theirs)
        reqs.append((u["id"], pick, _iso(TODAY3 - timedelta(days=r.randint(1, 60)))))
    exp.sort(key=lambda e: (e["user_id"], e["start"]))
    d["experience"] = [{"id": i + 1, **e} for i, e in enumerate(exp)]
    d["skills"] = [{"id": i + 1, **s} for i, s in enumerate(skills)]
    sid = {(s["user_id"], s["name"]): i + 1 for i, s in enumerate(skills)}
    reqs.sort(key=lambda x: x[2])
    d["endorse_requests"] = [{"id": i + 1, "from_id": u, "skill_id": sid[(u, s["name"])], "created": c, "status": "pending"}
                             for i, (u, s, c) in enumerate(reqs)]
    d["endorsements"] = [{"skill_id": sid[(u, s["name"])], "endorser_id": 1, "created": "2026-09-01"}
                         for u, s, _ in r.sample(reqs, 6)]
    d["endorsements"] += [{"skill_id": sid[(1, s)], "endorser_id": u["id"], "created": "2026-08-15"} for s in my_skills[:3]
                          for u in r.sample(people, 3)]
    # -- profile views (last 60 days)
    d["profile_views"] = [{"id": i + 1, "viewer_id": u["id"], "viewed": _iso(TODAY3 - timedelta(days=r.randint(0, 60)))}
                          for i, u in enumerate(r.sample(people, 70))]
    d["profile_views"].sort(key=lambda x: x["viewed"], reverse=True)
    for i, x in enumerate(d["profile_views"]):
        x["id"] = i + 1
    # -- sent invitations: 90 more pending ones from you, Aug 20 - Dec 3
    busy = set(mine) | {1} | {x["from_id"] for x in d["conn_requests"]} | {x["to_id"] for x in d["conn_requests"]}
    viewers = [x["viewer_id"] for x in d["profile_views"]]
    free = [u for u in people if u["id"] not in busy]
    sent = r.sample([u for u in free if u["id"] in viewers], 30) + r.sample([u for u in free if u["id"] not in viewers], 60)
    for u in sent:
        d["conn_requests"].append({"from_id": 1, "to_id": u["id"], "note": "", "status": "pending",
                                   "created": _iso(_between(r, date(2026, 8, 20), date(2026, 12, 3)))})
    # -- job seeker side: preferences, resumes, a job board
    my_cities = r.sample([c for c in CITIES if c not in offices], 2)
    blocked = r.choice(INDUSTRIES)
    prefs = {"cities": ",".join(my_cities), "min_salary": str(r.choice(range(110000, 165000, 5000))),
             "blocked_industry": blocked, "sponsorship": "Yes", "relocate": "No", "notice_weeks": str(r.randint(2, 8)),
             "years_python": str(r.randint(3, 9)), "years_sql": str(r.randint(2, 8)), "years_ml": str(r.randint(1, 5)),
             "years_management": str(r.randint(0, 4))}
    d["prefs"] = [{"key": k, "value": v} for k, v in prefs.items()]
    d["resumes"] = [{"id": i + 1, "name": n, "uploaded": u} for i, (n, u) in enumerate(
        [("Resume 2026 - general", "2026-09-02"), ("Resume 2026 - data", "2026-10-14"), ("Resume 2025", "2025-11-30"),
         ("CV - leadership", "2026-07-21")])]
    jobs = []
    others = [c for c in d["companies"] if c["name"] != my_co]
    for _ in range(230):
        co, role, lvl = r.choice(others), r.choice(ROLES), r.choice(list(LEVELS))
        wp = r.choices(["Remote", "Hybrid", "On-site"], [3, 3, 4])[0]
        city = "Remote" if wp == "Remote" else (r.choice(my_cities) if r.random() < 0.45 else r.choice(CITIES))
        lo = r.choice(range(80000, 190000, 5000))
        jobs.append({"company_id": co["id"], "title": f"{LEVELS[lvl]}{role}", "role": role, "level": lvl, "city": city,
                     "workplace": wp, "salary_min": lo, "salary_max": lo + r.choice(range(15000, 65000, 5000)),
                     "years": r.randint(1, 8), "sponsorship": int(r.random() < 0.55),
                     "posted": _iso(_between(r, date(2026, 10, 1), date(2026, 12, 3))),
                     "status": "open" if r.random() < 0.85 else "closed",
                     "questions": ",".join(r.sample(list(QUESTIONS), r.randint(2, 4))), "recruiter_id": None,
                     "priority": None, "panel": "", "version": 1, "promoted_until": ""})
    # -- your company's postings: 6 of yours, 4-6 per teammate; priority 1 (highest) .. n; panel of 2-3 interviewers
    interviewers = [u for u in staff if u["id"] not in team]
    if len(interviewers) < 6:
        for _ in range(6 - len(interviewers)):
            n, uid = next(names), len(d["users"]) + 1
            u = {"id": uid, "username": n.lower().replace(" ", "."), "password": PASSWORD, "name": n,
                 "headline": f"{r.choice(['Software Engineer', 'Product Manager', 'Data Scientist'])} at {my_co}", "company": my_co,
                 "city": me["city"]}
            d["users"].append(u)
            interviewers.append(u)
    my_jobs = []
    for rec in team:
        for _ in range(6 if rec == 1 else r.randint(4, 6)):
            role, lvl = r.choice(ROLES), r.choice(list(LEVELS))
            office = next(x["office"] for x in d["recruiters"] if x["user_id"] == rec)
            city = office if r.random() < 0.7 else r.choice([o for o in offices + [me["city"]]] + ["Remote"])
            lo = r.choice(range(90000, 180000, 5000))
            my_jobs.append({"company_id": cos[my_co]["id"], "title": f"{LEVELS[lvl]}{role}", "role": role, "level": lvl,
                            "city": city, "workplace": "Remote" if city == "Remote" else r.choice(["Hybrid", "On-site"]),
                            "salary_min": lo, "salary_max": lo + r.choice(range(20000, 50000, 5000)), "years": r.randint(2, 7),
                            "sponsorship": int(r.random() < 0.5), "posted": _iso(_between(r, date(2026, 9, 1), date(2026, 11, 25))),
                            "status": "open", "questions": ",".join(r.sample(list(QUESTIONS), 3)), "recruiter_id": rec,
                            "priority": 0, "panel": ",".join(str(u["id"]) for u in r.sample(interviewers, r.randint(2, 3))),
                            "version": r.randint(1, 4), "promoted_until": ""})
    for k, j in enumerate(r.sample(my_jobs, len(my_jobs))):
        j["priority"] = k + 1
    closed = []  # past postings of your company: where this year's hires came from
    for _ in range(14):
        lvl = r.choice(list(LEVELS))
        role = r.choice(ROLES)
        closed.append({"company_id": cos[my_co]["id"], "title": f"{LEVELS[lvl]}{role}", "role": role, "level": lvl,
                       "city": r.choice(offices), "workplace": "Hybrid", "salary_min": 100000, "salary_max": 140000,
                       "years": r.randint(2, 6), "sponsorship": 0, "posted": _iso(_between(r, date(2025, 11, 1), date(2026, 7, 1))),
                       "status": "closed", "questions": "years_sql,notice_weeks", "recruiter_id": r.choice(team),
                       "priority": None, "panel": "", "version": 3, "promoted_until": ""})
    alljobs = jobs + my_jobs + closed
    r.shuffle(alljobs)
    for i, j in enumerate(alljobs):
        j["id"] = i + 1
    d["jobs"] = alljobs
    open_mine = [j for j in my_jobs]
    for j in r.sample([j for j in open_mine if j["recruiter_id"] == 1], 2):  # two already promoted this month
        j["promoted_until"] = _iso(TODAY3 + timedelta(days=r.randint(3, 12)))
    apps = []
    # your own applications (job seeker): 8 submitted over Aug-Nov, 2 drafts on open jobs
    open_jobs = [j for j in jobs if j["status"] == "open"]
    for j in r.sample([j for j in jobs if j["status"] == "closed"] + r.sample(open_jobs, 4), 8):
        apps.append({"job_id": j["id"], "user_id": 1, "status": "submitted", "stage": "Applied", "source": "applied",
                     "created": _iso(_between(r, date(2026, 8, 1), date(2026, 11, 30))), "resume": r.choice(d["resumes"])["name"],
                     "answers": "{}", "version": 2})
    for j in r.sample([j for j in open_jobs if j["sponsorship"] and j["workplace"] == "Remote"] or open_jobs, 2):
        apps.append({"job_id": j["id"], "user_id": 1, "status": "draft", "stage": "", "source": "applied",
                     "created": _iso(_between(r, date(2026, 11, 1), date(2026, 12, 2))), "resume": "", "answers": "{}", "version": 1})
    # applicants to your company's open postings
    cand_pool = [u for u in people]
    referrers = [u["id"] for u in staff]
    for j in my_jobs:
        n = r.randint(14, 30) if j["recruiter_id"] == 1 else r.randint(3, 22)
        for u in r.sample(cand_pool, n):
            created = _between(r, date.fromisoformat(j["posted"]), date(2026, 12, 3))
            stage = r.choices(STAGES, [42, 16, 18, 5, 0, 14, 5])[0]
            src = r.choices(["applied", "referral", "sourced"], [70, 18, 12])[0]
            apps.append({"job_id": j["id"], "user_id": u["id"], "status": "submitted", "stage": stage, "source": src,
                         "referrer_id": r.choice(referrers) if src == "referral" else None, "created": _iso(created),
                         "years": max(0, j["years"] + r.choice([-3, -2, -1, -1, 0, 0, 1, 1, 2, 3, 4])),
                         "sponsorship": int(r.random() < 0.3),
                         "salary": int(round(r.uniform(j["salary_min"] * 0.9, j["salary_max"] * 1.25), -3)),
                         "reason": r.choice(REJECT_REASONS[:3]) if stage == "Rejected" else "", "version": r.randint(1, 3),
                         "answers": "{}", "resume": ""})
    # this year's hires from the closed postings (referral bonus data)
    for j in closed:
        for u in r.sample(cand_pool, r.randint(2, 4)):
            start = _between(r, date(2026, 1, 5), date(2026, 11, 2))
            src = "referral" if r.random() < 0.7 else "applied"
            ref = (j["recruiter_id"] if r.random() < 0.15 else r.choice(referrers)) if src == "referral" else None
            end = _iso(start + timedelta(days=r.randint(20, 85))) if r.random() < 0.15 else ""
            apps.append({"job_id": j["id"], "user_id": u["id"], "status": "submitted", "stage": "Hired", "source": src,
                         "referrer_id": ref, "created": _iso(start - timedelta(days=r.randint(30, 70))), "years": j["years"],
                         "sponsorship": 0, "salary": 120000, "reason": "", "version": 5, "answers": "{}", "resume": "",
                         "start_date": _iso(start), "end_date": end})
    for i, a in enumerate(apps):
        a.setdefault("referrer_id", None)
        a.setdefault("years", None)
        a.setdefault("sponsorship", None)
        a.setdefault("salary", None)
        a.setdefault("reason", "")
        a.setdefault("start_date", "")
        a.setdefault("end_date", "")
        a["id"] = i + 1
    d["applications"] = apps
    jid = {j["id"]: j for j in alljobs}
    # boomerangs: a few hires once worked at your company (their Experience shows it)
    for a in apps:
        if a["stage"] == "Hired" and r.random() < 0.2:
            s = date.fromisoformat(a["start_date"]) - timedelta(days=r.randint(500, 1500))
            d["experience"].append({"id": len(d["experience"]) + 1, "user_id": a["user_id"], "company": my_co,
                                    "title": jid[a["job_id"]]["role"], "start": _iso(s.replace(day=1)),
                                    "end": _iso(s + timedelta(days=r.randint(200, 400)))})
    # referrals: for referral-sourced applications (some made after the candidate had already applied)
    refs = []
    for a in apps:
        if a["source"] == "referral" and a["user_id"] != 1:
            late = r.random() < 0.2
            c = date.fromisoformat(a["created"]) + (timedelta(days=r.randint(1, 20)) if late else -timedelta(days=r.randint(0, 10)))
            refs.append({"job_id": a["job_id"], "candidate_id": a["user_id"], "referrer_id": a["referrer_id"], "created": _iso(min(c, TODAY3))})
    # your own referrals this month (quota) on your company's open postings
    for j in r.sample(my_jobs, 8):
        for u in r.sample(cand_pool, r.randint(1, 2)):
            refs.append({"job_id": j["id"], "candidate_id": u["id"], "referrer_id": 1,
                         "created": _iso(_between(r, date(2026, 12, 1), date(2026, 12, 3)))})
    d["referrals"] = [{"id": i + 1, **x} for i, x in enumerate(refs)]
    # scorecards for applications in Interview (0-4 each; some drafts)
    cards = []
    for a in apps:
        if a["stage"] == "Interview" and a["user_id"] != 1:
            j = jid[a["job_id"]]
            panel = [int(x) for x in j["panel"].split(",") if x]
            base = r.choice([1.5, 2.2, 2.8, 3.2, 3.6])
            for iv in r.sample(panel + team[1:2], r.randint(0, min(4, len(panel) + 1))):
                rating = max(1, min(4, round(base + r.uniform(-0.9, 0.9))))
                rec = RECOMMENDATIONS[rating - 1] if r.random() < 0.85 else RECOMMENDATIONS[max(0, rating - 2)]
                cards.append({"application_id": a["id"], "interviewer_id": iv, "rating": rating, "recommendation": rec,
                              "submitted": int(r.random() < 0.85), "created": _iso(_between(r, date(2026, 11, 1), date(2026, 12, 3)))})
    d["scorecards"] = [{"id": i + 1, **c} for i, c in enumerate(cards)]
    # interview slots: every interviewer of a panel, Dec 7-11, 9:00-16:00 hourly; ~35% already booked
    slots = []
    panel_people = sorted({int(x) for j in my_jobs for x in j["panel"].split(",") if x})
    for iv in panel_people:
        for day in range(7, 12):
            for h in r.sample(range(9, 17), 4):
                slots.append({"interviewer_id": iv, "start": f"2026-12-{day:02d} {h:02d}:00",
                              "application_id": 0 if r.random() < 0.35 else None})
    slots.sort(key=lambda s: (s["start"], s["interviewer_id"]))
    busy_apps = [a["id"] for a in apps if a["stage"] in ("Interview", "Offer")]
    for i, s in enumerate(slots):
        s["id"] = i + 1
        if s["application_id"] == 0:
            s["application_id"] = r.choice(busy_apps)
    d["slots"] = slots
    # referral requests to you (last 30 days)
    rr = []
    for u in r.sample([u for u in people], 40):
        j = r.choice(my_jobs + r.sample(closed, 2))
        rr.append({"from_id": u["id"], "job_id": j["id"], "note": f"Hi! Could you refer me for the {j['title']} role?",
                   "created": _iso(TODAY3 - timedelta(days=r.randint(1, 30))), "status": "pending"})
    # a third of the requesters are your connections; make some of them recent, some old
    conn_ids = set(mine)
    for x in rr[: 2 * len(rr) // 3]:
        if x["from_id"] not in conn_ids:
            d["connections"].append({"a": 1, "b": x["from_id"]})
            d["connection_since"].append({"user_id": x["from_id"], "since": _iso(_between(r, date(2025, 1, 1), date(2026, 11, 20)))})
            conn_ids.add(x["from_id"])
    for x in rr[:6]:  # some requesters have already applied to the posting themselves
        j = jid[x["job_id"]]
        if j["status"] == "open":
            apps.append({"id": len(apps) + 1, "job_id": j["id"], "user_id": x["from_id"], "status": "submitted", "stage": "Applied",
                         "source": "applied", "referrer_id": None, "created": x["created"], "years": j["years"], "sponsorship": 0,
                         "salary": j["salary_max"], "reason": "", "version": 1, "answers": "{}", "resume": "", "start_date": "",
                         "end_date": ""})
    rr.sort(key=lambda x: (x["created"], x["from_id"]))
    d["referral_requests"] = [{"id": i + 1, **x} for i, x in enumerate(rr)]
    d["promotions"] = [{"id": i + 1, "job_id": j["id"], "days": 10, "cost": 10 * PROMO_RATES[j["level"]], "created": "2026-12-01"}
                       for i, j in enumerate(x for x in my_jobs if x["promoted_until"])]
    d["no_poach"] = [{"company_id": c["id"]} for c in r.sample(others, 6)]
    # -- groups you admin (6) with membership requests and a moderation queue
    groups, gm, greq, gposts = [], [], [], []
    inds = sorted(set(INDUSTRIES))
    for gi, topic in enumerate(r.sample(GROUP_TOPICS, 6)):
        gid = gi + 1
        gi_inds = r.sample(inds, 2)
        groups.append({"id": gid, "name": f"{topic} {r.choice(CITIES)}", "about": f"A peer group for {topic.lower()}.",
                       "question": GROUP_QUESTION, "industries": ",".join(gi_inds), "version": r.randint(1, 5)})
        admins = [1] + [u["id"] for u in r.sample(people, 2)]
        members = r.sample(people, 30)
        for u in admins:
            gm.append({"group_id": gid, "user_id": u, "role": "admin", "status": "active", "joined": "2025-02-01"})
        for u in members:
            if u["id"] not in admins:
                gm.append({"group_id": gid, "user_id": u["id"], "role": "member", "status": "active",
                           "joined": _iso(_between(r, date(2025, 3, 1), date(2026, 11, 1)))})
        banned = r.sample([u for u in people if u not in members and u["id"] not in admins], 3)
        gm += [{"group_id": gid, "user_id": u["id"], "role": "member", "status": "banned", "joined": "2025-06-01"} for u in banned]
        in_group = {x["user_id"] for x in gm if x["group_id"] == gid}
        reqp = r.sample([u for u in people if u["id"] not in in_group], 14) + r.sample(banned, 1)
        for u in reqp:
            greq.append({"group_id": gid, "user_id": u["id"], "answer": "" if r.random() < 0.15 else r.choice(ANSWERS),
                         "created": _iso(TODAY3 - timedelta(days=r.randint(0, 25))), "status": "pending"})
        # posting history: removed posts give members strikes; the queue holds new posts
        active = [x["user_id"] for x in gm if x["group_id"] == gid and x["status"] == "active"]
        strikers = r.sample([u for u in active if u not in admins], 4)
        for k, u in enumerate(strikers):
            for _ in range([2, 2, 1, 1][k]):
                gposts.append({"group_id": gid, "author_id": u, "body": r.choice(PROMO_POSTS), "status": "removed",
                               "created": _iso(_between(r, date(2026, 6, 1), date(2026, 11, 1)))})
        for u in r.sample(active, 12):
            gposts.append({"group_id": gid, "author_id": u, "body": r.choice(CLEAN_POSTS).format(city=r.choice(CITIES)),
                           "status": "published", "created": _iso(_between(r, date(2026, 6, 1), date(2026, 11, 20)))})
        queue = [(strikers[0], "promo"), (strikers[1], "clean"), (strikers[2], "promo"), (strikers[2], "link"),
                 (strikers[3], "link"), (admins[1], "link")]
        queue += [(u, r.choice(["clean", "clean", "clean", "link", "promo"])) for u in r.sample([u for u in active if u not in strikers], 8)]
        r.shuffle(queue)
        for u, kind in queue:
            dom = r.choice(WORDS)
            body = {"clean": r.choice(CLEAN_POSTS).format(city=r.choice(CITIES)), "promo": r.choice(PROMO_POSTS),
                    "link": r.choice(LINK_POSTS).format(dom=dom)}[kind]
            gposts.append({"group_id": gid, "author_id": u, "body": body, "status": "pending",
                           "created": _iso(TODAY3 - timedelta(days=r.randint(0, 6)))})
    d["groups"] = groups
    d["group_members"] = gm
    greq.sort(key=lambda x: (x["group_id"], x["created"]))
    d["group_requests"] = [{"id": i + 1, **x} for i, x in enumerate(greq)]
    gposts.sort(key=lambda x: (x["group_id"], x["created"]))
    d["group_posts"] = [{"id": i + 1, **x} for i, x in enumerate(gposts)]
    # -- events you host: capacity, registrations, cancellations, waitlist
    evs, regs = [], []
    conn_list = sorted(conn_ids)
    for ei, nm in enumerate(r.sample(EVENT_NAMES, 6)):
        eid = ei + 1
        cap = r.randint(12, 24)
        comp = r.sample(others, 2)
        evs.append({"id": eid, "title": f"{nm} {r.choice(offices)}", "date": _iso(TODAY3 + timedelta(days=r.randint(5, 40))),
                    "city": r.choice(offices), "capacity": cap, "competitors": ",".join(c["name"] for c in comp),
                    "version": r.randint(1, 6)})
        n_reg = cap - r.randint(3, 7)
        pool = r.sample(people, n_reg + 6 + 14)
        t0 = date(2026, 10, 15)
        for k, u in enumerate(pool[:n_reg]):
            regs.append({"event_id": eid, "user_id": u["id"], "status": "registered", "created": _iso(t0 + timedelta(days=k % 20))})
        for u in pool[n_reg:n_reg + 6]:
            regs.append({"event_id": eid, "user_id": u["id"], "status": "cancelled", "created": _iso(t0 + timedelta(days=r.randint(0, 20)))})
        wl = pool[n_reg + 6:]
        wl = [x for x in wl]
        # some waitlisters are your connections, some work at a competitor
        for k, u in enumerate(wl):
            if k % 5 == 1 and u["id"] not in conn_ids:
                d["connections"].append({"a": 1, "b": u["id"]})
                d["connection_since"].append({"user_id": u["id"], "since": _iso(_between(r, date(2024, 1, 1), date(2026, 11, 1)))})
                conn_ids.add(u["id"])
        stamps = sorted(r.sample(range(0, 40 * 24 * 60, 7), len(wl)))
        for k, (u, m) in enumerate(zip(wl, stamps)):
            cid = comp[k % 2]["id"] if k % 6 == 3 else None
            uid = u["id"]
            if cid:  # a waitlister from a competitor: a new person working there
                n = next(names)
                uid = len(d["users"]) + 1
                d["users"].append({"id": uid, "username": n.lower().replace(" ", "."), "password": PASSWORD, "name": n,
                                   "headline": f"{r.choice(ROLES)} at {comp[k % 2]['name']}", "company": comp[k % 2]["name"],
                                   "city": r.choice(CITIES)})
                d["profile_meta"].append({"user_id": uid, "open_to_work": 0})
            ts = date(2026, 11, 1) + timedelta(minutes=m)
            regs.append({"event_id": eid, "user_id": uid, "status": "waitlist",
                         "created": f"{_iso(ts)} {m // 60 % 24:02d}:{m % 60:02d}"})
    for x in regs:
        if len(x["created"]) == 10:
            x["created"] += " 12:00"
    regs.sort(key=lambda x: (x["event_id"], x["created"]))
    d["hosted_events"] = evs
    d["registrations"] = [{"id": i + 1, **x} for i, x in enumerate(regs)]
    # -- contacts: added date, bounced emails, and 16 duplicates (same name + same phone in another format) + look-alikes
    cts = d["contacts"]
    for i, c in enumerate(cts):
        c.setdefault("id", i + 1)
    meta = [{"contact_id": c["id"], "added": _iso(_between(r, date(2023, 1, 1), date(2026, 6, 30))), "bounced": 0} for c in cts]
    n0 = len(cts)
    for k, c in enumerate(r.sample(cts, 24)):
        digits = "".join(ch for ch in c["phone"] if ch.isdigit())
        if k < 16:  # a duplicate: same person, phone written differently, other email
            ph = r.choice([f"({digits[1:4]}) 555-{digits[-4:]}", f"+1{digits[1:]}", f"{digits[1:4]}.555.{digits[-4:]}"])
            first, last = c["name"].split()
            em = r.choice([f"{first.lower()}.{last.lower()}@{c['company'].split()[0].lower()}.com", f"{first.lower()}{r.randint(1, 99)}@mailbox.io"])
            bounced_new = r.random() < 0.5
        else:  # a look-alike: same name, another person (other phone)
            ph = f"+1 {r.randint(201, 989)}-555-{r.randint(0, 9999):04d}"
            em = f"{c['name'].split()[0].lower()}@{r.choice(WORDS)}.org"
            bounced_new = False
        cts.append({"id": n0 + k + 1, "owner_id": 1, "name": c["name"], "email": em, "phone": ph, "company": c["company"],
                    "tag": r.choice(["lead", "customer", "partner", "investor"])})
        old = next(m for m in meta if m["contact_id"] == c["id"])
        older = k < 16 and r.random() < 0.4  # the copy you added first is sometimes the newer-looking one
        added = _between(r, date(2022, 1, 1), date(2022, 12, 31)) if older else _between(r, date(2026, 7, 1), date(2026, 11, 30))
        meta.append({"contact_id": n0 + k + 1, "added": _iso(added), "bounced": int(bounced_new)})
        if k < 16 and not bounced_new:
            old["bounced"] = 1
    d["contact_meta"] = meta
    # -- talent pools
    d["talent_pools"] = [{"id": i + 1, "name": n, "created": c} for i, (n, c) in enumerate(
        [("Q1 Engineering pipeline", "2026-09-10"), ("Design bench", "2026-10-02"), ("Leadership hires", "2026-08-21"),
         ("Data team 2027", "2026-11-05"), ("Sales expansion", "2026-11-18")])]
    d["pool_members"] = [{"pool_id": p, "user_id": u["id"], "added": _iso(_between(r, date(2026, 8, 1), date(2026, 12, 1)))}
                         for p in range(1, 6) for u in r.sample(people, 12)]
    # -- scorecard revisions and shadow interviewers (own Random so every row above is unchanged): an interviewer
    #    sometimes re-submits after the debrief (the newest one counts), and a colleague shadowing the loop (not on the
    #    posting's panel) sometimes leaves a scorecard (it does not count; see the hiring playbook)
    r3 = Random(f"network:{seed}:v3:cards")
    jobs_by_id = {j["id"]: j for j in d["jobs"]}
    extra = []
    for a in d["applications"]:
        if a["stage"] != "Interview" or a["user_id"] == 1:
            continue
        panel = {int(x) for x in jobs_by_id[a["job_id"]]["panel"].split(",") if x}
        sub = [c for c in d["scorecards"] if c["application_id"] == a["id"] and c["submitted"] and c["interviewer_id"] in panel
               and c["created"] < "2026-12-03"]
        if sub and r3.random() < 0.45:
            c0 = r3.choice(sub)
            rating = r3.choice([x for x in (1, 2, 3, 4) if abs(x - c0["rating"]) >= 1])
            extra.append({"application_id": a["id"], "interviewer_id": c0["interviewer_id"], "rating": rating,
                          "recommendation": RECOMMENDATIONS[rating - 1], "submitted": 1,
                          "created": _iso(min(date.fromisoformat(c0["created"]) + timedelta(days=r3.randint(1, 5)), date(2026, 12, 3)))})
        if r3.random() < 0.4:
            shadow = r3.choice([u for u in interviewers if u["id"] not in panel] or [u for u in staff if u["id"] not in panel])
            rating = r3.choice([1, 1, 2, 3, 4, 4])
            extra.append({"application_id": a["id"], "interviewer_id": shadow["id"], "rating": rating,
                          "recommendation": RECOMMENDATIONS[rating - 1], "submitted": 1,
                          "created": _iso(_between(r3, date(2026, 11, 1), date(2026, 12, 3)))})
    n0 = len(d["scorecards"])
    d["scorecards"] += [{"id": n0 + i + 1, **c} for i, c in enumerate(extra)]
    # -- a third copy of some duplicated contacts (imported again from a phone, number written yet another way)
    r4 = Random(f"network:{seed}:v3:contacts3")
    by = {}
    for c in d["contacts"]:
        by.setdefault((c["name"], c["company"]), []).append(c)
    dig = lambda p: "".join(ch for ch in p if ch.isdigit())[-10:]
    dups = [cs for cs in by.values() if len(cs) == 2 and dig(cs[0]["phone"]) == dig(cs[1]["phone"])]
    n0 = max(c["id"] for c in d["contacts"])
    for k, cs in enumerate(r4.sample(dups, min(7, len(dups)))):
        digits = dig(cs[0]["phone"])
        first, last = cs[0]["name"].split()
        d["contacts"].append({"id": n0 + k + 1, "owner_id": 1, "name": cs[0]["name"],
                              "email": r4.choice([f"{first[0].lower()}.{last.lower()}@{r4.choice(['gmail.com', 'outlook.com', 'proton.me'])}",
                                                  f"{last.lower()}.{first.lower()}@mailbox.io"]),
                              "phone": r4.choice([f"1-{digits[:3]}-555-{digits[-4:]}", f"+1 ({digits[:3]}) 555 {digits[-4:]}",
                                                  f"001 {digits[:3]} 555 {digits[-4:]}"]),
                              "company": cs[0]["company"], "tag": r4.choice(["lead", "customer", "partner", "investor"])})
        added = _between(r4, date(2021, 6, 1), date(2026, 11, 30))
        d["contact_meta"].append({"contact_id": n0 + k + 1, "added": _iso(added), "bounced": int(r4.random() < 0.5)})
    _scale_v3(seed, d)
    return d


BIG_EVENTS = ["Talent Summit", "Data Conference", "Product Festival", "Hiring Expo", "Founders Forum"]


def _scale_v3(seed: int, d: dict) -> None:
    """The v3 scale-up (ops/audit/tasks/v3-scale-network.md): more rows of the kinds above, so the hard tasks have 15-60
    items each. Every block has its own Random and only appends rows (new rows get the next ids), so every row built
    above keeps its values and its id:
      - job board: 600 more postings at other companies;
      - this year's hires: 24 more closed postings of your company with 2-4 hires each (+ their referrals, rehires);
      - referral requests: 100 more (last 30 days), most of them for a few popular postings;
      - endorsement requests: 120 more (last 60 days), mostly from people you worked with;
      - groups: 40 more members and 30 more membership requests per group, a longer moderation queue (+28 posts, with
        4 more members who had posts removed before);
      - hosted events: 3 large events (capacity 90-140) with long waitlists;
      - sent invitations: 150 more pending ones from you."""
    me = d["users"][0]
    my_co = me["company"]
    cos = {c["name"]: c for c in d["companies"]}
    my_co_id = cos[my_co]["id"]
    others = [c for c in d["companies"] if c["name"] != my_co]
    people = [u for u in d["users"] if u["id"] != 1 and u["company"] != my_co]
    staff = [u["id"] for u in d["users"] if u["id"] != 1 and u["company"] == my_co]
    prefs = {p["key"]: p["value"] for p in d["prefs"]}
    conns = {c["b"] for c in d["connections"] if c["a"] == 1} | {c["a"] for c in d["connections"] if c["b"] == 1}
    nid = lambda rows: max((x["id"] for x in rows), default=0) + 1  # noqa: E731

    # -- job board
    r = Random(f"network:{seed}:v3:scale:jobs")
    my_cities = prefs["cities"].split(",")
    jid = nid(d["jobs"])
    for _ in range(600):
        co, role, lvl = r.choice(others), r.choice(ROLES), r.choice(list(LEVELS))
        wp = r.choices(["Remote", "Hybrid", "On-site"], [3, 3, 4])[0]
        city = "Remote" if wp == "Remote" else (r.choice(my_cities) if r.random() < 0.45 else r.choice(CITIES))
        lo = r.choice(range(80000, 190000, 5000))
        d["jobs"].append({"id": jid, "company_id": co["id"], "title": f"{LEVELS[lvl]}{role}", "role": role, "level": lvl,
                          "city": city, "workplace": wp, "salary_min": lo, "salary_max": lo + r.choice(range(15000, 65000, 5000)),
                          "years": r.randint(1, 8), "sponsorship": int(r.random() < 0.55),
                          "posted": _iso(_between(r, date(2026, 10, 1), date(2026, 12, 3))),
                          "status": "open" if r.random() < 0.85 else "closed",
                          "questions": ",".join(r.sample(list(QUESTIONS), r.randint(2, 4))), "recruiter_id": None,
                          "priority": None, "panel": "", "version": 1, "promoted_until": ""})
        jid += 1

    # -- this year's hires (referral bonus data): start dates avoid the weeks around 90 days before today, and a
    #    referral is never made on the very day the candidate applied (the policy's edge cases stay out of the data)
    r = Random(f"network:{seed}:v3:scale:hires")
    team = [x["user_id"] for x in d["recruiters"]]
    offices = sorted({x["office"] for x in d["recruiters"] if x["user_id"] != 1})
    band = (TODAY3 - timedelta(days=90 + 16), TODAY3 - timedelta(days=90 - 16))
    hired = {a["user_id"] for a in d["applications"] if a["stage"] == "Hired"}
    applied_on = {(a["job_id"], a["user_id"]): a["created"] for a in d["applications"] if a["stage"] == "Hired"}
    for f in d["referrals"]:  # a referral made the day the hire applied: dated the day before (the bonus is the same)
        if applied_on.get((f["job_id"], f["candidate_id"])) == f["created"]:
            f["created"] = _iso(date.fromisoformat(f["created"]) - timedelta(days=1))
    pool = [u for u in people if u["id"] not in hired]
    aid, fid, xid = nid(d["applications"]), nid(d["referrals"]), nid(d["experience"])
    for _ in range(24):
        lvl, role = r.choice(list(LEVELS)), r.choice(ROLES)
        j = {"id": jid, "company_id": my_co_id, "title": f"{LEVELS[lvl]}{role}", "role": role, "level": lvl,
             "city": r.choice(offices), "workplace": "Hybrid", "salary_min": 100000, "salary_max": 140000,
             "years": r.randint(2, 6), "sponsorship": 0, "posted": _iso(_between(r, date(2025, 11, 1), date(2026, 7, 1))),
             "status": "closed", "questions": "years_sql,notice_weeks", "recruiter_id": r.choice(team), "priority": None,
             "panel": "", "version": 3, "promoted_until": ""}
        d["jobs"].append(j)
        jid += 1
        for u in r.sample(pool, r.randint(2, 4)):
            pool.remove(u)
            start = _between(r, date(2026, 1, 5), date(2026, 11, 2))
            while band[0] <= start <= band[1]:
                start = _between(r, date(2026, 1, 5), date(2026, 11, 2))
            src = "referral" if r.random() < 0.7 else "applied"
            ref = (j["recruiter_id"] if r.random() < 0.15 else r.choice(staff)) if src == "referral" else None
            end = _iso(start + timedelta(days=r.randint(20, 85))) if r.random() < 0.15 else ""
            created = start - timedelta(days=r.randint(30, 70))
            d["applications"].append({"id": aid, "job_id": j["id"], "user_id": u["id"], "status": "submitted", "stage": "Hired",
                                      "source": src, "referrer_id": ref, "created": _iso(created), "years": j["years"],
                                      "sponsorship": 0, "salary": 120000, "reason": "", "version": 5, "answers": "{}",
                                      "resume": "", "start_date": _iso(start), "end_date": end})
            aid += 1
            if src == "referral":
                late = r.random() < 0.2
                c = created + (timedelta(days=r.randint(1, 20)) if late else -timedelta(days=r.randint(1, 10)))
                d["referrals"].append({"id": fid, "job_id": j["id"], "candidate_id": u["id"], "referrer_id": ref, "created": _iso(c)})
                fid += 1
            if r.random() < 0.2:  # a rehire: once worked at your company
                s = start - timedelta(days=r.randint(500, 1500))
                d["experience"].append({"id": xid, "user_id": u["id"], "company": my_co, "title": role,
                                        "start": _iso(s.replace(day=1)), "end": _iso(s + timedelta(days=r.randint(200, 400)))})
                xid += 1

    # -- referral requests to you (last 30 days): most ask for one of a few popular postings, so the monthly quota bites
    r = Random(f"network:{seed}:v3:scale:referrals")
    my_open = [j for j in d["jobs"] if j["company_id"] == my_co_id and j["status"] == "open"]
    my_closed = [j for j in d["jobs"] if j["company_id"] == my_co_id and j["status"] == "closed"]
    hot = r.sample(my_open, 6)
    applied = {}
    for a in d["applications"]:
        if a["user_id"] != 1:
            applied.setdefault(a["job_id"], []).append(a["user_id"])
    have = {(q["from_id"], q["job_id"]) for q in d["referral_requests"]}
    linked = [u for u in people if u["id"] in conns]
    strangers = [u for u in people if u["id"] not in conns]
    qid, n = nid(d["referral_requests"]), 0
    while n < 100:
        x, y = r.random(), r.random()
        j = r.choice(hot) if x < 0.6 else r.choice(my_open) if x < 0.9 else r.choice(my_closed)
        uid = (r.choice(applied[j["id"]]) if y < 0.12 and applied.get(j["id"]) else
               r.choice(linked)["id"] if y < 0.65 else r.choice(strangers)["id"])
        if (uid, j["id"]) in have:
            continue
        have.add((uid, j["id"]))
        d["referral_requests"].append({"id": qid, "from_id": uid, "job_id": j["id"],
                                       "note": f"Hi! Could you refer me for the {j['title']} role?",
                                       "created": _iso(TODAY3 - timedelta(days=r.randint(1, 30))), "status": "pending"})
        qid, n = qid + 1, n + 1
    # requests carry the time they arrived (the list shows it), so "oldest first" is never a tie
    stamps = r.sample(range(8 * 60, 22 * 60), len(d["referral_requests"]))
    for q, m in zip(d["referral_requests"], stamps):
        q["created"] = f"{q['created'][:10]} {m // 60:02d}:{m % 60:02d}"

    # -- endorsement requests to you (last 60 days): from people you worked with, people who were at one of your
    #    companies at another time, and people you never worked with
    r = Random(f"network:{seed}:v3:scale:endorse")
    exp = {}
    for e in d["experience"]:
        exp.setdefault(e["user_id"], []).append(e)
    today = _iso(TODAY3)
    overlap = lambda a, b: a["company"] == b["company"] and a["start"] <= (b["end"] or today) and b["start"] <= (a["end"] or today)  # noqa: E731
    kinds = {"worked": [], "sameco": [], "never": []}
    for u in d["users"]:
        if u["id"] == 1:
            continue
        theirs = exp.get(u["id"], [])
        k = ("worked" if any(overlap(a, b) for a in exp[1] for b in theirs) else
             "sameco" if any(a["company"] == b["company"] for a in exp[1] for b in theirs) else "never")
        kinds[k].append(u["id"])
    my_skills = {k["name"] for k in d["skills"] if k["user_id"] == 1}
    by_user = {}
    for k in d["skills"]:
        by_user.setdefault(k["user_id"], []).append(k)
    have = {(q["from_id"], q["skill_id"]) for q in d["endorse_requests"]}
    qid, n = nid(d["endorse_requests"]), 0
    while n < 120:
        uid = r.choice(kinds[("worked", "worked", "sameco", "never", "never")[n % 5]])
        theirs = by_user.get(uid, [])
        shared = [k for k in theirs if k["name"] in my_skills]
        if not theirs:
            continue
        k = r.choice(shared if shared and r.random() < 0.7 else theirs)
        if (uid, k["id"]) in have:
            continue
        have.add((uid, k["id"]))
        d["endorse_requests"].append({"id": qid, "from_id": uid, "skill_id": k["id"],
                                      "created": _iso(TODAY3 - timedelta(days=r.randint(1, 60))), "status": "pending"})
        qid, n = qid + 1, n + 1

    # -- groups: more members, more membership requests, a longer moderation queue
    r = Random(f"network:{seed}:v3:scale:groups")
    gm, greq, posts = d["group_members"], d["group_requests"], d["group_posts"]
    qid, pid = nid(greq), nid(posts)
    for g in d["groups"]:
        gid = g["id"]
        asked = {q["user_id"] for q in greq if q["group_id"] == gid}
        in_group = {m["user_id"] for m in gm if m["group_id"] == gid}
        new = r.sample([u for u in people if u["id"] not in in_group | asked], 40)
        for u in new:
            gm.append({"group_id": gid, "user_id": u["id"], "role": "member", "status": "active",
                       "joined": _iso(_between(r, date(2025, 3, 1), date(2026, 11, 1)))})
        in_group |= {u["id"] for u in new}
        for u in r.sample([u for u in people if u["id"] not in in_group | asked], 30):
            greq.append({"id": qid, "group_id": gid, "user_id": u["id"], "answer": "" if r.random() < 0.15 else r.choice(ANSWERS),
                         "created": _iso(TODAY3 - timedelta(days=r.randint(0, 25))), "status": "pending"})
            qid += 1
        admins = [m["user_id"] for m in gm if m["group_id"] == gid and m["role"] == "admin" and m["user_id"] != 1]
        seen = {p["author_id"] for p in posts if p["group_id"] == gid}  # earlier posters keep their history as it is
        fresh = [u["id"] for u in new]
        strikers = r.sample(fresh, 4)
        for k, u in enumerate(strikers):
            for _ in range([2, 2, 1, 1][k]):
                posts.append({"id": pid, "group_id": gid, "author_id": u, "body": r.choice(PROMO_POSTS), "status": "removed",
                              "created": _iso(_between(r, date(2026, 6, 1), date(2026, 11, 1)))})
                pid += 1
        rest = [u for u in fresh if u not in strikers]
        for u in r.sample(rest, 10):
            posts.append({"id": pid, "group_id": gid, "author_id": u, "body": r.choice(CLEAN_POSTS).format(city=r.choice(CITIES)),
                          "status": "published", "created": _iso(_between(r, date(2026, 6, 1), date(2026, 11, 20)))})
            pid += 1
        queue = [(strikers[0], "promo"), (strikers[1], "clean"), (strikers[1], "clean"), (strikers[2], "promo"),
                 (strikers[2], "link"), (strikers[3], "link"), (admins[-1], "link")]
        queue += [(u, r.choice(["clean", "clean", "clean", "link", "promo"])) for u in r.sample([u for u in rest if u not in seen], 21)]
        r.shuffle(queue)
        for u, kind in queue:
            body = {"clean": r.choice(CLEAN_POSTS).format(city=r.choice(CITIES)), "promo": r.choice(PROMO_POSTS),
                    "link": r.choice(LINK_POSTS).format(dom=r.choice(WORDS))}[kind]
            posts.append({"id": pid, "group_id": gid, "author_id": u, "body": body, "status": "pending",
                          "created": _iso(TODAY3 - timedelta(days=r.randint(0, 6)))})
            pid += 1

    # -- hosted events: three large ones with long waitlists (competitors' people among them)
    r = Random(f"network:{seed}:v3:scale:events")
    evs, regs = d["hosted_events"], d["registrations"]
    staff_of = {}
    for u in people:
        staff_of.setdefault(u["company"], []).append(u)
    big = [c for c in sorted(staff_of) if len(staff_of[c]) >= 6]
    eid, rid = nid(evs), nid(regs)
    for nm in r.sample(BIG_EVENTS, 3):
        cap = r.randint(90, 140)
        comp = r.sample(big, 2)
        evs.append({"id": eid, "title": f"{nm} {r.choice(offices)}", "date": _iso(TODAY3 + timedelta(days=r.randint(10, 40))),
                    "city": r.choice(offices), "capacity": cap, "competitors": ",".join(comp), "version": r.randint(1, 6)})
        n_reg = cap - r.randint(15, 28)
        crowd = r.sample([u for u in people if u["company"] not in comp], n_reg + 10 + r.randint(50, 70))
        rows = [(u, "registered", _iso(date(2026, 10, 1) + timedelta(days=k % 30)) + " 12:00") for k, u in enumerate(crowd[:n_reg])]
        rows += [(u, "cancelled", _iso(date(2026, 10, 1) + timedelta(days=r.randint(0, 40))) + " 12:00")
                 for u in crowd[n_reg:n_reg + 10]]
        wl = crowd[n_reg + 10:] + r.sample(staff_of[comp[0]], r.randint(3, 5)) + r.sample(staff_of[comp[1]], r.randint(3, 5))
        r.shuffle(wl)
        for u, m in zip(wl, sorted(r.sample(range(0, 40 * 24 * 60, 7), len(wl)))):
            ts = date(2026, 10, 22) + timedelta(minutes=m)
            rows.append((u, "waitlist", f"{_iso(ts)} {m // 60 % 24:02d}:{m % 60:02d}"))
        for u, st, c in sorted(rows, key=lambda x: x[2]):
            regs.append({"id": rid, "event_id": eid, "user_id": u["id"], "status": st, "created": c})
            rid += 1
        eid += 1

    # -- sent invitations: 150 more pending ones from you (Aug 20 - Dec 3), to people who viewed your profile, people at
    #    companies you follow and others
    r = Random(f"network:{seed}:v3:scale:sent")
    busy = conns | {1} | {x["from_id"] for x in d["conn_requests"]} | {x["to_id"] for x in d["conn_requests"]}
    viewers = {v["viewer_id"] for v in d["profile_views"]}
    follows = {c["name"] for c in d["companies"] if any(f["user_id"] == 1 and f["company_id"] == c["id"] for f in d["company_follows"])}
    # people who also appear on the other sites (forge users, mail correspondents, shop customers) get no new invitation:
    # the cross-site tasks read their LinkUp state, which stays as it was
    from ..hard import raw_v3
    elsewhere = set()
    for site in ("forge", "mail", "shop"):
        for rows in raw_v3(site, seed).values():
            for row in rows:
                elsewhere |= {v for v in row.values() if isinstance(v, str)} if isinstance(row, dict) else set()
    free = [u for u in people if u["id"] not in busy and u["name"] not in elsewhere]
    a = [u for u in free if u["id"] in viewers]
    b = [u for u in free if u["company"] in follows and u["id"] not in viewers]
    c = [u for u in free if u["company"] not in follows and u["id"] not in viewers]
    sent = r.sample(a, min(30, len(a))) + r.sample(b, min(25, len(b)))
    sent += r.sample(c, 150 - len(sent))
    r.shuffle(sent)
    for u in sent:
        d["conn_requests"].append({"from_id": 1, "to_id": u["id"], "note": "", "status": "pending",
                                   "created": _iso(_between(r, date(2026, 8, 20), date(2026, 12, 3)))})
