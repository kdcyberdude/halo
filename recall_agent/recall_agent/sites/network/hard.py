"""network (LinkUp): hard-set rows and pages (version 4; see sites/hard.py).

  - Campus recruiting (Hiring › Campus recruiting): your company's internship, part-time and graduate postings. The
    list shows title, type, city and status; deadline, pay, team and experience are on each posting's page. A new
    posting is saved as a draft and only goes live when published from its page (an unpublished draft is not a
    posting); closing asks for a confirmation tick.
  - Contact activity log (a contact's page › Activity): calls, emails, meetings and tasks with a due date.
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from random import Random

from fastapi import Request

from ..base import CITIES, one
from ..hard import SCHEMA_MEDIA, add_media_route

SCHEMA = SCHEMA_MEDIA + """
CREATE TABLE campus_postings(id INTEGER PRIMARY KEY, title TEXT, team TEXT, employment TEXT, city TEXT, workplace TEXT,
  pay_cents INTEGER, pay_unit TEXT, min_years INTEGER, deadline TEXT, posted TEXT, status TEXT);
CREATE TABLE contact_activities(id INTEGER PRIMARY KEY, contact_id INTEGER, kind TEXT, due TEXT, note TEXT, created TEXT);
"""
INTERNS = [("Software Engineering Intern", "Engineering"), ("Data Science Intern", "Data"), ("Product Design Intern", "Design"),
           ("Marketing Intern", "Marketing"), ("Finance Intern", "Finance"), ("Hardware Engineering Intern", "Engineering"),
           ("Research Intern", "Research"), ("People Operations Intern", "People"), ("Security Intern", "Security"),
           ("Customer Success Intern", "Support")]
OTHERS = [("New Grad Software Engineer", "Engineering", "Full-time"), ("Graduate Analyst", "Finance", "Full-time"),
          ("Campus Ambassador", "Marketing", "Part-time"), ("Teaching Assistant, Data Bootcamp", "Data", "Part-time"),
          ("Graduate Product Manager", "Product", "Full-time"), ("Student Support Specialist", "Support", "Part-time")]
TEAMS = sorted({t for _, t in INTERNS} | {t for _, t, _ in OTHERS})
KINDS = ("Call", "Email", "Meeting", "Task")
TODAY = date(2026, 12, 4)


def extend(seed: int, d: dict) -> dict:
    r = Random(f"hard:network:{seed}")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    me = d["users"][0]
    cities = [me["city"]] + r.sample([c for c in CITIES if c != me["city"]], 3)
    interns = r.sample(INTERNS, 8)
    others = r.sample(OTHERS, 6)
    days = r.sample(range(4, 100), len(interns) + len(others))  # distinct deadlines: no ties
    rows = []
    for k, (title, team) in enumerate(interns):
        rows.append({"title": title, "team": team, "employment": "Internship", "pay_cents": r.randint(20, 46) * 100,
                     "pay_unit": "hour", "min_years": 0, "status": "closed" if k < 2 else "open"})
    for title, team, emp in others:
        rows.append({"title": title, "team": team, "employment": emp,
                     "pay_cents": r.randint(18, 40) * 100 if emp == "Part-time" else r.randrange(72, 118, 2) * 100_000,
                     "pay_unit": "hour" if emp == "Part-time" else "year", "min_years": 0, "status": "open"})
    days.sort()
    order = list(range(len(rows)))
    r.shuffle(order)
    if r.random() < 0.7:  # the earliest deadline of all belongs to a closed internship (already handled)
        order.remove(0)
        order.insert(0, 0)
    ids = r.sample(range(1, len(rows) + 1), len(rows))  # ids carry no deadline order
    for i, k in enumerate(order):
        x = rows[k]
        wp = r.choice(["On-site", "Hybrid", "Remote"])
        x.update(id=ids[k], city="Remote" if wp == "Remote" else r.choice(cities), workplace=wp,
                 deadline=str(TODAY + timedelta(days=days[i])), posted=str(TODAY - timedelta(days=r.randint(10, 80))))
    d["campus_postings"] = sorted(rows, key=lambda x: x["id"])
    d["contact_activities"] = []
    aid = 1
    for c in r.sample([c for c in d["contacts"] if c["owner_id"] == 1], 25):  # some history on other contacts
        for _ in range(r.randint(1, 2)):
            kind = r.choice(KINDS)
            d["contact_activities"].append({"id": aid, "contact_id": c["id"], "kind": kind,
                                            "due": str(TODAY - timedelta(days=r.randint(3, 120))),
                                            "note": r.choice(["Intro call", "Sent deck", "Quarterly check-in", "Pricing follow-up"]),
                                            "created": str(TODAY - timedelta(days=r.randint(120, 200)))})
            aid += 1
    return d


def _money(cents: int, unit: str) -> str:
    return f"${cents / 100:,.2f} per {unit}"


def register(s) -> None:
    s.hard = True
    s.env.globals["money"] = _money
    add_media_route(s)
    app = s.app

    @app.get("/hiring/campus")
    def campus(request: Request):
        s.user(request)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT * FROM campus_postings WHERE status<>'draft' ORDER BY posted DESC, id", (), 10)
            drafts = [dict(x) for x in c.execute("SELECT * FROM campus_postings WHERE status='draft' ORDER BY id")]
        return s.render(request, "hard_campus.html", rows=rows, pager=pager, drafts=drafts)

    @app.get("/hiring/campus/new")
    def campus_new(request: Request):
        s.user(request)
        return s.render(request, "hard_campus_new.html", teams=TEAMS)

    @app.post("/hiring/campus")
    async def campus_create(request: Request):
        s.user(request)
        f = await s.form(request)
        try:
            pay = int(Decimal(f.get("pay", "")).scaleb(2).to_integral_value())
            years = int(f.get("min_years", ""))
            date.fromisoformat(f.get("deadline", ""))
        except (InvalidOperation, ValueError):
            return s.redirect(request, "/hiring/campus/new", "Pay, years of experience and deadline (YYYY-MM-DD) are required", err=True)
        need = ("title", "team", "employment", "city", "workplace")
        if not all(f.get(k) for k in need) or f["employment"] not in ("Internship", "Part-time", "Full-time") \
                or f["workplace"] not in ("On-site", "Hybrid", "Remote") or pay <= 0 or years < 0:
            return s.redirect(request, "/hiring/campus/new", "Fill in every field", err=True)
        with s.db() as c:
            cur = c.execute("INSERT INTO campus_postings(title, team, employment, city, workplace, pay_cents, pay_unit, min_years, "
                            "deadline, posted, status) VALUES(?,?,?,?,?,?,?,?,?,?,'draft')",
                            (f["title"], f["team"], f["employment"], f["city"], f["workplace"], pay,
                             "year" if f["employment"] == "Full-time" else "hour", years, f["deadline"], str(TODAY)))
        return s.redirect(request, f"/hiring/campus/{cur.lastrowid}", "Draft saved. Review it, then publish it to open applications.")

    @app.get("/hiring/campus/{cid}")
    def campus_posting(request: Request, cid: int):
        s.user(request)
        with s.db() as c:
            x = one(c, "SELECT * FROM campus_postings WHERE id=?", (cid,))
        return s.render(request, "hard_campus_posting.html", x=x)

    @app.post("/hiring/campus/{cid}/publish")
    async def campus_publish(request: Request, cid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            x = one(c, "SELECT * FROM campus_postings WHERE id=?", (cid,))
            if x["status"] != "draft":
                return s.redirect(request, f"/hiring/campus/{cid}", "Only drafts can be published", err=True)
            c.execute("UPDATE campus_postings SET status='open', posted=? WHERE id=?", (str(TODAY), cid))
        return s.redirect(request, f"/hiring/campus/{cid}", f"{x['title']} is live")

    @app.post("/hiring/campus/{cid}/close")
    async def campus_close(request: Request, cid: int):
        s.user(request)
        f = await s.form(request)
        with s.db() as c:
            x = one(c, "SELECT * FROM campus_postings WHERE id=?", (cid,))
            if x["status"] != "open":
                return s.redirect(request, f"/hiring/campus/{cid}", "Only open postings can be closed", err=True)
            if f.get("confirm") != "yes":
                return s.redirect(request, f"/hiring/campus/{cid}", "Tick the box to confirm that applications will stop", err=True)
            c.execute("UPDATE campus_postings SET status='closed' WHERE id=?", (cid,))
        return s.redirect(request, f"/hiring/campus/{cid}", f"{x['title']} is closed")

    @app.get("/contacts/{cid}/activity")
    def activity(request: Request, cid: int):
        me = s.user(request)
        with s.db() as c:
            ct = one(c, "SELECT * FROM contacts WHERE id=? AND owner_id=?", (cid, me["id"]))
            rows = [dict(x) for x in c.execute("SELECT * FROM contact_activities WHERE contact_id=? ORDER BY due DESC, id DESC", (cid,))]
        return s.render(request, "hard_activity.html", ct=ct, rows=rows, kinds=KINDS)

    @app.post("/contacts/{cid}/activity")
    async def activity_add(request: Request, cid: int):
        me = s.user(request)
        f = await s.form(request)
        try:
            date.fromisoformat(f.get("due", ""))
        except ValueError:
            return s.redirect(request, f"/contacts/{cid}/activity", "Pick a due date", err=True)
        if f.get("kind") not in KINDS:
            return s.redirect(request, f"/contacts/{cid}/activity", "Pick an activity type", err=True)
        with s.db() as c:
            one(c, "SELECT id FROM contacts WHERE id=? AND owner_id=?", (cid, me["id"]))
            c.execute("INSERT INTO contact_activities(contact_id, kind, due, note, created) VALUES(?,?,?,?,?)",
                      (cid, f["kind"], f["due"], f.get("note", ""), str(TODAY)))
        return s.redirect(request, f"/contacts/{cid}/activity", f"{f['kind']} logged for {f['due']}")
