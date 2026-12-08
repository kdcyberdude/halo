"""network: a LinkedIn/CRM-like app (people, connection requests, messages, contacts, events)."""
import sqlite3
from pathlib import Path

from fastapi import Request

from ..base import Site, one
from ..hard import is_hard


def create_app(db_path: str):
    s = Site("network", "LinkUp", db_path, Path(__file__).parent / "templates",
             nav=[("Home", "/"), ("People", "/people"), ("My Network", "/network"), ("Messaging", "/messages"),
                  ("Contacts", "/contacts"), ("Events", "/events"), ("Profile", "/settings/profile")])
    app = s.app
    c0 = sqlite3.connect(db_path)  # v3 (hard pool) DBs carry a v3_meta table; v3-only pages and routes are gated on it
    s.v3 = c0.execute("SELECT 1 FROM sqlite_master WHERE name='v3_meta'").fetchone() is not None
    c0.close()

    def connected(c, a, b):
        return bool(c.execute("SELECT 1 FROM connections WHERE (a=? AND b=?) OR (a=? AND b=?)", (a, b, b, a)).fetchone())

    @app.get("/")
    def home(request: Request):
        me = s.user(request)
        with s.db() as c:
            pending = c.execute("SELECT COUNT(*) FROM conn_requests WHERE to_id=? AND status='pending'", (me["id"],)).fetchone()[0]
            n_conn = c.execute("SELECT COUNT(*) FROM connections WHERE a=? OR b=?", (me["id"], me["id"])).fetchone()[0]
        return s.render(request, "home.html", pending=pending, n_conn=n_conn)

    @app.get("/people")
    def people(request: Request, q: str = ""):
        me = s.user(request)
        args = [me["id"]] + ([f"%{q}%"] * 3 if q else [])
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT * FROM users WHERE id<>?" + (
                " AND (name LIKE ? OR headline LIKE ? OR company LIKE ?)" if q else "") + " ORDER BY name", args, 10)
        return s.render(request, "people.html", rows=rows, pager=pager, q=q)

    @app.get("/people/{uid}")
    def person(request: Request, uid: int):
        me = s.user(request)
        with s.db() as c:
            p = one(c, "SELECT * FROM users WHERE id=?", (uid,))
            pending = c.execute("SELECT * FROM conn_requests WHERE status='pending' AND ((from_id=? AND to_id=?) OR "
                                "(from_id=? AND to_id=?))", (me["id"], uid, uid, me["id"])).fetchone()
            if s.v3:
                from .app_v3 import person_v3
                return person_v3(s, request, c, me, p, connected(c, me["id"], uid), pending)
            return s.render(request, "person.html", p=p, connected=connected(c, me["id"], uid), pending=pending)

    @app.post("/api/invitations")
    async def invite(request: Request):
        me = s.user(request)
        body = await s.json(request)
        try:
            to = int(body.get("recipient_id"))
        except (TypeError, ValueError):
            return s.error("recipient_id is required")
        with s.db() as c:
            p = one(c, "SELECT * FROM users WHERE id=?", (to,))
            if to == me["id"] or connected(c, me["id"], to):
                return s.error("Already connected")
            if c.execute("SELECT 1 FROM conn_requests WHERE from_id=? AND to_id=? AND status='pending'", (me["id"], to)).fetchone():
                return s.error("Invitation already pending")
            cur = c.execute("INSERT INTO conn_requests(from_id, to_id, note, status, created) VALUES(?,?,?,'pending',date('now'))",
                            (me["id"], to, str(body.get("message") or "")[:300]))
        return s.ok(f"Invitation sent to {p['name']}", id=cur.lastrowid)

    @app.get("/network")
    def network(request: Request):
        me = s.user(request)
        with s.db() as c:
            invites = c.execute("SELECT r.*, u.name, u.headline FROM conn_requests r JOIN users u ON u.id=r.from_id "
                                "WHERE r.to_id=? AND r.status='pending' ORDER BY r.id", (me["id"],)).fetchall()
            rows, pager = s.paginate(request, c, "SELECT u.* FROM users u JOIN connections k ON (k.a=? AND k.b=u.id) OR "
                                     "(k.b=? AND k.a=u.id) ORDER BY u.name", (me["id"], me["id"]), 10)
            if s.v3:
                since = dict(c.execute("SELECT user_id, since FROM connection_since").fetchall())
                return s.render(request, "v3_network.html", invites=invites, rows=rows, pager=pager, since=since)
        return s.render(request, "network.html", invites=invites, rows=rows, pager=pager)

    @app.post("/network/invitations/{rid}/{action}")
    async def respond(request: Request, rid: int, action: str):
        me = s.user(request)
        await s.form(request)
        if action not in ("accept", "ignore"):
            return s.redirect(request, "/network", "Unknown action", err=True)
        with s.db() as c:
            req = one(c, "SELECT r.*, u.name FROM conn_requests r JOIN users u ON u.id=r.from_id "
                         "WHERE r.id=? AND r.to_id=? AND r.status='pending'", (rid, me["id"]))
            c.execute("UPDATE conn_requests SET status=? WHERE id=?", ("accepted" if action == "accept" else "ignored", rid))
            if action == "accept":
                c.execute("INSERT OR IGNORE INTO connections VALUES(?,?)", (me["id"], req["from_id"]))
        return s.redirect(request, "/network", f"You are now connected with {req['name']}" if action == "accept"
                          else f"Ignored invitation from {req['name']}")

    @app.get("/messages")
    def inbox(request: Request):
        me = s.user(request)
        with s.db() as c:
            threads = c.execute(
                "SELECT u.id, u.name, MAX(m.created) AS last FROM messages m JOIN users u ON u.id = CASE WHEN m.from_id=? "
                "THEN m.to_id ELSE m.from_id END WHERE m.from_id=? OR m.to_id=? GROUP BY u.id ORDER BY last DESC",
                (me["id"], me["id"], me["id"])).fetchall()
        return s.render(request, "inbox.html", threads=threads)

    @app.get("/messages/{uid}")
    def thread(request: Request, uid: int):
        me = s.user(request)
        with s.db() as c:
            p = one(c, "SELECT * FROM users WHERE id=?", (uid,))
            msgs = c.execute("SELECT m.*, u.name AS sender FROM messages m JOIN users u ON u.id=m.from_id WHERE "
                             "(from_id=? AND to_id=?) OR (from_id=? AND to_id=?) ORDER BY m.id", (me["id"], uid, uid, me["id"])).fetchall()
            return s.render(request, "thread.html", p=p, msgs=msgs, can_message=connected(c, me["id"], uid))

    @app.post("/messages/{uid}")
    async def send(request: Request, uid: int):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            one(c, "SELECT id FROM users WHERE id=?", (uid,))
            if not connected(c, me["id"], uid):
                return s.redirect(request, f"/messages/{uid}", "You can only message your connections", err=True)
            if not f.get("body"):
                return s.redirect(request, f"/messages/{uid}", "Message can't be empty", err=True)
            c.execute("INSERT INTO messages(from_id, to_id, body, created) VALUES(?,?,?,datetime('now'))", (me["id"], uid, f["body"]))
        return s.redirect(request, f"/messages/{uid}", "Message sent")

    @app.get("/contacts")
    def contacts(request: Request, q: str = ""):
        me = s.user(request)
        args = [me["id"]] + ([f"%{q}%"] * 3 if q else [])
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT * FROM contacts WHERE owner_id=?" + (
                " AND (name LIKE ? OR email LIKE ? OR company LIKE ?)" if q else "") + " ORDER BY name", args, 10)
        return s.render(request, "contacts.html", rows=rows, pager=pager, q=q)

    @app.get("/contacts/new")
    def contact_new(request: Request):
        s.user(request)
        return s.render(request, "contact_new.html")

    @app.post("/contacts")
    async def contact_create(request: Request):
        me = s.user(request)
        f = await s.form(request)
        if not f.get("name") or "@" not in f.get("email", ""):
            return s.redirect(request, "/contacts/new", "Name and a valid email are required", err=True)
        with s.db() as c:
            cur = c.execute("INSERT INTO contacts(owner_id, name, email, phone, company, tag) VALUES(?,?,?,?,?,?)",
                            (me["id"], f["name"], f["email"], f.get("phone", ""), f.get("company", ""), f.get("tag", "lead")))
        return s.redirect(request, f"/contacts/{cur.lastrowid}", f"Contact {f['name']} created")

    @app.get("/contacts/{cid}")
    def contact(request: Request, cid: int):
        me = s.user(request)
        with s.db() as c:
            ct = one(c, "SELECT * FROM contacts WHERE id=? AND owner_id=?", (cid, me["id"]))
            if s.v3:
                m = c.execute("SELECT * FROM contact_meta WHERE contact_id=?", (cid,)).fetchone()
                dups = c.execute("SELECT id, company, email FROM contacts WHERE owner_id=? AND name=? AND id<>? ORDER BY id",
                                 (me["id"], ct["name"], cid)).fetchall()
                return s.render(request, "v3_contact.html", ct=ct, m=m, dups=dups)
        return s.render(request, "contact.html", ct=ct)

    @app.post("/api/contacts/{cid}")
    async def contact_update(request: Request, cid: int):
        me = s.user(request)
        body = await s.json(request)
        fields = {k: str(v).strip() for k, v in body.items() if k in ("email", "phone", "company", "tag")}
        if "email" in fields and "@" not in fields["email"]:
            return s.error("Invalid email")
        if not fields:
            return s.error("Nothing to update")
        with s.db() as c:
            one(c, "SELECT id FROM contacts WHERE id=? AND owner_id=?", (cid, me["id"]))
            c.execute(f"UPDATE contacts SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?", (*fields.values(), cid))
        return s.ok("Contact updated", **fields)

    @app.get("/events")
    def events(request: Request):
        s.user(request)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT * FROM events ORDER BY date, id", (), 6)
        return s.render(request, "events.html", rows=rows, pager=pager)

    @app.get("/events/{eid}")
    def event(request: Request, eid: int):
        me = s.user(request)
        with s.db() as c:
            e = one(c, "SELECT * FROM events WHERE id=?", (eid,))
            going = c.execute("SELECT COUNT(*) FROM rsvps WHERE event_id=? AND status='going'", (eid,)).fetchone()[0]
            mine = c.execute("SELECT status FROM rsvps WHERE event_id=? AND user_id=?", (eid, me["id"])).fetchone()
        return s.render(request, "event.html", e=e, going=going, mine=mine[0] if mine else None)

    @app.post("/api/events/{eid}/rsvp")
    async def rsvp(request: Request, eid: int):
        me = s.user(request)
        status = (await s.json(request)).get("response")
        if status not in ("going", "interested", "not_going"):
            return s.error("response must be going, interested or not_going")
        with s.db() as c:
            one(c, "SELECT id FROM events WHERE id=?", (eid,))
            c.execute("INSERT OR REPLACE INTO rsvps VALUES(?,?,?)", (eid, me["id"], status))
            going = c.execute("SELECT COUNT(*) FROM rsvps WHERE event_id=? AND status='going'", (eid,)).fetchone()[0]
        return s.ok(f"RSVP saved: {status}", going=going, response=status)

    @app.get("/settings/profile")
    def profile(request: Request):
        s.user(request)
        return s.render(request, "profile.html")

    @app.post("/settings/profile")
    async def profile_save(request: Request):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            c.execute("UPDATE users SET headline=?, city=? WHERE id=?", (f.get("headline") or me["headline"], f.get("city") or me["city"], me["id"]))
        return s.redirect(request, f"/people/{me['id']}", "Profile updated")

    if s.v2:
        s.nav = s.nav + [("Companies", "/companies"), ("Security", "/settings/security")]
        _v2_routes(s)
    if s.v3:
        from .app_v3 import v3_routes
        v3_routes(s)
    if is_hard(db_path):  # hard set (version 4 DBs only): sites/network/hard.py
        from .hard import register
        register(s)
    return app


def _v2_routes(s: Site) -> None:
    """RecallBench v2: company directory with follow, and security verifications confirmed by an emailed code."""
    app = s.app

    @app.get("/companies")
    def companies(request: Request, q: str = "", industry: str = ""):
        me = s.user(request)
        where, args = ["1=1"], [me["id"]]
        if q:
            where.append("name LIKE ?")
            args.append(f"%{q}%")
        if industry:
            where.append("industry=?")
            args.append(industry)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT co.*, EXISTS(SELECT 1 FROM company_follows f WHERE f.company_id=co.id "
                                     f"AND f.user_id=?) AS following FROM companies co WHERE {' AND '.join(where)} ORDER BY name",
                                     args, 10)
            inds = [x[0] for x in c.execute("SELECT DISTINCT industry FROM companies ORDER BY 1")]
        return s.render(request, "companies.html", rows=rows, pager=pager, q=q, industry=industry, inds=inds)

    @app.get("/companies/{cid}")
    def company(request: Request, cid: int):
        me = s.user(request)
        with s.db() as c:
            co = one(c, "SELECT * FROM companies WHERE id=?", (cid,))
            following = c.execute("SELECT 1 FROM company_follows WHERE user_id=? AND company_id=?", (me["id"], cid)).fetchone()
            staff = c.execute("SELECT COUNT(*) FROM users WHERE company=?", (co["name"],)).fetchone()[0]
            leaders = c.execute("SELECT u.id, u.name, l.title FROM company_leaders l JOIN users u ON u.id=l.user_id "
                                "WHERE l.company_id=? ORDER BY l.title, u.name", (cid,)).fetchall()  # chore tier
        return s.render(request, "company.html", co=co, following=following is not None, staff=staff, leaders=leaders)

    @app.post("/api/companies/{cid}/follow")
    async def company_follow(request: Request, cid: int):
        me = s.user(request)
        want = bool((await s.json(request)).get("follow", True))
        with s.db() as c:
            co = one(c, "SELECT * FROM companies WHERE id=?", (cid,))
            has = c.execute("SELECT 1 FROM company_follows WHERE user_id=? AND company_id=?", (me["id"], cid)).fetchone()
            if want and not has:
                c.execute("INSERT INTO company_follows VALUES(?,?)", (me["id"], cid))
                c.execute("UPDATE companies SET followers=followers+1 WHERE id=?", (cid,))
            elif not want and has:
                c.execute("DELETE FROM company_follows WHERE user_id=? AND company_id=?", (me["id"], cid))
                c.execute("UPDATE companies SET followers=followers-1 WHERE id=?", (cid,))
            n = c.execute("SELECT followers FROM companies WHERE id=?", (cid,)).fetchone()[0]
        return s.ok(f"{'Following' if want else 'Unfollowed'} {co['name']}", following=want, followers=n)

    @app.get("/settings/security")
    def security(request: Request):
        me = s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT id, purpose, detail, status, requested FROM verifications WHERE user_id=? ORDER BY id",
                             (me["id"],)).fetchall()
        return s.render(request, "security.html", rows=rows)

    @app.post("/settings/security/verify")
    async def verify(request: Request):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            v = c.execute("SELECT * FROM verifications WHERE id=? AND user_id=?", (f.get("verification_id") or 0, me["id"])).fetchone()
            if not v or v["status"] != "pending":
                return s.redirect(request, "/settings/security", "No pending request to verify", err=True)
            if f.get("code", "").replace(" ", "") != v["code"]:
                return s.redirect(request, "/settings/security", "Invalid or expired code", err=True)
            c.execute("UPDATE verifications SET status='verified' WHERE id=?", (v["id"],))
        return s.redirect(request, "/settings/security", f"Verified: {v['purpose']}")
