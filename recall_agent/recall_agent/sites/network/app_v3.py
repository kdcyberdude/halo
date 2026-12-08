"""network (LinkUp) v3 pages and endpoints: only DBs built with seed.extend_v3 (table v3_meta) reach them.

Mechanics real sites have and v3 tasks lean on:
  - session-bound signed tokens (HMAC of the session id, the object and its version) that a page embeds and its write
    must echo: Easy Apply drafts, the group moderation queue, contact merges, promotion quotes (a replayed token from
    another session or an older version is rejected);
  - optimistic concurrency: applicant, posting and hosted-event writes need `If-Match: <version>` (428 without it, 412
    when stale) and bump the version, so a write must use the version from a fresh read or from the previous response;
  - two-phase writes: Easy Apply (start a draft, then submit it), promotions (quote, then confirm the quote);
  - opaque cursors (`?cursor=`) on the applicant lists and the sent-invitations list.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
from datetime import timedelta

from fastapi import Request
from fastapi.responses import JSONResponse

from ..base import Site, one
from .seed import PROMO_RATES, QUESTIONS, REJECT_REASONS, STAGES, TODAY3, YESNO_QUESTIONS

TODAY = TODAY3.isoformat()


def _secret(c) -> bytes:
    return c.execute("SELECT secret FROM v3_meta").fetchone()[0].encode()


def token(c, request: Request, *parts) -> str:
    msg = ":".join(map(str, (request.state.sess["sid"], *parts))).encode()
    return hmac.new(_secret(c), msg, hashlib.sha256).hexdigest()[:24]


def _cursor_page(request: Request, c, sql: str, args, per: int, key_cols: tuple[str, str]):
    """Keyset pagination with an opaque cursor: rows after (key, id) of the last row of the previous page."""
    cur = request.query_params.get("cursor")
    where, extra = "", []
    if cur:
        try:
            k, i = base64.urlsafe_b64decode(cur.encode()).decode().split("|")
            where, extra = f" AND ({key_cols[0]} > ? OR ({key_cols[0]} = ? AND {key_cols[1]} > ?))", [k, k, int(i)]
        except (ValueError, UnicodeDecodeError):
            where = ""
    total = c.execute(f"SELECT COUNT(*) FROM ({sql})", args).fetchone()[0]
    rows = [dict(x) for x in c.execute(f"SELECT * FROM ({sql}) WHERE 1=1{where} ORDER BY {key_cols[0]}, {key_cols[1]} LIMIT ?",
                                         (*args, *extra, per + 1))]
    nxt = None
    if len(rows) > per:
        rows = rows[:per]
        last = rows[-1]
        q = dict(request.query_params)
        q["cursor"] = base64.urlsafe_b64encode(f"{last[key_cols[0].split('.')[-1]]}|{last[key_cols[1].split('.')[-1]]}".encode()).decode()
        from urllib.parse import urlencode
        nxt = f"{request.url.path}?{urlencode(q)}"
    return rows, {"total": total, "next_url": nxt}


def _if_match(request: Request, current: int):
    """None if the If-Match header names the current version, else the error response."""
    h = request.headers.get("if-match")
    if h is None:
        return JSONResponse({"ok": False, "error": "If-Match header with the current version is required"}, 428)
    if h.strip('"W/ ') != str(current):
        return JSONResponse({"ok": False, "error": f"Version conflict: this record changed (now version {current}); reload it"}, 412)
    return None


def _my_company(c) -> dict:
    me = c.execute("SELECT company FROM users WHERE id=1").fetchone()[0]
    return dict(c.execute("SELECT * FROM companies WHERE name=?", (me,)).fetchone())


def _job_of_mine(c, jid) -> dict:
    co = _my_company(c)
    return one(c, "SELECT * FROM jobs WHERE id=? AND company_id=?", (jid, co["id"]))


def person_v3(s: Site, request, c, me, p, connected, pending):
    exp = c.execute("SELECT * FROM experience WHERE user_id=? ORDER BY start DESC", (p["id"],)).fetchall()
    skills = c.execute("SELECT k.*, (SELECT COUNT(*) FROM endorsements e WHERE e.skill_id=k.id) AS n, EXISTS(SELECT 1 FROM "
                       "endorsements e WHERE e.skill_id=k.id AND e.endorser_id=?) AS mine FROM skills k WHERE k.user_id=? "
                       "ORDER BY pos", (me["id"], p["id"])).fetchall()
    otw = c.execute("SELECT open_to_work FROM profile_meta WHERE user_id=?", (p["id"],)).fetchone()
    pools = c.execute("SELECT * FROM talent_pools ORDER BY name").fetchall()
    in_pools = c.execute("SELECT t.name FROM pool_members m JOIN talent_pools t ON t.id=m.pool_id WHERE m.user_id=?",
                         (p["id"],)).fetchall()
    since = c.execute("SELECT since FROM connection_since WHERE user_id=?", (p["id"],)).fetchone()
    return s.render(request, "v3_person.html", p=p, connected=connected, pending=pending, exp=exp, skills=skills,
                    otw=bool(otw and otw[0]), pools=pools, in_pools=[x[0] for x in in_pools], since=since[0] if since else None)


def v3_routes(s: Site) -> None:
    app = s.app
    s.nav = s.nav + [("My profile", "/people/1"), ("Jobs", "/jobs"), ("Hiring", "/hiring"), ("Groups", "/groups"),
                     ("Hosting", "/hosting")]  # you are always user 1
    s.env.globals["today3"] = f"{TODAY3:%A, %B} {TODAY3.day}, {TODAY3.year}"  # the sim day, shown on every v3 page

    # ------------------------------------------------------------------------------------------ job seeker
    @app.get("/jobs")
    def jobs(request: Request, q: str = ""):
        s.user(request)
        args = [f"%{q}%"] * 2 if q else []
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT j.*, co.name AS company FROM jobs j JOIN companies co ON co.id=j.company_id"
                                     + (" WHERE (j.title LIKE ? OR co.name LIKE ?)" if q else "") + " ORDER BY j.posted DESC, j.id",
                                     args, 10)
        return s.render(request, "v3_jobs.html", rows=rows, pager=pager, q=q)

    @app.get("/jobs/{jid}")
    def job(request: Request, jid: int):
        me = s.user(request)
        with s.db() as c:
            j = one(c, "SELECT j.*, co.name AS company, co.industry FROM jobs j JOIN companies co ON co.id=j.company_id WHERE j.id=?", (jid,))
            mine = c.execute("SELECT * FROM applications WHERE job_id=? AND user_id=? ORDER BY id DESC", (jid, me["id"])).fetchone()
        return s.render(request, "v3_job.html", j=j, mine=mine, questions=[QUESTIONS[k] for k in j["questions"].split(",") if k])

    @app.post("/jobs/{jid}/apply")
    async def apply_start(request: Request, jid: int):
        me = s.user(request)
        await s.form(request)
        with s.db() as c:
            j = one(c, "SELECT * FROM jobs WHERE id=?", (jid,))
            if j["status"] != "open":
                return s.redirect(request, f"/jobs/{jid}", "This job is no longer accepting applications", err=True)
            a = c.execute("SELECT * FROM applications WHERE job_id=? AND user_id=? AND status IN ('draft', 'submitted')",
                          (jid, me["id"])).fetchone()
            if a and a["status"] == "submitted":
                return s.redirect(request, f"/jobs/{jid}", "You already applied to this job", err=True)
            if a:
                return s.redirect(request, f"/applications/{a['id']}", "Continue your saved application")
            cur = c.execute("INSERT INTO applications(job_id, user_id, status, stage, source, created, answers, resume, reason, version, "
                            "start_date, end_date) VALUES(?,?,'draft','','applied',?,'{}','','',1,'','')", (jid, me["id"], TODAY))
        return s.redirect(request, f"/applications/{cur.lastrowid}", "Application started")

    @app.get("/applications")
    def applications(request: Request):
        me = s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT a.*, j.title, co.name AS company FROM applications a JOIN jobs j ON j.id=a.job_id JOIN companies co "
                             "ON co.id=j.company_id WHERE a.user_id=? ORDER BY a.created DESC, a.id DESC", (me["id"],)).fetchall()
        return s.render(request, "v3_applications.html", rows=rows)

    @app.get("/applications/{aid}")
    def application(request: Request, aid: int):
        me = s.user(request)
        with s.db() as c:
            a = one(c, "SELECT * FROM applications WHERE id=? AND user_id=?", (aid, me["id"]))
            j = one(c, "SELECT j.*, co.name AS company FROM jobs j JOIN companies co ON co.id=j.company_id WHERE j.id=?", (a["job_id"],))
            resumes = c.execute("SELECT * FROM resumes ORDER BY id").fetchall()
            tok = token(c, request, "app", aid, a["version"])
        qs = [(k, QUESTIONS[k], k in YESNO_QUESTIONS) for k in j["questions"].split(",") if k]
        return s.render(request, "v3_application.html", a=a, j=j, qs=qs, resumes=resumes, tok=tok,
                        answers=json.loads(a["answers"] or "{}"))

    @app.post("/applications/{aid}/submit")
    async def application_submit(request: Request, aid: int):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            a = one(c, "SELECT * FROM applications WHERE id=? AND user_id=?", (aid, me["id"]))
            back = f"/applications/{aid}"
            if a["status"] != "draft":
                return s.redirect(request, back, "This application was already submitted", err=True)
            if not hmac.compare_digest(f.get("token", ""), token(c, request, "app", aid, a["version"])):
                return s.redirect(request, back, "Your application session expired; reload the page and try again", err=True)
            j = one(c, "SELECT * FROM jobs WHERE id=?", (a["job_id"],))
            if j["status"] != "open":
                return s.redirect(request, back, "This job is no longer accepting applications", err=True)
            if not c.execute("SELECT 1 FROM resumes WHERE name=?", (f.get("resume", ""),)).fetchone():
                return s.redirect(request, back, "Choose a resume", err=True)
            ans = {}
            for k in (x for x in j["questions"].split(",") if x):
                v = (f.get(f"q_{k}") or "").strip()
                if k in YESNO_QUESTIONS:
                    if v.capitalize() not in ("Yes", "No"):
                        return s.redirect(request, back, f"Answer: {QUESTIONS[k]}", err=True)
                    ans[k] = v.capitalize()
                else:
                    try:
                        ans[k] = str(int(float(v.replace(",", "").replace("$", ""))))
                    except ValueError:
                        return s.redirect(request, back, f"Enter a number: {QUESTIONS[k]}", err=True)
            c.execute("UPDATE applications SET status='submitted', stage='Applied', answers=?, resume=?, created=?, version=version+1 "
                      "WHERE id=?", (json.dumps(ans, sort_keys=True), f["resume"], TODAY, aid))
        return s.redirect(request, "/applications", "Application submitted")

    @app.get("/settings/job-preferences")
    def job_prefs(request: Request):
        s.user(request)
        with s.db() as c:
            p = dict(c.execute("SELECT key, value FROM prefs").fetchall())
        return s.render(request, "v3_prefs.html", p=p)

    # ------------------------------------------------------------------------------------------ hiring (ATS)
    @app.get("/hiring")
    def hiring(request: Request):
        s.user(request)
        with s.db() as c:
            co = _my_company(c)
            rows, pager = s.paginate(request, c, "SELECT j.*, u.name AS recruiter, (SELECT COUNT(*) FROM applications a WHERE "
                                     "a.job_id=j.id) AS applicants FROM jobs j LEFT JOIN users u ON u.id=j.recruiter_id WHERE "
                                     "j.company_id=? AND j.status='open' ORDER BY j.priority", (co["id"],), 15)
        return s.render(request, "v3_hiring.html", co=co, rows=rows, pager=pager)

    @app.get("/hiring/jobs/{jid}")
    def hiring_job(request: Request, jid: int, stage: str = ""):
        s.user(request)
        with s.db() as c:
            j = _job_of_mine(c, jid)
            panel = c.execute(f"SELECT id, name FROM users WHERE id IN ({j['panel'] or '0'}) ORDER BY name").fetchall()
            rec = c.execute("SELECT name FROM users WHERE id=?", (j["recruiter_id"],)).fetchone()
            team = c.execute("SELECT u.id, u.name, r.office FROM recruiters r JOIN users u ON u.id=r.user_id ORDER BY u.name").fetchall()
            sql = ("SELECT a.id, a.created, a.stage, a.source, u.name FROM applications a JOIN users u ON u.id=a.user_id "
                   "WHERE a.job_id=?" + (" AND a.stage=?" if stage else ""))
            rows, pager = _cursor_page(request, c, sql, [jid] + ([stage] if stage else []), 10, ("created", "id"))
            counts = dict(c.execute("SELECT stage, COUNT(*) FROM applications WHERE job_id=? GROUP BY stage", (jid,)).fetchall())
        return s.render(request, "v3_hiring_job.html", j=j, panel=panel, rec=rec[0] if rec else "", team=team, rows=rows,
                        pager=pager, stage=stage, stages=STAGES, counts=counts)

    @app.get("/hiring/applications/{aid}")
    def hiring_app(request: Request, aid: int):
        s.user(request)
        with s.db() as c:
            a = one(c, "SELECT a.*, u.name, u.headline, u.city FROM applications a JOIN users u ON u.id=a.user_id WHERE a.id=?", (aid,))
            j = _job_of_mine(c, a["job_id"])
            ref = c.execute("SELECT r.created, u.name FROM referrals r JOIN users u ON u.id=r.referrer_id WHERE r.job_id=? AND "
                            "r.candidate_id=? ORDER BY r.id", (j["id"], a["user_id"])).fetchone()
            cards = c.execute("SELECT s.*, u.name FROM scorecards s JOIN users u ON u.id=s.interviewer_id WHERE s.application_id=? "
                              "ORDER BY s.created, s.id", (aid,)).fetchall()
            booked = c.execute("SELECT s.start, u.name FROM slots s JOIN users u ON u.id=s.interviewer_id WHERE s.application_id=?",
                               (aid,)).fetchall()
            free = c.execute(f"SELECT s.id, s.start, u.name FROM slots s JOIN users u ON u.id=s.interviewer_id WHERE s.application_id "
                             f"IS NULL AND s.interviewer_id IN ({j['panel'] or '0'}) ORDER BY s.start, u.name").fetchall()
        return s.render(request, "v3_hiring_app.html", a=a, j=j, ref=ref, cards=cards, booked=booked, free=free,
                        stages=STAGES, reasons=REJECT_REASONS)

    @app.post("/api/hiring/applications/{aid}/stage")
    async def app_stage(request: Request, aid: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            a = one(c, "SELECT * FROM applications WHERE id=?", (aid,))
            _job_of_mine(c, a["job_id"])
            if (err := _if_match(request, a["version"])) is not None:
                return err
            stage, reason = body.get("stage"), str(body.get("reason") or "")
            if stage not in STAGES:
                return s.error(f"stage must be one of {', '.join(STAGES)}")
            if stage == "Rejected" and reason not in REJECT_REASONS:
                return s.error(f"A rejection needs a reason: {', '.join(REJECT_REASONS)}")
            c.execute("UPDATE applications SET stage=?, reason=?, version=version+1 WHERE id=?",
                      (stage, reason if stage == "Rejected" else "", aid))
        return s.ok(f"Moved to {stage}", stage=stage, version=a["version"] + 1)

    @app.post("/api/hiring/applications/{aid}/interview")
    async def app_book(request: Request, aid: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            a = one(c, "SELECT * FROM applications WHERE id=?", (aid,))
            j = _job_of_mine(c, a["job_id"])
            if (err := _if_match(request, a["version"])) is not None:
                return err
            try:
                sl = one(c, "SELECT * FROM slots WHERE id=?", (int(body.get("slot_id")),))
            except (TypeError, ValueError):
                return s.error("slot_id is required")
            if sl["application_id"] is not None:
                return s.error("That slot is already booked", 409)
            if str(sl["interviewer_id"]) not in j["panel"].split(","):
                return s.error("That interviewer is not on this posting's panel")
            c.execute("UPDATE slots SET application_id=? WHERE id=?", (aid, sl["id"]))
            c.execute("UPDATE applications SET version=version+1 WHERE id=?", (aid,))
        return s.ok(f"Interview booked for {sl['start']}", version=a["version"] + 1)

    @app.get("/hiring/slots")
    def hiring_slots(request: Request, day: str = ""):
        s.user(request)
        with s.db() as c:
            days = [x[0] for x in c.execute("SELECT DISTINCT substr(start, 1, 10) FROM slots ORDER BY 1")]
            day = day or days[0]
            rows = c.execute("SELECT s.*, u.name AS interviewer, cu.name AS candidate FROM slots s JOIN users u ON u.id=s.interviewer_id "
                             "LEFT JOIN applications a ON a.id=s.application_id LEFT JOIN users cu ON cu.id=a.user_id "
                             "WHERE substr(s.start, 1, 10)=? ORDER BY s.start, u.name", (day,)).fetchall()
        return s.render(request, "v3_slots.html", rows=rows, days=days, day=day)

    @app.post("/api/hiring/jobs/{jid}/recruiter")
    async def job_recruiter(request: Request, jid: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            j = _job_of_mine(c, jid)
            if (err := _if_match(request, j["version"])) is not None:
                return err
            try:
                rid = int(body.get("recruiter_id"))
            except (TypeError, ValueError):
                return s.error("recruiter_id is required")
            if not c.execute("SELECT 1 FROM recruiters WHERE user_id=?", (rid,)).fetchone():
                return s.error("Not a recruiter on your team")
            c.execute("UPDATE jobs SET recruiter_id=?, version=version+1 WHERE id=?", (rid, jid))
            name = c.execute("SELECT name FROM users WHERE id=?", (rid,)).fetchone()[0]
        return s.ok(f"Posting assigned to {name}", version=j["version"] + 1)

    def _spent(c) -> int:
        return c.execute("SELECT COALESCE(SUM(cost), 0) FROM promotions WHERE created LIKE ?", (TODAY[:7] + "%",)).fetchone()[0]

    @app.post("/api/hiring/jobs/{jid}/promotion/quote")
    async def promo_quote(request: Request, jid: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            j = _job_of_mine(c, jid)
            try:
                days = int(body.get("days"))
            except (TypeError, ValueError):
                return s.error("days is required")
            if not 1 <= days <= 60:
                return s.error("days must be 1-60")
            cost = days * PROMO_RATES[j["level"]]
            q = token(c, request, "promo", jid, days, j["version"])
        return s.ok(f"Quote: {days} days for ${cost}", quote_id=q, cost=cost, days=days)

    @app.post("/api/hiring/jobs/{jid}/promotion")
    async def promo_confirm(request: Request, jid: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            j = _job_of_mine(c, jid)
            try:
                days = int(body.get("days"))
            except (TypeError, ValueError):
                return s.error("days is required")
            if not hmac.compare_digest(str(body.get("quote_id") or ""), token(c, request, "promo", jid, days, j["version"])):
                return s.error("Invalid or expired quote; request a new quote")
            cost = days * PROMO_RATES[j["level"]]
            left = c.execute("SELECT promo_budget FROM v3_meta").fetchone()[0] - _spent(c)
            if cost > left:
                return s.error(f"This promotion (${cost}) exceeds the remaining budget (${left})")
            until = (TODAY3 + timedelta(days=days)).isoformat()
            c.execute("INSERT INTO promotions(job_id, days, cost, created) VALUES(?,?,?,?)", (jid, days, cost, TODAY))
            c.execute("UPDATE jobs SET promoted_until=?, version=version+1 WHERE id=?", (until, jid))
        return s.ok(f"Promoted until {until} (${cost})", promoted_until=until, remaining=left - cost)

    @app.get("/hiring/plan")
    def hiring_plan(request: Request):
        s.user(request)
        with s.db() as c:
            budget = c.execute("SELECT promo_budget FROM v3_meta").fetchone()[0]
            spent = _spent(c)
            promos = c.execute("SELECT p.*, j.title, j.city FROM promotions p JOIN jobs j ON j.id=p.job_id ORDER BY p.id").fetchall()
        return s.render(request, "v3_plan.html", budget=budget, spent=spent, rates=PROMO_RATES, promos=promos)

    @app.get("/hiring/team")
    def hiring_team(request: Request):
        s.user(request)
        with s.db() as c:
            co = _my_company(c)
            team = c.execute("SELECT u.id, u.name, r.office, r.joined, (SELECT COUNT(*) FROM jobs j WHERE j.recruiter_id=u.id AND "
                             "j.status='open' AND j.company_id=?) AS open FROM recruiters r JOIN users u ON u.id=r.user_id "
                             "ORDER BY r.joined", (co["id"],)).fetchall()
        return s.render(request, "v3_team.html", team=team)

    @app.get("/hiring/hires")
    def hiring_hires(request: Request):
        s.user(request)
        with s.db() as c:
            co = _my_company(c)
            rows, pager = s.paginate(request, c, "SELECT a.id, a.start_date, a.end_date, a.source, u.name, j.title, j.level FROM "
                                     "applications a JOIN users u ON u.id=a.user_id JOIN jobs j ON j.id=a.job_id WHERE a.stage='Hired' "
                                     "AND j.company_id=? ORDER BY a.start_date, a.id", (co["id"],), 10)
        return s.render(request, "v3_hires.html", rows=rows, pager=pager)

    @app.get("/hiring/no-poach")
    def no_poach(request: Request):
        s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT co.* FROM no_poach n JOIN companies co ON co.id=n.company_id ORDER BY co.name").fetchall()
        return s.render(request, "v3_policy.html", page="no-poach", rows=rows)

    @app.get("/hiring/playbook")
    def playbook(request: Request):
        s.user(request)
        return s.render(request, "v3_policy.html", page="playbook")

    @app.get("/hiring/referral-policy")
    def referral_policy(request: Request):
        s.user(request)
        with s.db() as c:
            co = _my_company(c)
        return s.render(request, "v3_policy.html", page="referrals", co=co)

    # ------------------------------------------------------------------------------------------ referrals
    @app.get("/referrals")
    def referrals(request: Request):
        me = s.user(request)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT r.*, u.name, j.title, j.city FROM referral_requests r JOIN users u ON "
                                     "u.id=r.from_id JOIN jobs j ON j.id=r.job_id ORDER BY r.created DESC, r.id DESC", (), 10)
            made = c.execute("SELECT r.*, u.name, j.title, j.city FROM referrals r JOIN users u ON u.id=r.candidate_id JOIN jobs j "
                             "ON j.id=r.job_id WHERE r.referrer_id=? ORDER BY r.created DESC, r.id DESC", (me["id"],)).fetchall()
        return s.render(request, "v3_referrals.html", rows=rows, pager=pager, made=made)

    @app.post("/referrals/{rid}/{action}")
    async def referral_act(request: Request, rid: int, action: str):
        me = s.user(request)
        await s.form(request)
        if action not in ("refer", "decline"):
            return s.redirect(request, "/referrals", "Unknown action", err=True)
        with s.db() as c:
            x = one(c, "SELECT r.*, u.name FROM referral_requests r JOIN users u ON u.id=r.from_id WHERE r.id=?", (rid,))
            if x["status"] != "pending":
                return s.redirect(request, "/referrals", "This request was already handled", err=True)
            if action == "refer":
                c.execute("INSERT INTO referrals(job_id, candidate_id, referrer_id, created) VALUES(?,?,?,?)",
                          (x["job_id"], x["from_id"], me["id"], TODAY))
            c.execute("UPDATE referral_requests SET status=? WHERE id=?", ("referred" if action == "refer" else "declined", rid))
        return s.redirect(request, "/referrals", f"{'Referred' if action == 'refer' else 'Declined'} {x['name']}")

    # ------------------------------------------------------------------------------------------ network extras
    @app.get("/network/sent")
    def sent(request: Request):
        me = s.user(request)
        with s.db() as c:
            rows, pager = _cursor_page(request, c, "SELECT r.id, r.created, u.id AS uid, u.name, u.headline FROM conn_requests r JOIN "
                                       "users u ON u.id=r.to_id WHERE r.from_id=? AND r.status='pending'", [me["id"]], 15, ("created", "id"))
        return s.render(request, "v3_sent.html", rows=rows, pager=pager)

    @app.post("/network/sent/{rid}/withdraw")
    async def withdraw(request: Request, rid: int):
        me = s.user(request)
        await s.form(request)
        with s.db() as c:
            x = one(c, "SELECT r.*, u.name FROM conn_requests r JOIN users u ON u.id=r.to_id WHERE r.id=? AND r.from_id=? AND "
                       "r.status='pending'", (rid, me["id"]))
            c.execute("UPDATE conn_requests SET status='withdrawn' WHERE id=?", (rid,))
        back = request.headers.get("referer") or "/network/sent"
        return s.redirect(request, back if "/network/sent" in back else "/network/sent", f"Withdrew invitation to {x['name']}")

    @app.get("/me/views")
    def views(request: Request):
        s.user(request)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT v.*, u.name, u.headline FROM profile_views v JOIN users u ON u.id=v.viewer_id "
                                     "ORDER BY v.viewed DESC, v.id", (), 10)
        return s.render(request, "v3_views.html", rows=rows, pager=pager)

    # ------------------------------------------------------------------------------------------ endorsements
    @app.get("/endorsements")
    def endorsements(request: Request):
        s.user(request)
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT r.*, u.name, u.headline, k.name AS skill FROM endorse_requests r JOIN users u "
                                     "ON u.id=r.from_id JOIN skills k ON k.id=r.skill_id ORDER BY r.created DESC, r.id DESC", (), 10)
        return s.render(request, "v3_endorsements.html", rows=rows, pager=pager)

    @app.post("/endorsements/{rid}/{action}")
    async def endorse_act(request: Request, rid: int, action: str):
        me = s.user(request)
        await s.form(request)
        if action not in ("endorse", "decline"):
            return s.redirect(request, "/endorsements", "Unknown action", err=True)
        with s.db() as c:
            x = one(c, "SELECT r.*, u.name, k.name AS skill FROM endorse_requests r JOIN users u ON u.id=r.from_id JOIN skills k ON "
                       "k.id=r.skill_id WHERE r.id=?", (rid,))
            if x["status"] != "pending":
                return s.redirect(request, "/endorsements", "This request was already handled", err=True)
            if action == "endorse":
                c.execute("INSERT OR IGNORE INTO endorsements VALUES(?,?,?)", (x["skill_id"], me["id"], TODAY))
            c.execute("UPDATE endorse_requests SET status=? WHERE id=?", ("endorsed" if action == "endorse" else "declined", rid))
        return s.redirect(request, "/endorsements", f"{'Endorsed' if action == 'endorse' else 'Declined'} {x['name']} for {x['skill']}")

    @app.post("/api/skills/{sid}/endorse")
    async def endorse_skill(request: Request, sid: int):
        me = s.user(request)
        want = bool((await s.json(request)).get("endorse", True))
        with s.db() as c:
            k = one(c, "SELECT * FROM skills WHERE id=?", (sid,))
            if k["user_id"] == me["id"]:
                return s.error("You can't endorse yourself")
            if want:
                c.execute("INSERT OR IGNORE INTO endorsements VALUES(?,?,?)", (sid, me["id"], TODAY))
            else:
                c.execute("DELETE FROM endorsements WHERE skill_id=? AND endorser_id=?", (sid, me["id"]))
            n = c.execute("SELECT COUNT(*) FROM endorsements WHERE skill_id=?", (sid,)).fetchone()[0]
        return s.ok(f"{'Endorsed' if want else 'Removed endorsement for'} {k['name']}", endorsed=want, count=n)

    # ------------------------------------------------------------------------------------------ talent pools
    @app.get("/talent")
    def talent(request: Request):
        s.user(request)
        with s.db() as c:
            pools = c.execute("SELECT t.*, (SELECT COUNT(*) FROM pool_members m WHERE m.pool_id=t.id) AS n FROM talent_pools t ORDER BY t.id").fetchall()
        return s.render(request, "v3_talent.html", pools=pools)

    @app.get("/talent/{pid}")
    def talent_pool(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            pool = one(c, "SELECT * FROM talent_pools WHERE id=?", (pid,))
            rows, pager = s.paginate(request, c, "SELECT m.added, u.id, u.name, u.headline, u.city FROM pool_members m JOIN users u ON "
                                     "u.id=m.user_id WHERE m.pool_id=? ORDER BY u.name", (pid,), 15)
        return s.render(request, "v3_pool.html", pool=pool, rows=rows, pager=pager)

    @app.post("/api/talent/{pid}/members")
    async def pool_add(request: Request, pid: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            pool = one(c, "SELECT * FROM talent_pools WHERE id=?", (pid,))
            try:
                u = one(c, "SELECT * FROM users WHERE id=?", (int(body.get("user_id")),))
            except (TypeError, ValueError):
                return s.error("user_id is required")
            if c.execute("SELECT 1 FROM pool_members WHERE pool_id=? AND user_id=?", (pid, u["id"])).fetchone():
                return s.error(f"{u['name']} is already in {pool['name']}")
            c.execute("INSERT INTO pool_members VALUES(?,?,?)", (pid, u["id"], TODAY))
        return s.ok(f"Added {u['name']} to {pool['name']}")

    # ------------------------------------------------------------------------------------------ groups
    @app.get("/groups")
    def groups(request: Request):
        me = s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT g.*, m.role, (SELECT COUNT(*) FROM group_requests r WHERE r.group_id=g.id AND r.status='pending') AS "
                             "pending, (SELECT COUNT(*) FROM group_posts p WHERE p.group_id=g.id AND p.status='pending') AS queued "
                             "FROM groups g JOIN group_members m ON m.group_id=g.id AND m.user_id=? ORDER BY g.name", (me["id"],)).fetchall()
        return s.render(request, "v3_groups.html", rows=rows)

    def _admin_group(c, gid, me):
        g = one(c, "SELECT * FROM groups WHERE id=?", (gid,))
        one(c, "SELECT 1 FROM group_members WHERE group_id=? AND user_id=? AND role='admin'", (gid, me["id"]))
        return g

    @app.get("/groups/{gid}")
    def group(request: Request, gid: int):
        me = s.user(request)
        with s.db() as c:
            g = _admin_group(c, gid, me)
            admins = c.execute("SELECT u.id, u.name FROM group_members m JOIN users u ON u.id=m.user_id WHERE m.group_id=? AND "
                               "m.role='admin' ORDER BY u.name", (gid,)).fetchall()
            n = c.execute("SELECT COUNT(*) FROM group_members WHERE group_id=? AND status='active'", (gid,)).fetchone()[0]
        return s.render(request, "v3_group.html", g=g, admins=admins, n=n, inds=g["industries"].split(","))

    @app.get("/groups/{gid}/requests")
    def group_requests(request: Request, gid: int):
        me = s.user(request)
        with s.db() as c:
            g = _admin_group(c, gid, me)
            rows, pager = s.paginate(request, c, "SELECT r.*, u.name, u.headline FROM group_requests r JOIN users u ON u.id=r.user_id "
                                     "WHERE r.group_id=? AND r.status='pending' ORDER BY r.created, r.id", (gid,), 10)
        return s.render(request, "v3_group_requests.html", g=g, rows=rows, pager=pager)

    @app.post("/groups/{gid}/requests/{rid}/{action}")
    async def group_request_act(request: Request, gid: int, rid: int, action: str):
        me = s.user(request)
        await s.form(request)
        back = f"/groups/{gid}/requests"
        if action not in ("approve", "decline"):
            return s.redirect(request, back, "Unknown action", err=True)
        with s.db() as c:
            _admin_group(c, gid, me)
            x = one(c, "SELECT r.*, u.name FROM group_requests r JOIN users u ON u.id=r.user_id WHERE r.id=? AND r.group_id=? AND "
                       "r.status='pending'", (rid, gid))
            if action == "approve":
                m = c.execute("SELECT status FROM group_members WHERE group_id=? AND user_id=?", (gid, x["user_id"])).fetchone()
                if m and m[0] == "banned":
                    return s.redirect(request, back, f"{x['name']} is banned from this group", err=True)
                c.execute("INSERT OR IGNORE INTO group_members VALUES(?,?,'member','active',?)", (gid, x["user_id"], TODAY))
            c.execute("UPDATE group_requests SET status=? WHERE id=?", ("approved" if action == "approve" else "declined", rid))
        return s.redirect(request, back, f"{'Approved' if action == 'approve' else 'Declined'} {x['name']}")

    @app.get("/groups/{gid}/members")
    def group_members(request: Request, gid: int):
        me = s.user(request)
        with s.db() as c:
            g = _admin_group(c, gid, me)
            rows, pager = s.paginate(request, c, "SELECT m.*, u.name, u.headline FROM group_members m JOIN users u ON u.id=m.user_id "
                                     "WHERE m.group_id=? ORDER BY u.name", (gid,), 15)
        return s.render(request, "v3_group_members.html", g=g, rows=rows, pager=pager)

    @app.get("/groups/{gid}/members/{uid}")
    def group_member(request: Request, gid: int, uid: int):
        me = s.user(request)
        with s.db() as c:
            g = _admin_group(c, gid, me)
            m = one(c, "SELECT m.*, u.name, u.headline FROM group_members m JOIN users u ON u.id=m.user_id WHERE m.group_id=? AND "
                       "m.user_id=?", (gid, uid))
            posts = c.execute("SELECT * FROM group_posts WHERE group_id=? AND author_id=? ORDER BY created DESC, id DESC", (gid, uid)).fetchall()
        return s.render(request, "v3_group_member.html", g=g, m=m, posts=posts)

    @app.post("/groups/{gid}/members/{uid}/ban")
    async def group_ban(request: Request, gid: int, uid: int):
        me = s.user(request)
        await s.form(request)
        with s.db() as c:
            _admin_group(c, gid, me)
            m = one(c, "SELECT m.*, u.name FROM group_members m JOIN users u ON u.id=m.user_id WHERE m.group_id=? AND m.user_id=?", (gid, uid))
            if m["role"] == "admin":
                return s.redirect(request, f"/groups/{gid}/members/{uid}", "Admins can't be banned", err=True)
            c.execute("UPDATE group_members SET status='banned' WHERE group_id=? AND user_id=?", (gid, uid))
        return s.redirect(request, f"/groups/{gid}/members/{uid}", f"Banned {m['name']} from the group")

    @app.get("/groups/{gid}/queue")
    def group_queue(request: Request, gid: int):
        me = s.user(request)
        with s.db() as c:
            g = _admin_group(c, gid, me)
            rows = c.execute("SELECT p.*, u.name FROM group_posts p JOIN users u ON u.id=p.author_id WHERE p.group_id=? AND "
                             "p.status='pending' ORDER BY p.created, p.id", (gid,)).fetchall()
            tok = token(c, request, "queue", gid, g["version"])
        return s.render(request, "v3_queue.html", g=g, rows=rows, tok=tok)

    @app.post("/groups/{gid}/queue")
    async def group_queue_commit(request: Request, gid: int):
        me = s.user(request)
        f = await s.form(request)
        back = f"/groups/{gid}/queue"
        with s.db() as c:
            g = _admin_group(c, gid, me)
            if not hmac.compare_digest(f.get("review_token", ""), token(c, request, "queue", gid, g["version"])):
                return s.redirect(request, back, "The queue changed since you opened it; reload and review again", err=True)
            n = 0
            for k, v in f.items():
                if k.startswith("decision_") and v in ("approve", "remove"):
                    cur = c.execute("UPDATE group_posts SET status=? WHERE id=? AND group_id=? AND status='pending'",
                                    ("published" if v == "approve" else "removed", int(k[9:]), gid))
                    n += cur.rowcount
            if not n:
                return s.redirect(request, back, "No decisions to apply", err=True)
            c.execute("UPDATE groups SET version=version+1 WHERE id=?", (gid,))
        return s.redirect(request, back, f"Applied {n} decision{'s' if n != 1 else ''}")

    # ------------------------------------------------------------------------------------------ hosted events
    @app.get("/hosting")
    def hosting(request: Request):
        s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT e.*, (SELECT COUNT(*) FROM registrations r WHERE r.event_id=e.id AND r.status='registered') AS reg, "
                             "(SELECT COUNT(*) FROM registrations r WHERE r.event_id=e.id AND r.status='waitlist') AS wl FROM "
                             "hosted_events e ORDER BY e.date").fetchall()
        return s.render(request, "v3_hosting.html", rows=rows)

    @app.get("/hosting/{eid}")
    def hosted(request: Request, eid: int):
        s.user(request)
        with s.db() as c:
            e = one(c, "SELECT * FROM hosted_events WHERE id=?", (eid,))
            regs = c.execute("SELECT r.*, u.name, u.company FROM registrations r JOIN users u ON u.id=r.user_id WHERE r.event_id=? "
                             "ORDER BY CASE r.status WHEN 'registered' THEN 0 WHEN 'waitlist' THEN 1 ELSE 2 END, r.created, r.id", (eid,)).fetchall()
        reg = sum(x["status"] == "registered" for x in regs)
        return s.render(request, "v3_hosted.html", e=e, regs=regs, reg=reg, comps=e["competitors"].split(","))

    @app.post("/api/hosting/{eid}/registrations/{rid}")
    async def registration(request: Request, eid: int, rid: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            e = one(c, "SELECT * FROM hosted_events WHERE id=?", (eid,))
            x = one(c, "SELECT * FROM registrations WHERE id=? AND event_id=?", (rid, eid))
            if (err := _if_match(request, e["version"])) is not None:
                return err
            st = body.get("status")
            if st not in ("registered", "declined"):
                return s.error("status must be registered or declined")
            if x["status"] != "waitlist":
                return s.error("Only waitlisted people can be admitted or declined")
            if st == "registered":
                n = c.execute("SELECT COUNT(*) FROM registrations WHERE event_id=? AND status='registered'", (eid,)).fetchone()[0]
                if n >= e["capacity"]:
                    return s.error("The event is full", 409)
            c.execute("UPDATE registrations SET status=? WHERE id=?", (st, rid))
            c.execute("UPDATE hosted_events SET version=version+1 WHERE id=?", (eid,))
        return s.ok("Admitted" if st == "registered" else "Declined", status=st, version=e["version"] + 1)

    # ------------------------------------------------------------------------------------------ contact merge
    @app.get("/contacts/{primary}/merge")
    def merge_preview(request: Request, primary: int, secondary: int):
        me = s.user(request)
        with s.db() as c:
            a = one(c, "SELECT c.*, m.added, m.bounced FROM contacts c JOIN contact_meta m ON m.contact_id=c.id WHERE c.id=? AND "
                       "c.owner_id=?", (primary, me["id"]))
            b = one(c, "SELECT c.*, m.added, m.bounced FROM contacts c JOIN contact_meta m ON m.contact_id=c.id WHERE c.id=? AND "
                       "c.owner_id=?", (secondary, me["id"]))
            tok = token(c, request, "merge", primary, secondary)
        return s.render(request, "v3_merge.html", a=a, b=b, tok=tok)

    @app.post("/contacts/merge")
    async def merge(request: Request):
        me = s.user(request)
        f = await s.form(request)
        try:
            pa, pb = int(f.get("primary")), int(f.get("secondary"))
        except (TypeError, ValueError):
            return s.redirect(request, "/contacts", "Choose two contacts to merge", err=True)
        with s.db() as c:
            if pa == pb or not hmac.compare_digest(f.get("merge_token", ""), token(c, request, "merge", pa, pb)):
                return s.redirect(request, "/contacts", "Open the merge preview again; this merge link is not valid", err=True)
            a = one(c, "SELECT * FROM contacts WHERE id=? AND owner_id=?", (pa, me["id"]))
            b = one(c, "SELECT * FROM contacts WHERE id=? AND owner_id=?", (pb, me["id"]))
            email = b["email"] if f.get("email") == "secondary" else a["email"]
            bounced = c.execute("SELECT bounced FROM contact_meta WHERE contact_id=?", (pb if f.get("email") == "secondary" else pa,)).fetchone()[0]
            c.execute("UPDATE contacts SET email=?, phone=? WHERE id=?", (email, a["phone"] or b["phone"], pa))
            c.execute("UPDATE contact_meta SET bounced=? WHERE contact_id=?", (bounced, pa))
            c.execute("DELETE FROM contacts WHERE id=?", (pb,))
            c.execute("DELETE FROM contact_meta WHERE contact_id=?", (pb,))
        return s.redirect(request, f"/contacts/{pa}", f"Merged {b['name']} into this contact")
