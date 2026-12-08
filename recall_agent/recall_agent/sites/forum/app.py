"""forum: a Reddit-like forum (forums, posts, votes, comments, replies, bio)."""
from datetime import timedelta
from pathlib import Path

from fastapi import HTTPException, Request

from ..base import Site, one
from ..hard import is_hard

POSTS_SQL = ("SELECT p.*, u.username AS author, f.name AS forum, (SELECT COUNT(*) FROM comments c WHERE c.post_id=p.id) "
             "AS n_comments FROM posts p JOIN users u ON u.id=p.author_id JOIN forums f ON f.id=p.forum_id")
POSTS_SQL_V3 = POSTS_SQL.replace("AS n_comments", "AS n_comments, (SELECT name FROM flairs WHERE id=p.flair_id) AS flair")


def create_app(db_path: str):
    s = Site("forum", "Postmill", db_path, Path(__file__).parent / "templates",
             nav=[("Home", "/"), ("Forums", "/forums"), ("Submit", "/submit"), ("Settings", "/settings")])
    app = s.app
    c0 = __import__("sqlite3").connect(db_path)  # v3 (hard pool) DBs carry the moderation tables; v3-only UI is gated on this
    s.v3 = c0.execute("SELECT 1 FROM sqlite_master WHERE name='moderators'").fetchone() is not None
    c0.close()

    def listing(request, c, where="1=1", args=(), default_sort="new"):
        sort = request.query_params.get("sort", default_sort)
        order = "p.score DESC, p.id DESC" if sort == "top" else "p.created DESC, p.id DESC"
        rows, pager = s.paginate(request, c, f"{POSTS_SQL_V3 if s.v3 else POSTS_SQL} WHERE {where} ORDER BY {order}", args, 10)
        return {"posts": rows, "pager": pager, "sort": sort}

    @app.get("/")
    def home(request: Request):
        s.user(request)
        with s.db() as c:
            ctx = listing(request, c)
        return s.render(request, "listing.html", heading="All posts", **ctx)

    @app.get("/search")
    def search(request: Request, q: str = ""):
        s.user(request)
        with s.db() as c:
            ctx = listing(request, c, "p.title LIKE ?", [f"%{q}%"])
        return s.render(request, "listing.html", heading=f"Search results for “{q}”", q=q, **ctx)

    @app.get("/forums")
    def forums(request: Request):
        me = s.user(request)
        with s.db() as c:
            rows = c.execute("SELECT f.*, (SELECT COUNT(*) FROM subscriptions s WHERE s.forum_id=f.id) AS subscribers, "
                             "EXISTS(SELECT 1 FROM subscriptions s WHERE s.forum_id=f.id AND s.user_id=?) AS subscribed "
                             "FROM forums f ORDER BY f.name", (me["id"],)).fetchall()
        return s.render(request, "forums.html", rows=rows)

    @app.post("/api/forums/{fid}/subscribe")
    async def subscribe(request: Request, fid: int):
        me = s.user(request)
        want = bool((await s.json(request)).get("subscribe", True))
        with s.db() as c:
            f = one(c, "SELECT * FROM forums WHERE id=?", (fid,))
            if want:
                c.execute("INSERT OR IGNORE INTO subscriptions VALUES(?,?)", (me["id"], fid))
            else:
                c.execute("DELETE FROM subscriptions WHERE user_id=? AND forum_id=?", (me["id"], fid))
        return s.ok(f"{'Subscribed to' if want else 'Unsubscribed from'} f/{f['name']}", subscribed=want)

    @app.get("/f/{name}")
    def forum(request: Request, name: str):
        me = s.user(request)
        with s.db() as c:
            f = one(c, "SELECT * FROM forums WHERE name=?", (name,))
            subscribed = bool(c.execute("SELECT 1 FROM subscriptions WHERE user_id=? AND forum_id=?", (me["id"], f["id"])).fetchone())
            ctx = listing(request, c, "p.forum_id=?", [f["id"]])
            if s.v3:
                ctx["mods"] = [r[0] for r in c.execute("SELECT u.username FROM moderators m JOIN users u ON u.id=m.user_id "
                                                       "WHERE m.forum_id=? ORDER BY m.added", (f["id"],))]
                ctx["is_mod"] = is_mod(c, f["id"], me["id"])
        return s.render(request, "listing.html", heading=f"f/{name}", forum=f, subscribed=subscribed, **ctx)

    @app.get("/submit")
    def submit_page(request: Request, forum: str = ""):
        s.user(request)
        with s.db() as c:
            fs = c.execute("SELECT * FROM forums ORDER BY name").fetchall()
        return s.render(request, "submit.html", forums=fs, selected=forum)

    @app.post("/submit")
    async def submit(request: Request):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            fo = c.execute("SELECT * FROM forums WHERE id=?", (f.get("forum_id") or 0,)).fetchone()
            if not fo or not f.get("title"):
                return s.redirect(request, "/submit", "Choose a forum and enter a title", err=True)
            cur = c.execute("INSERT INTO posts(forum_id, author_id, title, body, score, created) VALUES(?,?,?,?,1,datetime('now'))",
                            (fo["id"], me["id"], f["title"], f.get("body", "")))
            c.execute("INSERT INTO votes VALUES(?,?,1)", (me["id"], cur.lastrowid))
        return s.redirect(request, f"/posts/{cur.lastrowid}", "Your post was submitted")

    def post_ctx(c, pid, me):
        p = one(c, f"{POSTS_SQL} WHERE p.id=?", (pid,))
        vote = c.execute("SELECT value FROM votes WHERE user_id=? AND post_id=?", (me["id"], pid)).fetchone()
        comments = c.execute("SELECT c.*, u.username AS author FROM comments c JOIN users u ON u.id=c.author_id "
                             "WHERE post_id=? ORDER BY c.id", (pid,)).fetchall()
        subscribed = s.v2 and c.execute("SELECT 1 FROM subscriptions WHERE user_id=? AND forum_id=?",
                                        (me["id"], p["forum_id"])).fetchone() is not None
        ctx = {"p": p, "vote": vote[0] if vote else 0, "comments": comments, "subscribed": subscribed}
        if s.v3:
            ctx.update(v3_post_ctx(c, p, me))
        return ctx

    @app.get("/posts/{pid}")
    def post(request: Request, pid: int):
        me = s.user(request)
        with s.db() as c:
            ctx = post_ctx(c, pid, me)
        return s.render(request, "post.html", **ctx)

    @app.post("/api/posts/{pid}/vote")
    async def vote(request: Request, pid: int):
        me = s.user(request)
        try:
            value = int((await s.json(request)).get("direction", 0))
        except (TypeError, ValueError):
            value = 99
        if value not in (-1, 0, 1):
            return s.error("direction must be -1, 0 or 1")
        with s.db() as c:
            one(c, "SELECT id FROM posts WHERE id=?", (pid,))
            old = c.execute("SELECT value FROM votes WHERE user_id=? AND post_id=?", (me["id"], pid)).fetchone()
            c.execute("INSERT OR REPLACE INTO votes VALUES(?,?,?)", (me["id"], pid, value))
            c.execute("UPDATE posts SET score=score+? WHERE id=?", (value - (old[0] if old else 0), pid))
            score = c.execute("SELECT score FROM posts WHERE id=?", (pid,)).fetchone()[0]
        return s.ok("Vote recorded" if value else "Vote removed", score=score, vote=value)

    @app.post("/posts/{pid}/comments")
    async def comment(request: Request, pid: int):
        me = s.user(request)
        f = await s.form(request)
        parent = int(f["parent_id"]) if f.get("parent_id") else None
        with s.db() as c:
            one(c, "SELECT id FROM posts WHERE id=?", (pid,))
            if parent:
                one(c, "SELECT id FROM comments WHERE id=? AND post_id=?", (parent, pid))
            if not f.get("body"):
                return s.redirect(request, f"/posts/{pid}", "Comment can't be empty", err=True)
            c.execute("INSERT INTO comments(post_id, parent_id, author_id, body, created) VALUES(?,?,?,?,datetime('now'))",
                      (pid, parent, me["id"], f["body"]))
        return s.redirect(request, f"/posts/{pid}", "Your comment was posted")

    @app.get("/posts/{pid}/comments/{cid}/reply")
    def reply_page(request: Request, pid: int, cid: int):
        me = s.user(request)
        with s.db() as c:
            ctx = post_ctx(c, pid, me)
            parent = one(c, "SELECT c.*, u.username AS author FROM comments c JOIN users u ON u.id=c.author_id "
                            "WHERE c.id=? AND post_id=?", (cid, pid))
        return s.render(request, "reply.html", parent=parent, **ctx)

    @app.get("/posts/{pid}/edit")
    def edit_page(request: Request, pid: int):
        me = s.user(request)
        with s.db() as c:
            p = one(c, "SELECT * FROM posts WHERE id=?", (pid,))
        if p["author_id"] != me["id"]:
            raise HTTPException(403, "You can only edit your own posts")
        return s.render(request, "edit.html", p=p)

    @app.post("/posts/{pid}/edit")
    async def edit(request: Request, pid: int):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            p = one(c, "SELECT * FROM posts WHERE id=?", (pid,))
            if p["author_id"] != me["id"]:
                raise HTTPException(403, "You can only edit your own posts")
            c.execute("UPDATE posts SET title=?, body=? WHERE id=?", (f.get("title") or p["title"], f.get("body", ""), pid))
        return s.redirect(request, f"/posts/{pid}", "Post updated")

    @app.get("/u/{username}")
    def user_page(request: Request, username: str):
        s.user(request)
        with s.db() as c:
            u = one(c, "SELECT * FROM users WHERE username=?", (username,))
            ctx = listing(request, c, "p.author_id=?", [u["id"]])
        return s.render(request, "user.html", u=u, **ctx)

    @app.get("/settings")
    def settings(request: Request):
        s.user(request)
        return s.render(request, "settings.html")

    @app.post("/settings")
    async def settings_save(request: Request):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            c.execute("UPDATE users SET bio=? WHERE id=?", (f.get("bio", "")[:300], me["id"]))
        return s.redirect(request, f"/u/{me['username']}", "Profile updated")

    if s.v3:
        add_v3_routes(s, listing)
    if is_hard(db_path):  # hard set (version 4 DBs only): sites/forum/hard.py
        from .hard import register
        register(s)
    return app


def v3_post_ctx(c, p, me) -> dict:
    """Flair, author flair, comment state and (for moderators of the post's forum) the moderation controls."""
    mod = is_mod(c, p["forum_id"], me["id"])
    fl = c.execute("SELECT name FROM flairs WHERE id=?", (p["flair_id"],)).fetchone()
    uf = c.execute("SELECT text FROM user_flairs WHERE forum_id=? AND user_id=?", (p["forum_id"], p["author_id"])).fetchone()
    reason = c.execute("SELECT title FROM removal_reasons WHERE id=?", (p["removal_reason_id"],)).fetchone()
    return {"mod": mod, "flair": fl[0] if fl else None, "author_flair": uf[0] if uf else None,
            "removal_reason": reason[0] if reason else None,
            "comment_flairs": {r[0]: r[1] for r in c.execute("SELECT user_id, text FROM user_flairs WHERE forum_id=?", (p["forum_id"],))},
            "reasons": [dict(x) for x in c.execute("SELECT * FROM removal_reasons WHERE forum_id=? ORDER BY id", (p["forum_id"],))] if mod else [],
            "flairs": [dict(x) for x in c.execute("SELECT * FROM flairs WHERE forum_id=? ORDER BY id", (p["forum_id"],))] if mod else []}


# ------------------------------------------------------------------------------------- RecallBench v3 (hard pool)
def is_mod(c, fid, uid) -> bool:
    return c.execute("SELECT 1 FROM moderators WHERE forum_id=? AND user_id=?", (fid, uid)).fetchone() is not None


def ban_active(b) -> bool:
    from .seed import SITE_NOW, dt
    return not b["days"] or dt(b["created"]) + timedelta(days=b["days"]) > dt(SITE_NOW)


def ban_expires(b) -> str:
    from .seed import dt, ts
    return "never (permanent)" if not b["days"] else ts(dt(b["created"]) + timedelta(days=b["days"]))


BAN_DAYS = [(1, "1 day"), (3, "3 days"), (7, "7 days"), (30, "30 days"), (0, "Permanent")]


def add_v3_routes(s, listing):
    """Rules, wiki (revisions, edit conflicts), user comments, and the moderation tools of v3 data."""
    import hashlib
    import hmac

    from .seed import SITE_NOW, SPAM, STRIKE_REASON, RULES_FOOTER

    app = s.app

    def forum_of(c, name):
        return one(c, "SELECT * FROM forums WHERE name=?", (name,))

    def mod_forum(c, name, me):
        f = forum_of(c, name)
        if not is_mod(c, f["id"], me["id"]):
            raise HTTPException(403, f"You are not a moderator of f/{name}")
        return f

    def need_mod(c, fid, me):
        if not is_mod(c, fid, me["id"]):
            raise HTTPException(403, "You are not a moderator of this forum")

    def log(c, fid, me, action, post=None, comment=None, target=None, details=""):
        c.execute("INSERT INTO modlog(forum_id, mod_id, action, post_id, comment_id, target_id, details, created) "
                  "VALUES(?,?,?,?,?,?,?,?)", (fid, me["id"], action, post, comment, target, details, SITE_NOW))

    def uid_of(c, username):
        name = (username or "").strip()
        u = c.execute("SELECT id FROM users WHERE username=?", (name[2:] if name.startswith("u/") else name,)).fetchone()
        return u[0] if u else None

    def side(c, f, me):
        mods = [r[0] for r in c.execute("SELECT u.username FROM moderators m JOIN users u ON u.id=m.user_id "
                                        "WHERE m.forum_id=? ORDER BY m.added", (f["id"],))]
        return {"mods": mods, "is_mod": is_mod(c, f["id"], me["id"])}

    # ---------------------------------------------------------------------------------------- public pages
    @app.get("/f/{name}/rules")
    def rules_page(request: Request, name: str):
        me = s.user(request)
        with s.db() as c:
            f = forum_of(c, name)
            rules = c.execute("SELECT * FROM rules WHERE forum_id=? ORDER BY num", (f["id"],)).fetchall()
            ctx = side(c, f, me)
        return s.render(request, "v3_rules.html", forum=f, rules=rules, footer=RULES_FOOTER, **ctx)

    @app.get("/f/{name}/wiki")
    def wiki_index(request: Request, name: str):
        s.user(request)
        with s.db() as c:
            f = forum_of(c, name)
            pages = c.execute("SELECT * FROM wiki_pages WHERE forum_id=? ORDER BY slug", (f["id"],)).fetchall()
        return s.render(request, "v3_wiki_index.html", forum=f, pages=pages)

    def wiki_page_of(c, name, slug):
        f = forum_of(c, name)
        return f, one(c, "SELECT * FROM wiki_pages WHERE forum_id=? AND slug=?", (f["id"], slug))

    def can_edit_wiki(c, fid, me):
        return is_mod(c, fid, me["id"]) or c.execute("SELECT 1 FROM wiki_contributors WHERE forum_id=? AND user_id=?",
                                                     (fid, me["id"])).fetchone() is not None

    @app.get("/f/{name}/wiki/{slug}")
    def wiki_page(request: Request, name: str, slug: str):
        me = s.user(request)
        with s.db() as c:
            f, pg = wiki_page_of(c, name, slug)
            last = c.execute("SELECT r.*, u.username AS author FROM wiki_revisions r JOIN users u ON u.id=r.author_id "
                             "WHERE page_id=? AND rev=?", (pg["id"], pg["rev"])).fetchone()
            edit = can_edit_wiki(c, f["id"], me)
        return s.render(request, "v3_wiki_page.html", forum=f, pg=pg, body=pg["body"], rev=last, old=False, can_edit=edit)

    @app.get("/f/{name}/wiki/{slug}/history")
    def wiki_history(request: Request, name: str, slug: str):
        s.user(request)
        with s.db() as c:
            f, pg = wiki_page_of(c, name, slug)
            revs = c.execute("SELECT r.id, r.page_id, r.rev, r.author_id, r.comment, r.created, u.username AS author "
                             "FROM wiki_revisions r JOIN users u ON u.id=r.author_id WHERE page_id=? ORDER BY rev DESC",
                             (pg["id"],)).fetchall()
        return s.render(request, "v3_wiki_history.html", forum=f, pg=pg, revs=revs)

    @app.get("/f/{name}/wiki/{slug}/rev/{rev}")
    def wiki_rev(request: Request, name: str, slug: str, rev: int):
        me = s.user(request)
        with s.db() as c:
            f, pg = wiki_page_of(c, name, slug)
            x = one(c, "SELECT r.*, u.username AS author FROM wiki_revisions r JOIN users u ON u.id=r.author_id "
                       "WHERE page_id=? AND rev=?", (pg["id"], rev))
            edit = can_edit_wiki(c, f["id"], me)
        return s.render(request, "v3_wiki_page.html", forum=f, pg=pg, body=x["body"], rev=x, old=rev != pg["rev"], can_edit=edit)

    @app.get("/f/{name}/wiki/{slug}/edit")
    def wiki_edit_page(request: Request, name: str, slug: str, from_rev: int | None = None):
        me = s.user(request)
        with s.db() as c:
            f, pg = wiki_page_of(c, name, slug)
            if not can_edit_wiki(c, f["id"], me):
                raise HTTPException(403, "Only moderators and approved wiki contributors can edit this wiki")
            body = pg["body"]
            if from_rev:
                body = one(c, "SELECT body FROM wiki_revisions WHERE page_id=? AND rev=?", (pg["id"], from_rev))["body"]
        return s.render(request, "v3_wiki_edit.html", forum=f, pg=pg, body=body, from_rev=from_rev)

    @app.post("/f/{name}/wiki/{slug}/edit")
    async def wiki_edit(request: Request, name: str, slug: str):
        me = s.user(request)
        form = await s.form(request)
        with s.db() as c:
            f, pg = wiki_page_of(c, name, slug)
            if not can_edit_wiki(c, f["id"], me):
                raise HTTPException(403, "Only moderators and approved wiki contributors can edit this wiki")
            try:
                base = int(form.get("base_rev") or "")
            except ValueError:
                return s.error("base_rev (the revision you started editing from) is required")
            if base != pg["rev"]:
                resp = s.render(request, "v3_wiki_edit.html", forum=f, pg=pg, body=form.get("body", ""), from_rev=None,
                                conflict=f"Edit conflict: this page changed since you opened it (you started from revision "
                                         f"{base}, it is now at revision {pg['rev']}). Review the current text and save again.")
                resp.status_code = 409
                return resp
            body = (form.get("body") or "").replace("\r\n", "\n")
            if body == pg["body"]:
                return s.redirect(request, f"/f/{name}/wiki/{slug}", "No changes to save")
            c.execute("INSERT INTO wiki_revisions(page_id, rev, author_id, body, comment, created) VALUES(?,?,?,?,?,?)",
                      (pg["id"], pg["rev"] + 1, me["id"], body, form.get("comment", ""), SITE_NOW))
            c.execute("UPDATE wiki_pages SET rev=?, body=? WHERE id=?", (pg["rev"] + 1, body, pg["id"]))
        return s.redirect(request, f"/f/{name}/wiki/{slug}", f"Saved revision {pg['rev'] + 1}")

    @app.get("/u/{username}/comments")
    def user_comments(request: Request, username: str):
        s.user(request)
        with s.db() as c:
            u = one(c, "SELECT * FROM users WHERE username=?", (username,))
            rows, pager = s.paginate(request, c, "SELECT c.*, p.title, f.name AS forum FROM comments c JOIN posts p ON "
                                     "p.id=c.post_id JOIN forums f ON f.id=p.forum_id WHERE c.author_id=? ORDER BY c.created "
                                     "DESC, c.id DESC", (u["id"],), 10)
        return s.render(request, "v3_user_comments.html", u=u, rows=rows, pager=pager)

    # ------------------------------------------------------------------------------------------ mod pages
    @app.get("/f/{name}/mod")
    def mod_home(request: Request, name: str):
        me = s.user(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            n_queue = c.execute("SELECT COUNT(DISTINCT r.post_id) FROM reports r JOIN posts p ON p.id=r.post_id WHERE "
                                "p.forum_id=? AND r.resolved=0 AND p.status!='removed'", (f["id"],)).fetchone()[0]
            n_mail = c.execute("SELECT COUNT(*) FROM modmail WHERE forum_id=? AND archived=0", (f["id"],)).fetchone()[0]
        return s.render(request, "v3_mod_home.html", forum=f, n_queue=n_queue, n_mail=n_mail)

    @app.get("/f/{name}/mod/queue")
    def mod_queue(request: Request, name: str):
        me = s.user(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            rows, pager = s.paginate(request, c, f"{POSTS_SQL_V3} WHERE p.forum_id=? AND p.status!='removed' AND EXISTS("
                                     "SELECT 1 FROM reports r WHERE r.post_id=p.id AND r.resolved=0) ORDER BY p.created DESC, "
                                     "p.id DESC", (f["id"],), 10)
            for x in rows:
                x["reports"] = [dict(r) for r in c.execute("SELECT reason, created FROM reports WHERE post_id=? AND resolved=0 "
                                                           "ORDER BY id", (x["id"],))]
        return s.render(request, "v3_mod_queue.html", forum=f, rows=rows, pager=pager)

    @app.get("/f/{name}/mod/log")
    def mod_log(request: Request, name: str, mod: str = "", action: str = "", user: str = ""):
        me = s.user(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            where, args = ["l.forum_id=?"], [f["id"]]
            for col, v in (("m.username", mod), ("l.action", action), ("t.username", user)):
                if v:
                    where.append(f"{col}=?")
                    args.append(v)
            rows, pager = s.paginate(request, c, "SELECT l.*, m.username AS moderator, t.username AS target, p.title AS "
                                     "post_title FROM modlog l JOIN users m ON m.id=l.mod_id LEFT JOIN users t ON t.id=l.target_id "
                                     f"LEFT JOIN posts p ON p.id=l.post_id WHERE {' AND '.join(where)} ORDER BY l.created DESC, "
                                     "l.id DESC", args, 20)
            actions = [r[0] for r in c.execute("SELECT DISTINCT action FROM modlog ORDER BY action")]
        return s.render(request, "v3_mod_log.html", forum=f, rows=rows, pager=pager, actions=actions, fmod=mod,
                        faction=action, fuser=user)

    def ban_reasons(c, fid):
        return [f"Rule {x['num']}: {x['title']}" for x in c.execute("SELECT * FROM rules WHERE forum_id=? ORDER BY num", (fid,))] \
            + [SPAM, STRIKE_REASON, "Other"]

    @app.get("/f/{name}/mod/bans")
    def mod_bans(request: Request, name: str):
        me = s.user(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            rows = [dict(b) | {"expires": ban_expires(b)} for b in c.execute(
                "SELECT b.*, u.username FROM bans b JOIN users u ON u.id=b.user_id WHERE b.forum_id=? ORDER BY b.created DESC",
                (f["id"],)) if ban_active(b)]
            reasons = ban_reasons(c, f["id"])
        return s.render(request, "v3_mod_bans.html", forum=f, rows=rows, reasons=reasons, days=BAN_DAYS)

    def ban_token(request, fid, username, days, reason, note) -> str:
        msg = f"{fid}|{username}|{days}|{reason}|{note}".encode()
        return hmac.new(request.state.sess["csrf"].encode(), msg, hashlib.sha256).hexdigest()[:32]

    def ban_fields(c, f, form):
        username = (form.get("username") or "").strip()
        username = username[2:] if username.startswith("u/") else username
        u = c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if not u:
            return None, f"There is no user named {username or '(empty)'}"
        if is_mod(c, f["id"], u["id"]):
            return None, "You can't ban a moderator"
        try:
            days = int(form.get("days", ""))
        except ValueError:
            days = -1
        if days not in [x for x, _ in BAN_DAYS]:
            return None, "Choose a ban length"
        if form.get("reason") not in ban_reasons(c, f["id"]):
            return None, "Choose a ban reason"
        return {"username": u["username"], "uid": u["id"], "days": days, "reason": form["reason"],
                "note": (form.get("note") or "").strip()}, None

    @app.post("/f/{name}/mod/bans")
    async def ban_review(request: Request, name: str):
        """Step 1 of a ban: check the form and show the confirmation page (nothing is written yet)."""
        me = s.user(request)
        form = await s.form(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            x, err = ban_fields(c, f, form)
            if err:
                return s.redirect(request, f"/f/{name}/mod/bans", err, err=True)
            cur = c.execute("SELECT * FROM bans WHERE forum_id=? AND user_id=?", (f["id"], x["uid"])).fetchone()
            current = cur and ban_active(cur) and ban_expires(cur)
        tok = ban_token(request, f["id"], x["username"], x["days"], x["reason"], x["note"])
        return s.render(request, "v3_ban_confirm.html", forum=f, x=x, token=tok, current=current,
                        length=dict(BAN_DAYS)[x["days"]])

    @app.post("/f/{name}/mod/bans/confirm")
    async def ban_confirm(request: Request, name: str):
        """Step 2: the confirmation form carries a token bound to this session and to the exact ban shown."""
        me = s.user(request)
        form = await s.form(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            x, err = ban_fields(c, f, form)
            if err:
                return s.redirect(request, f"/f/{name}/mod/bans", err, err=True)
            if not hmac.compare_digest(form.get("confirm_token", ""), ban_token(request, f["id"], x["username"], x["days"],
                                                                                x["reason"], x["note"])):
                return s.redirect(request, f"/f/{name}/mod/bans", "This confirmation has expired or does not match the "
                                  "ban; start the ban again", err=True)
            c.execute("INSERT OR REPLACE INTO bans(forum_id, user_id, days, reason, note, created) VALUES(?,?,?,?,?,?)",
                      (f["id"], x["uid"], x["days"], x["reason"], x["note"], SITE_NOW))
            log(c, f["id"], me, "ban user", target=x["uid"],
                details=f"{'permanent' if not x['days'] else str(x['days']) + ' days'}: {x['reason']}")
        return s.redirect(request, f"/f/{name}/mod/bans", f"Banned u/{x['username']} from f/{name}")

    @app.post("/api/mod/forums/{fid}/bans/{uid}/lift")
    async def ban_lift(request: Request, fid: int, uid: int):
        me = s.user(request)
        await s.json(request)
        with s.db() as c:
            need_mod(c, fid, me)
            b = c.execute("SELECT * FROM bans WHERE forum_id=? AND user_id=?", (fid, uid)).fetchone()
            if not b or not ban_active(b):
                return s.error("This user is not banned", 404)
            c.execute("DELETE FROM bans WHERE forum_id=? AND user_id=?", (fid, uid))
            log(c, fid, me, "lift ban", target=uid)
        return s.ok("Ban lifted")

    @app.get("/f/{name}/mod/mail")
    def mod_mail(request: Request, name: str, archived: int = 0):
        me = s.user(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            rows, pager = s.paginate(request, c, "SELECT m.*, u.username, (SELECT COUNT(*) FROM modmail_messages x WHERE "
                                     "x.conv_id=m.id) AS n FROM modmail m JOIN users u ON u.id=m.user_id WHERE m.forum_id=? "
                                     "AND m.archived=? ORDER BY m.created DESC, m.id DESC", (f["id"], 1 if archived else 0), 10)
        return s.render(request, "v3_mod_mail.html", forum=f, rows=rows, pager=pager, archived=archived)

    @app.get("/f/{name}/mod/mail/{cid}")
    def mod_mail_conv(request: Request, name: str, cid: int):
        me = s.user(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            conv = one(c, "SELECT m.*, u.username FROM modmail m JOIN users u ON u.id=m.user_id WHERE m.id=? AND m.forum_id=?",
                       (cid, f["id"]))
            msgs = c.execute("SELECT x.*, u.username FROM modmail_messages x JOIN users u ON u.id=x.author_id WHERE conv_id=? "
                             "ORDER BY x.id", (cid,)).fetchall()
            b = c.execute("SELECT * FROM bans WHERE forum_id=? AND user_id=?", (f["id"], conv["user_id"])).fetchone()
            ban = dict(b) | {"expires": ban_expires(b)} if b and ban_active(b) else None
        return s.render(request, "v3_mod_conv.html", forum=f, conv=conv, msgs=msgs, ban=ban)

    @app.post("/f/{name}/mod/mail/{cid}/reply")
    async def mod_mail_reply(request: Request, name: str, cid: int):
        me = s.user(request)
        form = await s.form(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            one(c, "SELECT id FROM modmail WHERE id=? AND forum_id=?", (cid, f["id"]))
            if not form.get("body"):
                return s.redirect(request, f"/f/{name}/mod/mail/{cid}", "The reply can't be empty", err=True)
            c.execute("INSERT INTO modmail_messages(conv_id, author_id, body, created) VALUES(?,?,?,?)",
                      (cid, me["id"], form["body"], SITE_NOW))
        return s.redirect(request, f"/f/{name}/mod/mail/{cid}", "Reply sent")

    @app.post("/api/mod/mail/{cid}/archive")
    async def mod_mail_archive(request: Request, cid: int):
        me = s.user(request)
        want = bool((await s.json(request)).get("archived", True))
        with s.db() as c:
            conv = one(c, "SELECT * FROM modmail WHERE id=?", (cid,))
            need_mod(c, conv["forum_id"], me)
            c.execute("UPDATE modmail SET archived=? WHERE id=?", (int(want), cid))
        return s.ok("Conversation archived" if want else "Conversation moved to the inbox", archived=want)

    @app.get("/f/{name}/mod/flair")
    def mod_flair(request: Request, name: str):
        me = s.user(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            rows = c.execute("SELECT x.*, u.username FROM user_flairs x JOIN users u ON u.id=x.user_id WHERE forum_id=? "
                             "ORDER BY u.username", (f["id"],)).fetchall()
            post_flairs = c.execute("SELECT * FROM flairs WHERE forum_id=? ORDER BY id", (f["id"],)).fetchall()
        return s.render(request, "v3_mod_flair.html", forum=f, rows=rows, post_flairs=post_flairs)

    @app.post("/api/mod/forums/{fid}/user-flair")
    async def set_user_flair(request: Request, fid: int):
        me = s.user(request)
        body = await s.json(request)
        text = str(body.get("text") or "").strip()
        with s.db() as c:
            need_mod(c, fid, me)
            uid = uid_of(c, str(body.get("username") or ""))
            if not uid:
                return s.error("No such user")
            old = c.execute("SELECT text FROM user_flairs WHERE forum_id=? AND user_id=?", (fid, uid)).fetchone()
            if (old[0] if old else "") == text:
                return s.ok("No change", text=text)
            if text:
                c.execute("INSERT OR REPLACE INTO user_flairs VALUES(?,?,?)", (fid, uid, text[:64]))
            else:
                c.execute("DELETE FROM user_flairs WHERE forum_id=? AND user_id=?", (fid, uid))
            log(c, fid, me, "user flair", target=uid, details=text or "(removed)")
        return s.ok("User flair saved" if text else "User flair removed", text=text)

    @app.get("/f/{name}/mod/wiki-contributors")
    def mod_contributors(request: Request, name: str):
        me = s.user(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            rows = c.execute("SELECT w.*, u.username FROM wiki_contributors w JOIN users u ON u.id=w.user_id WHERE forum_id=? "
                             "ORDER BY u.username", (f["id"],)).fetchall()
        return s.render(request, "v3_mod_contributors.html", forum=f, rows=rows)

    @app.post("/f/{name}/mod/wiki-contributors")
    async def add_contributor(request: Request, name: str):
        me = s.user(request)
        form = await s.form(request)
        with s.db() as c:
            f = mod_forum(c, name, me)
            uid = uid_of(c, form.get("username", ""))
            if not uid:
                return s.redirect(request, f"/f/{name}/mod/wiki-contributors", "No such user", err=True)
            if c.execute("SELECT 1 FROM wiki_contributors WHERE forum_id=? AND user_id=?", (f["id"], uid)).fetchone():
                return s.redirect(request, f"/f/{name}/mod/wiki-contributors", "Already a wiki contributor")
            c.execute("INSERT INTO wiki_contributors VALUES(?,?,?)", (f["id"], uid, SITE_NOW))
            log(c, f["id"], me, "add wiki contributor", target=uid)
        return s.redirect(request, f"/f/{name}/mod/wiki-contributors", "Wiki contributor added")

    # ------------------------------------------------------------------------------------ post moderation
    def mod_post(c, pid, me):
        p = one(c, "SELECT * FROM posts WHERE id=?", (pid,))
        need_mod(c, p["forum_id"], me)
        return p

    @app.post("/api/mod/posts/{pid}/remove")
    async def mod_remove(request: Request, pid: int):
        me = s.user(request)
        body = await s.json(request)
        with s.db() as c:
            p = mod_post(c, pid, me)
            reason = c.execute("SELECT * FROM removal_reasons WHERE id=? AND forum_id=?",
                               (body.get("reason_id") if isinstance(body.get("reason_id"), int) else
                                int(body["reason_id"]) if str(body.get("reason_id", "")).isdigit() else 0, p["forum_id"])).fetchone()
            if not reason:
                return s.error("Choose one of this forum's removal reasons (reason_id)")
            if p["status"] == "removed" and p["removal_reason_id"] == reason["id"]:
                return s.ok("Already removed", status="removed")
            c.execute("UPDATE posts SET status='removed', removal_reason_id=? WHERE id=?", (reason["id"], pid))
            c.execute("UPDATE reports SET resolved=1 WHERE post_id=? AND resolved=0", (pid,))
            log(c, p["forum_id"], me, "remove post", post=pid, target=p["author_id"], details=reason["title"])
        return s.ok(f"Post removed ({reason['title']})", status="removed")

    @app.post("/api/mod/posts/{pid}/approve")
    async def mod_approve(request: Request, pid: int):
        me = s.user(request)
        await s.json(request)
        with s.db() as c:
            p = mod_post(c, pid, me)
            open_reports = c.execute("SELECT COUNT(*) FROM reports WHERE post_id=? AND resolved=0", (pid,)).fetchone()[0]
            if p["status"] == "approved" and not open_reports:
                return s.ok("Already approved", status="approved")
            c.execute("UPDATE posts SET status='approved', removal_reason_id=NULL WHERE id=?", (pid,))
            c.execute("UPDATE reports SET resolved=1 WHERE post_id=? AND resolved=0", (pid,))
            log(c, p["forum_id"], me, "approve post", post=pid, target=p["author_id"])
        return s.ok("Post approved", status="approved")

    @app.post("/api/mod/posts/{pid}/flair")
    async def mod_flair_post(request: Request, pid: int):
        me = s.user(request)
        body = await s.json(request)
        with s.db() as c:
            p = mod_post(c, pid, me)
            raw = body.get("flair_id")
            fl = None
            if raw not in (None, "", 0, "0"):
                fl = c.execute("SELECT * FROM flairs WHERE id=? AND forum_id=?", (int(raw) if str(raw).isdigit() else 0,
                                                                                 p["forum_id"])).fetchone()
                if not fl:
                    return s.error("Choose one of this forum's flairs (flair_id)")
            new = fl["id"] if fl else None
            if new == p["flair_id"]:
                return s.ok("No change", flair=fl["name"] if fl else None)
            c.execute("UPDATE posts SET flair_id=? WHERE id=?", (new, pid))
            log(c, p["forum_id"], me, "flair post", post=pid, target=p["author_id"], details=fl["name"] if fl else "(none)")
        return s.ok(f"Flair set to {fl['name']}" if fl else "Flair removed", flair=fl["name"] if fl else None)

    @app.post("/api/mod/posts/{pid}/pin")
    async def mod_pin(request: Request, pid: int):
        me = s.user(request)
        body = await s.json(request)
        try:
            slot = int(body.get("slot", -1))
        except (TypeError, ValueError):
            slot = -1
        if slot not in (0, 1, 2):
            return s.error("slot must be 0 (not pinned), 1 or 2")
        with s.db() as c:
            p = mod_post(c, pid, me)
            if p["pinned"] == slot:
                return s.ok("No change", slot=slot)
            if slot:
                other = c.execute("SELECT id, title FROM posts WHERE forum_id=? AND pinned=? AND id!=?",
                                  (p["forum_id"], slot, pid)).fetchone()
                if other:
                    return s.error(f"Announcement slot {slot} is taken by \u201c{other['title']}\u201d; unpin it first", 409)
            c.execute("UPDATE posts SET pinned=? WHERE id=?", (slot, pid))
            log(c, p["forum_id"], me, "pin post" if slot else "unpin post", post=pid, target=p["author_id"],
                details=f"slot {slot}" if slot else "")
        return s.ok(f"Pinned as announcement {slot}" if slot else "Unpinned", slot=slot)

    @app.post("/api/mod/posts/{pid}/lock")
    async def mod_lock(request: Request, pid: int):
        me = s.user(request)
        want = bool((await s.json(request)).get("locked", True))
        with s.db() as c:
            p = mod_post(c, pid, me)
            if bool(p["locked"]) == want:
                return s.ok("No change", locked=want)
            c.execute("UPDATE posts SET locked=? WHERE id=?", (int(want), pid))
            log(c, p["forum_id"], me, "lock post" if want else "unlock post", post=pid, target=p["author_id"])
        return s.ok("Post locked" if want else "Post unlocked", locked=want)

    @app.post("/api/mod/comments/{cid}/remove")
    async def mod_remove_comment(request: Request, cid: int):
        me = s.user(request)
        await s.json(request)
        with s.db() as c:
            x = one(c, "SELECT c.*, p.forum_id FROM comments c JOIN posts p ON p.id=c.post_id WHERE c.id=?", (cid,))
            need_mod(c, x["forum_id"], me)
            if x["status"] == "removed":
                return s.ok("Already removed")
            c.execute("UPDATE comments SET status='removed' WHERE id=?", (cid,))
            log(c, x["forum_id"], me, "remove comment", post=x["post_id"], comment=cid, target=x["author_id"])
        return s.ok("Comment removed")
