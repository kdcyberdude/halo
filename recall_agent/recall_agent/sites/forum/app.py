"""forum: a Reddit-like forum (forums, posts, votes, comments, replies, bio)."""
from pathlib import Path

from fastapi import HTTPException, Request

from ..base import Site, one

POSTS_SQL = ("SELECT p.*, u.username AS author, f.name AS forum, (SELECT COUNT(*) FROM comments c WHERE c.post_id=p.id) "
             "AS n_comments FROM posts p JOIN users u ON u.id=p.author_id JOIN forums f ON f.id=p.forum_id")


def create_app(db_path: str):
    s = Site("forum", "Postmill", db_path, Path(__file__).parent / "templates",
             nav=[("Home", "/"), ("Forums", "/forums"), ("Submit", "/submit"), ("Settings", "/settings")])
    app = s.app

    def listing(request, c, where="1=1", args=(), default_sort="new"):
        sort = request.query_params.get("sort", default_sort)
        order = "p.score DESC, p.id DESC" if sort == "top" else "p.created DESC, p.id DESC"
        rows, pager = s.paginate(request, c, f"{POSTS_SQL} WHERE {where} ORDER BY {order}", args, 10)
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
        return {"p": p, "vote": vote[0] if vote else 0, "comments": comments, "subscribed": subscribed}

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

    return app
