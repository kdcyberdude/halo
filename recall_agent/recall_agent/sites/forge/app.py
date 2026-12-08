"""forge: a GitLab-like code forge (projects, issues, milestones, members, follow, status)."""
from pathlib import Path

from fastapi import Request

from ..base import Site, one
from ..hard import is_hard
from .seed import ROLES


def create_app(db_path: str):
    s = Site("forge", "Forge", db_path, Path(__file__).parent / "templates",
             nav=[("Projects", "/"), ("Users", "/users"), ("Set status", "/profile/status")])
    app = s.app
    with s.db() as c:  # v3 (hard pool) DBs carry merge_requests; v3-only pages and routes are gated on this flag
        s.v3 = c.execute("SELECT 1 FROM sqlite_master WHERE name='merge_requests'").fetchone() is not None
    if s.v3:
        s.nav = s.nav + [("Help", "/help")]

    def project(c, pid):
        return one(c, "SELECT p.*, u.username AS owner FROM projects p JOIN users u ON u.id=p.owner_id WHERE p.id=?", (pid,))

    def issue(c, pid, num):
        return one(c, "SELECT i.*, a.username AS assignee, m.title AS milestone FROM issues i "
                      "LEFT JOIN users a ON a.id=i.assignee_id LEFT JOIN milestones m ON m.id=i.milestone_id "
                      "WHERE i.project_id=? AND i.number=?", (pid, num))

    @app.get("/")
    def dashboard(request: Request, q: str = ""):
        s.user(request)
        args = [f"%{q}%"] if q else []
        order = "p.stars DESC, p.name" if s.v2 and request.query_params.get("sort") == "stars" else "p.name"
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT p.*, u.username AS owner, (SELECT COUNT(*) FROM issues i WHERE "
                                     "i.project_id=p.id AND i.state='open') AS open_issues FROM projects p JOIN users u "
                                     "ON u.id=p.owner_id" + (" WHERE p.name LIKE ?" if q else "") + f" ORDER BY {order}", args, 8)
        return s.render(request, "dashboard.html", rows=rows, pager=pager, q=q)

    @app.get("/users")
    def users(request: Request, q: str = ""):
        s.user(request)
        args = [f"%{q}%"] * 2 if q else []
        with s.db() as c:
            rows, pager = s.paginate(request, c, "SELECT * FROM users" + (" WHERE username LIKE ? OR name LIKE ?" if q else "")
                                     + " ORDER BY username", args, 10)
        return s.render(request, "users.html", rows=rows, pager=pager, q=q)

    @app.get("/users/{uid}")
    def user_page(request: Request, uid: int):
        me = s.user(request)
        with s.db() as c:
            u = one(c, "SELECT * FROM users WHERE id=?", (uid,))
            following = bool(c.execute("SELECT 1 FROM follows WHERE follower_id=? AND followee_id=?", (me["id"], uid)).fetchone())
            followers = c.execute("SELECT COUNT(*) FROM follows WHERE followee_id=?", (uid,)).fetchone()[0]
            projects = c.execute("SELECT p.id, p.name, m.role FROM members m JOIN projects p ON p.id=m.project_id "
                                 "WHERE m.user_id=? ORDER BY p.name", (uid,)).fetchall()
        return s.render(request, "user.html", u=u, following=following, followers=followers, projects=projects)

    @app.post("/api/users/{uid}/follow")
    async def follow(request: Request, uid: int):
        me = s.user(request)
        want = bool((await s.json(request)).get("follow", True))
        with s.db() as c:
            one(c, "SELECT id FROM users WHERE id=?", (uid,))
            if uid == me["id"]:
                return s.error("You cannot follow yourself")
            if want:
                c.execute("INSERT OR IGNORE INTO follows VALUES(?,?)", (me["id"], uid))
            else:
                c.execute("DELETE FROM follows WHERE follower_id=? AND followee_id=?", (me["id"], uid))
        return s.ok("Following" if want else "Unfollowed", following=want)

    @app.get("/profile/status")
    def status_page(request: Request):
        s.user(request)
        return s.render(request, "status.html")

    @app.post("/profile/status")
    async def status_save(request: Request):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            c.execute("UPDATE users SET status_message=? WHERE id=?", (f.get("message", "")[:100], me["id"]))
        return s.redirect(request, f"/users/{me['id']}", "Status updated")

    @app.get("/projects/{pid}")
    def project_page(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            counts = dict(c.execute("SELECT state, COUNT(*) FROM issues WHERE project_id=? GROUP BY state", (pid,)).fetchall())
            starred = s.v2 and c.execute("SELECT 1 FROM stars WHERE user_id=? AND project_id=?",
                                         (request.state.sess["user_id"], pid)).fetchone() is not None
        return s.render(request, "project.html", p=p, counts=counts, starred=starred)

    @app.get("/projects/{pid}/issues")
    def issues(request: Request, pid: int, state: str = "open", q: str = "", label: str = "", assignee: str = "",
               milestone: str = ""):
        s.user(request)
        where, args = ["i.project_id=?"], [pid]
        if state in ("open", "closed"):
            where.append("i.state=?")
            args.append(state)
        if q:
            where.append("i.title LIKE ?")
            args.append(f"%{q}%")
        if label:
            where.append("EXISTS(SELECT 1 FROM issue_labels il JOIN labels l ON l.id=il.label_id WHERE il.issue_id=i.id AND l.name=?)")
            args.append(label)
        if assignee:
            where.append("a.username=?" if assignee != "none" else "i.assignee_id IS NULL")
            args += [assignee] if assignee != "none" else []
        if milestone:
            where.append("m.title=?")
            args.append(milestone)
        filters = {k: v for k, v in (("label", label), ("assignee", assignee), ("milestone", milestone)) if v}
        with s.db() as c:
            p = project(c, pid)
            counts = dict(c.execute("SELECT state, COUNT(*) FROM issues WHERE project_id=? GROUP BY state", (pid,)).fetchall())
            per = 10
            if s.v3:
                try:
                    per = int(request.query_params.get("per_page", 20))
                except ValueError:
                    per = 20
                per = per if per in (20, 50, 100) else 20
            rows, pager = s.paginate(request, c, "SELECT i.*, a.username AS assignee, m.title AS milestone, (SELECT group_concat("
                                     "l.name, ',') FROM issue_labels il JOIN labels l ON l.id=il.label_id WHERE il.issue_id=i.id) "
                                     "AS labels FROM issues i LEFT JOIN users a ON a.id=i.assignee_id LEFT JOIN milestones m ON "
                                     f"m.id=i.milestone_id WHERE {' AND '.join(where)} ORDER BY i.number DESC", args, per)
            opts = {"label": [x[0] for x in c.execute("SELECT name FROM labels WHERE project_id=? ORDER BY name", (pid,))],
                    "assignee": [x[0] for x in c.execute("SELECT u.username FROM members m JOIN users u ON u.id=m.user_id "
                                                         "WHERE m.project_id=? ORDER BY u.username", (pid,))],
                    "milestone": [x[0] for x in c.execute("SELECT title FROM milestones WHERE project_id=? ORDER BY due_date", (pid,))]}
        for r in rows:
            r["labels"] = r["labels"].split(",") if r["labels"] else []
        if s.v3:
            return s.render(request, "v3_issues.html", p=p, rows=rows, pager=pager, state=state, q=q, counts=counts,
                            filters=filters, opts=opts, per=per)
        return s.render(request, "issues.html", p=p, rows=rows, pager=pager, state=state, q=q, counts=counts, filters=filters,
                        opts=opts)

    @app.get("/projects/{pid}/issues/new")
    def issue_new(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            ms = c.execute("SELECT * FROM milestones WHERE project_id=?", (pid,)).fetchall()
        return s.render(request, "issue_new.html", p=p, milestones=ms)

    @app.post("/projects/{pid}/issues")
    async def issue_create(request: Request, pid: int):
        me = s.user(request)
        f = await s.form(request)
        if not f.get("title"):
            return s.redirect(request, f"/projects/{pid}/issues/new", "Title can't be blank", err=True)
        with s.db() as c:
            project(c, pid)
            num = c.execute("SELECT COALESCE(MAX(number), 0) + 1 FROM issues WHERE project_id=?", (pid,)).fetchone()[0]
            c.execute("INSERT INTO issues(project_id, number, title, body, state, author_id, milestone_id, created) "
                      "VALUES(?,?,?,?,'open',?,?,date('now'))",
                      (pid, num, f["title"], f.get("description", ""), me["id"], int(f["milestone_id"]) if f.get("milestone_id") else None))
        return s.redirect(request, f"/projects/{pid}/issues/{num}", f"Issue #{num} created")

    @app.get("/projects/{pid}/issues/{num}")
    def issue_page(request: Request, pid: int, num: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            i = issue(c, pid, num)
            i["labels"] = [x[0] for x in c.execute("SELECT l.name FROM issue_labels il JOIN labels l ON l.id=il.label_id "
                                                   "WHERE il.issue_id=? ORDER BY l.name", (i["id"],))]
            i["author"] = c.execute("SELECT username FROM users WHERE id=?", (i["author_id"],)).fetchone()[0]
            comments = c.execute("SELECT ic.*, u.username FROM issue_comments ic JOIN users u ON u.id=ic.author_id "
                                 "WHERE issue_id=? ORDER BY ic.id", (i["id"],)).fetchall()
            team = c.execute("SELECT u.id, u.username FROM members m JOIN users u ON u.id=m.user_id WHERE m.project_id=? "
                             "ORDER BY u.username", (pid,)).fetchall()
        if s.v3:
            from .v3 import issue_extras
            with s.db() as c:
                extra = issue_extras(c, p, i, request.state.sess["user_id"])
            return s.render(request, "v3_issue.html", p=p, i=i, comments=comments, team=team, **extra)
        return s.render(request, "issue.html", p=p, i=i, comments=comments, team=team)

    @app.post("/projects/{pid}/issues/{num}/state")
    async def issue_state(request: Request, pid: int, num: int):
        s.user(request)
        f = await s.form(request)
        new = "closed" if f.get("state_event") == "close" else "open"
        with s.db() as c:
            i = issue(c, pid, num)
            c.execute("UPDATE issues SET state=? WHERE id=?", (new, i["id"]))
        return s.redirect(request, f"/projects/{pid}/issues/{num}", f"Issue #{num} {'closed' if new == 'closed' else 'reopened'}")

    @app.post("/projects/{pid}/issues/{num}/comments")
    async def issue_comment(request: Request, pid: int, num: int):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            i = issue(c, pid, num)
            if f.get("body"):
                c.execute("INSERT INTO issue_comments(issue_id, author_id, body, created) VALUES(?,?,?,date('now'))",
                          (i["id"], me["id"], f["body"]))
        return s.redirect(request, f"/projects/{pid}/issues/{num}", "Comment added")

    @app.post("/api/projects/{pid}/issues/{num}/assignee")
    async def issue_assign(request: Request, pid: int, num: int):
        s.user(request)
        uname = str((await s.json(request)).get("assignee_username") or "")
        with s.db() as c:
            i = issue(c, pid, num)
            if not uname:
                c.execute("UPDATE issues SET assignee_id=NULL WHERE id=?", (i["id"],))
                return s.ok("Assignee removed", assignee=None)
            u = c.execute("SELECT u.id FROM users u JOIN members m ON m.user_id=u.id AND m.project_id=? WHERE u.username=?",
                          (pid, uname)).fetchone()
            if not u:
                return s.error(f"{uname} is not a member of this project")
            c.execute("UPDATE issues SET assignee_id=? WHERE id=?", (u["id"], i["id"]))
        return s.ok(f"Assigned to {uname}", assignee=uname)

    @app.get("/projects/{pid}/milestones")
    def milestones(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            rows = c.execute("SELECT m.*, (SELECT COUNT(*) FROM issues i WHERE i.milestone_id=m.id) AS n_issues "
                             "FROM milestones m WHERE project_id=? ORDER BY due_date", (pid,)).fetchall()
        return s.render(request, "v3_milestones.html" if s.v3 else "milestones.html", p=p, rows=rows)

    @app.get("/projects/{pid}/milestones/new")
    def milestone_new(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
        return s.render(request, "milestone_new.html", p=p)

    @app.post("/projects/{pid}/milestones")
    async def milestone_create(request: Request, pid: int):
        s.user(request)
        f = await s.form(request)
        if not f.get("title"):
            return s.redirect(request, f"/projects/{pid}/milestones/new", "Title can't be blank", err=True)
        with s.db() as c:
            project(c, pid)
            c.execute("INSERT INTO milestones(project_id, title, due_date, description) VALUES(?,?,?,?)",
                      (pid, f["title"], f.get("due_date", ""), f.get("description", "")))
        return s.redirect(request, f"/projects/{pid}/milestones", f"Milestone {f['title']} created")

    @app.get("/projects/{pid}/members")
    def members(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            rows = c.execute(f"SELECT u.id, u.username, u.name, m.role{', u.external, u.state, m.last_activity, m.expires_at' if s.v3 else ''} "
                             "FROM members m JOIN users u ON u.id=m.user_id WHERE m.project_id=? ORDER BY u.username", (pid,)).fetchall()
        return s.render(request, "v3_members.html" if s.v3 else "members.html", p=p, rows=rows, roles=ROLES)

    @app.post("/projects/{pid}/members")
    async def member_add(request: Request, pid: int):
        s.user(request)
        f = await s.form(request)
        role = f.get("access_level", "")
        with s.db() as c:
            project(c, pid)
            u = c.execute("SELECT id FROM users WHERE username=?", (f.get("username", "").lstrip("@"),)).fetchone()
            if not u or role not in ROLES:
                return s.redirect(request, f"/projects/{pid}/members", "Unknown user or role", err=True)
            if s.v3:  # v3 members have last_activity / expires_at too: a re-invite changes the role only
                c.execute("INSERT INTO members(project_id, user_id, role) VALUES(?,?,?) "
                          "ON CONFLICT(project_id, user_id) DO UPDATE SET role=excluded.role", (pid, u["id"], role))
            else:
                c.execute("INSERT OR REPLACE INTO members VALUES(?,?,?)", (pid, u["id"], role))
        return s.redirect(request, f"/projects/{pid}/members", f"{f['username']} was added as {role}")

    if s.v2:
        @app.post("/api/projects/{pid}/star")
        async def star(request: Request, pid: int):
            me = s.user(request)
            want = bool((await s.json(request)).get("star", True))
            with s.db() as c:
                p = project(c, pid)
                has = c.execute("SELECT 1 FROM stars WHERE user_id=? AND project_id=?", (me["id"], pid)).fetchone() is not None
                if want and not has:
                    c.execute("INSERT INTO stars VALUES(?,?)", (me["id"], pid))
                    c.execute("UPDATE projects SET stars=stars+1 WHERE id=?", (pid,))
                elif not want and has:
                    c.execute("DELETE FROM stars WHERE user_id=? AND project_id=?", (me["id"], pid))
                    c.execute("UPDATE projects SET stars=stars-1 WHERE id=?", (pid,))
                n = c.execute("SELECT stars FROM projects WHERE id=?", (pid,)).fetchone()[0]
            return s.ok(f"{'Starred' if want else 'Unstarred'} {p['name']}", starred=want, stars=n)
    if s.v3:
        from .v3 import add_v3_routes
        add_v3_routes(s, app, project, issue)
    if is_hard(db_path):  # hard set (version 4 DBs only): sites/forge/hard.py
        from .hard import register
        register(s)
    return app
