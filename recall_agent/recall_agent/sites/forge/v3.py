"""forge v3 (hard pool) pages and endpoints, reached only on v3 DBs (app.create_app gates on the merge_requests table).

Mechanics real forges have: optimistic locking (an issue's or merge request's lock_version; a stale write gets 409),
merge and approve bound to the head commit (sha), scoped labels (adding priority::high drops another priority:: label),
bulk issue edits, issue move, two-step deletes whose confirmation page issues a session-bound token, keyset-paginated
pipeline and activity lists, time tracking, wiki policy pages, CODEOWNERS, project access tokens."""
from __future__ import annotations

import hashlib
import hmac
import re
from datetime import date

from fastapi import Request

from ..base import one
from .seed import ROLES, TOKEN_POLICY, V3_TODAY

PER = 20


def confirm_token(sess: dict, what: str) -> str:
    """A confirmation token bound to this session and to the one object the dialog was opened for."""
    return hmac.new(sess["csrf"].encode(), what.encode(), hashlib.sha256).hexdigest()[:24]


def fmt_secs(secs: int) -> str:
    sign, secs = ("-" if secs < 0 else ""), abs(secs)
    h, m = divmod(secs // 60, 60)
    return sign + (" ".join(x for x in (f"{h}h" if h else "", f"{m}m" if m else "") if x) or "0m")


_DUR_RE = re.compile(r"^\s*(-)?\s*(?:(\d+(?:\.\d+)?)\s*h)?\s*(?:(\d+)\s*m)?\s*$")


def parse_duration(x) -> int | None:
    """'1h 30m', '1h30m', '90m', '1.5h', '-30m' or a number of seconds -> seconds (None if unreadable or zero)."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return int(x) or None
    m = _DUR_RE.match(str(x or ""))
    if not m or not (m.group(2) or m.group(3)):
        return None
    secs = int(round(float(m.group(2) or 0) * 3600)) + int(m.group(3) or 0) * 60
    return (-secs if m.group(1) else secs) or None


def _labels_of(c, iid):
    return [x[0] for x in c.execute("SELECT l.name FROM issue_labels il JOIN labels l ON l.id=il.label_id WHERE il.issue_id=? "
                                    "ORDER BY l.name", (iid,))]


def add_label(c, issue_row, name) -> bool:
    """Add a project label to an issue; a scoped label (scope::value) replaces the issue's other labels of that scope."""
    lab = c.execute("SELECT id FROM labels WHERE project_id=? AND name=?", (issue_row["project_id"], name)).fetchone()
    if not lab:
        return False
    changed = False
    if "::" in name:
        scope = name.split("::")[0] + "::"
        for (lid,) in c.execute("SELECT l.id FROM issue_labels il JOIN labels l ON l.id=il.label_id WHERE il.issue_id=? AND "
                                "l.name LIKE ? AND l.id<>?", (issue_row["id"], scope + "%", lab["id"])).fetchall():
            c.execute("DELETE FROM issue_labels WHERE issue_id=? AND label_id=?", (issue_row["id"], lid))
            changed = True
    if not c.execute("SELECT 1 FROM issue_labels WHERE issue_id=? AND label_id=?", (issue_row["id"], lab["id"])).fetchone():
        c.execute("INSERT INTO issue_labels VALUES(?,?)", (issue_row["id"], lab["id"]))
        changed = True
    return changed


def remove_label(c, issue_row, name) -> bool:
    lab = c.execute("SELECT id FROM labels WHERE project_id=? AND name=?", (issue_row["project_id"], name)).fetchone()
    if not lab:
        return False
    return c.execute("DELETE FROM issue_labels WHERE issue_id=? AND label_id=?", (issue_row["id"], lab["id"])).rowcount > 0


def issue_extras(c, p, i, me):
    links = []
    for row in c.execute("SELECT l.kind, l.source_id, l.target_id, s.number AS sn, s.state AS ss, s.title AS st, t.number AS tn, "
                         "t.state AS ts, t.title AS tt FROM issue_links l JOIN issues s ON s.id=l.source_id JOIN issues t ON "
                         "t.id=l.target_id WHERE l.source_id=? OR l.target_id=?", (i["id"], i["id"])).fetchall():
        if row["kind"] == "relates_to":
            other = ("tn", "ts", "tt") if row["source_id"] == i["id"] else ("sn", "ss", "st")
            links.append(("Relates to", row[other[0]], row[other[1]], row[other[2]]))
        elif row["source_id"] == i["id"]:
            links.append(("Blocks", row["tn"], row["ts"], row["tt"]))
        else:
            links.append(("Is blocked by", row["sn"], row["ss"], row["st"]))
    logs = [dict(x) for x in c.execute("SELECT t.*, u.username, u.name FROM timelogs t JOIN users u ON u.id=t.user_id "
                                       "WHERE t.issue_id=? ORDER BY t.spent_on, t.id", (i["id"],))]
    for x in logs:
        x["duration"] = fmt_secs(x["seconds"])
    all_labels = [x[0] for x in c.execute("SELECT name FROM labels WHERE project_id=? ORDER BY name", (p["id"],))]
    targets = c.execute("SELECT p.id, p.name FROM projects p JOIN members m ON m.project_id=p.id AND m.user_id=? WHERE p.id<>? "
                        "ORDER BY p.name", (me, p["id"])).fetchall()
    return {"links": links, "logs": logs, "spent": fmt_secs(sum(x["seconds"] for x in logs)), "all_labels": all_labels,
            "move_targets": targets}


def add_v3_routes(s, app, project, issue):
    def member(c, pid, username):
        return c.execute("SELECT u.id FROM users u JOIN members m ON m.user_id=u.id AND m.project_id=? WHERE u.username=?",
                         (pid, username)).fetchone()

    # ------------------------------------------------------------------ issues: labels, bulk edit, time, move
    @app.post("/api/projects/{pid}/issues/{num}/labels")
    async def issue_labels(request: Request, pid: int, num: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            i = issue(c, pid, num)
            if str(body.get("lock_version")) != str(i["lock_version"]):
                return s.error("Someone edited this issue in the meantime. Reload the page and try again.", 409)
            add, rem = body.get("add") or [], body.get("remove") or []
            add, rem = ([add] if isinstance(add, str) else add), ([rem] if isinstance(rem, str) else rem)
            known = set(x[0] for x in c.execute("SELECT name FROM labels WHERE project_id=?", (pid,)))
            bad = [x for x in [*add, *rem] if x not in known]
            if bad:
                return s.error(f"Unknown label: {bad[0]}")
            changed = False
            for x in rem:
                changed |= remove_label(c, i, x)
            for x in add:
                changed |= add_label(c, i, x)
            if changed:
                c.execute("UPDATE issues SET lock_version=lock_version+1 WHERE id=?", (i["id"],))
            labels, ver = _labels_of(c, i["id"]), i["lock_version"] + int(changed)
        return s.ok("Labels updated" if changed else "Nothing to change", labels=labels, lock_version=ver)

    @app.post("/projects/{pid}/issues/bulk_update")
    async def issues_bulk(request: Request, pid: int):
        s.user(request)
        f = await s.form(request)
        back = f.get("back") or f"/projects/{pid}/issues"
        back = back if back.startswith("/") else f"/projects/{pid}/issues"
        nums = [int(x) for x in re.findall(r"\d+", f.get("issue_numbers", ""))]
        if not nums:
            return s.redirect(request, back, "Select at least one issue", err=True)
        with s.db() as c:
            project(c, pid)
            rows = [issue(c, pid, n) for n in dict.fromkeys(nums)]
            uid = None
            if f.get("assignee") and f["assignee"] != "none":
                u = member(c, pid, f["assignee"])
                if not u:
                    return s.redirect(request, back, f"{f['assignee']} is not a member of this project", err=True)
                uid = u["id"]
            mid = None
            if f.get("milestone") and f["milestone"] != "none":
                m = c.execute("SELECT id FROM milestones WHERE project_id=? AND title=?", (pid, f["milestone"])).fetchone()
                if not m:
                    return s.redirect(request, back, "Unknown milestone", err=True)
                mid = m["id"]
            known = set(x[0] for x in c.execute("SELECT name FROM labels WHERE project_id=?", (pid,)))
            for k in ("add_label", "remove_label"):
                if f.get(k) and f[k] not in known:
                    return s.redirect(request, back, f"Unknown label: {f[k]}", err=True)
            n = 0
            for i in rows:
                changed = False
                if f.get("remove_label"):
                    changed |= remove_label(c, i, f["remove_label"])
                if f.get("add_label"):
                    changed |= add_label(c, i, f["add_label"])
                sets = {}
                if f.get("assignee"):
                    sets["assignee_id"] = uid
                if f.get("milestone"):
                    sets["milestone_id"] = mid
                if f.get("state_event") in ("close", "reopen"):
                    sets["state"] = "closed" if f["state_event"] == "close" else "open"
                sets = {k: v for k, v in sets.items() if i[k if k != "assignee_id" else "assignee_id"] != v}
                if sets:
                    c.execute(f"UPDATE issues SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?", (*sets.values(), i["id"]))
                    changed = True
                if changed:
                    c.execute("UPDATE issues SET lock_version=lock_version+1 WHERE id=?", (i["id"],))
                    n += 1
        return s.redirect(request, back, f"{n} issue{'s' if n != 1 else ''} updated")

    @app.post("/api/projects/{pid}/issues/{num}/timelogs")
    async def issue_timelog(request: Request, pid: int, num: int):
        me = s.user(request)
        body = await s.json(request)
        secs = parse_duration(body.get("duration"))
        day = str(body.get("spent_on") or V3_TODAY)
        try:
            date.fromisoformat(day)
        except ValueError:
            return s.error("spent_on must be a date (YYYY-MM-DD)")
        if secs is None:
            return s.error("duration must look like 1h 30m, 45m or 2h")
        with s.db() as c:
            i = issue(c, pid, num)
            c.execute("INSERT INTO timelogs(issue_id, user_id, seconds, spent_on, summary) VALUES(?,?,?,?,?)",
                      (i["id"], me["id"], secs, day, str(body.get("summary") or "")[:200]))
            total = c.execute("SELECT COALESCE(SUM(seconds), 0) FROM timelogs WHERE issue_id=?", (i["id"],)).fetchone()[0]
        return s.ok(f"Logged {fmt_secs(secs)} on {day}", total_spent=fmt_secs(total))

    @app.post("/projects/{pid}/issues/{num}/move")
    async def issue_move(request: Request, pid: int, num: int):
        me = s.user(request)
        f = await s.form(request)
        with s.db() as c:
            i = issue(c, pid, num)
            try:
                dst = int(f.get("target_project_id") or 0)
            except ValueError:
                dst = 0
            if dst == pid or not c.execute("SELECT 1 FROM members WHERE project_id=? AND user_id=?", (dst, me["id"])).fetchone():
                return s.redirect(request, f"/projects/{pid}/issues/{num}", "Choose another project you are a member of", err=True)
            t = project(c, dst)
            n = c.execute("SELECT COALESCE(MAX(number), 0) + 1 FROM issues WHERE project_id=?", (dst,)).fetchone()[0]
            keep = i["assignee_id"] if i["assignee_id"] and c.execute(
                "SELECT 1 FROM members WHERE project_id=? AND user_id=?", (dst, i["assignee_id"])).fetchone() else None
            cur = c.execute("INSERT INTO issues(project_id, number, title, body, state, author_id, assignee_id, milestone_id, created, "
                            "lock_version, confidential) VALUES(?,?,?,?,?,?,?,NULL,?,0,?)",
                            (dst, n, i["title"], i["body"], i["state"], i["author_id"], keep, i["created"], i["confidential"]))
            for name in _labels_of(c, i["id"]):
                lab = c.execute("SELECT id FROM labels WHERE project_id=? AND name=?", (dst, name)).fetchone()
                if lab:
                    c.execute("INSERT INTO issue_labels VALUES(?,?)", (cur.lastrowid, lab["id"]))
            c.execute("UPDATE issues SET state='closed', lock_version=lock_version+1 WHERE id=?", (i["id"],))
            c.execute("INSERT INTO issue_comments(issue_id, author_id, body, created) VALUES(?,?,?,?)",
                      (i["id"], me["id"], f"Moved to {t['name']}#{n}", V3_TODAY))
        return s.redirect(request, f"/projects/{dst}/issues/{n}", f"Issue moved to {t['name']}#{n}")

    # ------------------------------------------------------------------ milestones, members
    @app.post("/projects/{pid}/milestones/{mid}/close")
    async def milestone_close(request: Request, pid: int, mid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            m = one(c, "SELECT * FROM milestones WHERE id=? AND project_id=?", (mid, pid))
            c.execute("UPDATE milestones SET state='closed' WHERE id=?", (mid,))
        return s.redirect(request, f"/projects/{pid}/milestones", f"Milestone {m['title']} closed")

    def _member_row(c, pid, uid):
        return one(c, "SELECT u.id, u.username, u.name, u.external, u.state, m.role, m.expires_at, m.last_activity FROM members m "
                      "JOIN users u ON u.id=m.user_id WHERE m.project_id=? AND m.user_id=?", (pid, uid))

    @app.get("/projects/{pid}/members/{uid}/edit")
    def member_edit_page(request: Request, pid: int, uid: int):
        s.user(request)
        with s.db() as c:
            p, m = project(c, pid), _member_row(c, pid, uid)
        return s.render(request, "v3_member_edit.html", p=p, m=m, roles=ROLES)

    @app.post("/projects/{pid}/members/{uid}/edit")
    async def member_edit(request: Request, pid: int, uid: int):
        s.user(request)
        f = await s.form(request)
        with s.db() as c:
            m = _member_row(c, pid, uid)
            role = f.get("access_level") or m["role"]
            if m["role"] == "Owner" or role not in ROLES:
                return s.redirect(request, f"/projects/{pid}/members/{uid}/edit", "The owner's access cannot be changed here"
                                  if m["role"] == "Owner" else "Unknown role", err=True)
            exp = f.get("expires_at") or None
            if exp:
                try:
                    date.fromisoformat(exp)
                except ValueError:
                    return s.redirect(request, f"/projects/{pid}/members/{uid}/edit", "Expiration must be a date", err=True)
            c.execute("UPDATE members SET role=?, expires_at=? WHERE project_id=? AND user_id=?", (role, exp, pid, uid))
        return s.redirect(request, f"/projects/{pid}/members", f"Updated {m['username']}")

    @app.get("/projects/{pid}/members/{uid}/remove")
    def member_remove_page(request: Request, pid: int, uid: int):
        s.user(request)
        with s.db() as c:
            p, m = project(c, pid), _member_row(c, pid, uid)
            n = c.execute("SELECT COUNT(*) FROM issues WHERE project_id=? AND assignee_id=? AND state='open'", (pid, uid)).fetchone()[0]
        return s.render(request, "v3_member_remove.html", p=p, m=m, n_open=n)

    @app.post("/projects/{pid}/members/{uid}/remove")
    async def member_remove(request: Request, pid: int, uid: int):
        s.user(request)
        f = await s.form(request)
        with s.db() as c:
            m = _member_row(c, pid, uid)
            if m["role"] == "Owner":
                return s.redirect(request, f"/projects/{pid}/members", "The owner cannot be removed", err=True)
            c.execute("DELETE FROM members WHERE project_id=? AND user_id=?", (pid, uid))
            if f.get("unassign_issues"):
                c.execute("UPDATE issues SET assignee_id=NULL, lock_version=lock_version+1 WHERE project_id=? AND assignee_id=? "
                          "AND state='open'", (pid, uid))
        return s.redirect(request, f"/projects/{pid}/members", f"{m['username']} was removed from the project")

    # ------------------------------------------------------------------ wiki, repository files, help
    @app.get("/projects/{pid}/wikis")
    def wikis(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            rows = c.execute("SELECT slug, title FROM wiki_pages WHERE project_id=? ORDER BY title", (pid,)).fetchall()
        return s.render(request, "v3_wikis.html", p=p, rows=rows)

    @app.get("/projects/{pid}/wikis/{slug}")
    def wiki_page(request: Request, pid: int, slug: str):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            w = one(c, "SELECT slug, title, body FROM wiki_pages WHERE project_id=? AND slug=?", (pid, slug))
        return s.render(request, "v3_wiki.html", p=p, w=w)

    @app.get("/projects/{pid}/tree")
    def tree(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            rows = c.execute("SELECT path FROM repo_files WHERE project_id=? ORDER BY path", (pid,)).fetchall()
        return s.render(request, "v3_tree.html", p=p, rows=rows)

    @app.get("/projects/{pid}/blob/{path:path}")
    def blob(request: Request, pid: int, path: str):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            f = one(c, "SELECT path, body FROM repo_files WHERE project_id=? AND path=?", (pid, path))
        return s.render(request, "v3_blob.html", p=p, f=f)

    @app.get("/help")
    def help_index(request: Request):
        s.user(request)
        return s.render(request, "v3_help.html", title=None, body=None)

    @app.get("/help/token-policy")
    def help_tokens(request: Request):
        s.user(request)
        return s.render(request, "v3_help.html", title="Project access tokens: review policy", body=TOKEN_POLICY.split("\n", 1)[1])

    # ------------------------------------------------------------------ merge requests
    def mr_of(c, pid, iid):
        return one(c, "SELECT mr.*, u.username AS author FROM merge_requests mr JOIN users u ON u.id=mr.author_id "
                      "WHERE mr.project_id=? AND mr.iid=?", (pid, iid))

    @app.get("/projects/{pid}/merge_requests")
    def mrs(request: Request, pid: int, state: str = "opened"):
        s.user(request)
        where, args = "mr.project_id=?", [pid]
        if state in ("opened", "merged", "closed"):
            where += " AND mr.state=?"
            args.append(state)
        with s.db() as c:
            p = project(c, pid)
            counts = dict(c.execute("SELECT state, COUNT(*) FROM merge_requests WHERE project_id=? GROUP BY state", (pid,)).fetchall())
            rows, pager = s.paginate(request, c, "SELECT mr.*, u.username AS author, (SELECT COUNT(*) FROM mr_threads t WHERE "
                                     "t.mr_id=mr.id) AS n_threads FROM merge_requests mr JOIN users u ON u.id=mr.author_id "
                                     f"WHERE {where} ORDER BY mr.iid DESC", args, PER)
        return s.render(request, "v3_mrs.html", p=p, rows=rows, pager=pager, state=state, counts=counts)

    @app.get("/projects/{pid}/merge_requests/{iid}")
    def mr_page(request: Request, pid: int, iid: int):
        me = s.user(request)
        with s.db() as c:
            p, mr = project(c, pid), mr_of(c, pid, iid)
            files = [x[0] for x in c.execute("SELECT path FROM mr_files WHERE mr_id=? ORDER BY path", (mr["id"],))]
            reviewers = [x[0] for x in c.execute("SELECT u.username FROM mr_reviewers r JOIN users u ON u.id=r.user_id "
                                                 "WHERE r.mr_id=? ORDER BY u.username", (mr["id"],))]
            approvals = [dict(x) for x in c.execute("SELECT u.username, u.name, a.user_id, a.sha FROM mr_approvals a JOIN users u "
                                                    "ON u.id=a.user_id WHERE a.mr_id=? ORDER BY u.username", (mr["id"],))]
            threads = c.execute("SELECT t.*, u.username FROM mr_threads t JOIN users u ON u.id=t.author_id WHERE t.mr_id=? "
                                "ORDER BY t.id", (mr["id"],)).fetchall()
            pl = c.execute("SELECT * FROM pipelines WHERE project_id=? AND ref=? ORDER BY id DESC LIMIT 1",
                           (pid, mr["source_branch"])).fetchone()
            team = c.execute("SELECT u.username FROM members m JOIN users u ON u.id=m.user_id WHERE m.project_id=? "
                             "ORDER BY u.username", (pid,)).fetchall()
        mine = next((a for a in approvals if a["user_id"] == me["id"]), None)
        return s.render(request, "v3_mr.html", p=p, mr=mr, files=files, reviewers=reviewers, approvals=approvals,
                        threads=threads, pl=dict(pl) if pl else None, team=[x[0] for x in team],
                        approved_head=bool(mine and mine["sha"] == mr["head_sha"]))

    @app.post("/api/projects/{pid}/merge_requests/{iid}/merge")
    async def mr_merge(request: Request, pid: int, iid: int):
        me = s.user(request)
        body = await s.json(request)
        with s.db() as c:
            mr = mr_of(c, pid, iid)
            if mr["state"] != "opened":
                return s.error("Only open merge requests can be merged")
            if mr["draft"]:
                return s.error("Draft merge requests can't be merged. Mark it as ready first.")
            if str(body.get("sha") or "") != mr["head_sha"]:
                return s.error("The source branch HEAD has changed or no sha was given. Reload the merge request and try "
                               "again.", 409)
            if mr["has_conflicts"]:
                return s.error("This merge request has conflicts. Its author has to rebase it.", 409)
            c.execute("UPDATE merge_requests SET state='merged', merged_at=?, merged_by=?, lock_version=lock_version+1 WHERE id=?",
                      (V3_TODAY, me["id"], mr["id"]))
            c.execute("UPDATE branches SET merged=1 WHERE project_id=? AND name=? AND ?='main'", (pid, mr["source_branch"],
                                                                                                    mr["target_branch"]))
            c.execute("UPDATE merge_requests SET has_conflicts=1 WHERE project_id=? AND state='opened' AND target_branch=? AND id<>? "
                      "AND EXISTS(SELECT 1 FROM mr_files a JOIN mr_files b ON a.path=b.path WHERE a.mr_id=merge_requests.id AND "
                      "b.mr_id=?)", (pid, mr["target_branch"], mr["id"], mr["id"]))
        return s.ok(f"Merged !{iid} into {mr['target_branch']}", state="merged")

    @app.post("/api/projects/{pid}/merge_requests/{iid}/approve")
    async def mr_approve(request: Request, pid: int, iid: int):
        me = s.user(request)
        body = await s.json(request)
        with s.db() as c:
            mr = mr_of(c, pid, iid)
            if mr["state"] != "opened":
                return s.error("Only open merge requests can be approved")
            if str(body.get("sha") or "") != mr["head_sha"]:
                return s.error("The source branch HEAD has changed or no sha was given. Reload the merge request and review the "
                               "latest changes.", 409)
            c.execute("INSERT OR REPLACE INTO mr_approvals VALUES(?,?,?)", (mr["id"], me["id"], mr["head_sha"]))
        return s.ok(f"You approved !{iid}", approved=True)

    @app.post("/api/projects/{pid}/merge_requests/{iid}/unapprove")
    async def mr_unapprove(request: Request, pid: int, iid: int):
        me = s.user(request)
        await s.json(request)
        with s.db() as c:
            mr = mr_of(c, pid, iid)
            c.execute("DELETE FROM mr_approvals WHERE mr_id=? AND user_id=?", (mr["id"], me["id"]))
        return s.ok(f"You revoked your approval of !{iid}", approved=False)

    @app.post("/api/projects/{pid}/merge_requests/{iid}/reviewers")
    async def mr_reviewers(request: Request, pid: int, iid: int):
        s.user(request)
        body = await s.json(request)
        with s.db() as c:
            mr = mr_of(c, pid, iid)
            if str(body.get("lock_version")) != str(mr["lock_version"]):
                return s.error("Someone edited this merge request in the meantime. Reload the page and try again.", 409)
            names = body.get("reviewer_usernames") or []
            names = [names] if isinstance(names, str) else names
            ids = []
            for n in dict.fromkeys(str(x).lstrip("@") for x in names):
                u = member(c, pid, n)
                if not u:
                    return s.error(f"{n} is not a member of this project")
                ids.append(u["id"])
            c.execute("DELETE FROM mr_reviewers WHERE mr_id=?", (mr["id"],))
            c.executemany("INSERT INTO mr_reviewers VALUES(?,?)", [(mr["id"], u) for u in ids])
            c.execute("UPDATE merge_requests SET lock_version=lock_version+1 WHERE id=?", (mr["id"],))
        return s.ok("Reviewers updated", reviewers=list(dict.fromkeys(names)), lock_version=mr["lock_version"] + 1)

    # ------------------------------------------------------------------ branches
    @app.get("/projects/{pid}/branches")
    def branches(request: Request, pid: int, q: str = ""):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            rows, pager = s.paginate(request, c, "SELECT * FROM branches WHERE project_id=?" + (" AND name LIKE ?" if q else "")
                                     + " ORDER BY last_commit DESC, name", [pid] + ([f"%{q}%"] if q else []), PER)
        return s.render(request, "v3_branches.html", p=p, rows=rows, pager=pager, q=q)

    @app.get("/projects/{pid}/branches/delete")
    def branch_delete_page(request: Request, pid: int, branch: str = ""):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            b = one(c, "SELECT * FROM branches WHERE project_id=? AND name=?", (pid, branch))
        return s.render(request, "v3_branch_delete.html", p=p, b=b,
                        token=confirm_token(request.state.sess, f"branch:{pid}:{b['name']}"))

    @app.post("/projects/{pid}/branches/delete")
    async def branch_delete(request: Request, pid: int):
        s.user(request)
        f = await s.form(request)
        name = f.get("branch", "")
        back = f"/projects/{pid}/branches"
        with s.db() as c:
            b = one(c, "SELECT * FROM branches WHERE project_id=? AND name=?", (pid, name))
            if b["protected"]:
                return s.redirect(request, back, f"{name} is protected and can't be deleted", err=True)
            if not hmac.compare_digest(f.get("confirm_token", ""), confirm_token(request.state.sess, f"branch:{pid}:{name}")):
                return s.redirect(request, back, "This confirmation is no longer valid. Open the branch's Delete dialog again.",
                                  err=True)
            if f.get("confirm_name", "") != name:
                return s.redirect(request, back, "Type the branch name to confirm", err=True)
            c.execute("DELETE FROM branches WHERE project_id=? AND name=?", (pid, name))
        return s.redirect(request, back, f"Branch {name} deleted")

    @app.get("/projects/{pid}/branches/delete_merged")
    def branches_delete_merged_page(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            n = c.execute("SELECT COUNT(*) FROM branches WHERE project_id=? AND merged=1 AND protected=0", (pid,)).fetchone()[0]
        return s.render(request, "v3_branch_delete.html", p=p, b=None, n=n,
                        token=confirm_token(request.state.sess, f"merged:{pid}"))

    @app.post("/projects/{pid}/branches/delete_merged")
    async def branches_delete_merged(request: Request, pid: int):
        s.user(request)
        f = await s.form(request)
        back = f"/projects/{pid}/branches"
        if not hmac.compare_digest(f.get("confirm_token", ""), confirm_token(request.state.sess, f"merged:{pid}")) \
                or f.get("confirm_name", "") != "delete":
            return s.redirect(request, back, "Type delete to confirm", err=True)
        with s.db() as c:
            n = c.execute("DELETE FROM branches WHERE project_id=? AND merged=1 AND protected=0", (pid,)).rowcount
        return s.redirect(request, back, f"Deleted {n} merged branches")

    # ------------------------------------------------------------------ pipelines and jobs
    @app.get("/projects/{pid}/pipelines")
    def pipelines(request: Request, pid: int, cursor: int = 0):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            rows = [dict(x) for x in c.execute(
                "SELECT pl.*, u.username FROM pipelines pl LEFT JOIN users u ON u.id=pl.user_id WHERE pl.project_id=?"
                + (" AND pl.id<?" if cursor else "") + " ORDER BY pl.id DESC LIMIT ?", [pid] + ([cursor] if cursor else []) + [PER + 1])]
        more = len(rows) > PER
        rows = rows[:PER]
        return s.render(request, "v3_pipelines.html", p=p, rows=rows,
                        next_url=f"/projects/{pid}/pipelines?cursor={rows[-1]['id']}" if more else None)

    @app.get("/projects/{pid}/pipelines/{plid}")
    def pipeline_page(request: Request, pid: int, plid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            pl = one(c, "SELECT * FROM pipelines WHERE id=? AND project_id=?", (plid, pid))
            jobs = [dict(x) for x in c.execute("SELECT * FROM jobs WHERE pipeline_id=? ORDER BY id", (plid,))]
        retried = {j["retried_from"] for j in jobs if j["retried_from"]}
        for j in jobs:
            j["retried"] = j["id"] in retried
            j["retryable"] = j["status"] in ("failed", "canceled") and not j["retried"]
        return s.render(request, "v3_pipeline.html", p=p, pl=pl, jobs=jobs, any_retry=any(j["retryable"] and j["status"] == "failed"
                                                                                         for j in jobs))

    def _retry(c, job):
        cur = c.execute("INSERT INTO jobs(pipeline_id, name, stage, status, allow_failure, retried_from) VALUES(?,?,?,?,?,?)",
                        (job["pipeline_id"], job["name"], job["stage"], "pending", job["allow_failure"], job["id"]))
        c.execute("UPDATE pipelines SET status='running' WHERE id=?", (job["pipeline_id"],))
        return cur.lastrowid

    @app.post("/api/projects/{pid}/jobs/{jid}/retry")
    async def job_retry(request: Request, pid: int, jid: int):
        s.user(request)
        await s.json(request)
        with s.db() as c:
            job = one(c, "SELECT j.* FROM jobs j JOIN pipelines pl ON pl.id=j.pipeline_id WHERE j.id=? AND pl.project_id=?", (jid, pid))
            if job["status"] not in ("failed", "canceled") or c.execute("SELECT 1 FROM jobs WHERE retried_from=?", (jid,)).fetchone():
                return s.error("This job can't be retried (only the latest attempt of a failed or canceled job can)")
            new = _retry(c, job)
        return s.ok(f"Retrying {job['name']} (job #{new})", job_id=new)

    @app.post("/api/projects/{pid}/pipelines/{plid}/retry")
    async def pipeline_retry(request: Request, pid: int, plid: int):
        s.user(request)
        await s.json(request)
        with s.db() as c:
            one(c, "SELECT id FROM pipelines WHERE id=? AND project_id=?", (plid, pid))
            jobs = c.execute("SELECT * FROM jobs j WHERE pipeline_id=? AND status='failed' AND NOT EXISTS(SELECT 1 FROM jobs k "
                             "WHERE k.retried_from=j.id)", (plid,)).fetchall()
            if not jobs:
                return s.error("No failed jobs to retry")
            for j in jobs:
                _retry(c, j)
        return s.ok(f"Retrying {len(jobs)} failed job{'s' if len(jobs) != 1 else ''}")

    # ------------------------------------------------------------------ activity
    @app.get("/projects/{pid}/activity")
    def activity(request: Request, pid: int, before: int = 0, filter: str = "all"):
        s.user(request)
        kinds = {"issue": "issue", "merge_request": "merge_request", "push": "branch"}
        where, args = "e.project_id=?", [pid]
        if filter in kinds:
            where += " AND e.target_type=?"
            args.append(kinds[filter])
        if before:
            where += " AND e.id<?"
            args.append(before)
        with s.db() as c:
            p = project(c, pid)
            rows = [dict(x) for x in c.execute(
                "SELECT e.*, u.username, u.name, i.title AS issue_title, mr.title AS mr_title FROM events e JOIN users u ON "
                "u.id=e.user_id LEFT JOIN issues i ON e.target_type='issue' AND i.project_id=e.project_id AND i.number=e.target_iid "
                "LEFT JOIN merge_requests mr ON e.target_type='merge_request' AND mr.project_id=e.project_id AND "
                f"mr.iid=e.target_iid WHERE {where} ORDER BY e.id DESC LIMIT ?", args + [PER + 1])]
        more = len(rows) > PER
        rows = rows[:PER]
        nxt = f"/projects/{pid}/activity?filter={filter}&before={rows[-1]['id']}" if more else None
        return s.render(request, "v3_activity.html", p=p, rows=rows, next_url=nxt, filter=filter)

    # ------------------------------------------------------------------ access tokens
    @app.get("/projects/{pid}/settings/access_tokens")
    def tokens(request: Request, pid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            rows = [dict(x) for x in c.execute("SELECT * FROM access_tokens WHERE project_id=? ORDER BY name", (pid,))]
        for t in rows:
            t["expired"] = t["expires"] < V3_TODAY
        return s.render(request, "v3_tokens.html", p=p, active=[t for t in rows if not t["revoked"] and not t["expired"]],
                        inactive=[t for t in rows if t["revoked"] or t["expired"]], today=V3_TODAY)

    @app.get("/projects/{pid}/settings/access_tokens/{tid}/revoke")
    def token_revoke_page(request: Request, pid: int, tid: int):
        s.user(request)
        with s.db() as c:
            p = project(c, pid)
            t = one(c, "SELECT * FROM access_tokens WHERE id=? AND project_id=?", (tid, pid))
        return s.render(request, "v3_token_revoke.html", p=p, t=t, token=confirm_token(request.state.sess, f"token:{pid}:{tid}"))

    @app.post("/projects/{pid}/settings/access_tokens/{tid}/revoke")
    async def token_revoke(request: Request, pid: int, tid: int):
        s.user(request)
        f = await s.form(request)
        back = f"/projects/{pid}/settings/access_tokens"
        with s.db() as c:
            t = one(c, "SELECT * FROM access_tokens WHERE id=? AND project_id=?", (tid, pid))
            if not hmac.compare_digest(f.get("confirm_token", ""), confirm_token(request.state.sess, f"token:{pid}:{tid}")):
                return s.redirect(request, back, "This confirmation is no longer valid. Open the token's Revoke dialog again.",
                                  err=True)
            if t["revoked"]:
                return s.redirect(request, back, f"{t['name']} is already revoked", err=True)
            c.execute("UPDATE access_tokens SET revoked=1 WHERE id=?", (tid,))
        return s.redirect(request, back, f"Revoked the {t['name']} token")
