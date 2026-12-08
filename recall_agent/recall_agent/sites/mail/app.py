"""mail: a Gmail-like webmail (RecallBench v2 only): inbox/archive/trash/snoozed, labels, search, message actions."""
import hashlib
import hmac
import re
import sqlite3
from datetime import date, datetime
from urllib.parse import parse_qsl, urlencode
from pathlib import Path

from fastapi import Request

from ..base import Site, one
from ..hard import is_hard
from .seed import LABELS, TODAY

FOLDERS = ("inbox", "snoozed", "archive", "trash")


def _is_v3(db_path: str) -> bool:
    c = sqlite3.connect(db_path)
    try:
        row = c.execute("SELECT version FROM site_meta").fetchone()
    except sqlite3.Error:
        row = None
    finally:
        c.close()
    return bool(row) and row[0] >= 3


def create_app(db_path: str):
    s = Site("mail", "Mail", db_path, Path(__file__).parent / "templates",
             nav=[("Inbox", "/"), ("Snoozed", "/?folder=snoozed"), ("Archive", "/?folder=archive"), ("Trash", "/?folder=trash")])
    app = s.app
    if _is_v3(db_path):  # v3 DBs only (site_meta.version 3): Gmail-style routes registered first, so they win
        add_v3_routes(s)

    @app.get("/")
    def inbox(request: Request, folder: str = "inbox", label: str = "", q: str = ""):
        s.user(request)
        folder = folder if folder in FOLDERS else "inbox"
        where, args = [], []
        if folder == "snoozed":
            where.append("folder='inbox' AND snoozed_until > ?")
            args.append(TODAY)
        elif folder == "inbox":
            where.append("folder='inbox' AND (snoozed_until IS NULL OR snoozed_until <= ?)")
            args.append(TODAY)
        else:
            where.append("folder=?")
            args.append(folder)
        if label:
            where.append("label=?")
            args.append(label)
        if q:
            where.append("(sender_name LIKE ? OR sender_email LIKE ? OR subject LIKE ? OR body LIKE ?)")
            args += [f"%{q}%"] * 4
        with s.db() as c:
            rows, pager = s.paginate(request, c, f"SELECT * FROM messages WHERE {' AND '.join(where)} ORDER BY received DESC, id DESC",
                                     args, 20)
            unread = c.execute("SELECT COUNT(*) FROM messages WHERE folder='inbox' AND is_read=0 AND "
                               "(snoozed_until IS NULL OR snoozed_until <= ?)", (TODAY,)).fetchone()[0]
        for m in rows:
            m["when"] = m["received"][11:16] if m["received"].startswith(TODAY) else m["received"][:10]
        return s.render(request, "inbox.html", rows=rows, pager=pager, folder=folder, label=label, q=q, labels=LABELS,
                        unread=unread, today=TODAY)

    @app.get("/m/{mid}")
    def message(request: Request, mid: int):
        s.user(request)
        with s.db() as c:
            m = one(c, "SELECT * FROM messages WHERE id=?", (mid,))
        return s.render(request, "message.html", m=m, today=TODAY)

    def move(folder):
        async def handler(request: Request, mid: int):
            s.user(request)
            await s.form(request)
            with s.db() as c:
                m = one(c, "SELECT * FROM messages WHERE id=?", (mid,))
                c.execute("UPDATE messages SET folder=? WHERE id=?", (folder, mid))
            verb = {"archive": "archived", "trash": "moved to Trash", "inbox": "moved to Inbox"}[folder]
            return s.redirect(request, "/", f"Conversation “{m['subject']}” {verb}")
        return handler

    app.post("/m/{mid}/archive")(move("archive"))
    app.post("/m/{mid}/delete")(move("trash"))
    app.post("/m/{mid}/inbox")(move("inbox"))

    @app.post("/api/messages/{mid}/read")
    async def mark_read(request: Request, mid: int):
        s.user(request)
        read = 1 if (await s.json(request)).get("read", True) else 0
        with s.db() as c:
            one(c, "SELECT id FROM messages WHERE id=?", (mid,))
            c.execute("UPDATE messages SET is_read=? WHERE id=?", (read, mid))
        return s.ok("Marked as read" if read else "Marked as unread", read=bool(read))

    @app.post("/api/messages/{mid}/snooze")
    async def snooze(request: Request, mid: int):
        s.user(request)
        until = str((await s.json(request)).get("until") or "")
        try:
            ok = date.fromisoformat(until) > date.fromisoformat(TODAY)
        except ValueError:
            ok = False
        if not ok:
            return s.error("until must be a future date (YYYY-MM-DD)")
        with s.db() as c:
            one(c, "SELECT id FROM messages WHERE id=?", (mid,))
            c.execute("UPDATE messages SET snoozed_until=? WHERE id=?", (until, mid))
        return s.ok(f"Snoozed until {until}", until=until)

    if is_hard(db_path):  # hard set (version 4 DBs only): sites/mail/hard.py
        from .hard import register
        register(s)
    return app


# ================================================================================================ v3 (hard pool)
# Gmail-style mail for the v3 hard candidates (ops/audit/tasks/v3-mail.md). Only DBs whose site_meta.version is 3 get
# these routes; v2 DBs keep the routes above, unchanged. Search spans All Mail (not Trash/Spam) like Gmail, with
# operators (from: to: subject: label: category: in: is: has: filename: list: before: after:, "-" negates).
V3_FOLDERS = ("inbox", "starred", "snoozed", "sent", "scheduled", "drafts", "all", "archive", "spam", "trash")
V3_NOW = "2026-12-04 12:00"
V3_PER = 25
_TOK = re.compile(r'(-?)(?:([A-Za-z]+):)?("[^"]*"|\S+)')
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _sig(secret: str, *parts) -> str:
    return hmac.new(secret.encode(), "|".join(map(str, parts)).encode(), hashlib.sha256).hexdigest()[:20]


def _date_arg(v: str) -> str | None:
    v = v.replace("/", "-")
    try:
        return date.fromisoformat("-".join(x.zfill(2) for x in v.split("-"))).isoformat()
    except ValueError:
        return None


def parse_query(q: str) -> tuple[list[str], list, bool]:
    """Gmail-style search over messages: (where clauses, args, scoped); scoped = the query names a folder (in:)."""
    where, args, scoped = [], [], False
    for neg, key, val in _TOK.findall(q or ""):
        val, key = val.strip('"'), key.lower()
        cond, a = None, []
        if key == "from":
            cond, a = "(sender_name || ' <' || sender_email || '>') LIKE ?", [f"%{val}%"]
        elif key == "to":
            cond, a = "(coalesce(to_addr, '') || ' ' || coalesce(cc, '')) LIKE ?", [f"%{val}%"]
        elif key == "subject":
            cond, a = "subject LIKE ?", [f"%{val}%"]
        elif key == "label":
            cond = ("id IN (SELECT ml.message_id FROM msg_labels ml JOIN ulabels u ON u.id = ml.label_id "
                    "WHERE lower(u.name) = lower(?) OR lower(replace(u.name, ' ', '-')) = lower(?))")
            a = [val, val]
        elif key == "category":
            cond, a = "label = ?", [val.lower()]
        elif key == "in":
            scoped = True
            cond = {"inbox": f"(folder = 'inbox' AND (snoozed_until IS NULL OR snoozed_until <= '{TODAY}'))",
                    "snoozed": f"(folder = 'inbox' AND snoozed_until > '{TODAY}')", "anywhere": "1 = 1"}.get(
                val.lower(), "folder = ?")
            a = [] if "?" not in cond else [val.lower()]
        elif key == "is":
            cond = {"unread": "is_read = 0", "read": "is_read = 1", "starred": "starred = 1",
                    "snoozed": f"snoozed_until > '{TODAY}'"}.get(val.lower(), "0")
        elif key == "has":
            cond = {"attachment": "id IN (SELECT message_id FROM attachments)",
                    "userlabels": "id IN (SELECT message_id FROM msg_labels)",
                    "nouserlabels": "id NOT IN (SELECT message_id FROM msg_labels)"}.get(val.lower(), "0")
        elif key == "filename":
            cond, a = "id IN (SELECT message_id FROM attachments WHERE filename LIKE ?)", [f"%{val}%"]
        elif key == "list":
            cond, a = "list_id IN (SELECT id FROM lists WHERE name LIKE ? OR sender_email LIKE ?)", [f"%{val}%"] * 2
        elif key in ("before", "after", "older", "newer") and _date_arg(val):
            cond, a = ("received < ?" if key in ("before", "older") else "received >= ?"), [_date_arg(val)]
        else:
            word = f"{key}:{val}" if key else val
            cond, a = "(sender_name LIKE ? OR sender_email LIKE ? OR subject LIKE ? OR body LIKE ?)", [f"%{word}%"] * 4
        where.append(f"NOT ({cond})" if neg else cond)
        args += a
    return where, args, scoped


def view_where(folder: str, label: str, q: str) -> tuple[str, list]:
    """The message rows a list view shows (search > label > folder)."""
    if q:
        where, args, scoped = parse_query(q)
        if not scoped:
            where.append("folder NOT IN ('trash', 'spam')")
        return " AND ".join(where) or "1 = 1", args
    if label:
        return ("folder NOT IN ('trash', 'spam') AND id IN (SELECT ml.message_id FROM msg_labels ml JOIN ulabels u "
                "ON u.id = ml.label_id WHERE u.name = ?)"), [label]
    return {"inbox": (f"folder = 'inbox' AND (snoozed_until IS NULL OR snoozed_until <= '{TODAY}')", []),
            "snoozed": (f"folder = 'inbox' AND snoozed_until > '{TODAY}'", []),
            "starred": ("starred = 1 AND folder NOT IN ('trash', 'spam')", []),
            "all": ("folder NOT IN ('trash', 'spam')", [])}.get(folder, ("folder = ?", [folder]))


def norm_addrs(text: str) -> str | None:
    """'Ann <A@x.com>; b@y.com' -> 'a@x.com, b@y.com' (sorted, deduped); None if a part is not an address."""
    parts = [p.strip() for p in re.split(r"[,;\n]", text or "") if p.strip()]
    out = []
    for p in parts:
        m = _EMAIL.search(p)
        if not m:
            return None
        out.append(m.group().lower())
    return ", ".join(sorted(set(out)))


def filter_matches(f: dict, m: dict) -> bool:
    crit = {k: (f.get(k) or "").strip().lower() for k in ("from_q", "to_q", "subject_q", "has_words")}
    if not any(crit.values()):
        return False
    return ((not crit["from_q"] or crit["from_q"] in f"{m['sender_name']} <{m['sender_email']}>".lower())
            and (not crit["to_q"] or crit["to_q"] in f"{m['to_addr'] or ''} {m['cc'] or ''}".lower())
            and (not crit["subject_q"] or crit["subject_q"] in m["subject"].lower())
            and all(w in f"{m['subject']} {m['body']}".lower() for w in crit["has_words"].split()))


def _size(kb: int) -> str:
    return f"{kb / 1024:.1f} MB" if kb >= 1024 else f"{kb} KB"


def _day_name(d: str) -> str:
    y, mo, dd = d[:10].split("-")
    return f"{MONTHS_V3[int(mo) - 1]} {int(dd)}"


MONTHS_V3 = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]


def add_v3_routes(s: Site) -> None:
    app = s.app
    s.nav = [("Inbox", "/"), ("Starred", "/?folder=starred"), ("Snoozed", "/?folder=snoozed"), ("Sent", "/?folder=sent"),
             ("Scheduled", "/?folder=scheduled"), ("Drafts", "/?folder=drafts"), ("All Mail", "/?folder=all"),
             ("Spam", "/?folder=spam"), ("Trash", "/?folder=trash"), ("Contacts", "/contacts"), ("Settings", "/settings")]
    s.env.globals.update(size=_size, day_name=_day_name)

    def labels_of(c, ids):
        out = {}
        if ids:
            for row in c.execute(f"SELECT ml.message_id, u.name FROM msg_labels ml JOIN ulabels u ON u.id = ml.label_id "
                                 f"WHERE ml.message_id IN ({','.join('?' * len(ids))}) ORDER BY u.name", ids):
                out.setdefault(row[0], []).append(row[1])
        return out

    def sidebar(c):
        unread = c.execute("SELECT COUNT(*) FROM messages WHERE folder='inbox' AND is_read=0 AND "
                           "(snoozed_until IS NULL OR snoozed_until <= ?)", (TODAY,)).fetchone()[0]
        return {"unread": unread, "ulabels": [dict(x) for x in c.execute("SELECT * FROM ulabels ORDER BY name")]}

    def page_of(request, rows):
        total = len(rows)
        pages = max(1, -(-total // V3_PER))
        try:
            page = min(max(1, int(request.query_params.get("page", 1))), pages)
        except ValueError:
            page = 1

        def url(n):
            q = dict(request.query_params)
            q["page"] = n
            return f"{request.url.path}?{urlencode(q)}"
        return rows[(page - 1) * V3_PER: page * V3_PER], {
            "page": page, "pages": pages, "total": total, "prev_url": url(page - 1) if page > 1 else None,
            "next_url": url(page + 1) if page < pages else None}

    # ------------------------------------------------------------------------------------------ lists
    @app.get("/")
    def v3_list(request: Request, folder: str = "inbox", label: str = "", q: str = ""):
        s.user(request)
        folder = folder if folder in V3_FOLDERS else "inbox"
        with s.db() as c:
            side = sidebar(c)
            if folder in ("sent", "scheduled", "drafts") and not q and not label:
                status = {"sent": "sent", "scheduled": "scheduled", "drafts": "draft"}[folder]
                rows = [dict(x, kind="draft") for x in c.execute(
                    "SELECT * FROM drafts WHERE status = ? ORDER BY send_at DESC, id DESC", (status,))]
                if folder == "sent":
                    rows += [dict(x, kind="msg", send_at=x["received"]) for x in c.execute(
                        "SELECT * FROM messages WHERE folder = 'sent'")]
                    rows.sort(key=lambda x: (x["send_at"] or "", x["id"]), reverse=True)
                elif folder == "scheduled":
                    rows.sort(key=lambda x: (x["send_at"], x["id"]))
                rows, pager = page_of(request, rows)
                return s.render(request, "v3_drafts.html", rows=rows, pager=pager, folder=folder, label="", q="", **side)
            where, args = view_where(folder, label, q)
            rows, pager = s.paginate(request, c, f"SELECT * FROM messages WHERE {where} ORDER BY received DESC, id DESC",
                                     args, V3_PER)
            ids = [m["id"] for m in rows]
            labs = labels_of(c, ids)
            att = {r[0] for r in c.execute(f"SELECT DISTINCT message_id FROM attachments WHERE message_id IN "
                                           f"({','.join('?' * len(ids))})", ids)} if ids else set()
        for m in rows:
            m["when"] = m["received"][11:16] if m["received"].startswith(TODAY) else m["received"][:10]
            m["ulabels"], m["has_att"] = labs.get(m["id"], []), m["id"] in att
        scope = urlencode({"folder": folder, "label": label, "q": q})
        return s.render(request, "v3_list.html", rows=rows, pager=pager, folder=folder, label=label, q=q, scope=scope,
                        sel=_sig(request.state.sess["csrf"], "sel", scope), today=TODAY, **side)

    @app.post("/bulk")
    async def v3_bulk(request: Request):
        s.user(request)
        f = await s.form(request)
        raw = await request.form()
        action, back = f.get("action", ""), f.get("back") or "/"
        back = back if back.startswith("/") else "/"
        with s.db() as c:
            if f.get("all") == "1":
                scope = f.get("scope", "")
                if f.get("sel") != _sig(request.state.sess["csrf"], "sel", scope):
                    return s.redirect(request, back, "This selection has expired. Reload the page and select again.", err=True)
                sc = dict(parse_qsl(scope, keep_blank_values=True))
                where, args = view_where(sc.get("folder", "inbox"), sc.get("label", ""), sc.get("q", ""))
                ids = [r[0] for r in c.execute(f"SELECT id FROM messages WHERE {where}", args)]
            else:
                try:
                    ids = sorted({int(x) for x in raw.getlist("ids")})
                except ValueError:
                    return s.redirect(request, back, "Invalid selection", err=True)
            if not ids:
                return s.redirect(request, back, "No conversations selected", err=True)
            marks = ",".join("?" * len(ids))
            lid = None
            if action in ("label", "unlabel"):
                lab = c.execute("SELECT * FROM ulabels WHERE id = ?", (f.get("label_id") or "0",)).fetchone()
                if not lab:
                    return s.redirect(request, back, "Choose a label", err=True)
                lid = lab["id"]
            sql = {"archive": f"UPDATE messages SET folder = 'archive' WHERE folder = 'inbox' AND id IN ({marks})",
                   "trash": f"UPDATE messages SET folder = 'trash' WHERE id IN ({marks})",
                   "inbox": f"UPDATE messages SET folder = 'inbox' WHERE folder IN ('archive', 'trash', 'spam') AND id IN ({marks})",
                   "read": f"UPDATE messages SET is_read = 1 WHERE id IN ({marks})",
                   "unread": f"UPDATE messages SET is_read = 0 WHERE id IN ({marks})",
                   "star": f"UPDATE messages SET starred = 1 WHERE id IN ({marks})",
                   "unstar": f"UPDATE messages SET starred = 0 WHERE id IN ({marks})",
                   "spam": f"UPDATE messages SET folder = 'spam', reported = 'spam' WHERE id IN ({marks})",
                   "label": f"INSERT OR IGNORE INTO msg_labels(message_id, label_id) SELECT id, {lid} FROM messages WHERE id IN ({marks})",
                   "unlabel": f"DELETE FROM msg_labels WHERE label_id = {lid} AND message_id IN ({marks})"}.get(action)
            if not sql:
                return s.redirect(request, back, "Unknown action", err=True)
            n = c.execute(sql, ids).rowcount
        verb = {"archive": "archived", "trash": "moved to Trash", "inbox": "moved to Inbox", "read": "marked as read",
                "unread": "marked as unread", "star": "starred", "unstar": "unstarred", "spam": "reported as spam",
                "label": "labeled", "unlabel": "unlabeled"}[action]
        return s.redirect(request, back, f"{n} conversation{'s' if n != 1 else ''} {verb}")

    # ---------------------------------------------------------------------------------------- message
    @app.get("/m/{mid}")
    def v3_message(request: Request, mid: int):
        s.user(request)
        with s.db() as c:
            m = one(c, "SELECT * FROM messages WHERE id = ?", (mid,))
            thread = [dict(x) for x in c.execute("SELECT * FROM messages WHERE thread_id = ? ORDER BY received, id",
                                                  (m["thread_id"],))]
            ids = [x["id"] for x in thread]
            replies = [dict(x) for x in c.execute(
                f"SELECT * FROM drafts WHERE status = 'sent' AND reply_to_id IN ({','.join('?' * len(ids))}) ORDER BY send_at",
                ids)]
            atts = {}
            for a in c.execute(f"SELECT * FROM attachments WHERE message_id IN ({','.join('?' * len(ids))}) ORDER BY id", ids):
                atts.setdefault(a["message_id"], []).append(dict(a))
            labs = labels_of(c, [mid]).get(mid, [])
            all_labels = [dict(x) for x in c.execute("SELECT * FROM ulabels ORDER BY name")]
            lst = one(c, "SELECT * FROM lists WHERE id = ?", (m["list_id"],)) if m["list_id"] else None
            blocked = c.execute("SELECT 1 FROM blocked WHERE email = ?", (m["sender_email"].lower(),)).fetchone() is not None
        return s.render(request, "v3_message.html", m=m, thread=thread, replies=replies, atts=atts, labs=labs,
                        all_labels=all_labels, lst=lst, blocked=blocked, today=TODAY)

    @app.post("/api/messages/{mid}/star")
    async def v3_star(request: Request, mid: int):
        s.user(request)
        on = 1 if (await s.json(request)).get("starred", True) else 0
        with s.db() as c:
            one(c, "SELECT id FROM messages WHERE id = ?", (mid,))
            c.execute("UPDATE messages SET starred = ? WHERE id = ?", (on, mid))
        return s.ok("Starred" if on else "Star removed", starred=bool(on))

    @app.post("/m/{mid}/labels")
    async def v3_msg_labels(request: Request, mid: int):
        s.user(request)
        f = await s.form(request)
        with s.db() as c:
            one(c, "SELECT id FROM messages WHERE id = ?", (mid,))
            if f.get("add"):
                lab = one(c, "SELECT * FROM ulabels WHERE id = ?", (f["add"],))
                c.execute("INSERT OR IGNORE INTO msg_labels(message_id, label_id) VALUES(?, ?)", (mid, lab["id"]))
                msg = f"Label “{lab['name']}” added"
            elif f.get("remove"):
                lab = one(c, "SELECT * FROM ulabels WHERE id = ?", (f["remove"],))
                c.execute("DELETE FROM msg_labels WHERE message_id = ? AND label_id = ?", (mid, lab["id"]))
                msg = f"Label “{lab['name']}” removed"
            else:
                return s.redirect(request, f"/m/{mid}", "Choose a label", err=True)
        return s.redirect(request, f"/m/{mid}", msg)

    @app.post("/m/{mid}/report")
    async def v3_report(request: Request, mid: int):
        s.user(request)
        f = await s.form(request)
        kind = f.get("kind") if f.get("kind") in ("spam", "phishing") else "spam"
        with s.db() as c:
            m = one(c, "SELECT * FROM messages WHERE id = ?", (mid,))
            c.execute("UPDATE messages SET folder = 'spam', reported = ? WHERE id = ?", (kind, mid))
        return s.redirect(request, "/", f"Conversation “{m['subject']}” reported as {kind}")

    @app.post("/m/{mid}/block")
    async def v3_block(request: Request, mid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            m = one(c, "SELECT * FROM messages WHERE id = ?", (mid,))
            c.execute("INSERT OR IGNORE INTO blocked(email) VALUES(?)", (m["sender_email"].lower(),))
        return s.redirect(request, f"/m/{mid}", f"Blocked “{m['sender_email']}”: new mail from this sender goes to Spam")

    # ------------------------------------------------------------------------------------ compose, drafts
    @app.get("/compose")
    def v3_compose(request: Request, mode: str = "", msg: int = 0, to: str = ""):
        me = s.user(request)
        pre = {"to": to, "cc": "", "subject": "", "body": "", "reply_to_id": "", "forward_of": "", "orig": None, "atts": []}
        if msg and mode in ("reply", "reply_all", "forward"):
            with s.db() as c:
                m = one(c, "SELECT * FROM messages WHERE id = ?", (msg,))
                pre["atts"] = [dict(a) for a in c.execute("SELECT * FROM attachments WHERE message_id = ?", (msg,))]
            mine = me["email"].lower()
            pre["orig"] = m
            if mode == "forward":
                pre.update(subject=f"Fwd: {m['subject']}", forward_of=m["id"])
            else:
                sender = m["sender_email"].lower()
                to_set = [sender] if sender != mine else [a for a in (norm_addrs(m["to_addr"]) or "").split(", ") if a]
                cc_set = []
                if mode == "reply_all":
                    to_set += [a for a in (norm_addrs(m["to_addr"]) or "").split(", ") if a]
                    cc_set = [a for a in (norm_addrs(m["cc"]) or "").split(", ") if a]
                to_set = sorted({a for a in to_set if a and a != mine})
                cc_set = sorted({a for a in cc_set if a and a != mine and a not in to_set})
                subj = m["subject"] if m["subject"].lower().startswith("re:") else f"Re: {m['subject']}"
                pre.update(to=", ".join(to_set), cc=", ".join(cc_set), subject=subj, reply_to_id=m["id"])
        return s.render(request, "v3_compose.html", pre=pre, mode=mode)

    @app.post("/drafts")
    async def v3_draft_create(request: Request):
        s.user(request)
        f = await s.form(request)
        to, cc = norm_addrs(f.get("to", "")), norm_addrs(f.get("cc", ""))
        if not to or cc is None:
            return s.redirect(request, "/compose", "Please enter valid recipient addresses", err=True)
        with s.db() as c:
            for col in ("reply_to_id", "forward_of"):
                if f.get(col):
                    one(c, "SELECT id FROM messages WHERE id = ?", (f[col],))
            cur = c.execute("INSERT INTO drafts(to_addr, cc, subject, body, reply_to_id, forward_of, status, send_at, rev) "
                            "VALUES(?, ?, ?, ?, ?, ?, 'draft', NULL, 1)",
                            (to, cc, f.get("subject", ""), f.get("body", ""), int(f["reply_to_id"]) if f.get("reply_to_id") else None,
                             int(f["forward_of"]) if f.get("forward_of") else None))
        return s.redirect(request, f"/drafts/{cur.lastrowid}", "Draft saved. Review it, then send or schedule it.")

    @app.get("/drafts/{did}")
    def v3_draft(request: Request, did: int):
        s.user(request)
        with s.db() as c:
            dr = one(c, "SELECT * FROM drafts WHERE id = ?", (did,))
            orig = None
            if dr["forward_of"] or dr["reply_to_id"]:
                orig = c.execute("SELECT * FROM messages WHERE id = ?", (dr["forward_of"] or dr["reply_to_id"],)).fetchone()
            atts = [dict(a) for a in c.execute("SELECT * FROM attachments WHERE message_id = ?", (dr["forward_of"],))] \
                if dr["forward_of"] else []
            tz = c.execute("SELECT value FROM settings WHERE key = 'timezone'").fetchone()
        return s.render(request, "v3_draft.html", d=dr, orig=orig, atts=atts, now=V3_NOW, tz=tz[0] if tz else None)

    def _rev_ok(c, did, f):
        dr = one(c, "SELECT * FROM drafts WHERE id = ?", (did,))
        return dr, str(dr["rev"]) == str(f.get("rev", ""))

    STALE = "This message was changed since you opened it. Reload it and try again."

    @app.post("/drafts/{did}")
    async def v3_draft_update(request: Request, did: int):
        s.user(request)
        f = await s.form(request)
        to, cc = norm_addrs(f.get("to", "")), norm_addrs(f.get("cc", ""))
        with s.db() as c:
            dr, ok = _rev_ok(c, did, f)
            if not ok:
                return s.redirect(request, f"/drafts/{did}", STALE, err=True)
            if dr["status"] != "draft":
                return s.redirect(request, f"/drafts/{did}", "Only drafts can be edited", err=True)
            if not to or cc is None:
                return s.redirect(request, f"/drafts/{did}", "Please enter valid recipient addresses", err=True)
            c.execute("UPDATE drafts SET to_addr = ?, cc = ?, subject = ?, body = ?, rev = rev + 1 WHERE id = ?",
                      (to, cc, f.get("subject", ""), f.get("body", ""), did))
        return s.redirect(request, f"/drafts/{did}", "Draft saved")

    @app.post("/drafts/{did}/send")
    async def v3_draft_send(request: Request, did: int):
        s.user(request)
        f = await s.form(request)
        with s.db() as c:
            dr, ok = _rev_ok(c, did, f)
            if not ok:
                return s.redirect(request, f"/drafts/{did}", STALE, err=True)
            if dr["status"] not in ("draft", "scheduled"):
                return s.redirect(request, f"/drafts/{did}", "This message was already sent", err=True)
            when = (f.get("send_at") or "").replace("T", " ")[:16]
            if when:
                try:
                    ok = datetime.fromisoformat(when) > datetime.fromisoformat(V3_NOW)
                except ValueError:
                    ok = False
                if not ok:
                    return s.redirect(request, f"/drafts/{did}", "Pick a send time in the future (YYYY-MM-DD HH:MM)", err=True)
                c.execute("UPDATE drafts SET status = 'scheduled', send_at = ?, rev = rev + 1 WHERE id = ?", (when, did))
            else:
                c.execute("UPDATE drafts SET status = 'sent', send_at = ?, rev = rev + 1 WHERE id = ?", (V3_NOW, did))
        return s.redirect(request, f"/drafts/{did}", f"Send scheduled for {when}" if when else "Message sent")

    @app.post("/drafts/{did}/cancel")
    async def v3_draft_cancel(request: Request, did: int):
        s.user(request)
        f = await s.form(request)
        with s.db() as c:
            dr, ok = _rev_ok(c, did, f)
            if not ok:
                return s.redirect(request, f"/drafts/{did}", STALE, err=True)
            if dr["status"] != "scheduled":
                return s.redirect(request, f"/drafts/{did}", "This message is not scheduled", err=True)
            c.execute("UPDATE drafts SET status = 'draft', send_at = NULL, rev = rev + 1 WHERE id = ?", (did,))
        return s.redirect(request, f"/drafts/{did}", "Scheduled send canceled. The message is back in Drafts.")

    @app.post("/drafts/{did}/delete")
    async def v3_draft_delete(request: Request, did: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            dr = one(c, "SELECT * FROM drafts WHERE id = ?", (did,))
            if dr["status"] != "draft":
                return s.redirect(request, f"/drafts/{did}", "Only drafts can be discarded", err=True)
            c.execute("DELETE FROM drafts WHERE id = ?", (did,))
        return s.redirect(request, "/?folder=drafts", "Draft discarded")

    # ------------------------------------------------------------------------------------------ labels
    @app.get("/labels")
    def v3_labels(request: Request):
        s.user(request)
        with s.db() as c:
            rows = [dict(x) for x in c.execute(
                "SELECT u.*, (SELECT COUNT(*) FROM msg_labels ml JOIN messages m ON m.id = ml.message_id WHERE "
                "ml.label_id = u.id AND m.folder NOT IN ('trash', 'spam')) AS n FROM ulabels u ORDER BY name")]
        return s.render(request, "v3_labels.html", rows=rows)

    @app.post("/labels")
    async def v3_label_create(request: Request):
        s.user(request)
        f = await s.form(request)
        name = re.sub(r"\s*/\s*", "/", f.get("name", "")).strip()
        if not name:
            return s.redirect(request, "/labels", "Enter a label name", err=True)
        with s.db() as c:
            if c.execute("SELECT 1 FROM ulabels WHERE lower(name) = lower(?)", (name,)).fetchone():
                return s.redirect(request, "/labels", f"The label “{name}” already exists", err=True)
            c.execute("INSERT INTO ulabels(name) VALUES(?)", (name,))
        return s.redirect(request, "/labels", f"Label “{name}” created")

    @app.post("/labels/{lid}/delete")
    async def v3_label_delete(request: Request, lid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            lab = one(c, "SELECT * FROM ulabels WHERE id = ?", (lid,))
            c.execute("DELETE FROM msg_labels WHERE label_id = ?", (lid,))
            c.execute("DELETE FROM ulabels WHERE id = ?", (lid,))
            c.execute("UPDATE filters SET label_id = NULL WHERE label_id = ?", (lid,))
        return s.redirect(request, "/labels", f"Label “{lab['name']}” deleted (its conversations keep their other labels)")

    # ----------------------------------------------------------------------------------------- filters
    def crit_of(src) -> dict:
        return {k: (src.get(k) or "").strip() for k in ("from_q", "to_q", "subject_q", "has_words")}

    @app.get("/settings/filters")
    def v3_filters(request: Request):
        s.user(request)
        with s.db() as c:
            rows = [dict(x) for x in c.execute("SELECT f.*, u.name AS label FROM filters f LEFT JOIN ulabels u "
                                               "ON u.id = f.label_id ORDER BY f.id")]
        return s.render(request, "v3_filters.html", rows=rows)

    @app.get("/settings/filters/new")
    def v3_filter_new(request: Request, id: int = 0):
        s.user(request)
        f = {"id": 0, "from_q": "", "to_q": "", "subject_q": "", "has_words": ""}
        if id:
            with s.db() as c:
                f = one(c, "SELECT * FROM filters WHERE id = ?", (id,))
        return s.render(request, "v3_filter_new.html", f=f)

    @app.get("/settings/filters/preview")
    def v3_filter_preview(request: Request, id: int = 0, from_q: str = "", to_q: str = "", subject_q: str = "",
                          has_words: str = ""):
        s.user(request)
        crit = crit_of({"from_q": from_q, "to_q": to_q, "subject_q": subject_q, "has_words": has_words})
        if not any(crit.values()):
            return s.redirect(request, f"/settings/filters/new?id={id}" if id else "/settings/filters/new",
                              "Enter at least one search criterion", err=True)
        with s.db() as c:
            f = one(c, "SELECT * FROM filters WHERE id = ?", (id,)) if id else None
            hits = [dict(m) for m in c.execute("SELECT * FROM messages ORDER BY received DESC, id DESC")
                    if filter_matches(crit, m)]
            all_labels = [dict(x) for x in c.execute("SELECT * FROM ulabels ORDER BY name")]
        live = [m for m in hits if m["folder"] in ("inbox", "archive")]
        token = _sig(request.state.sess["csrf"], "filter", id, *crit.values())
        return s.render(request, "v3_filter_preview.html", f=f, crit=crit, hits=hits[:25], n_hits=len(hits),
                        n_live=len(live), token=token, all_labels=all_labels)

    async def save_filter(request: Request, fid: int):
        s.user(request)
        f = await s.form(request)
        crit = crit_of(f)
        back = f"/settings/filters/new?id={fid}" if fid else "/settings/filters/new"
        if f.get("token") != _sig(request.state.sess["csrf"], "filter", fid, *crit.values()):
            return s.redirect(request, back, "Preview the search first: the criteria changed since the preview", err=True)
        with s.db() as c:
            if fid:
                old = one(c, "SELECT * FROM filters WHERE id = ?", (fid,))
                if str(old["version"]) != str(f.get("version", "")):
                    return s.redirect(request, "/settings/filters", "This filter was changed since you opened it. "
                                      "Open it again to edit.", err=True)
            acts = {k: int(f.get(k) == "1") for k in ("skip_inbox", "mark_read", "star")}
            if not f.get("new_label") and not f.get("label_id") and not any(acts.values()):
                return s.redirect(request, back, "Choose at least one action", err=True)
            label_id = None
            if f.get("new_label"):
                name = re.sub(r"\s*/\s*", "/", f["new_label"]).strip()
                row = c.execute("SELECT id FROM ulabels WHERE lower(name) = lower(?)", (name,)).fetchone()
                label_id = row[0] if row else c.execute("INSERT INTO ulabels(name) VALUES(?)", (name,)).lastrowid
            elif f.get("label_id"):
                label_id = one(c, "SELECT * FROM ulabels WHERE id = ?", (f["label_id"],))["id"]
            msgs = [dict(m) for m in c.execute("SELECT * FROM messages")]
            hit = [m for m in msgs if filter_matches(crit, m)]
            matched = ",".join(str(m["id"]) for m in sorted(hit, key=lambda m: m["id"]))
            vals = (*crit.values(), label_id, acts["skip_inbox"], acts["mark_read"], acts["star"], matched)
            if fid:
                c.execute("UPDATE filters SET from_q=?, to_q=?, subject_q=?, has_words=?, label_id=?, skip_inbox=?, "
                          "mark_read=?, star=?, matched=?, version = version + 1 WHERE id = ?", (*vals, fid))
            else:
                c.execute("INSERT INTO filters(from_q, to_q, subject_q, has_words, label_id, skip_inbox, mark_read, star, "
                          "matched, version) VALUES(?,?,?,?,?,?,?,?,?,1)", vals)
            n = 0
            if f.get("apply_existing") == "1":
                for m in hit:
                    if m["folder"] not in ("inbox", "archive"):
                        continue
                    n += 1
                    if label_id:
                        c.execute("INSERT OR IGNORE INTO msg_labels(message_id, label_id) VALUES(?, ?)", (m["id"], label_id))
                    if acts["skip_inbox"] and m["folder"] == "inbox":
                        c.execute("UPDATE messages SET folder = 'archive' WHERE id = ?", (m["id"],))
                    if acts["mark_read"]:
                        c.execute("UPDATE messages SET is_read = 1 WHERE id = ?", (m["id"],))
                    if acts["star"]:
                        c.execute("UPDATE messages SET starred = 1 WHERE id = ?", (m["id"],))
        what = "updated" if fid else "created"
        return s.redirect(request, "/settings/filters", f"Filter {what}" + (f" and applied to {n} conversations" if n else ""))

    @app.post("/settings/filters")
    async def v3_filter_create(request: Request):
        return await save_filter(request, 0)

    @app.post("/settings/filters/{fid}")
    async def v3_filter_update(request: Request, fid: int):
        return await save_filter(request, fid)

    @app.post("/settings/filters/{fid}/delete")
    async def v3_filter_delete(request: Request, fid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            one(c, "SELECT id FROM filters WHERE id = ?", (fid,))
            c.execute("DELETE FROM filters WHERE id = ?", (fid,))
        return s.redirect(request, "/settings/filters", "Filter deleted")

    # ---------------------------------------------------------------------------------------- contacts
    @app.get("/contacts")
    def v3_contacts(request: Request, q: str = "", group: int = 0):
        s.user(request)
        with s.db() as c:
            groups = [dict(x) for x in c.execute("SELECT * FROM cgroups ORDER BY name")]
            where, args = ["1 = 1"], []
            if q:
                where.append("(name LIKE ? OR email LIKE ? OR company LIKE ?)")
                args += [f"%{q}%"] * 3
            if group:
                where.append("id IN (SELECT contact_id FROM cgroup_members WHERE group_id = ?)")
                args.append(group)
            rows, pager = s.paginate(request, c, f"SELECT * FROM contacts WHERE {' AND '.join(where)} ORDER BY name, id",
                                     args, V3_PER)
        return s.render(request, "v3_contacts.html", rows=rows, pager=pager, groups=groups, q=q, group=group)

    @app.get("/contacts/{cid}")
    def v3_contact(request: Request, cid: int):
        s.user(request)
        with s.db() as c:
            ct = one(c, "SELECT * FROM contacts WHERE id = ?", (cid,))
            groups = [x[0] for x in c.execute("SELECT g.name FROM cgroups g JOIN cgroup_members m ON m.group_id = g.id "
                                              "WHERE m.contact_id = ? ORDER BY g.name", (cid,))]
        return s.render(request, "v3_contact.html", ct=ct, groups=groups)

    @app.post("/contacts")
    async def v3_contact_create(request: Request):
        s.user(request)
        f = await s.form(request)
        email = norm_addrs(f.get("email", ""))
        if not f.get("name") or not email or "," in email:
            return s.redirect(request, "/contacts", "Enter a name and one valid email address", err=True)
        with s.db() as c:
            if c.execute("SELECT 1 FROM contacts WHERE lower(email) = ?", (email,)).fetchone():
                return s.redirect(request, "/contacts", f"A contact with {email} already exists", err=True)
            cid = c.execute("INSERT INTO contacts(name, email, company, birthday) VALUES(?, ?, ?, NULL)",
                            (f["name"], email, f.get("company", ""))).lastrowid
        return s.redirect(request, f"/contacts/{cid}", f"Contact “{f['name']}” created")

    @app.post("/contacts/groups")
    async def v3_group_create(request: Request):
        s.user(request)
        f = await s.form(request)
        name = f.get("name", "").strip()
        if not name:
            return s.redirect(request, "/contacts", "Enter a group name", err=True)
        with s.db() as c:
            if c.execute("SELECT 1 FROM cgroups WHERE lower(name) = lower(?)", (name,)).fetchone():
                return s.redirect(request, "/contacts", f"The group “{name}” already exists", err=True)
            gid = c.execute("INSERT INTO cgroups(name) VALUES(?)", (name,)).lastrowid
        return s.redirect(request, f"/contacts?group={gid}", f"Group “{name}” created")

    @app.post("/contacts/groups/{gid}/members")
    async def v3_group_add(request: Request, gid: int):
        s.user(request)
        await s.form(request)
        raw = await request.form()
        with s.db() as c:
            g = one(c, "SELECT * FROM cgroups WHERE id = ?", (gid,))
            try:
                ids = sorted({int(x) for x in raw.getlist("ids")})
            except ValueError:
                ids = []
            ids = [i for i in ids if c.execute("SELECT 1 FROM contacts WHERE id = ?", (i,)).fetchone()]
            if not ids:
                return s.redirect(request, "/contacts", "Select contacts to add", err=True)
            for i in ids:
                c.execute("INSERT OR IGNORE INTO cgroup_members(group_id, contact_id) VALUES(?, ?)", (gid, i))
        return s.redirect(request, f"/contacts?group={gid}", f"Added {len(ids)} to “{g['name']}”")

    @app.post("/contacts/groups/{gid}/members/{cid}/remove")
    async def v3_group_remove(request: Request, gid: int, cid: int):
        s.user(request)
        await s.form(request)
        with s.db() as c:
            c.execute("DELETE FROM cgroup_members WHERE group_id = ? AND contact_id = ?", (gid, cid))
        return s.redirect(request, f"/contacts?group={gid}", "Removed from group")

    # ------------------------------------------------------------------------------- lists, settings, help
    @app.get("/subscriptions")
    def v3_subs(request: Request):
        s.user(request)
        with s.db() as c:
            rows = [dict(x) for x in c.execute(
                "SELECT l.*, (SELECT COUNT(*) FROM messages m WHERE m.list_id = l.id AND m.folder NOT IN ('trash', 'spam')) AS n, "
                "(SELECT MAX(id) FROM messages m WHERE m.list_id = l.id) AS latest FROM lists l ORDER BY l.name")]
        return s.render(request, "v3_subs.html", rows=rows)

    @app.get("/lists/{lid}/unsubscribe")
    def v3_unsub_page(request: Request, lid: int, t: str = ""):
        s.user(request)
        with s.db() as c:
            li = one(c, "SELECT * FROM lists WHERE id = ?", (lid,))
        if t != li["token"]:
            return s.redirect(request, "/subscriptions", "This unsubscribe link is not valid", err=True)
        return s.render(request, "v3_unsub.html", li=li)

    @app.post("/lists/{lid}/unsubscribe")
    async def v3_unsub(request: Request, lid: int):
        s.user(request)
        f = await s.form(request)
        with s.db() as c:
            li = one(c, "SELECT * FROM lists WHERE id = ?", (lid,))
            if f.get("t") != li["token"]:
                return s.redirect(request, "/subscriptions", "This unsubscribe link is not valid", err=True)
            if li["status"] != "unsubscribed":
                c.execute("UPDATE lists SET status = 'unsubscribed', unsubscribed = ? WHERE id = ?", (TODAY, lid))
        return s.redirect(request, "/subscriptions", f"Unsubscribed from “{li['name']}”")

    @app.get("/settings")
    def v3_settings(request: Request):
        s.user(request)
        with s.db() as c:
            st = {x["key"]: x["value"] for x in c.execute("SELECT * FROM settings")}
            blocked = [x[0] for x in c.execute("SELECT email FROM blocked ORDER BY email")]
        return s.render(request, "v3_settings.html", st=st, blocked=blocked, today=TODAY)

    @app.post("/settings/vacation")
    async def v3_vacation(request: Request):
        s.user(request)
        f = await s.form(request)
        on = f.get("vacation_enabled") == "1"
        vals = {"vacation_enabled": "1" if on else "0", "vacation_start": f.get("vacation_start", ""),
                "vacation_end": f.get("vacation_end", ""), "vacation_subject": f.get("vacation_subject", ""),
                "vacation_body": f.get("vacation_body", ""),
                "vacation_contacts_only": "1" if f.get("vacation_contacts_only") == "1" else "0"}
        if on:
            try:
                a, b = date.fromisoformat(vals["vacation_start"]), date.fromisoformat(vals["vacation_end"])
            except ValueError:
                return s.redirect(request, "/settings", "Enter the first and last day as dates (YYYY-MM-DD)", err=True)
            if b < a:
                return s.redirect(request, "/settings", "The last day is before the first day", err=True)
            if not vals["vacation_subject"] or not vals["vacation_body"]:
                return s.redirect(request, "/settings", "Enter a subject and a message", err=True)
        with s.db() as c:
            for k, v in vals.items():
                c.execute("INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                          (k, v))
        return s.redirect(request, "/settings", "Vacation responder " + ("on" if on else "off"))

    @app.get("/search-help")
    def v3_help(request: Request):
        s.user(request)
        return s.render(request, "v3_help.html")
