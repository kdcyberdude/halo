"""mail: a Gmail-like webmail (RecallBench v2 only): inbox/archive/trash/snoozed, labels, search, message actions."""
from datetime import date
from pathlib import Path

from fastapi import Request

from ..base import Site, one
from .seed import LABELS, TODAY

FOLDERS = ("inbox", "snoozed", "archive", "trash")


def create_app(db_path: str):
    s = Site("mail", "Mail", db_path, Path(__file__).parent / "templates",
             nav=[("Inbox", "/"), ("Snoozed", "/?folder=snoozed"), ("Archive", "/?folder=archive"), ("Trash", "/?folder=trash")])
    app = s.app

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

    return app
