"""Shared plumbing for the sim sites: sessions, CSRF, SQLite, rendering, pagination, seed word lists."""
from __future__ import annotations

import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from jinja2 import ChoiceLoader, Environment, FileSystemLoader, select_autoescape

SHARED_TEMPLATES = Path(__file__).parent / "templates"
SESSION_SQL = "CREATE TABLE sessions(sid TEXT PRIMARY KEY, user_id INTEGER, csrf TEXT NOT NULL, flash TEXT);"
PASSWORD = "password"  # every seeded account uses it; the agent normally starts logged in


class LoginRequired(Exception):
    pass


def write_db(path: str, schema: str, data: dict[str, list[dict]]) -> None:
    c = sqlite3.connect(path)
    c.executescript(schema + SESSION_SQL)
    for table, rows in data.items():
        for row in rows:
            cols = ",".join(row)
            c.execute(f"INSERT INTO {table}({cols}) VALUES({','.join('?' * len(row))})", list(row.values()))
    c.commit()
    c.close()


class Site:
    """One sim app: a FastAPI app with cookie sessions, per-session CSRF and a SQLite DB."""

    def __init__(self, name: str, title: str, db_path: str, template_dir: Path, nav: list[tuple[str, str]]):
        self.name, self.title, self.db_path, self.nav = name, title, db_path, nav
        self.cookie = f"{name}_session"
        c = sqlite3.connect(db_path)  # v2 DBs carry a site_meta table; v2-only UI and routes are gated on this flag
        self.v2 = c.execute("SELECT 1 FROM sqlite_master WHERE name='site_meta'").fetchone() is not None
        c.close()
        self.env = Environment(
            loader=ChoiceLoader([FileSystemLoader(template_dir), FileSystemLoader(SHARED_TEMPLATES)]),
            autoescape=select_autoescape(default=True),
        )
        app = self.app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        app.state.site = self
        app.middleware("http")(self._session_mw)
        app.add_exception_handler(
            LoginRequired, lambda req, exc: RedirectResponse(f"/login?next={quote(str(req.url.path))}", 303)
        )

        @app.get("/login")
        def login_page(request: Request, next: str = "/"):
            return self.render(request, "login.html", next=next)

        @app.post("/login")
        async def login(request: Request):
            f = await self.form(request)
            with self.db() as c:
                u = c.execute("SELECT id FROM users WHERE username=? AND password=?",
                              (f.get("username", ""), f.get("password", ""))).fetchone()
                if not u:
                    self.flash(request, "Invalid username or password", err=True)
                    return RedirectResponse("/login", 303)
                c.execute("UPDATE sessions SET user_id=? WHERE sid=?", (u["id"], request.state.sess["sid"]))
            nxt = f.get("next") or "/"
            return RedirectResponse(nxt if nxt.startswith("/") else "/", 303)

        @app.post("/logout")
        async def logout(request: Request):
            await self.form(request)
            with self.db() as c:
                c.execute("UPDATE sessions SET user_id=NULL WHERE sid=?", (request.state.sess["sid"],))
            return RedirectResponse("/login", 303)

    # -- db / session -------------------------------------------------------------------------
    @contextmanager
    def db(self):
        c = sqlite3.connect(self.db_path, timeout=10)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    async def _session_mw(self, request: Request, call_next):
        sid = request.cookies.get(self.cookie)
        with self.db() as c:
            row = c.execute("SELECT * FROM sessions WHERE sid=?", (sid,)).fetchone() if sid else None
            new = row is None
            if new:
                sid, csrf = secrets.token_urlsafe(24), secrets.token_hex(16)
                c.execute("INSERT INTO sessions(sid, user_id, csrf) VALUES(?,?,?)", (sid, None, csrf))
                row = {"sid": sid, "user_id": None, "csrf": csrf, "flash": None}
        request.state.sess = dict(row)
        resp = await call_next(request)
        if new:
            resp.set_cookie(self.cookie, sid, httponly=True, samesite="lax", path="/")
        return resp

    def user(self, request: Request) -> dict:
        uid = request.state.sess["user_id"]
        if uid is None:
            raise LoginRequired()
        with self.db() as c:
            return dict(c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone())

    def flash(self, request: Request, msg: str, err: bool = False) -> None:
        with self.db() as c:
            c.execute("UPDATE sessions SET flash=? WHERE sid=?", (("err:" if err else "ok:") + msg, request.state.sess["sid"]))

    # -- CSRF-checked inputs ------------------------------------------------------------------
    async def form(self, request: Request) -> dict:
        f = await request.form()
        if f.get("csrf_token") != request.state.sess["csrf"]:
            raise HTTPException(403, "invalid CSRF token")
        return {k: (v.strip() if isinstance(v, str) else v) for k, v in f.items()}

    async def json(self, request: Request) -> dict:
        if request.headers.get("x-csrf-token") != request.state.sess["csrf"]:
            raise HTTPException(403, "invalid CSRF token")
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "invalid JSON")
        if not isinstance(body, dict):
            raise HTTPException(400, "expected a JSON object")
        return body

    # -- responses ----------------------------------------------------------------------------
    def render(self, request: Request, template: str, **ctx) -> HTMLResponse:
        sess = request.state.sess
        flash = None
        if sess.get("flash"):
            kind, _, msg = sess["flash"].partition(":")
            flash = {"kind": kind, "msg": msg}
            with self.db() as c:
                c.execute("UPDATE sessions SET flash=NULL WHERE sid=?", (sess["sid"],))
        me = None
        if sess["user_id"] is not None:
            with self.db() as c:
                me = dict(c.execute("SELECT * FROM users WHERE id=?", (sess["user_id"],)).fetchone())
        html = self.env.get_template(template).render(
            site=self, csrf=sess["csrf"], flash=flash, me=me, request=request, **ctx)
        return HTMLResponse(html)

    def redirect(self, request: Request, url: str, msg: str | None = None, err: bool = False) -> RedirectResponse:
        if msg:
            self.flash(request, msg, err)
        return RedirectResponse(url, 303)

    @staticmethod
    def ok(message: str, **data) -> JSONResponse:
        return JSONResponse({"ok": True, "message": message, **data})

    @staticmethod
    def error(message: str, status: int = 400) -> JSONResponse:
        return JSONResponse({"ok": False, "error": message}, status)

    @staticmethod
    def paginate(request: Request, c: sqlite3.Connection, sql: str, args=(), per: int = 10):
        total = c.execute(f"SELECT COUNT(*) FROM ({sql})", args).fetchone()[0]
        pages = max(1, -(-total // per))
        try:
            page = min(max(1, int(request.query_params.get("page", 1))), pages)
        except ValueError:
            page = 1
        rows = [dict(r) for r in c.execute(f"{sql} LIMIT ? OFFSET ?", (*args, per, (page - 1) * per))]

        def url(n):
            q = dict(request.query_params)
            q["page"] = n
            return f"{request.url.path}?{urlencode(q)}"

        pager = {"page": page, "pages": pages, "total": total,
                 "prev_url": url(page - 1) if page > 1 else None,
                 "next_url": url(page + 1) if page < pages else None}
        return rows, pager


def one(c: sqlite3.Connection, sql: str, args=()) -> dict:
    row = c.execute(sql, args).fetchone()
    if row is None:
        raise HTTPException(404, "Not found")
    return dict(row)


# -- seed vocabulary (deterministic sampling happens in each site's seed.py) -------------------
FIRST = """Ada Alan Amara Anya Arjun Beatriz Bilal Carmen Chen Dalia Dmitri Elena Emeka Farah Felix Gita Hana Hugo
Ines Ivan Jamal Jana Kai Keiko Lars Leila Luca Maya Mateo Nadia Nikhil Noor Olga Omar Pablo Priya Quinn Rafael Rosa
Sami Sara Sven Tariq Tomas Uma Valentina Wei Yara Yusuf Zara Zofia""".split()
LAST = """Abbott Alvarez Bauer Becker Castillo Chen Costa Dubois Eriksen Fischer Garcia Gupta Haddad Hansen Ibrahim
Ito Jansen Kim Kowalski Larsen Lopez Martin Meyer Moreau Nakamura Novak Okafor Olsen Park Patel Petrov Quinn Reyes
Rossi Sato Schmidt Silva Singh Sousa Tanaka Torres Ueda Vargas Weber Wright Xu Yilmaz Young Zhang Zimmer""".split()
CITIES = """Austin Berlin Bogota Boston Cairo Chicago Denver Dublin Lagos Lisbon Lyon Madrid Melbourne Montreal
Nairobi Osaka Oslo Porto Prague Seattle Seoul Toronto Valencia Warsaw Zurich""".split()
WORDS = """amber apex arrow atlas aurora beacon birch bolt cedar cinder comet coral crest delta drift ember falcon
fern flint forge glacier granite harbor hazel horizon iris jade juniper kestrel lantern lumen maple meadow mesa
nimbus nova oak onyx orbit pebble pine prism quartz raven ridge river sable sage slate solar spruce summit tidal
timber vale vertex willow zenith""".split()


def unique(r, make, n: int, taken: set | None = None) -> list:
    out, seen = [], set(taken or ())
    while len(out) < n:
        v = make()
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out
