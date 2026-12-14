"""Run the sim sites in-process (uvicorn in threads on 127.0.0.1), one SQLite DB per site instance."""
from __future__ import annotations

import importlib
import secrets
import shutil
import socket
import sqlite3
import tempfile
import threading
import time

import uvicorn

from .base import write_db
from .mail.routing import add_notices

SITES = ("shop", "forge", "forum", "network")
_TMP = tempfile.mkdtemp(prefix="recall_sites_")
_seed_cache: dict[tuple[str, int, int], tuple[dict, str]] = {}
_running: list["SiteHandle"] = []
_lock = threading.Lock()


def site_data(site: str, seed: int, version: int = 0) -> dict:
    """The seeded rows for (site, seed); task generation samples params from these.
    version=1 is the v0 data plus a larger extension (more rows, labels, heavy users) used by v1 templates.
    version=2 is the v1 data plus the RecallBench v2 extension (seed.extend_v2, schema SCHEMA_V2); the v2-only
    "mail" site has a single data version, built by its seed.build."""
    return _seeded(site, seed, version)[0]


def template_db(site: str, seed: int, version: int = 0) -> str:
    """Path of the seeded (never modified) template DB that episodes copy; graders diff against it."""
    return _seeded(site, seed, version)[1]


def _seeded(site: str, seed: int, version: int = 0) -> tuple[dict, str]:
    key = (site, seed, version)
    with _lock:
        if key in _seed_cache:
            return _seed_cache[key]
        mod = importlib.import_module(f"recall_agent.sites.{site}.seed")
        data, schema = mod.build(seed), mod.SCHEMA
        if version >= 1 and hasattr(mod, "extend"):
            data = mod.extend(seed, data)
        if version >= 2 and hasattr(mod, "extend_v2"):
            data, schema = mod.extend_v2(seed, data), schema + mod.SCHEMA_V2
        if version >= 3 and hasattr(mod, "extend_v3"):  # v3 (hard pool): v2 data plus the site's optional v3 rows
            data, schema = mod.extend_v3(seed, data), schema + getattr(mod, "SCHEMA_V3", "")
        if version == 4:  # hard set: v3 data plus the site's hard rows and tables (sites/<site>/hard.py)
            hmod = importlib.import_module(f"recall_agent.sites.{site}.hard")
            data, schema = hmod.extend(seed, data), schema + hmod.SCHEMA
        if version == 5 and site == "mail":
            add_notices(seed, data)
        path =f"{_TMP}/{site}_{seed}{f'_v{version}' if version else ''}_template.sqlite"
        write_db(path, schema, data)
        _seed_cache[key] = (data, path)
        return _seed_cache[key]


def fresh_db(site: str, seed: int, version: int = 0) -> str:
    """A new copy of the seeded DB for one episode."""
    path = tempfile.mktemp(prefix=f"{site}_{seed}_", suffix=".sqlite", dir=_TMP)
    shutil.copyfile(_seeded(site, seed, version)[1], path)
    return path


class SiteHandle:
    """A running site instance: base_url, its DB, and cookies that log the agent in as the default user."""

    def __init__(self, site: str, base_url: str, db_path: str, server: uvicorn.Server, thread: threading.Thread):
        self.site, self.base_url, self.db_path = site, base_url, db_path
        self._server, self._thread = server, thread
        self.companions: list[SiteHandle] = []  # other sites of a cross-site episode: login_cookies() logs into them too

    def login_cookies(self) -> list[dict]:
        return self._own_cookies() + [ck for h in self.companions for ck in h._own_cookies()]

    def _own_cookies(self) -> list[dict]:
        sid = secrets.token_urlsafe(24)
        c = sqlite3.connect(self.db_path)
        c.execute("INSERT INTO sessions(sid, user_id, csrf) VALUES(?,?,?)", (sid, 1, secrets.token_hex(16)))
        c.commit()
        c.close()
        return [{"name": f"{self.site}_session", "value": sid, "domain": "127.0.0.1", "path": "/",
                 "httpOnly": True, "sameSite": "Lax"}]

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)

    def __repr__(self):
        return f"SiteHandle({self.site!r}, {self.base_url!r})"


def start_site(site: str, seed: int, port: int = 0, db_path: str | None = None, version: int = 0,
               nav_extra: list[tuple[str, str]] | None = None) -> SiteHandle:
    """Start one site on 127.0.0.1:port (0 = any free port) with a fresh seeded DB (v0 data, or v1's larger data).
    nav_extra: (label, absolute url) links appended to the top nav, e.g. ("Mail", mail_base_url) in cross-site episodes."""
    db_path = db_path or fresh_db(site, seed, version)
    app = importlib.import_module(f"recall_agent.sites.{site}.app").create_app(db_path)
    app.state.site.nav = app.state.site.nav + list(nav_extra or [])
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True, name=f"site-{site}")
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        if not thread.is_alive() or time.time() > deadline:
            raise RuntimeError(f"site {site} failed to start")
        time.sleep(0.01)
    h = SiteHandle(site, f"http://127.0.0.1:{sock.getsockname()[1]}", db_path, server, thread)
    h.title = app.state.site.title
    return h


def start_sites(seed: int, port_base: int = 8100, version: int = 0) -> dict[str, str]:
    """Start all four sites on port_base+0..3 (version 2: plus mail on port_base+4).
    Returns {"shop": "http://127.0.0.1:PORT", ...}."""
    stop()
    for i, site in enumerate(SITES + (("mail",) if version >= 2 else ())):
        _running.append(start_site(site, seed, port_base + i if port_base else 0, version=version))
    return {h.site: h.base_url for h in _running}


def handles() -> dict[str, SiteHandle]:
    """Handles of the sites started by start_sites()."""
    return {h.site: h for h in _running}


def stop() -> None:
    while _running:
        _running.pop().stop()
