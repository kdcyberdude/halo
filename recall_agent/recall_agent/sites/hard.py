"""Shared plumbing for the hard set (task version 4; recall_agent/tasks/hard.py, research/webarena-pro-hard.md).

A version-4 DB is the site's v3 DB plus the rows and tables of its `<site>/hard.py` (extend + SCHEMA, applied by
sites.server). Only DBs that carry the hard_media table get the hard pages and routes (each app.py calls register()
behind is_hard), so v0-v3 DBs, and every page they serve, are unchanged.

Pictures: hard_media rows map an opaque token to (kind, spec); GET /media/<token>.png|.gif renders the spec with
sites.media. The spec (the drawn values) is never served, which is the point: the facts exist only as pixels."""
from __future__ import annotations

import hashlib
import json
import sqlite3

from fastapi import HTTPException, Request
from fastapi.responses import Response

SCHEMA_MEDIA = "CREATE TABLE hard_media(token TEXT PRIMARY KEY, kind TEXT, spec TEXT);\n"


def is_hard(db_path: str) -> bool:
    c = sqlite3.connect(db_path)
    try:
        return c.execute("SELECT 1 FROM sqlite_master WHERE name='hard_media'").fetchone() is not None
    finally:
        c.close()


class Media:
    """Collects hard_media rows for one site and seed; add() returns the picture's URL."""

    def __init__(self, site: str, seed: int):
        self.site, self.seed, self.rows = site, seed, []

    def add(self, kind: str, spec: dict) -> str:
        token = hashlib.sha256(f"{self.site}:{self.seed}:{len(self.rows)}:{kind}".encode()).hexdigest()[:20]
        self.rows.append({"token": token, "kind": kind, "spec": json.dumps(spec, sort_keys=True)})
        return f"/media/{token}.{'gif' if kind == 'trailcam' else 'png'}"


def add_media_route(s) -> None:
    from .media import render

    @s.app.get("/media/{name}")
    def media(request: Request, name: str):
        s.user(request)
        token = name.rsplit(".", 1)[0]
        with s.db() as c:
            row = c.execute("SELECT kind, spec FROM hard_media WHERE token=?", (token,)).fetchone()
        if not row:
            raise HTTPException(404, "Not found")
        body, mime = render(row["kind"], row["spec"])
        return Response(body, media_type=mime, headers={"Cache-Control": "private, max-age=3600"})


def raw_v3(site: str, seed: int) -> dict:
    """Another site's v3 rows for this seed, built without the server's seed cache (whose lock is held while a hard
    extend runs): how one site's hard rows stay consistent with another's (mail look-alikes of LinkUp leads)."""
    import importlib
    mod = importlib.import_module(f"recall_agent.sites.{site}.seed")
    data = mod.build(seed)
    for fn in ("extend", "extend_v2", "extend_v3"):
        if hasattr(mod, fn):
            data = getattr(mod, fn)(seed, data)
    return data


def next_id(rows: list[dict], key: str = "id") -> int:
    return max((x[key] for x in rows), default=0) + 1
