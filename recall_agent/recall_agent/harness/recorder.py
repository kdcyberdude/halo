"""Network recorder -> endpoint cards, plus the SQLite recall store with lexical (BM25) lookup."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from urllib.parse import parse_qsl, unquote, urlsplit

from playwright.async_api import BrowserContext, Request

CSRF_RE = re.compile(r"csrf|xsrf|authenticity|form_key|^_token$", re.I)
ID_RE = re.compile(r"^(\d+|(?=.*\d)[0-9a-f]{8,}|[0-9a-f-]{36})$", re.I)
MAX_CARD_CHARS = 1200  # ~300 tokens


def _type(v) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int) or (isinstance(v, str) and re.fullmatch(r"-?\d+", v)):
        return "int"
    if isinstance(v, float) or (isinstance(v, str) and re.fullmatch(r"-?\d+\.\d+", v)):
        return "float"
    return {dict: "object", list: "array"}.get(type(v), "str")


def _parse_multipart(body: str) -> dict:
    return dict(re.findall(r'name="([^"]+)"\r?\n\r?\n(.*?)\r?\n--', body, re.S))


def _singular(seg: str) -> str:
    seg = re.sub(r"[^a-z0-9]+", "_", seg.lower()).strip("_") or "item"
    return seg[:-1] if seg.endswith("s") and len(seg) > 3 else seg


def _templ(path: str, by_val: dict) -> str:
    return "/".join("{%s}" % by_val[s] if s in by_val else "{id}" if ID_RE.match(s) else s for s in path.split("/"))


class Recorder:
    """Attach to a browser context; capture XHR/fetch, form POSTs and query GETs on the site origins."""

    def __init__(self, sites: dict[str, str] | None = None):
        self.origins = {urlsplit(u).netloc: name for name, u in (sites or {}).items()}
        self.entries: list[dict] = []
        self.pages: list[str] = []  # recent HTML documents (to locate CSRF token sources)
        self._pending: set[asyncio.Task] = set()
        self.context: BrowserContext | None = None

    def attach(self, context: BrowserContext) -> "Recorder":
        self.context = context
        context.on("requestfinished", lambda r: self._spawn(r))
        return self

    def _spawn(self, req: Request):
        t = asyncio.ensure_future(self._on_finished(req))
        self._pending.add(t)
        t.add_done_callback(self._pending.discard)

    def site_of(self, url: str) -> str | None:
        netloc = urlsplit(url).netloc
        if self.origins:
            return self.origins.get(netloc)
        return netloc if url.startswith("http") else None

    async def _on_finished(self, req: Request):
        try:
            site, rt, method = self.site_of(req.url), req.resource_type, req.method
            if site is None:
                return
            resp = await req.response()
            if resp is None:
                return
            text = ""
            if resp.status < 300 or resp.status >= 400:
                try:
                    text = await resp.text()
                except Exception:
                    pass
            if rt == "document" and method == "GET":
                self.pages = (self.pages + [text])[-30:]
            keep = rt in ("xhr", "fetch") or (rt == "document" and (method != "GET" or urlsplit(req.url).query))
            if not keep:
                return
            self.entries.append({
                "site": site, "method": method, "url": req.url, "kind": rt,
                "headers": await req.all_headers(), "body": req.post_data or "",
                "status": resp.status, "location": (await resp.all_headers()).get("location", ""),
                "resp_type": resp.headers.get("content-type", ""), "resp": text[:2000] if rt != "document" else "",
                "referer": req.headers.get("referer", ""), "t": time.time(),
            })
        except Exception:
            pass

    async def flush(self):
        if self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)

    def _csrf_source(self, field: str, value: str, cookies: dict) -> str:
        if value:
            found = []  # (preference, selector); an input named like the field beats a meta tag
            for html in reversed(self.pages):
                for mt in re.finditer(re.escape(value), html):
                    tag = html[html.rfind("<", 0, mt.start()): html.find(">", mt.start()) + 1]
                    m = re.search(r'name="([^"]+)"', tag)
                    if m and tag.startswith(("<meta", "<input")):
                        el = tag[1:tag.find(" ")]
                        found.append((0 if m.group(1) == field else 1 if el == "meta" else 2, f'{el}[name="{m.group(1)}"]'))
            if found:
                return min(found)[1]
            for k, v in cookies.items():
                if v == value:
                    return f"cookie:{k}"
        return f'input[name="{field}"]'

    async def build_cards(self, slots: dict | None = None, note: str = "") -> list[dict]:
        """Turn the network log into endpoint cards. `slots` maps task slot names to the values used
        in this run, so matching request fields get named/marked as task parameters."""
        await self.flush()
        slots = {k: str(v) for k, v in (slots or {}).items() if v is not None and str(v) != ""}
        by_val = {v: k for k, v in slots.items()}
        cookies = {}
        if self.context is not None:
            try:
                cookies = {c["name"]: c["value"] for c in await self.context.cookies()}
            except Exception:
                pass
        cards: dict[str, dict] = {}
        for e in self.entries:
            u = urlsplit(e["url"])
            params, segs, prev = [], [], "item"
            for seg in map(unquote, u.path.split("/")):
                if seg and (seg in by_val or ID_RE.match(seg)):
                    name = by_val.get(seg) or f"{_singular(prev)}_id"
                    params.append({"name": name, "source": "path", "type": _type(seg), "example": seg, "required": True})
                    segs.append("{%s}" % name)
                else:
                    segs.append(seg)
                    prev = seg or prev
            pattern = "/".join(segs) or "/"
            csrf = None
            for k, v in parse_qsl(u.query, keep_blank_values=True):
                params.append({"name": k, "source": "query", "type": _type(v), "example": v, "required": v in by_val})
            ctype = e["headers"].get("content-type", "")
            body, body_type = {}, ""
            if e["body"]:
                if "json" in ctype:
                    body_type = "json"
                    try:
                        body = json.loads(e["body"])
                    except Exception:
                        body = {}
                    body = body if isinstance(body, dict) else {}
                elif "multipart" in ctype:
                    body_type, body = "form", _parse_multipart(e["body"])
                else:
                    body_type, body = "form", dict(parse_qsl(e["body"], keep_blank_values=True))
            for k, v in body.items():
                if CSRF_RE.search(k):
                    csrf = {"in": "body", "field": k, "from": self._csrf_source(k, str(v), cookies)}
                    continue
                params.append({"name": k, "source": body_type, "type": _type(v), "example": v,
                               "required": str(v) in by_val, **({"slot": by_val[str(v)]} if str(v) in by_val and by_val[str(v)] != k else {})})
            for h, v in e["headers"].items():
                if CSRF_RE.search(h) and csrf is None:
                    csrf = {"in": "header", "field": h, "from": self._csrf_source(h, v, cookies)}
            success = {"status": e["status"]}
            if e["location"]:
                success["redirect"] = _templ(urlsplit(e["location"]).path, by_val)
            if "json" in e["resp_type"]:
                try:
                    rj = json.loads(e["resp"])
                    if isinstance(rj, dict):
                        success["json"] = {k: v for k, v in rj.items() if isinstance(v, bool)}
                        success["keys"] = list(rj)[:8]
                except Exception:
                    pass
            ref = urlsplit(e["referer"]).path
            kind = "form POST" if e["kind"] == "document" and e["method"] != "GET" else ("page GET" if e["kind"] == "document" else e["kind"])
            effect = f"{kind} from page {_templ(ref, by_val) if ref else '?'}"
            if note:
                effect += f'; recorded for: "{note[:160]}"'
            cid = e["site"] + "-" + hashlib.sha1(f"{e['method']} {pattern} {sorted(p['name'] for p in params)}".encode()).hexdigest()[:6]
            cards[cid] = {"id": cid, "site": e["site"], "method": e["method"], "url_pattern": pattern,
                          "origin": f"{u.scheme}://{u.netloc}", "body_type": body_type, "params": params,
                          "csrf": csrf, "effect": effect, "success": success, "page": ref}
        return list(cards.values())


def render_card(c: dict) -> str:
    ps = []
    for p in c["params"]:
        ex = json.dumps(p["example"]) if not isinstance(p["example"], str) else repr(p["example"][:40])
        ps.append(f"{p['name']}({p['source']},{p['type']}{',req' if p.get('required') else ''}{',slot=' + p['slot'] if p.get('slot') else ''},e.g. {ex})")
    lines = [f"card {c['id']}: {c['method']} {c['url_pattern']}" + (f" ({c['body_type']} body)" if c["body_type"] else ""),
             "params: " + ("; ".join(ps) if ps else "none")]
    if c.get("csrf"):
        lines.append(f"csrf: {c['csrf']['in']} {c['csrf']['field']} <- {c['csrf']['from']} (auto-refreshed on replay)")
    lines.append(f"effect: {c['effect']}")
    lines.append("check: " + json.dumps(c["success"], separators=(",", ":")))
    s = "\n".join(lines)
    return s if len(s) <= MAX_CARD_CHARS else s[: MAX_CARD_CHARS - 1] + "…"


def _tokens(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower()) if len(t) > 1]


def _card_text(c: dict) -> str:
    return " ".join([c["method"], c["url_pattern"].replace("/", " ").replace("_", " "), c["effect"].replace("_", " "),
                     " ".join(f"{p['name']} {p.get('slot', '')} {p['example'] if p['type'] == 'str' else ''}".replace("_", " ")
                              for p in c["params"])])


class RecallStore:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cards (id TEXT PRIMARY KEY, site TEXT, card TEXT, text TEXT, created REAL)")

    def add(self, cards: list[dict]):
        for c in cards:
            self.db.execute("INSERT OR REPLACE INTO cards VALUES (?,?,?,?,?)",
                            (c["id"], c["site"], json.dumps(c), _card_text(c), time.time()))
        self.db.commit()

    def get(self, card_id: str) -> dict | None:
        r = self.db.execute("SELECT card FROM cards WHERE id=?", (card_id,)).fetchone()
        return json.loads(r[0]) if r else None

    def all(self, site: str | None = None) -> list[dict]:
        q = "SELECT card FROM cards" + (" WHERE site=?" if site else "") + " ORDER BY created"
        return [json.loads(r[0]) for r in self.db.execute(q, (site,) if site else ())]

    def lookup(self, site: str, intent: str, k: int = 5) -> list[dict]:
        rows = [(json.loads(c), _tokens(t)) for c, t in self.db.execute("SELECT card, text FROM cards WHERE site=?", (site,))]
        if not rows:
            return []
        q, n = set(_tokens(intent)), len(rows)
        avgdl = sum(len(t) for _, t in rows) / n or 1
        df = Counter(w for _, t in rows for w in set(t))
        scored = []
        for c, toks in rows:
            tf = Counter(toks)
            s = sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * len(toks) / avgdl))
                    for w in q if w in tf)
            scored.append((s, c))
        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:k]]
