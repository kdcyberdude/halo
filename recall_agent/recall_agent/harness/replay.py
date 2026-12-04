"""Replay an endpoint card inside the live page (live cookies) with a freshly read CSRF token."""
from __future__ import annotations

import html as htmllib
import json
import re
from urllib.parse import quote, urlencode, urlsplit

from playwright.async_api import Page

MAX_RESP = 800

_TOKEN_JS = r"""
([src, field]) => {
  const q = s => { try { return document.querySelector(s); } catch (e) { return null; } };
  const ck = n => { const m = document.cookie.split('; ').find(c => c.startsWith(n + '=')); return m ? decodeURIComponent(m.slice(n.length + 1)) : null; };
  if (src.startsWith('cookie:')) { const v = ck(src.slice(7)); if (v) return v; }
  else { const el = q(src); if (el) return el.content || el.value; }
  const el = q(`input[name="${field}"]`) || q('meta[name*=csrf i]') || q('input[name*=csrf i]') || q('input[name*=token i][type=hidden]');
  return el ? (el.content || el.value) : (ck(field) || ck('csrftoken') || ck('XSRF-TOKEN'));
}
"""

_FETCH_JS = r"""
async ({url, method, headers, body}) => {
  const r = await fetch(url, {method, headers, body: body === null ? undefined : body, credentials: 'same-origin', redirect: 'follow'});
  return {status: r.status, redirected: r.redirected, url: r.url, ctype: r.headers.get('content-type') || '', text: (await r.text()).slice(0, 20000)};
}
"""


def _text(body: str, ctype: str) -> str:
    if "html" in ctype:
        m = re.search(r"<main.*?</main>", body, re.S | re.I)
        body = m.group(0) if m else body
        body = re.sub(r"<(script|style)\b.*?</\1>", " ", body, flags=re.S | re.I)
        body = htmllib.unescape(re.sub(r"<[^>]+>", " ", body))
    body = re.sub(r"\s+", " ", body).strip()
    return body[: MAX_RESP - 1] + "…" if len(body) > MAX_RESP else body


def _coerce(v, typ: str, body_type: str):
    if body_type != "json" or not isinstance(v, str):
        return v
    try:
        return {"int": int, "float": float, "bool": lambda s: s.lower() in ("1", "true", "yes"),
                "object": json.loads, "array": json.loads}.get(typ, str)(v)
    except Exception:
        return v


def _pattern_re(p: str) -> str:
    return "^" + re.sub(r"\\\{[^}]+\\\}", "[^/]+", re.escape(p)) + "$"


async def _token(page: Page, card: dict) -> str | None:
    c = card["csrf"]
    try:
        return await page.evaluate(_TOKEN_JS, [c["from"], c["field"]])
    except Exception:
        return None


async def replay(page: Page, card: dict, params: dict, origin: str | None = None) -> dict:
    """Returns {status, ok, response, url, csrf_refreshed, error}. `origin` rebases the card onto the live site
    (a card recorded on another instance of the same site keeps working)."""
    origin = (origin or card["origin"]).rstrip("/")
    try:
        return await _replay(page, card, params, origin)
    except Exception as e:
        return {"status": None, "ok": False, "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}


async def _replay(page: Page, card: dict, params: dict, origin: str) -> dict:
    by_name = {p["name"]: p for p in card["params"]}
    by_slot = {p["slot"]: p for p in card["params"] if p.get("slot")}
    vals = {}
    for k, v in (params or {}).items():
        p = by_name.get(k) or by_slot.get(k)
        if p is None:
            return {"status": None, "ok": False, "error": f"unknown param {k!r}; card params: {sorted(by_name)}"}
        vals[p["name"]] = v
    missing = [p["name"] for p in card["params"] if p.get("required") and p["name"] not in vals]
    if missing:
        return {"status": None, "ok": False, "error": f"missing required params: {missing}"}
    for p in card["params"]:
        vals.setdefault(p["name"], p["example"])

    path = card["url_pattern"]
    for p in card["params"]:
        if p["source"] == "path":
            path = path.replace("{%s}" % p["name"], quote(str(vals[p["name"]]), safe=""))
    query = [(p["name"], str(vals[p["name"]])) for p in card["params"] if p["source"] == "query"]
    url = origin + path + ("?" + urlencode(query) if query else "")
    body_fields = {p["name"]: _coerce(vals[p["name"]], p["type"], card["body_type"])
                   for p in card["params"] if p["source"] in ("form", "json")}
    headers, refreshed = {}, False

    if card.get("csrf"):
        if not page.url.startswith(origin):
            await page.goto(origin + (card.get("page") or "/"))
        tok = await _token(page, card)
        if not tok:
            for path_try in (card.get("page"), "/"):
                if path_try:
                    try:
                        await page.goto(origin + path_try)
                    except Exception:
                        continue
                    if tok := await _token(page, card):
                        break
        if tok:
            refreshed = True
            if card["csrf"]["in"] == "header":
                headers[card["csrf"]["field"]] = tok
            else:
                body_fields[card["csrf"]["field"]] = tok
    elif not page.url.startswith(origin):
        await page.goto(origin + "/")

    body = None
    if card["body_type"] == "json":
        headers["content-type"] = "application/json"
        body = json.dumps(body_fields)
    elif card["body_type"] == "form" or card["method"] not in ("GET", "HEAD"):
        headers["content-type"] = "application/x-www-form-urlencoded"
        body = urlencode([(k, str(v)) for k, v in body_fields.items()])
    r = await page.evaluate(_FETCH_JS, {"url": url, "method": card["method"], "headers": headers, "body": body})

    want, ok = card["success"], False
    if 300 <= want.get("status", 200) < 400:
        ok = r["status"] < 400 and r["redirected"]
        if ok and want.get("redirect"):
            ok = bool(re.match(_pattern_re(want["redirect"]), urlsplit(r["url"]).path))
    elif r["status"] < 300:
        ok = True
        if want.get("json"):
            try:
                rj = json.loads(r["text"])
                ok = all(rj.get(k) == v for k, v in want["json"].items())
            except Exception:
                ok = False
    return {"status": r["status"], "ok": ok, "url": r["url"], "csrf_refreshed": refreshed,
            "response": _text(r["text"], r["ctype"]), "error": None}
