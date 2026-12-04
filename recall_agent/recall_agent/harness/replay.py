"""Replay an endpoint card inside the live page (live cookies) with a freshly read CSRF token."""
from __future__ import annotations

import html as htmllib
import json
import re
from urllib.parse import quote, urlencode, urlsplit

from playwright.async_api import Page

from . import config

MAX_RESP = 800  # response excerpt of a write (status + short confirmation is enough)
# a GET's excerpt length is config.CFG.max_resp_get (a list page must be readable without re-opening it)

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

# Current values of the fields of the page's form that posts to `action` (path), as the browser would submit them.
_FORM_JS = r"""
([action, names]) => {
  const out = {};
  for (const f of document.forms) {
    let p; try { p = new URL(f.getAttribute('action') || location.href, location.href).pathname; } catch (e) { continue; }
    if (p !== action || (f.getAttribute('method') || 'get').toLowerCase() !== 'post') continue;
    const fd = new FormData(f);
    for (const n of names) if (!(n in out) && fd.has(n) && typeof fd.get(n) === 'string') out[n] = fd.get(n);
  }
  return out;
}
"""

_FETCH_JS = r"""
async ({url, method, headers, body}) => {
  const r = await fetch(url, {method, headers, body: body === null ? undefined : body, credentials: 'same-origin', redirect: 'follow'});
  return {status: r.status, redirected: r.redirected, url: r.url, ctype: r.headers.get('content-type') || '', text: (await r.text()).slice(0, 20000)};
}
"""


def _text(body: str, ctype: str, limit: int = MAX_RESP, links: bool = False) -> str:
    """Response excerpt: HTML is reduced to its <main> text (with `links`, each link keeps its target as
    `text [/path]` so ids on list pages stay usable)."""
    if "html" in ctype:
        m = re.search(r"<main.*?</main>", body, re.S | re.I)
        body = m.group(0) if m else body
        body = re.sub(r"<(script|style)\b.*?</\1>", " ", body, flags=re.S | re.I)
        if links:
            body = re.sub(r"<a\b[^>]*?href=\"([^\"]*)\"[^>]*>(.*?)</a>",
                          lambda m: f"{m.group(2)} [{m.group(1)}]" if m.group(1).startswith("/") else m.group(2),
                          body, flags=re.S | re.I)
        body = htmllib.unescape(re.sub(r"<[^>]+>", " ", body))
    body = re.sub(r"\s+", " ", body).strip()
    return body[: limit - 1] + "…" if len(body) > limit else body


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
    is_get = card["method"] in ("GET", "HEAD")
    by_name = {p["name"]: p for p in card["params"]}
    by_slot = {p["slot"]: p for p in card["params"] if p.get("slot")}
    vals, extra = {}, []
    for k, v in (params or {}).items():
        p = by_name.get(k) or by_slot.get(k)
        if p is None:
            if is_get:  # a GET card takes extra query params (page=2, filters) as they are
                extra.append((k, "" if v is None else str(v)))
                continue
            return {"status": None, "ok": False, "error": f"unknown param {k!r}; card params: {sorted(by_name)}"}
        vals[p["name"]] = v
    missing = [p["name"] for p in card["params"] if (p.get("required") or p["source"] == "path") and p["name"] not in vals]
    if missing:
        return {"status": None, "ok": False, "error": f"missing required params: {missing} (no request sent)"}
    # Omitted optional params are NOT filled with the recorded example (that wrote one record's values onto another).
    # Protocol fields and entity-free form defaults carry a `default`; a form POST may take the live form's values.
    for p in card["params"]:
        if p["name"] not in vals and "default" in p:
            vals[p["name"]] = p["default"]

    path = card["url_pattern"]
    for p in card["params"]:
        if p["source"] == "path":
            path = path.replace("{%s}" % p["name"], quote(str(vals[p["name"]]), safe=""))
    query = [(p["name"], str(vals[p["name"]])) for p in card["params"] if p["source"] == "query" and p["name"] in vals]
    query += extra
    url = origin + path + ("?" + urlencode(query) if query else "")
    body_fields = {p["name"]: _coerce(vals[p["name"]], p["type"], card["body_type"])
                   for p in card["params"] if p["source"] in ("form", "json") and p["name"] in vals}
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

    rest = [p["name"] for p in card["params"] if p["source"] == "form" and p["name"] not in body_fields]
    if rest and card["body_type"] == "form" and not is_get:  # the open page is this form: send its current values
        try:
            live = await page.evaluate(_FORM_JS, [path, rest])
            body_fields.update({k: v for k, v in (live or {}).items() if k in rest})
        except Exception:
            pass

    body = None
    if card["body_type"] == "json":
        headers["content-type"] = "application/json"
        body = json.dumps(body_fields)
    elif card["body_type"] == "form" or not is_get:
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
    limit = config.CFG.max_resp_get if is_get else MAX_RESP
    return {"status": r["status"], "ok": ok, "url": r["url"], "csrf_refreshed": refreshed,
            "response": _text(r["text"], r["ctype"], limit, links=is_get), "error": None}
