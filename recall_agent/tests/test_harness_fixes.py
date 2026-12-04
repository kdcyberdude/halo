"""Harness fixes: replay never fills omitted params with recorded examples, GET replays (long excerpt, extra query
params), slot-less card inference, GraphQL operation identity, richer snapshots and snapshot digests."""
import asyncio
import json
import re
import secrets

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from recall_agent.harness.agent import compact, digest
from recall_agent.harness.browser import BrowserPool
from recall_agent.harness.recorder import Recorder, render_card
from recall_agent.harness.replay import replay
from test_harness import serve

# ---------------------------------------------------------------- fake contacts site
SESS: dict[str, str] = {}
CONTACTS = {i: {"name": f"Person {i:02d}", "company": "Acme" if i % 2 else "Globex", "phone": f"+1 555-01{i:02d}",
                "tag": "lead"} for i in range(1, 81)}
COUPONS: dict[str, bool] = {}
PRODUCTS = {i: {"name": f"Widget {i}", "price": 10.0 * i} for i in range(1, 4)}
API_CALLS = {"n": 0}


def render(req: Request, title: str, body: str) -> HTMLResponse:
    tok = SESS.get(req.cookies.get("sid", ""), "")
    return HTMLResponse(f'<html><head><title>{title}</title><meta name="csrf-token" content="{tok}"></head><body>'
                        f'<header><b>CRM</b> <nav><a href="/contacts">Contacts</a> <a href="/coupons/new">Coupons</a></nav>'
                        f' Signed in as <b id="whoami">bob</b></header><main>{body}</main></body></html>')


def make_site() -> FastAPI:
    app = FastAPI()

    def tok(req):
        return SESS.get(req.cookies.get("sid", ""))

    @app.get("/contacts")
    def contacts(req: Request, q: str = "", page: int = 1):
        rows = [(i, c) for i, c in CONTACTS.items() if q.lower() in (c["name"] + c["company"]).lower()]
        rows = rows[(page - 1) * 30: page * 30]
        trs = "".join(f'<tr><td><a href="/contacts/{i}">{c["name"]}</a></td><td>{c["company"]}</td><td>{c["tag"]}</td></tr>'
                      for i, c in rows)
        return render(req, "Contacts", f"<h1>Contacts (page {page})</h1><table>{trs}</table>"
                                                  f'<a href="/contacts?q={q}&page={page + 1}">Next</a>')

    @app.get("/contacts/{cid}")
    def contact(req: Request, cid: int):
        c = CONTACTS[cid]
        opts = "".join(f"<option{' selected' if t == c['tag'] else ''}>{t}</option>" for t in ("lead", "customer", "partner"))
        return render(req, c["name"], f"""<h1>{c['name']}</h1><p id="phone">{c['phone']}</p><p id="tag">{c['tag']}</p>
<label>Phone <input id="phone-input" value="{c['phone']}"></label><label>Tag <select id="tag-select">{opts}</select></label>
<button id="save" onclick="save()">Save details</button><p id="msg"></p>
<script>async function save(){{const r=await fetch('/api/contacts/{cid}',{{method:'POST',headers:{{'Content-Type':'application/json',
'X-CSRF-Token':document.querySelector('meta[name=csrf-token]').content}},body:JSON.stringify({{phone:document.getElementById('phone-input').value,
tag:document.getElementById('tag-select').value}})}});const j=await r.json();document.getElementById('msg').textContent='saved '+j.tag;}}</script>""")

    @app.post("/api/contacts/{cid}")
    async def contact_update(req: Request, cid: int):
        API_CALLS["n"] += 1
        if req.headers.get("x-csrf-token") != tok(req):
            return JSONResponse({"ok": False}, status_code=403)
        body = await req.json()
        CONTACTS[cid].update({k: v for k, v in body.items() if k in ("phone", "tag")})
        return {"ok": True, **CONTACTS[cid]}

    @app.get("/coupons/new")
    def coupon_new(req: Request):
        return render(req, "New coupon", f"""<form method="post" action="/coupons">
<input type="hidden" name="csrf_token" value="{tok(req)}"><label>Code <input name="code"></label>
<label>Active <select name="active"><option value="1">Yes</option><option value="0">No</option></select></label>
<button type="submit">Save coupon</button></form>""")

    @app.post("/coupons")
    async def coupon_create(req: Request):
        f = await req.form()
        if f.get("csrf_token") != tok(req):
            return HTMLResponse("bad csrf", status_code=403)
        COUPONS[f["code"]] = f.get("active") == "1"
        return RedirectResponse("/coupons/new", status_code=303)

    @app.get("/products/{pid}/edit")
    def product_edit(req: Request, pid: int):
        p = PRODUCTS[pid]
        return render(req, "Edit", f"""<form method="post" action="/products/{pid}/edit">
<input type="hidden" name="csrf_token" value="{tok(req)}"><label>Name <input name="name" value="{p['name']}"></label>
<label>Price <input name="price" value="{p['price']}"></label><button type="submit">Save product</button></form>""")

    @app.post("/products/{pid}/edit")
    async def product_save(req: Request, pid: int):
        f = await req.form()
        if f.get("csrf_token") != tok(req):
            return HTMLResponse("bad csrf", status_code=403)
        PRODUCTS[pid].update(name=f.get("name", ""), price=float(f["price"]))  # an omitted name blanks it
        return RedirectResponse(f"/products/{pid}/edit", status_code=303)

    @app.get("/forums")
    def forums(req: Request):
        rows = "".join(f'<tr><td>f/{n}</td><td><button id="sub-{i}" data-forum="{n}">Subscribe</button></td></tr>'
                       for i, n in enumerate(("chess", "cycling", "knitting"), 1))
        return render(req, "Forums", f"<table>{rows}</table>")

    return app


@pytest.fixture(scope="module")
def site():
    return serve(make_site())


def login(base):
    sid = secrets.token_hex(8)
    SESS[sid] = secrets.token_hex(16)
    return [{"name": "sid", "value": sid, "url": base}]


async def _record(base, ui) -> list[dict]:
    pool = await BrowserPool().start()
    try:
        s = await pool.new_session(login(base))
        rec = Recorder({"crm": base}).attach(s.context)
        await ui(s)
        return await rec.build_cards(note="tag these contacts")
    finally:
        await pool.stop()


async def _retag(s, base, cid, tag):
    snap = await s.open(f"{base}/contacts/{cid}")
    snap = await s.select(re.search(r"\[(e\d+)\] select ", snap).group(1), tag)
    snap = await s.click(re.search(r'\[(e\d+)\] button "Save details"', snap).group(1))
    assert f"saved {tag}" in snap


def _by_pattern(cards):
    return {(c["method"], c["url_pattern"]): c for c in cards}


# ---------------------------------------------------------------- replay: omitted params are not sent
def test_bulk_edit_replay_has_no_collateral(site):
    """bulk_tag regression: a recorded "save details" sends phone+tag; replaying it with only the tag must not write
    the recorded contact's phone onto other contacts (it used to: omitted params defaulted to the example)."""
    async def ui(s):
        for cid in (1, 3, 5):
            await _retag(s, site, cid, "customer")

    cards = _by_pattern(asyncio.run(_record(site, ui)))
    card = cards["POST", "/api/contacts/{contact_id}"]
    ps = {p["name"]: p for p in card["params"]}
    assert ps["contact_id"]["required"] and ps["contact_id"]["source"] == "path"
    # phone varied across the 3 recorded calls, but each value was just the page's prefilled current phone
    assert not ps["phone"]["required"] and "default" not in ps["phone"]
    assert not ps["tag"]["required"] and "slot" not in ps["tag"]
    assert "slot=" not in render_card(card)
    before = {i: dict(CONTACTS[i]) for i in (7, 9, 11)}

    async def go():
        pool = await BrowserPool().start()
        try:
            s = await pool.new_session(login(site))
            out = [await replay(s.page, card, {"contact_id": i, "tag": "partner"}) for i in (7, 9, 11)]
            n = API_CALLS["n"]
            miss = await replay(s.page, card, {"tag": "partner"})
            return out, miss, API_CALLS["n"] - n
        finally:
            await pool.stop()

    out, miss, sent = asyncio.run(go())
    assert all(r["ok"] for r in out), out
    for i in (7, 9, 11):
        assert CONTACTS[i]["tag"] == "partner"
        assert CONTACTS[i]["phone"] == before[i]["phone"], "omitted phone must not be overwritten"
    assert not miss["ok"] and "missing required params: ['contact_id']" in miss["error"] and sent == 0


def test_get_replay_long_excerpt_and_extra_query_params(site):
    async def ui(s):
        await s.open(f"{site}/contacts?q=Acme")

    card = _by_pattern(asyncio.run(_record(site, ui)))["GET", "/contacts"]
    assert [p["name"] for p in card["params"]] == ["q"]

    async def go():
        pool = await BrowserPool().start()
        try:
            s = await pool.new_session(login(site))
            r1 = await replay(s.page, card, {"q": "", "page": 2})  # `page` is not a card param: passed through
            r2 = await replay(s.page, card, {})  # optional q omitted: not sent
            return r1, r2
        finally:
            await pool.stop()

    r1, r2 = asyncio.run(go())
    assert r1["ok"] and r1["url"].endswith("/contacts?q=&page=2") and "page 2" in r1["response"]
    assert 800 < len(r1["response"]) <= 3000 and "Person 31 [/contacts/31]" in r1["response"]
    assert r2["ok"] and r2["url"].endswith("/contacts") and "Globex" in r2["response"]


def test_create_form_default_and_live_form_values(site):
    async def ui(s):
        snap = await s.open(f"{site}/coupons/new")
        await s.type(re.search(r"\[(e\d+)\] text code", snap).group(1), "SPRING", submit=True)
        snap = await s.open(f"{site}/products/1/edit")
        snap = await s.type(re.search(r"\[(e\d+)\] text price", snap).group(1), "12.5")
        await s.click(re.search(r'\[(e\d+)\] button "Save product"', snap).group(1))

    cards = _by_pattern(asyncio.run(_record(site, ui)))
    coupon, product = cards["POST", "/coupons"], cards["POST", "/products/{product_id}/edit"]
    assert COUPONS == {"SPRING": True} and PRODUCTS[1] == {"name": "Widget 1", "price": 12.5}
    # entity-free create form: the form's own default for `active` is kept as the value to send when omitted
    assert {p["name"]: p.get("default") for p in coupon["params"]} == {"code": None, "active": "1"}
    # entity edit form: no defaults (the recorded product's name must never be sent for another product)
    assert all("default" not in p for p in product["params"])

    async def go():
        pool = await BrowserPool().start()
        try:
            s = await pool.new_session(login(site))
            r1 = await replay(s.page, coupon, {"code": "AUTUMN"})
            await s.open(f"{site}/products/2/edit")  # the open page is product 2's form: its live values fill gaps
            r2 = await replay(s.page, product, {"product_id": 2, "price": 99})
            await s.open(f"{site}/forums")  # not that form: the omitted name is simply not sent
            r3 = await replay(s.page, product, {"product_id": 3, "price": 7})
            return r1, r2, r3
        finally:
            await pool.stop()

    r1, r2, r3 = asyncio.run(go())
    assert r1["ok"] and COUPONS["AUTUMN"] is True
    assert r2["ok"] and PRODUCTS[2] == {"name": "Widget 2", "price": 99.0}
    assert r3["ok"] and PRODUCTS[3] == {"name": "", "price": 7.0}  # the site blanks it; nothing recorded leaked in


def test_snapshot_shows_header_ids_and_form_targets(site):
    async def go():
        pool = await BrowserPool().start()
        try:
            s = await pool.new_session(login(site))
            return await s.open(f"{site}/forums"), await s.open(f"{site}/products/1/edit")
        finally:
            await pool.stop()

    forums, edit = asyncio.run(go())
    assert "\nheader: CRM Contacts Coupons Signed in as bob\n" in forums
    assert re.search(r'\[e\d+\] button "Subscribe" #sub-2 data-forum=cycling', forums)
    assert re.search(r'\[e\d+\] button "Save product" form=POST /products/1/edit', edit)
    assert len(forums) < 1500


# ---------------------------------------------------------------- card inference without task slots (no browser)
def _entry(method, url, body="", ctype="", status=200, resp="", referer="", kind="fetch"):
    return {"site": "s", "method": method, "url": url, "kind": kind, "headers": {"content-type": ctype} if ctype else {},
            "body": body, "status": status, "location": "", "resp_type": "application/json" if resp else "",
            "resp": resp, "referer": referer, "t": 0}


def _cards(entries, pages=(), note="", **kw):
    rec = Recorder()
    rec.entries, rec.pages = list(entries), list(pages)
    return asyncio.run(rec.build_cards(note=note, **kw))


def test_slot_less_inference_paths_and_required():
    j = "application/json"
    cards = _cards([
        _entry("POST", "http://h/repos/alice/tools/issues/5/labels", json.dumps({"label_id": 3, "note": "x"}), j),
        _entry("POST", "http://h/repos/bob/tools/issues/9/labels", json.dumps({"label_id": 4, "note": "x"}), j),
        _entry("POST", "http://h/network/invitations/7/accept", "csrf_token=t", "application/x-www-form-urlencoded"),
        _entry("POST", "http://h/network/invitations/8/ignore", "csrf_token=t", "application/x-www-form-urlencoded"),
        _entry("GET", "http://h/f/chess?sort=top", kind="document"),
        _entry("POST", "http://h/api/msg", json.dumps({"to": "ann", "body": "hi"}), j),
        _entry("POST", "http://h/api/msg", json.dumps({"to": "joe", "body": "hi"}), j),
    ], note="Find the top post in f/chess")
    by = {(c["method"], c["url_pattern"]): c for c in cards}
    lab = by["POST", "/repos/{repo_slug}/tools/issues/{issue_id}/labels"]  # owner varied; the repo did not
    req = {p["name"]: p["required"] for p in lab["params"]}
    assert req == {"repo_slug": True, "issue_id": True, "label_id": True, "note": False}
    # a trailing verb with only two recorded values stays literal: accept and ignore are separate cards
    assert ("POST", "/network/invitations/{invitation_id}/accept") in by and ("POST", "/network/invitations/{invitation_id}/ignore") in by
    assert ("GET", "/f/{f_slug}") in by  # named by the note as "f/chess"
    msg = {p["name"]: p["required"] for p in by["POST", "/api/msg"]["params"]}
    assert msg == {"to": True, "body": False}  # `to` varied (not a prefilled value), `body` did not
    for c in cards:
        assert all("slot" not in p for p in c["params"])


def test_prefilled_values_do_not_make_params_required_and_slot_hints_are_opt_in():
    j = "application/json"
    pages = [f'<main><input id="ph" value="+1 555-010{i}"><select id="t"><option selected>lead</option></select></main>' for i in (1, 2)]
    entries = [_entry("POST", f"http://h/api/contacts/{i}", json.dumps({"phone": f"+1 555-010{i}", "tag": "vip"}), j) for i in (1, 2)]
    (card,) = _cards(entries, pages)
    assert {p["name"]: p["required"] for p in card["params"]} == {"contact_id": True, "phone": False, "tag": False}
    (card,) = _cards(entries, pages, slots={"tag": "vip"})  # ignored without the flag
    assert not any(p.get("slot") or p["name"] == "tag" and p["required"] for p in card["params"])
    (card,) = _cards(entries, pages, slots={"label": "vip"}, slot_hints=True)
    tag = next(p for p in card["params"] if p["name"] == "tag")
    assert tag["required"] and tag["slot"] == "label" and "slot=label" in render_card(card)


def test_graphql_operations_are_separate_cards():
    j = "application/json"
    q1 = {"operationName": "GetContact", "query": "query GetContact($id: ID!) { contact(id: $id) { name } }", "variables": {"id": 1}}
    q2 = {"operationName": "SetTag", "query": "mutation SetTag($id: ID!, $tag: String!) { setTag(id: $id, tag: $tag) { ok } }",
          "variables": {"id": 1, "tag": "vip"}}
    rpc = {"jsonrpc": "2.0", "method": "contacts.archive", "params": {"id": 4}, "id": 17}
    cards = _cards([_entry("POST", "http://h/graphql", json.dumps(q1), j), _entry("POST", "http://h/graphql", json.dumps(q2), j),
                    _entry("POST", "http://h/rpc", json.dumps(rpc), j)])
    assert len(cards) == 3 and len({c["id"] for c in cards}) == 3
    gql = {next(p["example"] for p in c["params"] if p["name"] == "operationName"): c for c in cards if c["url_pattern"] == "/graphql"}
    assert set(gql) == {"GetContact", "SetTag"}
    ps = {p["name"]: p for p in gql["SetTag"]["params"]}
    assert ps["variables"]["required"] and ps["operationName"]["default"] == "SetTag" and ps["query"]["default"].startswith("mutation")
    rp = {p["name"]: p for p in next(c for c in cards if c["url_pattern"] == "/rpc")["params"]}
    assert rp["method"]["default"] == "contacts.archive" and rp["jsonrpc"]["default"] == "2.0" and not rp["id"]["required"]


# ---------------------------------------------------------------- compaction digest
def test_compact_keeps_a_digest_of_elided_snapshots():
    snap = ("title: Contacts\nurl: http://h/contacts?q=Acme\nheader: Signed in as bob\nelements:\n"
            '[e1] link "Ann" -> /contacts/13\n[e2] button "Subscribe" #sub-3\n[e3] link "Home" -> /\ntext:\n' + "x" * 3000)
    msgs = [{"role": "user", "content": "go"}] + [{"role": "tool", "content": snap} for _ in range(3)]
    out = compact(msgs, [1, 2, 3], max_chars=5000)
    assert out[1]["content"] == digest(snap) == ("[old snapshot elided] already read, do not reopen: title: Contacts | "
                                                 "url: http://h/contacts?q=Acme | ids: /contacts/13 #sub-3")
    assert out[2]["content"] == snap and out[3]["content"] == snap
    assert digest("error: Timeout\nmore") == "[old snapshot elided] error: Timeout | more"


# ---------------------------------------------------------------- the real bulk_tag task
def test_real_bulk_tag_warm_replay_without_phone_succeeds():
    from recall_agent.eval import record_sibling
    from recall_agent.tasks import TEMPLATES, grade, make_episode
    from recall_agent.tasks.generate import make_task

    task = make_task(TEMPLATES["network.contact.bulk_tag"], 301, 0)

    async def go():
        pool = await BrowserPool(recall_backend="python").start()  # cards as a list (browser_recall: a store name)
        try:
            cards = await record_sibling(task, pool)  # the eval's warm recording, default slot-less inference
            card = next(c for c in cards if c["method"] == "POST" and c["url_pattern"] == "/api/contacts/{contact_id}")
            ep = await asyncio.to_thread(make_episode, task)
            try:
                s = await pool.new_session(ep.handle.login_cookies())
                await s.page.goto(ep.handle.base_url + "/")
                rs = [await replay(s.page, card, {"contact_id": i, "tag": task.params["tag"]}, ep.handle.base_url)
                      for i in task.params["contact_ids"]]
                return card, rs, grade(task, ep.handles, None)
            finally:
                await asyncio.to_thread(ep.close)
        finally:
            await pool.stop()

    card, rs, g = asyncio.run(go())
    assert {p["name"]: p["required"] for p in card["params"]} == {"contact_id": True, "phone": False, "tag": False}
    assert all(r["ok"] for r in rs), rs
    assert g.success and "collateral=[]" in g.detail, g.detail
