"""Harness tests against a tiny local fake site and a scripted OpenAI-compatible stub server."""
import asyncio
import json
import re
import secrets
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from openai import AsyncOpenAI

from recall_agent.harness.agent import compact, run_episode
from recall_agent.harness.browser import BrowserPool
from recall_agent.harness.recorder import RecallStore, Recorder, render_card
from recall_agent.harness.tools import ToolEnv, run_python

# ---------------------------------------------------------------- fake site
SESSIONS: dict[str, str] = {}  # sid -> csrf token
ORDERS: dict[int, dict] = {i: {"note": "", "status": "new"} for i in range(1, 6)}


def make_site() -> FastAPI:
    app = FastAPI()

    def tok(req: Request):
        return SESSIONS.get(req.cookies.get("sid", ""))

    @app.get("/", response_class=HTMLResponse)
    def home(req: Request):
        return f'<html><head><title>Home</title><meta name="csrf-token" content="{tok(req)}"></head><body><main>' + \
            "".join(f'<a href="/orders/{i}">Order {i}</a> ' for i in ORDERS) + "</main></body></html>"

    @app.get("/orders/{oid}", response_class=HTMLResponse)
    def order(oid: int, req: Request):
        o = ORDERS[oid]
        return f"""<html><head><title>Order {oid}</title><meta name="csrf-token" content="{tok(req)}"></head><body><main>
<h1>Order {oid}</h1><p>status: {o['status']}</p><p>note: {o['note']}</p>
<form method="post" action="/orders/{oid}/note"><input type="hidden" name="csrf_token" value="{tok(req)}">
<label for="n">Note</label><input id="n" name="note"><button type="submit">Save note</button></form>
<button id="ship" onclick="fetch('/api/orders/{oid}/status', {{method: 'POST', headers: {{'Content-Type': 'application/json',
 'X-CSRF-Token': document.querySelector('meta[name=csrf-token]').content}}, body: JSON.stringify({{status: 'shipped'}})}})
 .then(r => r.json()).then(j => document.getElementById('msg').textContent = 'saved ' + j.status)">Mark shipped</button>
<p id="msg"></p></main></body></html>"""

    @app.post("/orders/{oid}/note")
    def note(oid: int, req: Request, note: str = Form(...), csrf_token: str = Form(...)):
        if not tok(req) or csrf_token != tok(req):
            return HTMLResponse("<main>bad csrf</main>", status_code=403)
        ORDERS[oid]["note"] = note
        return RedirectResponse(f"/orders/{oid}", status_code=303)

    @app.post("/api/orders/{oid}/status")
    async def status(oid: int, req: Request):
        if not tok(req) or req.headers.get("x-csrf-token") != tok(req):
            return JSONResponse({"ok": False, "error": "bad csrf"}, status_code=403)
        ORDERS[oid]["status"] = (await req.json())["status"]
        return {"ok": True, "status": ORDERS[oid]["status"]}

    return app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(app: FastAPI) -> str:
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}"


@pytest.fixture(scope="module")
def site():
    return serve(make_site())


def login(base: str) -> list[dict]:
    sid = secrets.token_hex(8)
    SESSIONS[sid] = secrets.token_hex(16)
    return [{"name": "sid", "value": sid, "url": base}]


async def record_cards(base: str) -> list[dict]:
    """Drive the UI like a human on order 1, return the cards the recorder builds."""
    pool = await BrowserPool().start()
    try:
        s = await pool.new_session(login(base))
        rec = Recorder({"shop": base}).attach(s.context)
        snap = await s.open(base + "/orders/1")
        ref = re.search(r"\[(e\d+)\] text note", snap).group(1)
        snap = await s.type(ref, "hello", submit=True)
        assert "note: hello" in snap
        snap = await s.click(re.search(r'\[(e\d+)\] button "Mark shipped"', snap).group(1))
        assert "saved shipped" in snap
        return await rec.build_cards(slots={"order_id": 1, "note": "hello"}, note="add a note to order 1 and ship it")
    finally:
        await pool.stop()


# ---------------------------------------------------------------- tests
def test_recorder_cards(site):
    cards = {c["url_pattern"]: c for c in asyncio.run(record_cards(site))}
    form = cards["/orders/{order_id}/note"]
    assert form["method"] == "POST" and form["body_type"] == "form" and form["site"] == "shop"
    assert {p["name"]: p["source"] for p in form["params"]} == {"order_id": "path", "note": "form"}
    assert form["csrf"] == {"in": "body", "field": "csrf_token", "from": 'input[name="csrf_token"]'}
    assert form["success"] == {"status": 303, "redirect": "/orders/{order_id}"}
    api = cards["/api/orders/{order_id}/status"]
    assert api["body_type"] == "json" and api["params"][1] == {"name": "status", "source": "json", "type": "str",
                                                               "example": "shipped", "required": False}
    assert api["csrf"] == {"in": "header", "field": "x-csrf-token", "from": 'meta[name="csrf-token"]'}
    assert api["success"]["json"] == {"ok": True}
    for c in cards.values():
        assert len(render_card(c)) <= 1200
    store = RecallStore()
    store.add(list(cards.values()))
    assert store.lookup("shop", "mark order 3 as shipped")[0]["id"] == api["id"]
    assert store.lookup("shop", "write a note on order 4")[0]["id"] == form["id"]
    assert store.lookup("forum", "anything") == []


def test_replay_new_params_with_csrf_refresh(site):
    from recall_agent.harness.replay import replay

    async def go():
        cards = {c["url_pattern"]: c for c in await record_cards(site)}
        pool = await BrowserPool().start()
        try:  # fresh session => different CSRF token than the one recorded; page starts blank
            s = await pool.new_session(login(site))
            r1 = await replay(s.page, cards["/orders/{order_id}/note"], {"order_id": 3, "note": "rush"})
            r2 = await replay(s.page, cards["/api/orders/{order_id}/status"], {"order_id": 4, "status": "cancelled"})
            r3 = await replay(s.page, cards["/orders/{order_id}/note"], {"note": "x"})
            return r1, r2, r3
        finally:
            await pool.stop()

    r1, r2, r3 = asyncio.run(go())
    assert r1["ok"] and r1["csrf_refreshed"] and r1["status"] == 200 and "note: rush" in r1["response"]
    assert r2["ok"] and r2["status"] == 200 and '"cancelled"' in r2["response"]
    assert ORDERS[3]["note"] == "rush" and ORDERS[4]["status"] == "cancelled"
    assert not r3["ok"] and "missing required" in r3["error"]


def test_python_tool_and_compaction():
    out = asyncio.run(run_python("print(6*7)"))
    assert out == "42"
    assert "network disabled" in asyncio.run(run_python("import urllib.request; urllib.request.urlopen('http://example.com')"))
    assert "timed out" in asyncio.run(run_python("import time; time.sleep(5)", timeout=0.5))
    msgs = [{"role": "user", "content": "x"}] + [{"role": "tool", "content": "title: t\nurl: u\n" + "y" * 1000} for _ in range(4)]
    c = compact(msgs, [1, 2, 3, 4], max_chars=2000)
    assert [m["content"].startswith("[old snapshot elided]") for m in c] == [False, True, True, False, False]


# ---------------------------------------------------------------- stub model server
def make_stub_llm() -> FastAPI:
    app = FastAPI()

    def call(name, args):
        return {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        msgs = body["messages"]
        assert body["tools"] and body["temperature"] == 0.0 and body["seed"] == 7
        step = sum(m["role"] == "assistant" for m in msgs)
        last = msgs[-1].get("content") or ""
        if step == 0:
            tc = [call("recall_lookup", {"site": "shop", "intent": "mark order shipped"})]
        elif step == 1:
            cid = re.search(r"card (\S+): POST /api/orders", last).group(1)
            tc = [call("recall_replay", {"card_id": cid, "params": {"order_id": 5, "status": "shipped"}})]
        elif step == 2:
            assert "check_passed: True" in last
            tc = [call("browser_open", {"url": "/orders/5"})]
        elif step == 3:
            assert "status: shipped" in last
            tc = [call("python", {"code": "print(2+3)"})]
        else:
            tc = [call("done", {"answer": last.strip()})]
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls",
                             "message": {"role": "assistant", "content": None, "tool_calls": tc}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}

    return app


def test_agent_loop_end_to_end(site):
    llm = serve(make_stub_llm())

    async def go():
        store = RecallStore()
        store.add(await record_cards(site))
        pool = await BrowserPool().start()
        try:
            s = await pool.new_session(login(site))
            await s.page.goto(site + "/orders/5")
            env = ToolEnv(s, store)
            client = AsyncOpenAI(base_url=llm + "/v1", api_key="x")
            return await run_episode(client, "stub", env, "Mark order 5 as shipped.", seed=7)
        finally:
            await pool.stop()

    r = asyncio.run(go())
    assert r["error"] is None and r["finished"] and r["answer"] == "5"
    assert r["tool_calls_by_name"] == {"recall_lookup": 1, "recall_replay": 1, "browser_open": 1, "python": 1, "done": 1}
    assert (r["n_tool_calls"], r["n_browser_actions"], r["n_replays"], r["n_replay_failures"]) == (5, 1, 1, 0)
    assert (r["n_turns"], r["prompt_tokens"], r["completion_tokens"]) == (5, 500, 50)
    assert ORDERS[5]["status"] == "shipped"
    assert [m["role"] for m in r["trajectory"]][:4] == ["system", "user", "assistant", "tool"]
