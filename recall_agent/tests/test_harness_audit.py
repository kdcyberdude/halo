"""Regressions for the dev4 audit (ops/audit/failures-dev4.md, speed-par.md, behaviour.md): flash messages reach the
agent (snapshots and replays, rejected replays fail), vote state is visible, long selects, row/field structure in
page text and replay excerpts, compaction never digests unseen snapshots, reasoning is logged and sent back, select
params are validated before replay, and the system prompt allows a first turn with reads."""
import asyncio
import dataclasses
import json
import re
import sqlite3

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from openai import AsyncOpenAI

from recall_agent.harness import agent, config
from recall_agent.harness.agent import SYSTEM_PROMPT, compact, run_episode
from recall_agent.harness.browser import BrowserPool, render_diff
from recall_agent.harness.recorder import RecallStore, Recorder, render_card
from recall_agent.harness.replay import notice, replay
from recall_agent.harness.tools import ToolEnv
from recall_agent.sites.server import site_data, start_site
from test_harness import serve

SEED = 1


@pytest.fixture(scope="module")
def sites():
    hs = {s: start_site(s, SEED, version=2) for s in ("shop", "forge", "forum", "network", "mail")}
    yield hs
    for h in hs.values():
        h.stop()


def _run(coro_fn):
    async def go():
        pool = await BrowserPool().start()
        try:
            return await coro_fn(pool)
        finally:
            await pool.stop()
    return asyncio.run(go())


def _ref(snap: str, pattern: str) -> str:
    return re.search(r"\[(e\d+)\] " + pattern, snap).group(1)


def _db(h, sql, args=()):
    c = sqlite3.connect(h.db_path)
    try:
        return c.execute(sql, args).fetchall()
    finally:
        c.commit()
        c.close()


# ---------------------------------------------------------------- 1. flash messages
def test_every_site_layout_shows_flash_in_snapshot(sites):
    async def go(pool):
        out = {}
        for name, h in sites.items():
            ck = h.login_cookies()
            s = await pool.new_session(ck)
            _db(h, "UPDATE sessions SET flash=? WHERE sid=?", ("err:Boom on " + name, ck[0]["value"]))
            first = await s.open(h.base_url + "/")
            second = await s.open(h.base_url + "/")  # the flash is shown once
            out[name] = first, second
            await s.close()
        return out

    for name, (first, second) in _run(go).items():
        assert f"\nnotice: error: Boom on {name}\n" in first, (name, first[:400])
        assert "notice:" not in second, name


def test_click_flash_and_diff_snapshot_show_notice(sites, monkeypatch):
    h = sites["shop"]

    async def go(pool):
        s = await pool.new_session(h.login_cookies())
        page = await s.open(h.base_url + "/admin/products")
        full = await s.click(_ref(page, r'button "Update Qty"'))
        monkeypatch.setattr(config, "CFG", dataclasses.replace(config.CFG, diff_snapshots=True))
        diff = await s.click(_ref(page, r'button "Update Qty"'))
        return page, full, diff

    page, full, diff = _run(go)
    assert "notice:" not in page
    assert re.search(r"\nnotice: \S", full), full[:300]
    assert "same page as before" in diff and "\nnotice: " in diff


def test_rejected_form_replay_fails_and_shows_error(sites):
    """wa293: an invite replay without access_level was rejected by the site but reported check_passed: True."""
    h = sites["forge"]
    members = {m["user_id"] for m in site_data("forge", SEED, 2)["members"] if m["project_id"] == 1}
    free = [u["username"] for u in site_data("forge", SEED, 2)["users"] if u["id"] not in members][:3]

    async def go(pool):
        s = await pool.new_session(h.login_cookies())
        rec = Recorder({"forge": h.base_url}).attach(s.context)
        snap = await s.open(h.base_url + "/projects/1/members")
        await s.select(_ref(snap, "select access_level"), "Developer")
        await s.type(_ref(snap, "text username"), free[0], submit=True)
        (card,) = [c for c in await rec.build_cards(note="invite") if c["method"] == "POST"]
        s2 = await pool.new_session(h.login_cookies())
        await s2.open(h.base_url + "/")  # not the members form, so nothing fills the omitted field (as in wa293)
        bad = await replay(s2.page, card, {"project_id": 1, "username": free[1]})  # no access_level
        good = await replay(s2.page, card, {"project_id": 1, "username": free[2], "access_level": "Developer"})
        return card, bad, good

    card, bad, good = _run(go)
    assert card["success"] == {"status": 303, "redirect": "/projects/{project_id}/members",
                               "notice": "{username} was added as {access_level}"}  # the recorded message, as slots
    assert next(p for p in card["params"] if p["name"] == "access_level")["options"][:2] == ["Guest", "Reporter"]
    assert not bad["ok"] and bad["response"].startswith("notice: error: Unknown user or role"), bad
    assert good["ok"] and good["response"].startswith(f"notice: {free[2]} was added as Developer"), good
    added = {u for (u,) in _db(h, "SELECT u.username FROM members m JOIN users u ON u.id=m.user_id WHERE m.project_id=1")}
    assert free[0] in added and free[2] in added and free[1] not in added


# ---------------------------------------------------------------- 2. vote state
def test_vote_buttons_show_pressed_state_and_toggle(sites):
    h = sites["forum"]
    voted = next(v["post_id"] for v in site_data("forum", SEED, 2)["votes"] if v["user_id"] == 1 and v["value"] == 1)

    async def go(pool):
        s = await pool.new_session(h.login_cookies())
        before = await s.open(f"{h.base_url}/posts/{voted}")
        off = await s.click(_ref(before, r'button "▲ Upvote"'))
        on = await s.click(_ref(before, r'button "▲ Upvote"'))
        return before, off, on

    before, off, on = _run(go)
    assert re.search(r'button "▲ Upvote" pressed #upvote', before) and re.search(r'button "▼ Downvote" not-pressed', before)
    assert re.search(r'button "▲ Upvote" not-pressed', off) and "notice: Vote removed" in off  # the site's toggle, now visible
    assert re.search(r'button "▲ Upvote" pressed', on) and "notice: Vote recorded" in on


# ---------------------------------------------------------------- 3. long selects
def test_select_lists_up_to_60_options_and_counts_the_rest(sites):
    opts = "".join(f'<option value="{i}"{" selected" if i == 65 else ""}>opt {i}</option>' for i in range(70))

    async def go(pool):
        s = await pool.new_session(sites["forum"].login_cookies())
        submit = await s.open(sites["forum"].base_url + "/submit")
        await s.page.set_content(f"<main><label>Pick <select name=x>{opts}</select></label></main>")
        return submit, await s.snapshot()

    submit, big = _run(go)
    forums = [f["name"] for f in site_data("forum", SEED, 2)["forums"]]
    line = next(l for l in submit.splitlines() if "select forum_id" in l)
    assert len(forums) == 12 and all(f in line for f in forums) and "more options" not in line
    line = next(l for l in big.splitlines() if "select x" in l)
    assert "opt 59=59" in line and "opt 60=60" not in line and "*opt 65=65" in line
    assert line.endswith("| … (9 more options not shown)]")
    assert "opt 3" not in big.split("\ntext:\n")[1]  # option lists are not dumped into the page text


# ---------------------------------------------------------------- 4. structure of page text and replay excerpts
def test_field_values_and_rows_survive_in_snapshots_and_replays(sites):
    shop, forge = sites["shop"], sites["forge"]
    prods = sorted(site_data("shop", SEED, 2)["products"], key=lambda p: p["id"])[:3]
    get = lambda h, site, path: {"id": "g", "site": site, "method": "GET", "url_pattern": path, "origin": h.base_url,
                                 "body_type": "", "params": [], "csrf": None, "effect": "", "success": {"status": 200}}

    async def go(pool):
        s = await pool.new_session(shop.login_cookies())
        snap = await s.open(shop.base_url + "/admin/products")
        r = await replay(s.page, get(shop, "shop", "/admin/products"), {})
        s2 = await pool.new_session(forge.login_cookies())
        u = await replay(s2.page, get(forge, "forge", "/users"), {"q": "a"})
        return snap, r, u

    snap, r, u = _run(go)
    for p in prods:
        row = f"{p['id']} | {p['sku']} | {p['name']}"
        for text in (snap.split("\ntext:\n")[1], r["response"]):
            line = next(l for l in text.splitlines() if l.startswith(row))
            assert f"[{p['stock']}] Update Qty" in line, line
    users = [l for l in u["response"].splitlines() if re.search(r"\[/users/\d+\]", l)]
    assert len(users) >= 3 and all(len(re.findall(r"\[/users/\d+\]", l)) == 1 for l in users), u["response"][:500]
    assert "csrf" not in r["response"].lower()


# ---------------------------------------------------------------- 5. compaction
def test_compaction_never_digests_snapshots_of_the_latest_turn(monkeypatch):
    snap = lambda i: f"title: p{i}\nurl: http://h/p/{i}\nelements:\n[e1] link \"x\" -> /p/{i}\ntext:\n" + "y" * 1000
    call = lambda i: {"id": f"c{i}", "type": "function", "function": {"name": "browser_open", "arguments": "{}"}}
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [call(0), call(1)]},
            {"role": "tool", "tool_call_id": "c0", "content": snap(0)}, {"role": "tool", "tool_call_id": "c1", "content": snap(1)},
            {"role": "assistant", "content": "", "tool_calls": [call(i) for i in range(2, 8)]},
            *[{"role": "tool", "tool_call_id": f"c{i}", "content": snap(i)} for i in range(2, 8)]]
    idx = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
    out = compact(msgs, idx, max_chars=2000)
    assert [m["content"].startswith("[old snapshot elided]") for m in out[3:5]] == [True, True]
    assert all(m["content"] == snap(i) for i, m in zip(range(2, 8), out[6:]))  # all 6 fresh pages stay whole
    monkeypatch.setattr(config, "CFG", dataclasses.replace(config.CFG, keep_snapshots=0, max_context_chars=10))
    assert all(m["content"].startswith("title:") for m in compact(msgs, idx)[6:])  # config knobs still apply to old turns
    assert compact(msgs, idx)[3]["content"].startswith("[old snapshot elided]")
    monkeypatch.setattr(config, "CFG", dataclasses.replace(config.CFG, digest_text_chars=40))
    d = agent.digest("title: t\nurl: u\nelements:\n\ntext:\nrow one\nrow two")
    assert d.endswith("| text: row one / row two") and "\n" not in d  # a digest stays one line
    from recall_agent.datagen import compact_like_harness  # datagen's contract: same compaction at the end of a trajectory
    assert compact_like_harness(msgs) == compact(msgs, idx)


# ---------------------------------------------------------------- 6. reasoning
SEEN: list[list[dict]] = []


def make_reasoning_llm() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        SEEN.append(body["messages"])
        step = sum(m["role"] == "assistant" for m in body["messages"])
        name, args = ("python", {"code": "print(1)"}) if step == 0 else ("done", {"answer": "ok"})
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "reasoning": f"thinking step {step}",
                    "tool_calls": [{"id": f"c{step}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    return app


def test_reasoning_is_logged_counted_and_sent_back():
    llm = serve(make_reasoning_llm())

    async def go():
        client = AsyncOpenAI(base_url=llm + "/v1", api_key="x")
        return await run_episode(client, "stub", ToolEnv(None, RecallStore()), "task")

    r = asyncio.run(go())
    asst = [m for m in r["trajectory"] if m["role"] == "assistant"]
    assert [m["reasoning_content"] for m in asst] == ["thinking step 0", "thinking step 1"]
    assert all("reasoning" not in m for m in asst) and r["reasoning_chars"] == 2 * len("thinking step 0")
    prev = next(m for m in SEEN[-1] if m["role"] == "assistant")  # the 2nd request carries turn 1's reasoning
    assert prev["reasoning"] == prev["reasoning_content"] == "thinking step 0"


# ---------------------------------------------------------------- 7. select values on cards (tracking trap)
def test_tracking_card_lists_carriers_and_rejects_others_before_sending(sites):
    h = sites["shop"]
    oid = site_data("shop", SEED, 2)["orders"][0]["id"]
    n0 = len(_db(h, "SELECT 1 FROM shipments"))

    async def go(pool):
        s = await pool.new_session(h.login_cookies())
        rec = Recorder({"shop": h.base_url}).attach(s.context)
        snap = await s.open(f"{h.base_url}/admin/orders/{oid}")
        await s.select(_ref(snap, "select carrier"), "DHL")
        await s.type(_ref(snap, "text tracking"), "TRK-1", submit=True)
        card = next(c for c in await rec.build_cards(note="add tracking") if c["url_pattern"].endswith("/shipments"))
        s2 = await pool.new_session(h.login_cookies())
        bad = await replay(s2.page, card, {"order_id": oid, "carrier": "Federal Express", "tracking": "TRK-2"})
        good = await replay(s2.page, card, {"order_id": oid, "carrier": "fedex", "tracking": "TRK-3"})
        loose = {**card, "params": [{k: v for k, v in p.items() if k != "options"} for p in card["params"]]}
        rejected = await replay(s2.page, loose, {"order_id": oid, "carrier": "Federal Express", "tracking": "TRK-4"})
        return card, bad, good, rejected

    card, bad, good, rejected = _run(go)
    carrier = next(p for p in card["params"] if p["name"] == "carrier")
    assert carrier["options"] == ["UPS", "DHL", "FedEx", "USPS"] and "one of UPS|DHL|FedEx|USPS" in render_card(card)
    assert not bad["ok"] and "not an allowed value" in bad["error"] and "FedEx" in bad["error"]
    assert good["ok"], good
    assert not rejected["ok"] and "notice: error:" in rejected["response"]  # the site's own rejection is caught too
    rows = _db(h, "SELECT carrier, tracking FROM shipments")
    assert len(rows) == n0 + 2 and ("FedEx", "TRK-3") in rows and ("DHL", "TRK-1") in rows


# a site that redirects back without saving and without any message: caught by the recorded success notice
SAVED: dict[str, str] = {}
FLASH: dict[str, str] = {}


def make_silent_site() -> FastAPI:
    app = FastAPI()

    @app.get("/thing", response_class=HTMLResponse)
    def page(req: Request):
        msg = FLASH.pop(req.cookies.get("sid", ""), "")
        return (f'<html><body><div class="toast" role="status">{msg}</div><main><form method="post" action="/thing">'
                f'<select name="size"><option>S</option><option>M</option></select><input name="label">'
                f'<button type="submit">Save</button></form><p>saved: {SAVED}</p></main></body></html>')

    @app.post("/thing")
    async def save(req: Request):
        f = await req.form()
        if f.get("label") != "bad":  # "bad" is silently ignored
            SAVED[f["label"]] = f["size"]
            FLASH[req.cookies.get("sid", "")] = "Saved"
        return RedirectResponse("/thing", status_code=303)

    return app


def test_form_that_redirects_without_saving_fails_the_check():
    base = serve(make_silent_site())

    async def go(pool):
        s = await pool.new_session([{"name": "sid", "value": "a", "url": base}])
        rec = Recorder({"x": base}).attach(s.context)
        snap = await s.open(base + "/thing")
        await s.type(_ref(snap, "text label"), "one", submit=True)
        (card,) = await rec.build_cards()
        return card, await replay(s.page, card, {"label": "two", "size": "M"}), await replay(s.page, card, {"label": "bad"})

    card, good, bad = _run(go)
    assert card["success"]["notice"] == "Saved" and good["ok"] and good["response"].startswith("notice: Saved")
    assert not bad["ok"] and SAVED == {"one": "S", "two": "M"}
    assert notice('<div role="alert">x</div><main></main>') == ("x", True)


# ---------------------------------------------------------------- 8. prompt
def test_prompt_allows_reads_in_the_first_turn_and_asks_for_batched_reads():
    assert "First call recall_lookup" not in SYSTEM_PROMPT
    assert "In your first turn call recall_lookup(site, intent), together with any reads" in SYSTEM_PROMPT
    assert "instead of typing into a search box" in SYSTEM_PROMPT and "par" not in SYSTEM_PROMPT.lower().split()
    assert agent.to_wire([{"role": "assistant", "content": ""}]) == [{"role": "assistant", "content": ""}]


def test_render_diff_notice_only_change():
    prev = {"title": "t", "url": "u", "header": "", "elements": ["[e1] button \"A\""], "text": "same"}
    d = render_diff(prev, {**prev, "notice": "Saved"})
    assert "notice: Saved" in d and "(nothing visible changed)" not in d
