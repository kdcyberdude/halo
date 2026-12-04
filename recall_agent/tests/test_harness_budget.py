"""Regressions for the second Codex re-review (ops/codex/review-fixes.result.md, "Additional findings"):
1. every request fits the serving window (token budget: reasoning, tool args, fresh batches, old replay outputs);
2. snapshots never cut silently (parts with explicit notices, raised caps);
3. replays read only what the page visibly shows, mask passwords, and need the recorded success message;
4. replays hide response-only internal ids; pressed vote buttons look pressed."""
import asyncio
import dataclasses
import json
import re

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from openai import AsyncOpenAI

from recall_agent.harness import agent, config
from recall_agent.harness.agent import compact, request_budget, request_tokens, run_episode
from recall_agent.harness.browser import BrowserPool, render_snapshot
from recall_agent.harness.recorder import Recorder
from recall_agent.harness.replay import _json_text, replay, signal_ok
from recall_agent.harness.tools import TOOLS
from recall_agent.sites.server import site_data, start_site
from test_harness import serve


def _run(coro_fn):
    async def go():
        pool = await BrowserPool().start()
        try:
            return await coro_fn(pool)
        finally:
            await pool.stop()
    return asyncio.run(go())


def _rendered(msgs: list[dict]) -> int | None:
    """Exact Inkling chat-template token count (None if transformers or the tokenizer is unavailable)."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(agent.TOKENIZER, local_files_only=True)
    except Exception:
        return None
    w = [{**m, "tool_calls": [{**tc, "function": {**tc["function"], "arguments": json.loads(tc["function"]["arguments"])
                                                  if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]}}
                              for tc in m["tool_calls"]]} if m.get("tool_calls") else m for m in msgs]
    ids = tok.apply_chat_template(w, tools=TOOLS, tokenize=True)
    return len(ids["input_ids"] if hasattr(ids, "keys") else ids)


def _call(cid, name="browser_snapshot", args=None):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args if args is not None else {}}}


def codex_case() -> list[dict]:
    """Codex's probe: nine turns with long reasoning and snapshots, 59,399 rendered tokens."""
    ev = [{"role": "user", "content": "task"}]
    for i in range(9):
        ev += [{"role": "assistant", "content": "", "reasoning_content": "zebra 10 moves away. " * 800, "tool_calls": [_call(f"c{i}")]},
               {"role": "tool", "tool_call_id": f"c{i}", "content": "title: p\nurl: /\ntext:\n" + "one row with relevant data.\n" * 120}]
    return ev


# ---------------------------------------------------------------- 1. context budget
def test_codex_59k_case_now_fits_and_drops_old_reasoning_first():
    ev = codex_case()
    real_before = _rendered(ev)
    assert real_before is None or real_before > 59399  # 59,399 then; the part param of browser_snapshot adds a few
    assert request_tokens(ev) >= (real_before or 0)  # the estimate never under-counts
    out = compact(ev, list(range(2, len(ev), 2)))
    budget = request_budget()
    assert budget == 32768 - 4096 - config.CFG.budget_margin
    assert request_tokens(out) <= budget
    real_after = _rendered(out)
    assert real_after is None or real_after <= budget, real_after
    keep = [bool(m.get("reasoning_content")) for m in out if m["role"] == "assistant"]
    assert keep[-2:] == [True, True] and not keep[0]  # oldest reasoning goes first, the newest K=2 stay
    assert all(m["content"] == ev[i]["content"] for i, m in enumerate(out) if m["role"] == "tool")  # that was enough
    assert ev[1]["reasoning_content"]  # the logged trajectory is not modified


def test_keep_reasoning_turns_is_configurable(monkeypatch):
    monkeypatch.setattr(config, "CFG", dataclasses.replace(config.CFG, keep_reasoning_turns=0))
    out = compact(codex_case(), list(range(2, 19, 2)), budget=10000)
    assert request_tokens(out) <= 10000
    assert not any(m.get("reasoning_content") for m in out[:-2])


def test_old_snapshots_and_replay_outputs_are_digested_after_reasoning():
    snap = lambda i: f"title: p{i}\nurl: http://h/p/{i}\nelements:\n[e1] link \"x\" -> /p/{i}\ntext:\n" + "row of data 1234\n" * 400
    rep = "status: 200  check_passed: True  final_url: http://h/l  csrf_refreshed: False\nresponse: " + "line [/items/9]\n" * 400
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(6):
        name = "recall_replay" if i % 2 else "browser_open"
        msgs += [{"role": "assistant", "content": "", "tool_calls": [_call(f"c{i}", name, '{"url": "/p"}')]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": rep if i % 2 else snap(i)}]
    idx = [i for i, m in enumerate(msgs) if m["role"] == "tool" and not i % 4 == 1]
    budget = request_tokens(msgs) - 4000
    out = compact(msgs, idx, max_chars=10**9, budget=budget)
    assert request_tokens(out) <= budget
    assert out[3]["content"].startswith("[old snapshot elided]")  # the oldest page went first
    assert out[5]["content"].startswith("[older replay output shortened, already read")
    assert out[-1]["content"] == msgs[-1]["content"]  # the fresh result stays whole


def test_a_fresh_batch_larger_than_the_budget_is_cut_with_a_notice():
    page = lambda i: (f"title: p{i}\nurl: /p/{i}\nelements:\n" + "".join(f'[e{j}] link "item {j}" -> /x/{j}\n' for j in range(150))
                      + "text:\n" + "row of data 123 abc\n" * 200)
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [_call(f"b{i}", "browser_open", {"url": f"/p/{i}"}) for i in range(12)]
             + [_call("small", "python", {"code": "print(1)"})]}]
    msgs += [{"role": "tool", "tool_call_id": f"b{i}", "content": page(i)} for i in range(12)]
    msgs += [{"role": "tool", "tool_call_id": "small", "content": "1"}]
    before = _rendered(msgs)
    out = compact(msgs, list(range(3, 15)))
    assert request_tokens(out) <= request_budget() and (before is None or before > 40000)
    after = _rendered(out)
    assert after is None or after <= request_budget()
    for m in out[3:15]:
        assert m["content"].startswith("title: p") and "[cut to fit the context window: this result is ~" in m["content"]
        assert "one page per turn" in m["content"] and "browser_snapshot with part=N" in m["content"]
    assert out[15]["content"] == "1"  # a result under its share is not touched


def test_tool_arguments_count_and_the_char_fallback_over_counts(monkeypatch):
    code = "x = 1\n" * 4000
    msgs = [{"role": "user", "content": "t"}, {"role": "assistant", "content": "", "tool_calls": [_call("p", "python", json.dumps({"code": code}))]},
            {"role": "tool", "tool_call_id": "p", "content": "ok"}]
    assert request_tokens(msgs) - request_tokens(msgs[:1] + [{"role": "assistant", "content": ""}] + msgs[2:]) > 4000
    real = _rendered(codex_case())
    monkeypatch.setattr(agent, "_tokenizer", lambda: None)
    monkeypatch.setattr(agent, "_tok_cache", {})
    agent.tools_tokens.cache_clear()
    try:
        assert request_tokens(codex_case()) >= (real or 0)
    finally:
        agent.tools_tokens.cache_clear()


class _Env:  # run_episode's view of ToolEnv, without a browser
    def __init__(self):
        self.done, self.answer, self.n_replays, self.n_replay_failures = False, None, 0, 0

    async def call(self, name, args):
        if name == "done":
            self.done = True
            return "episode finished"
        return "title: big\nurl: /big\nelements:\n\ntext:\n" + "a long row of page text 42\n" * 600


SEEN: list[int] = []


def test_every_request_of_an_episode_fits_the_window():
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        SEEN.append(request_tokens(body["messages"]))
        step = sum(m["role"] == "assistant" for m in body["messages"])
        name = "done" if step >= 12 else "browser_snapshot"
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "reasoning": f"step {step}: " + "weighing the options again. " * 900,
                    "tool_calls": [{"id": f"c{step}", "type": "function", "function": {"name": name, "arguments": "{}"}}]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    llm = serve(app)

    async def go():
        client = AsyncOpenAI(base_url=llm + "/v1", api_key="x")
        return await run_episode(client, "stub", _Env(), "task", max_tokens=2000, max_turns=20)

    r = asyncio.run(go())
    budget = request_budget(2000)
    assert r["finished"] and len(SEEN) == 13 and max(SEEN) <= budget and 0 < r["max_request_tokens"] <= budget
    assert request_tokens(r["trajectory"]) > 2 * budget  # without the budget the last request would be far over


# ---------------------------------------------------------------- 2. snapshots never cut silently
def test_snapshot_parts_say_what_is_omitted_and_how_to_see_it(monkeypatch):
    monkeypatch.setattr(config, "CFG", dataclasses.replace(config.CFG, max_elements=150, max_text=4000))
    s = {"title": "t", "url": "u", "header": "", "elements": [f'[e{i}] link "x{i}" -> /x/{i}' for i in range(1, 201)],
         "text": "\n".join(f"row {i} " + "word " * 20 for i in range(400))}
    p1, p2, p3 = (render_snapshot(s, k) for k in (1, 2, 3))
    assert "(page part 1 of 12)" in p1 and "[e150]" in p1 and "[e151]" not in p1
    assert "(elements 1-150 of 200 listed; call browser_snapshot with part=2 for the next ones)" in p1
    assert re.search(r"\(page text part 1 of 12: \d+ more chars not shown; call browser_snapshot with part=2 to read on\)", p1)
    assert "[e151]" in p2 and "[e200]" in p2 and "(elements 151-200 of 200 listed)" in p2
    assert "(all 200 elements were listed in earlier parts)" in p3
    assert "part 13 does not exist: this page has 12 parts" in render_snapshot(s, 13)
    small = {**s, "elements": s["elements"][:3], "text": "short"}
    assert render_snapshot(small) == "title: t\nurl: u\nelements:\n" + "\n".join(small["elements"]) + "\ntext:\nshort"
    assert config.HarnessConfig().max_elements >= 93  # the /network page (93 elements) fits one part


def test_live_long_page_parts_and_password_masking():
    app = FastAPI()
    links = "".join(f'<a href="/item/{i}">item {i}</a> ' for i in range(170))

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (f'<html><body><main><form><input type="password" name="pw" value="hunter2-secret">'
                f'<input name="user" value="bob"></form>{links}</main></body></html>')

    base = serve(app)

    async def go(pool):
        s = await pool.new_session()
        p1 = await s.open(base + "/")
        await s.page.fill('input[name=pw]', "typed-secret")
        return p1, await s.snapshot(part=2)

    p1, p2 = _run(go)
    assert "hunter2" not in p1 and 'password pw "" value="••••"' in p1 and "[••••]" in p1 and "[bob]" in p1
    assert "(elements 1-150 of 172 listed; call browser_snapshot with part=2" in p1
    assert 'link "item 169" -> /item/169' in p2 and "typed-secret" not in p2


# ---------------------------------------------------------------- 3. replays see what a user sees
STATE = {"mode": "ok", "saved": []}


def make_flash_site() -> FastAPI:
    app = FastAPI()
    pages = {
        "ok": '<div class="flash" role="status">Saved</div>',
        "hidden_attr": '<div class="flash" role="status" hidden>Saved</div>',
        "hidden_css": '<style>.gone{display:none}</style><div class="flash gone" role="status">Saved</div>',
        "welcome": '<div role="status">Welcome</div><div role="status">Rejected</div>',
        "none": "",
    }

    @app.get("/form", response_class=HTMLResponse)
    def form(req: Request):
        flash = pages[STATE["mode"]] if req.cookies.get("flash") else ""
        return (f'<html><head><title>F</title></head><body><header>{flash}</header><main><form method="post" action="/form">'
                '<input name="label"><button type="submit">Save</button></form>'
                '<p>Visible row</p><p hidden>SECRET-hidden-attr</p><p style="display:none">SECRET-inline</p>'
                '<template><p>SECRET-template</p></template><script>var s = "SECRET-script";</script>'
                '<style>.sr{visibility:hidden}</style><p class="sr">SECRET-visibility</p>'
                '<label>PIN <input type="password" name="pin" value="SECRET-pin"></label></main></body></html>')

    @app.post("/form")
    async def save(req: Request):
        STATE["saved"].append((await req.form()).get("label"))
        r = RedirectResponse("/form", status_code=303)
        r.set_cookie("flash", "1")
        return r

    @app.get("/api/x")
    def api():
        return JSONResponse({"ok": True, "message": "Invitation sent", "id": 4471, "request_id": 9})

    return app


def test_replay_reads_visible_text_only_and_needs_the_recorded_message():
    base = serve(make_flash_site())

    async def go(pool):
        s = await pool.new_session([{"name": "sid", "value": "a", "url": base}])
        rec = Recorder({"x": base}).attach(s.context)
        snap = await s.open(base + "/form")
        ref = re.search(r"\[(e\d+)\] text label", snap).group(1)
        STATE["mode"] = "ok"
        await s.type(ref, "first", submit=True)
        (card,) = [c for c in await rec.build_cards() if c["method"] == "POST"]
        out = {}
        for mode in ("ok", "hidden_attr", "hidden_css", "welcome", "none"):
            STATE["mode"] = mode
            out[mode] = await replay(s.page, card, {"label": mode})
        get_card = {**card, "id": "x-get", "method": "GET", "url_pattern": "/form", "body_type": "", "params": [],
                    "csrf": None, "success": {"status": 200}}
        STATE["mode"] = "ok"
        out["get"] = await replay(s.page, get_card, {})
        return card, out

    card, out = _run(go)
    assert card["success"]["notice"] == "Saved"
    assert out["ok"]["ok"] and out["ok"]["response"].startswith("notice: Saved\n")
    for mode in ("hidden_attr", "hidden_css", "welcome", "none"):  # the write was not confirmed by the page
        assert not out[mode]["ok"], (mode, out[mode])
    assert "Saved" not in out["hidden_attr"]["response"] and "Saved" not in out["hidden_css"]["response"]
    g = out["get"]["response"]
    assert "Visible row" in g and "PIN [••••]" in g and "SECRET" not in g, g


def test_signal_words_ignore_names_numbers_and_slots():
    assert signal_ok("Contact {name} created", ["Contact Bob Lee created"])
    assert signal_ok("You are now connected with Ann Lee", ["You are now connected with Bo Chen"])
    assert signal_ok("Added {qty} x Blue Mug to your cart", ["Added 3 x Red Lamp to your cart"])
    assert signal_ok("Return #{return} {status}", ["Return #7 rejected"])
    assert not signal_ok("Saved", ["Welcome"]) and not signal_ok("Profile updated", ["Welcome", "Rejected"])
    assert not signal_ok("Saved", []) and signal_ok("ok", ["anything"])  # "ok": cards recorded before message text


# ---------------------------------------------------------------- 4. no info beyond the visible UI
def test_replay_hides_response_only_ids_unless_a_card_takes_them():
    body = '{"ok":true,"message":"Invitation sent to Ann","id":4471,"request_id":9,"vote":1}'
    assert json.loads(_json_text(body, set())) == {"ok": True, "message": "Invitation sent to Ann", "vote": 1}
    assert json.loads(_json_text(body, {"request_id"}))["request_id"] == 9
    assert _json_text('{"ok":true}', set()) == '{"ok":true}'


def test_live_invitation_replay_does_not_show_the_request_id():
    h = start_site("network", 1, version=2)
    try:
        me = 1
        to = next(u["id"] for u in site_data("network", 1, 2)["users"] if u["id"] != me)
        card = {"id": "network-inv", "site": "network", "method": "POST", "url_pattern": "/api/invitations",
                "origin": h.base_url, "body_type": "json", "page": "/people",
                "params": [{"name": "recipient_id", "source": "json", "type": "int", "example": to, "required": True}],
                "csrf": {"in": "header", "field": "X-CSRF-Token", "from": 'meta[name="csrf-token"]'},
                "effect": "xhr", "success": {"status": 200, "json": {"ok": True}}}

        async def go(pool):
            s = await pool.new_session(h.login_cookies())
            await s.open(h.base_url + "/people")
            outs = []
            for uid in [u["id"] for u in site_data("network", 1, 2)["users"] if u["id"] != me][:6]:
                outs.append(await replay(s.page, card, {"recipient_id": uid}))
            return outs

        outs = _run(go)
        sent = [r for r in outs if r["ok"]]
        assert sent, outs
        for r in sent:
            assert "Invitation sent to" in r["response"] and '"id"' not in r["response"], r
    finally:
        h.stop()


def test_pressed_vote_button_looks_pressed():
    h = start_site("forum", 1, version=2)
    try:
        voted = next(v["post_id"] for v in site_data("forum", 1, 2)["votes"] if v["user_id"] == 1 and v["value"] == 1)

        async def go(pool):
            s = await pool.new_session(h.login_cookies())
            await s.open(f"{h.base_url}/posts/{voted}")
            st = "id => { const s = getComputedStyle(document.getElementById(id)); return [s.backgroundColor, s.fontWeight]; }"
            return await s.page.evaluate(st, "upvote"), await s.page.evaluate(st, "downvote"), \
                await s.page.get_attribute("#upvote", "aria-pressed")

        up, down, pressed = _run(go)
        assert pressed == "true" and up != down  # pressed state is visible, not only in aria-pressed
    finally:
        h.stop()
