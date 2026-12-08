"""browser-recall as the recall layer: the daemon's cards and the MCP-served recall_lookup / recall_replay against the
Python recorder path (recorder.py + replay.py), through the same ToolEnv. Needs node and an installed browser-recall
checkout (recall_client.BROWSER_RECALL); skipped otherwise. The parity test over oracle runs is marked slow."""
import asyncio
import inspect
import json
import re
import statistics
import time
from urllib.parse import unquote, urlsplit
from unittest.mock import AsyncMock

import pytest

from test_harness import ORDERS, login, make_site, serve
from recall_agent.harness import browser, replay as replay_mod
from recall_agent.harness.browser import BrowserPool
from recall_agent.harness.recall_client import BROWSER_RECALL, RecallMCP, page_js
from recall_agent.harness.recorder import RecallStore, Recorder, render_card
from recall_agent.harness.replay import _pattern_re, ack_pattern, replay, signal_ok
from recall_agent.harness.tools import TOOLS, ToolEnv

needs_daemon = pytest.mark.skipif(not (BROWSER_RECALL / "node_modules").is_dir(),
                                  reason=f"browser-recall not installed at {BROWSER_RECALL}")


# ---------------------------------------------------------------- success check (no browser)
def test_ack_pattern_fixed_words_in_order():
    assert not signal_ok("Product saved", ["Product was not saved"])
    assert not signal_ok("Product {name} saved", ["Product was not saved"], {"name": "Lamp"})
    assert signal_ok("Product {name} saved", ["Product  lamp saved"], {"name": "Lamp"})  # case and spacing ignored
    assert signal_ok("{username} was added as {access_level}", ["bob was added as Developer"],
                     {"username": "bob", "access_level": "developer"})
    assert not signal_ok("{username} was added as {access_level}", ["bob was added as Guest"],
                         {"username": "bob", "access_level": "developer"})
    assert signal_ok("Order #{order_id} was canceled", ["Order #1646 was canceled"], {"order_id": 1646})
    assert signal_ok("Conversation “30% off” moved to Trash", ["Conversation “Hello” moved to Trash"])
    assert not signal_ok("Conversation “30% off” moved to Trash", ["Conversation could not be moved to Trash"])
    assert signal_ok("Subscribed to f/gardening", ["Subscribed to f/cooking"])  # entity token, not a fixed word
    assert signal_ok("You are now connected with Ann Lee", ["You are now connected with Mary Ann Smith"])
    assert ack_pattern("Saved") == "Saved"
    # the text after a label is the request's object (unless it holds a slot); the label itself stays fixed
    assert signal_ok("Verified: Add a recovery phone number", ["Verified: Confirm your new email address"])
    assert not signal_ok("Verified: Add a recovery phone number", ["Not verified: wrong code"])
    assert not signal_ok("Verified: Add a recovery phone number", ["Verified:"])
    assert not signal_ok("Coupon created: {code}", ["Coupon created: OTHER"], {"code": "SAVE10"})


class _FakePage:
    """Enough of a Playwright page for replay(): fetch returns `resp`; the render frame fails or returns `view`."""

    def __init__(self, origin, resp, view=None):
        self.url, self.resp, self.view = origin + "/", resp, view

    async def evaluate(self, js, arg):
        if js == replay_mod._FETCH_JS:
            return self.resp
        if js == replay_mod._RENDER_JS:
            if self.view is None:
                raise RuntimeError("render failed")
            return self.view
        return None


def test_replay_unverified_when_render_fails():
    o = "http://127.0.0.1:1"
    card = {"id": "c1", "site": "shop", "origin": o, "method": "POST", "url_pattern": "/p", "body_type": "form",
            "params": [], "csrf": None, "page": "/", "effect": "save",
            "success": {"status": 303, "redirect": None, "notice": "Product saved"}}
    html = ('<html><body><div class="flash hidden-by-css" role="status">Product saved</div><main>x</main></body></html>')
    resp = {"status": 200, "redirected": True, "url": o + "/p", "ctype": "text/html", "text": html, "len": len(html)}
    r = asyncio.run(replay(_FakePage(o, resp), card, {}))
    assert r["ok"] is None and r["status"] == 200  # a CSS-hidden banner cannot be told from the source: unverified
    r = asyncio.run(replay(_FakePage(o, resp, {"notices": [{"text": "Product was not saved", "err": False}], "text": "x"}), card, {}))
    assert r["ok"] is False
    r = asyncio.run(replay(_FakePage(o, resp, {"notices": [{"text": "Product saved", "err": False}], "text": "x"}), card, {}))
    assert r["ok"] is True


def test_page_js_one_source():
    js = page_js()
    assert browser.PAGE_JS == js["PAGE_JS"] and js["PAGE_JS"] in browser._SNAPSHOT_JS
    assert replay_mod._RENDER_JS == js["RENDER_JS"] and js["PAGE_JS"] in js["RENDER_JS"]


def test_live_recall_bind_requires_matching_daemon():
    async def go():
        client = RecallMCP("http://127.0.0.1:1/mcp")
        client.rpc = AsyncMock(return_value={"ok": True, "live": True})
        with pytest.raises(RuntimeError, match="did not enable live recording"):
            await client.bind(target_id="test", write_store="test", live=True)
        client.rpc.return_value["live_version"] = "episode-v1"
        assert (await client.bind(target_id="test", write_store="test", live=True))["live"]
        assert (await client.bind(target_id="test"))["ok"]

    asyncio.run(go())


# ---------------------------------------------------------------- daemon on a local fake site
@pytest.fixture(scope="module")
def site():
    return serve(make_site())


def _norm(s: str) -> str:
    return re.sub(r"\b\d\d:\d\d:\d\d\b", "HH:MM:SS", re.sub(r"127\.0\.0\.1:\d+", "HOST", s))


@needs_daemon
def test_daemon_cards_and_tools_match_python_path(site):
    note = "add a note to order 1 and ship it"

    async def go():
        pool = await BrowserPool(recall_backend="browser_recall").start()
        try:
            s = await pool.new_session(login(site))
            m = await pool.recall_session(s, sites={"shop": site}, stores=["rec"], write_store="rec")
            rec = Recorder({"shop": site}).attach(s.context)
            snap = await s.open(site + "/orders/1")
            snap = await s.type(re.search(r"\[(e\d+)\] text note", snap).group(1), "hello", submit=True)
            snap = await s.click(re.search(r'\[(e\d+)\] button "Mark shipped"', snap).group(1))
            assert "saved shipped" in snap
            r = await m.record(note=note)
            py_cards = await rec.build_cards(note=note)
            mcp_cards = await m.cards()
            tools = await m.tools()
            await m.close()
            await s.close()

            store = RecallStore()
            store.add(py_cards)
            calls = [("recall_lookup", {"site": "shop", "intent": "mark order 3 as shipped"}),
                     ("recall_lookup", {"site": "forum", "intent": "anything"}),
                     ("recall_lookup", {"intent": "x"})]
            for c in py_cards:
                if "note" in c["url_pattern"]:
                    calls += [("recall_replay", {"card_id": c["id"], "params": {"order_id": 3, "note": "rush"}}),
                              ("recall_replay", {"card_id": c["id"], "params": {"note": "x"}}),
                              ("recall_replay", {"card_id": c["id"], "params": json.dumps({"order_id": 2, "note": "s"})}),
                              ("recall_replay", {"card_id": c["id"], "params": {"order_id": 2, "bogus": 1}}),
                              ("recall_replay", {"card_id": c["id"], "params": "{bad json"})]
                else:
                    calls += [("recall_replay", {"card_id": c["id"], "params": {"order_id": 4, "status": "cancelled"}})]
            calls += [("recall_replay", {"card_id": "nope", "params": {}}),
                      ("recall_replay", {"card_id": "nope", "params": "{bad json"}),
                      ("recall_replay", {"params": {}})]
            outs = {}
            for backend in ("browser_recall", "python"):
                s2 = await pool.new_session(login(site))  # fresh login: another CSRF token than the recorded one
                await s2.page.goto(site + "/")
                recall = (await pool.recall_session(s2, sites={"shop": site}, stores=["rec"], write_store="rec2")
                          if backend == "browser_recall" else store)
                env = ToolEnv(s2, recall, {"shop": site})
                outs[backend] = ([await env.call(n, a) for n, a in calls], env.n_replays, env.n_replay_failures)
                await s2.close()
            return r, py_cards, mcp_cards, tools, outs
        finally:
            await pool.stop()

    r, py_cards, mcp_cards, tools, outs = asyncio.run(go())
    assert r["cards"] == [c["id"] for c in py_cards] and len(py_cards) == 2
    assert [x["card"] for x in mcp_cards] == py_cards
    assert [x["text"] for x in mcp_cards] == [render_card(c) for c in py_cards]
    want = {t["function"]["name"]: t["function"] for t in TOOLS if t["function"]["name"].startswith("recall_")}
    assert {t["name"]: {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}
            for t in tools} == want
    (mcp, *mcp_n), (py, *py_n) = outs["browser_recall"], outs["python"]
    assert mcp == py, [(a, b) for a, b in zip(mcp, py) if a != b]
    assert mcp_n == py_n == [9, 4]
    assert ORDERS[3]["note"] == "rush" and ORDERS[4]["status"] == "cancelled"
    assert any("check_passed: True" in o for o in mcp)


# ---------------------------------------------------------------- slow: parity over oracle runs
PARITY_SPLIT, PARITY_SEED = "test", 901  # all v2 test templates, one instance each


async def _maybe(x):
    return await x if inspect.isawaitable(x) else x


def _value_map(task) -> dict[str, str]:
    """sibling value -> task value for every slot both instances have (lists elementwise)."""
    out = {}
    for k, sv in task.sibling_params.items():
        tv = task.params.get(k)
        if k.startswith("_") or tv is None:
            continue
        if isinstance(sv, list) and isinstance(tv, list):
            for a, b in zip(sv, tv):
                if not isinstance(a, (list, dict)):
                    out.setdefault(str(a), str(b))
        elif not isinstance(sv, dict):
            out.setdefault(str(sv), str(tv))
    return out


def _calls(entries, cards, vmap) -> list[dict]:
    """The recorded write requests as recall_replay arguments (sibling values swapped for the task's by vmap)."""
    out = []
    for e in entries:
        if e["method"] in ("GET", "HEAD"):
            continue
        x, path = Recorder._parse(e), urlsplit(e["url"]).path
        cands = [c for c in cards if c["method"] == e["method"] and re.match(_pattern_re(c["url_pattern"]), path)
                 and {p["name"] for p in c["params"] if p["source"] != "path"} == {k for k, _ in x["query"]} | {
                     k for k in x["body"] if not (c.get("csrf") and k == c["csrf"]["field"])}]
        if not cands:
            continue
        c, params = cands[0], {}
        for s, ps in zip([unquote(s) for s in path.split("/")], c["url_pattern"].split("/")):
            if ps.startswith("{"):
                params[ps[1:-1]] = s
        params.update(dict(x["query"]))
        params.update({k: v for k, v in x["body"].items() if k in {p["name"] for p in c["params"]}})
        out.append({"card_id": c["id"], "params": {k: vmap.get(str(v), v) if not isinstance(v, (dict, list)) else v
                                                   for k, v in params.items()}})
    return out


async def _oracle(pool, task, store=None):
    """Oracle-run `task` on a fresh instance; with `store`, the daemon records it too. -> (python cards, daemon
    cards, entries, seconds per oracle step)."""
    from recall_agent.tasks import make_episode, oracle
    from recall_agent.tasks.oracle import steps_for

    ep = await asyncio.to_thread(make_episode, task)
    try:
        sites = {k: v.base_url for k, v in ep.handles.items()}
        s = await pool.new_session(ep.handle.login_cookies())
        rec = Recorder(sites).attach(s.context)
        m = await pool.recall_session(s, sites=sites, stores=[store], write_store=store) if store else None
        t0 = time.perf_counter()
        await _maybe(oracle.run(task, s.page, base_url=ep.handle.base_url))
        dt = (time.perf_counter() - t0) / max(1, len(steps_for(task)))
        py_cards = await rec.build_cards(note=task.intent)
        mcp_cards = None
        if m:
            await m.record(note=task.intent)
            mcp_cards = await m.cards()
            await m.close()
        entries = list(rec.entries)
        await s.close()
        return py_cards, mcp_cards, entries, dt
    finally:
        await asyncio.to_thread(ep.close)


async def _replays(pool, task, calls, recall_for) -> tuple[list[str], tuple, bool]:
    """recall_lookup (the task intent) + the calls through ToolEnv on a fresh instance of `task`; graded after."""
    from recall_agent.tasks import grade, make_episode

    ep = await asyncio.to_thread(make_episode, task)
    try:
        sites = {k: v.base_url for k, v in ep.handles.items()}
        s = await pool.new_session(ep.handle.login_cookies())
        await s.page.goto(ep.start_url)
        recall = await recall_for(s, sites)
        env = ToolEnv(s, recall, sites)
        outs = [await env.call("recall_lookup", {"site": task.site, "intent": task.intent})]
        outs += [await env.call("recall_replay", c) for c in calls]
        g = await _maybe(grade(task, ep.handles, None))
        if not isinstance(recall, RecallStore):
            await recall.close()
        await s.close()
        return outs, (env.n_replays, env.n_replay_failures), bool(g.success)
    finally:
        await asyncio.to_thread(ep.close)


@needs_daemon
@pytest.mark.slow
def test_parity_mcp_vs_python_on_oracle_runs():
    """Every v2 test template: the sibling's and the task's own oracle runs recorded by both recorders give the same
    cards; their write requests replayed through ToolEnv (sibling's with the task's values, and the task's own) give
    the same outputs, counters and grades on fresh instances; plus oracle time per step with and without the daemon."""
    from recall_agent.tasks import generate, sibling

    async def go():
        base = await BrowserPool(recall_backend="python").start()  # no remote debugging, no daemon: baseline time
        pool = await BrowserPool(recall_backend="browser_recall").start()
        rows = []
        try:
            for i, task in enumerate(generate(PARITY_SPLIT, PARITY_SEED, 1, version=2)):
                *_, t_base = await _oracle(base, sibling(task))
                row = {"template": task.template_id, "t_base": t_base, "cards": [], "outs": []}
                for j, (t, vmap) in enumerate([(sibling(task), _value_map(task)), (task, {})]):
                    py_cards, mcp_cards, entries, dt = await _oracle(pool, t, f"p{i}.{j}")
                    row.setdefault("t_daemon", dt)
                    row["cards"].append((py_cards, mcp_cards))
                    calls = _calls(entries, py_cards, vmap)
                    store = RecallStore()
                    store.add(py_cards)

                    async def py_recall(s, sites, store=store):
                        return store

                    async def mcp_recall(s, sites, name=f"p{i}.{j}"):
                        return await pool.recall_session(s, sites=sites, stores=[name], write_store=name + ".r")

                    row["outs"].append((await _replays(base, task, calls, py_recall),
                                        await _replays(pool, task, calls, mcp_recall)))
                rows.append(row)
        finally:
            await pool.stop()
            await base.stop()
        return rows

    rows = asyncio.run(go())
    n_cards = same_json = same_text = n_out = same_out = 0
    diffs, card_diffs = [], []
    for r in rows:
        for py_cards, mcp_cards in r["cards"]:
            assert [c["id"] for c in py_cards] == [x["card"]["id"] for x in mcp_cards], r["template"]
            n_cards += len(py_cards)
            same_json += sum(a == x["card"] for a, x in zip(py_cards, mcp_cards))
            same_text += sum(render_card(a) == x["text"] for a, x in zip(py_cards, mcp_cards))
            card_diffs += [(r["template"], a["id"], {k: (a.get(k), x["card"].get(k)) for k in set(a) | set(x["card"])
                                                     if a.get(k) != x["card"].get(k)})
                           for a, x in zip(py_cards, mcp_cards) if a != x["card"]]
        for (py_out, py_n, py_ok), (mcp_out, mcp_n, mcp_ok) in r["outs"]:
            assert py_n == mcp_n and py_ok == mcp_ok, r["template"]
            n_out += len(py_out)
            same_out += sum(_norm(a) == _norm(b) for a, b in zip(py_out, mcp_out))
            diffs += [(r["template"], a[:300], b[:300]) for a, b in zip(py_out, mcp_out) if _norm(a) != _norm(b)]
    t_base = sum(r["t_base"] for r in rows) / len(rows)
    t_daemon = sum(r["t_daemon"] for r in rows) / len(rows)
    summary = {"templates": len(rows), "cards": n_cards, "same_json": same_json, "same_text": same_text,
               "tool_outputs": n_out, "same_outputs": same_out,
               "check_passed_true": sum(o.count("check_passed: True") for r in rows for (p, _, _), _m in r["outs"] for o in p),
               "oracle_ms_per_step_base": round(1000 * t_base, 1), "oracle_ms_per_step_daemon": round(1000 * t_daemon, 1),
               "oracle_ms_per_step_median_ratio": round(statistics.median(r["t_daemon"] / r["t_base"] for r in rows), 3)}
    print("\nPARITY", json.dumps(summary))
    assert same_json == same_text == n_cards > 0, json.dumps(card_diffs, default=str)[:3000]
    assert same_out == n_out, diffs[:5]


# ---------------------------------------------------------------- slow: eval warm/cold through both backends
def _lookup_llm():
    """A scripted model: recall_lookup(site, task intent), then done."""
    from fastapi import FastAPI, Request

    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        msgs = body["messages"]
        task = next(m["content"] for m in msgs if m["role"] == "user")
        site = re.search(r"^Site: (\w+)", task).group(1)
        intent = re.search(r"^Task: (.*)$", task, re.M).group(1)
        step = sum(m["role"] == "assistant" for m in msgs)
        name, args = ("recall_lookup", {"site": site, "intent": intent}) if step == 0 else ("done", {"answer": "x"})
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "tool_calls": [
                        {"id": f"c{step}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    return app


@needs_daemon
@pytest.mark.slow
def test_eval_warm_and_cold_same_under_both_backends(tmp_path, monkeypatch):
    """eval.run (warm: library + sibling recorded by the oracle; cold) gives the same preloaded card counts and the
    same recall_lookup outputs whether the Python recorder or the browser-recall daemon is the recall layer."""
    import dataclasses

    from recall_agent import eval as ev
    from recall_agent.harness import config as harness_config

    llm = serve(_lookup_llm())
    rows = {}
    for backend in ("python", "browser_recall"):
        monkeypatch.setattr(harness_config, "CFG", dataclasses.replace(harness_config.CFG, recall_backend=backend))
        ev._LIBRARY.clear()
        out = tmp_path / backend
        ev.main(["--base-url", llm + "/v1", "--model", "stub", "--split", "test", "--seed", "4999", "--version", "2",
                 "--n-per-template", "1", "--limit", "2", "--condition", "both", "--concurrency", "2", "--out", str(out)])
        rows[backend] = sorted((json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()),
                               key=lambda r: (r["task_id"], r["condition"]))
    for a, b in zip(rows["python"], rows["browser_recall"]):
        assert (a["task_id"], a["condition"]) == (b["task_id"], b["condition"]) and not a["error"] and not b["error"]
        assert a["harness"]["recall_backend"] == "python" and b["harness"]["recall_backend"] == "browser_recall"
        assert a["n_cards_preloaded"] == b["n_cards_preloaded"] and (a["condition"] == "cold") == (a["n_cards_preloaded"] == 0)
        # examples are the values of whichever recorded request came first; with parallel requests (an oracle that
        # subscribes to five forums at once) that order varies run to run in either recorder, so they are not compared
        first_tool = [re.sub(r"e\.g\. [^;)\n]*", "e.g. X", _norm(next(m["content"] for m in r["trajectory"]
                                                                       if m.get("role") == "tool"))) for r in (a, b)]
        assert first_tool[0] == first_tool[1] and ("card " in first_tool[0]) == (a["condition"] == "warm")


def test_daemon_crash_is_reported_with_exit_code_and_kept_log(tmp_path, monkeypatch):
    """A daemon that dies at startup (e.g. better-sqlite3 built for another Node segfaults) fails fast with its exit
    code and the log it points to still on disk, under $PI_NODE rather than whatever `node` is first on PATH."""
    import shutil
    from recall_agent.harness import recall_client
    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    fake = tmp_path / "br"
    (fake / "daemon").mkdir(parents=True)
    (fake / "node_modules").mkdir()
    (fake / "daemon" / "index.js").write_text("console.log('loading addon'); process.kill(process.pid, 'SIGSEGV');")
    monkeypatch.setattr(recall_client, "BROWSER_RECALL", fake)
    monkeypatch.setenv("PI_NODE", node)
    monkeypatch.setenv("PATH", "/nonexistent")  # must not matter: the daemon runs under $PI_NODE
    d = recall_client.Daemon(cdp_port=9, workdir=str(tmp_path / "w"))
    (tmp_path / "w").mkdir()
    t = time.time()
    with pytest.raises(RuntimeError, match=r"(?s)exited with code -11.*npm rebuild.*loading addon") as e:
        d.start(timeout=20)
    assert time.time() - t < 10 and node in str(e.value)
    assert "loading addon" in (tmp_path / "w" / "daemon.log").read_text()
