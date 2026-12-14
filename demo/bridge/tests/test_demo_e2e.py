"""End to end: RecallBench shop + headless Chromium with the unpacked extension + bridge with a scripted model.

Each task runs twice. The first run drives the page (open/type/click) while the extension records traffic; the
second run must find the recorded card and finish with recall_replay alone, changing the shop's database.
Also checks that a risky click ("Cancel Order") waits for the user and is not done when the user denies it.

Tasks are typed into the on-page overlay (ui.js) like a user would. Its shadow root is closed, so the tests read it
through the extension's own isolated world over CDP (Overlay below); the page itself cannot.
"""
from __future__ import annotations

import re
import socket
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from playwright.sync_api import sync_playwright

from recall_agent.sites.server import handles, site_data, start_sites, stop
from server import Bridge, create_app
from stub_model import ScriptedClient, ref, site_of

EXT = str(Path(__file__).resolve().parents[2] / "extension")
SEED = 0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def env():
    shop = start_sites(SEED, port_base=0)["shop"]
    client = ScriptedClient()
    bridge = Bridge(client=client, model="stub")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(bridge), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(tempfile.mkdtemp(prefix="recall_demo_"), channel="chromium",
                                                   headless=True, args=[f"--disable-extensions-except={EXT}",
                                                                        f"--load-extension={EXT}"])
        ctx.add_cookies(handles()["shop"].login_cookies())
        sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
        ext_id = sw.url.split("/")[2]
        ext = ctx.new_page()  # an extension page (the options page): storage access and bridge status
        ext.goto(f"chrome-extension://{ext_id}/options.html")
        url = f"ws://127.0.0.1:{port}/ws"
        ext.evaluate("u => chrome.storage.local.set({bridgeUrl: u})", url)
        wait_bridge(ext, True, url)
        tab = ctx.new_page()
        tab.goto(shop + "/admin")
        yield dict(shop=shop, client=client, bridge=bridge, ext=ext, tab=tab, ov=Overlay(tab), ext_id=ext_id,
                   db=handles()["shop"].db_path)
        ctx.close()
    server.should_exit = True
    stop()


def wait_bridge(ext, connected: bool, url: str | None = None, timeout: float = 10):
    """Wait until the extension's engine is (or is not) connected to the bridge (at url)."""
    end = time.time() + timeout
    while True:
        r = ext.evaluate("chrome.runtime.sendMessage({type: 'bridge_status'})") or {}
        if bool(r.get("connected")) == connected and (url is None or r.get("url") == url):
            return
        assert time.time() < end, f"bridge status stayed {r}"
        time.sleep(0.2)


class Overlay:
    """The overlay in a tab, reached through the extension's isolated world (where ui.js keeps `__recallUI`)."""

    def __init__(self, page):
        self.page = page

    def eval(self, body: str, arg=None):
        """Run `body` (a function body; `ui`, `root`, `S` and `arg` are in scope) in the content script's world."""
        cdp = self.page.context.new_cdp_session(self.page)
        try:
            ctxs = []
            cdp.on("Runtime.executionContextCreated", lambda e: ctxs.append(e["context"]))
            cdp.send("Runtime.enable")
            frame = cdp.send("Page.getFrameTree")["frameTree"]["frame"]["id"]
            cid = [c["id"] for c in ctxs if c.get("name") == "Browser Recall" and c.get("auxData", {}).get("frameId") == frame]
            assert cid, "overlay content script not running in this tab"
            import json as _json
            expr = (f"(async () => {{ const ui = globalThis.__recallUI; const root = ui && ui.root(); const S = ui && ui.state;"
                    f" const arg = {_json.dumps(arg)}; {body} }})()")
            r = cdp.send("Runtime.evaluate", {"expression": expr, "contextId": cid[-1], "awaitPromise": True, "returnByValue": True})
            assert "exceptionDetails" not in r, r["exceptionDetails"]
            return r["result"].get("value")
        finally:
            cdp.detach()

    def wait(self, cond: str, timeout: float = 30, arg=None):
        end = time.time() + timeout
        while True:
            try:
                v = self.eval(f"return ({cond});", arg)
            except Exception:  # mid-navigation: no context yet
                v = None
            if v:
                return v
            assert time.time() < end, f"timed out waiting for {cond}"
            time.sleep(0.1)

    def submit(self, text: str):
        """Summon the bar and type the task like a user: keyboard into the closed shadow root, then Enter."""
        self.page.bring_to_front()
        self.eval("ui.open(); return true;")
        self.wait("root.activeElement && root.activeElement.classList.contains('q')", 5)
        self.page.keyboard.type(text)
        self.page.keyboard.press("Enter")


def run(env, text: str, steps: list, deny: bool = False, timeout: float = 60) -> dict:
    env["client"].load(steps)
    eps, ov = env["bridge"].episodes, env["ov"]
    n = len(eps)
    ov.submit(text)
    if deny:
        ov.wait("S.m && S.m.confirm && !root.querySelector('.confirm').hidden", timeout)
        ov.wait("root.activeElement && root.querySelector('.confirm').contains(root.activeElement)", 5)
        env["tab"].keyboard.press("Enter")  # plain Enter must not allow a risky action
        time.sleep(0.4)
        assert ov.eval("return !!(S.m && S.m.confirm);"), "Enter answered the confirmation"
        env["tab"].keyboard.press("Escape")  # Esc = deny
    end = time.time() + timeout
    while len(eps) == n:
        assert time.time() < end, "episode did not finish"
        time.sleep(0.05)
    ep = eps[-1]
    assert ep["error"] is None, ep["error"]
    assert not env["client"].steps, f"script not fully used: {len(env['client'].steps)} steps left"
    return ep


def q(env, sql: str, args=()):
    c = sqlite3.connect(env["db"])
    try:
        return c.execute(sql, args).fetchall()
    finally:
        c.close()


def lookup(intent):
    return lambda last, m: ("Plan: check recall for a recorded request first.", "recall_lookup",
                            {"site": site_of(m), "intent": intent})


def done(answer):
    return lambda last, m: ("", "done", {"answer": answer})


def replay_card(pattern: str, params: dict):
    def step(last, m):
        cid = re.search(r"card (\S+): " + pattern, last)
        assert cid, f"no card for {pattern} in lookup result:\n{last}"
        return ("A recorded request matches; replaying it.", "recall_replay", {"card_id": cid.group(1), "params": params})
    return step


def check_passed(answer):
    def step(last, m):
        assert "check_passed: True" in last, last
        return ("", "done", {"answer": answer})
    return step


def browser_counts(ep):
    return sum(v for k, v in ep["by_name"].items() if k.startswith("browser_"))


def test_order_comment_click_then_replay(env):
    orders = site_data("shop", SEED)["orders"]
    a, b = orders[3]["id"], orders[7]["id"]
    c1, c2 = "Expedite shipping (demo-1)", "Address confirmed by phone (demo-2)"

    ep1 = run(env, f'Add the comment "{c1}" to order #{a}.', [
        lookup("add a comment to an order"),
        lambda last, m: ("Nothing recorded yet; doing it in the page.", "browser_open", {"url": f"/admin/orders/{a}"}),
        lambda last, m: ("", "browser_type", {"ref": ref(last, "textarea"), "text": c1}),
        lambda last, m: ("", "browser_click", {"ref": ref(last, 'button "Submit Comment"')}),
        done(f"Added the comment to order #{a}."),
    ])
    assert browser_counts(ep1) == 3 and ep1["stats"]["replays"] == 0
    assert q(env, "SELECT 1 FROM order_comments WHERE order_id=? AND body=?", (a, c1))
    card = next(c for c in ep1["cards"] if c["url_pattern"] == "/admin/api/orders/{order_id}/comments")
    assert card["method"] == "POST" and card["body_type"] == "json"
    assert {p["name"]: p["source"] for p in card["params"]} == {"order_id": "path", "comment": "json"}
    assert card["csrf"] == {"in": "header", "field": "x-csrf-token", "from": 'meta[name="csrf-token"]'}
    assert card["success"]["json"] == {"ok": True}
    stored = env["ext"].evaluate("chrome.storage.local.get(null)")
    assert card["id"] in stored["recall:" + env["shop"]]

    before = q(env, "SELECT COUNT(*) FROM order_comments WHERE order_id=?", (b,))[0][0]
    ep2 = run(env, f'Add the comment "{c2}" to order #{b}.', [
        lookup("add a comment to an order"),
        replay_card(r"POST /admin/api/orders/\{order_id\}/comments", {"order_id": b, "comment": c2}),
        check_passed(f"Added the comment to order #{b}."),
    ])
    assert ep2["by_name"].get("recall_replay") == 1 and browser_counts(ep2) == 0
    assert ep2["stats"]["replay_failures"] == 0
    assert q(env, "SELECT COUNT(*) FROM order_comments WHERE order_id=?", (b,))[0][0] == before + 1
    assert q(env, "SELECT 1 FROM order_comments WHERE order_id=? AND body=?", (b, c2))
    assert ep2["baseline"]["browser_actions"] == 3 and ep2["stats"]["tool_calls"] < ep2["baseline"]["tool_calls"]
    ov = env["ov"]  # the pill ends on one line: the outcome, marked "from memory"
    assert ov.wait("S.m.recalled && S.m.ended && root.querySelector('.pill').classList.contains('s-recalled')")
    pill = ov.eval("return {t: root.querySelector('.t1').textContent, meta: root.querySelector('.meta').textContent,"
                   " h: root.querySelector('.pill').getBoundingClientRect().height};")
    assert pill["t"] == f"Added the comment to order #{b}" and pill["meta"].startswith("from memory · ") and pill["h"] < 50
    # Clicking the pill opens the full details page for this run.
    r = ov.eval("const r = root.querySelector('.main').getBoundingClientRect(); return [r.x + 40, r.y + r.height / 2, S.run.id];")
    with env["tab"].context.expect_page() as info:
        env["tab"].mouse.click(r[0], r[1])
    details = info.value
    assert details.url.endswith(f"/run.html?id={r[2]}")
    details.wait_for_selector("h1")
    details.close()


def test_details_page(env):
    """run.html shows everything the overlay leaves out: outcome, stats, the comparison with the first time, the
    recorded request that was replayed, every step with its output, and the history of runs."""
    ext, shop = env["ext"], env["shop"]
    ids = ext.evaluate("chrome.storage.local.get('runs')")["runs"]
    assert len(ids) >= 2
    page = ext.context.new_page()
    page.goto(ext.url.replace("options.html", f"run.html?id={ids[0]}"))  # the replay run
    page.wait_for_selector(".badge.recalled")
    assert page.title().endswith(" · Browser Recall")
    assert page.inner_text(".brand") == "Browser Recall"
    assert page.inner_text("h1").startswith("Added the comment to order #")
    assert "Add the comment" in page.inner_text(".ask q")
    assert page.locator(".stat").count() >= 4
    assert "faster" in page.inner_text(".win")
    assert page.inner_text(".req") .replace("\n", " ").strip() == "POST /admin/api/orders/{order_id}/comments"
    assert {"order_id", "comment"} <= {c.split(" · ")[0] for c in page.locator(".chip").all_inner_texts()}
    titles = page.locator(".step .title").all_inner_texts()
    assert titles[0].startswith("Checked memory") and titles[1].startswith("Replayed a recorded request")
    assert page.locator(".step.recalled").count() == 1
    page.locator(".step.recalled summary").click()
    assert "check_passed: True" in page.inner_text(".step.recalled pre")
    assert page.locator("nav a").count() >= 2 and page.locator("nav a[aria-current=page]").count() == 1
    page.locator("nav a").nth(1).click()  # the first run, done by clicking in the page
    page.wait_for_function("document.querySelector('.badge') && document.querySelector('.badge').textContent === 'Done'")
    titles = page.locator(".step .title").all_inner_texts()
    assert any(t.startswith("Opened /admin/orders/") for t in titles) and 'Clicked “Submit Comment”' in titles
    assert page.locator(".req").count() == 0  # nothing was replayed
    page.close()


def test_form_post_click_then_replay(env):
    """A classic form POST (hidden csrf_token input, 303 redirect) recorded via webRequest, then replayed."""
    ep1 = run(env, "Create a new coupon with code AMBER61 that gives 15% off.", [
        lookup("create a coupon"),
        lambda last, m: ("", "browser_open", {"url": "/admin/coupons/new"}),
        lambda last, m: ("", "browser_type", {"ref": ref(last, r"text code "), "text": "AMBER61"}),
        lambda last, m: ("", "browser_type", {"ref": ref(last, r"number discount "), "text": "15"}),
        lambda last, m: ("", "browser_click", {"ref": ref(last, 'button "Save Rule"')}),
        done("Created coupon AMBER61."),
    ])
    assert q(env, "SELECT discount FROM coupons WHERE code='AMBER61'") == [(15,)]
    card = next(c for c in ep1["cards"] if c["url_pattern"] == "/admin/coupons" and c["method"] == "POST")
    assert card["body_type"] == "form" and {p["name"] for p in card["params"]} == {"code", "discount", "active"}
    assert card["csrf"] == {"in": "body", "field": "csrf_token", "from": 'input[name="csrf_token"]'}
    assert card["success"] == {"status": 303, "redirect": "/admin/coupons", "notice": "Coupon {code} created"}

    ep2 = run(env, "Create a new coupon with code RIVER77 that gives 40% off.", [
        lookup("create a coupon"),
        replay_card(r"POST /admin/coupons ", {"code": "RIVER77", "discount": 40}),
        check_passed("Created coupon RIVER77."),
    ])
    assert ep2["by_name"].get("recall_replay") == 1 and browser_counts(ep2) == 0
    assert q(env, "SELECT discount, active FROM coupons WHERE code='RIVER77'") == [(40, 1)]


def test_risky_click_needs_confirmation(env):
    """A risky click waits for the user; denied, it is not done."""
    order = next(o for o in site_data("shop", SEED)["orders"] if o["status"] in ("pending", "processing"))
    status = q(env, "SELECT status FROM orders WHERE id=?", (order["id"],))[0][0]
    seen = {}

    def after_click(last, m):
        seen["out"] = last
        return ("", "done", {"answer": "The user declined; the order was not canceled."})

    run(env, f"Cancel order #{order['id']}.", [
        lambda last, m: ("", "browser_open", {"url": f"/admin/orders/{order['id']}"}),
        lambda last, m: ("", "browser_click", {"ref": ref(last, 'button "Cancel Order"')}),
        after_click,
    ], deny=True)
    assert seen["out"].startswith("blocked")
    assert q(env, "SELECT status FROM orders WHERE id=?", (order["id"],))[0][0] == status
    assert env["ov"].eval("return S.run.events.some(e => e.kind === 'confirm_done' && e.ok === false);")


# ------------------------------------------------------------------------------------------- passive recording
def wait_obs(env, origin: str, pred, timeout: float = 10) -> list[dict]:
    """The redacted entries the background recorded for origin, once one matches pred."""
    end = time.time() + timeout
    while True:
        env["ext"].evaluate("new Promise(r => chrome.runtime.sendMessage({type: 'obs_flush'}, r))")
        entries = (env["ext"].evaluate(f"chrome.storage.local.get('obs:{origin}')").get(f"obs:{origin}") or {}).get("entries", [])
        if any(pred(e) for e in entries):
            return entries
        assert time.time() < end, f"nothing recorded for {origin}: {[(e['method'], e['url']) for e in entries]}"
        time.sleep(0.2)


def test_browsing_by_hand_then_replay(env):
    """The user updates a stock level by hand with the overlay closed; the background records it. Later the agent sets
    another product's stock with one replay of that recording, and the overlay credits the user's own time."""
    tab, shop = env["tab"], env["shop"]
    pa, pb = (p["id"] for p in site_data("shop", SEED)["products"][2:4])
    tab.goto(shop + "/admin/products")
    tab.wait_for_timeout(1200)  # the user reads the page before acting
    tab.fill(f"#stock-{pa}", "17")
    tab.locator(f"#stock-{pa} + button").click()
    wait_obs(env, shop, lambda e: e["url"].endswith(f"/admin/api/products/{pa}/stock"))
    assert q(env, "SELECT stock FROM products WHERE id=?", (pa,)) == [(17,)]

    ep = run(env, f"Set the stock of product {pb} to 42.", [
        lookup("update product stock quantity"),
        replay_card(r"POST /admin/api/products/\{product_id\}/stock", {"product_id": pb, "qty": 42}),
        check_passed(f"Stock of product {pb} is now 42."),
    ])
    assert q(env, "SELECT stock FROM products WHERE id=?", (pb,)) == [(42,)]
    assert browser_counts(ep) == 0 and ep["by_name"]["recall_replay"] == 1 and ep["n_browsing_cards"] >= 1
    assert ep["baseline"]["source"] == "browsing" and ep["baseline"]["wall_s"] >= 1
    assert env["ov"].wait("S.m.ended && S.run.events.some(e => e.kind === 'summary' && e.baseline)")
    assert "from memory" in env["ov"].wait("root.querySelector('.pill.s-recalled') && root.querySelector('.meta').textContent", 5)
    assert env["ext"].evaluate("chrome.storage.local.get('stats')")["stats"]["saved_s"] > 0


def test_replay_of_risky_recording_needs_confirmation(env):
    """A cancel the user did by hand becomes a card; replaying it on another order still stops for Allow/Deny."""
    tab, shop = env["tab"], env["shop"]
    pending = [o["id"] for o in site_data("shop", SEED)["orders"] if o["status"] in ("pending", "processing")]
    a, b = pending[1], pending[2]
    tab.goto(f"{shop}/admin/orders/{a}")
    tab.click('button:has-text("Cancel Order")')
    tab.wait_for_load_state()
    wait_obs(env, shop, lambda e: e["url"].endswith(f"/admin/orders/{a}/cancel"))
    before = q(env, "SELECT status FROM orders WHERE id=?", (b,))[0][0]
    seen = {}

    def after(last, m):
        seen["out"] = last
        return ("", "done", {"answer": "Not canceled: the user declined."})

    run(env, f"Cancel order #{b}.", [
        lookup("cancel an order"),
        replay_card(r"POST /admin/orders/\{order_id\}/cancel", {"order_id": b}),
        after,
    ], deny=True)
    assert seen["out"].startswith("blocked")
    assert q(env, "SELECT status FROM orders WHERE id=?", (b,))[0][0] == before


SECRETS = ["hunter2-PASSWORD-VALUE", "FORMTOKEN-QWERTYuiop123456", "sk-SECRETKEYabcdefghijklmnop", "COOKIE-SECRET-VALUE-123",
           "QUERYTOKEN-AbCdEfGhIjKlMnOpQrSt12", "AUTHHEADER-SECRET-value-123456", "CSRFVALUE-abc123XYZ789",
           "XAPIKEY-SECRET-abcdef123456", "BODYTOKEN-SECRET-xyz", "NESTED-SECRET-123", "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
           "LOGIN-PASSWORD-VALUE", "CHANGE-PASSWORD-VALUE", "RESPTOKEN-SECRET-abc", "RESPSESSION-SECRET", "LOGINRESP-TOKEN",
           "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJrYXkifQ.c2lnbmF0dXJl"]

_APP = """<!doctype html><html><head><title>Notes</title><meta name="csrf-token" content="CSRFVALUE-abc123XYZ789"></head>
<body><main>
<form method="post" action="/profile/save"><input name="display_name" value="Kay">
  <input type="password" name="password" value="hunter2-PASSWORD-VALUE"><button id="profile">Save profile</button></form>
<form method="post" action="/notes"><input type="hidden" name="authenticity_token" value="FORMTOKEN-QWERTYuiop123456">
  <input name="title" value="hello"><input name="api_key" value="sk-SECRETKEYabcdefghijklmnop"><button id="note">Add note</button></form>
<script>
document.cookie = "session_id=COOKIE-SECRET-VALUE-123; path=/";
(async () => {
  await fetch('/api/items?access_token=QUERYTOKEN-AbCdEfGhIjKlMnOpQrSt12&q=hello', {headers: {
    'Authorization': 'Bearer AUTHHEADER-SECRET-value-123456', 'X-CSRF-Token': 'CSRFVALUE-abc123XYZ789',
    'X-Api-Key': 'XAPIKEY-SECRET-abcdef123456'}});
  await fetch('/api/items', {method: 'POST', headers: {'content-type': 'application/json', 'X-CSRF-Token': 'CSRFVALUE-abc123XYZ789'},
    body: JSON.stringify({name: 'widget', token: 'BODYTOKEN-SECRET-xyz', nested: {client_secret: 'NESTED-SECRET-123'},
                          gh: 'ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                          note: 'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJrYXkifQ.c2lnbmF0dXJl'})});
  const x = new XMLHttpRequest(); x.open('POST', '/api/items/7/rename'); x.setRequestHeader('content-type', 'application/json');
  x.setRequestHeader('Authorization', 'Bearer AUTHHEADER-SECRET-value-123456'); x.send(JSON.stringify({name: 'gadget'}));
  await new Promise(r => x.onloadend = r);
  await fetch('/login', {method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify({user: 'kay', password: 'LOGIN-PASSWORD-VALUE'})});
  await fetch('/api/me', {method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify({user: 'kay', new_password: 'CHANGE-PASSWORD-VALUE'})});
  document.title = 'ready';
})();
</script></main></body></html>"""


@pytest.fixture(scope="module")
def secret_site():
    import json as _json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body=b"", ctype="application/json", extra=()):
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("set-cookie", "session_id=COOKIE-SECRET-VALUE-123; Path=/")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/items"):
                return self._send(200, _json.dumps({"items": [1], "token": "RESPTOKEN-SECRET-abc", "ok": True}).encode())
            self._send(200, _APP.encode(), "text/html")

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            if self.path in ("/notes", "/profile/save"):
                return self._send(303, extra=[("location", "/app")])
            body = {"/login": {"ok": True, "access_token": "LOGINRESP-TOKEN"}}.get(self.path, {"ok": True, "session": "RESPSESSION-SECRET"})
            self._send(200, _json.dumps(body).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_passive_recording_never_stores_secrets(env, secret_site):
    """Browse a page that sends cookies, auth headers, API keys, CSRF tokens, passwords and tokens in URLs, headers,
    form and JSON bodies and responses: nothing secret is stored, the useful requests are, and the cards built from
    them (as the bridge and the export do) are clean too. Also: no stored card from the shop holds its cookies."""
    import asyncio
    import json as _json
    from privacy import leaks
    from server import build_browsing_cards

    tab = env["tab"]
    tab.goto(secret_site + "/app")
    tab.wait_for_function("document.title === 'ready'")
    tab.click("#note")
    tab.wait_for_load_state()
    tab.wait_for_function("document.title === 'ready'")
    tab.click("#profile")
    tab.wait_for_load_state()
    tab.wait_for_function("document.title === 'ready'")
    entries = wait_obs(env, secret_site, lambda e: e["url"].endswith("/notes"))
    entries = wait_obs(env, secret_site, lambda e: e["url"].endswith("/api/items/7/rename"))
    storage = env["ext"].evaluate("chrome.storage.local.get(null)")
    assert leaks(storage, SECRETS) == []
    shop_cookies = [c["value"] for c in handles()["shop"].login_cookies()]
    assert leaks(storage, shop_cookies) == []
    assert "cookie" not in _json.dumps(entries).lower() and "authorization" not in _json.dumps(entries).lower()

    got = {(e["method"], urlsplit_path(e["url"])) for e in entries}
    assert {("GET", "/api/items"), ("POST", "/api/items"), ("POST", "/api/items/7/rename"), ("POST", "/notes")} <= got
    assert ("POST", "/login") not in got and ("POST", "/profile/save") not in got and ("POST", "/api/me") not in got
    post = next(e for e in entries if e["method"] == "POST" and e["url"].endswith("/api/items"))
    assert post["headers"]["x-csrf-token"] == "[csrf]" and post["csrf_src"] == {"x-csrf-token": 'meta[name="csrf-token"]'}

    from concurrent.futures import ThreadPoolExecutor  # sync Playwright holds this thread's event loop
    with ThreadPoolExecutor(1) as ex:
        cards = ex.submit(asyncio.run, build_browsing_cards(entries, secret_site)).result()
    assert leaks(cards, SECRETS) == []
    c = next(c for c in cards if c["method"] == "POST" and c["url_pattern"] == "/api/items")
    assert c["csrf"] == {"in": "header", "field": "x-csrf-token", "from": 'meta[name="csrf-token"]'}
    assert {p["name"] for p in c["params"]} >= {"name", "token", "nested"}
    form = next(c for c in cards if c["url_pattern"] == "/notes")
    assert form["csrf"]["field"] == "authenticity_token"
    assert next(p for p in form["params"] if p["name"] == "api_key")["example"] == "[redacted]"


def urlsplit_path(u: str) -> str:
    from urllib.parse import urlsplit
    return urlsplit(u).path


def test_pause_stops_recording(env, secret_site):
    panel = env["ext"]
    time.sleep(1.5)  # let the previous test's page traffic land
    panel.evaluate("""async () => { const s = (await chrome.storage.local.get('settings')).settings;
                                    await chrome.storage.local.set({settings: {...s, paused: true}}); }""")
    t_pause = time.time()
    try:
        env["tab"].goto(secret_site + "/app?paused=1")
        env["tab"].wait_for_function("document.title === 'ready'")
        time.sleep(1.5)
        assert not [e["url"] for e in wait_obs(env, secret_site, lambda e: True) if e["t"] >= t_pause]
    finally:
        panel.evaluate("""async () => { const s = (await chrome.storage.local.get('settings')).settings;
                                        await chrome.storage.local.set({settings: {...s, paused: false}}); }""")


def test_deny_list(env, secret_site):
    panel = env["ext"]
    s = panel.evaluate("chrome.storage.local.get('settings')")["settings"]
    assert s["mode"] == "deny" and not s["paused"]
    for p in ("*bank*", "*paypal*", "*health*", "accounts.google.com", "*payment*"):
        assert p in s["deny"]
    panel.evaluate("""async () => { const s = (await chrome.storage.local.get('settings')).settings;
                                    await chrome.storage.local.set({settings: {...s, deny: [...s.deny, '127.0.0.*']}}); }""")
    t_deny = time.time()
    try:
        env["tab"].goto(secret_site + "/app?denied=1")
        env["tab"].wait_for_function("document.title === 'ready'")
        time.sleep(1.5)
        assert not [e["url"] for e in wait_obs(env, secret_site, lambda e: True) if e["t"] >= t_deny]
    finally:
        panel.evaluate("""async () => { const s = (await chrome.storage.local.get('settings')).settings;
                                        await chrome.storage.local.set({settings: {...s, deny: s.deny.filter(p => p !== '127.0.0.*')}}); }""")


# ------------------------------------------------------------------------------------------- overlay
_HOSTILE = """<!doctype html><html><head><title>Hostile</title><style>
* { font-size: 40px !important; color: red !important; }
recall-agent, div, button, input:not(#page-input) { display: none !important; opacity: 0 !important; }
</style></head><body><main><h1>Hostile page</h1><input id="page-input"></main>
<script>window.keys = 0; document.addEventListener('keydown', () => window.keys++, true);
window.addEventListener('keydown', () => window.keys++);</script></body></html>"""


def test_overlay_is_isolated_from_the_page(env, secret_site):
    """Mounted in a closed shadow root in the top layer: page CSS cannot hide or restyle it, the page cannot reach into
    it, keys typed in it never reach the page's handlers, it takes no layout space, and there is one per tab."""
    tab, ov = env["tab"], env["ov"]
    tab.route(secret_site + "/hostile", lambda r: r.fulfill(body=_HOSTILE, content_type="text/html"))
    tab.goto(secret_site + "/hostile")
    width_before = tab.evaluate("document.documentElement.scrollWidth")
    tab.bring_to_front()
    ov.eval("ui.open(); return true;")
    ov.wait("root.activeElement && root.activeElement.classList.contains('q')", 5)
    tab.keyboard.type("xyz")
    assert ov.eval("return root.querySelector('.q').value;") == "xyz"
    assert tab.evaluate("window.keys") == 0, "keys typed in the overlay reached the page"
    host = tab.evaluate("""() => { const h = document.querySelector('recall-agent');
        return {shadow: h.shadowRoot, open: h.matches(':popover-open'), pe: getComputedStyle(h).pointerEvents,
                display: getComputedStyle(h).display}; }""")
    assert host == {"shadow": None, "open": True, "pe": "none", "display": "block"}
    ov.wait("getComputedStyle(root.querySelector('.bar')).opacity === '1'", 2)  # after the 180 ms entrance
    bar = ov.eval("""const b = root.querySelector('.bar'), r = b.getBoundingClientRect(), cs = getComputedStyle(b);
                     return {w: r.width, h: r.height, op: cs.opacity, fs: getComputedStyle(root.querySelector('.q')).fontSize,
                             blur: cs.backdropFilter};""")
    assert bar["w"] > 300 and bar["h"] >= 50 and bar["op"] == "1" and bar["fs"] == "17px" and "blur" in bar["blur"]
    assert tab.evaluate("document.documentElement.scrollWidth") == width_before  # no layout space taken
    # Click-through: the page under the (full-viewport, pointer-events: none) host still gets clicks.
    tab.keyboard.press("Escape")
    ov.wait("!S.bar")
    tab.click("#page-input")
    assert tab.evaluate("document.activeElement.id") == "page-input"
    # One instance per tab, even when injected again.
    env["ext"].evaluate("""async () => { const [t] = await chrome.tabs.query({url: '*://127.0.0.1/*', title: 'Hostile'});
                                         await chrome.scripting.executeScript({target: {tabId: t.id}, files: ['ui.js']}); }""")
    ov.eval("ui.open(); return true;")
    assert tab.evaluate("document.querySelectorAll('recall-agent').length") == 1
    tab.keyboard.press("Escape")


def test_offline_bridge_says_so_in_one_line(env, secret_site):
    """With the bridge down the bar says so and Enter explains how to start it; nothing is sent."""
    tab, ov, ext = env["tab"], env["ov"], env["ext"]
    tab.goto(secret_site + "/app")
    good = ext.evaluate("chrome.storage.local.get('bridgeUrl')")["bridgeUrl"]
    ext.evaluate("chrome.storage.local.set({bridgeUrl: 'ws://127.0.0.1:9/ws'})")
    try:
        wait_bridge(ext, False)
        ov.submit("do something")
        note = ov.wait("!root.querySelector('.note').hidden && root.querySelector('.note').textContent")
        assert "offline" in note and "server.py" in note
        assert ov.eval("return !root.querySelector('.off').hidden;")
        tab.keyboard.press("Escape")
    finally:
        ext.evaluate("u => chrome.storage.local.set({bridgeUrl: u})", good)
        wait_bridge(ext, True, good)


def test_run_button_and_focus_after_result_fades(env):
    tab, ov = env["tab"], env["ov"]
    tab.goto(env["shop"] + "/admin")
    tab.bring_to_front()
    ov.eval("ui.open()")
    ov.wait("S.connected && root.querySelector('.hint').disabled")
    env["client"].load([done("Ready.")])
    tab.keyboard.type("Are you ready?")
    ov.wait("!root.querySelector('.hint').disabled && getComputedStyle(root.querySelector('.bar')).opacity === '1'")
    x, y = ov.eval("const r = root.querySelector('.hint').getBoundingClientRect(); return [r.x+r.width/2, r.y+r.height/2]")
    tab.mouse.click(x, y)
    ov.wait("S.m && S.m.ended && S.m.answer === 'Ready.'")
    tab.evaluate("document.body.appendChild(document.createElement('input')).focus()")
    ov.eval("ui.open()")
    tab.keyboard.type("Second ")
    ov.wait("!S.pill", 8)
    tab.keyboard.type("task")
    assert ov.eval("return root.querySelector('.q').value === 'Second task'")
    assert ov.eval("return root.activeElement === root.querySelector('.q')")


def test_detailed_answer_formats_lists_without_interpreting_html(env):
    ext = env["ext"]
    prompt = "List the top projects."
    literal = '<img src="x" alt="literal text">'
    answer = f"Top projects\n\n1. **Vertex** · `{literal}`\n2. **Atlas** · {literal}\n3. {'x' * 180}"
    record = {"id": "list", "text": prompt, "t0": 0, "events": [{"kind": "answer", "text": answer}, {"kind": "end"}]}
    ext.evaluate("record => chrome.storage.local.set({'run:list': record})", record)
    page = ext.context.new_page()
    try:
        page.set_viewport_size({"width": 390, "height": 844})
        page.goto(ext.url.replace("options.html", "run.html?id=list"))
        assert page.inner_text("h1") == prompt
        assert page.inner_text(".answer-text") == "Top projects"
        assert page.locator(".answer-row .rank").all_inner_texts() == ["1.", "2.", "3."]
        assert page.locator(".answer-row strong").all_inner_texts() == ["Vertex", "Atlas"]
        assert page.inner_text(".response code") == literal
        assert page.inner_text(".response").count(literal) == 2
        assert page.locator(".response img").count() == 0
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()
        ext.evaluate("chrome.storage.local.remove('run:list')")
