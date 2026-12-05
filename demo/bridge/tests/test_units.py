"""Fast checks without a browser: the extension's copy of the harness JS is current, the confirm gate catches risky
replays however they are named, and cards never carry secret examples."""
from __future__ import annotations

import asyncio

import pytest

import gen_recall_js
from privacy import leaks, redact_card
from recall_agent.harness.recorder import RecallStore
from server import DemoEnv, replay_risk


def test_extension_js_matches_harness():
    assert gen_recall_js.OUT.read_text(encoding="utf-8") == gen_recall_js.render(), \
        "extension/recall_js.js is stale: run `uv run python gen_recall_js.py`"


def card(method="POST", pattern="/x", params=(), effect="fetch from page /x", cid="c1", origin="https://ex.com"):
    return {"id": cid, "site": "ex.com", "origin": origin, "method": method, "url_pattern": pattern, "body_type": "json",
            "params": [{"name": n, "source": "json", "type": "str", "example": e, "required": False} for n, e in params],
            "csrf": None, "effect": effect, "success": {"status": 200}, "page": "/x"}


@pytest.mark.parametrize("c, params", [
    (card(pattern="/admin/orders/{order_id}/cancel"), {}),
    (card(pattern="/api/cart/checkout"), {}),
    (card(pattern="/api/items/{item_id}/deleteItem"), {}),
    (card(method="DELETE", pattern="/api/items/{item_id}"), {}),
    (card(pattern="/graphql", params=[("operationName", "RemoveStar"), ("variables", {})]), {}),
    (card(pattern="/graphql", params=[("query", "mutation { deleteRepository(id: 1) { ok } }")]), {}),
    (card(pattern="/api/rpc", params=[("method", "payments.transfer")]), {}),
    (card(pattern="/api/batch", params=[("action", "archive")]), {"action": "refund"}),
    (card(pattern="/inbox/{thread_id}/reply", params=[("body", "hi")]), {}),
    (card(pattern="/api/conversations/{id}", params=[("text", "hi")], effect="fetch from page /messages"), {}),
    (card(method="GET", pattern="/list/unsubscribe", params=[("id", "1")]), {}),
])
def test_risky_replays_are_caught(c, params):
    assert replay_risk(c, params)


@pytest.mark.parametrize("c", [
    card(pattern="/admin/api/orders/{order_id}/comments", params=[("comment", "ok")]),
    card(pattern="/{owner}/{repo}/star"),
    card(pattern="/api/labels", params=[("name", "bug")]),
    card(method="GET", pattern="/search", params=[("q", "cancel my subscription")]),
    card(method="GET", pattern="/mail/messages", params=[("q", "invoice")]),
])
def test_ordinary_replays_pass(c):
    assert replay_risk(c, {}) is None


class FakeConn:
    def __init__(self, allow: bool):
        self.allow, self.events, self.asked = allow, [], []

    async def emit(self, kind, **kw):
        self.events.append(kind)

    async def confirm(self, text, reason):
        self.asked.append(text)
        return self.allow

    async def call(self, op, args=None, timeout=45):
        return ""


class FakeSession:
    page = type("P", (), {"url": "https://ex.com/x"})()

    def describe(self, ref):
        return ""


def _env(allow: bool, *cards):
    store = RecallStore()
    store.add(list(cards))
    conn = FakeConn(allow)
    env = DemoEnv(conn, FakeSession(), store, "ex.com", "https://ex.com")
    replayed = []

    async def fake_super_call(name, args):  # what ToolEnv.call would do: record that a replay was sent
        replayed.append(args)
        return "status: 200  check_passed: True  final_url: x  csrf_refreshed: False\nresponse: ok"
    return env, conn, replayed, fake_super_call


def test_denied_replay_is_never_sent(monkeypatch):
    env, conn, replayed, fake = _env(False, card(pattern="/orders/{order_id}/cancel"))
    monkeypatch.setattr("server.ToolEnv.call", lambda self, n, a: fake(n, a))
    out = asyncio.run(env.call("recall_replay", {"card_id": "c1", "params": {"order_id": 5}}))
    assert out.startswith("blocked") and conn.asked and not replayed


def test_allowed_replay_is_sent(monkeypatch):
    env, conn, replayed, fake = _env(True, card(pattern="/orders/{order_id}/cancel"))
    monkeypatch.setattr("server.ToolEnv.call", lambda self, n, a: fake(n, a))
    out = asyncio.run(env.call("recall_replay", {"card_id": "c1", "params": {"order_id": 5}}))
    assert "check_passed: True" in out and conn.asked and replayed


def test_card_from_another_origin_is_refused(monkeypatch):
    env, conn, replayed, fake = _env(True, card(pattern="/api/labels", origin="https://evil.example"))
    monkeypatch.setattr("server.ToolEnv.call", lambda self, n, a: fake(n, a))
    out = asyncio.run(env.call("recall_replay", {"card_id": "c1", "params": {}}))
    assert out.startswith("error") and not replayed


def test_risky_page_open_needs_confirmation(monkeypatch):
    env, conn, replayed, fake = _env(False)
    monkeypatch.setattr("server.ToolEnv.call", lambda self, n, a: fake(n, a))
    assert asyncio.run(env.call("browser_open", {"url": "/account/delete?confirm=1"})).startswith("blocked")
    assert not asyncio.run(env.call("browser_open", {"url": "/issues?q=label:bug"})).startswith("blocked")


def test_cards_carry_no_secret_examples():
    c = card(pattern="/api/profile", params=[("display_name", "Kay"), ("password", "hunter2"), ("api_key", "abc"),
                                               ("note", "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"),
                                               ("blob", "aZ9xQ2mP7kL4vB8nW3eR6tY1uI5oPq"), ("author", "kay"),
                                               ("sha", "3f2a9c1e5b7d4f6a8c0e2b4d6f8a0c2e4b6d8f0a")])
    out = redact_card(c)
    ex = {p["name"]: p["example"] for p in out["params"]}
    assert ex["display_name"] == "Kay" and ex["author"] == "kay" and ex["sha"].startswith("3f2a")
    assert leaks(out, ["hunter2", "abc", "ghp_ABCDEF", "aZ9xQ2mP7kL4"]) == []
    assert redact_card(card(pattern="/session/new")) is None
    assert redact_card(card(pattern="/oauth/authorize")) is None
    assert redact_card(card(pattern="/settings/tokens")) is None
