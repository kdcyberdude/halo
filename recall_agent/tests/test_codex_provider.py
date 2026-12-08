"""eval --harness pi --provider openai-codex (harness/codex_auth.py): OpenAI models through the ChatGPT subscription
login, the credential held by a local proxy and never given to pi or its bash. No live calls: a fake Codex backend
and a fake token endpoint."""
import asyncio
import base64
import json
import time

import pytest

from recall_agent.harness import codex_auth, pi_agent
from recall_agent.harness.codex_auth import CodexCredentials, CodexProxy, jwt_claims, placeholder_key

from test_pi_harness import FakeEnv, needs_pi

ACCOUNT = "acct-1234"


def _jwt(exp: float, tag: str) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return ".".join([enc({"alg": "RS256"}), enc({"exp": int(exp), "tag": tag,
                                                  "https://api.openai.com/auth": {"chatgpt_account_id": ACCOUNT}}), "sig" + tag])


def _codex_home(tmp_path, monkeypatch, exp_in: float = 3600 * 24) -> tuple:
    access = _jwt(time.time() + exp_in, "REALACCESS")
    (tmp_path / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "OPENAI_API_KEY": None, "last_refresh": "x",
                                                    "tokens": {"id_token": "idtok", "access_token": access,
                                                               "refresh_token": "REALREFRESH", "account_id": ACCOUNT}}))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    return access, tmp_path / "auth.json"


async def _serve(app):
    import uvicorn
    from recall_agent.harness.recall_client import free_port

    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.ensure_future(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    return f"http://127.0.0.1:{port}", server, task


def _fake_codex(script):
    """A Codex backend (/codex/responses, SSE) replying with `script`: one list of (name, args) tool calls per request.
    Records each request's headers."""
    from starlette.applications import Starlette
    from starlette.responses import StreamingResponse
    from starlette.routing import Route

    seen = []

    async def responses(request):
        await request.body()
        seen.append(dict(request.headers))
        calls = script[min(len(seen), len(script)) - 1]

        def ev(d):
            return f"event: {d['type']}\ndata: {json.dumps(d)}\n\n"

        def chunks():
            yield ev({"type": "response.created", "response": {"id": f"r{len(seen)}"}})
            for i, (name, args) in enumerate(calls):
                item = {"type": "function_call", "id": f"fc_{len(seen)}_{i}", "call_id": f"call_{len(seen)}_{i}",
                        "name": name, "arguments": ""}
                yield ev({"type": "response.output_item.added", "output_index": i, "item": item})
                yield ev({"type": "response.output_item.done", "output_index": i, "item": {**item, "arguments": json.dumps(args)}})
            yield ev({"type": "response.completed", "response": {"id": f"r{len(seen)}", "status": "completed", "usage": {
                "input_tokens": 1000, "output_tokens": 40, "total_tokens": 1040,
                "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 10}}}})
        return StreamingResponse(chunks(), media_type="text/event-stream",
                                 headers={"x-codex-primary-used-percent": "12", "x-codex-turn-state": "opaque"})

    return Starlette(routes=[Route("/codex/responses", responses, methods=["POST"])]), seen


def test_placeholder_key_carries_only_the_account_id():
    k = placeholder_key(ACCOUNT)
    assert jwt_claims(k) == {"https://api.openai.com/auth": {"chatgpt_account_id": ACCOUNT}}
    assert k.endswith(".x")


def test_codex_agent_dir_has_no_credential_and_the_harness_window(tmp_path, monkeypatch):
    access, _ = _codex_home(tmp_path, monkeypatch)
    pi_agent.write_codex_agent_dir(tmp_path / "agent", proxy_url="http://127.0.0.1:9", account_id=ACCOUNT, model="gpt-6-luna")
    blob = (tmp_path / "agent" / "models.json").read_text() + (tmp_path / "agent" / "settings.json").read_text()
    assert "REALACCESS" not in blob and access not in blob and "REALREFRESH" not in blob
    p = json.loads((tmp_path / "agent" / "models.json").read_text())["providers"]["openai-codex"]
    assert p["baseUrl"] == "http://127.0.0.1:9" and jwt_claims(p["apiKey"])["https://api.openai.com/auth"]["chatgpt_account_id"] == ACCOUNT
    assert p["modelOverrides"]["gpt-6-luna"] == {"contextWindow": pi_agent.CONTEXT_WINDOW, "maxTokens": pi_agent.MAX_OUTPUT_TOKENS}
    s = json.loads((tmp_path / "agent" / "settings.json").read_text())
    assert s["transport"] == "sse" and s["compaction"] == pi_agent.PI_SETTINGS["compaction"]


def test_proxy_swaps_in_the_real_token_and_keeps_rate_limits(tmp_path, monkeypatch):
    access, _ = _codex_home(tmp_path, monkeypatch)
    app, seen = _fake_codex([[("done", {"answer": "x"})]])

    async def go():
        import httpx
        up, server, task = await _serve(app)
        proxy = await CodexProxy(upstream=up).start()
        try:
            async with httpx.AsyncClient() as c:
                r = await c.post(proxy.base_url + "/codex/responses", content=b"{}",
                                 headers={"authorization": "Bearer " + placeholder_key(ACCOUNT), "originator": "pi"})
            return r, proxy
        finally:
            await proxy.stop()
            server.should_exit = True
            await task

    r, proxy = asyncio.run(go())
    assert r.status_code == 200 and "response.completed" in r.text
    assert seen[0]["authorization"] == f"Bearer {access}" and seen[0]["chatgpt-account-id"] == ACCOUNT
    assert seen[0]["originator"] == "pi"
    assert proxy.n_requests == 1 and proxy.rate_limits == {"x-codex-primary-used-percent": "12"}  # no opaque turn state


def test_credentials_refresh_near_expiry_and_write_back(tmp_path, monkeypatch):
    _, path = _codex_home(tmp_path, monkeypatch, exp_in=30)  # within REFRESH_MARGIN_S
    new = _jwt(time.time() + 3600, "NEW")
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    got = []

    async def token(request):
        got.append(dict(await request.form()))
        return JSONResponse({"access_token": new, "refresh_token": "R2", "id_token": "I2", "expires_in": 3600})

    async def go():
        up, server, task = await _serve(Starlette(routes=[Route("/oauth/token", token, methods=["POST"])]))
        monkeypatch.setattr(codex_auth, "TOKEN_URL", up + "/oauth/token")
        try:
            c = CodexCredentials()
            return await c.access_token(), await c.access_token()
        finally:
            server.should_exit = True
            await task

    a1, a2 = asyncio.run(go())
    assert a1 == a2 == new and len(got) == 1  # refreshed once, then the fresh token is read back
    assert got[0]["grant_type"] == "refresh_token" and got[0]["refresh_token"] == "REALREFRESH"
    d = json.loads(path.read_text())
    assert d["tokens"] == {"id_token": "I2", "access_token": new, "refresh_token": "R2", "account_id": ACCOUNT}
    assert d["auth_mode"] == "chatgpt" and d["last_refresh"] != "x"


def test_no_refresh_mode_never_refreshes_or_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_NO_REFRESH", "1")
    monkeypatch.setattr(codex_auth, "TOKEN_URL", "http://127.0.0.1:9/never")
    access, path = _codex_home(tmp_path, monkeypatch, exp_in=300)  # within REFRESH_MARGIN_S, still valid
    assert asyncio.run(CodexCredentials().access_token()) == access
    _codex_home(tmp_path, monkeypatch, exp_in=-5)  # expired: an error, not a refresh
    before = path.read_text()
    with pytest.raises(RuntimeError, match="no-refresh"):
        asyncio.run(CodexCredentials().access_token())
    assert path.read_text() == before


def test_missing_login_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="codex login"):
        asyncio.run(CodexCredentials().access_token())


def test_eval_cli_provider_and_reasoning_effort(monkeypatch):
    from recall_agent import eval as ev

    got = {}

    async def fake_run(a):
        got["a"] = a
    monkeypatch.setattr(ev, "run", fake_run)
    ev.main(["--harness", "pi", "--provider", "openai-codex", "--model", "gpt-6.2-sol"])
    assert got["a"].provider == "openai-codex" and got["a"].reasoning_effort == "medium" and got["a"].base_url is None
    ev.main(["--harness", "pi", "--provider", "openai-codex", "--model", "gpt-6-luna", "--reasoning-effort", "high"])
    assert got["a"].reasoning_effort == "high"
    ev.main(["--base-url", "http://h/v1", "--model", "m"])  # existing models: nothing new is set
    assert got["a"].provider is None and got["a"].reasoning_effort is None
    for bad in (["--provider", "openai-codex", "--model", "x"],  # python harness
                ["--harness", "pi", "--model", "x"],  # no --base-url
                ["--base-url", "http://h/v1", "--model", "m", "--reasoning-effort", "low"]):
        with pytest.raises(SystemExit):
            ev.main(bad)


def test_harness_rev_unchanged_without_provider():
    from recall_agent.eval import harness_rev

    assert harness_rev("pi") == harness_rev("pi", False, None) != harness_rev("pi", False, "openai-codex")
    assert "codex_settings" not in pi_agent.pi_settings_dict()


@needs_pi
def test_pi_episode_through_the_proxy_keeps_the_token_out_of_bash(tmp_path, monkeypatch):
    """A real pi episode on provider openai-codex: requests reach the backend with the real token, pi and its bash
    never see it (env, agent dir), reasoning effort is sent, the row records cost from pi's catalog."""
    access, _ = _codex_home(tmp_path, monkeypatch)
    app, seen = _fake_codex([[("bash", {"command": "env; cat $PI_CODING_AGENT_DIR/models.json; echo HOME=$HOME"})],
                             [("done", {"status": "success", "answer": "ok"})]])

    async def go():
        up, server, task = await _serve(app)
        monkeypatch.setattr(codex_auth, "UPSTREAM", up)
        try:
            return await pi_agent.run_pi_episode(FakeEnv(), "Task: x", base_url="unused", model="gpt-6-luna", browser="halo", max_turns=5,
                                                 provider="openai-codex", reasoning_effort="high",
                                                 keep_dir=str(tmp_path / "ep"))
        finally:
            await pi_agent.stop_episode_server()
            await codex_auth.stop_codex_proxy()
            server.should_exit = True
            await task

    r = asyncio.run(go())
    assert r["finished"] and r["answer"] == "ok" and r["n_turns"] == 2, r
    assert len(seen) == 2 and all(h["authorization"] == f"Bearer {access}" for h in seen)
    out = next(m["content"] for m in r["trajectory"] if m["role"] == "tool")
    assert "HOME=" in out and "REALACCESS" not in out and "REALREFRESH" not in out
    for f in (tmp_path / "ep").rglob("*"):
        if f.is_file():
            assert "REALACCESS" not in f.read_text(errors="ignore"), f
    reqs = [json.loads(x)["payload"] for x in (tmp_path / "ep" / "requests.jsonl").read_text().splitlines()]
    assert reqs[0]["model"] == "gpt-6-luna" and reqs[0]["reasoning"]["effort"] == "high"
    assert reqs[0]["max_output_tokens"] == pi_agent.MAX_OUTPUT_TOKENS
    assert r["prompt_tokens"] == 2000 and r["cost_usd"] > 0
