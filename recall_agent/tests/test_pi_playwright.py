"""The pi harness's default browser layer: the official Playwright MCP server (@playwright/mcp, pinned) attached to the
episode's own Chromium context through bin/cdp-scope.mjs (pi_agent.playwright_mcp_server / start_cdp_scope).

- the server sees only the episode's tab (not another episode's context), with its cookies, and file:// is refused;
- a scripted pi episode uses Playwright MCP's tools under pi's names next to the recall MCP server and `recall` CLI;
- uid-drop (Linux as root, e.g. Modal): the server process runs as the episode's uid and cannot read a 0700 root dir
  or a recall_sites DB, also through browser_run_code_unsafe and file upload (skipped elsewhere).
Needs Node >= 22.19, npm ci in pi-harness and Playwright's Chromium; skipped otherwise."""
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from recall_agent.harness import pi_agent

try:
    pi_agent.playwright_mcp_cli()
    pi_agent.node_bin()
    HAVE_PW_MCP = (pi_agent.PI_DIR / pi_agent.PI_CLI).exists()
except Exception:
    HAVE_PW_MCP = False
needs_pw = pytest.mark.skipif(not HAVE_PW_MCP, reason="pi-harness / @playwright/mcp not installed")


class StdioMCP:
    """A minimal MCP client for a stdio server config as pi gets it ({command, args, cwd})."""

    def __init__(self, cfg: dict):
        self.cfg, self.n = cfg, 0

    async def __aenter__(self):
        self.proc = await asyncio.create_subprocess_exec(self.cfg["command"], *self.cfg["args"], cwd=self.cfg["cwd"],
                                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                         stderr=subprocess.PIPE, limit=1 << 24)
        await self.rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                      "clientInfo": {"name": "test", "version": "1"}})
        self.proc.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        return self

    async def __aexit__(self, *a):
        self.proc.stdin.close()
        try:
            await asyncio.wait_for(self.proc.wait(), 10)
        except asyncio.TimeoutError:
            self.proc.kill()

    async def rpc(self, method, params=None):
        self.n += 1
        self.proc.stdin.write((json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}) + "\n").encode())
        await self.proc.stdin.drain()
        while True:
            line = await asyncio.wait_for(self.proc.stdout.readline(), 90)
            if not line:
                raise RuntimeError("server exited: " + (await self.proc.stderr.read()).decode()[-2000:])
            m = json.loads(line)
            if m.get("id") == self.n:
                return m

    async def call(self, name, args=None) -> str:
        r = await self.rpc("tools/call", {"name": name, "arguments": args or {}})
        return "".join(c.get("text", "") for c in r["result"]["content"] if c.get("type") == "text")


def _result(out: str) -> str:
    """The "### Result" section of a Playwright MCP reply (the reply also echoes the code it ran)."""
    return out.split("### Result\n", 1)[-1].split("\n### ", 1)[0]


def _site():
    """A one-page site: shows who is signed in (the session cookie) and has a file input."""
    from starlette.applications import Starlette
    from starlette.responses import HTMLResponse
    from starlette.routing import Route

    async def home(request):
        who = request.cookies.get("sid")
        return HTMLResponse(f"<title>Inbox</title><main><p>{'Signed in as ' + who if who else 'Please sign in'}</p>"
                            f"<form method=post><input type=file name=f aria-label=Attachment><button>Send</button></form></main>")
    return Starlette(routes=[Route("/", home)])


async def _with_site_and_browser(fn):
    import uvicorn
    from recall_agent.harness.browser import BrowserPool
    from recall_agent.harness.recall_client import free_port

    port = free_port()
    server = uvicorn.Server(uvicorn.Config(_site(), host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.ensure_future(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    pool = await BrowserPool(recall_backend="browser_recall").start()  # a debugging port; no daemon is started
    try:
        base = f"http://127.0.0.1:{port}"
        mine = await pool.new_session([{"name": "sid", "value": "alice", "url": base}])
        other = await pool.new_session([{"name": "sid", "value": "mallory", "url": base}])
        await mine.page.goto(base + "/")
        await other.page.goto(base + "/?other")
        return await fn(base, mine, other)
    finally:
        await pool.stop()
        server.should_exit = True
        await task


def _dirs(tmp: Path, uid=None):
    work, home, etmp = tmp / "work", tmp / "home", tmp / "tmp"
    for d in (work, home, etmp):
        d.mkdir(exist_ok=True)
        if uid is not None:
            os.chown(d, uid, uid)
            os.chmod(d, 0o700)
    if uid is not None:
        os.chmod(tmp, 0o711)
    return work, home, etmp


@needs_pw
def test_playwright_mcp_sees_only_the_episode_tab_signed_in():
    tmp_path = Path(tempfile.mkdtemp(prefix="pi_ep_", dir="/tmp"))  # short: Playwright puts a unix socket under TMPDIR

    async def go(base, mine, other):
        work, home, etmp = _dirs(tmp_path)
        ctx = (await mine.target_info())["browserContextId"]
        scope, endpoint = await pi_agent.start_cdp_scope(mine.cdp_port, ctx, [str(work)])
        try:
            cfg = pi_agent.playwright_mcp_server(tmp_path, work, home, etmp, endpoint)
            assert cfg["args"][-2:] == ["--cdp-endpoint", endpoint]  # the only option: defaults otherwise
            async with StdioMCP(cfg) as m:
                names = {t["name"] for t in (await m.rpc("tools/list"))["result"]["tools"]}
                assert {"browser_navigate", "browser_snapshot", "browser_click", "browser_run_code_unsafe",
                        "browser_file_upload", "browser_tabs"} <= names
                tabs = await m.call("browser_tabs", {"action": "list"})
                assert tabs.count("](") == 1 and "(current)" in tabs and "other" not in tabs, tabs
                snap = await m.call("browser_snapshot")
                assert "Signed in as alice" in snap and f"Page URL: {base}/" in snap, snap
                out = await m.call("browser_navigate", {"url": "file:///etc/hosts"})
                assert "blocked" in out or "not allowed" in out, out
                out = await m.call("browser_run_code_unsafe", {"code": "async (page) => { try { await page.goto('file:///etc/hosts'); return 'OPENED'; } catch (e) { return 'REFUSED ' + e.message; } }"})
                assert "REFUSED" in _result(out) and "OPENED" not in _result(out), out
                await m.call("browser_tabs", {"action": "new"})  # a new tab opens in the episode's context: signed in
                out = await m.call("browser_navigate", {"url": base + "/"})
                # 0.0.86: an action's snapshot is saved in the workspace (the agent's work folder), browser_snapshot
                # returns it inline
                saved = out.split("[Snapshot](", 1)[1].split(")", 1)[0]
                assert "Signed in as alice" in (work / saved).read_text(), out
                assert "Signed in as alice" in await m.call("browser_snapshot")
                await m.call("browser_close")
        finally:
            scope.stdin.close()
            await scope.wait()
        assert not mine.page.is_closed() and not other.page.is_closed()  # browser_close only disconnects
        assert len(other.context.pages) == 1 and len(mine.context.pages) == 2

    try:
        asyncio.run(_with_site_and_browser(go))
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


@needs_pw
def test_pi_episode_with_playwright_mcp(tmp_path):
    """A scripted pi episode on the default browser layer: Playwright MCP's tools (pi names mcp__browser__browser_*)
    on the signed-in tab, the recall MCP server and the `recall` CLI next to them."""
    import uvicorn
    from recall_agent.harness.recall_client import free_port
    from tests.test_pi_harness import FakeEnv, _fake_model

    script = [("Look.", [("mcp__browser__browser_snapshot", {})]),
              ("Recall.", [("mcp__recall__recall_lookup", {"site": "mail", "intent": "x"}),
                           ("bash", {"command": "recall replay mail.x '{}'"})]),
              ("Done.", [("done", {"status": "success", "answer": "ok"})])]
    app, requests = _fake_model(script)

    async def go(base, mine, other):
        env = FakeEnv()
        env.session = mine
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.run_pi_episode(env, "Task: x", base_url=f"http://127.0.0.1:{port}/v1", model="mini",
                                                 max_turns=6, keep_dir=str(tmp_path / "ep")), env
        finally:
            server.should_exit = True
            await task
            await pi_agent.stop_episode_server()

    r, env = asyncio.run(_with_site_and_browser(go))
    assert r["finished"] and r["error"] is None, (r["error"], (tmp_path / "ep" / "pi.stderr").read_text()[-2000:])
    names = {t["function"]["name"] for t in r["tools"]}
    assert {"mcp__browser__browser_navigate", "mcp__browser__browser_snapshot", "mcp__browser__browser_run_code_unsafe",
            "mcp__recall__recall_lookup", "mcp__recall__recall_replay", "done", "bash"} <= names
    desc = {t["function"]["name"]: t["function"]["description"] for t in r["tools"]}
    assert "already signed in" not in desc["mcp__browser__browser_navigate"]  # Playwright MCP's own description
    tool_out = [m["content"] for m in r["trajectory"] if m["role"] == "tool"]
    assert "Signed in as alice" in tool_out[0] and "mallory" not in tool_out[0], tool_out[0]
    assert r["tool_calls_by_name"]["browser_snapshot"] == 1 and r["n_browser_actions"] == 1
    assert ("recall_lookup", {"site": "mail", "intent": "x"}) in env.calls and env.n_replays == 1


def _probe_files(tmp: Path) -> list[str]:
    """A 0700 root dir with a file, and a recall_sites DB as the eval makes them (0700 dir in the temp dir)."""
    secret = tmp / "rootonly"
    secret.mkdir(mode=0o700)
    (secret / "grade.py").write_text("SECRET")
    sites = Path(tempfile.mkdtemp(prefix="recall_sites_probe_"))
    os.chmod(sites, 0o700)
    (sites / "mail.db").write_text("SECRET")
    return [str(secret / "grade.py"), str(sites / "mail.db"), str(secret)]


@needs_pw
@pytest.mark.skipif(pi_agent.sandbox_mode() != "uid-drop", reason="uid-drop only (Linux without Landlock, as root)")
def test_playwright_mcp_process_runs_as_the_episode_uid_and_cannot_read_secrets(tmp_path):
    files = _probe_files(tmp_path)
    uid = pi_agent._new_sandbox_uid()
    ep = Path(tempfile.mkdtemp(prefix="pi_ep_", dir="/tmp"))
    # escape of run_code's vm: the host realm's Function gives the MCP process's own `process`
    probe = ("async (page) => { const proc = page.constructor.constructor('return process')(); const fs = proc.getBuiltinModule('fs');"
             " const out = {uid: proc.getuid(), gid: proc.getgid()};"
             f" for (const f of {json.dumps(files)}) {{ try {{ fs.statSync(f).isDirectory() ? fs.readdirSync(f) : fs.readFileSync(f, 'utf8'); out[f] = 'READ'; }} catch (e) {{ out[f] = e.code; }} }}"
             " return JSON.stringify(out); }")

    async def go(base, mine, other):
        work, home, etmp = _dirs(ep, uid)
        ctx = (await mine.target_info())["browserContextId"]
        scope, endpoint = await pi_agent.start_cdp_scope(mine.cdp_port, ctx, [str(work)])
        try:
            async with StdioMCP(pi_agent.playwright_mcp_server(ep, work, home, etmp, endpoint, uid)) as m:
                out = await m.call("browser_run_code_unsafe", {"code": probe})
                res = json.loads(json.loads(_result(out)))
                snap = await m.call("browser_snapshot")
                ref = snap.split('Attachment', 1)[1].split("[ref=", 1)[1].split("]", 1)[0]
                await m.call("browser_click", {"element": "Attachment", "ref": ref})
                upload = await m.call("browser_file_upload", {"paths": [files[0]]})
                set_files = await m.call("browser_run_code_unsafe", {"code": "async (page) => { try { await page.locator('input[type=file]').setInputFiles("
                                                                    + json.dumps(files[1]) + "); return 'SET'; } catch (e) { return 'REFUSED ' + e.message; } }"})
                attached = await mine.page.evaluate("document.querySelector('input[type=file]').files.length")
                return res, upload, set_files, attached
        finally:
            scope.stdin.close()
            await scope.wait()

    try:
        res, upload, set_files, attached = asyncio.run(_with_site_and_browser(go))
    finally:
        shutil.rmtree(ep, ignore_errors=True)
        shutil.rmtree(Path(files[1]).parent, ignore_errors=True)
    print("probe:", res, "| upload:", upload[:300], "| setInputFiles:", set_files[:300])
    assert res["uid"] == uid and res["gid"] == uid, res
    assert all(res[f] in ("EACCES", "EPERM") for f in files), res
    assert "SET" not in _result(set_files) and attached == 0, (upload, set_files, attached)
