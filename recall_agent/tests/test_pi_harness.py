"""The pi harness (harness/pi_agent.py): the event-stream converter, done's answer, the episode MCP server and the
recall CLI endpoints, and one scripted end-to-end episode through the real pi process and our extension against a
fake OpenAI-compatible server (needs Node >= 22.19 and npm install in pi-harness; skipped otherwise)."""
import asyncio
import json
import os
import shutil
import subprocess
import time

import httpx
import pytest

from recall_agent.harness import pi_agent
from recall_agent.harness.pi_agent import (BROWSER_TOOL_DEFS, EpisodeServer, EpisodeTools, convert_events, done_answer,
                                           write_agent_dir)


# ---------------------------------------------------------------- converter
def _asst(blocks, *, inp=100, out=20, reasoning=5, ms=500, stop="toolUse", **kw):
    return {"type": "message_end", "message": {"role": "assistant", "content": blocks, "stopReason": stop, "durationMs": ms,
                                               "usage": {"input": inp, "output": out, "cacheRead": 0, "reasoning": reasoning}, **kw}}


def _call(cid, name, args):
    return {"type": "toolCall", "id": cid, "name": name, "arguments": args}


def _result(cid, name, text, t0, t1, details=None, is_error=False):
    return [{"type": "tool_execution_start", "toolCallId": cid, "toolName": name, "_t": t0},
            {"type": "tool_execution_end", "toolCallId": cid, "toolName": name, "isError": is_error, "_t": t1,
             "result": {"content": [{"type": "text", "text": text}], "details": details or {}}},
            {"type": "message_end", "message": {"role": "toolResult", "toolCallId": cid, "toolName": name,
                                                "content": [{"type": "text", "text": text}]}}]


EVENTS = [
    {"type": "message_end", "message": {"role": "system", "content": "", "sections": {"preamble": "SYS", "cwd": "<cwd>\n/w\n</cwd>"},
                                        "toolsAdded": [{"name": "browser_click", "description": "Click.", "parameters": {"type": "object"}}]}},
    {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "Task: x"}]}},
    _asst([{"type": "thinking", "thinking": "look first", "thinkingSignature": "reasoning_content"},
           _call("c1", "browser_snapshot", {}), _call("c2", "recall_lookup", {"site": "shop", "intent": "cancel"})]),
    *_result("c1", "browser_snapshot", "title: Orders", 1.0, 1.5),
    *_result("c2", "recall_lookup", "card shop.cancel", 1.1, 1.3),  # in parallel with c1: 0.5 s of tool time, not 0.7
    {"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error", "errorMessage": "503"}},
    {"type": "compaction_start", "reason": "threshold", "_t": 2.0},
    {"type": "compaction_end", "reason": "threshold", "_t": 3.0, "aborted": False,
     "result": {"summary": "S", "tokensBefore": 17000, "estimatedTokensAfter": 9000, "usage": {"input": 900, "output": 300}}},
    _asst([_call("c3", "recall_replay", {"card_id": "shop.cancel", "params": {"order_id": 7}}),
           _call("c4", "done", {"status": "success", "answer": ["a", 2]})], inp=200, out=30, reasoning=0, ms=700),
    *_result("c3", "recall_replay", "status: 200  check_passed: True", 4.0, 4.2),
    *_result("c4", "done", "episode finished", 4.0, 4.0, details={"status": "success", "answer": ["a", 2]}),
]


def test_convert_events_row_fields():
    r = convert_events(EVENTS)
    assert r["finished"] and r["error"] is None and r["answer"] == "a, 2" and r["done"] == {"status": "success", "answer": ["a", 2]}
    assert r["n_turns"] == 2  # the failed (retried) request is not a step
    assert r["n_tool_calls"] == 4 and r["tool_calls_by_name"] == {"browser_snapshot": 1, "recall_lookup": 1, "recall_replay": 1, "done": 1}
    assert r["n_browser_actions"] == 1
    assert (r["prompt_tokens"], r["completion_tokens"], r["reasoning_tokens"]) == (100 + 200 + 900, 20 + 30 + 300, 5)
    assert (r["compaction_prompt_tokens"], r["compaction_completion_tokens"], r["n_compactions"]) == (900, 300, 1)
    assert r["model_time_s"] == 1.2 and r["tool_time_s"] == pytest.approx(0.7) and r["compaction_time_s"] == 1.0
    assert r["max_request_tokens"] == 200
    assert r["tools"][0]["function"]["name"] == "browser_click"
    t = r["trajectory"]
    assert [m["role"] for m in t] == ["system", "user", "assistant", "tool", "tool", "assistant", "tool", "tool"]
    assert t[0]["content"] == "SYS\n\n<cwd>\n/w\n</cwd>"
    assert t[2]["reasoning_content"] == "look first" and t[2]["content"] == ""
    assert t[2]["tool_calls"][1] == {"id": "c2", "type": "function",
                                     "function": {"name": "recall_lookup", "arguments": '{"site": "shop", "intent": "cancel"}'}}
    assert "reasoning_content" not in t[5]
    assert t[3] == {"role": "tool", "tool_call_id": "c1", "content": "title: Orders"}
    assert r["compactions"][0]["after_message"] == 5 and r["compactions"][0]["tokens_before"] == 17000


def test_convert_events_error_text_done_and_nudges():
    r = convert_events(EVENTS[:2] + [{"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error",
                                                                          "errorMessage": "Connection error."}}])
    assert not r["finished"] and r["error"] == "model call failed: Connection error." and r["n_turns"] == 0
    r = convert_events(EVENTS[:2] + [_asst([{"type": "text", "text": "Thinking about it."}], stop="stop")])
    assert not r["finished"] and r["trailing_no_tool_turns"] == 1 and r["error"] is None
    r = convert_events(EVENTS[:2] + [_asst([{"type": "text", "text": 'All set. done({"answer": "42"})'}], stop="stop")])
    assert r["finished"] and r["text_done"] and r["answer"] == "42" and r["tool_calls_by_name"] == {"done": 1}


def test_complete_assistant_reply_ends_the_episode():
    events = EVENTS[:2] + [_asst([{"type": "text", "text": "Partial reply"}], stop="length")]
    assert not convert_events(events, no_done=True)["finished"]
    events.append(_asst([{"type": "text", "text": "Updated the request."}], stop="stop"))
    row = convert_events(events, no_done=True)
    assert row["finished"] and row["answer"] == "Updated the request."
    assert row["n_tool_calls"] == 0


def test_done_answer():
    assert done_answer({"answer": "Ann Lee"}) == ("Ann Lee", {"status": "success", "answer": "Ann Lee"})
    assert done_answer({"answer": 12.5})[0] == "12.5"
    assert done_answer({"answer": ["x", "y"]})[0] == "x, y"
    assert done_answer({}) == (None, {"status": "success", "answer": None})
    assert done_answer({"status": "infeasible", "answer": "no order 99"})[0] == "Not possible: no order 99"
    assert done_answer({"status": "infeasible"})[0] == "Not possible: the task cannot be done as stated"


def test_agent_dir_and_harness_rev(tmp_path):
    write_agent_dir(tmp_path, base_url="http://h:1/v1", model="mini", temperature=0.0, seed=7)
    m = json.loads((tmp_path / "models.json").read_text())["providers"]["halo"]
    assert m["compat"]["supportsReasoningEffort"] is False and m["api"] == "openai-completions"
    assert m["models"][0]["contextWindow"] == 32768 and m["models"][0]["samplingParams"] == {"temperature": 0.0, "seed": 7}
    s = json.loads((tmp_path / "settings.json").read_text())
    assert s["compaction"]["reserveTokens"] == 12288 and s["compaction"]["keepRecentTokens"] < 12288
    from recall_agent.eval import harness_rev
    assert harness_rev("pi") == harness_rev("pi") != harness_rev()


# ---------------------------------------------------------------- episode MCP server + recall CLI
class FakeEnv:
    """ToolEnv stand-in: records calls, answers like the real tools."""

    def __init__(self):
        self.calls, self.store, self.session = [], None, None
        self.n_replays = self.n_replay_failures = 0
        self.tool_time_s = 0.0

    async def call(self, name, args):
        self.calls.append((name, args))
        if name == "recall_replay":
            self.n_replays += 1
            return "status: 302  check_passed: True  final_url: http://x/o/7  csrf_refreshed: True\nresponse: notice: Order 7 cancelled"
        if name == "browser_click" and args.get("ref") == "e999":
            return "error: ref e999 is not on the current page"
        return f"title: T\nurl: http://x/\nelements:\n[e1] link \"{name}\""


def _serve(env):
    async def go(fn):
        srv = await EpisodeServer().start()
        tok = srv.register(EpisodeTools(env))
        try:
            async with httpx.AsyncClient(base_url=srv.base, timeout=10) as c:
                return await fn(c, tok)
        finally:
            await srv.stop()
    return go


def test_episode_server_mcp_and_api():
    env = FakeEnv()

    async def fn(c, tok):
        rpc = lambda kind, method, params=None, i=1: c.post(f"/mcp/{kind}/{tok}", json={"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}})
        init = await rpc("browser", "initialize", {"protocolVersion": "2025-06-18"})
        assert init.headers["mcp-session-id"] == tok and init.json()["result"]["protocolVersion"] == "2025-06-18"
        assert (await c.post(f"/mcp/browser/{tok}", json={"jsonrpc": "2.0", "method": "notifications/initialized"})).status_code == 202
        names = [t["name"] for t in (await rpc("browser", "tools/list")).json()["result"]["tools"]]
        assert names == [t["name"] for t in BROWSER_TOOL_DEFS]
        rnames = [t["name"] for t in (await rpc("recall", "tools/list")).json()["result"]["tools"]]
        assert rnames == ["recall_lookup", "recall_replay"]
        r = (await rpc("browser", "tools/call", {"name": "browser_navigate", "arguments": {"url": "/a"}})).json()["result"]
        assert "isError" not in r and r["content"][0]["text"].startswith("title: T")
        r = (await rpc("browser", "tools/call", {"name": "browser_click", "arguments": {"ref": "e999"}})).json()["result"]
        assert r["isError"] is True
        r = (await rpc("browser", "tools/call", {"name": "recall_replay", "arguments": {}})).json()["result"]
        assert r["isError"] and "unknown tool" in r["content"][0]["text"]  # recall tools live on the recall endpoint
        out = (await c.post(f"/api/{tok}/replay", json={"card_id": "c", "params": {"order_id": 7}})).json()
        assert out["status"] == 302 and out["check_passed"] is True and out["final_url"] == "http://x/o/7"
        assert out["response"] == "notice: Order 7 cancelled"
        assert (await c.post(f"/mcp/browser/nope", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})).status_code == 404

    asyncio.run(_serve(env)(fn))
    assert env.calls[0] == ("browser_open", {"url": "/a"})  # browser_navigate is ToolEnv's browser_open
    assert env.n_replays == 1


def test_recall_cli_against_server(tmp_path):
    env = FakeEnv()

    async def fn(c, tok):
        api = f"{str(c.base_url).rstrip('/')}/api/{tok}"
        run = lambda *a: asyncio.to_thread(subprocess.run, [str(pi_agent.PI_DIR / "bin" / "recall"), *a], capture_output=True,
                                           text=True, env={**os.environ, "RECALL_API": api}, timeout=30)
        p = await run("replay", "shop.cancel", '{"order_id": 7}')
        assert p.returncode == 0 and p.stdout.startswith("status: 302  check_passed: True")
        p = await run("replay", "shop.cancel", '{"order_id": 7}', "--json")
        assert json.loads(p.stdout)["check_passed"] is True
        p = await run("lookup", "shop", "cancel", "an", "order")
        assert p.returncode == 0
        p = await run("--help")
        assert "recall fetch URL" in p.stdout

    asyncio.run(_serve(env)(fn))
    assert env.calls[-1] == ("recall_lookup", {"site": "shop", "intent": "cancel an order"})


# ---------------------------------------------------------------- end to end through pi (scripted model)
def _node_ok() -> bool:
    try:
        node = pi_agent.node_bin()
        major, minor = map(int, subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v").split(".")[:2])
    except Exception:
        return False
    return (major, minor) >= (22, 19) and (pi_agent.PI_DIR / pi_agent.PI_CLI).exists()


needs_pi = pytest.mark.skipif(not _node_ok(), reason="pi not installed (Node >= 22.19 and npm install in pi-harness)")


def _fake_model(script):
    """An OpenAI-compatible streaming endpoint replying with `script` (one list of (reasoning, tool calls) per request);
    records the request bodies."""
    from starlette.applications import Starlette
    from starlette.responses import StreamingResponse
    from starlette.routing import Route

    requests = []

    async def chat(request):
        body = await request.json()
        requests.append(body)
        reasoning, calls, *content = script[min(len(requests), len(script)) - 1]

        def chunks():
            def c(delta, finish=None):
                return "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "model": "mini",
                                              "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"
            yield c({"role": "assistant", "reasoning_content": reasoning})
            if content:
                yield c({"content": content[0]})
            for i, (name, args) in enumerate(calls):
                yield c({"tool_calls": [{"index": i, "id": f"call_{len(requests)}_{i}", "type": "function",
                                         "function": {"name": name, "arguments": json.dumps(args)}}]})
            yield c({}, "tool_calls" if calls else "stop")
            yield "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [], "usage": {
                "prompt_tokens": 1000 * len(requests), "completion_tokens": 50,
                "completion_tokens_details": {"reasoning_tokens": 20}}}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(chunks(), media_type="text/event-stream")

    return Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])]), requests


@needs_pi
def test_pi_episode_end_to_end(tmp_path):
    import uvicorn
    from recall_agent.harness.recall_client import free_port

    script = [("Read the page first.", [("mcp__browser__browser_snapshot", {})]),
              ("Click and check the recall CLI.", [("mcp__browser__browser_click", {"ref": "e1"}),
                                                   ("bash", {"command": "recall replay shop.cancel '{\"order_id\": 7}'"})]),
              ("The order is cancelled.", [], "3, x")]
    app, requests = _fake_model(script)
    env = FakeEnv()

    async def go():
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.run_pi_episode(env, "Task: cancel order 7\nLimit: 10 steps.", base_url=f"http://127.0.0.1:{port}/v1",
                                                 model="mini", browser="halo", temperature=0.0, seed=1, max_turns=10, keep_dir=str(tmp_path / "ep"),
                                                 extra_body={"top_p": 0.9, "chat_template_kwargs": {"x": 1}})
        finally:
            server.should_exit = True
            await task
            await pi_agent.stop_episode_server()

    r = asyncio.run(go())
    assert r["finished"] and r["error"] is None and r["answer"] == "3, x", r
    assert r["n_turns"] == 3 and r["tool_calls_by_name"] == {"browser_snapshot": 1, "browser_click": 1, "bash": 1}
    assert r["n_replays"] == 1  # the bash script's replay went through the episode's ToolEnv
    assert (r["prompt_tokens"], r["completion_tokens"], r["reasoning_tokens"]) == (6000, 150, 60)
    names = {t["function"]["name"] for t in r["tools"]}  # pi's built-in MCP, exposure direct: mcp__<server>__<tool>
    assert {"mcp__browser__browser_navigate", "mcp__browser__browser_click", "mcp__recall__recall_lookup",
            "mcp__recall__recall_replay", "bash", "read"} <= names
    assert not {"codemode", "tool_search", "done"} & names
    desc = {t["function"]["name"]: t["function"]["description"] for t in r["tools"]}
    assert "already signed in" in desc["mcp__browser__browser_navigate"]  # facts in the server's tool descriptions
    assert "`recall` command uses the browser's signed-in session" in desc["mcp__recall__recall_lookup"]
    # every tool named in a description or schema is a tool pi declared, under that exact name
    import re
    mentioned = set(re.findall(r"(?<![\w])(?:mcp__\w+?__)?(?:browser|recall)_[a-z_]+", json.dumps(r["tools"])))
    assert mentioned and mentioned <= names, mentioned - names
    assert "mcp__browser__browser_snapshot does" in desc["mcp__browser__browser_click"]
    tool_out = [m["content"] for m in r["trajectory"] if m["role"] == "tool"]
    assert tool_out[0].startswith("title: T") and "check_passed: True" in tool_out[2]
    # what pi sent: pi's own default system prompt, our tools, no reasoning_effort, and every earlier turn's
    # reasoning back under reasoning_content (the Inkling template renders it)
    last = requests[-1]
    sp = last["messages"][0]["content"]
    assert "done: End the task" not in sp
    assert "<cwd>" in sp and "pi_ep_" in sp  # pi's sections, with the neutral temp cwd
    (tmp_path / "system_prompt.txt").write_text(sp)
    assert "reasoning_effort" not in last and last["temperature"] == 0.0 and last["seed"] == 1
    asst = [m for m in last["messages"] if m["role"] == "assistant"]
    assert [m.get("reasoning_content") for m in asst] == ["Read the page first.", "Click and check the recall CLI."]
    assert env.calls[:2] == [("browser_snapshot", {}), ("browser_click", {"ref": "e1"})]
    assert (tmp_path / "ep" / "requests.jsonl").exists()
    assert str(tmp_path / "ep") not in last["messages"][0]["content"]  # the cwd stays a neutral temp path
    assert last["top_p"] == 0.9 and last["chat_template_kwargs"] == {"x": 1}  # collect --extra-body under pi
    # model_calls: every request's input exactly as sent, and its reply; one segment (no compaction)
    mc = r["model_calls"]
    assert mc["error"] is None and mc["n_requests"] == 3 and len(mc["segments"]) == 1
    (seg,) = mc["segments"]
    assert seg["calls"] == [0, 2, 5] and [m["role"] for m in seg["prompt"]] == ["system", "user"]
    flat = lambda msgs: [pi_agent._canon(pi_agent._sent(m)[0]) for m in msgs]
    for j, req in enumerate(requests):
        assert flat(seg["prompt"] + seg["completion"][:seg["calls"][j]]) == flat(req["messages"])
    assert not seg["completion"][-1].get("tool_calls")
    assert seg["completion"][-1]["content"] == "3, x"
    assert seg["completion"][-1]["reasoning_content"] == "The order is cancelled."
    assert r["tools"] == requests[0]["tools"]  # the schemas as sent
    (tmp_path / "tools.json").write_text(json.dumps(r["tools"], indent=1))


@needs_pi
def test_pi_episode_nudges_then_step_limit(tmp_path):
    import uvicorn
    from recall_agent.harness.recall_client import free_port

    app, requests = _fake_model([("hmm", [])])  # never calls a tool

    async def go(max_turns):
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.run_pi_episode(FakeEnv(), "Task: x", base_url=f"http://127.0.0.1:{port}/v1", model="mini", browser="halo",
                                                 max_turns=max_turns)
        finally:
            server.should_exit = True
            await task
            await pi_agent.stop_episode_server()

    r = asyncio.run(go(10))
    assert not r["finished"] and r["error"] == "no tool call in 3 consecutive turns" and r["n_turns"] == 3
    assert [m["content"] for m in r["trajectory"] if m["role"] == "user"][1:] == ["Continue."] * 2
    r = asyncio.run(go(2))
    assert r["error"] == "max turns (2) reached" and r["n_turns"] == 2


@needs_pi
def test_pi_episode_timeout_keeps_the_partial_run(monkeypatch):
    import uvicorn
    monkeypatch.setattr(pi_agent, "LOOP_WINDOW", 10_000)  # the fake model repeats one call: test the timeout, not the loop guard
    from recall_agent.eval import episode_end
    from recall_agent.harness.recall_client import free_port

    app, requests = _fake_model([("wait", [("bash", {"command": "sleep 1"})])])  # never finishes

    async def go():
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.run_pi_episode(FakeEnv(), "Task: x", base_url=f"http://127.0.0.1:{port}/v1", model="mini", browser="halo",
                                                 max_turns=100, timeout_s=15)
        finally:
            server.should_exit = True
            await task
            await pi_agent.stop_episode_server()

    t = time.monotonic()
    r = asyncio.run(go())
    assert time.monotonic() - t < 60
    assert r["error"] == "episode timeout (15s)" and not r["finished"]  # pi starts in ~2-8 s, then a step per ~1 s
    assert r["n_turns"] >= 2 and r["tool_calls_by_name"]["bash"] >= 2 and len(r["trajectory"]) > 3
    assert len(r["model_calls"]["segments"][0]["calls"]) == r["n_turns"]
    assert episode_end({"success": False, "error": r["error"], "grade_detail": "", "infeasible": False}) == "turn_limit"


def test_model_call_segments_split_at_compaction():
    """A request that does not extend the previous one (pi compacted the history) starts a new segment; failed calls
    are matched to their request and skipped; text parts are joined, images replaced by a marker."""
    sys_, user = {"role": "system", "content": "S"}, {"role": "user", "content": [{"type": "text", "text": "Task"}]}
    a1 = {"role": "assistant", "content": None, "reasoning_content": "r1",
          "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "browser_snapshot", "arguments": "{}"}}]}
    t1 = {"role": "tool", "tool_call_id": "c1", "content": "page"}
    summ = {"role": "user", "content": "The conversation history before this point was compacted into: ..."}
    img = {"role": "user", "content": [{"type": "text", "text": "Attached image(s) from tool result:"},
                                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    requests = [{"messages": [sys_, user]}, {"messages": [sys_, user, a1, t1]}, {"messages": [sys_, user, a1, t1]},
                {"messages": [sys_, summ, t1, img]}]
    events = [_asst([{"type": "thinking", "thinking": "r1"}, _call("c1", "browser_snapshot", {})]),
              {"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error", "errorMessage": "503"}},
              _asst([{"type": "thinking", "thinking": "r2"}, _call("c2", "browser_click", {"ref": "e1"})]),
              _asst([_call("c3", "done", {})])]
    mc = pi_agent.model_call_segments(requests, events)
    assert mc["error"] is None and [sg["first_call"] for sg in mc["segments"]] == [0, 3]
    s0, s1 = mc["segments"]
    assert s0["prompt"] == [sys_, {"role": "user", "content": "Task"}] and s0["calls"] == [0, 2]
    assert s0["completion"][0] == a1 and s0["completion"][1] == t1  # the reply as it was sent back
    assert s0["completion"][2]["tool_calls"][0]["function"]["name"] == "browser_click" and not s0["images"]
    assert s1["prompt"][1] == summ and s1["images"] and s1["prompt"][3]["content"][1] == {"type": "image_url", "omitted": True}
    assert pi_agent.model_call_segments(requests[:2], events)["error"] == "2 requests vs 3 replies"
    # the step limit hit during compaction: the last reply was aborted before its request went out
    aborted = {"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "aborted"}}
    assert pi_agent.model_call_segments(requests, events + [aborted])["segments"] == mc["segments"]


# ---------------------------------------------------------------- build_grpo on pi rows
def test_build_grpo_pi_rows_keep_pi_tools_and_one_prompt(tmp_path):
    pytest.importorskip("transformers")
    from recall_agent.datagen.build_grpo import build

    def row(sample, cwd, port, calls, success=True, compact_after=None):
        ev = [{"type": "message_end", "message": {"role": "system", "content": "", "sections": {
                  "preamble": "PI DEFAULT PROMPT", "cwd": f"<cwd>\n{cwd}\n</cwd>"},
                  "toolsAdded": [{"name": "done", "description": "End the task.", "parameters": {"type": "object", "properties": {}}},
                                 {"name": "browser_click", "description": "Click.", "parameters": {"type": "object", "properties": {"ref": {"type": "string"}}}}]}},
              {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": f"Site: shop (http://127.0.0.1:{port})."}]}}]
        for i, (name, args) in enumerate(calls):
            ev += [_asst([{"type": "thinking", "thinking": "plan"}, _call(f"c{i}", name, args)]),
                   *_result(f"c{i}", name, "ok", 0, 0, details=args if name == "done" else None)]
        r = convert_events(ev)
        t = r["trajectory"]
        reqs = [{"messages": t[:i]} for i, m in enumerate(t) if m["role"] == "assistant"]  # what pi would send
        if compact_after is not None:  # pi compacted before call `compact_after`: its history became a summary
            k = [i for i, m in enumerate(t) if m["role"] == "assistant"][compact_after]
            for q in reqs[compact_after:]:
                q["messages"] = [t[0], {"role": "user", "content": "summary"}] + q["messages"][k - 1:]
        return {"task_id": "shop.admin.cancel_order:100:0", "template_id": "shop.admin.cancel_order", "split": "train",
                "condition": "cold", "success": success, "sample": sample, "trajectory": t, "tools": r["tools"],
                "completion_tokens": r["completion_tokens"], "harness": {"loop": "pi"}, "harness_rev": "pi1",
                "n_turns": r["n_turns"], "model_calls": pi_agent.model_call_segments(reqs, ev)}

    long_ = [("browser_click", {"ref": "e1"}), ("browser_click", {"ref": "e2"}), ("done", {"answer": "x"})]
    rows = [row(0, "/tmp/pi_ep_aaa/work", 5555, [("done", {"answer": "x"})]),
            row(1, "/var/folders/z/T/pi_ep_bbb/work", 6666, [("browser_click", {"ref": "e1"}), ("done", {"answer": "x"})]),
            row(2, "/tmp/pi_ep_ccc/work", 7777, long_, success=False, compact_after=2),
            {**row(3, "/tmp/pi_ep_ddd/work", 8888, [("done", {"answer": "x"})]), "model_calls": None}]  # an older row
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = build([raw], tmp_path / "out", min_spread=0.0)
    (g,) = [json.loads(x) for x in open(tmp_path / "out" / "train.jsonl")]
    assert st["groups"] == 1 and [t["function"]["name"] for t in g["tools"]] == ["done", "browser_click"]
    assert "/tmp/pi_ep_aaa/work" in g["prompt"][0]["content"] and "pi_ep_bbb" not in json.dumps(g)
    assert len(g["completions"]) == 3 and g["completions"][1][0]["reasoning_content"] == "plan"
    assert g["completions"][1][0]["tool_calls"][0]["function"]["arguments"] == {"ref": "e1"}  # dict args for Inkling
    # the compacted episode: only its first segment (2 of 3 calls), with the episode's (failure) reward
    assert [m["role"] for m in g["completions"][2]] == ["assistant", "tool", "assistant"] and g["rewards"][2] == 0.0
    assert st["dropped"] == {"pi_no_model_calls": 1}
    assert st["pi_model_calls"] == {"in_rows": 5, "total": 6, "episodes_compacted": 1}


def test_build_sft_pi_rows_one_row_per_segment(tmp_path):
    pytest.importorskip("transformers")
    from recall_agent.datagen.build_sft import build

    ev = [{"type": "message_end", "message": {"role": "system", "content": "", "sections": {"preamble": "PI DEFAULT PROMPT"},
              "toolsAdded": [{"name": "done", "description": "End.", "parameters": {"type": "object", "properties": {}}}]}},
          {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "Site: shop (http://127.0.0.1:5)."}]}}]
    for i, (name, args) in enumerate([("browser_snapshot", {}), ("browser_click", {"ref": "e1"}), ("done", {"answer": "x"})]):
        ev += [_asst([{"type": "thinking", "thinking": f"step {i}"}, _call(f"c{i}", name, args)]),
               *_result(f"c{i}", name, "ok", 0, 0, details=args if name == "done" else None)]
    r = convert_events(ev)
    t = r["trajectory"]
    reqs = [{"messages": t[:2]}, {"messages": t[:4]}, {"messages": [t[0], {"role": "user", "content": "summary"}] + t[4:6]}]
    row = {"task_id": "shop.admin.cancel_order:100:0", "template_id": "shop.admin.cancel_order", "split": "train",
           "condition": "cold", "success": True, "sample": 0, "trajectory": t, "tools": r["tools"], "n_replays": 0,
           "harness": {"loop": "pi"}, "model_calls": pi_agent.model_call_segments(reqs, ev)}
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps(row) + "\n")
    st = build([raw], tmp_path / "out", max_tokens=20000)
    out = [json.loads(x) for x in open(tmp_path / "out" / "train.jsonl")]
    assert st["rows"] == 2
    (s0,), (s1,) = ([o["messages"] for o in out if (o["messages"][1]["content"] == "summary") == k] for k in (False, True))
    assert [m["role"] for m in s0] == ["system", "user", "assistant", "tool", "assistant"]  # calls 0 and 1
    assert s0[2]["reasoning_content"] == "step 0" and s0[4]["tool_calls"][0]["function"]["arguments"] == {"ref": "e1"}
    assert [m["role"] for m in s1] == ["system", "user", "assistant", "tool", "assistant"]  # call 2 after the summary
    assert s1[-1]["reasoning_content"] == "step 2" and out[0]["tools"] == r["tools"]


# ---------------------------------------------------------------- browser tools and in-tab fetch on a real page
def test_browser_tools_and_fetch_with_session_and_csrf():
    from test_harness import ORDERS, login, make_site, serve
    from recall_agent.harness.browser import BrowserPool
    from recall_agent.harness.recorder import RecallStore
    from recall_agent.harness.tools import ToolEnv

    import copy
    saved = copy.deepcopy(ORDERS)  # test_harness's tests change the shared orders; start from fresh ones, restore after
    for n in (3, 4, 5):
        ORDERS[n].update(status="new", note="")
    base = serve(make_site())

    async def go():
        pool = await BrowserPool(recall_backend="python").start()
        try:
            s = await pool.new_session(login(base))
            ep = EpisodeTools(ToolEnv(s, RecallStore(), {"shop": base}))
            assert (await ep.call("browser_navigate_back", {})).startswith("error: no earlier page")
            assert "title: Home" in await ep.call("browser_navigate", {"url": base + "/"})
            assert "title: Order 2" in await ep.call("browser_navigate", {"url": "/orders/2"})
            assert "title: Home" in await ep.call("browser_navigate_back", {})
            g = await ep.fetch("/orders/3")  # GET with the session cookie: the signed-in page, no CSRF needed
            assert g["status"] == 200 and "status: new" in g["text"] and "csrf_attached" not in g["text"]
            j = await ep.fetch("/api/orders/3/status", "POST", {}, '{"status": "shipped"}')  # JSON API: X-CSRF-Token
            assert j["status"] == 200 and "csrf_attached: True" in j["text"] and ORDERS[3]["status"] == "shipped"
            await ep.call("browser_navigate", {"url": "/orders/4"})  # a page with the form's csrf field
            f = await ep.fetch("/orders/4/note", "POST", {}, "note=hi")
            assert f["status"] == 200 and ORDERS[4]["note"] == "hi" and f["url"].endswith("/orders/4")
            bad = await ep.fetch("/api/orders/5/status", "POST", {"X-CSRF-Token": "wrong"}, '{"status": "x"}')
            assert bad["status"] == 403 and ORDERS[5]["status"] == "new"  # the caller's own header is kept
            assert ep.n_fetches == 4
        finally:
            await pool.stop()

    try:
        asyncio.run(go())
    finally:
        ORDERS.clear()
        ORDERS.update(saved)


@needs_pi
def test_pi_episode_screenshot_tool_sends_the_image(tmp_path):
    """--pi-screenshots: the tool is listed, its PNG reaches the model through pi's built-in MCP (pi puts tool-result
    images in a user message right after the tool results), only the newest image stays in the context, the row keeps
    only a count."""
    import base64
    import uvicorn
    from types import SimpleNamespace
    from recall_agent.harness.recall_client import free_port

    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")

    class Page:
        url = "http://x/page"

        async def screenshot(self, **kw):
            assert kw["clip"] == {"x": 0, "y": 0, "width": 1280, "height": 800}
            return png

    env = FakeEnv()
    env.session = SimpleNamespace(page=Page())
    shot = "mcp__browser__browser_take_screenshot"
    app, requests = _fake_model([("Look.", [(shot, {})]), ("Again.", [(shot, {})]), ("Seen.", [], "ok")])

    async def go(screenshots):
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.run_pi_episode(env, "Task: x", base_url=f"http://127.0.0.1:{port}/v1", model="mini", browser="halo",
                                                 max_turns=5, screenshots=screenshots)
        finally:
            server.should_exit = True
            await task
            await pi_agent.stop_episode_server()

    r = asyncio.run(go(True))
    assert r["finished"] and r["n_screenshots"] == 2 and r["n_browser_actions"] == 2
    assert r["tool_calls_by_name"] == {"browser_take_screenshot": 2}  # counted without the mcp__ prefix
    assert shot in {t["function"]["name"] for t in r["tools"]}
    tool_msg = next(m for m in r["trajectory"] if m["role"] == "tool")
    assert tool_msg["images"] == 1 and "data" not in json.dumps(tool_msg)
    msgs = requests[1]["messages"]
    i = next(k for k, m in enumerate(msgs) if m["role"] == "tool")
    assert msgs[i + 1]["role"] == "user" and msgs[i + 1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    last = json.dumps(requests[2]["messages"])  # two screenshots taken: only the newest is still an image
    assert last.count("data:image/png;base64,") == 1 and "[older screenshot removed: only the newest is kept]" in last
    requests.clear()
    r = asyncio.run(go(False))  # off by default: not listed, so the call fails as an unknown tool
    assert shot not in {t["function"]["name"] for t in r["tools"]} and r["n_screenshots"] == 0


@needs_pi
def test_pi_episode_big_result_is_cut_and_completion_fits_the_window():
    """Smoke 2026-12-04: one 50 KB bash result made a request of 25k input + 8192 completion > the 32k window (HTTP 400).
    The extension cuts each tool result to PI_HALO_MAX_RESULT_CHARS and lowers max_tokens so the request fits."""
    import uvicorn
    from recall_agent.harness.recall_client import free_port

    script = [("Print a lot.", [("bash", {"command": "python3 -c \"print('x' * 60000)\""})]),
              ("Done.", [], "ok")]
    app, requests = _fake_model(script)

    async def go():
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.run_pi_episode(FakeEnv(), "Task: x", base_url=f"http://127.0.0.1:{port}/v1", model="mini", browser="halo",
                                                 max_turns=5)
        finally:
            server.should_exit = True
            await task
            await pi_agent.stop_episode_server()

    r = asyncio.run(go())
    assert r["finished"], r
    out = [m["content"] for m in r["trajectory"] if m["role"] == "tool"][0]
    assert "output cut to fit the context window" in out and len(out) < 16500
    last = requests[-1]
    n = len(json.dumps(last["messages"])) + len(json.dumps(last.get("tools", [])))
    budget = last.get("max_completion_tokens") or last.get("max_tokens")
    assert budget and n / 2.3 + budget <= 32768


def test_tool_name_strips_pis_mcp_prefix_and_image_probe():
    from recall_agent.harness.recall_client import free_port

    assert pi_agent.tool_name("mcp__browser__browser_click") == "browser_click"
    assert pi_agent.tool_name("mcp__recall__recall_replay") == "recall_replay"
    assert pi_agent.tool_name("bash") == "bash" and pi_agent.tool_name("done") == "done"
    # the screenshot default: the server takes images (200) or not (400 "Model only supports text input", or down)
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    import uvicorn

    async def go(status):
        app = Starlette(routes=[Route("/v1/chat/completions", lambda req: JSONResponse({}, status_code=status), methods=["POST"])])
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.server_takes_images(f"http://127.0.0.1:{port}/v1", "mini")
        finally:
            server.should_exit = True
            await task

    assert asyncio.run(go(200)) is True and asyncio.run(go(400)) is False
    assert asyncio.run(pi_agent.server_takes_images(f"http://127.0.0.1:{free_port()}/v1", "mini")) is False


@needs_pi
def test_bash_sees_no_keys_and_its_own_home_and_tmp(monkeypatch):
    """Pilot 2026-12-05: `env | grep -i pi_` showed every *_API_KEY of the caller. pi gets an allowlisted environment;
    its bash gets less (no provider key, no PI_HALO_*), plus the episode's own HOME and TMPDIR."""
    import uvicorn
    from recall_agent.harness.recall_client import free_port

    monkeypatch.setenv("FOO_API_KEY", "s3cr3t-foo")
    monkeypatch.setenv("SOME_SERVICE_TOKEN", "s3cr3t-tok")
    monkeypatch.setenv("OPENAI_API_KEY", "s3cr3t-provider")  # pi's own provider key: pi has it, bash must not
    app, requests = _fake_model([("Look around.", [("bash", {"command": "env; echo HOME=$HOME TMPDIR=$TMPDIR; touch $TMPDIR/x"})]),
                                 ("Done.", [], "ok")])
    env = FakeEnv()

    async def go():
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.run_pi_episode(env, "Task: x", base_url=f"http://127.0.0.1:{port}/v1", model="mini", browser="halo", max_turns=5)
        finally:
            server.should_exit = True
            await task
            await pi_agent.stop_episode_server()

    r = asyncio.run(go())
    out = next(m["content"] for m in r["trajectory"] if m["role"] == "tool")
    for leak in ("s3cr3t", "FOO_API_KEY", "SOME_SERVICE_TOKEN", "OPENAI_API_KEY", "PI_HALO_", "PI_CODING_AGENT_DIR"):
        assert leak not in out, leak
    assert "RECALL_API=" in out  # the recall CLI still works
    home = next(x for x in out.split() if x.startswith("HOME=")).split("=", 1)[1]
    tmpd = next(x for x in out.split() if x.startswith("TMPDIR=")).split("=", 1)[1]
    assert "pi_ep_" in home and home.endswith("/home") and tmpd.endswith("/tmp") and "pi_ep_" in tmpd
    assert not os.path.exists(home)  # deleted with the episode
    assert r["sandbox"] in ("landlock", "uid-drop", "none")
    assert "s3cr3t" not in json.dumps(requests)  # nor in anything sent to the model


def test_sandbox_spec_allows_only_the_episode():
    spec = pi_agent.sandbox_spec(pi_agent.Path("/tmp/pi_ep_x"), ["http://127.0.0.1:4100", "http://127.0.0.1:5001/", "http://h"])
    assert spec["connect"] == [80, 4100, 5001] and spec["rw"] == ["/tmp/pi_ep_x", "/dev"]
    assert str(pi_agent.PI_DIR / "bin") in spec["ro"] and "/tmp" not in spec["ro"] + spec["rw"]


@needs_pi
def test_read_write_edit_stay_in_the_sandbox_paths(tmp_path):
    """pi's read/write/edit run in pi's own process (no bash sandbox): the extension refuses paths outside the
    sandbox's ro/rw paths, symlinks included."""
    import uvicorn
    from recall_agent.harness.recall_client import free_port

    secret = tmp_path / "outside" / "db.sqlite"
    secret.parent.mkdir()
    secret.write_text("s3cr3t-row")
    app, requests = _fake_model([("Look.", [("read", {"path": str(secret)}),
                                            ("bash", {"command": f"ln -s {secret} link.txt"})]),
                                 ("Again.", [("read", {"path": "link.txt"}), ("write", {"path": str(tmp_path / "w.txt"), "content": "x"}),
                                             ("write", {"path": "notes.txt", "content": "own note"})]),
                                 ("Mine.", [("read", {"path": "~/../work/notes.txt"})]),
                                 ("Done.", [], "ok")])

    async def go():
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        try:
            return await pi_agent.run_pi_episode(FakeEnv(), "Task: x", base_url=f"http://127.0.0.1:{port}/v1", model="mini", browser="halo", max_turns=6)
        finally:
            server.should_exit = True
            await task
            await pi_agent.stop_episode_server()

    r = asyncio.run(go())
    tool_out = [m["content"] for m in r["trajectory"] if m["role"] == "tool"]
    assert "s3cr3t-row" not in json.dumps(r["trajectory"]) and "s3cr3t-row" not in json.dumps(requests)
    assert sum("outside the folders this task may use" in t for t in tool_out) == 3  # read, read via symlink, write
    assert not (tmp_path / "w.txt").exists()
    assert any("own note" in t for t in tool_out)  # the episode's own files still work


needs_uid_drop = pytest.mark.skipif(pi_agent.sandbox_mode() != "uid-drop",
                                    reason="bin/sandbox mode uid-drop only (Linux without Landlock, as root)")


@needs_uid_drop
def test_uid_drop_bash_reads_only_its_own_folder():
    """Modal (gVisor, no Landlock): Luna found the sites' SQLite DBs with `find /tmp` and answered with SQL. As root
    without Landlock, bash runs as an unprivileged uid: a 0700 root dir and /tmp/recall_sites_* are unreadable, its
    own (chowned) folder works."""
    from recall_agent.sites import server as sites_server

    import tempfile
    from pathlib import Path

    private = Path(tempfile.mkdtemp(prefix="halo_private_"))  # 0700, root's, in the world-listable /tmp
    (private / "grader.py").write_text("ANSWER = 42")
    db = os.path.join(sites_server._TMP, "probe.sqlite")
    with open(db, "w") as f:
        f.write("s3cr3t-row")
    ep = Path(tempfile.mkdtemp(prefix="halo_ep_"))
    os.chmod(ep, 0o711)
    own = ep / "work"
    own.mkdir()
    uid = pi_agent._new_sandbox_uid()
    os.chown(own, uid, uid)
    script = (f"cat {private}/grader.py; ls {private}; cat {db}; ls {sites_server._TMP}; cat /tmp/recall_sites_*/*; "
              f"echo mine > {own}/f && cat {own}/f; id -u")
    r = subprocess.run([str(pi_agent.PI_DIR / "bin" / "sandbox"), "/bin/bash", "-c", script], capture_output=True,
                       text=True, env={"PATH": "/usr/bin:/bin", "HALO_SANDBOX": json.dumps(pi_agent.sandbox_spec(own, [], uid))})
    out = r.stdout + r.stderr
    assert "ANSWER" not in out and "s3cr3t-row" not in out  # the files' contents
    assert "grader.py" not in r.stdout and "probe.sqlite" not in r.stdout  # the listings
    assert out.count("Permission denied") >= 4 and r.stdout.split() == ["mine", str(uid)]
    assert pi_agent.uid_drop_leaks(uid) == []  # the repo, Codex login, sites' DBs, daemon dirs: all hidden
    os.remove(db)
    shutil.rmtree(private)
    shutil.rmtree(ep)


def test_openai_api_uses_the_responses_provider(tmp_path):
    """api.openai.com refuses function tools with reasoning_effort on Chat Completions (gpt-6.x): pi's Responses
    provider, as the Codex route; SGLang/vLLM keep Chat Completions."""
    write_agent_dir(tmp_path / "a", base_url="https://api.openai.com/v1", model="gpt-6.2-astra", temperature=0.0, seed=7,
                    reasoning_effort="medium")
    write_agent_dir(tmp_path / "b", base_url="http://h:1/v1", model="mini", temperature=0.0, seed=7)
    api = lambda d: json.loads((tmp_path / d / "models.json").read_text())["providers"]["halo"]["api"]
    assert api("a") == "openai-responses" and api("b") == "openai-completions"
    m = json.loads((tmp_path / "a" / "models.json").read_text())["providers"]["halo"]["models"][0]
    assert "samplingParams" not in m  # Responses refuses seed; reasoning models refuse temperature
