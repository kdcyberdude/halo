"""A reverse proxy between the episodes and the inference server. It does three things the server cannot:
stamps every model call with the policy version that answered it (per episode: /e/<episode id>/v1/...), holds new
calls while weights are swapped (so no call is answered by half-loaded weights and none fails because of a swap), and
counts tokens and calls for the dashboards. Bodies pass through unchanged, streaming included; the only edit is the
`model` field when the active policy is a named adapter (reload: vllm_lora). With several servers (one per GPU) an
episode always goes to the same one."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections import Counter

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

_HOP = {"host", "content-length", "transfer-encoding", "connection", "accept-encoding", "keep-alive"}
_PROMPT = re.compile(rb'"prompt_tokens"\s*:\s*(\d+)')
_COMPLETION = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')


def drain_state() -> dict[str, bool]:
    """$GATEWAY_DRAIN_FILE, lines `<port> [off]`: a listed server gets no new episode (its running ones finish);
    with `off` it is not reloaded either (it serves something else). Read on every use: edit the file to change it."""
    try:
        rows = [line.split() for line in open(os.environ["GATEWAY_DRAIN_FILE"])]
    except (KeyError, OSError):
        return {}
    return {r[0]: r[1:] == ["off"] for r in rows if r}


class Gateway:
    def __init__(self, upstream: str, *, port: int, request_timeout_s: float = 900.0, gate_timeout_s: float = 600.0):
        self.upstreams = [u.strip().rstrip("/") for u in upstream.split(",") if u.strip()]
        self.upstream, self.port, self.gate_timeout_s = self.upstreams[0], port, gate_timeout_s
        self.version, self.model_override = 0, None
        self.inflight, self.stats = 0, Counter()
        self.calls: dict[str, list[dict]] = {}
        self.routes: dict[str, int] = {}  # running episode -> index in upstreams (several servers)
        self._open, self._idle = asyncio.Event(), asyncio.Event()
        self._open.set()
        self._idle.set()
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(request_timeout_s, connect=10.0),
                                        limits=httpx.Limits(max_connections=None, max_keepalive_connections=256))
        self.app = Starlette(routes=[
            Route("/health", self._health),
            Route("/e/{eid}/{path:path}", self._proxy, methods=["GET", "POST"]),
        ])
        self._server = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning"))
        self._task = asyncio.create_task(self._server.serve())
        for _ in range(200):
            if self._server.started:
                return
            await asyncio.sleep(0.05)
        raise RuntimeError(f"gateway did not start on port {self.port}")

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
            await asyncio.wait([self._task], timeout=10)
        await self.client.aclose()

    def url(self, eid: str) -> str:
        return f"http://127.0.0.1:{self.port}/e/{eid}/v1"

    # ------------------------------------------------------------------ weight swaps
    async def pause(self, drain_timeout_s: float) -> bool:
        """Hold new calls; True once the calls in flight have finished (False: some still run after the timeout)."""
        self._open.clear()
        try:
            await asyncio.wait_for(self._idle.wait(), drain_timeout_s)
            return True
        except asyncio.TimeoutError:
            return False

    def resume(self, version: int | None = None, model_override: str | None = None) -> None:
        if version is not None:
            self.version, self.model_override = version, model_override
        self._open.set()

    def pop(self, eid: str) -> list[dict]:
        """The episode's agent calls (requests that carried tools), in order; compaction summaries are not agent calls."""
        self.routes.pop(eid, None)
        return [c for c in self.calls.pop(eid, []) if c["tools"]]

    def route(self, eid: str) -> str:
        """One server per episode (its prefix cache holds the episode's history): the server with the fewest running
        episodes when the episode makes its first call, kept until pop(). A hash of the id put all eight episodes of
        a task on one of two servers (box, 2026-12-07)."""
        if len(self.upstreams) == 1:
            return self.upstreams[0]
        i = self.routes.get(eid)
        if i is None:
            load, out = Counter(self.routes.values()), drain_state()
            ok = [k for k, u in enumerate(self.upstreams) if u.rsplit(":", 1)[-1] not in out] or range(len(self.upstreams))
            i = self.routes[eid] = min(ok, key=lambda k: (load[k], k))
        return self.upstreams[i]

    # ------------------------------------------------------------------ handlers
    async def _health(self, request):
        return JSONResponse({"version": self.version, "inflight": self.inflight, "open": self._open.is_set(),
                             "routes": [list(self.routes.values()).count(k) for k in range(len(self.upstreams))]})

    def _done(self) -> None:
        self.inflight -= 1
        if self.inflight == 0:
            self._idle.set()

    async def _proxy(self, request):
        eid, path = request.path_params["eid"], request.path_params["path"]
        body = await request.body()
        chat = path.endswith("chat/completions")
        if not self._open.is_set():
            self.stats["gate_waits"] += 1
            try:
                await asyncio.wait_for(self._open.wait(), self.gate_timeout_s)
            except asyncio.TimeoutError:
                self.stats["gate_timeouts"] += 1
                return JSONResponse({"error": {"message": "gateway: weight swap did not finish in time"}}, status_code=503)
        rec = {"version": self.version, "tools": False, "prompt_tokens": 0, "completion_tokens": 0, "t": time.time()}
        if chat:
            try:
                payload = json.loads(body)
                rec["tools"] = bool(payload.get("tools"))
                if self.model_override:
                    payload["model"] = self.model_override
                    body = json.dumps(payload).encode()
            except (json.JSONDecodeError, AttributeError):
                pass
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP}
        headers["accept-encoding"] = "identity"  # the usage block is read from the tail of the body
        self.inflight += 1
        self._idle.clear()
        t0 = time.monotonic()
        try:
            upstream = self.route(eid)
            req = self.client.build_request(request.method, f"{upstream}/{path}", content=body, headers=headers,
                                            params=dict(request.query_params))
            resp = await self.client.send(req, stream=True)
        except Exception as e:
            self._done()
            self.stats["upstream_errors"] += 1
            return JSONResponse({"error": {"message": f"gateway: upstream {type(e).__name__}: {e}"}}, status_code=502)
        except BaseException:  # the episode was cancelled while waiting: the call must not count as in flight forever
            self._done()
            raise

        async def stream():
            tail, complete = bytearray(), False
            try:
                async for chunk in resp.aiter_raw():
                    tail += chunk
                    del tail[:-8192]
                    yield chunk
                complete = True
            finally:
                try:
                    await resp.aclose()
                finally:
                    if chat and resp.status_code == 200 and complete:
                        p, c = _PROMPT.findall(bytes(tail)), _COMPLETION.findall(bytes(tail))
                        rec["prompt_tokens"], rec["completion_tokens"] = int(p[-1]) if p else 0, int(c[-1]) if c else 0
                        rec["seconds"] = round(time.monotonic() - t0, 3)
                        self.calls.setdefault(eid, []).append(rec)
                        self.stats["calls"] += 1
                        self.stats["prompt_tokens"] += rec["prompt_tokens"]
                        self.stats["completion_tokens"] += rec["completion_tokens"]
                    elif chat:
                        self.stats["http_errors" if complete else "aborted_calls"] += 1
                    self._done()

        out = {k: v for k, v in resp.headers.items() if k.lower() not in _HOP}
        return StreamingResponse(stream(), status_code=resp.status_code, headers=out)
