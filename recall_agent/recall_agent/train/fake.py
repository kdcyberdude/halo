"""Stand-ins for the dry run: a model server, an episode and a trainer that need no GPU, browser or model. They speak
the real interfaces (OpenAI chat completions through the gateway, eval-row fields, the round and policy files), so the
dry run exercises the loop's own code end to end."""
from __future__ import annotations

import asyncio
import json
import math
import random
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from . import buffer, serving
from .fold import write_safetensors

TOOLS = [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}
         for n in ("browser_click", "recall_replay", "done")]
LORA_MODULE = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear"


class FakeServer:
    """/v1/chat/completions (streaming or not), /health, and the two reload interfaces the loop can call:
    /admin/version (reload: fake) and SGLang's /update_weights_from_disk (admin key required, as on SGLang)."""

    def __init__(self, port: int, admin_key: str = "", delay_s: float = 0.0):
        self.port, self.admin_key, self.delay_s = port, admin_key, delay_s
        self.version, self.loaded_paths, self.n_calls, self.last_body = 0, [], 0, None
        self.busy = 0  # flush attempts that still fail: SGLang with a request running that no client waits for
        self.app = Starlette(routes=[
            Route("/health", lambda r: JSONResponse({"ok": True})),
            Route("/v1/models", lambda r: JSONResponse({"data": [{"id": "fake"}]})),
            Route("/v1/chat/completions", self._chat, methods=["POST"]),
            Route("/admin/version", self._set, methods=["POST"]),
            Route("/update_weights_from_disk", self._disk, methods=["POST"]),
            Route("/flush_cache", self._flush, methods=["POST"]),
        ])

    async def start(self):
        self._server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning"))
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            await asyncio.sleep(0.02)

    async def stop(self):
        self._server.should_exit = True
        await asyncio.wait([self._task], timeout=10)

    async def _set(self, request):
        self.version = (await request.json())["version"]
        return JSONResponse({"version": self.version})

    async def _disk(self, request):
        if self.admin_key and request.headers.get("authorization") != f"Bearer {self.admin_key}":
            return JSONResponse({"success": False, "message": "admin key required"}, status_code=403)
        body = await request.json()
        if not (Path(body["model_path"]) / "model.safetensors.index.json").exists():
            return JSONResponse({"success": False, "message": "no checkpoint at model_path"}, status_code=400)
        self.version = int(body.get("weight_version") or self.version + 1)
        self.loaded_paths.append(body["model_path"])
        if self.busy:  # SGLang's words
            return JSONResponse({"success": False, "num_paused_requests": 0, "message": "Weights were updated, but the "
                                 "cache was not flushed because requests are still running or queued. Retract or finish "
                                 "them, then call /flush_cache."}, status_code=400)
        return JSONResponse({"success": True, "message": "ok"})

    async def _flush(self, request):
        if self.busy:
            self.busy -= 1
            return JSONResponse({"message": "Failed to flush cache"}, status_code=400)
        return JSONResponse({"message": "Cache flushed"})

    async def _chat(self, request):
        body = self.last_body = await request.json()
        self.n_calls += 1
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        prompt_tokens = buffer.approx_tokens(body["messages"], body.get("tools"))
        text = f"step by policy v{self.version}"
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": 12, "total_tokens": prompt_tokens + 12}
        msg = {"role": "assistant", "content": text}
        if not body.get("stream"):
            return JSONResponse({"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}], "usage": usage,
                                 "policy_version": self.version})

        async def sse():
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': msg}], 'policy_version': self.version})}\n\n".encode()
            yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")


def make_fake_task(template_id: str, seed: int):
    rng = random.Random(zlib.crc32(f"{template_id}:{seed}".encode()))
    n = rng.randint(1, 40)
    return SimpleNamespace(task_id=f"{template_id}:{seed}:0", template_id=template_id, site=template_id.split(".")[0],
                           split="train", seed=seed, intent=f"Update {n} records.", version=3,
                           params={"_g": {"want": list(range(n)), "adds": [], "feasible": True}})


def fake_episodes(http, skill_per_version: float = 0.6, stream: bool = True):
    """episode_fn for the Actor: a few model calls through the gateway, history rewritten every second call (as pi
    does), and an outcome whose odds rise with the policy version and fall with the task's size."""

    async def run(job, base_url: str) -> dict:
        rng = random.Random(zlib.crc32(job.eid.encode()))
        size = job.size
        n_calls = 3 + size // 6 + rng.randint(0, 3)
        system = {"role": "system", "content": "You operate a browser."}
        user = {"role": "user", "content": f"Site: {job.task.site}.\nTask: {job.task.intent}"}
        segments, seg, version, traj = [], None, 0, []
        for j in range(n_calls):
            if j % 2 == 0:  # history rewritten: a new segment with its own prompt
                seg = {"first_call": j, "prompt": [system, user, {"role": "user", "content": f"summary up to step {j}"}],
                       "completion": [], "calls": [], "images": False}
                segments.append(seg)
            else:
                seg["completion"].append({"role": "tool", "tool_call_id": f"c{j - 1}", "content": "ok " * 20})
            body = {"model": "fake", "messages": seg["prompt"] + seg["completion"], "tools": TOOLS, "stream": stream}
            r = await http.post(f"{base_url}/chat/completions", json=body)
            r.raise_for_status()
            found = [json.loads(x[6:]) for x in r.text.splitlines() if x.startswith("data: {")] if stream else [r.json()]
            version = next(d["policy_version"] for d in found if "policy_version" in d)
            reply = {"role": "assistant", "content": f"step {j} by policy v{version}",
                     "tool_calls": [{"id": f"c{j}", "type": "function",
                                     "function": {"name": "browser_click", "arguments": json.dumps({"ref": f"e{j}"})}}]}
            seg["calls"].append(len(seg["completion"]))
            seg["completion"].append(reply)
            traj.append(reply)
        p = 1 / (1 + math.exp(-(skill_per_version * version - size / 5 + 0.3 + (1.5 if job.hint else 0.0))))
        success = rng.random() < p
        done = size if success else rng.randint(0, max(0, size - 1))
        return {"success": success, "end": "success" if success else "wrong_done", "error": None,
                "grade_detail": f"partial={done / size:.2f} done={done}/{size} missing=[] collateral=[] ",
                "n_turns": n_calls, "n_tool_calls": n_calls, "completion_tokens": 12 * n_calls,
                "prompt_tokens": 100 * n_calls, "wall_time_s": 0.1 * n_calls, "n_compactions": n_calls // 6,
                "n_replays": rng.randint(0, 2), "par_turns": 6, "trajectory": traj, "tools": TOOLS,
                "model_calls": {"segments": segments, "n_requests": n_calls, "error": None}}

    return run


def write_fake_release(path, dim: int = 8) -> None:
    """A release-format checkpoint small enough for a test: one bf16 attention tensor and one untouched tensor."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    write_safetensors(path / "model-00001-of-00001.safetensors", {
        "model.llm.layers.0.attn.wq_du.weight": ("BF16", rng.standard_normal((dim, dim)).astype(np.float32)),
        "model.llm.layers.0.mlp.experts": ("F32", rng.standard_normal((4, dim)).astype(np.float32)),
    })
    index = {"weight_map": {k: "model-00001-of-00001.safetensors"
                            for k in ("model.llm.layers.0.attn.wq_du.weight", "model.llm.layers.0.mlp.experts")}}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    (path / "config.json").write_text("{}")


def write_fake_adapter(path, version: int, dim: int = 8, r: int = 2) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(version)
    write_safetensors(path / "adapter_model.safetensors", {
        f"{LORA_MODULE}.lora_A.weight": ("F32", rng.standard_normal((r, dim)).astype(np.float32)),
        f"{LORA_MODULE}.lora_B.weight": ("F32", rng.standard_normal((dim, r)).astype(np.float32) * 0.1),
    })
    (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 2 * r}))


def fake_trainer(cfg, stop, scalars=None, seconds_per_row: float = 0.002, log=print) -> int:
    """The trainer's loop without a model: wait for round n's rows, "train", publish policy version n. Blocking; run
    it in a thread. Returns the rounds it finished. The real one is runs/train/halo_offline_stream.py."""
    done = 0
    while not stop.is_set() and not (cfg.max_rounds and done >= cfg.max_rounds):
        last = serving.latest(cfg.run)
        n = (last["version"] if last else 0) + 1
        got = buffer.build_round(cfg.run, cfg, n, n - 1)
        if got is None:
            time.sleep(0.05)
            continue
        rows, meta = got
        time.sleep(seconds_per_row * len(rows))
        path = cfg.run / "policies" / f"v{n:05d}"
        write_fake_adapter(path, n)
        serving.publish(cfg.run, n, path, round=n, rows=len(rows))
        if scalars:
            scalars.scalars({"trainer/rows": len(rows), "trainer/round": n,
                             "staleness/mean": sum(int(k) * v for k, v in meta["staleness"].items()) / len(rows)}, n)
        log(f"fake trainer: round {n}, {len(rows)} rows -> v{n}")
        done += 1
    return done
