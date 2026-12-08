"""Policy versions on disk and how the inference server picks them up.

The trainer publishes: policies/v00007/ (a PEFT adapter directory) and then one line in policies/manifest.jsonl.
Version 0 is the base model. The watcher (actor side) always jumps to the newest version: it prepares it while the
server keeps answering (fold, no stall), then pauses the gateway, waits for calls in flight, switches, and resumes.

Reload strategies (config `reload`):
  sglang_disk  fold into the release-format copy the server is not reading, then POST /update_weights_from_disk.
               Same engine and flags as the eval (DSpark included). Works for Mini on the box's image: 3.0 s per
               server, answers bit-identical to a restart on the same checkpoint (ops/training-recipe.md, "Box:
               reloads and hourly eval"). The server must have been started with --admin-api-key. For servers in
               containers that mount one model directory (runs/gpus_serve.sh), set extra.sglang_slot to that
               directory: the fold rewrites it in place and the servers reload extra.sglang_model_path ("/model").
               If it fails `reload_failures_to_restart` times the watcher switches to `restart`.
  restart      fold into served/v<version>, restart each server on it. Measured on an RTX 5090 (ops/training-recipe.md,
               "Box: reloads and hourly eval"). One server: every call waits for the restart. Several servers
               with extra.restart_cmd (the GPU box: runs/train/box_serve.py): one at a time, see Restart.roll.
  vllm_lora    POST /v1/load_lora_adapter with a new name per version, then send that name as `model`. No fold and
               sub-second, but UNVERIFIED for Mini and without DSpark (vLLM marks speculative decoding x LoRA
               unsupported), so decode speed and the engine differ from the eval's.
  fake         the dry run's server (fake.py)."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import httpx

MANIFEST = "manifest.jsonl"


def publish(run_dir, version: int, path: str, **info) -> dict:
    """Trainer side: name a finished adapter directory as policy `version`. Appended only after the directory is
    complete, so a reader never sees a half-written policy."""
    entry = {"version": version, "path": os.path.relpath(path, run_dir), "t": time.time(), **info}
    pol = Path(run_dir) / "policies"
    pol.mkdir(parents=True, exist_ok=True)
    with open(pol / MANIFEST, "a") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return {**entry, "path": str(path)}


def policies(run_dir) -> list[dict]:
    p = Path(run_dir) / "policies" / MANIFEST
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            # stored relative to the run directory: the trainer and the rollout side may mount it at different paths
            out.append({**entry, "path": str(Path(run_dir) / entry["path"])})
    return out


def latest(run_dir) -> dict | None:
    ps = policies(run_dir)
    return max(ps, key=lambda e: e["version"]) if ps else None


async def healthy(upstream: str, timeout_s: float, path: str = "/health") -> bool:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=5.0) as c:
        while True:
            try:
                if (await c.get(upstream.rstrip("/") + path)).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                return False
            await asyncio.sleep(min(2.0, max(0.05, timeout_s / 50)))


class Server:
    """The inference server as a child process (strategy `restart`, and the first start when asked)."""

    def __init__(self, cfg):
        self.cfg, self.proc = cfg, None

    async def start(self, model_path: str) -> None:
        gpu = self.cfg.inference
        env = {**os.environ, "MODEL_PATH": model_path, "PORT": self.cfg.upstreams[0].rsplit(":", 1)[-1],
               "MAX_RUNNING": str(gpu["max_running"]), "MEM_FRACTION": str(gpu["mem_fraction"])}
        log = open(self.cfg.run / "server.log", "ab")
        self.proc = subprocess.Popen(self.cfg.serve_cmd, shell=True, env=env, stdout=log, stderr=log, start_new_session=True)
        if not await healthy(self.cfg.upstreams[0], self.cfg.start_timeout_s):
            await self.stop()
            raise RuntimeError(f"server did not become healthy in {self.cfg.start_timeout_s:.0f}s (see server.log)")

    async def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        os.killpg(self.proc.pid, signal.SIGTERM)
        for _ in range(60):
            if self.proc.poll() is not None:
                return
            await asyncio.sleep(0.5)
        os.killpg(self.proc.pid, signal.SIGKILL)


class Reloader:
    def __init__(self, cfg, server: Server | None = None, log=print):
        self.cfg, self.server, self.log = cfg, server, log
        self.served = Path(cfg.served_dir or cfg.run / "served")
        self.slot = 0

    async def prepare(self, entry: dict):
        """Runs while the server answers. Returns what activate needs."""
        return None

    async def activate(self, entry: dict, prepared) -> str | None:
        """Runs with the gateway paused. Returns the model name to send from now on, if it changed."""
        raise NotImplementedError

    async def switch(self, entry: dict, prepared, gateway) -> dict:
        """Move the traffic to `entry`: hold every call, wait for those in flight, activate, release. Returns
        {"drained", "drain_s", "stall_s"} (stall_s: how long calls were held)."""
        t0 = time.monotonic()
        drained = await gateway.pause(self.cfg.drain_timeout_s)
        t1 = time.monotonic()
        try:
            name = await asyncio.wait_for(self.activate(entry, prepared),
                                          self.cfg.reload_timeout_s + self.cfg.start_timeout_s)
        except BaseException:
            gateway.resume()  # the old version keeps serving
            raise
        gateway.resume(entry["version"], name)
        return {"drained": drained, "drain_s": round(t1 - t0, 3), "stall_s": round(time.monotonic() - t0, 3)}

    async def _fold(self, entry: dict) -> str:
        from .fold import fold  # numpy; not needed by the other strategies
        if not self.cfg.base_release:
            raise ValueError("config base_release (the release-format base checkpoint) is not set")
        self.slot ^= 1  # never the directory the server last loaded
        out = self.served / "ab"[self.slot]
        info = await asyncio.to_thread(fold, self.cfg.base_release, entry["path"], out)
        entry["fold_s"] = info["seconds"]
        return str(out)


class FakeReloader(Reloader):
    async def activate(self, entry, prepared):
        async with httpx.AsyncClient(timeout=self.cfg.reload_timeout_s) as c:
            for up in self.cfg.upstreams:
                (await c.post(f"{up}/admin/version", json={"version": entry["version"]})).raise_for_status()


class SGLangDisk(Reloader):
    async def prepare(self, entry):
        slot = self.cfg.extra.get("sglang_slot")
        if not slot:
            return await self._fold(entry)
        # The servers read this directory only when they load: rewriting it under a running server changes nothing
        # until the update (measured). A server that crashes in between restarts on the new weights a moment early.
        from .fold import fold
        info = await asyncio.to_thread(fold, self.cfg.base_release, entry["path"], slot)
        entry["fold_s"] = info["seconds"]
        return self.cfg.extra.get("sglang_model_path", "/model")

    async def activate(self, entry, prepared):
        key = os.environ.get(self.cfg.admin_key_env, "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        body = {"model_path": prepared, "abort_all_requests": False, "weight_version": str(entry["version"])}
        from .gateway import drain_state
        off = drain_state()  # a server marked `off` serves something else for now
        ups = [u for u in self.cfg.upstreams if not off.get(u.rsplit(":", 1)[-1])]
        async with httpx.AsyncClient(timeout=self.cfg.reload_timeout_s) as c:
            replies = await asyncio.gather(*(c.post(f"{up}/update_weights_from_disk", json=body, headers=headers)
                                             for up in ups))  # all servers at once: one stall
            unflushed = []
            for up, r in zip(ups, replies):
                if r.status_code == 200 and (r.json() or {}).get("success", False):
                    continue
                # The server still ran a request the gateway no longer counts (a call its client aborted): it has
                # loaded the new weights but kept its prefix cache. Failing here would leave the gateway stamping the
                # old version on the new weights' answers (box, 2026-12-07), so wait for the flush instead.
                if "Weights were updated" not in r.text:
                    raise RuntimeError(f"update_weights_from_disk: HTTP {r.status_code} {r.text[:300]}")
                unflushed.append(up)
            deadline = time.monotonic() + float(self.cfg.extra.get("flush_wait_s", 45))
            while unflushed and time.monotonic() < deadline:
                await asyncio.sleep(1.0)
                for up in list(unflushed):
                    if (await c.post(f"{up}/flush_cache", headers=headers)).status_code == 200:
                        unflushed.remove(up)
        if unflushed:
            self.log(f"v{entry['version']}: new weights are loaded, but {unflushed} kept the old version's prefix cache "
                     "(requests the server was still running)")


class RestartFailed(RuntimeError):
    def __init__(self, message: str, rolled_back: bool):
        super().__init__(message)
        self.rolled_back = rolled_back  # the server answers again, on the checkpoint it had before


class Restart(Reloader):
    """Fold into served/v<version> (complete before it has that name, never rewritten while a server reads it), then
    restart every server on it. extra.restart_cmd restarts the server behind one upstream: it gets MODEL_PATH, PORT
    and UPSTREAM and exits 0 once the server answers on MODEL_PATH, 1 when that failed and it put the previous
    checkpoint back, anything else when the server's state is unknown (runs/train/box_serve.py). Without it the
    loop's own child server is restarted (own_server). extra.keep_folded (default 2) folded checkpoints are kept,
    19.5 GB each for Mini."""

    async def prepare(self, entry):
        from .fold import fold_version
        if not self.cfg.base_release:
            raise ValueError("config base_release (the release-format base checkpoint) is not set")
        out, info = await asyncio.to_thread(fold_version, self.cfg.base_release, entry["path"], self.served, entry["version"])
        entry["fold_s"] = info["seconds"]
        return str(out)

    async def _restart(self, upstream: str, model_path: str) -> None:
        env = {**os.environ, "MODEL_PATH": model_path, "PORT": upstream.rsplit(":", 1)[-1], "UPSTREAM": upstream}
        with open(self.cfg.run / "server.log", "ab") as log:
            proc = await asyncio.create_subprocess_shell(self.cfg.extra["restart_cmd"], env=env, stdout=log, stderr=log)
            try:
                code = await asyncio.wait_for(proc.wait(), 2 * self.cfg.start_timeout_s)  # a failed start plus its rollback
            except asyncio.TimeoutError:
                proc.kill()
                code = "timeout"
        if code != 0 or not await healthy(upstream, 30.0):
            raise RestartFailed(f"restart of {upstream} on {model_path} failed ({code}); see server.log", code == 1)

    async def activate(self, entry, prepared):
        if self.cfg.extra.get("restart_cmd"):
            await self._restart(self.cfg.upstreams[0], prepared)  # several servers: roll
        elif self.server is not None and len(self.cfg.upstreams) == 1:
            await self.server.stop()
            await self.server.start(prepared)
        else:
            raise RuntimeError("reload: restart needs extra.restart_cmd (restarts the server behind one upstream), "
                               "or the loop's own single server (extra.own_server, one upstream)")

    async def switch(self, entry, prepared, gateway):
        rolling = len(self.cfg.upstreams) > 1 and self.cfg.extra.get("restart_cmd")
        out = await (self.roll(entry, prepared, gateway) if rolling else super().switch(entry, prepared, gateway))
        if not out.get("out_of_rotation"):  # such a server still has the previous checkpoint mounted
            from .fold import prune
            prune(self.served, int(self.cfg.extra.get("keep_folded", 2)), protect=[prepared])
        return out

    async def roll(self, entry, prepared, gateway) -> dict:
        """Several servers, one restart at a time, while rollouts continue on the others. The gateway has one gate and
        one version for all servers, so nothing is held per server; instead a server leaves the gateway's routing
        table while it restarts, and the traffic changes version in one step:
          1. hold calls until those in flight end; route server 0's episodes to server 1; release      (seconds)
          2. restart server 0 on the new checkpoint; the others keep serving the old version           (minutes)
          3. hold calls until those in flight end; route everything to server 0; release as the new version
          4. restart the other servers one at a time; each takes its episodes back when it answers
        Every call is answered by the version it is stamped with. The price: an episode that moves re-prefills its
        context on the other server, and that server carries two servers' episodes meanwhile.
        If server 0 does not come up, the swap fails and nothing changed once restart_cmd has put its old checkpoint
        back. A later server that does not come up stays out of the table (its episodes stay on server 0) until the
        next swap restarts it."""
        ups, route = self.cfg.upstreams, gateway.upstreams
        t0 = time.monotonic()
        drained = await gateway.pause(self.cfg.drain_timeout_s)
        route[0] = ups[1]
        gateway.resume()
        t1 = time.monotonic()
        try:
            await self._restart(ups[0], prepared)
        except RestartFailed as e:
            if e.rolled_back:  # it serves the version the gateway still stamps
                route[0] = ups[0]
            raise
        t2 = time.monotonic()
        drained = await gateway.pause(self.cfg.drain_timeout_s) and drained
        route[:] = [ups[0]] * len(ups)
        gateway.resume(entry["version"])
        t3 = time.monotonic()
        out = []
        for i in range(1, len(ups)):
            try:
                await self._restart(ups[i], prepared)
                route[i] = ups[i]
            except RestartFailed as e:
                out.append(ups[i])
                self.log(f"v{entry['version']}: {e}; {ups[i]} is out of rotation, its episodes run on {ups[0]}")
        return {"drained": drained, "drain_s": round(t1 - t0 + t3 - t2, 3), "stall_s": round(t1 - t0 + t3 - t2, 3),
                "roll_s": round(time.monotonic() - t0, 3), "out_of_rotation": out}


class VLLMLora(Reloader):
    async def prepare(self, entry):
        export = self.cfg.extra.get("adapter_export_cmd")  # e.g. Halo's `halo run export-engine-adapter {src} {dst}`
        if not export:
            return entry["path"]
        dst = str(self.served / f"lora-v{entry['version']:05d}")
        proc = await asyncio.create_subprocess_shell(export.format(src=entry["path"], dst=dst))
        if await asyncio.wait_for(proc.wait(), self.cfg.reload_timeout_s) != 0:
            raise RuntimeError(f"adapter export failed: {export}")
        return dst

    async def activate(self, entry, prepared):
        name = f"policy-v{entry['version']}"
        async with httpx.AsyncClient(timeout=self.cfg.reload_timeout_s) as c:
            for up in self.cfg.upstreams:
                r = await c.post(f"{up}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": prepared})
                if r.status_code != 200:
                    raise RuntimeError(f"load_lora_adapter: HTTP {r.status_code} {r.text[:300]}")
                old = f"policy-v{entry['version'] - 2}"
                await c.post(f"{up}/v1/unload_lora_adapter", json={"lora_name": old})  # absent: ignored
        return name


RELOADERS = {"fake": FakeReloader, "sglang_disk": SGLangDisk, "restart": Restart, "vllm_lora": VLLMLora}


class Watcher:
    """Keeps the served policy at the newest published version."""

    def __init__(self, cfg, gateway, server: Server | None = None, log=print):
        self.cfg, self.gateway, self.server, self.log = cfg, gateway, server, log
        self.reloader = RELOADERS[cfg.reload](cfg, server, log)
        self.failures, self.swaps = 0, []

    async def swap(self, entry: dict) -> bool:
        t0 = time.monotonic()
        try:
            prepared = await asyncio.wait_for(self.reloader.prepare(entry), self.cfg.reload_timeout_s)
            t1 = time.monotonic()
            switched = await self.reloader.switch(entry, prepared, self.gateway)
        except Exception as e:
            self.failures += 1
            self.log(f"reload of v{entry['version']} failed ({self.failures}): {type(e).__name__}: {e}")
            if self.failures >= self.cfg.reload_failures_to_restart and not isinstance(self.reloader, (Restart, FakeReloader)) \
                    and (self.server is not None or self.cfg.extra.get("restart_cmd")):
                self.log("switching the reload strategy to restart")
                self.reloader = Restart(self.cfg, self.server, self.log)
            return False
        self.swaps.append({"version": entry["version"], "prepare_s": round(t1 - t0, 3), **switched,
                           "lag_s": round(time.time() - entry["t"], 3)})
        self.log(f"serving v{entry['version']}: {self.swaps[-1]}")
        return True

    async def run(self, stop: asyncio.Event, poll_s: float = 5.0) -> None:
        gap, last = float(self.cfg.extra.get("min_swap_interval_s", 0)), -1e18
        while not stop.is_set():
            entry = latest(self.cfg.run)
            # a swap flushes the server's prefix cache, so it may be worth skipping versions (min_swap_interval_s)
            if entry and entry["version"] > self.gateway.version and time.monotonic() - last >= gap:
                last = time.monotonic()
                if not await self.swap(entry):
                    await asyncio.sleep(min(60.0, poll_s * 2 ** min(self.failures, 4)))
            try:
                await asyncio.wait_for(stop.wait(), poll_s)
            except asyncio.TimeoutError:
                pass
