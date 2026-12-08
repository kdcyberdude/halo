"""Rollouts: keeps `episodes` pi episodes running against the gateway, stores each one, feeds the curriculum.
Each rollout uses eval.run_task with Pi, Playwright and an empty Browser Recall store that learns from the task's
browser requests as they happen."""
from __future__ import annotations

import asyncio
import time
import traceback
import zlib
from collections import defaultdict
from types import SimpleNamespace

from .buffer import EpisodeStore
from .curriculum import Curriculum, Job


def to_record(job: Job, row: dict, calls: list[dict], version: int) -> tuple[dict, dict | None]:
    """An eval row -> (index record, payload or None)."""
    err = row.get("error") or ""
    infra = bool(err) and (err.startswith("model call failed") or err.startswith("actor:") or not row.get("n_turns"))
    mc = row.get("model_calls") or {}
    traj = row.get("trajectory") or []
    versions = [c["version"] for c in calls] or [version]
    task = job.task
    rec = {"eid": job.eid, "group": job.group, "task_id": task.task_id, "template_id": task.template_id,
           "site": task.site, "seed": task.seed, "condition": job.condition, "sample": job.sample, "level": job.level,
           "size": job.size, "hint": job.hint, "success": bool(row.get("success")), "end": row.get("end") or "error",
           "grade_detail": row.get("grade_detail") or "", "n_turns": row.get("n_turns") or 0,
           "n_tool_calls": row.get("n_tool_calls") or 0, "gen_tokens": row.get("completion_tokens") or 0,
           "n_tool_errors": sum(1 for m in traj if m.get("role") == "tool" and str(m.get("content")).startswith("error:")),
           "par_turns": row.get("par_turns"), "n_compactions": row.get("n_compactions") or 0,
           "n_replays": row.get("n_replays") or 0, "loop_stop": row.get("end") == "loop",
           "wall_time_s": row.get("wall_time_s") or 0.0, "prompt_tokens": row.get("prompt_tokens") or 0,
           "completion_tokens": row.get("completion_tokens") or 0, "v_min": min(versions), "v_max": max(versions),
           "n_calls": mc.get("n_requests") or 0, "error": err[:300] if infra else None, "t": time.time()}
    if infra or mc.get("error") or not mc.get("segments"):
        return rec, None
    return rec, {"segments": mc["segments"], "n_requests": mc.get("n_requests"), "tools": row.get("tools"), "calls": calls,
                 "harness_rev": row.get("harness_rev"), "live_recall": (row.get("harness") or {}).get("live_recall")}


class Actor:
    def __init__(self, cfg, store: EpisodeStore, curriculum: Curriculum, gateway, episode_fn, on_group=None, log=print):
        """episode_fn(job, base_url) -> eval row (awaitable). on_group(records) is called when a group is complete."""
        self.cfg, self.store, self.curriculum, self.gateway = cfg, store, curriculum, gateway
        self.episode_fn, self.on_group, self.log = episode_fn, on_group, log
        self.lock = asyncio.Lock()
        self.groups: dict[str, list[dict]] = defaultdict(list)
        self.n_done = 0

    async def _one(self, job: Job) -> None:
        try:
            row = await asyncio.wait_for(self.episode_fn(job, self.gateway.url(job.eid)),
                                         self.cfg.episode_timeout_s + 300)
        except Exception as e:  # the harness has its own timeout; this is the backstop for a hung episode
            traceback.print_exc()
            row = {"error": f"actor: {type(e).__name__}: {e}"}
        rec, payload = to_record(job, row, self.gateway.pop(job.eid), self.gateway.version)
        await asyncio.to_thread(self.store.add, rec, payload)
        self.n_done += 1
        group = self.groups[job.group]
        group.append(rec)
        if len(group) == self.cfg.samples:
            del self.groups[job.group]
            async with self.lock:
                self.curriculum.record_group(group)
            if self.on_group:
                self.on_group(group)

    async def run(self, stop: asyncio.Event) -> None:
        running: set[asyncio.Task] = set()
        queue: list[Job] = []
        while not stop.is_set():
            while len(running) < self.cfg.n_episodes and not stop.is_set():
                if not queue:
                    async with self.lock:  # generating an instance takes about a second: off the loop
                        queue = await asyncio.to_thread(self.curriculum.next_jobs)
                running.add(asyncio.create_task(self._one(queue.pop(0))))
            done, running = await asyncio.wait(running, timeout=2.0, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception():
                    self.log(f"episode task failed: {t.exception()!r}")
        for t in running:
            t.cancel()
        await asyncio.gather(*running, return_exceptions=True)


# ---------------------------------------------------------------------- the real episode (frozen harness)
def make_real_task(template_id: str, seed: int):
    from ..datagen import assert_train
    from ..tasks.generate import TEMPLATES, make_task

    try:
        task = make_task(TEMPLATES[template_id], seed, 0)
    except Exception:  # generate() skips an instance its sampler cannot build at this seed; so do we
        return None
    assert_train(task.template_id, task.split)
    return task


class RealEpisodes:
    """eval.run_task on the pi harness. start() refuses to run pi's bash unsandboxed, as the eval does."""

    def __init__(self, cfg):
        self.cfg, self.pool, self.shots = cfg, None, False

    async def start(self, base_url: str) -> None:
        from ..harness import pi_agent
        from ..harness.browser import BrowserPool

        if pi_agent.sandbox_mode() == "none" and not self.cfg.extra.get("allow_unsandboxed"):
            raise SystemExit("pi's bash has no sandbox here; RecallBench v3 episodes refuse to run unsandboxed")
        self.shots = await pi_agent.server_takes_images(base_url, self.cfg.model, "LOCAL_API_KEY")
        pool = BrowserPool()
        if self.cfg.live_recall and pool.recall_backend != "browser_recall":
            raise SystemExit("Live RL rollouts require the browser-recall daemon")
        self.pool = await pool.start()

    async def stop(self) -> None:
        from ..harness import pi_agent

        if self.pool is not None:
            await self.pool.stop()
        await pi_agent.stop_episode_server()

    async def __call__(self, job: Job, base_url: str) -> dict:
        from ..eval import run_task

        seed = zlib.crc32(f"{self.cfg.seed}|{job.group}|{job.sample}".encode()) & 0x7FFFFFFF
        args = SimpleNamespace(model=self.cfg.model, base_url=base_url, temperature=self.cfg.temperature, seed=seed,
                               sample_seed=seed, max_turns=0, max_tokens=None,
                               episode_timeout=self.cfg.episode_timeout_s, harness="pi", pi_screenshots=self.shots,
                               pi_browser=None, api_key_env="LOCAL_API_KEY", extra_body=None, provider=None,
                               reasoning_effort=self.cfg.reasoning_effort, pi_keep_dir=None,
                               live_recall=self.cfg.live_recall)
        return await run_task(job.task, "task", self.pool, None, args)
