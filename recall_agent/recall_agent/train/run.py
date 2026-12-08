"""One command for the whole loop.

  uv run --no-sync python -m recall_agent.train.run --dry-run                 # CPU, fake server/episodes/trainer
  uv run --no-sync python -m recall_agent.train.run --config runs/train/configs/loop.yaml

Roles: `all` runs rollouts and supervises the trainer process (cfg.trainer_cmd) on the same machine; `actor` runs
rollouts only (the trainer runs elsewhere on the same run directory). Restarting the command resumes: episodes,
rounds, policies and the curriculum are read back from the run directory."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import statistics
import time
from collections import defaultdict

import httpx

from . import serving
from .actor import Actor, RealEpisodes, make_real_task
from .buffer import EpisodeStore
from .config import Config, load
from .curriculum import Curriculum, load_hints, train_templates
from .gateway import Gateway
from .reward import episode_reward
from .tb import Scalars

RECENT = 100  # episodes behind every dashboard mean


def dashboard(index: list[dict], cfg) -> dict:
    """The rollout scalars, over the last RECENT episodes that produced a result."""
    eps = [e for e in index if not e["error"]][-RECENT:]
    out = {"episode/infra_error_share": sum(bool(e["error"]) for e in index[-RECENT:]) / max(1, len(index[-RECENT:]))}
    if not eps:
        return out
    plain = [e for e in eps if not e["hint"]]
    rewards = [episode_reward(e, cfg) for e in eps]
    out.update({"reward/mean": statistics.fmean(rewards), "reward/std": statistics.pstdev(rewards)})

    def rate(xs):
        return sum(bool(e["success"]) for e in xs) / len(xs) if xs else None

    out["solve/all"] = rate(plain)
    out["solve/hinted"] = rate([e for e in eps if e["hint"]])
    for cond in cfg.conditions:
        out[f"solve/{cond}"] = rate([e for e in plain if e["condition"] == cond])
    sites = defaultdict(list)
    for e in plain:
        sites[e["site"]].append(e)
    for site, xs in sites.items():
        out[f"solve_site/{site}"] = rate(xs)
    for tag, key in (("tool_calls", "n_tool_calls"), ("turns", "n_turns"), ("gen_tokens", "gen_tokens"),
                     ("prompt_tokens", "prompt_tokens"), ("wall_s", "wall_time_s"), ("compactions", "n_compactions"),
                     ("replays", "n_replays"), ("size", "size")):
        out[f"episode/{tag}"] = statistics.fmean(e[key] or 0 for e in eps)
        for cond in cfg.conditions:
            xs = [e[key] or 0 for e in eps if e["condition"] == cond]
            if xs and tag in ("tool_calls", "turns", "replays"):
                out[f"episode_{cond}/{tag}"] = statistics.fmean(xs)
    wins = [e for e in eps if e["success"]]
    if wins:  # the efficiency the reward pays for, on solved episodes only (failures end early or late for other reasons)
        out["episode_solved/tool_calls"] = statistics.fmean(e["n_tool_calls"] for e in wins)
        out["episode_solved/gen_tokens"] = statistics.fmean(e["gen_tokens"] for e in wins)
    out["episode/loop_stop_share"] = sum(bool(e["loop_stop"]) for e in eps) / len(eps)
    return out


async def supervise_trainer(cfg: Config, stop: asyncio.Event, log=print) -> None:
    """Run cfg.trainer_cmd; restart it when it dies (it resumes from the newest published policy). Exit code 0 means
    it finished its rounds."""
    env = {**os.environ, "RUN_DIR": str(cfg.run.resolve()), "LOOP_CONFIG": str((cfg.run / "config.json").resolve()),
           "TRAINER_GPU": cfg.trainer_gpu}
    restarts = 0
    while not stop.is_set():
        with open(cfg.run / "trainer.log", "ab") as out:
            proc = await asyncio.create_subprocess_shell(cfg.trainer_cmd, env=env, stdout=out, stderr=out,
                                                         start_new_session=True)
            waiter = asyncio.create_task(proc.wait())
            stopper = asyncio.create_task(stop.wait())
            await asyncio.wait([waiter, stopper], return_when=asyncio.FIRST_COMPLETED)
            stopper.cancel()
            if not waiter.done():
                os.killpg(proc.pid, signal.SIGTERM)
                await asyncio.wait([waiter], timeout=120)
                return
        if proc.returncode == 0:
            log("trainer finished")
            return
        if proc.returncode == 75:  # ROUNDS_PER_PROCESS reached: a planned restart, not a failure
            continue
        restarts += 1
        log(f"trainer exited with {proc.returncode} (restart {restarts}/{cfg.trainer_restarts}); see trainer.log")
        if restarts > cfg.trainer_restarts:
            stop.set()
            raise RuntimeError("trainer keeps dying; stopping the loop")
        await asyncio.sleep(min(300.0, 15.0 * restarts))


async def loop(cfg: Config, *, dry_run: bool = False, role: str = "all", metrics_every_s: float = 30.0, log=print) -> dict:
    cfg.run.mkdir(parents=True, exist_ok=True)
    config_file = cfg.run / "config.json"
    episode_file = cfg.run / "episodes.jsonl"
    if not dry_run:
        if cfg.conditions != ("task",) or not cfg.live_recall:
            raise SystemExit("New rollouts require the single task setup with live recall.")
        if episode_file.exists() and episode_file.stat().st_size:
            previous = json.loads(config_file.read_text()) if config_file.exists() else {}
            if previous.get("conditions") != ["task"] or previous.get("live_recall") is not True:
                raise SystemExit("This run contains episodes from a different task setup. Use a new run directory.")
    config_file.write_text(cfg.to_json())
    scalars = Scalars(cfg.run / "tb" / "loop")
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            asyncio.get_running_loop().add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    t_start, published_at_start = time.monotonic(), len(serving.policies(cfg.run))
    fake_server = server = episodes = http = None
    gateway = Gateway(cfg.upstream, port=cfg.gateway_port, request_timeout_s=cfg.request_timeout_s,
                      gate_timeout_s=cfg.gate_timeout_s)
    jobs: list[asyncio.Task] = []
    try:
        if dry_run:
            from . import fake
            fake_server = fake.FakeServer(int(cfg.upstream.rsplit(":", 1)[-1]))
            await fake_server.start()
            http = httpx.AsyncClient(timeout=cfg.request_timeout_s)
            templates = [f"{site}.v3.fake_{i}" for site in ("shop", "forge", "mail") for i in range(2)]
            make, episode_fn = fake.make_fake_task, fake.fake_episodes(http)
        else:
            if cfg.extra.get("own_server"):
                server = serving.Server(cfg)
                await server.start(cfg.base_release)
            else:
                for up in cfg.upstreams:
                    if not await serving.healthy(up, cfg.start_timeout_s):
                        raise SystemExit(f"no inference server at {up}")
            templates, make = train_templates(cfg.pool_file, cfg.test_pool_file), make_real_task
            episodes = episode_fn = RealEpisodes(cfg)
        await gateway.start()
        watcher = serving.Watcher(cfg, gateway, server, log=log)
        entry = serving.latest(cfg.run)
        if entry:  # a resumed run: serve the newest policy before the first episode
            await watcher.swap(entry)
        if episodes is not None:
            await episodes.start(gateway.url("probe"))
        store = EpisodeStore(cfg.run)
        curriculum = Curriculum(cfg, templates, make, cfg.run / "curriculum.json", load_hints(cfg.hints_file))
        actor = Actor(cfg, store, curriculum, gateway, episode_fn, log=log)

        async def metrics():
            last_t, last = time.monotonic(), dict(gateway.stats)
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), metrics_every_s)
                except asyncio.TimeoutError:
                    pass
                index = await asyncio.to_thread(store.index)
                now, cur = time.monotonic(), dict(gateway.stats)
                dt = max(1e-6, now - last_t)
                newest = serving.latest(cfg.run)
                values = dashboard(index, cfg)
                values.update({
                    "curriculum/level": curriculum.level, "curriculum/rolling_solve": curriculum.rolling(),
                    "curriculum/hint_queue": len(curriculum.hint_queue), "curriculum/seeds_used": curriculum.cursor - cfg.seed_start,
                    "policy/serving": gateway.version, "policy/published": newest["version"] if newest else 0,
                    "policy/lag_versions": (newest["version"] if newest else 0) - gateway.version,
                    "policy/reload_failures": watcher.failures,
                    "throughput/calls_per_s": (cur.get("calls", 0) - last.get("calls", 0)) / dt,
                    "throughput/completion_tok_per_s": (cur.get("completion_tokens", 0) - last.get("completion_tokens", 0)) / dt,
                    "throughput/prompt_tok_per_s": (cur.get("prompt_tokens", 0) - last.get("prompt_tokens", 0)) / dt,
                    "throughput/episodes_per_h": actor.n_done / max(1e-6, now - t_start) * 3600,
                    "gateway/inflight": gateway.inflight, "gateway/gate_waits": cur.get("gate_waits", 0),
                    "gateway/errors": cur.get("upstream_errors", 0) + cur.get("http_errors", 0) + cur.get("gate_timeouts", 0),
                })
                if watcher.swaps:
                    values.update({f"policy/{k}": watcher.swaps[-1][k] for k in ("stall_s", "prepare_s", "lag_s")})
                scalars.scalars(values, len(index))
                last_t, last = now, cur

        async def limits():
            while not stop.is_set():
                newest = serving.latest(cfg.run)
                rounds = len(serving.policies(cfg.run)) - published_at_start
                if cfg.max_rounds and rounds >= cfg.max_rounds and newest and gateway.version >= newest["version"]:
                    stop.set()
                if cfg.max_minutes and time.monotonic() - t_start > cfg.max_minutes * 60:
                    stop.set()
                await asyncio.sleep(0.05 if dry_run else 5.0)

        async def sync():
            """Two machines: a command that pushes episodes to, and pulls policies from, where the trainer runs."""
            while not stop.is_set():
                proc = await asyncio.create_subprocess_shell(cfg.extra["sync_cmd"], env={**os.environ, "RUN_DIR": str(cfg.run.resolve())})
                try:
                    if await asyncio.wait_for(proc.wait(), 600) != 0:
                        log("sync_cmd failed")
                except asyncio.TimeoutError:
                    proc.kill()
                    log("sync_cmd timed out")
                try:
                    await asyncio.wait_for(stop.wait(), float(cfg.extra.get("sync_every_s", 60)))
                except asyncio.TimeoutError:
                    pass

        jobs = [asyncio.create_task(x) for x in (actor.run(stop), watcher.run(stop, 0.05 if dry_run else 5.0),
                                                 metrics(), limits())]
        if cfg.extra.get("sync_cmd"):
            jobs.append(asyncio.create_task(sync()))
        if dry_run:
            import threading
            halt = threading.Event()
            trainer = asyncio.create_task(asyncio.to_thread(fake.fake_trainer, cfg, halt, Scalars(cfg.run / "tb" / "trainer", "trainer"), log=log))
            jobs.append(trainer)
        elif role == "all":
            jobs.append(asyncio.create_task(supervise_trainer(cfg, stop, log)))
        done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_EXCEPTION)
        stop.set()
        if dry_run:
            halt.set()
        await asyncio.gather(*jobs, return_exceptions=True)
        for t in done:
            if t.exception():
                raise t.exception()
        index = store.index()
        return {"episodes": len(index), "groups": len({e["group"] for e in index}),
                "published": [p["version"] for p in serving.policies(cfg.run)], "serving": gateway.version,
                "swaps": watcher.swaps, "level": curriculum.level, "gateway": dict(gateway.stats),
                "server_calls": fake_server.n_calls if fake_server else None}
    finally:
        stop.set()
        for t in jobs:
            t.cancel()
        if episodes is not None:
            await episodes.stop()
        await gateway.stop()
        if http is not None:
            await http.aclose()
        if fake_server is not None:
            await fake_server.stop()
        if server is not None:
            await server.stop()
        scalars.close()


DRY = dict(reload="fake", samples=3, episodes=6, min_rows=6, rows_per_round=24, rows_per_episode=2, max_rounds=3,
           window=6, candidates=3, row_cap=100000, episode_timeout_s=30.0, request_timeout_s=10.0, gate_timeout_s=10.0,
           drain_timeout_s=10.0, reload_timeout_s=10.0, wait_rows_s=60.0, max_minutes=3.0)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(prog="python -m recall_agent.train.run")
    p.add_argument("--config")
    p.add_argument("--dry-run", action="store_true", help="CPU only: fake model server, fake episodes, fake trainer")
    p.add_argument("--role", default="all", choices=["all", "actor"])
    p.add_argument("--run-dir")
    p.add_argument("--max-rounds", type=int)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--upstream")
    p.add_argument("--gateway-port", type=int)
    a = p.parse_args(argv)
    over = dict(run_dir=a.run_dir, max_rounds=a.max_rounds, max_minutes=a.max_minutes, upstream=a.upstream,
                gateway_port=a.gateway_port)
    if a.dry_run:
        over = {**DRY, "run_dir": "runs/train/dry-run", "upstream": "http://127.0.0.1:8791", **{k: v for k, v in over.items() if v is not None}}
    cfg = load(a.config, **over)
    out = asyncio.run(loop(cfg, dry_run=a.dry_run, role=a.role, metrics_every_s=0.3 if a.dry_run else 30.0))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
