"""Collect teacher episodes on TRAIN tasks with the eval harness (eval.run_task), appending eval-format rows.

  uv run python -m recall_agent.datagen.collect --teacher deepseek-flash --seeds 100-199 --samples 2 \
      --temperature 0.8 --concurrency 8

Resumable: rows already in the output file (task_id, condition, sample, bench_rev, harness_rev) are skipped, except rows
that failed on a model/API error. bench_rev is the task's benchmark revision (tasks.BENCH_REV) and harness_rev the
harness revision (eval.harness_rev: system prompt, tools, settings); both read as "" for rows written before they
existed. So a task whose generation or grading changed, or a run under another harness, is collected again. Output: data/raw/<teacher>.jsonl (eval row
+ teacher, provider, sample, temperature, cost_usd).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from types import SimpleNamespace

from openai import AsyncOpenAI

from ..eval import harness_rev, run_task
from ..harness.browser import BrowserPool
from ..tasks import bench_rev, generate
from . import DATA_DIR, assert_train, load_env

PROVIDERS = {"nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
             "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
             # self-rollouts against a local vLLM (served-model-name given as --teacher); key can be any non-empty value
             "local": (os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8000/v1"), "LOCAL_API_KEY")}
# alias -> (provider, model, $/1M prompt, $/1M completion). Nebius prices from /v1/models?verbose=true (2026-12-04);
# Mistral's are list prices (approximate). Cost ignores cache-read discounts, so it is an upper bound.
TEACHERS = {
    "deepseek-flash": ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017", 0.30, 1.20),
    "glm-5.3": ("nebius", "zai-org/GLM-5.3", 1.40, 4.40),
    "kimi-k3": ("nebius", "moonshotai/Kimi-K3", 3.00, 15.00),
    "qwen3-30b": ("nebius", "Qwen/Qwen3-30B-A3B-Instruct-2507", 0.10, 0.30),
    "gpt-oss-120b": ("nebius", "openai/gpt-oss-120b", 0.15, 0.60),
    "mistral-medium": ("mistral", "mistral-medium-latest", 0.40, 2.00),
    "mistral-large": ("mistral", "mistral-large-latest", 0.50, 1.50),
}


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def raw_path(teacher: str, tag: str = ""):
    return DATA_DIR / "raw" / f"{teacher.replace('/', '_')}{'_' + tag if tag else ''}.jsonl"


def done_keys(path) -> set[tuple]:
    keys = set()
    if path.exists():
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if not (r.get("error") or "").startswith("model call failed"):
                    keys.add((r["task_id"], r["condition"], r["sample"], r.get("bench_rev", ""), r.get("harness_rev", "")))
    return keys


def job_key(task, cond: str, k: int, harness: str = "python", screenshots: bool = False) -> tuple:
    return task.task_id, cond, k, bench_rev(task.version), harness_rev(harness, screenshots)


class _ExtraBody:
    """Wraps an AsyncOpenAI client so every chat.completions.create also sends `extra_body` (run_task can't pass it)."""

    def __init__(self, client: AsyncOpenAI, extra: dict):
        self._c, self._extra = client, extra
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kw):
        kw["extra_body"] = {**self._extra, **(kw.get("extra_body") or {})}
        return await self._c.chat.completions.create(**kw)


def jobs_for(args) -> list[tuple]:
    conds = ["cold", "warm"] if args.condition == "both" else [args.condition]
    tmpl = [t for t in args.templates.split(",") if t] if args.templates else []
    pairs = []
    for seed in parse_seeds(args.seeds):
        for task in generate("train", seed, version=None if getattr(args, "version", -1) < 0 else args.version):
            assert_train(task.template_id, task.split)
            if not tmpl or any(task.template_id.startswith(p) for p in tmpl):
                pairs += [(task, c) for c in conds]
    random.Random(args.shuffle_seed).shuffle(pairs)  # --limit then spreads over templates; a task's samples stay together
    jobs = [(t, c, k) for t, c in pairs for k in range(args.samples)]
    return jobs[: args.limit] if args.limit else jobs


async def collect(args) -> list[dict]:
    load_env()
    provider, model, p_in, p_out = TEACHERS.get(args.teacher, (args.provider, args.teacher, 0.0, 0.0))
    base_url, key_env = PROVIDERS[provider]
    if not os.environ.get(key_env):
        raise SystemExit(f"{key_env} is not set (looked in the environment and {DATA_DIR.parent / '.env'})")
    out = raw_path(args.teacher, args.tag)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_keys(out)
    harness = getattr(args, "harness", "python")
    shots = False
    if harness == "pi":  # pi offers the screenshot tool when the server takes images (as eval does by default)
        from ..harness import pi_agent
        shots = await pi_agent.server_takes_images(base_url, model, key_env)
    jobs = [j for j in jobs_for(args) if job_key(*j, harness=harness, screenshots=shots) not in skip]
    print(f"teacher={args.teacher} ({provider}:{model}) jobs={len(jobs)} skipped_done={len(skip)} -> {out}", flush=True)
    client = AsyncOpenAI(base_url=base_url, api_key=os.environ[key_env], timeout=180, max_retries=2)
    if args.extra_body:
        client = _ExtraBody(client, json.loads(args.extra_body))
    pool = await BrowserPool().start()
    sem = asyncio.Semaphore(args.concurrency)
    rows, spent, t_start = [], 0.0, time.monotonic()
    fh = open(out, "a")

    async def one(task, cond, k):
        nonlocal spent
        if spent >= args.budget:
            return
        # per-sample model seed for diversity; Mistral takes `random_seed`, not `seed`
        ra = SimpleNamespace(model=model, temperature=args.temperature, seed=None if provider == "mistral" else k,
                             max_turns=args.max_turns, episode_timeout=args.episode_timeout,
                             harness=harness, base_url=base_url, api_key_env=key_env,  # these four: --harness pi
                             extra_body=json.loads(args.extra_body) if harness == "pi" and args.extra_body else None,
                             pi_screenshots=shots)
        async with sem:
            if spent >= args.budget:
                return
            row = await run_task(task, cond, pool, client, ra)
        cost = (row["prompt_tokens"] * p_in + row["completion_tokens"] * p_out) / 1e6
        spent += cost
        row.update(teacher=args.teacher, provider=provider, sample=k, temperature=args.temperature, cost_usd=round(cost, 6))
        rows.append(row)
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print(f"[{len(rows)}/{len(jobs)}] {cond:4} s{k} {task.task_id:42} ok={row['success']!s:5} calls={row['n_tool_calls']:2} "
              f"replays={row['n_replays']} tok={row['prompt_tokens'] + row['completion_tokens']:6} ${spent:.3f}"
              + (f" err={row['error'][:70]}" if row["error"] else ""), flush=True)

    try:
        await asyncio.gather(*(one(*j) for j in jobs))
    finally:
        fh.close()
        await pool.stop()
    n = len(rows)
    if n:
        ok = sum(r["success"] for r in rows)
        print(f"done: {n} episodes, success {ok}/{n} = {ok / n:.2f}, mean calls "
              f"{sum(r['n_tool_calls'] for r in rows) / n:.1f}, mean tokens "
              f"{sum(r['prompt_tokens'] + r['completion_tokens'] for r in rows) / n:.0f}, cost ${spent:.3f}, "
              f"{time.monotonic() - t_start:.0f}s" + (" (budget reached)" if spent >= args.budget else ""))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m recall_agent.datagen.collect")
    p.add_argument("--teacher", required=True, help=f"alias ({', '.join(TEACHERS)}) or a raw model id with --provider")
    p.add_argument("--provider", default="nebius", choices=list(PROVIDERS))
    p.add_argument("--seeds", default="100-199", help="task seeds, e.g. 100-199 or 100,105-110 (train split only)")
    p.add_argument("--condition", default="both", choices=["cold", "warm", "both"])
    p.add_argument("--samples", type=int, default=1, help="episodes per (task, condition); >=2 for GRPO groups")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--templates", default="", help="comma-separated template id prefixes to keep")
    p.add_argument("--limit", type=int, default=0, help="at most N episodes (after a seeded shuffle)")
    p.add_argument("--shuffle-seed", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-turns", type=int, default=0, help="0 = each task's turn budget, as in the eval")
    p.add_argument("--version", type=int, default=-1, help="task version: 0, 1, or -1 for all")
    p.add_argument("--episode-timeout", type=float, default=600)
    p.add_argument("--budget", type=float, default=5.0, help="stop starting episodes after this many USD (est.)")
    p.add_argument("--extra-body", default="", help="JSON merged into every request, e.g. provider thinking switches")
    p.add_argument("--tag", default="", help="suffix for the output file (data/raw/<teacher>_<tag>.jsonl)")
    p.add_argument("--harness", default="python", choices=["python", "pi"], help="agent loop, as eval --harness "
                   "(pi: --extra-body goes into pi's samplingParams, merged into every request body)")
    asyncio.run(collect(p.parse_args(argv)))


if __name__ == "__main__":
    main()
