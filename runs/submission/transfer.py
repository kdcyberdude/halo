"""Score a served Inkling model on the frozen RecallBench v3.1 transfer cases."""

import argparse
import asyncio
import hashlib
import json
import logging
import multiprocessing
import os
import statistics
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from recall_agent.eval import harness_rev, run_task
from recall_agent.harness import pi_agent
from recall_agent.harness.browser import BrowserPool
from recall_agent.tasks.generate import TEMPLATES, make_task

logger = logging.getLogger(__name__)
MANIFEST = Path(__file__).with_name("transfer-31.txt")
DIGEST = "a406864c705e9c9aceb7fc4e7aa92ccedce9ee3b92c990bccbdc2ce1af6b4e84"
HARNESS = "238e36c2eea1"


def cases(manifest=MANIFEST):
    if manifest.resolve() == MANIFEST.resolve() and hashlib.sha256(manifest.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Transfer manifest changed")
    tasks = manifest.read_text().split()
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Expected a nonempty list of distinct cases")
    for case in tasks:
        name, world, index = case.split(":")
        template = TEMPLATES.get(name)
        if not template or template.version != 3 or template.split != "test":
            raise ValueError(f"Expected a v3.1 test workflow in {case}")
        if not all(value.isdecimal() and str(int(value)) == value for value in (world, index)):
            raise ValueError(f"Invalid world or instance index in {case}")
    return tasks


def check_row(row, case):
    if not (
        row["task_id"] == case
        and row["split"] == "test"
        and row["bench_rev"] == "v3.1"
        and row["harness_rev"] == HARNESS
        and row["condition"] == "task"
        and row["harness"]["live_recall"]
        and row["n_cards_preloaded"] == 0
        and row["grade_detail"]
        and row["end"] not in (None, "error", "infra_error")
        and type(row["success"]) is bool
        and row["success"] == (row["end"] == "success")
        and not row["model_calls"]["error"]
    ):
        raise ValueError(f"Invalid or ungraded episode {case}. Check the saved result before rerunning.")


async def episode(case, sample_seed, options):
    template, world, index = case.split(":")
    task = make_task(TEMPLATES[template], int(world), int(index))
    folder = options.out / str(sample_seed) / case
    folder.mkdir(parents=True)
    args = argparse.Namespace(
        model=options.model,
        base_url=options.base_url,
        harness="pi",
        reasoning_effort="off",
        seed=task.seed,
        sample_seed=sample_seed,
        temperature=1.0,
        max_turns=0,
        episode_timeout=3600,
        live_recall=True,
        pi_screenshots=False,
        pi_browser="playwright",
        pi_keep_dir=str(folder),
    )
    pool = await BrowserPool().start()
    try:
        # Pi talks to the server directly. No Python model client is used.
        row = await run_task(task, "task", pool, None, args)
    finally:
        await pool.stop()
        await pi_agent.stop_episode_server()
    row["sample_seed"] = sample_seed
    (folder / "results.jsonl").write_text(json.dumps(row) + "\n")
    check_row(row, case)
    (requests,) = folder.glob("*/requests.jsonl")
    check_sampling(requests, sample_seed, options.model)
    logger.info("%d %s %s", sample_seed, case, row["end"])
    return row["success"]


def evaluate(job):
    return asyncio.run(episode(*job))


def check_sampling(requests, sample_seed, model):
    expected = {"model": model, "temperature": 1, "seed": sample_seed, "reasoning_effort": "none"}
    with requests.open() as stream:
        for line in stream:
            payload = json.loads(line)["payload"]
            if any(payload.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Sampling mismatch in {requests}")
        if not requests.stat().st_size:
            raise ValueError(f"No model requests in {requests}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url", default=os.environ.get("VLLM_SERVER_URL"), help="vLLM URL (default VLLM_SERVER_URL)"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--cases", type=Path, default=MANIFEST, help="Optional v3.1 test IDs for a separate evaluation"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[41001, 41002, 41003, 41004])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not args.base_url:
        parser.error("Set VLLM_SERVER_URL or supply --base-url")
    url = urlsplit(args.base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.query or url.fragment:
        parser.error("Use an HTTP(S) server URL without credentials, queries or fragments")
    args.base_url = args.base_url.rstrip("/")
    if not args.base_url.endswith("/v1"):
        args.base_url += "/v1"
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Sampling seeds must be distinct")
    return args


def main():
    args = parse_args()
    if pi_agent.sandbox_mode() == "none":
        raise SystemExit("Pi requires a working sandbox")
    if harness_rev("pi", live_recall=True) != HARNESS:
        raise SystemExit("Pi harness mismatch. Check the Node dependencies and context settings.")
    if args.out is None:
        args.out = Path(tempfile.mkdtemp(prefix="transfer-"))
    else:
        args.out.mkdir(mode=0o700, parents=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("Output %s", args.out)
    tasks = cases(args.cases)
    passed = {}
    # Forking would share the SQLite template directory across worker processes.
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed in args.seeds:
            passed[seed] = sum(pool.map(evaluate, ((case, seed, args) for case in tasks)))
    scores = [count / len(tasks) for count in passed.values()]
    report = {
        "model": args.model,
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "cases": len(tasks),
        "passes": passed,
        "mean_tasks": statistics.mean(passed.values()),
        "sample_std_tasks": statistics.stdev(passed.values()) if len(scores) > 1 else None,
        "mean": statistics.mean(scores),
        "sample_std": statistics.stdev(scores) if len(scores) > 1 else None,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
