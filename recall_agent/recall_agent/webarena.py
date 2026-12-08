"""WebArena-Verified (Hard) on the pi harness, plain browsing: an external benchmark for base vs fine-tuned Mini.

    python -m recall_agent.webarena run --base-url http://localhost:30000/v1 --model mini --reasoning-effort max \
        --out runs/webarena/<name> [--task-ids 11,27] [--concurrency 4]
    python -m recall_agent.webarena stop        # remove every wa-* site container

Per task (research/webarena-setup.md):
  1. A fresh site container (`docker rm -f` + `docker run` of the pinned WebArena-Verified image: the image holds the
     data, so a new container is the clean initial state; this is the official reset, site_handler.reset = stop +
     start). One container per running task, removed after grading; ports 17100 + slot, bound to 127.0.0.1.
  2. The agent input from the official CLI (`agent-input-get`, start URLs rendered for that container), the official
     example prompt for the site (examples/prompts/<site>.md), nothing added. The answer is done's `answer` if the
     agent calls done, else its last message.
  3. pi + Playwright MCP exactly as in our evals (pi_agent.run_pi_episode), with plain_browsing: no recall MCP server, no
     `recall` CLI, no recordings (the browser-recall daemon is never started), bash without network. The browser
     context is signed in beforehand (the images' auto-login header, in a separate context; its cookies only) and
     records a HAR (Playwright record_har, content embedded, as the official reference agent does).
  4. Grading by the official evaluator (`eval-tasks` of the pinned webarena-verified, in its own venv) on
     agent_response.json (the agent's final answer, raw; the official extract_agent_response.py transform pulls the JSON
     out) and network.har. success = score 1.0.

Rows go to <out>/results.jsonl (fields as in eval.py's rows where they apply); per-task files under <out>/tasks/<id>/.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

WA_DIR = Path(os.environ.get("WA_DIR") or "/alex/halo/webarena")
WA_REPO = WA_DIR / "repo"  # ServiceNow/webarena-verified at WA_COMMIT
WA_COMMIT = "6473f72db5dcefc97b5725b59e734504edc28a21"  # v1.2.3
WA_CLI = WA_DIR / "venv" / "bin" / "webarena-verified"
TRANSFORM = WA_DIR / "extract_agent_response.py"  # copy of WA_REPO/examples/evaluation/extract_agent_response.py, +x

# Pinned images (docker pull am1n3e/webarena-verified-<site>:latest on 2026-12-06), container port, health path
# (webarena_verified.environments.container.config), resource limits, auto-login header and user (the images' own).
SITES = {
    "shopping": {"image": "am1n3e/webarena-verified-shopping", "cport": 80, "health": "/customer/account/login",
                 "mem": "8g", "cpus": 4, "login": ("X-M2-Customer-Auto-Login", "emma.lopez@gmail.com:Password.123", "/customer/account/")},
    "shopping_admin": {"image": "am1n3e/webarena-verified-shopping_admin", "cport": 80, "health": "/",
                       "mem": "8g", "cpus": 4, "login": ("X-M2-Admin-Auto-Login", "admin:admin1234", "/admin")},
    "reddit": {"image": "am1n3e/webarena-verified-reddit", "cport": 80, "health": "/login",
               "mem": "8g", "cpus": 4, "login": ("X-Postmill-Auto-Login", "MarvelsGrantMan136:test1234", "/")},
    # GitLab: nginx listens on the external URL's port (cport None: the same port inside), ~3 min boot, no login
    # header: the official UI login (examples/agents/utils.py _gitlab_ui_login) as byteblaze
    "gitlab": {"image": "am1n3e/webarena-verified-gitlab", "cport": None, "health": "/users/sign_in",
               "mem": "16g", "cpus": 8, "login": None, "ui_login": ("byteblaze", "hello1234")},
}
IMAGE_DIGESTS: dict[str, str] = json.loads(os.environ.get("WA_IMAGE_DIGESTS") or "{}") or {}
PORT_BASE = 17100
HARD_SITES = ("shopping", "shopping_admin", "reddit", "gitlab")  # default: all single-site Hard tasks

PLAIN_NOTE = "plain browsing: Playwright MCP only (no recall MCP, no recall CLI, no recordings); bash has no network"


def _digests() -> dict[str, str]:
    f = WA_DIR / "image_digests.json"
    return {**(json.loads(f.read_text()) if f.exists() else {}), **IMAGE_DIGESTS}


def image_ref(site: str) -> str:
    d = _digests().get(site)
    return f"{SITES[site]['image']}@{d}" if d else f"{SITES[site]['image']}:latest"


def site_url(site: str, slot: int) -> str:
    return f"http://localhost:{PORT_BASE + slot}"


def placeholder(site: str) -> str:
    return f"__{site.upper()}__"


def wa_config(site: str, slot: int) -> dict:
    """The evaluator's config for a container: the site's URL (shopping_admin: .../admin, as in the official config)."""
    u = site_url(site, slot) + ("/admin" if site == "shopping_admin" else "")
    return {"environments": {placeholder(site): {"urls": [u]}}}


def container(site: str, slot: int) -> str:
    return f"wa-{site}-{slot}"


def reset_site(site: str, slot: int, timeout: float = 600) -> float:
    """A fresh container of the site on the slot's port (the clean initial state); returns the seconds it took."""
    t0 = time.monotonic()
    s, name, url = SITES[site], container(site, slot), site_url(site, slot)
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", name, "--memory", s["mem"], "--cpus", str(s["cpus"]),
                    "-p", f"127.0.0.1:{PORT_BASE + slot}:{s['cport'] or PORT_BASE + slot}", "-e", f"WA_ENV_CTRL_EXTERNAL_SITE_URL={url}",
                    "--label", "halo.webarena=1", image_ref(site)], check=True, capture_output=True)
    # readiness as the official ContainerManager._wait_for_ready: env-ctrl inside the container reports the services
    # ready, then the site's health URL answers below 500. GitLab: its env-ctrl check curls port 8023, where nothing
    # listens once the external URL has another port (always FAILED), so only the sign-in page answering 200 counts
    # (it answers 502 while puma starts)
    import urllib.error
    import urllib.request
    gitlab = s["cport"] is None
    while not gitlab and time.monotonic() - t0 < timeout:
        p = subprocess.run(["docker", "exec", name, "env-ctrl", "status"], capture_output=True, text=True)
        if p.returncode == 0 and "[OK]" in p.stdout:
            break
        time.sleep(2)
    while time.monotonic() - t0 < timeout:
        try:
            with urllib.request.urlopen(url + s["health"], timeout=10) as r:
                if r.status < (300 if gitlab else 500):
                    return time.monotonic() - t0
        except urllib.error.HTTPError as e:
            if e.code < 500 and not gitlab:
                return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"{name} not ready after {timeout:.0f}s")


def remove_site(site: str, slot: int):
    subprocess.run(["docker", "rm", "-f", container(site, slot)], capture_output=True)


def agent_input(task_id: int, cfg_path: Path) -> dict:
    """The official agent input (start URLs rendered for the container) from `webarena-verified agent-input-get`."""
    out = cfg_path.with_name(f"agent_input_{task_id}.json")
    subprocess.run([str(WA_CLI), "agent-input-get", "--task-ids", str(task_id), "--config", str(cfg_path),
                    "--output", str(out)], check=True, capture_output=True)
    return json.loads(out.read_text())[0]


def render_prompt(ai: dict) -> str:
    """The official example prompt for the task's site(s) (examples/prompts/<sites>.md: its Jinja placeholders
    INTENT and START_URLS filled the way the template's loop renders them), nothing added."""
    text = (WA_REPO / "examples" / "prompts" / ("-".join(sorted(ai["sites"])) + ".md")).read_text()
    loop = re.compile(r"\{% for start_url in START_URLS %\}\n(.*?)\{% endfor %\}\n", re.S)
    m = loop.search(text)
    body = "".join(m.group(1).replace("{{ start_url }}", u) for u in ai["start_urls"])
    text = text[:m.start()] + body + text[m.end():]
    text = text.replace("{{INTENT}}", ai["intent"])
    assert "{{" not in text and "{%" not in text, "unrendered template"
    return text.rstrip() + "\n"


def prompt_sha() -> str:
    h = hashlib.sha256()
    for s in SITES:
        h.update((WA_REPO / "examples" / "prompts" / f"{s}.md").read_bytes())
    return h.hexdigest()[:12]


async def login_state(browser, site: str, slot: int) -> dict:
    """Cookies of a signed-in session, from the image's auto-login header in a throwaway context (the episode's
    context and its HAR never see the header). GitLab has no header: the official UI login form."""
    if SITES[site]["login"] is None:
        user, pw = SITES[site]["ui_login"]
        ctx = await browser.new_context()
        try:
            page = await ctx.new_page()
            await page.goto(site_url(site, slot) + "/users/sign_in", timeout=120000)
            await page.get_by_label("Username or email").fill(user, timeout=30000)
            await page.get_by_label("Password").fill(pw)
            await page.get_by_role("button", name="Sign in").click()
            await page.wait_for_load_state("load")
            if "/users/sign_in" in page.url:
                raise RuntimeError(f"gitlab login failed: still at {page.url}")
            return await ctx.storage_state()
        finally:
            await ctx.close()
    header, cred, path = SITES[site]["login"]
    ctx = await browser.new_context(extra_http_headers={header: cred})
    try:
        page = await ctx.new_page()
        await page.goto(site_url(site, slot) + path, timeout=120000)
        return await ctx.storage_state()
    finally:
        await ctx.close()


def grade(task_id: int, tasks_dir: Path, cfg_path: Path) -> dict:
    """The official evaluator on <tasks_dir>/<id>/{agent_response.json,network.har}; returns eval_result.json."""
    res = tasks_dir / str(task_id) / "eval_result.json"
    res.unlink(missing_ok=True)
    p = subprocess.run([str(WA_CLI), "eval-tasks", "--task-ids", str(task_id), "--config", str(cfg_path),
                        "--output-dir", str(tasks_dir), "--agent-response-transform", str(TRANSFORM)],
                       capture_output=True, text=True)
    (tasks_dir / str(task_id) / "eval.log").write_text(p.stdout + p.stderr)
    if not res.exists():
        return {"status": "error", "score": 0.0, "error_msg": f"no eval_result.json (exit {p.returncode}): {(p.stdout + p.stderr)[-500:]}"}
    return json.loads(res.read_text())


async def run_task(task: dict, slot: int, pool, args, out: Path, screenshots: bool) -> dict:
    from .harness import pi_agent
    from .harness.browser import BrowserSession
    from .harness.tools import ToolEnv

    tid, site = task["task_id"], task["sites"][0]
    tdir = out / "tasks" / str(tid)
    if tdir.exists():  # a rerun of this task in the same output folder: keep nothing of the old one
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True)
    exp = task["eval"][0]["expected"]
    row = {"task_id": tid, "intent_template_id": task["intent_template_id"], "site": site, "benchmark": "webarena-verified-hard",
           "wa_version": "1.2.3", "wa_commit": WA_COMMIT, "image": image_ref(site), "task_type": exp.get("task_type"),
           "expected_status": exp.get("status"), "intent": task["intent"], "model": args.model, "base_url": args.base_url,
           "reasoning_effort": args.reasoning_effort, "seed": args.seed, "temperature": args.temperature,
           "success": False, "score": 0.0, "eval_status": None, "evaluators": [], "answer_raw": None,
           "n_turns": 0, "n_tool_calls": 0, "tool_calls_by_name": {}, "n_browser_actions": 0, "prompt_tokens": 0,
           "completion_tokens": 0, "reasoning_tokens": 0, "wall_time_s": 0.0, "model_time_s": 0.0, "tool_time_s": 0.0,
           "reset_time_s": 0.0, "har_entries": 0, "error": None, "trajectory": [],
           "harness": {"loop": "pi", "browser": pi_agent.browser_layer("playwright"), "plain_browsing": True, "no_done": True,
                       "note": PLAIN_NOTE,
                       "context_window": pi_agent.CONTEXT_WINDOW, "max_output_tokens": pi_agent.MAX_OUTPUT_TOKENS,
                       "pi": pi_agent.PI_SETTINGS, "pi_version": pi_agent.pi_version(), "screenshots": screenshots,
                       "sandbox": pi_agent.sandbox_mode(), "max_turns": args.max_turns, "episode_timeout_s": args.episode_timeout},
           "harness_rev": harness_rev(screenshots)}
    s, started = None, False
    try:
        row["reset_time_s"] = round(await asyncio.to_thread(reset_site, site, slot), 1)
        cfg_path = tdir / "wa_config.json"
        cfg_path.write_text(json.dumps(wa_config(site, slot)))
        ai = await asyncio.to_thread(agent_input, tid, cfg_path)
        prompt = render_prompt(ai)
        (tdir / "prompt.md").write_text(prompt)
        state = await login_state(pool.browser, site, slot)
        ctx = await pool.browser.new_context(viewport={"width": 1280, "height": 900}, storage_state=state,
                                             record_har_path=str(tdir / "network.har"), record_har_content="embed")
        s = BrowserSession(ctx, await ctx.new_page())
        s.cdp_port = pool.cdp_port
        await s.page.goto(ai["start_urls"][0], timeout=120000)
        for u in ai["start_urls"][1:]:  # one tab per start URL, as the official reference agent opens them
            await (await ctx.new_page()).goto(u, timeout=120000)
        env = ToolEnv(s, None, {})
        t0 = time.monotonic()
        keep = os.path.join(args.pi_keep_dir, str(tid)) if args.pi_keep_dir else None
        started = True
        r = await asyncio.wait_for(pi_agent.run_pi_episode(
            env, prompt, base_url=args.base_url, model=args.model, temperature=args.temperature, seed=args.seed,
            max_turns=args.max_turns, max_tokens=None, keep_dir=keep, api_key_env=args.api_key_env,
            screenshots=screenshots, timeout_s=args.episode_timeout, reasoning_effort=args.reasoning_effort,
            browser="playwright", plain_browsing=True),
            timeout=args.episode_timeout + 300)
        row["wall_time_s"] = round(time.monotonic() - t0, 3)
        r.pop("trailing_no_tool_turns", None)
        r.pop("finished", None)
        row.update({k: v for k, v in r.items() if k not in ("answer",)})
        row["answer_raw"] = r.get("answer") or ""
    except Exception as e:
        row["error"] = row.get("error") or f"{type(e).__name__}: {e}"[:500]
        # the agent never ran (site not ready, login, start page): not a task result; --resume runs it again
        row["infra_error"] = not started
        traceback.print_exc()
    finally:
        if s is not None:
            with contextlib.suppress(Exception):
                await s.close()  # writes the HAR
    try:
        (tdir / "agent_response.json").write_text(row["answer_raw"] or "")
        har = tdir / "network.har"
        if har.exists():
            row["har_entries"] = len(json.loads(har.read_text())["log"]["entries"])
            row["har_bytes"] = har.stat().st_size
        g = await asyncio.to_thread(grade, tid, out / "tasks", tdir / "wa_config.json")
        row["score"] = float(g.get("score") or 0.0)
        row["success"] = row["score"] == 1.0
        row["eval_status"] = g.get("status")
        row["eval_error"] = g.get("error_msg")
        row["evaluators"] = [{"name": e.get("evaluator_name"), "status": e.get("status"), "score": e.get("score"),
                              "error_msg": e.get("error_msg")} for e in g.get("evaluators_results") or []]
        row["wa_evaluator_checksum"] = g.get("webarena_verified_evaluator_checksum")
    except Exception as e:
        row["eval_error"] = f"{type(e).__name__}: {e}"[:500]
        traceback.print_exc()
    finally:
        if not args.keep_containers:
            await asyncio.to_thread(remove_site, site, slot)
    return row


def harness_rev(screenshots: bool) -> str:
    from .harness import pi_agent
    blob = json.dumps(["webarena", "plain", pi_agent.pi_settings_dict(screenshots, None, "playwright"), prompt_sha(),
                       WA_COMMIT, _digests()], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_tasks(ids: list[int] | None, sites: tuple[str, ...]) -> list[dict]:
    """The Hard subset (official subset-export), single-site tasks on `sites`; `ids` picks some of them."""
    f = WA_DIR / "hard.json"
    if not f.exists():
        subprocess.run([str(WA_CLI), "subset-export", "--name", "webarena-verified-hard", "--output", str(f)], check=True)
    tasks = [t for t in json.loads(f.read_text()) if len(t["sites"]) == 1 and t["sites"][0] in sites]
    if ids:
        by_id = {t["task_id"]: t for t in tasks}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"not in the Hard subset on {sites}: {missing}")
        tasks = [by_id[i] for i in ids]
    return tasks


def summarize(rows: list[dict]) -> dict:
    def agg(rs):
        n = len(rs)
        mean = lambda k: round(sum(float(r.get(k) or 0) for r in rs) / n, 3) if n else None
        return {"n": n, "success_rate": mean("success"), "tool_calls": mean("n_tool_calls"), "turns": mean("n_turns"),
                "total_tokens": round(sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs) / n, 1) if n else None,
                "wall_time_s": mean("wall_time_s"), "n_errors": sum(1 for r in rs if r.get("error")),
                "n_eval_errors": sum(1 for r in rs if r.get("eval_status") == "error")}
    out = {"models": sorted({r["model"] for r in rows}), "all": agg(rows), "by_site": {}, "by_task_type": {}}
    for k, key in (("by_site", "site"), ("by_task_type", "task_type")):
        for v in sorted({r[key] for r in rows if r.get(key)}):
            out[k][v] = agg([r for r in rows if r.get(key) == v])
    return out


async def run(args) -> dict:
    from .harness import pi_agent
    from .harness.browser import BrowserPool

    if not WA_CLI.exists() or not TRANSFORM.exists():
        raise SystemExit(f"set up {WA_DIR} first (research/webarena-setup.md)")
    head = subprocess.run(["git", "-C", str(WA_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != WA_COMMIT:
        raise SystemExit(f"{WA_REPO} is at {head}, the runner pins {WA_COMMIT}")
    if pi_agent.sandbox_mode() == "none" and not args.allow_unsandboxed:
        raise SystemExit("pi's bash has no sandbox here (the task data with answers would be readable); --allow-unsandboxed to run anyway")
    ids = [int(x) for x in args.task_ids.split(",") if x] if args.task_ids else None
    tasks = load_tasks(ids, tuple(args.sites.split(",")))
    if args.limit:
        tasks = tasks[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if args.resume and (out / "results.jsonl").exists():
        kept = [json.loads(l) for l in open(out / "results.jsonl") if l.strip()]
        kept = [r for r in kept if not r.get("infra_error")]  # setup failures are run again, never scored
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
        done_ids = {r["task_id"] for r in kept}
        tasks = [t for t in tasks if t["task_id"] not in done_ids]
        print(f"resume: {len(done_ids)} done, {len(tasks)} to run", flush=True)
    screenshots = args.screenshots if args.screenshots is not None else \
        await pi_agent.server_takes_images(args.base_url, args.model, args.api_key_env)
    print(f"{len(tasks)} tasks, concurrency {args.concurrency}, screenshot tool {'on' if screenshots else 'off'}, "
          f"window {pi_agent.CONTEXT_WINDOW}, effort {args.reasoning_effort}", flush=True)
    pool = await BrowserPool(recall_backend="browser_recall").start()  # a debugging port for Playwright MCP; no daemon
    slots: asyncio.Queue = asyncio.Queue()
    for i in range(args.concurrency):
        slots.put_nowait(i + args.slot_offset)
    rows: list[dict] = [json.loads(l) for l in open(out / "results.jsonl") if l.strip()] if done_ids else []
    fh = open(out / "results.jsonl", "a")

    async def one(t):
        slot = await slots.get()
        try:
            row = await run_task(t, slot, pool, args, out, screenshots)
        finally:
            slots.put_nowait(slot)
        rows.append(row)
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print(f"[{len(rows)}/{len(tasks) + len(done_ids)}] {row['site']:14} {row['task_id']:4} success={row['success']} "
              f"score={row['score']} calls={row['n_tool_calls']} tok={row['prompt_tokens'] + row['completion_tokens']} "
              f"t={row['wall_time_s']:.0f}s" + (f" error={row['error'][:80]}" if row["error"] else "")
              + (f" eval_error={str(row.get('eval_error'))[:80]}" if row.get("eval_error") else ""), flush=True)

    try:
        await asyncio.gather(*(one(t) for t in tasks))
    finally:
        fh.close()
        await pool.stop()
        await pi_agent.stop_episode_server()
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="python -m recall_agent.webarena")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run and grade WebArena-Verified Hard tasks")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--api-key-env", default="OPENAI_API_KEY")
    r.add_argument("--reasoning-effort", default=None, choices=["off", "minimal", "low", "medium", "high", "xhigh", "max"])
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument("--task-ids", default="", help="comma-separated; default: all single-site Hard tasks on --sites")
    r.add_argument("--sites", default=",".join(HARD_SITES))
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--concurrency", type=int, default=1, help="tasks at once (one site container each)")
    r.add_argument("--slot-offset", type=int, default=0, help="first port slot (two runs at once need disjoint slots)")
    r.add_argument("--max-turns", type=int, default=400, help="backstop only, as RecallBench v3 (eval.NO_LIMIT_CAP)")
    r.add_argument("--episode-timeout", type=float, default=3600)
    r.add_argument("--screenshots", action=argparse.BooleanOptionalAction, default=None,
                   help="model input images (Playwright MCP's screenshot tool returns images); default: on when the server takes images")
    r.add_argument("--pi-keep-dir", default=None)
    r.add_argument("--keep-containers", action="store_true", help="leave the site container after grading (debugging)")
    r.add_argument("--no-done", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--resume", action="store_true", help="skip task ids already in <out>/results.jsonl")
    r.add_argument("--allow-unsandboxed", action="store_true")
    sub.add_parser("stop", help="remove all wa-* site containers")
    sm = sub.add_parser("summarize", help="one summary over a run split into parts (<dir>/*/results.jsonl)")
    sm.add_argument("dir")
    a = p.parse_args(argv)
    if a.cmd == "summarize":
        import glob
        files = sorted(glob.glob(os.path.join(a.dir, "**", "results.jsonl"), recursive=True))
        rows = [json.loads(l) for f in files for l in open(f) if l.strip()]
        ids = [r["task_id"] for r in rows]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        s = {**summarize(rows), "files": len(files), "duplicate_task_ids": dup,
             "infra_errors": sorted(r["task_id"] for r in rows if r.get("infra_error"))}
        (Path(a.dir) / "summary.json").write_text(json.dumps(s, indent=2))
        print(json.dumps(s, indent=2))
        return
    if a.cmd == "stop":
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", "label=halo.webarena=1"], capture_output=True, text=True).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids])
        print(f"removed {len(ids)} containers")
        return
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
