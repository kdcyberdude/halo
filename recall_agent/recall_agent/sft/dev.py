"""Run experts through the real harness and report: the one-command loop for writing an expert.

  uv run --no-sync python -m recall_agent.sft.dev TEMPLATE[,TEMPLATE...] --seed 31000
      [--out DIR] [--concurrency 2]

Starts an expert server on a free port (real Inkling token counts), runs `recall_agent.eval --harness pi` on the
train templates named, prints one line per episode (graded success, turns, the largest request in tokens,
compactions, error) and writes each episode's conversation as text to DIR/<template>.<condition>.txt and the rows to
DIR/results.jsonl. An expert's traceback is in DIR/server.log. Exit code 1 unless every episode passed the checks:
graded success, no compaction, no error, largest request at most --max-tokens."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from .core import BROWSER_FIRST_EXPERTS
from . import experts  # noqa: F401 (register the experts)

COMPACT_AT = 32768 - 12288  # pi compacts above contextWindow - reserveTokens (harness/pi_agent.py PI_SETTINGS)


def text(c) -> str:
    return "".join(x.get("text", "") for x in c) if isinstance(c, list) else (c or "")


def render(row: dict, lim: int = 3000) -> str:
    out = [f"{row['task_id']} {row['condition']} success={row['success']} turns={row['n_turns']} grade={row.get('grade_detail')}"]
    for seg in (row.get("model_calls") or {}).get("segments") or []:
        for m in seg["prompt"][1:] + seg["completion"]:
            if m["role"] == "assistant":
                out.append(f"\n[THINK] {m.get('reasoning_content') or ''}")
                if m.get("content"):
                    out.append(f"[REPLY] {text(m['content'])}")
                for tc in m.get("tool_calls") or []:
                    a = tc["function"]["arguments"]
                    a = json.loads(a) if isinstance(a, str) else a
                    out.append(f"[CALL {tc['function']['name'].rsplit('__', 1)[-1]}] " + (a.get("command") or json.dumps(a, ensure_ascii=False)))
            else:
                t = text(m["content"])
                out.append(f"[{m['role'].upper()}] {t[:lim]}" + (f" ...({len(t)} chars)" if len(t) > lim else ""))
    return "\n".join(out)


def check(row: dict, max_tokens: int) -> list[str]:
    bad = []
    if not row.get("success"):
        bad.append(f"not solved ({row.get('end')}; {row.get('grade_detail')})")
    if row.get("error"):
        bad.append(f"error: {row['error']}")
    if row.get("compactions"):
        bad.append(f"{len(row['compactions'])} compactions")
    if (row.get("max_request_tokens") or 0) > max_tokens:
        bad.append(f"largest request {row['max_request_tokens']} tokens > {max_tokens}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("templates")
    ap.add_argument("--seed", type=int, default=31000)
    ap.add_argument("--out", default="")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=18000, help="largest request allowed (pi compacts above %d)" % COMPACT_AT)
    ap.add_argument("--tokenizer", default=os.environ.get("SFT_TOKENIZER", "thinkingmachines/Inkling-2-Mini"))
    ap.add_argument("--timeout", type=float, default=1200)
    a = ap.parse_args()
    out = Path(a.out or tempfile.mkdtemp(prefix="sft_dev_"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").unlink(missing_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = open(out / "server.log", "w")
    server = subprocess.Popen([sys.executable, "-m", "recall_agent.sft.server", "--port", str(port), "--tokenizer", a.tokenizer],
                              stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                if server.poll() is not None:
                    print(f"the expert server did not start: see {out}/server.log")
                    return 1
                time.sleep(0.5)
        env = {**os.environ, "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY") or "any", "HALO_PI_CONTEXT_WINDOW": "32768"}
        cmd = [sys.executable, "-m", "recall_agent.eval", "--harness", "pi", "--base-url", f"http://127.0.0.1:{port}/v1",
               "--model", "expert", "--api-key-env", "OPENAI_API_KEY", "--version", "3", "--split", "train",
               "--seed", str(a.seed), "--n-per-template", "1", "--templates", a.templates, "--live-recall",
               "--episode-timeout", str(a.timeout), "--reasoning-effort", "off", "--concurrency", str(a.concurrency),
               "--no-pi-screenshots", "--out", str(out)]
        if sys.platform == "darwin":
            cmd.append("--allow-unsandboxed")
        with open(out / "eval.log", "w") as elog:
            run = subprocess.run(cmd, env=env, stdout=elog, stderr=subprocess.STDOUT)
    finally:
        server.terminate()
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()] if (out / "results.jsonl").exists() else []
    ok = run.returncode == 0 and bool(rows)
    for r in rows:
        bad = check(r, a.max_tokens)
        r["synthetic_browser_first"] = (run.returncode == 0 and not bad and r["template_id"] in BROWSER_FIRST_EXPERTS
                                        and r["harness"].get("live_recall") is True)
        ok = ok and not bad
        name = f"{r['template_id']}.{r['condition']}.txt"
        (out / name).write_text(render(r))
        print(f"{'PASS' if not bad else 'FAIL'} {r['task_id']} {r['condition']}: turns {r['n_turns']}, largest request "
              f"{r.get('max_request_tokens')} tok, prompt total {r['prompt_tokens']}, completion {r['completion_tokens']}, "
              f"replays {r['n_replays']}, {r['wall_time_s']:.0f} s" + ("; " + "; ".join(bad) if bad else "") + f"  -> {out}/{name}")
    if rows:
        validated = out / "results.validated.jsonl"
        validated.write_text("".join(json.dumps(r) + "\n" for r in rows))
        validated.replace(out / "results.jsonl")
    if not rows:
        print(f"no episode finished: see {out}/eval.log and {out}/server.log")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
