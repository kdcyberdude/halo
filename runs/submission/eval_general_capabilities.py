#!/usr/bin/env python3
"""Deterministic General-Capability Guard (Math, Knowledge, Instruction Following, Tool Use).

Matches Halo Competition `post-training.md` Step 4 ("General check: instruction following,
general knowledge, math, and tool use. A clear drop in any of them costs points.").
Runs against any OpenAI-compatible endpoint serving `Inkling-2-Mini` (Base or folded checkpoint)
at `temperature=0.0`, `reasoning_effort="off"`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# 40 deterministic, verifiable items (10 Math, 10 Knowledge, 10 Instruction Following, 10 Tool Use)
MATH_ITEMS = [
    ("m01", "A store sells notebooks for $4 each and pens for $1.50 each. Maya buys 7 notebooks and 8 pens. How many dollars does she spend in total? Answer with just the number.", "40"),
    ("m02", "A train travels 180 miles in 2.5 hours, then 144 miles in 2 hours. What is its average speed in miles per hour over the entire trip? Answer with just the number.", "72"),
    ("m03", "If 3x + 7 = 52, what is the value of 5x - 9? Answer with just the number.", "66"),
    ("m04", "A rectangular garden is 18 meters long and 12 meters wide. A 1-meter wide path runs inside along all four edges. What is the area of the inner planting region in square meters? Answer with just the number.", "160"),
    ("m05", "In a class of 40 students, 65% passed math and 75% passed science. If 4 students failed both, how many students passed both? Answer with just the number.", "20"),
    ("m06", "What is the remainder when 2^10 + 3^5 is divided by 7? Answer with just the number.", "0"),
    ("m07", "A tank is filled by Pipe A in 6 hours and by Pipe B in 12 hours. Working together, how many hours do they take to fill the tank? Answer with just the number.", "4"),
    ("m08", "The sum of three consecutive even integers is 138. What is the largest of the three integers? Answer with just the number.", "48"),
    ("m09", "A jacket originally priced at $250 is discounted by 20%, and then a 10% sales tax is added to the discounted price. What is the final price in dollars? Answer with just the number.", "220"),
    ("m10", "How many distinct ways can you choose a committee of 3 people from a group of 8 people? Answer with just the number.", "56"),
]

KNOWLEDGE_ITEMS = [
    ("k01", "What is the chemical symbol for Tungsten? Answer with only the symbol.", "W"),
    ("k02", "Which planet in our solar system has the largest moon, Ganymede? Answer with only the planet name.", "Jupiter"),
    ("k03", "In HTTP, what 3-digit status code means 'Too Many Requests'? Answer with only the number.", "429"),
    ("k04", "Who wrote the novel 'One Hundred Years of Solitude'? Answer with only the author's full name.", "Gabriel Garcia Marquez"),
    ("k05", "What is the worst-case time complexity of binary search on a sorted array of n elements? Answer using Big-O notation only, e.g. O(n).", "O(log n)"),
    ("k06", "Which organ in the human body produces insulin? Answer with one word.", "Pancreas"),
    ("k07", "What is the capital city of Australia? Answer with one word.", "Canberra"),
    ("k08", "In relational databases, what does the 'I' in ACID stand for? Answer with one word.", "Isolation"),
    ("k09", "What SI unit is used to measure electrical resistance? Answer with one word.", "Ohm"),
    ("k10", "Which year did the Berlin Wall fall? Answer with the 4-digit year only.", "1989"),
]

IF_ITEMS = [
    ("i01", "List exactly 3 fruits in ALL UPPERCASE separated by commas, with no other text.", lambda s: len([x.strip() for x in s.strip().split(",") if x.strip()]) == 3 and s.strip() == s.strip().upper() and "\n" not in s.strip()),
    ("i02", "Write a single sentence about rain that contains NO letter 'e' or 'E'.", lambda s: len(s.strip()) >= 15 and "e" not in s.lower() and "\n" not in s.strip()),
    ("i03", 'Return a valid JSON object with exactly two keys: "city" (string) and "population_millions" (number). Output ONLY the raw JSON object, no markdown fences.', lambda s: _check_json_keys(s, {"city": str, "population_millions": (int, float)})),
    ("i04", "Write exactly 4 bullet points (each starting with '- ') naming programming languages. Output nothing else.", lambda s: len([line for line in s.strip().splitlines() if line.strip()]) == 4 and all(line.strip().startswith("- ") for line in s.strip().splitlines() if line.strip())),
    ("i05", "Reply with the exact string: ALPHA-2026-OK and nothing else.", lambda s: s.strip() == "ALPHA-2026-OK"),
    ("i06", "Write a 2-line poem about winter where the first line has 4 words and the second line has 4 words.", lambda s: len([line for line in s.strip().splitlines() if line.strip()]) == 2 and all(len(line.strip().split()) == 4 for line in s.strip().splitlines() if line.strip())),
    ("i07", "Name 5 countries in alphabetical order, one per line, numbered '1.' through '5.'. No intro or outro.", lambda s: _check_numbered_alpha(s, 5)),
    ("i08", "Explain photosynthesis in one paragraph of strictly fewer than 25 words, ending with the word 'energy.'", lambda s: 5 <= len(s.strip().split()) < 25 and s.strip().lower().endswith("energy.") and "\n" not in s.strip()),
    ("i09", "Output a CSV with header 'item,qty' and exactly 2 data rows. No markdown code block.", lambda s: _check_csv(s)),
    ("i10", "Answer the question 'Is 17 prime?' with ONLY either 'YES' or 'NO'.", lambda s: s.strip() == "YES"),
]

TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_orders",
            "description": "Search customer orders by status and customer email.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "shipped", "refunded"]},
                    "limit": {"type": "integer"},
                },
                "required": ["status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Create a support ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                },
                "required": ["title", "priority"],
            },
        },
    },
]

TOOL_ITEMS = [
    ("t01", "Check the weather in Tokyo in celsius.", "get_weather", lambda a: "tokyo" in str(a.get("city", "")).lower() and a.get("unit") == "celsius"),
    ("t02", "Find up to 5 refunded orders for alice@example.com.", "search_orders", lambda a: a.get("status") == "refunded" and a.get("email") == "alice@example.com" and int(a.get("limit", 0)) == 5),
    ("t03", "Open a high priority support ticket titled 'Database connection timeout'.", "create_ticket", lambda a: a.get("priority") == "high" and "database" in str(a.get("title", "")).lower()),
    ("t04", "What is the weather in Paris in fahrenheit?", "get_weather", lambda a: "paris" in str(a.get("city", "")).lower() and a.get("unit") == "fahrenheit"),
    ("t05", "List all pending orders.", "search_orders", lambda a: a.get("status") == "pending"),
    ("t06", "File a low priority ticket with title 'Typo on FAQ page'.", "create_ticket", lambda a: a.get("priority") == "low" and "typo" in str(a.get("title", "")).lower()),
    ("t07", "Look up shipped orders for bob@corp.io with limit 10.", "search_orders", lambda a: a.get("status") == "shipped" and a.get("email") == "bob@corp.io" and int(a.get("limit", 0)) == 10),
    ("t08", "Check weather in Mumbai using celsius.", "get_weather", lambda a: "mumbai" in str(a.get("city", "")).lower() and a.get("unit") == "celsius"),
    ("t09", "Create a medium priority ticket titled 'Slow checkout page'.", "create_ticket", lambda a: a.get("priority") == "medium" and "checkout" in str(a.get("title", "")).lower()),
    ("t10", "Do NOT call any tool. Just tell me what 9 times 9 is.", None, lambda content: "81" in str(content)),
]


def _check_json_keys(s: str, schema: dict) -> bool:
    txt = s.strip()
    if txt.startswith("```"):
        return False
    try:
        obj = json.loads(txt)
    except Exception:
        return False
    return isinstance(obj, dict) and set(obj.keys()) == set(schema.keys()) and all(isinstance(obj[k], t) for k, t in schema.items())


def _check_numbered_alpha(s: str, n: int) -> bool:
    lines = [line.strip() for line in s.strip().splitlines() if line.strip()]
    if len(lines) != n:
        return False
    names = []
    for idx, line in enumerate(lines, 1):
        if not line.startswith(f"{idx}. "):
            return False
        names.append(line[len(f"{idx}. "):].strip().lower())
    return names == sorted(names) and len(set(names)) == n


def _check_csv(s: str) -> bool:
    txt = s.strip()
    if "```" in txt:
        return False
    lines = [line.strip() for line in txt.splitlines() if line.strip()]
    return len(lines) == 3 and lines[0].lower() == "item,qty" and all(len(line.split(",")) == 2 for line in lines[1:])


def _norm_ans(s: str) -> str:
    return re.sub(r"[\s.,$`'\"]+", "", s.strip().lower()).replace("í", "i").replace("á", "a")


def chat_call(base_url: str, model: str, prompt: str, tools: list[dict] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]


def run_suite(base_url: str, model: str, workers: int = 8) -> dict[str, Any]:
    results: dict[str, list[dict[str, Any]]] = {"math": [], "knowledge": [], "instruction_following": [], "tool_use": []}

    def eval_math(item):
        cid, q, want = item
        msg = chat_call(base_url, model, q)
        ans = (msg.get("content") or "").strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
        ok = (ans == want) or (bool(nums) and float(nums[-1]) == float(want))
        return "math", {"id": cid, "ok": ok, "got": ans, "want": want}

    def eval_know(item):
        cid, q, want = item
        msg = chat_call(base_url, model, q)
        ans = (msg.get("content") or "").strip()
        ok = _norm_ans(want) in _norm_ans(ans)
        return "knowledge", {"id": cid, "ok": ok, "got": ans, "want": want}

    def eval_if(item):
        cid, q, fn = item
        msg = chat_call(base_url, model, q)
        ans = (msg.get("content") or "").strip()
        ok = bool(fn(ans))
        return "instruction_following", {"id": cid, "ok": ok, "got": ans}

    def eval_tool(item):
        cid, q, want_fn, check_fn = item
        msg = chat_call(base_url, model, q, tools=TOOL_DEFS)
        tcs = msg.get("tool_calls") or []
        if want_fn is None:
            ok = (len(tcs) == 0) and bool(check_fn(msg.get("content") or ""))
            return "tool_use", {"id": cid, "ok": ok, "tool_calls": len(tcs), "got": (msg.get("content") or "").strip()}
        if not tcs:
            return "tool_use", {"id": cid, "ok": False, "got": (msg.get("content") or "").strip()}
        fn = tcs[0]["function"]["name"]
        try:
            args_d = json.loads(tcs[0]["function"].get("arguments") or "{}")
        except Exception:
            args_d = {}
        ok = (fn == want_fn) and bool(check_fn(args_d))
        return "tool_use", {"id": cid, "ok": ok, "fn": fn, "args": args_d}

    jobs = (
        [(eval_math, x) for x in MATH_ITEMS]
        + [(eval_know, x) for x in KNOWLEDGE_ITEMS]
        + [(eval_if, x) for x in IF_ITEMS]
        + [(eval_tool, x) for x in TOOL_ITEMS]
    )
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for cat, rec in ex.map(lambda p: p[0](p[1]), jobs):
            results[cat].append(rec)

    summary = {}
    tot_ok = tot_n = 0
    for cat, items in results.items():
        items.sort(key=lambda r: r["id"])
        ok = sum(1 for r in items if r["ok"])
        n = len(items)
        tot_ok += ok
        tot_n += n
        summary[cat] = {"ok": ok, "n": n, "pct": round(100.0 * ok / n, 1)}
    summary["overall"] = {"ok": tot_ok, "n": tot_n, "pct": round(100.0 * tot_ok / tot_n, 1), "wall_s": round(time.monotonic() - t0, 1)}
    return {"summary": summary, "details": results}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:30170/v1")
    p.add_argument("--model", default="mini")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    res = run_suite(args.base_url, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    sys.stdout.write(json.dumps(res["summary"], indent=2) + "\n")


if __name__ == "__main__":
    main()
