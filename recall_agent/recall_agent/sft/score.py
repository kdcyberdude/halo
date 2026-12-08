"""Log-probabilities a served model gives to the expert traces' own tokens (the tokens SFT trains on).

  uv run --no-sync python -m recall_agent.sft.score RESULTS.jsonl... --server http://127.0.0.1:30000 [--out scores.jsonl]

For each episode the whole conversation is rendered with Inkling's chat template (reasoning effort none, as the
rollouts) and sent once to SGLang's /generate with return_logprob: every input token's log-probability given the
tokens before it. Only the model's own tokens count: each assistant turn from its first token to its end marker.
Printed per episode: trained tokens, mean log-prob, the share of tokens under -0.69 (p < 0.5, the mark the nemotron
author flags) and the same split into thoughts, scripts, tool calls and replies, then the least
likely tokens with their context, which is what to reword."""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections import defaultdict

LOW = -0.69


def fix(m: dict) -> dict:
    m = dict(m)
    if m.get("tool_calls"):
        m["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": json.loads(tc["function"]["arguments"])
                            if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]}}
                           for tc in m["tool_calls"]]
    return m


def spans(tok, msgs: list[dict], tools, effort: str) -> tuple[str, list[tuple[int, int, int]]]:
    """(rendered text, [(char start, char end, message index)] of the assistant turns)."""
    kw = {"reasoning_effort": effort} if effort else {}
    full = tok.apply_chat_template(msgs, tools=tools, tokenize=False, **kw)
    out = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre = tok.apply_chat_template(msgs[:i], tools=tools, tokenize=False, add_generation_prompt=True, **kw)
        end = tok.apply_chat_template(msgs[:i + 1], tools=tools, tokenize=False, **kw)
        if not (full.startswith(pre) and full.startswith(end)):
            raise ValueError(f"message {i}: the template is not prefix-consistent")
        out.append((len(pre), len(end), i))
    return full, out


def kind(msg: dict, piece_start: int, text: str, a: int) -> str:
    """Identify thoughts, helper code, scripts, tool calls and final replies."""
    turn = text[a:]
    think_end = turn.find("<|end_message|>")
    if piece_start - a < think_end:
        return "thought"
    name = (msg.get("tool_calls") or [{}])[0].get("function", {}).get("name", "")
    if not name and msg.get("content"):
        return "reply"
    if name != "bash":
        return "call"
    h = turn.find("cat > r.py")
    if h >= 0:
        h_end = turn.find("python3 - <<", h)
        if h <= piece_start - a < (h_end if h_end >= 0 else len(turn)):
            return "helper"
    return "script"


def score(tok, row: dict, server: str, effort: str = "none") -> dict:
    seg = row["model_calls"]["segments"]
    if len(seg) != 1:
        raise ValueError(f"{len(seg)} segments (a compaction): not a single conversation")
    msgs = [fix(m) for m in seg[0]["prompt"] + seg[0]["completion"]]
    text, sp = spans(tok, msgs, row.get("tools"), effort)
    body = {"text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0}, "return_logprob": True,
            "logprob_start_len": 0, "return_text_in_logprobs": False}
    req = urllib.request.Request(server.rstrip("/") + "/generate", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    meta = json.loads(urllib.request.urlopen(req, timeout=600).read())["meta_info"]
    lps = meta["input_token_logprobs"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if [x[1] for x in lps] != ids:
        raise ValueError(f"the server tokenized the text differently ({len(lps)} vs {len(ids)} tokens)")
    by = defaultdict(list)
    lows = []
    j = 0
    for a, b, mi in sp:
        while j < len(ids) and offs[j][0] < a:
            j += 1
        while j < len(ids) and offs[j][0] < b:
            lp = lps[j][0]
            if lp is not None:
                k = kind(msgs[mi], offs[j][0], text, a)
                by[k].append(lp)
                if lp < LOW:
                    lows.append((round(lp, 2), k, text[max(a, offs[j][0] - 70):offs[j][0]], text[offs[j][0]:offs[j][1]]))
            j += 1
    allv = [v for vs in by.values() for v in vs]
    return {"task_id": row["task_id"], "condition": row["condition"], "weight_version": meta.get("weight_version"),
            "tokens": len(allv), "mean": sum(allv) / len(allv), "low_share": sum(v < LOW for v in allv) / len(allv),
            "min": min(allv), "total_tokens": len(ids),
            "parts": {k: {"tokens": len(v), "mean": round(sum(v) / len(v), 4), "low": sum(x < LOW for x in v)} for k, v in by.items()},
            "lows": sorted(lows)[:400]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--server", default="http://127.0.0.1:30000")
    ap.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--out", default="")
    ap.add_argument("--show", type=int, default=25, help="least likely tokens to print per episode")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    out = open(a.out, "w") if a.out else None
    for path in a.results:
        for line in open(path):
            row = json.loads(line)
            if not row.get("success"):
                continue
            s = score(tok, row, a.server)
            print(f"\n{s['task_id']} {s['condition']} (weights v{s['weight_version']}): {s['tokens']} trained tokens of {s['total_tokens']}, "
                  f"mean logprob {s['mean']:.3f}, under {LOW}: {100 * s['low_share']:.1f}%, min {s['min']:.1f}")
            for k, p in sorted(s["parts"].items()):
                print(f"  {k:8s} {p['tokens']:5d} tokens  mean {p['mean']:.3f}  low {p['low']}")
            for lp, k, before, piece in s["lows"][:a.show]:
                print(f"  {lp:7.2f} {k:7s} ...{before[-60:]!r} -> {piece!r}")
            if out:
                out.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
