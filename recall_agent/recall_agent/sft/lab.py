"""Wording lab: what the served model itself would think at each turn of a trace, and how likely it finds candidate
wordings there.

  python -m recall_agent.sft.lab RESULTS.jsonl --row 0 --server URL                 # the model's own thought per turn
  python -m recall_agent.sft.lab RESULTS.jsonl --row 0 --turn 3 --try "text A" --try "text B"   # log-prob of each
"""
from __future__ import annotations

import argparse
import json
import urllib.request

from .score import fix

THINK = "<|message_model|><|content_thinking|>"


def post(server: str, body: dict) -> dict:
    req = urllib.request.Request(server.rstrip("/") + "/generate", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--turn", type=int, default=-1)
    ap.add_argument("--try", dest="tries", action="append", default=[])
    ap.add_argument("--server", default="http://127.0.0.1:30100")
    ap.add_argument("--tokens", type=int, default=70)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    row = [json.loads(x) for x in open(a.results)][a.row]
    seg = row["model_calls"]["segments"][0]
    msgs = [fix(m) for m in seg["prompt"] + seg["completion"]]
    turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    for n, i in enumerate(turns):
        if a.turn >= 0 and n != a.turn:
            continue
        pre = tok.apply_chat_template(msgs[:i], tools=row.get("tools"), tokenize=False, add_generation_prompt=True, reasoning_effort="none")
        if not a.tries:
            out = post(a.server, {"text": pre, "sampling_params": {"max_new_tokens": a.tokens, "temperature": 0, "skip_special_tokens": False}})["text"]
            print(f"turn {n}\n  ours : {msgs[i].get('reasoning_content')!r}\n  model: {out!r}")
            continue
        for t in [msgs[i].get("reasoning_content") or ""] + a.tries:
            text = pre + THINK + t + "<|end_message|>"
            lps = post(a.server, {"text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0}, "return_logprob": True,
                                  "logprob_start_len": 0})["meta_info"]["input_token_logprobs"]
            k = len(tok(THINK + t + "<|end_message|>", add_special_tokens=False)["input_ids"])
            v = [x[0] for x in lps[-k:]]
            worst = sorted(zip(v, [tok.decode([x[1]]) for x in lps[-k:]]))[:4]
            print(f"turn {n}: sum {sum(v):8.1f}  mean {sum(v) / k:6.2f}  tokens {k:3d}  worst {[(round(p, 1), w) for p, w in worst]}  {t!r}")


if __name__ == "__main__":
    main()
