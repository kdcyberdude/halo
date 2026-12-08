"""The expert server: the scripted experts (sft/core.py) behind /v1/chat/completions, so `recall_agent.eval --harness
pi --base-url http://127.0.0.1:PORT/v1 --model expert` runs them through the real harness.

  uv run python -m recall_agent.sft.server --port 8799 [--tokenizer thinkingmachines/Inkling-2-Mini]

Each request is answered from its own messages (no state): the expert's next turn for that conversation. With a
tokenizer the reply's usage holds the real token counts of the request as Inkling's chat template renders it, so pi
compacts exactly when it would with the model; without one, an over-estimate. An expert that fails (or a conversation
it does not expect, e.g. after a compaction) is answered with HTTP 500 and logged, so the episode fails loudly."""
from __future__ import annotations

import argparse
import json
import time
import traceback

import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from . import core, experts  # noqa: F401  (experts registers the templates)

_TOK = None


def count_tokens(messages: list[dict], tools: list[dict] | None, effort: str | None) -> int:
    if _TOK is None:
        return len(json.dumps(messages, ensure_ascii=False)) // 3 + (len(json.dumps(tools)) // 3 if tools else 0)
    msgs = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": json.loads(tc["function"]["arguments"])
                                if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]}}
                               for tc in m["tool_calls"]]
        msgs.append(m)
    kw = {"reasoning_effort": effort} if effort else {}
    ids = _TOK.apply_chat_template(msgs, tools=tools or None, tokenize=True, add_generation_prompt=True, **kw)
    return len(ids["input_ids"] if hasattr(ids, "keys") else ids)


async def chat(request):
    body = await request.json()
    try:
        turn, n = core.next_turn(body["messages"])
        msg = turn.message(n)
        prompt = count_tokens(body["messages"], body.get("tools"), body.get("reasoning_effort"))
        completion = (count_tokens(body["messages"] + [msg], body.get("tools"), body.get("reasoning_effort")) - prompt
                      if _TOK is not None else len(json.dumps(msg)) // 3)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": {"message": f"expert: {type(e).__name__}: {e}", "type": "expert_error"}}, status_code=500)
    usage = {"prompt_tokens": prompt, "completion_tokens": max(1, completion), "total_tokens": prompt + max(1, completion)}
    print(f"{time.strftime('%T')} turn {n} prompt {prompt} completion {completion} "
          f"{[c[0].rsplit('__', 1)[-1] for c in turn.calls]}", flush=True)
    finish = "tool_calls" if turn.calls else "stop"
    if not body.get("stream"):
        return JSONResponse({"id": "expert", "object": "chat.completion", "model": body.get("model"), "usage": usage,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}]})

    def chunk(delta=None, finish=None, **extra):
        d = {"id": "expert", "object": "chat.completion.chunk", "created": int(time.time()), "model": body.get("model"),
             "choices": [] if delta is None and finish is None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}], **extra}
        return f"data: {json.dumps(d)}\n\n".encode()

    async def sse():
        yield chunk({"role": "assistant", "content": ""})
        if msg["reasoning_content"]:
            yield chunk({"reasoning_content": msg["reasoning_content"]})
        for i, tc in enumerate(msg.get("tool_calls", [])):
            yield chunk({"tool_calls": [{"index": i, **tc}]})
        if msg["content"]:
            yield chunk({"content": msg["content"]})
        yield chunk({}, finish)
        yield chunk(usage=usage)
        yield b"data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"]),
                        Route("/v1/models", lambda r: JSONResponse({"data": [{"id": "expert"}]})),
                        Route("/health", lambda r: JSONResponse({"ok": True}))])


def main():
    global _TOK
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--tokenizer", default="", help="model id or path: real token counts in usage")
    a = ap.parse_args()
    if a.tokenizer:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(a.tokenizer)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
