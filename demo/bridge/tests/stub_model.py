"""A scripted stand-in for the OpenAI client: each step looks at the last tool output and emits one tool call."""
from __future__ import annotations

import itertools
import json
import re
from types import SimpleNamespace

_ids = itertools.count(1)


def ref(snapshot: str, pattern: str) -> str:
    m = re.search(r"\[(e\d+)\] " + pattern, snapshot)
    assert m, f"no element matching {pattern!r} in snapshot:\n{snapshot[:1500]}"
    return m.group(1)


class ScriptedClient:
    """`load(steps)` before each episode. A step is f(last_tool_output, messages) -> (thought, tool_name, args)."""

    def __init__(self):
        self.steps: list = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def load(self, steps: list):
        self.steps = list(steps)

    async def _create(self, *, messages, **_):
        last = messages[-1]["content"] if messages[-1]["role"] == "tool" else ""
        thought, name, args = self.steps.pop(0)(last, messages)
        tc = SimpleNamespace(id=f"call_{next(_ids)}", type="function",
                             function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        # The harness now finishes on a text response without a tool call.
        msg = (SimpleNamespace(content=args["answer"], tool_calls=None) if name == "done"
               else SimpleNamespace(content=thought, tool_calls=[tc]))
        n = sum(len(str(m.get("content") or "")) for m in messages) // 4
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if msg.tool_calls else "stop")],
                               usage=SimpleNamespace(prompt_tokens=n, completion_tokens=30))


def site_of(messages) -> str:
    return re.search(r"Site: (\S+)", messages[1]["content"]).group(1)
