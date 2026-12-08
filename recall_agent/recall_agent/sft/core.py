"""Scripted experts: for a task template, the turns an efficient agent would take, written as a Python generator.

An expert sees only what the model sees: the user message (sites, task text) and the tool results so far. It yields
one Turn at a time (a short thought and the tool calls) and receives that turn's tool results. It never reads the
task's parameters or the site's database, so every value in a trace comes from the conversation. The expert server
(sft/server.py) puts an expert behind the chat completions API, so the real harness (pi, the recall tools, the
sandbox, the grader) runs the episode and records it like any model's.

  @expert("shop.v3.fraud_hold")
  def fraud_hold(c):
      cards = parse_cards((yield c.lookup("put an order on hold")))
      out = yield c.first("...", 'print(view("/admin"))')      # writes r.py (sft/helper.py), then runs the script
      out = yield c.py("...", "...")                           # python3 - <<'EOF' / from r import * / ... / EOF
      yield c.done("...", "Put 15 orders on hold.")
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .helper import helper_text

LOOKUP, REPLAY, BASH = "mcp__recall__recall_lookup", "mcp__recall__recall_replay", "bash"
NAV, SNAP, CLICK, SELECT, TYPE = ("mcp__browser__browser_navigate", "mcp__browser__browser_snapshot", "mcp__browser__browser_click",
                                  "mcp__browser__browser_select_option", "mcp__browser__browser_type")
EXPERTS: dict[str, callable] = {}


BROWSER_FIRST_EXPERTS: set[str] = set()


def expert(template_id: str, *, browser_first: bool = False):
    def deco(fn):
        EXPERTS[template_id] = fn
        if browser_first:
            BROWSER_FIRST_EXPERTS.add(template_id)
        return fn
    return deco


@dataclass
class Turn:
    think: str
    calls: list[tuple[str, dict]]
    single: bool = True  # the generator gets the one result as a string, not a list
    content: str = ""

    def message(self, turn_no: int) -> dict:
        msg = {"role": "assistant", "content": self.content, "reasoning_content": self.think}
        if not self.calls:
            return msg
        return {**msg, "tool_calls": [{"id": f"call_{turn_no}_{i}", "type": "function",
                                "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}
                               for i, (n, a) in enumerate(self.calls)]}


@dataclass
class Card:
    id: str
    method: str
    path: str
    params: list[str] = field(default_factory=list)
    text: str = ""


def parse_cards(text: str) -> list[Card]:
    """The cards of a recall_lookup result ("card <id>: METHOD /path ..." blocks)."""
    out = []
    for block in re.split(r"\n(?=card \S+: )", text or ""):
        m = re.match(r"card (\S+): (\w+) (\S+)", block)
        if m:
            pm = re.search(r"^params: (.*)$", block, re.M)
            names = re.findall(r"(?:^|; )([\w\[\]\.-]+)\(", pm.group(1)) if pm else []
            out.append(Card(m.group(1), m.group(2), m.group(3), names, block))
    return out


# Fixed wording (measured on the served model with sft/lab.py: short notes and "Let me ..." score far better than
# full sentences; one action per thought; no URLs in thoughts).
T_RECALL = "Let me check recall first."
T_HELPER = "Let me write a helper script and look at the {page} page."


def card_note(card: Card | None, does: str) -> str:
    """The thought's sentence about one action's recorded request: 'Card <id> <does>: METHOD /path with a, b.'"""
    if card is None:
        return "No cards."
    return f"Card {card.id} {does}: {card.method} {card.path}" + (f" with {', '.join(card.params)}." if card.params else ".")


def ref(snapshot: str, role: str, name: str | None = None) -> str:
    """The [ref=..] of the first `role "name"` element in a browser snapshot (name: a regex; None: any name)."""
    pat = rf'{role}' + (rf' "{name}"' if name is not None else r'(?: "[^"]*")?') + r'[^\n]*?\[ref=(\w+)\]'
    m = re.search(pat, snapshot)
    if not m:
        raise RuntimeError(f"no {role} {name!r} in the snapshot")
    return m.group(1)


def link(snapshot: str, name: str) -> str:
    """The /url of the link called `name` (a regex) in a browser snapshot."""
    m = re.search(rf'link "{name}"[^\n]*\n\s*- /url: (\S+)', snapshot)
    if not m:
        raise RuntimeError(f"no link {name!r} in the snapshot")
    return m.group(1).strip('"')


def find_card(cards: list[Card], method: str, path_part: str) -> Card | None:
    return next((c for c in cards if c.method == method and path_part in c.path), None)


class Ctx:
    """What the expert knows at the start: the sites and the task text. p: the template's fields as written in the
    task text (strings)."""

    def __init__(self, template_id: str, user_text: str, intent: str, params: dict, sites: dict[str, str], site: str):
        self.template_id, self.user_text, self.intent, self.p = template_id, user_text, intent, params
        self.sites, self.site, self.base = sites, site, sites[site]

    # ------------------------------------------------------------------ turns
    def lookup(self, intent: str, site: str | None = None, think: str = T_RECALL) -> Turn:
        """Turn 0 of every trace: one recall_lookup with a few words of the task as the intent."""
        return Turn(think, [(LOOKUP, {"site": site or self.site, "intent": intent})])

    def lookups(self, *queries: tuple[str, str], think: str = T_RECALL) -> Turn:
        """Turn 0 with several lookups (other sites, or two actions): (site, intent) each. The generator gets a list
        of results."""
        return Turn(think, [(LOOKUP, {"site": s, "intent": i}) for s, i in queries], single=False)

    @staticmethod
    def script(code: str) -> str:
        return "python3 - <<'EOF'\nfrom r import *\n" + code.strip("\n") + "\nEOF"

    def first(self, think: str, code: str) -> Turn:
        """The first script of an episode: write the helper file, then run `code`."""
        helper = helper_text(self.sites, self.site, browser_first=self.template_id in BROWSER_FIRST_EXPERTS)
        cmd = "cat > r.py <<'EOF'\n" + helper.strip("\n") + "\nEOF\n" + self.script(code)
        return Turn(think, [(BASH, {"command": cmd})])

    def py(self, think: str, code: str) -> Turn:
        return Turn(think, [(BASH, {"command": self.script(code)})])

    # ------------------------------------------------------------------ the browser (as a computer-use agent)
    def browse(self, think: str, path: str, site: str | None = None) -> Turn:
        """Open a page in the tab and read it: browser_navigate, then browser_snapshot. The generator gets the
        snapshot text (use `.single_last`)."""
        url = path if path.startswith("http") else (self.sites[site] if site else self.base) + path
        return Turn(think, [(NAV, {"url": url}), (SNAP, {})], single=False)

    def act(self, think: str, *steps: tuple[str, str, str, str | None]) -> Turn:
        """Use the page: steps of ("select"|"click"|"type", element description, ref, value). The generator gets the
        list of results."""
        calls = []
        for kind, element, ref, value in steps:
            if kind == "select":
                calls.append((SELECT, {"element": element, "target": ref, "values": [value]}))
            elif kind == "type":
                calls.append((TYPE, {"element": element, "target": ref, "text": value}))
            else:
                calls.append((CLICK, {"element": element, "target": ref}))
        return Turn(think, calls, single=False)

    def reply(self, think: str, answer, status: str = "success") -> Turn:
        text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
        if status == "infeasible" and not text.lower().startswith("not possible"):
            text = "Not possible: " + text
        return Turn(think, [], content=text.strip() or think)

    done = reply  # Existing generators produce a plain final reply through the same method.


def intent_regex(intent: str) -> re.Pattern:
    """A template's intent format string as a pattern: each {field} matches any text (possibly empty)."""
    parts = re.split(r"\{(\w+)\}", intent)
    pat, seen = "", set()
    for i, part in enumerate(parts):
        if i % 2 == 0:
            pat += re.escape(part)
        elif part in seen:
            pat += f"(?P={part})"
        else:
            seen.add(part)
            pat += f"(?P<{part}>.*?)"
    return re.compile("^" + pat + "$", re.S)


def parse_user(text: str) -> tuple[str, dict[str, str], str]:
    """(main site, {site: base url}, task text) from the harness's user message."""
    m = re.match(r"Site: (\w+) \((\S+?)\)\.", text)
    if not m:
        raise ValueError(f"not a task message: {text[:80]!r}")
    sites = {m.group(1): m.group(2)}
    for name, url in re.findall(r"Also open in this task: (\w+) \((\S+?)\)\.", text):
        sites[name] = url
    task = re.search(r"^Task: (.*?)(?:\nLimit: .*|\nHint: .*)?\Z", text, re.M | re.S)
    return m.group(1), sites, task.group(1).strip()


def find_expert(user_text: str):
    """(expert fn, Ctx) for a task message; the template is found by its intent wording."""
    from ..tasks.templates import TEMPLATES
    site, sites, task = parse_user(user_text)
    hits = []
    for tid, fn in EXPERTS.items():
        m = intent_regex(TEMPLATES[tid].intent).match(task)
        if m:
            hits.append((tid, fn, m.groupdict()))
    if len(hits) != 1:
        raise LookupError(f"{len(hits)} experts match the task {task[:100]!r}: {[h[0] for h in hits]}")
    tid, fn, params = hits[0]
    return fn, Ctx(tid, user_text, task, params, sites, site)


def text_of(content) -> str:
    if isinstance(content, list):
        return "".join(x.get("text", "") for x in content if isinstance(x, dict))
    return content or ""


def next_turn(messages: list[dict]) -> tuple[Turn, int]:
    """The expert's next turn for a conversation as the harness sends it (system, user, then assistant turns with
    their tool results). The generator is run again from the start and fed the recorded results; every turn it yields
    on the way must be the turn that was recorded. Returns (turn, its number from 0)."""
    user = next(text_of(m["content"]) for m in messages if m["role"] == "user")
    fn, ctx = find_expert(user)
    turns: list[tuple[dict, list[str]]] = []
    for m in messages:
        if m["role"] == "assistant":
            turns.append((m, []))
        elif m["role"] == "tool":
            turns[-1][1].append(text_of(m["content"]))
        elif m["role"] == "user" and turns:
            raise RuntimeError(f"unexpected user message after the task (a nudge or a compaction): {text_of(m['content'])[:200]!r}")
    gen = fn(ctx)
    turn = next(gen)
    for n, (msg, results) in enumerate(turns):
        sent = [(tc["function"]["name"], tc["function"]["arguments"]) for tc in msg.get("tool_calls") or []]
        sent = [(name, json.loads(a) if isinstance(a, str) else a) for name, a in sent]
        if sent != [(name, a) for name, a in turn.calls]:
            raise RuntimeError(f"turn {n}: the recorded calls differ from the expert's (not deterministic?)")
        if len(results) != len(turn.calls):
            raise RuntimeError(f"turn {n}: {len(results)} results for {len(turn.calls)} calls")
        try:
            turn = gen.send(results[0] if turn.single else results)
        except StopIteration:
            raise RuntimeError(f"turn {n}: the expert ended without a final reply") from None
    return turn, len(turns)
