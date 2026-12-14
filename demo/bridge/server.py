"""Local bridge between the Recall Agent side panel and the model.

The panel connects over a WebSocket and sends a task. The bridge runs the eval harness's agent loop
(recall_agent.harness.agent.run_episode: same system prompt, tools, context compaction and harness config) against an
OpenAI-compatible endpoint, and executes every tool call by asking the panel to act on the user's tab.

Recall semantics are the eval harness's "python" recall backend (harness/recorder.py + harness/replay.py), which gives
the same tool outputs as the browser-recall daemon without CDP access to the user's browser:
  - page snapshots, the replay's CSRF token read, live form values, fetch and response render run the harness's own
    in-page JS inside the tab (extension/recall_js.js, generated from the harness by gen_recall_js.py);
  - cards are built by harness Recorder from the traffic the extension captured, noted as the eval's chain steps note
    them (chain.recorder_note: page titles and clicked labels, never the task), and stored by the extension
    (chrome.storage.local, per origin);
  - requests the extension saw during normal browsing (redacted, see extension/redact.js) become cards too, so a
    task can replay what the user once did by hand.

Safety: clicks, Enter-submits, page opens and replays that look like buy/pay/delete/send/message/transfer/refund/
cancel wait for Allow in the panel (see Gate). Cards never hold cookies, auth headers, passwords or tokens
(privacy.py).

Run:  uv run python server.py
env:  RECALL_BASE_URL, RECALL_MODEL, RECALL_API_KEY       the model (OpenAI-compatible chat completions with tools)
      RECALL_MAX_TURNS (30), RECALL_MAX_TOKENS, RECALL_EXTRA_BODY (JSON, e.g. chat_template_kwargs)
      RECALL_HARNESS                                     harness settings JSON, as for the eval
      STT_BASE_URL, STT_MODEL, STT_API_KEY              speech-to-text for the mic in Brave (OpenAI-compatible
                                                         /audio/transcriptions, e.g. Whisper or Voxtral)
      BRIDGE_HOST (127.0.0.1), BRIDGE_PORT (8765)
"""
from __future__ import annotations

import asyncio
import base64
import itertools
import json
import os
import re
import statistics
import time
from types import SimpleNamespace
from urllib.parse import urljoin, urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from openai import AsyncOpenAI

from privacy import redact_card
from recall_agent.chain import recorder_note
from recall_agent.harness import config as harness_config
from recall_agent.harness.agent import run_episode
from recall_agent.harness.browser import MAX_HEADER, MAX_OPTIONS, render_diff, render_snapshot
from recall_agent.harness.recorder import RecallStore, Recorder
from recall_agent.harness.replay import _FETCH_JS, _FORM_JS, _RENDER_JS, _TOKEN_JS, _pattern_re, notice
from recall_agent.harness.tools import ToolEnv

BASE_URL = os.environ.get("RECALL_BASE_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("RECALL_MODEL", "inkling-2-mini")
API_KEY = os.environ.get("RECALL_API_KEY", "EMPTY")
MAX_TURNS = int(os.environ.get("RECALL_MAX_TURNS", "30"))
MAX_TOKENS = int(os.environ["RECALL_MAX_TOKENS"]) if os.environ.get("RECALL_MAX_TOKENS") else None
EXTRA_BODY = json.loads(os.environ["RECALL_EXTRA_BODY"]) if os.environ.get("RECALL_EXTRA_BODY") else None

CONFIRM_TIMEOUT_S = 180
EPISODE_TIMEOUT_S = 900
SNAP_ARGS = {"max_header": MAX_HEADER, "max_opts": MAX_OPTIONS}


class PanelGone(Exception):
    pass


class Conn:
    """One connected side panel: request/response calls into the extension plus event streaming."""

    def __init__(self, ws: WebSocket):
        self.ws, self.ids = ws, itertools.count(1)
        self.pending: dict[int, asyncio.Future] = {}
        self.page = RemotePage(self)
        self.task: asyncio.Task | None = None
        self.closed = False

    async def send(self, msg: dict):
        if self.closed:
            raise PanelGone("side panel disconnected")
        await self.ws.send_text(json.dumps(msg, default=str))

    async def emit(self, kind: str, **kw):
        try:
            await self.send({"type": "event", "kind": kind, **kw})
        except Exception:
            pass

    async def _request(self, msg: dict, timeout: float):
        i = next(self.ids)
        fut = asyncio.get_running_loop().create_future()
        self.pending[i] = fut
        try:
            await self.send({**msg, "id": i})
            return await asyncio.wait_for(fut, timeout)
        finally:
            self.pending.pop(i, None)

    async def call(self, op: str, args: dict | None = None, timeout: float = 45):
        r = await self._request({"type": "call", "op": op, "args": args or {}}, timeout)
        if r.get("url"):
            self.page.url = r["url"]
        if not r.get("ok"):
            raise RuntimeError(r.get("error") or f"{op} failed")
        return r.get("data")

    async def confirm(self, text: str, reason: str) -> bool:
        try:
            r = await self._request({"type": "confirm", "text": text, "reason": reason}, CONFIRM_TIMEOUT_S)
            return bool(r.get("ok"))
        except (asyncio.TimeoutError, PanelGone):
            return False

    def resolve(self, msg: dict):
        fut = self.pending.get(msg.get("id"))
        if fut and not fut.done():
            fut.set_result(msg)

    def close(self):
        self.closed = True
        for fut in self.pending.values():
            if not fut.done():
                fut.set_exception(PanelGone("side panel disconnected"))
        if self.task:
            self.task.cancel()


class RemotePage:
    """Just enough of a Playwright Page for harness.replay: url, goto, and evaluate of the replay's in-page JS, which
    the extension runs from its generated copy (recall_js.js) of the same source."""

    FNS = {_TOKEN_JS: "TOKEN", _FORM_JS: "FORM", _FETCH_JS: "FETCH", _RENDER_JS: "RENDER"}

    def __init__(self, conn: Conn):
        self.conn, self.url = conn, ""

    async def goto(self, url: str):
        await self.conn.call("goto", {"url": url})

    async def evaluate(self, js: str, arg=None):
        fn = self.FNS.get(js)
        if fn is None:
            raise NotImplementedError("only the replay's own snippets run in the user's tab")
        return await self.conn.call("page_eval", {"fn": fn, "arg": arg}, timeout=60)


class RemoteSession:
    """harness BrowserSession's interface, executed by the extension in the user's current tab (same snapshot JS,
    same rendering, same diff_snapshots setting)."""

    def __init__(self, conn: Conn):
        self.conn, self.page, self.last_snapshot = conn, conn.page, ""
        self._last: dict | None = None

    async def _snap(self, op: str, args: dict | None = None, after_action: bool = False, part: int = 1) -> str:
        cur = await self.conn.call(op, {**(args or {}), **SNAP_ARGS})
        diff = render_diff(self._last, cur) if after_action and harness_config.CFG.diff_snapshots else None
        self._last = cur
        self.last_snapshot = diff or render_snapshot(cur, part)
        return self.last_snapshot

    async def open(self, url):
        return await self._snap("open", {"url": url})

    async def click(self, ref):
        return await self._snap("click", {"ref": ref}, after_action=True)

    async def type(self, ref, text, submit=False):
        return await self._snap("type", {"ref": ref, "text": text, "submit": submit}, after_action=True)

    async def select(self, ref, value):
        return await self._snap("select", {"ref": ref, "value": value}, after_action=True)

    async def snapshot(self, after_action: bool = False, part: int = 1):
        return await self._snap("snapshot", after_action=after_action, part=part)

    def describe(self, ref: str) -> str:
        """The element's line in the last full snapshot the model saw (its full list of elements)."""
        if self._last:
            for e in self._last.get("elements") or []:
                if e.startswith(f"[{ref}] "):
                    return e.split("] ", 1)[1]
        m = re.search(rf"^\[{re.escape(str(ref))}\] (.*)$", self.last_snapshot, re.M)
        return m.group(1) if m else ""


# ----------------------------------------------------------------------------------------------- confirm gate
# Irreversible actions (money, deletion, messages to people) need a click from the user first. Text is split into words
# first (camelCase, /, _, - and the like), so `deleteItem`, `/orders/{id}/cancel` and a GraphQL `RemoveStar` match.
_ACTS = (r"buy|purchase|checkout|check out|place order|order now|pay|delete|remove|destroy|erase|trash|wipe|send|transfer|"
         r"withdraw|refund|cancel|unsubscribe|deactivate|close account")
RISKY = re.compile(rf"\b({_ACTS}|payment|message|reply|forward)(s|es|ed|d|ing)?\b", re.I)  # writes
RISKY_GET = re.compile(rf"\b({_ACTS})(s|es|ed|d|ing)?\b", re.I)  # reads/navigation: verbs only (a /messages list is fine)


def words(s: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(s))
    return re.sub(r"[\s/_\-.:{}()\[\]\"'=,|?&#+]+", " ", s)


def replay_risk(card: dict, params: dict) -> str | None:
    """Why replaying this card with these params needs the user's OK, or None. Uses everything that names the action:
    method, URL pattern, the effect (not the recorder's note of the session), the page it was sent from, param names,
    protocol fields (GraphQL operationName/query, JSON-RPC method) and, for writes, the values the model passes."""
    method = card["method"].upper()
    effect = (card.get("effect") or "").split("; recorded for:")[0]
    proto = [str(p.get("example"))[:300] for p in card["params"] if p["name"] in ("operationName", "query", "method")]
    text = " ".join([card["url_pattern"], " ".join(p["name"] for p in card["params"]), *proto])
    if method == "DELETE":
        return "DELETE request"
    if method in ("GET", "HEAD"):
        m = RISKY_GET.search(words(text))
    else:
        m = RISKY.search(words(" ".join([text, effect, card.get("page") or "", json.dumps(params or {}, default=str)])))
    return f"looks like '{m.group(0)}'" if m else None


class DemoEnv(ToolEnv):
    """ToolEnv plus: live events for the panel, user confirmation for risky actions, site-name normalisation."""

    def __init__(self, conn: Conn, session: RemoteSession, store: RecallStore, site: str, origin: str):
        super().__init__(session, store, {})  # no rebasing: cards replay against the origin they were recorded on
        self.conn, self.site, self.origin = conn, site, origin
        self.ids = itertools.count(1)
        self.baselines: list[dict] = []

    async def _risk(self, name: str, args: dict) -> str | None:
        if name == "browser_open":
            u = urlsplit(urljoin(self.session.page.url or self.origin + "/", str(args.get("url", ""))))
            m = RISKY_GET.search(words(u.path + " " + u.query))
            return f"Open {u.path}{'?' + u.query if u.query else ''} (looks like '{m.group(0)}')" if m else None
        if name == "browser_click" or (name == "browser_type" and args.get("submit")):
            ref = str(args.get("ref", ""))
            live = await self.conn.call("describe", {"ref": ref, "submit": name == "browser_type"})
            desc = self.session.describe(ref)
            m = RISKY.search(words(f"{desc} {live or ''}"))
            if m:
                return f"{'Click' if name == 'browser_click' else 'Submit'} {desc or live} (looks like '{m.group(0)}')"
        if name == "recall_replay":
            card = self.store.get(str(args.get("card_id")))
            if card:
                why = replay_risk(card, args.get("params") or {})
                if why:
                    return f"Replay {card['method']} {card['url_pattern']} with {json.dumps(args.get('params') or {})} ({why})"
        return None

    async def call(self, name: str, args: dict) -> str:
        if name == "recall_lookup":
            args = {**args, "site": self.site}  # the model may say "shop" or a URL; cards are keyed by this tab's host
        i = next(self.ids)
        shown = dict(args)
        if name == "browser_click":
            shown["label"] = self.session.describe(args.get("ref", ""))
        await self.conn.emit("tool_call", id=i, name=name, args=shown)
        t0 = time.monotonic()
        if name == "recall_replay":
            card = self.store.get(str(args.get("card_id")))
            if card and card.get("origin", "").rstrip("/") != self.origin:
                out = f"error: card {card['id']} belongs to {card['origin']}, not this tab's site {self.origin}"
                await self.conn.emit("tool_result", id=i, text=out, error=True, ms=0)
                return out
        try:
            risk = await self._risk(name, args)
        except Exception as e:  # fail closed: if the action cannot be described, ask
            risk = f"{name} {json.dumps(args)[:200]} (could not check it: {type(e).__name__})"
        if risk:
            ok = await self.conn.confirm(risk + "?", "This looks like a purchase, payment, deletion or message. "
                                         "The agent will not do it without your OK.")
            if not ok:
                out = "blocked: the user declined this action. Do not retry it; explain what was declined in your final response."
                await self.conn.emit("blocked", id=i)
                await self.conn.emit("tool_result", id=i, text=out, error=True, ms=round((time.monotonic() - t0) * 1000))
                return out
        out = await super().call(name, args)
        await self.conn.emit("tool_result", id=i, text=out[:4000], error=out.startswith("error"),
                             ms=round((time.monotonic() - t0) * 1000))
        if name == "recall_replay" and "check_passed: True" in out:
            card = self.store.get(str(args.get("card_id"))) or {}
            if card.get("recorded"):
                self.baselines.append(card["recorded"])
            used = {k: card.get(k) for k in ("id", "origin", "method", "url_pattern", "body_type", "effect", "page", "success")}
            used["params"] = [{k: p.get(k) for k in ("name", "source", "type", "required")} for p in card.get("params") or []]
            used["csrf"] = bool(card.get("csrf"))
            await self.conn.emit("recalled", id=i, card_id=card.get("id"), baseline=card.get("recorded"), card=used)
        return out


class TapClient:
    """Wraps the OpenAI client to stream the model's plan/thinking text to the panel."""

    def __init__(self, inner, conn: Conn):
        self.inner, self.conn = inner, conn
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        resp = await self.inner.chat.completions.create(**kw)
        if resp.choices:
            msg = resp.choices[0].message
            for text in (getattr(msg, "reasoning_content", None), msg.content):
                if text and text.strip():
                    await self.conn.emit("thinking", text=text.strip()[:600])
        return resp


class _Cookies:
    """Stands in for a Playwright BrowserContext so Recorder can match CSRF tokens to cookies (memory only)."""

    def __init__(self, cookies: list[dict]):
        self._c = cookies

    async def cookies(self):
        return self._c


def _entry(e: dict, netloc: str) -> dict | None:
    u = urlsplit(e.get("url", ""))
    kind, method = e.get("kind"), (e.get("method") or "GET").upper()
    if u.netloc != netloc or not e.get("status"):
        return None
    if not (kind in ("xhr", "fetch") or (kind == "document" and (method != "GET" or u.query))):
        return None
    return {"site": netloc, "method": method, "url": e["url"], "kind": kind,
            "headers": {k.lower(): v for k, v in (e.get("headers") or {}).items()}, "body": e.get("body") or "",
            "status": e["status"], "location": e.get("location") or "", "resp_type": e.get("resp_type") or "",
            "resp": (e.get("resp") or "")[:2000] if kind != "document" else "", "referer": e.get("referer") or "",
            "t": e.get("t") or time.time()}


def _recorder(captured: dict) -> Recorder:
    """Extension traffic of one task -> harness Recorder (entries, recent pages, form-POST landings)."""
    netloc = urlsplit(captured.get("origin") or "").netloc
    rec = Recorder()
    rec.context = _Cookies(captured.get("cookies") or [])
    pages = [p if isinstance(p, dict) else {"url": "", "html": p} for p in (captured.get("pages") or [])][-30:]
    rec.pages, rec.page_urls = [p.get("html") or "" for p in pages], [p.get("url") or "" for p in pages]
    for e in captured.get("entries") or []:
        x = _entry(e, netloc)
        if x:
            rec.entries.append(x)
    for e in rec.entries:  # a form POST that redirected: the notice on the page it landed on (success message)
        if e["kind"] == "document" and e["method"] != "GET" and e["location"]:
            dest = urlsplit(urljoin(e["url"], e["location"])).path
            for p in pages:
                if urlsplit(p.get("url") or "").path == dest:
                    msg, err = notice(p.get("html") or "")
                    if msg:
                        rec.landings[(e["method"], e["url"])] = ("error" if err else "ok", msg)
    return rec


def _safe(cards: list[dict]) -> list[dict]:
    return [c for c in (redact_card(c) for c in cards) if c]


async def build_cards(captured: dict, trajectory: list[dict] | None = None, note: str | None = None) -> list[dict]:
    """Cards from one task's traffic, noted like the eval's chain steps (pages seen, labels clicked)."""
    rec = _recorder(captured)
    if note is None:
        note = recorder_note(rec, trajectory or [])
    return _safe(await rec.build_cards(note=note))


async def build_browsing_cards(entries: list[dict], origin: str) -> list[dict]:
    """Cards from requests the extension saw during normal browsing (already redacted). The user's own time on the page
    before each request is the baseline that a replay saves (recorded.source = 'browsing')."""
    netloc = urlsplit(origin).netloc
    rec = Recorder()
    rec.entries = [x for e in entries if (x := _entry(e, netloc))]
    cards = await rec.build_cards(note="")
    src = {k: v for e in entries for k, v in (e.get("csrf_src") or {}).items()}
    for c in cards:
        c["effect"] = c["effect"] + "; seen while browsing"
        if c.get("csrf") and c["csrf"]["field"] in src:
            c["csrf"]["from"] = src[c["csrf"]["field"]]
        pat = re.compile(_pattern_re(c["url_pattern"]))
        secs = [e["user_s"] for e in entries if e.get("user_s") and (e.get("method") or "GET").upper() == c["method"]
                and pat.match(urlsplit(e["url"]).path)]
        if secs:
            c["recorded"] = {"source": "browsing", "wall_s": round(statistics.median(secs), 1), "tool_calls": None,
                             "browser_actions": None}
    return _safe(cards)


class Bridge:
    def __init__(self, client=None, model: str = MODEL, stt=None):
        self.client = client or AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
        self.model = model
        self.stt = stt
        self.episodes: list[dict] = []

    async def transcribe(self, audio: bytes, mime: str) -> str:
        if self.stt is None:
            if not os.environ.get("STT_BASE_URL"):
                raise RuntimeError("speech-to-text is not configured: set STT_BASE_URL, STT_MODEL, STT_API_KEY")
            self.stt = AsyncOpenAI(base_url=os.environ["STT_BASE_URL"], api_key=os.environ.get("STT_API_KEY", "EMPTY"))
        ext = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/wav": "wav"}.get(mime.split(";")[0], "webm")
        r = await self.stt.audio.transcriptions.create(model=os.environ.get("STT_MODEL", "whisper-1"),
                                                       file=(f"speech.{ext}", audio, mime))
        return getattr(r, "text", "") or ""

    async def run_task(self, conn: Conn, text: str):
        t0 = time.monotonic()
        await conn.emit("start")
        await conn.emit("user", text=text)
        ep = {"task": text, "answer": None, "error": None}
        try:
            tab = await conn.call("tab_info")
            u = urlsplit(tab["url"])
            origin, site = f"{u.scheme}://{u.netloc}", u.netloc
            store = RecallStore()
            seen = await build_browsing_cards(await conn.call("get_obs", {"origin": origin}), origin)
            store.add(seen)  # first: a card recorded during a task (same endpoint, same id) replaces it
            store.add(await conn.call("get_cards", {"origin": origin}))
            ep["n_cards_preloaded"], ep["n_browsing_cards"] = len(store.all()), len(seen)
            await conn.call("rec_start")
            env = DemoEnv(conn, RemoteSession(conn), store, site, origin)
            prompt = (f"Site: {site} ({origin}). The browser is open at {tab['url']} and you are logged in.\n"
                      f"Task: {text}\nYou have at most {MAX_TURNS} turns.")
            r = await asyncio.wait_for(run_episode(TapClient(self.client, conn), self.model, env, prompt,
                                                   max_turns=MAX_TURNS, max_tokens=MAX_TOKENS, extra_body=EXTRA_BODY),
                                       EPISODE_TIMEOUT_S)
            wall = round(time.monotonic() - t0, 2)
            stats = {"tool_calls": r["n_tool_calls"], "browser_actions": r["n_browser_actions"],
                     "replays": r["n_replays"], "replay_failures": r["n_replay_failures"], "wall_s": wall,
                     "model_s": round(r["model_time_s"], 2), "tokens": r["prompt_tokens"] + r["completion_tokens"]}
            cards = await build_cards(await conn.call("rec_collect"), r["trajectory"])
            for c in cards:
                c["recorded"] = {k: stats[k] for k in ("tool_calls", "browser_actions", "wall_s")}
            stored = await conn.call("store_cards", {"origin": origin, "cards": cards}) if cards else {"added": 0}
            ep.update(answer=r["answer"], error=r["error"], stats=stats, by_name=r["tool_calls_by_name"],
                      cards=cards, cards_added=stored["added"], baseline=env.baselines[0] if env.baselines else None,
                      trajectory=r["trajectory"])
            if r["error"]:
                await conn.emit("error", text=r["error"])
            await conn.emit("answer", text=r["answer"] or ("Done." if r["finished"] else "Stopped before finishing."))
            await conn.emit("summary", stats=stats, baseline=ep["baseline"], cards_added=stored["added"])
        except asyncio.CancelledError:
            ep["error"] = "stopped by user"
            await conn.emit("error", text="Stopped.")
            try:
                await conn.call("rec_collect", timeout=5)
            except Exception:
                pass
        except Exception as e:
            ep["error"] = f"{type(e).__name__}: {e}"
            await conn.emit("error", text=ep["error"])
        finally:
            self.episodes.append(ep)
            await conn.emit("end")

    async def handle_request(self, conn: Conn, msg: dict):
        """Panel -> bridge requests: build cards from browsing entries (export), transcribe a voice clip."""
        reply = {"type": "reply", "id": msg.get("id"), "ok": True}
        try:
            if msg["type"] == "build_cards":
                cards = []
                for origin, entries in (msg.get("obs") or {}).items():
                    cards += await build_browsing_cards(entries or [], origin)
                reply["cards"] = cards
            elif msg["type"] == "transcribe":
                reply["text"] = await self.transcribe(base64.b64decode(msg["audio"]), msg.get("mime") or "audio/webm")
        except Exception as e:
            reply.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
        try:
            await conn.send(reply)
        except Exception:
            pass


def create_app(bridge: Bridge | None = None) -> FastAPI:
    bridge = bridge or Bridge()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.bridge = bridge

    @app.get("/health")
    def health():
        return {"ok": True, "model": bridge.model, "episodes": len(bridge.episodes),
                "harness": harness_config.as_dict() | {"recall_backend": "python (in-tab replay)"}}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        # Only the extension's own pages may connect (a web page could otherwise drive the user's tabs).
        o = ws.headers.get("origin") or ""
        if not (o.startswith("chrome-extension://") or o == ""):
            await ws.close(code=1008)
            return
        await ws.accept()
        conn = Conn(ws)
        side: set[asyncio.Task] = set()
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                t = msg.get("type")
                if t in ("result", "confirm_reply"):
                    conn.resolve(msg)
                elif t == "task":
                    if conn.task and not conn.task.done():
                        await conn.emit("error", text="A task is already running.")
                    else:
                        conn.task = asyncio.create_task(bridge.run_task(conn, msg.get("text", "")))
                elif t in ("build_cards", "transcribe"):
                    job = asyncio.create_task(bridge.handle_request(conn, msg))
                    side.add(job)
                    job.add_done_callback(side.discard)
                elif t == "stop" and conn.task:
                    conn.task.cancel()
        except WebSocketDisconnect:
            pass
        finally:
            conn.close()

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host=os.environ.get("BRIDGE_HOST", "127.0.0.1"),
                port=int(os.environ.get("BRIDGE_PORT", "8765")), log_level="info")
