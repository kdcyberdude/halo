"""The episode store (written by the actor) and the round builder (run by the trainer).

Row unit: one model call = the prompt exactly as it was sent -> that call's reply. pi rewrites history on most calls,
so calls of one episode do not share a prefix and rollouts of one task do not share prompts; a row therefore carries
its EPISODE's advantage (z-norm of the episode reward within the rollouts of the same task instance and condition) and
its own loss weight, which the trainer reads as stored (runs/train/halo_offline_stream.py).

Weights. With G usable rollouts in the group, every call of an episode weighs 1/G: summed over the episode's calls
that is REINFORCE over the trajectory. The trainer is ~10x slower than the rollouts, so a round samples k of an
episode's n eligible calls uniformly and weighs each n/k times more (capped at max_upweight). Halo divides a row's
loss by `group_size`, so the stored value is G / (n/k * stale_decay**staleness * hint_weight).

Row unit "segment" (windows). Where pi did not rewrite history, consecutive calls extend one prefix; such a run is cut
greedily into windows whose completion (the replies and the tool results between them) stays within completion_cap
tokens by the server's own counts, and a window is one row: the first call's prompt as sent -> every reply of the
window, the loss on the replies only (the trainer's assistant-span mask). One forward pass then trains n_calls
decisions instead of one. A window's id is its first call's id, its staleness its first (oldest) call's.

Window weights. Read in Halo (trainers/grpo/objective/offline_loss.py, loss_type dapo): a row's loss is the SUM over
its supervised tokens of the per-token loss, divided by group_size, and the optimizer step divides by the sum over
its rows of supervised tokens / group_size. A token therefore weighs 1/group_size whichever row holds it, and a row
of several replies already counts each of them in full: the stored value needs no n_calls factor. With k of an
episode's n eligible windows sampled uniformly and each weighed n/k, a call is in the round with probability k/n at
weight (n/k)/G: 1/G in expectation, the call unit's value, so the expected step is the call unit's and only its
variance differs (more calls per row). The formula above is used unchanged, n and k counting windows."""
from __future__ import annotations

import gzip
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from .curriculum import HINT_PREFIX
from .reward import episode_reward, group_advantages

INDEX_KEYS = ("eid", "group", "task_id", "template_id", "site", "seed", "condition", "sample", "level", "size", "hint",
              "success", "end", "grade_detail", "n_turns", "n_tool_calls", "gen_tokens", "n_tool_errors", "par_turns",
              "n_compactions", "n_replays", "loop_stop", "wall_time_s", "prompt_tokens", "completion_tokens",
              "v_min", "v_max", "n_calls", "error", "t")


def approx_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    """Over-estimate (3 chars per token) used only when neither the server's count nor a tokenizer is at hand."""
    return len(json.dumps(messages, ensure_ascii=False)) // 3 + (len(json.dumps(tools)) // 3 if tools else 0)


def _dict_args(msg: dict) -> dict:
    """Tool-call arguments as dicts (the chat template renders them); everything else as sent. Raises ValueError."""
    if not msg.get("tool_calls"):
        return msg
    calls = []
    for tc in msg["tool_calls"]:
        a = tc["function"]["arguments"]
        a = json.loads(a or "{}") if isinstance(a, str) else a
        if not isinstance(a, dict):
            raise ValueError("tool-call arguments are not an object")
        calls.append({"id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": a}})
    return {**msg, "tool_calls": calls}


def _windows(counts: list[tuple[int, int]], completion_cap: float, cap: float) -> list[tuple[int, int]]:
    """A segment's calls, each (prompt_tokens, completion_tokens) as the server counted them, cut greedily into runs
    (first, last): a run's completion (its replies and what lies between: the last call's prompt + completion minus
    the first call's prompt) stays within completion_cap and the row (the last call's prompt + completion) within cap.
    A call over a cap on its own is a run of one."""
    runs, a = [], 0
    for b, (p, q) in enumerate(counts):
        if b > a and (p + q - counts[a][0] > completion_cap or p + q > cap):
            runs.append((a, b - 1))
            a = b
    return runs + [(a, len(counts) - 1)]


def episode_calls(payload: dict, unit: str = "call", completion_cap: float = float("inf"),
                  cap: float = float("inf")) -> list[dict]:
    """Every trainable row of an episode: {"c": id, "prompt", "completion", "images", "request": index of the model
    request that produced it (for the gateway's per-call record)}. unit "segment" joins consecutive calls of a
    prefix-extending run into windows (_windows): the completion holds the window's replies and the tool results
    between them, "c" is the first call's id (the id it has as a call row), "request" the last call's request, and
    "first" and "n_calls" name the rest. A segment the gateway has no token counts for stays one row per call."""
    out = []
    if unit == "segment":
        meta = payload.get("calls") or []
        counted, base = len(meta) == payload.get("n_requests"), 0
        for seg in payload.get("segments") or []:
            msgs = [_dict_args(m) for m in seg["prompt"] + seg["completion"]]
            n, first, at, images = len(seg["prompt"]), seg["first_call"], seg["calls"], bool(seg.get("images"))
            counts = [(m.get("prompt_tokens"), m.get("completion_tokens")) for m in meta[first: first + len(at)]]
            if at and counted and len(counts) == len(at) and all(p and q is not None for p, q in counts):
                for a, b in _windows(counts, completion_cap, cap):
                    out.append({"c": base + a, "prompt": msgs[: n + at[a]],
                                "completion": msgs[n + at[a]: n + at[b] + 1], "images": images,
                                "request": first + b, "first": first + a, "n_calls": b - a + 1})
            else:
                for j in range(len(at)):
                    out.append({"c": base + j, "prompt": msgs[: n + at[j]], "completion": [msgs[n + at[j]]],
                                "images": images, "request": first + j})
            base += len(at)
        return out
    for seg in payload.get("segments") or []:
        msgs = [_dict_args(m) for m in seg["prompt"] + seg["completion"]]
        n = len(seg["prompt"])
        for j, at in enumerate(seg["calls"]):
            out.append({"c": len(out), "prompt": msgs[: n + at], "completion": [msgs[n + at]],
                        "images": bool(seg.get("images")), "request": seg["first_call"] + j})
    return out


class EpisodeStore:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        (self.dir / "episodes").mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "episodes.jsonl"

    def add(self, rec: dict, payload: dict | None) -> None:
        """rec: INDEX_KEYS; payload: {"segments", "n_requests", "tools", "calls": the gateway's per-request records
        (version, prompt_tokens, completion_tokens), in request order} or None for an
        episode with nothing to train on. The payload file is complete before the index line names it."""
        if payload is not None:
            tmp = self.dir / "episodes" / f"{rec['eid']}.tmp"
            with gzip.open(tmp, "wt") as f:
                json.dump(payload, f)
            os.replace(tmp, self.dir / "episodes" / f"{rec['eid']}.json.gz")
        line = json.dumps({**{k: rec.get(k) for k in INDEX_KEYS}, "payload": payload is not None})
        with open(self.index_path, "a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def index(self) -> list[dict]:
        if not self.index_path.exists():
            return []
        out = []
        for line in self.index_path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut by a crash: the episode is rerun
                continue
        return out

    def payload(self, eid: str) -> dict:
        with gzip.open(self.dir / "episodes" / f"{eid}.json.gz", "rt") as f:
            return json.load(f)

    def done_eids(self) -> set[str]:
        return {r["eid"] for r in self.index()}


def complete_groups(index: list[dict], samples: int) -> dict[str, list[dict]]:
    groups = defaultdict(dict)
    for r in index:
        groups[r["group"]][r["sample"]] = r  # a rerun replaces the earlier record
    return {g: [eps[k] for k in sorted(eps)] for g, eps in groups.items() if len(eps) >= samples}


def _call_ids(c: dict) -> range:
    """The call ids a row trains: its own, and for a window those of the calls it holds."""
    return range(c["c"], c["c"] + c.get("n_calls", 1))


def _round_files(run_dir: Path) -> list[Path]:
    return sorted((run_dir / "rounds").glob("round-*.json"))


def load_round(run_dir, n: int) -> tuple[list[dict], dict] | None:
    meta = Path(run_dir) / "rounds" / f"round-{n:05d}.json"
    if not meta.exists():
        return None
    rows = [json.loads(x) for x in (meta.with_suffix(".jsonl")).read_text().splitlines() if x.strip()]
    return rows, json.loads(meta.read_text())


def build_round(run_dir, cfg, n: int, latest_version: int, count_tokens=None, reuse: bool = False) -> tuple[list[dict], dict] | None:
    """Round n's rows (the trainer then publishes policy version n), or None while fewer than cfg.min_rows are
    available. A round already written is returned as it is, so a restarted trainer repeats the same step.
    count_tokens(messages, tools) -> int is used for calls the gateway has no token count for.
    reuse=True (no new rollouts for a while: the rollout side is slow or down): rollouts already trained may be trained
    again, groups used least first, then the newest; the staleness limit is extra.reuse_max_staleness."""
    run_dir = Path(run_dir)
    done = load_round(run_dir, n)
    if done is not None:
        return done
    store, rng = EpisodeStore(run_dir), random.Random(cfg.seed * 7919 + n)
    count_tokens = count_tokens or approx_tokens
    used, uses = defaultdict(set), Counter()
    for p in _round_files(run_dir):
        m = json.loads(p.read_text())
        for eid, cs in m["used"].items():
            used[eid].update(cs)
        uses.update(m["groups"])
    groups = complete_groups(store.index(), cfg.samples)
    order = sorted(groups, key=lambda g: ((uses[g] if reuse else 0), -max(e["v_max"] or 0 for e in groups[g]),
                                         -max(e["t"] or 0 for e in groups[g])))
    max_stale = int(cfg.extra.get("reuse_max_staleness", 2 * cfg.max_staleness)) if reuse else cfg.max_staleness
    rows, stats, stale_hist = [], Counter(), Counter()
    now_used, now_groups, hint_rows = defaultdict(list), [], 0
    # extra.trajectories_per_step > 0: a rollout is the unit. Every trainable window of a rollout is taken, in order,
    # and a round is whole rollouts (the trainer makes one optimizer step from that many of them).
    per_step = int(cfg.extra.get("trajectories_per_step", 0))
    for g in order:
        if (stats["trajectories"] >= per_step) if per_step else (len(rows) >= cfg.round_rows):
            break
        if uses[g] >= cfg.max_group_uses and not reuse:
            continue
        eps = [e for e in groups[g] if not e["error"] and e["payload"]]
        if eps and all(latest_version - (e["v_max"] or 0) > max_stale for e in eps):  # every call is too old
            stats["group_stale"] += 1
            continue
        adv, why = group_advantages(eps, cfg)
        if adv is None:
            stats[f"group_{why}"] += 1
            continue
        hinted = bool(eps[0]["hint"])
        took = 0
        for e, a in zip(eps, adv):
            if hinted and cfg.hint_mode == "strip_positive" and a <= 0:
                continue
            hint_room = 10**9 if per_step else int(cfg.max_hint_share * cfg.round_rows) - hint_rows
            if hinted and hint_room <= 0:
                stats["hint_rows_over_share"] += 1
                continue
            payload = store.payload(e["eid"])
            tools, meta = payload.get("tools"), payload.get("calls") or []
            calls = episode_calls(payload, cfg.row_unit, cfg.completion_cap, cfg.cap)
            aligned = bool(meta) and len(meta) == payload.get("n_requests")  # else: the episode's oldest version
            if per_step and not aligned:  # no per-call record: it would fall back to one row per call (~150 rows)
                stats["trajectories_unaligned"] += 1
                continue
            eligible = []
            for c in calls:
                m = meta[min(c["request"], len(meta) - 1)] if aligned else {}
                oldest = meta[c["first"]] if "first" in c else m  # a window is as stale as its first call
                version = oldest.get("version", e["v_min"] or 0)
                staleness = latest_version - version
                if c["images"]:
                    stats["call_images"] += 1
                    continue
                if staleness > max_stale:
                    stats["call_stale"] += 1
                    continue
                prompt = c["prompt"]
                if hinted and cfg.hint_mode == "strip_positive":
                    mark = HINT_PREFIX + e["hint"]
                    if not any(isinstance(x.get("content"), str) and mark in x["content"] for x in prompt):
                        # After a compaction the task text is gone from the prompt and so is the hint; at most the
                        # summary retells it. Whole-rollout rounds keep these windows as they were sent: they are
                        # most of a rollout (94% of the windows of hinted rollouts, measured Dec 7) and hold the
                        # work itself. Sampled rounds leave them out, as before.
                        if not per_step:
                            stats["hint_unstrippable"] += 1
                            continue
                        stats["hint_in_summary"] += 1
                    prompt = [{**x, "content": x["content"].replace(mark, "")} if isinstance(x.get("content"), str) else x
                              for x in prompt]
                tokens = (m["prompt_tokens"] + m["completion_tokens"]) if m.get("prompt_tokens") else \
                    count_tokens(prompt + c["completion"], tools)
                if tokens > cfg.cap:
                    stats["call_over_cap"] += 1
                    continue
                if "first" in c and tokens - oldest["prompt_tokens"] > cfg.completion_cap:  # one reply over the cap:
                    stats["call_over_completion_cap"] += 1  # the trainer refuses a completion it would have to cut
                    continue
                eligible.append((c, prompt, version, max(0, staleness), tokens))
            stats["calls_eligible"] += len(eligible)
            fresh = eligible if reuse else [x for x in eligible if used[e["eid"]].isdisjoint(_call_ids(x[0]))]
            if per_step:
                pick = fresh
                # A rollout that is pushed down (advantage <= 0) is long (a failure is ~1M trainer tokens against
                # ~0.2M for a solve): past extra.negative_tokens its windows are sampled evenly and upweighted, so
                # the step's expected gradient is the whole rollout's. Rollouts that are pushed up stay whole.
                budget, total = float(cfg.extra.get("negative_tokens", 0)), sum(x[4] for x in fresh)
                # Dec 7 22:00 IST: an UNSOLVED rollout is sampled the same way even when it is pushed up (a failure
                # that is less bad than its siblings): the first 18-rollout step held 10 unsolved no-guideline
                # rollouts whole, 496 windows = 2 h for one update. Solved rollouts always stay whole.
                if (a <= 0 or not e.get("success")) and budget and total > budget:
                    keep = set(rng.sample(range(len(fresh)), max(1, int(len(fresh) * budget / total))))
                    pick = [x for i, x in enumerate(fresh) if i in keep]
                    stats["trajectories_sampled"] += 1
                stats["trajectories"] += bool(pick)
                stats["trajectories_partial"] += bool(pick) and len(pick) < len(calls)
            else:
                pick = rng.sample(fresh, min(cfg.rows_per_episode, len(fresh), hint_room if hinted else len(fresh)))
            if not pick:
                continue
            up = min(cfg.max_upweight, len(eligible) / len(pick))
            reward = episode_reward(e, cfg)
            for c, prompt, version, staleness, tokens in pick:
                weight = up * cfg.stale_decay ** staleness * (cfg.hint_weight if hinted else 1.0)
                rows.append({"prompt": prompt, "completions": [c["completion"]], "rewards": [reward], "tools": tools,
                             "advantages": [round(a, 6)], "group_sizes": [len(eps) / weight],
                             "meta": {"eid": e["eid"], "c": c["c"], "group": g, "version": version,
                                      "staleness": staleness, "tokens": tokens, "hinted": hinted,
                                      "condition": e["condition"], "site": e["site"]}})
                if "first" in c:  # a window: what the round's stats and the trainer's mask check read
                    span = meta[c["first"]: c["request"] + 1]
                    rows[-1]["meta"].update(
                        n_calls=c["n_calls"], requests=[c["first"], c["request"]],
                        versions=[version, span[-1].get("version", version)],
                        completion_tokens=tokens - span[0]["prompt_tokens"],
                        reply_tokens=sum(x["completion_tokens"] for x in span))
                now_used[e["eid"]].extend(_call_ids(c))
                stale_hist[staleness] += 1
                hint_rows += hinted
            took += len(pick)
        if took:
            now_groups.append(g)
    stats["rows"], stats["groups"], stats["hint_rows"] = len(rows), len(now_groups), hint_rows
    stats["reuse"] = int(reuse)
    if (stats["trajectories"] < per_step) if per_step else (len(rows) < cfg.min_rows):
        return None
    meta = {"round": n, "latest_version": latest_version, "t": time.time(), "used": dict(now_used), "groups": now_groups,
            "stats": dict(stats), "staleness": {str(k): v for k, v in sorted(stale_hist.items())},
            "tokens_max": max(r["meta"]["tokens"] for r in rows),
            "tokens_mean": sum(r["meta"]["tokens"] for r in rows) / len(rows)}
    out = run_dir / "rounds"
    out.mkdir(exist_ok=True)
    tmp = out / f"round-{n:05d}.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(tmp, out / f"round-{n:05d}.jsonl")
    tmp = out / f"round-{n:05d}.json.tmp"
    tmp.write_text(json.dumps(meta))
    os.replace(tmp, out / f"round-{n:05d}.json")  # the meta is the commit: without it the round is rebuilt
    return rows, meta


def wait_round(run_dir, cfg, n: int, latest_version: int, count_tokens=None, sleep=time.sleep, poll_s: float = 15.0,
               before_poll=None):
    """build_round, polling until enough rows exist; TimeoutError after cfg.wait_rows_s. before_poll() runs ahead of
    every look at the store (two machines: fetch the new episodes). extra.reuse_after_s > 0: after that long without a
    round of new rollouts, a round may retrain earlier ones (build_round reuse=True), so the trainer never sits idle."""
    start = time.monotonic()
    deadline = start + cfg.wait_rows_s
    reuse_after = float(cfg.extra.get("reuse_after_s", 0))
    while True:
        if before_poll:
            before_poll()
        got = build_round(run_dir, cfg, n, latest_version, count_tokens)
        if got is None and reuse_after > 0 and time.monotonic() - start >= reuse_after:
            got = build_round(run_dir, cfg, n, latest_version, count_tokens, reuse=True)
        if got is not None:
            return got
        if time.monotonic() > deadline:
            raise TimeoutError(f"round {n}: fewer than {cfg.min_rows} trainable rows after {cfg.wait_rows_s:.0f}s")
        sleep(poll_s)
