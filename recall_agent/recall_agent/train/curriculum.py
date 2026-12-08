"""Which task instances to roll out next. Templates: the train half of the benchmark pool, nothing else. Seeds: a
reserved range, each used once. Difficulty: at level L a task is drawn from the smallest levels[L] share of a few
freshly generated instances of its template (size = items the task must change); the level moves with the rolling
solve rate of unhinted groups, and rises anyway after max_dwell groups at one level unless that rate is at the
demotion mark: the run must reach the top level, which is what the evaluation draws. A task whose unhinted group all failed can be retried once with a hint appended."""
from __future__ import annotations

import json
import math
import os
import random
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

SIBLING_OFFSETS = [4241 + 10007 * j for j in range(8)] + [7919]  # tasks.generate: sibling and library data seeds
HINT_PREFIX = "\nHint: "
DEFAULT_HINT = ("Before acting, list the recorded requests for this site with the recall tools and replay the ones "
                "that do the work; read the result of every change back before you answer.")
BATCH_HINT = (" When several items need the same change, do the first one, then send the same recorded request for the "
              "others from one bash script that loops over them with `recall replay`, instead of one tool call per item.")


@dataclass
class Job:
    task: object
    condition: str
    sample: int
    group: str
    level: int
    size: int
    hint: str = ""

    @property
    def eid(self) -> str:
        return f"{self.group}|s{self.sample}".replace(":", "_").replace("|", "__").replace("/", "_")


def train_templates(pool_file: str, test_pool_file: str) -> list[str]:
    pool = [x.strip() for x in Path(pool_file).read_text().splitlines() if x.strip()]
    test = {x.strip() for x in Path(test_pool_file).read_text().splitlines() if x.strip()}
    return [t for t in pool if t not in test]


def check_seed(seed: int, cfg) -> None:
    """Refuse a seed outside the reserved range, an eval seed, or one whose sibling/library data seed is an eval seed."""
    if not cfg.seed_start <= seed <= cfg.seed_end:
        raise ValueError(f"seed {seed} is outside the training range {cfg.seed_start}-{cfg.seed_end}")
    bad = set(cfg.forbidden_seeds)
    if seed in bad or any(seed + off in bad for off in SIBLING_OFFSETS):
        raise ValueError(f"seed {seed} touches a forbidden seed {sorted(bad)}")


def task_size(task) -> int:
    g = (task.params or {}).get("_g", {})
    return len(g.get("want") or []) + len(g.get("adds") or [])


def with_hint(task, text: str):
    intent = task.intent + HINT_PREFIX + text
    return SimpleNamespace(**{**vars(task), "intent": intent}) if isinstance(task, SimpleNamespace) else replace(task, intent=intent)


def load_hints(path: str) -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def hint_for(template_id: str, hints: dict) -> str:
    return (hints.get("templates") or {}).get(template_id) or hints.get("default") or DEFAULT_HINT


class Curriculum:
    def __init__(self, cfg, templates: list[str], make, state_path: Path, hints: dict | None = None):
        """make(template_id, seed) -> task or None (no instance at that seed)."""
        if not templates:
            raise ValueError("no training templates")
        self.cfg, self.templates, self.make, self.path = cfg, list(templates), make, Path(state_path)
        self.hints = hints or {}
        self.rng = random.Random(cfg.seed)
        self.level, self.cursor, self.dwell = 0, cfg.seed_start, 0
        self.window: deque = deque(maxlen=cfg.window)
        self.stats: dict[str, list[int]] = {}
        self.hint_queue: list[list] = []
        self.hinted: set[str] = set()
        self.natural_share = float(cfg.extra.get("natural_share", 0.2))
        # Hints from the start, faded out: hint_start of the new task slots carry the hint at first, falling linearly
        # to none after hint_fade_groups finished groups. The batch-script sentence joins after a third of that, on
        # tasks with several items: one correct request first, the loop second.
        self.hint_start = float(cfg.extra.get("hint_start", 0.0))
        self.hint_fade = int(cfg.extra.get("hint_fade_groups", 150))
        # extra.hint_until_solve > 0 replaces the fade: every new task carries the hint, hinted groups move the level
        # like any other (easy tasks first, then the real ones), and the hint is removed for good, retries included,
        # once that share of the last hint_window rollouts at the TOP level (the tasks as the evaluation draws them)
        # was solved, or after extra.hint_max_groups groups.
        self.hint_until = float(cfg.extra.get("hint_until_solve", 0.0))
        self.hint_wins: deque = deque(maxlen=int(cfg.extra.get("hint_window", 60)))
        self.hint_off = False
        self.n_groups = 0
        if self.path.exists():
            s = json.loads(self.path.read_text())
            self.level, self.cursor, self.dwell = s["level"], s["cursor"], s.get("dwell", 0)
            self.n_groups = s.get("n_groups", 0)
            self.window.extend(s["window"])
            self.stats, self.hint_queue, self.hinted = s["stats"], s["hint_queue"], set(s["hinted"])
            if s.get("hint_rule") == 2:  # entries of the earlier short-solve rule are not this rule's solves
                self.hint_wins.extend(s.get("hint_wins", []))
            self.hint_off = s.get("hint_off", False)
            self.rng.seed(cfg.seed * 1_000_003 + self.cursor)

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"level": self.level, "cursor": self.cursor, "dwell": self.dwell, "n_groups": self.n_groups, "window": list(self.window),
                                   "stats": self.stats, "hint_queue": self.hint_queue, "hinted": sorted(self.hinted),
                                   "hint_wins": list(self.hint_wins), "hint_off": self.hint_off, "hint_rule": 2}))
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ choosing
    def _seed(self) -> int:
        while True:
            seed, self.cursor = self.cursor, self.cursor + 1
            try:
                check_seed(seed, self.cfg)
                return seed
            except ValueError:
                if seed > self.cfg.seed_end:
                    raise RuntimeError(f"training seeds {self.cfg.seed_start}-{self.cfg.seed_end} are used up") from None

    def _template(self) -> str:
        """Templates whose groups are most often mixed (some rollouts solve it, some do not) are drawn more: those
        are the groups that survive the all-fail / all-pass filter. p(1-p) on a Beta(1,1)-smoothed solve rate."""
        w = []
        for t in self.templates:
            wins, n = self.stats.get(t, [0, 0])
            p = (wins + 1) / (n + 2)
            w.append(max(0.05, p * (1 - p)))
        return self.rng.choices(self.templates, weights=w)[0]

    def rolling(self) -> float | None:
        return sum(self.window) / len(self.window) if self.window else None

    def _jobs(self, task, level: int, hint: str = "", conditions=None) -> list[Job]:
        from_split = getattr(task, "split", "train")
        if from_split != "train" or task.template_id not in self.templates:
            raise AssertionError(f"refusing non-train task {task.task_id} (split {from_split})")
        run = with_hint(task, hint) if hint else task
        out = []
        for cond in conditions or self.conditions():
            group = f"{task.task_id}|{cond}|{'hint' if hint else 'plain'}"
            out += [Job(run, cond, k, group, level, task_size(task), hint) for k in range(self.cfg.samples)]
        return out

    def next_jobs(self) -> list[Job]:
        """All rollouts of one task slot: samples x conditions, or the hinted retry of an all-fail group."""
        if self.cfg.hints and self.hint_queue and not self.hint_off:
            tid, seed, cond = self.hint_queue.pop(0)
            task = self.make(tid, seed)
            if task is not None:
                self.save()
                return self._jobs(task, self.level, hint_for(tid, self.hints), [cond])
        top = len(self.cfg.levels) - 1
        level = top if self.rng.random() < self.natural_share else self.level
        for _ in range(50):
            tid = self._template()
            cands = []
            for _ in range(1 if level == top else self.cfg.candidates):
                task = self.make(tid, self._seed())
                if task is not None:
                    cands.append(task)
            if not cands:
                continue
            known = sorted(task_size(t) for t in cands if task_size(t) > 0)
            mid = known[len(known) // 2] if known else 0  # answer-only tasks have no item count: rank them mid
            cands.sort(key=lambda t: task_size(t) or mid)
            keep = cands[: max(1, math.ceil(len(cands) * self.cfg.levels[level]))]
            task = self.rng.choice(keep)
            hint = ""
            if self.cfg.hints and self.rng.random() < self.hint_share():
                hint = hint_for(tid, self.hints)
                if task_size(task) >= 3 and self.n_groups >= self.hint_fade / 3:
                    hint += BATCH_HINT
                self.hinted.update(f"{task.task_id}|{c}" for c in self.conditions())  # no second, retry hint
            self.save()
            return self._jobs(task, level, hint)
        raise RuntimeError("no task instance could be generated in 50 tries")

    def conditions(self) -> tuple:
        return tuple(self.cfg.conditions)

    def hint_share(self) -> float:
        if self.hint_until > 0:
            return 0.0 if self.hint_off else self.hint_start
        return max(0.0, self.hint_start * (1 - self.n_groups / self.hint_fade)) if self.hint_fade > 0 else 0.0

    # ------------------------------------------------------------------ feedback
    def record_group(self, eps: list[dict]) -> None:
        """eps: the finished episodes of one group (index records). Hinted groups never move the level or the stats."""
        eps = [e for e in eps if not e.get("error")]
        if eps:
            self.n_groups += 1
        hinted = bool(eps and eps[0].get("hint"))
        if not eps or (hinted and self.hint_until <= 0):
            self.save()
            return
        e0, wins = eps[0], sum(bool(e["success"]) for e in eps)
        if self.hint_until > 0 and not self.hint_off:
            if hinted and e0["level"] == len(self.cfg.levels) - 1:
                self.hint_wins.extend(bool(e["success"]) for e in eps)
            full = len(self.hint_wins) == self.hint_wins.maxlen
            late = self.n_groups >= int(self.cfg.extra.get("hint_max_groups", 10**9))
            if late or full and sum(self.hint_wins) / len(self.hint_wins) >= self.hint_until:
                self.hint_off, self.hint_queue = True, []
        st = self.stats.setdefault(e0["template_id"], [0, 0])
        st[0] += wins
        st[1] += len(eps)
        key = f"{e0['task_id']}|{e0['condition']}"
        if wins == 0 and self.cfg.hints and not hinted and not self.hint_off and key not in self.hinted:
            self.hinted.add(key)
            self.hint_queue.append([e0["template_id"], e0["seed"], e0["condition"]])
        if e0["level"] == self.level:
            self.window.append(wins / len(eps))
            self.dwell += 1
            rate, full = self.rolling(), len(self.window) >= max(4, self.cfg.window // 2)
            failing = rate <= self.cfg.demote_at
            overdue = self.dwell >= self.cfg.max_dwell and not failing
            if full and (rate >= self.cfg.promote_at or overdue) and self.level < len(self.cfg.levels) - 1:
                self.level, self.dwell = self.level + 1, 0
                self.window.clear()
            elif full and failing and self.level > 0:
                self.level, self.dwell = self.level - 1, 0
                self.window.clear()
        self.save()
