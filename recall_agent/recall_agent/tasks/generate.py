"""Task generation (fresh params per seed) and episodes (a fresh seeded site instance per task)."""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, replace
from random import Random
from string import Formatter

from ..sites.server import SiteHandle, site_data, start_site
from .templates import TEMPLATES, Task, TaskTemplate


# Benchmark revision per task version. Bump the v2 entry whenever a change alters any v2 task's intent, params, sibling
# or verdict (tests/test_tasks_v2_grading.py pins a fingerprint of generation to it). eval and collect write it into
# every row ("bench_rev"), collect's resume and build_grpo's groups key on it, so rollouts of a changed task never mix
# with old ones. v0/v1 are frozen: "" (also what rows written before revisions existed read as).
BENCH_REV = {0: "", 1: "", 2: "2026-12-05.2", 3: "v3.1", 4: "hard-dev", 5: "v5.1"}
# A revision that changed only some templates: rows of an older revision stay valid for every other template (their
# instances are byte-identical; checked per template before the bump). report.check_revs reads them as the new one.
# v3.1 (Dec 6): network.v3.pb_dedupe_candidates no longer samples a same-stage, same-day tie (dates carry no time).
SAME_AS = {"v3.0": ("v3.1", frozenset({"network.v3.pb_dedupe_candidates"}))}


def bench_rev(version: int) -> str:
    return BENCH_REV.get(version, "")


def _sample(t: TaskTemplate, seed: int, key: str, fn=None, data_seed: int | None = None) -> dict:
    # Pair the same primary work across v3 and v5 for a given world and instance.
    sample_id = t.id.replace(".v5.", ".v3.") if t.version == 5 else t.id
    return (fn or t.sample)(site_data(t.site, seed if data_seed is None else data_seed, t.version), Random(f"{sample_id}:{seed}:{key}"))


# v2 warm siblings are sampled and recorded on another seed's site data (eval's library uses LIBRARY_SEED_OFFSET = 7919;
# seeds in use are < 2000), so no code, message or answer of the evaluated instance's DB is in a card it recalls. The
# sampler tries SIBLING_SEEDS data seeds (seed + SIBLING_SEED_OFFSET + SIBLING_SEED_STEP * j) and stores the one it
# used in the sibling params ("_seed").
SIBLING_SEED_OFFSET, SIBLING_SEED_STEP, SIBLING_SEEDS = 4241, 10007, 8


def sibling_seed(task: Task) -> int:
    """The seed whose site DB the sibling instance of this task was sampled from and is recorded on."""
    return task.sibling_params.get("_seed", task.seed) if task.version >= 2 else task.seed


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, default=str)


def _values(params: dict, fields=None) -> list[str]:
    """The slot values of an instance (only `fields`, e.g. those its intent shows, if given), order-free: "forum a and
    forum b" == "forum b and forum a"."""
    return sorted(_canon(sorted(map(_canon, v)) if isinstance(v, list) else v) for k, v in params.items()
                  if not k.startswith("_") and (fields is None or k in fields))


def intent_fields(t: TaskTemplate) -> set[str]:
    return {f for _, f, _, _ in Formatter().parse(t.intent) if f}


def canonical_goal(params: dict, fields=None) -> str | None:
    """What a v2 instance is graded on, independent of wording and order: the wanted row states and new rows, and for
    a retrieve task the expected answer and the question's slot values. Infeasible instances (graded on "no write and
    an explanation"): why, and the slot values the intent shows (fields; all slots if None). None for v0/v1 params."""
    g = params.get("_g")
    if g is None:
        return None
    if not g["feasible"]:
        return _canon(["infeasible", g["why"], _values(params, fields)])
    goal = [sorted(map(_canon, g["want"])), sorted(map(_canon, g["adds"])), _canon(g["answer"])]
    return _canon(goal + ([_values(params, fields)] if g["answer_type"] else []))


def goal_targets(params: dict) -> set:
    """The entities a v2 instance acts on or answers with: wanted rows (site, table, key), the id columns of wanted new
    rows (your own id 1 in from_id/author_id/user_id is not a target), and the names or value of the answer."""
    g = params.get("_g") or {}
    out = {(s, tb, _canon(k)) for s, tb, k, _ in g.get("want", [])}
    for s, tb, match in g.get("adds", []):
        for col, v in match.items():
            vals = v["$in"] if isinstance(v, dict) and "$in" in v else [v] if isinstance(v, int) and not isinstance(v, bool) else []
            out |= {(s, tb, col, x) for x in vals if not (x == 1 and col in ("from_id", "author_id", "user_id"))}
    if g.get("feasible") and g.get("answer") is not None:
        out |= {("answer", _canon(x)) for x in (g["answer"] if isinstance(g["answer"], list) else [g["answer"]])}
    return out


def _sibling_params(t: TaskTemplate, seed: int, i: int, params: dict) -> dict:
    if t.version < 2:  # v0/v1: unchanged, so old runs stay reproducible
        for k in range(50):
            sib = _sample(t, seed, f"{i}:sibling:{k}", t.sample_sibling)
            if sib != params:
                return sib
        raise RuntimeError(f"{t.id}: could not sample a sibling distinct from {params}")
    # v2: the sibling comes from another seed's DB, so its codes, messages and answers are not this DB's. Its goal must
    # still differ (same canonical goal = the task in other words), and it should not name the same row ids, which a
    # replayed card could hit in this DB: the first sibling with no shared target over SIBLING_SEEDS data seeds, else
    # the one sharing the fewest, avoiding a shared message id or answer first (the OTP card that held a live code was a
    # message); inherent: the one bio row, the six verification requests every seed has, a few forums.
    fields = intent_fields(t)
    goal, targets, best = canonical_goal(params, fields), goal_targets(params), None
    for j in range(SIBLING_SEEDS):
        data_seed = seed + SIBLING_SEED_OFFSET + SIBLING_SEED_STEP * j
        for k in range(12):
            try:
                sib = _sample(t, seed, f"{i}:sibling:{k}" if j == 0 else f"{i}:sibling:{j}:{k}", t.sample_sibling, data_seed)
            except Exception:  # v3 samplers can find no instance in a sibling seed's data: try the next one
                if t.version < 3:
                    raise
                continue
            if canonical_goal(sib, fields) == goal:
                continue
            sib = {**sib, "_seed": data_seed}
            both = goal_targets(sib) & targets
            if not both:
                return sib
            shared = (sum(x[0] == "answer" or x[1] == "messages" for x in both), len(both))
            if best is None or shared < best[0]:
                best = (shared, sib)
    if best is None:
        raise RuntimeError(f"{t.id}: could not sample a sibling with a goal distinct from {params}")
    return best[1]


def make_task(t: TaskTemplate, seed: int, i: int) -> Task:
    params = _sample(t, seed, str(i))
    return Task(task_id=f"{t.id}:{seed}:{i}", template_id=t.id, site=t.site, split=t.split,
                intent=t.intent.format(**params), params=params, start_path=t.start_path, kind=t.kind,
                sibling_params=_sibling_params(t, seed, i, params), version=t.version, budget_turns=t.budget_turns)


class ShortfallWarning(UserWarning):
    """generate() found fewer distinct instances of a template than asked for (small slot space at this seed)."""


def generate_with_shortfalls(split: str, seed: int, n_per_template: int = 1,
                             version: int | None = None) -> tuple[list[Task], dict[str, int]]:
    """generate(), plus {template id: instances missing} for the v2 templates that have fewer than n distinct goals."""
    if split not in ("train", "test", "all"):
        raise ValueError(f"unknown split {split!r}")
    out, short = [], {}
    for t in TEMPLATES.values():
        if split in (t.split, "all") and (version == t.version or (version is None and t.version < 2)):
            goals = set()  # v2 only: skip repeats of a goal (same graded outcome in other words), trying up to 6n indices
            for i in range(n_per_template if t.version < 2 else 6 * n_per_template):
                if t.version >= 2 and len(goals) == n_per_template:
                    break
                try:
                    task = make_task(t, seed, i)
                except (IndexError, RuntimeError):  # this seed's data has no valid target for the template: skip it
                    continue                        # (deterministic; ~1% of seeds for a few v1 templates)
                except Exception:  # v3 samplers in development: a crash skips that instance, never the whole split
                    if t.version not in (3, 4):
                        raise
                    continue
                if t.version < 2:
                    out.append(task)
                elif (goal := canonical_goal(task.params, intent_fields(t))) not in goals:
                    goals.add(goal)
                    out.append(task)
            if t.version >= 2 and len(goals) < n_per_template:
                short[t.id] = n_per_template - len(goals)
    return out, short


def generate(split: str, seed: int, n_per_template: int = 1, version: int | None = None) -> list[Task]:
    """All tasks for split ("train" | "test" | "all") at this seed, n instances per template.
    version: None = the v0 and v1 templates (unchanged from before v2 existed, so old runs stay reproducible),
    else only templates of that version (0, 1 or 2). v2 instances are distinct by canonical goal; a template with
    fewer than n distinct goals at this seed gets what exists, with a ShortfallWarning naming it (see
    generate_with_shortfalls for the counts)."""
    out, short = generate_with_shortfalls(split, seed, n_per_template, version)
    if short:
        warnings.warn(f"seed {seed}: fewer than {n_per_template} distinct instances for "
                      + ", ".join(f"{k} (-{v})" for k, v in sorted(short.items())), ShortfallWarning, stacklevel=2)
    return out


def sibling(task: Task) -> Task:
    """The sibling instance as a Task (same template, different params), e.g. for oracle.run; v0/v1 on the same seed,
    v2 on sibling_seed(task) (its task_id carries that seed, so make_episode and grade use that seed's DB).
    For v1 adaptation templates the sibling is a related single action (its params carry "op")."""
    t = TEMPLATES[task.template_id]
    intent = t.sibling_intent if t.sample_sibling and t.sibling_intent else t.intent
    tid, _, i = task.task_id.split(":")[:3]
    task_id = f"{tid}:{sibling_seed(task)}:{i}:sibling" if task.version >= 2 else task.task_id + ":sibling"
    return replace(task, task_id=task_id, params=task.sibling_params,
                   intent=intent.format(**task.sibling_params), sibling_params=task.params)


@dataclass
class Episode:
    task: Task
    handles: dict[str, SiteHandle]   # {task.site: SiteHandle}

    @property
    def handle(self) -> SiteHandle:
        return self.handles[self.task.site]

    @property
    def start_url(self) -> str:
        return self.handle.base_url + self.task.start_path

    def close(self) -> None:
        for h in self.handles.values():
            h.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_episode(task: Task) -> Episode:
    """Start a fresh instance of the task's site (own port, fresh DB seeded with the task's seed).
    Cross-site (v2) templates also start their extra sites; the main site links to them from its top nav and its
    handle's login_cookies() logs into all of them."""
    t = TEMPLATES.get(task.template_id)
    extra = {s: start_site(s, task.seed, version=task.version) for s in (t.extra_sites if t else ())}
    main = start_site(task.site, task.seed, version=task.version,
                      nav_extra=[(h.title, h.base_url + "/") for h in extra.values()])
    main.companions = list(extra.values())
    return Episode(task, {task.site: main, **extra})
