"""Task generation (fresh params per seed) and episodes (a fresh seeded site instance per task)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random

from ..sites.server import SiteHandle, site_data, start_site
from .templates import TEMPLATES, Task, TaskTemplate


def _sample(t: TaskTemplate, seed: int, key: str, fn=None) -> dict:
    return (fn or t.sample)(site_data(t.site, seed, t.version), Random(f"{t.id}:{seed}:{key}"))


def _sibling_params(t: TaskTemplate, seed: int, i: int, params: dict) -> dict:
    for k in range(50):
        sib = _sample(t, seed, f"{i}:sibling:{k}", t.sample_sibling)
        if sib != params:
            return sib
    raise RuntimeError(f"{t.id}: could not sample a sibling distinct from {params}")


def make_task(t: TaskTemplate, seed: int, i: int) -> Task:
    params = _sample(t, seed, str(i))
    return Task(task_id=f"{t.id}:{seed}:{i}", template_id=t.id, site=t.site, split=t.split,
                intent=t.intent.format(**params), params=params, start_path=t.start_path, kind=t.kind,
                sibling_params=_sibling_params(t, seed, i, params), version=t.version, budget_turns=t.budget_turns)


def generate(split: str, seed: int, n_per_template: int = 1, version: int | None = None) -> list[Task]:
    """All tasks for split ("train" | "test" | "all") at this seed, n instances per template.
    version: None = all template versions, else only templates of that version (0 or 1)."""
    if split not in ("train", "test", "all"):
        raise ValueError(f"unknown split {split!r}")
    out = []
    for t in TEMPLATES.values():
        if split in (t.split, "all") and version in (None, t.version):
            for i in range(n_per_template):
                try:
                    out.append(make_task(t, seed, i))
                except (IndexError, RuntimeError):  # this seed's data has no valid target for the template: skip it
                    pass                            # (deterministic; ~1% of seeds for a few v1 templates)
    return out


def sibling(task: Task) -> Task:
    """The sibling instance as a Task (same template and seed, different params), e.g. for oracle.run.
    For v1 adaptation templates the sibling is a related single action (its params carry "op")."""
    t = TEMPLATES[task.template_id]
    intent = t.sibling_intent if t.sample_sibling and t.sibling_intent else t.intent
    return replace(task, task_id=task.task_id + ":sibling", params=task.sibling_params,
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
    """Start a fresh instance of the task's site (own port, fresh DB seeded with the task's seed)."""
    return Episode(task, {task.site: start_site(task.site, task.seed, version=task.version)})
