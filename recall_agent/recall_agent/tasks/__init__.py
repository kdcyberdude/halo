from .generate import BENCH_REV, Episode, bench_rev, generate, make_episode, sibling
from .grade import GradeResult, grade
from .templates import TEMPLATES, Task, TaskTemplate
from . import v1  # noqa: F401,E402  registers the v1 templates, checks and oracles
from . import v2  # noqa: F401,E402  registers the v2 templates (WebArena-Verified / REAL ports), checks and oracles

__all__ = ["BENCH_REV", "Episode", "bench_rev", "GradeResult", "TEMPLATES", "Task", "TaskTemplate", "generate", "grade", "make_episode", "sibling"]
