from .generate import BENCH_REV, SAME_AS, Episode, bench_rev, generate, make_episode, sibling
from .grade import GradeResult, grade
from .templates import TEMPLATES, Task, TaskTemplate
from . import v1  # noqa: F401,E402  registers the v1 templates, checks and oracles
from . import v2  # noqa: F401,E402  registers the v2 templates (WebArena-Verified / REAL ports), checks and oracles
from . import v3  # noqa: F401,E402  v3 hard candidate pool (one module per site + cross-site), filtered by measurement
from . import hard  # noqa: F401,E402  hard set (version 4): WebArena-Pro adaptations on our sites (tasks/hard.py)
from . import v5  # noqa: F401,E402  linked workflows with Mail handoffs

__all__ = ["BENCH_REV", "SAME_AS", "Episode", "bench_rev", "GradeResult", "TEMPLATES", "Task", "TaskTemplate", "generate", "grade", "make_episode", "sibling"]
