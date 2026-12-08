"""RecallBench v3 hard candidate pool (version=3): v2 site data plus optional per-site extend_v3 rows.
One module per site; see ops/audit/tasks/HARD_BRIEF.md. The registry is tasks/v2.V3 (source, targets, ideal_turns, plan
per template; _v2(..., version=3) registers there) and the mutating endpoints are in tasks/v2.ENDPOINTS."""
from . import cross, forge, forum, mail, network, ported_a, ported_b, ported_c, shop  # noqa: F401
from ..templates import TEMPLATES
from ..v2 import ENDPOINTS, V3

V3_TEMPLATES = [k for k, t in TEMPLATES.items() if t.version == 3]
assert set(V3_TEMPLATES) == set(V3) and set(V3) <= set(ENDPOINTS)
assert all(1 < V3[k]["ideal_turns"] < TEMPLATES[k].budget_turns for k in V3_TEMPLATES)  # par = ideal + 1 <= budget
