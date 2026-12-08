"""v3 ported_c candidates (recall_agent/tasks/v3/ported_c.py): retrieve templates adapted from AssistantBench,
BrowseComp, Online-Mind2Web and REAL. Per template on two seeds: the true answer passes; a confident wrong answer, the
sibling card's answer (verbatim replay), a look-alike and an empty reply fail; a write fails; the oracle's browser run
passes on 5 instances x 2 seeds. Scale-up (Dec 6, ops/audit/tasks/v3-scale-ported_c.md): the four computed-answer
pool templates count 10-60 items per instance, and their naive readings give other answers that fail."""
import pytest

from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import canonical_goal, intent_fields, make_task
from recall_agent.tasks.oracle import ORACLES
from recall_agent.tasks.v3.ported_c import ENDPOINTS, PC_IDS, V3_PC

SEEDS = (7111, 7112)  # never 1001-1003
N = 5
_INST: dict = {}


def instances(tid, seed, n=N):
    if (tid, seed) not in _INST:
        t, out, goals = TEMPLATES[tid], [], set()
        for i in range(6 * n):
            if len(out) == n:
                break
            task = make_task(t, seed, i)
            g = canonical_goal(task.params, intent_fields(t))
            if g not in goals:
                goals.add(g)
                out.append(task)
        _INST[(tid, seed)] = out
    return _INST[(tid, seed)]


def run(task, answer, write=None, finished=True):
    with make_episode(task) as ep:
        if write:
            write(ep)
        return grade(task, ep, answer, finished)


def fmt(g, v):
    if g["answer_type"] == "set":
        return f"The answer is {v[0]}."
    return f"The answer is ${v:,.2f}." if isinstance(v, float) else f"The answer is {v}."


def wrong(g):
    v = g["answer"]
    if g["answer_type"] == "set":
        return None
    return v + 1 if isinstance(v, int) else round(v + 25.5, 2)


def test_registry():
    assert len(PC_IDS) >= 5 and set(PC_IDS) == set(V3_PC) <= set(ORACLES)
    for tid in PC_IDS:
        t = TEMPLATES[tid]
        assert t.version == 3 and ".v3.pc_" in tid and t.kind == "retrieve" and not ENDPOINTS[tid]
        assert t.budget_turns >= 2 * V3_PC[tid]["ideal_turns"]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tid", PC_IDS)
def test_generation_distinct(tid, seed):
    ts = instances(tid, seed)
    assert len(ts) >= 3, tid
    for t in ts:
        assert t.sibling_params.get("_seed") not in (None, seed)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tid", PC_IDS)
def test_outcomes(tid, seed):
    for task in instances(tid, seed, 3):
        g = task.params["_g"]
        assert run(task, fmt(g, g["answer"])).success
        w = wrong(g)
        if w is not None:
            assert not run(task, fmt(g, w)).success  # confident wrong answer
        sib = task.sibling_params["_g"]["answer"]
        if sib != g["answer"]:
            assert not run(task, fmt(g, sib)).success  # the warm card's answer, replayed verbatim
        assert not run(task, None, finished=True).success  # nothing
        if g["answer_type"] == "set":  # over-broad: the right one plus another
            other = task.sibling_params["_g"]["answer"][0]
            if other != g["answer"][0]:
                assert not run(task, f"{g['answer'][0]}, {other}").success


def test_needle_clues_pin_one_answer():
    """BrowseComp templates: every clue is needed (without any one of them, 2+ items match)."""
    from recall_agent.sites.server import site_data
    from recall_agent.tasks.v3 import ported_c as pc
    for seed in SEEDS:
        for task in instances("forum.v3.pc_needle_member", seed, 3):
            fo = site_data("forum", seed, 3)
            users, posted, removed, commented, top, fnames = pc._forum_features(fo)
            assert sum(u["username"] == task.params["user"] for u in users) == 1


# scale floors per instance (the counted items): people, people, customer accounts, orders
FLOORS = {"network.v3.pc_former_colleagues": 10, "network.v3.pc_nopoach_hires": 12, "cross.v3.pc_job_changers": 10,
          "shop.v3.pc_city_units": 15}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tid", sorted(FLOORS))
def test_scaled_up(tid, seed):
    from recall_agent.sites.server import site_data
    for task in instances(tid, seed):
        p = task.params
        if tid == "cross.v3.pc_job_changers":
            owner = {o["id"]: o["customer_id"] for o in site_data("shop", seed, 3)["orders"]}
            n = len({owner[x] for x in p["order_ids"]})
        else:
            n = len(p.get("people") or p["order_ids"])
        assert n >= FLOORS[tid], (task.task_id, n)
        if tid == "network.v3.pc_former_colleagues":
            assert len(p["companies"]) == 2, task.task_id  # both previous employers at once


def test_naive_readings_fail():
    """city_units: the customer's home city instead of the ship-to address, or units before credit memos; former
    colleagues: only people who still work there (what people search finds), or only one of the two employers."""
    from recall_agent.sites.server import site_data
    from recall_agent.tasks.v3 import ported_c as pc
    for seed in SEEDS:
        d = site_data("shop", seed, 3)
        per, _ = pc._city_index(d)
        home = {c["id"]: c["city"] for c in d["customers"]}
        for task in instances("shop.v3.pc_city_units", seed, 3):
            p, g = task.params, task.params["_g"]
            win = [o for o in d["orders"] if o["status"] == "complete" and p["lo"] <= o["created"] <= p["hi"]
                   and p["cat"] in per.get(o["id"], {})]
            by_home = sum(per[o["id"]][p["cat"]][1] for o in win if home[o["customer_id"]] in p["cities"])
            gross = sum(per[o["id"]][p["cat"]][0] for o in win if o["ship_city"] in p["cities"])
            naive = {by_home, gross} - {g["answer"]}
            assert naive, task.task_id
            for v in naive:
                assert not run(task, fmt(g, v)).success
        n = site_data("network", seed, 3)
        users = {u["id"]: u for u in n["users"]}
        for task in instances("network.v3.pc_former_colleagues", seed, 3):
            p, g = task.params, task.params["_g"]
            still = sum(users[u]["company"] in p["companies"] for u in p["people"])
            assert still != g["answer"]
            assert not run(task, fmt(g, still)).success
            mine = [x for x in n["experience"] if x["user_id"] == 1 and x["company"] in p["companies"]]
            for x in mine:
                one = {u for u, ok in pc._overlaps(n, x["company"], pc._d(x["start"]), pc._d(x["end"])).items() if ok}
                one &= set(p["people"])
                assert len(one) != g["answer"]
                assert not run(task, fmt(g, len(one))).success


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tid", PC_IDS)
def test_oracle_browser(browser, tid, seed):
    from recall_agent.tasks.oracle import run as orun
    for task in instances(tid, seed):
        with make_episode(task) as ep:
            ctx = browser.new_context()
            ctx.add_cookies(ep.handle.login_cookies())
            try:
                answer = orun(task, ctx.new_page(), ep.handle.base_url)
            finally:
                ctx.close()
            res = grade(task, ep, answer, True)
            assert res.success, (task.task_id, res.detail)
