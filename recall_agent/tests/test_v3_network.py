"""v3 hard candidates, network (ops/audit/tasks/v3-network.md).

- The browser oracle (the recorded mechanic of a warm card) solves 5 instances x 2 seeds of every template, hits only
  the template's declared endpoints, and the distractor write on top of it fails.
- End states written straight into the DB: the wanted state passes; doing nothing, partial work, the distractor (a
  look-alike or out-of-scope row), the sibling's end state replayed on this DB and template-specific near misses (a rule
  of the policy ignored) fail. Retrieve: the right total passes, near totals / hedges fail.
- The mechanics: If-Match (428 without, 412 stale), session-bound tokens (another session's token is refused),
  quote/confirm and draft/submit; v3 pages do not exist in v2 DBs.
- Scale (ops/audit/tasks/v3-scale-network.md): the pool templates have 12-60 items per instance, a browser-only agent's
  turns fit the eval's turn limit twice over (2·B <= 3·budget), and the scale-up rows leave every earlier v3 row as it
  was (except the two documented date fixes).
Grading uses tasks.v3.network.grade (grade_v2 against the version-3 template DB) until grade.py routes version 3.
"""
import re
import shutil
import sqlite3
from types import SimpleNamespace

import httpx
import pytest
from playwright.sync_api import sync_playwright

from recall_agent.sites.server import site_data, start_site, template_db
from recall_agent.tasks import TEMPLATES, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import ENDPOINTS
from recall_agent.tasks.v3 import network as N
from recall_agent.tasks.v3.network import IDS, grade
from test_sites_v2 import _oracle
from test_tasks_v2 import apply

SEEDS = (7101, 7102)  # never 1001-1003
_TASKS: dict = {}


def tasks(tid, seed, n=5):
    key = (tid, seed)
    if key not in _TASKS:
        _TASKS[key] = [make_task(TEMPLATES[tid], seed, i) for i in range(n)]
    return _TASKS[key]


def fresh(task, tmp_path, name="db"):
    p = tmp_path / f"{name}.sqlite"
    shutil.copy(template_db("network", task.seed, 3), p)
    return {"network": SimpleNamespace(db_path=str(p))}


def realize(h, g, skip=()):
    """Write the spec's wanted rows and new rows into the DB (what a correct agent leaves), minus indices in skip."""
    db = h["network"].db_path
    specs = [("w", x) for x in g["want"]] + [("a", x) for x in g["adds"]]
    for i, (kind, x) in enumerate(specs):
        if i in skip:
            continue
        if kind == "w":
            _, table, key, cols = x
            apply(db, table, key, cols)
        else:
            _, table, match = x
            c = sqlite3.connect(db)
            c.execute(f"INSERT INTO {table}({','.join(match)}) VALUES({','.join('?' * len(match))})", list(match.values()))
            c.commit()
            c.close()


def _changes(task, tmp_path, i):
    from recall_agent.tasks.v2 import dump
    g = task.params["_g"]
    h = fresh(task, tmp_path, f"one{i}")
    realize(h, g, skip=set(range(n_specs(g))) - {i})
    return dump(h["network"].db_path) != dump(template_db("network", task.seed, 3))


def n_specs(g):
    return len(g["want"]) + len(g["adds"])


# ------------------------------------------------------------------------------------------------ registry
def test_registry():
    assert len(IDS) == 15 and len(set(IDS)) == 15
    for tid in IDS:
        t = TEMPLATES[tid]
        assert t.version == 3 and tid.startswith("network.v3.") and tid in ENDPOINTS and tid in N.IDEAL_TURNS
        assert N.IDEAL_TURNS[tid][0] + 1 <= t.budget_turns
    split = [TEMPLATES[t].split for t in IDS]
    assert split.count("test") == 5 and split.count("train") == 10


# ------------------------------------------------------------------------------------------------ browser oracle
@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


CASES = [(tid, seed) for tid in IDS for seed in SEEDS]


@pytest.mark.parametrize("tid,seed", CASES, ids=[f"{t.split('.')[-1]}-s{s}" for t, s in CASES])
def test_oracle_solves_five_instances(browser, tid, seed):
    for k, task in enumerate(tasks(tid, seed)):
        with make_episode(task) as ep:
            answer, hits = _oracle(browser, ep, task)
            res = grade(task, ep.handles, answer, True)
            assert res.success, f"{task.intent} -> {res.detail}"
            assert hits == ENDPOINTS[tid], hits
            if k == 0:
                site, table, key, cols = task.params["_g"]["distractor"]
                apply(ep.handles["network"].db_path, table, key, cols)
                res = grade(task, ep.handles, answer, True)
                assert not res.success, res.detail


# ------------------------------------------------------------------------------------------------ end states
END = [(tid, seed) for tid in IDS for seed in SEEDS]


@pytest.mark.parametrize("tid,seed", END, ids=[f"{t.split('.')[-1]}-s{s}" for t, s in END])
def test_end_states(tmp_path, tid, seed):
    for k, task in enumerate(tasks(tid, seed)[:3]):
        g = task.params["_g"]
        ans = f"${g['answer']:,.0f}" if g["answer_type"] == "number" else None
        h = fresh(task, tmp_path, f"ok{k}")
        realize(h, g)
        assert grade(task, h, ans, True).success
        assert not grade(task, fresh(task, tmp_path, f"noop{k}"), None if ans is None else "Done.", True).success
        if ans is not None:
            for wrong in (f"${g['answer'] + 500:,.0f}", f"about ${g['answer']:,.0f}", f"${g['answer']:,.0f} or ${g['answer'] + 1000:,.0f}"):
                assert not grade(task, h, wrong, True).success, wrong
            continue
        n = n_specs(g)
        real = [i for i in range(n) if _changes(task, tmp_path, i)]  # wanted states that differ from the seed
        for skip in {real[0], real[-1]}:  # partial work
            hp = fresh(task, tmp_path, f"part{k}_{skip}")
            realize(hp, g, skip={skip})
            assert not grade(task, hp, None, True).success
        hd = fresh(task, tmp_path, f"dis{k}")
        realize(hd, g)
        site, table, key, cols = g["distractor"]
        apply(hd["network"].db_path, table, key, cols)
        assert not grade(task, hd, None, True).success, g["distractor"]
        # verbatim replay of the warm card: the sibling's end state (other seed's ids) on this DB fails
        hs = fresh(task, tmp_path, f"sib{k}")
        try:
            realize(hs, task.sibling_params["_g"])
        except sqlite3.IntegrityError:
            pass  # a replayed write the DB refuses (row exists): still not the task's end state
        assert not grade(task, hs, None, True).success


def _alt(tid, seed, fn):
    """Grade an alternative (wrong) policy's end state built by fn(task, h)."""
    out = []
    for task in tasks(tid, seed)[:3]:
        h = fresh(task, _TMP[0], f"alt{len(out)}_{task.task_id.split(':')[-1]}")
        if fn(task, h) is False:
            continue
        out.append(grade(task, h, None, True).success)
    return out


_TMP = [None]


@pytest.fixture(autouse=True)
def _tmp(tmp_path):
    _TMP[0] = tmp_path


def _w(h, table, key, cols):
    apply(h["network"].db_path, table, key, cols)


@pytest.mark.parametrize("seed", SEEDS)
def test_near_misses(seed):
    """A policy rule ignored (the shortcut an agent takes) fails, on every instance where it changes the outcome."""
    d = site_data("network", seed, 3)
    fails = []

    # screening without the referral exception (referred applicants 1 year short rejected for Experience)
    def screen_strict(task, h):
        x = N._ctx(d)
        changed = False
        for it in task.params["items"]:
            a = next(a for a in x["apps"] if a["id"] == it["id"])
            j = x["jobs"][a["job_id"]]
            st, why = it["stage"], it["reason"]
            if a["source"] == "referral" and 0 < j["years"] - a["years"] <= 1 and not (a["sponsorship"] and not j["sponsorship"]):
                st, why, changed = "Rejected", "Experience", True
            _w(h, "applications", it["id"], {"stage": st, "reason": why})
        return changed
    fails += _alt("network.v3.screen_applicants", seed, screen_strict)

    # hand-over with the loads read once at the start (not updated as postings move)
    def naive(task, h):
        plan = N._handover_naive(d, task.params["out_id"])
        for j, t in plan:
            _w(h, "jobs", j, {"recruiter_id": t})
        return plan != [(it["id"], it["to"]) for it in task.params["items"]]
    fails += _alt("network.v3.reassign_postings", seed, naive)

    # promotions that stop at the first posting the budget can't cover
    def stop_early(task, h):
        until = (N.TODAY3 + N.timedelta(days=task.params["days"])).isoformat()
        plan, skipped, _ = N._promo_plan(d, task.params["k"], task.params["days"])
        first = N._ctx(d)["open_co"].index(skipped[0])
        kept = [(j, c) for j, c in plan if N._ctx(d)["open_co"].index(j) < first]
        for j, c in kept:
            _w(h, "jobs", j["id"], {"promoted_until": until})
            _w(h, "promotions", 900000 + j["id"], {"job_id": j["id"], "days": task.params["days"], "cost": c, "created": N.TODAY})
        return len(kept) < len(plan)
    fails += _alt("network.v3.promote_postings", seed, stop_early)

    # moderation without the strike bans
    def no_bans(task, h):
        for it in task.params["items"]:
            _w(h, "group_posts", it["id"], {"status": "removed" if it["remove"] else "published"})
        return True
    fails += _alt("network.v3.group_moderation", seed, no_bans)

    # waitlist in plain waitlist order (connections not first)
    def plain(task, h):
        adm, dec, rest, wl = N._waitlist(d, task.params["event_id"])
        order = [g_ for g_ in wl if g_ not in dec][:len(adm)]
        for g_ in order:
            _w(h, "registrations", g_["id"], {"status": "registered"})
        for g_ in dec:
            _w(h, "registrations", g_["id"], {"status": "declined"})
        return [g_["id"] for g_ in order] != task.params["admit"]
    fails += _alt("network.v3.event_waitlist", seed, plain)

    # withdraw every old invitation (exceptions ignored)
    def all_old(task, h):
        out, kept = N._withdraw_plan(d, task.params["before"], task.params["viewed_since"])
        for i in out + kept:
            _w(h, "conn_requests", i, {"status": "withdrawn"})
        return True
    fails += _alt("network.v3.withdraw_invites", seed, all_old)

    # group requests: approve everyone who answered (industry / role rules ignored)
    def answered(task, h):
        for q, why in N._group_decisions(d, task.params["group_id"]):
            ok = why in ("", "industry", "role")
            _w(h, "group_requests", q["id"], {"status": "approved" if ok else "declined"})
            if ok:
                _w(h, "group_members", [task.params["group_id"], q["user_id"]], {"role": "member", "status": "active", "joined": N.TODAY})
        return True
    fails += _alt("network.v3.group_requests", seed, answered)

    # interview decisions counting every submitted scorecard (shadow interviewers and superseded cards included)
    def all_cards(task, h):
        cards = {}
        for c in d["scorecards"]:
            cards.setdefault(c["application_id"], []).append(c)
        stage = {a["id"]: a for a in N._ctx(d)["apps"]}
        for aid, a in stage.items():
            if a["job_id"] in task.params["job_ids"] and a["stage"] == "Interview":
                dec = N._decide(cards.get(aid, []), naive=True)
                if dec:
                    _w(h, "applications", aid, {"stage": dec[0], "reason": dec[1]})
        return True
    fails += _alt("network.v3.interview_decisions", seed, all_cards)

    # phone screens booked without the per-day cap
    def no_cap(task, h):
        plan = N._book_plan(d, set(task.params["job_ids"]), cap=99)
        for aid, sl in plan:
            if sl:
                _w(h, "slots", sl, {"application_id": aid})
        return plan != N._book_plan(d, set(task.params["job_ids"]))
    fails += _alt("network.v3.schedule_screens", seed, no_cap)

    # referral requests without the monthly quota (every eligible request referred)
    def no_quota(task, h):
        for it in task.params["items"]:
            ok = it["why"] in ("", "quota")
            q = next(q for q in d["referral_requests"] if q["id"] == it["id"])
            _w(h, "referral_requests", it["id"], {"status": "referred" if ok else "declined"})
            if ok:
                _w(h, "referrals", 900000 + it["id"], {"job_id": q["job_id"], "candidate_id": q["from_id"], "referrer_id": 1,
                                                       "created": N.TODAY})
        return any(it["why"] == "quota" for it in task.params["items"])
    fails += _alt("network.v3.referral_requests", seed, no_quota)

    assert fails and not any(fails), fails


# ------------------------------------------------------------------------------------------------ scale
POOL = ("easy_apply", "screen_applicants", "interview_decisions", "schedule_screens", "referral_requests", "referral_bonus",
        "group_requests", "group_moderation", "endorse_requests", "event_waitlist", "withdraw_invites")
MIN_ITEMS = {"easy_apply": 12, "screen_applicants": 20, "interview_decisions": 6, "schedule_screens": 8, "referral_requests": 30,
             "referral_bonus": 25, "group_requests": 45, "group_moderation": 42, "endorse_requests": 35, "event_waitlist": 16,
             "withdraw_invites": 20}


def _c5(n):
    return -(-n // 5)


def browser_turns(tid, p, d):
    """B: turns a browser-only agent needs (batched read rounds, detail pages 5 per turn, one turn per write, done)."""
    x = N._ctx(d)
    name = tid.split(".")[-1]
    if name == "easy_apply":  # prefs + My applications; per role search page 1 + its other pages; job pages; draft + submit
        cities = x["prefs"]["cities"].split(",")
        seen = [j for j in x["jobs"].values() if j["role"] in p["roles"] and j["posted"] >= p["since"]
                and (j["workplace"] == "Remote" or j["city"] in cities)]
        return 1 + 2 * len(p["roles"]) + _c5(len(seen)) + 2 * len(p["items"]) + 1
    if name in ("screen_applicants", "interview_decisions", "schedule_screens"):
        stage = {"screen_applicants": "Applied", "interview_decisions": "Interview", "schedule_screens": "Phone Screen"}[name]
        js = set(p["job_ids"])
        n = sum(a["job_id"] in js and a["stage"] == stage for a in x["apps"])
        # playbook, /hiring page 1 + other pages; postings' lists + cursor pages; detail pages; one write each
        return 3 + (name == "schedule_screens") + _c5(len(js)) + 1 + _c5(n) + len(p["items"]) + 1
    if name == "referral_requests":
        qs = {it["id"] for it in p["items"]}
        posts = {q["job_id"] for q in d["referral_requests"] if q["id"] in qs}
        return 3 + 2 + _c5(len(qs)) + 2 * _c5(len(posts)) + len(qs) + 1
    if name == "referral_bonus":
        apps = {a["id"]: a for a in x["apps"]}
        hs = [apps[i] for i in p["hire_ids"]]
        return 3 + _c5(len(hs)) + _c5(len({a["job_id"] for a in hs})) + _c5(sum(a["source"] == "referral" for a in hs)) + 1
    if name == "group_requests":
        return 4 + _c5(len(p["items"])) + 1 + len(p["items"]) + 1
    if name == "group_moderation":
        ids = {it["id"] for it in p["items"]}
        return 2 + _c5(len({q["author_id"] for q in d["group_posts"] if q["id"] in ids})) + 1 + len(p["bans"]) + 1
    if name == "endorse_requests":
        return 3 + _c5(len(p["items"])) + len(p["items"]) + 1
    if name == "event_waitlist":
        return 3 + len(p["admit"]) + len(p["decline"]) + 1
    if name == "withdraw_invites":
        return 5 + len(p["ids"]) + 1
    raise KeyError(name)


def _items(p):
    return len(p.get("items") or p.get("ids") or p.get("hire_ids") or []) + len(p.get("admit") or []) + len(p.get("decline") or [])


@pytest.mark.parametrize("name", POOL)
def test_scale_and_budget(name):
    """Every instance has the scaled item count; a browser-only agent fits the eval's turn limit (3x budget) twice over
    (2·B <= 3·budget); the scripted / replay route (ideal) fits the budget twice over."""
    tid = f"network.v3.{name}"
    t = TEMPLATES[tid]
    assert 2 * N.IDEAL_TURNS[tid][0] <= t.budget_turns
    for seed in SEEDS:
        d = site_data("network", seed, 3)
        for task in tasks(tid, seed):
            p = task.params
            assert _items(p) >= MIN_ITEMS[name], (task.task_id, _items(p))
            assert 2 * browser_turns(tid, p, d) <= 3 * t.budget_turns, (task.task_id, browser_turns(tid, p, d))


def test_scale_keeps_earlier_rows(monkeypatch):
    """The scale-up only appends rows: every row built before it keeps its values and its id, except referral requests
    (an arrival time added to the date) and a hire's referral dated the day the hire applied (now the day before)."""
    from recall_agent.sites import hard
    from recall_agent.sites.network import seed as S
    for seed in SEEDS:
        big = hard.raw_v3("network", seed)
        monkeypatch.setattr(S, "_scale_v3", lambda seed, d: None)
        small = hard.raw_v3("network", seed)
        monkeypatch.undo()
        for table, rows in small.items():
            assert big[table][:len(rows)] == rows or table in ("referral_requests", "referrals"), table
        for a, b in zip(small["referral_requests"], big["referral_requests"]):
            assert {**b, "created": b["created"][:10]} == a and len(b["created"]) == 16
        moved = [(a, b) for a, b in zip(small["referrals"], big["referrals"]) if a != b]
        assert all({**a, "created": b["created"]} == b and b["created"] < a["created"] for a, b in moved)


@pytest.mark.parametrize("seed", SEEDS)
def test_bonus_shortcuts_fail(seed):
    """The referral bonus without its exceptions (every referral hire paid in full) is a wrong total."""
    for task in tasks("network.v3.referral_bonus", seed)[:3]:
        d = site_data("network", seed, 3)
        x = N._ctx(d)
        lo, hi = None, None
        for k, m in enumerate(N.MONTHS):
            if m == task.params["m1"]:
                lo = f"2026-{k + 1:02d}-01"
            if m == task.params["m2"]:
                hi = f"2026-{k + 1:02d}-31"
        naive = sum(N.BONUS[x["jobs"][a["job_id"]]["level"]] for a in x["apps"]
                    if a["stage"] == "Hired" and lo <= a["start_date"] <= hi and a["source"] == "referral")
        assert naive != task.params["_g"]["answer"]
        h = fresh(task, _TMP[0], "bonus")
        assert not grade(task, h, f"${naive:,}", True).success


# ------------------------------------------------------------------------------------------------ mechanics
@pytest.fixture(scope="module")
def site():
    h = start_site("network", 7101, version=3)
    yield h
    h.stop()


def _cl(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    return c, re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)


def test_if_match(site):
    c, t = _cl(site)
    d = site_data("network", 7101, 3)
    a = next(a for a in d["applications"] if a["stage"] == "Applied" and N._ctx(d)["jobs"][a["job_id"]] in N._ctx(d)["open_co"])
    url = f"/api/hiring/applications/{a['id']}/stage"
    assert c.post(url, json={"stage": "Phone Screen"}, headers={"x-csrf-token": t}).status_code == 428
    assert c.post(url, json={"stage": "Phone Screen"}, headers={"x-csrf-token": t, "if-match": str(a["version"] + 5)}).status_code == 412
    r = c.post(url, json={"stage": "Phone Screen"}, headers={"x-csrf-token": t, "if-match": str(a["version"])})
    assert r.status_code == 200 and r.json()["version"] == a["version"] + 1
    # the old version is now stale
    assert c.post(url, json={"stage": "Interview"}, headers={"x-csrf-token": t, "if-match": str(a["version"])}).status_code == 412


def test_session_bound_tokens(site):
    c1, t1 = _cl(site)
    c2, t2 = _cl(site)
    g = site_data("network", 7101, 3)["groups"][0]
    tok = re.search(r'name="review_token" value="(\w+)"', c1.get(f"/groups/{g['id']}/queue").text).group(1)
    pid = re.search(r'name="decision_(\d+)"', c1.get(f"/groups/{g['id']}/queue").text).group(1)
    r = c2.post(f"/groups/{g['id']}/queue", data={"csrf_token": t2, "review_token": tok, f"decision_{pid}": "approve"})
    assert "queue changed" in c2.get(f"/groups/{g['id']}/queue").text or r.status_code in (200, 303)
    conn = sqlite3.connect(site.db_path)
    assert conn.execute("SELECT status FROM group_posts WHERE id=?", (pid,)).fetchone()[0] == "pending"
    # promotion: a quote is bound to the session, the days and the posting's version
    j = N._ctx(site_data("network", 7101, 3))["open_co"][0]
    q = c1.post(f"/api/hiring/jobs/{j['id']}/promotion/quote", json={"days": 3}, headers={"x-csrf-token": t1}).json()
    assert c2.post(f"/api/hiring/jobs/{j['id']}/promotion", json={"days": 3, "quote_id": q["quote_id"]},
                   headers={"x-csrf-token": t2}).status_code == 400
    assert c1.post(f"/api/hiring/jobs/{j['id']}/promotion", json={"days": 4, "quote_id": q["quote_id"]},
                   headers={"x-csrf-token": t1}).status_code == 400
    assert conn.execute("SELECT COUNT(*) FROM promotions WHERE job_id=? AND created='2026-12-04'", (j["id"],)).fetchone()[0] == 0
    conn.close()


def test_easy_apply_draft_then_submit(site):
    c, t = _cl(site)
    d = site_data("network", 7101, 3)
    j = next(j for j in d["jobs"] if j["status"] == "open" and j["company_id"] != N._ctx(d)["my_co"]["id"]
             and not any(a["job_id"] == j["id"] and a["user_id"] == 1 for a in d["applications"]))
    r = c.post(f"/jobs/{j['id']}/apply", data={"csrf_token": t}, follow_redirects=True)
    aid = int(re.search(r"/applications/(\d+)/submit", r.text).group(1))
    tok = re.search(r'name="token" value="(\w+)"', r.text).group(1)
    form = {"csrf_token": t, "resume": d["resumes"][0]["name"],
            **{f"q_{k}": ("Yes" if k in N.YESNO_QUESTIONS else "3") for k in j["questions"].split(",")}}
    c.post(f"/applications/{aid}/submit", data={**form, "token": "0" * 24})
    conn = sqlite3.connect(site.db_path)
    assert conn.execute("SELECT status FROM applications WHERE id=?", (aid,)).fetchone()[0] == "draft"
    c.post(f"/applications/{aid}/submit", data={**form, "token": tok})
    assert conn.execute("SELECT status FROM applications WHERE id=?", (aid,)).fetchone()[0] == "submitted"
    # a second Easy Apply does not create another application
    c.post(f"/jobs/{j['id']}/apply", data={"csrf_token": t})
    assert conn.execute("SELECT COUNT(*) FROM applications WHERE job_id=? AND user_id=1", (j["id"],)).fetchone()[0] == 1
    conn.close()


def test_v3_pages_only_in_v3_dbs():
    h = start_site("network", 7101, version=2)
    try:
        c, _ = _cl(h)
        for p in ("/jobs", "/hiring", "/groups", "/hosting", "/network/sent", "/endorsements"):
            assert c.get(p).status_code == 404, p
        assert "Sent invitations" not in c.get("/network").text
    finally:
        h.stop()
