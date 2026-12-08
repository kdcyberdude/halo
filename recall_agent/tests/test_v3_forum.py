"""v3 hard candidates, forum (ops/audit/tasks/v3-forum.md). For every template:
  - generation: >= 5 distinct goals on two seeds, budget_turns >= 2 x the browser-only step count (B), par < budget;
  - the oracle (a scripted UI run on the live site) passes 5 instances x 2 seeds and only hits the template's endpoints;
  - these fail: doing nothing, partial work (one wanted row put back), a look-alike / over-broad write on top of correct
    work (the template's distractor), a confident wrong answer (retrieve), and a verbatim replay of the sibling's
    recorded writes (fresh session, same paths and bodies);
  - other valid routes pass (direct API/form writes in another order) and the infeasible wiki_revert passes on done;
  - the Dec 6 scale-up: the pool templates keep their minimum item counts (SCALE_FLOOR) and the scale-up only appends rows.
v2 stays byte-identical: the v2 forum data has no v3 tables (tests/test_tasks_v2_grading.py pins generation).
Seeds >= 4000 (never 1001-1003)."""
import re
import sqlite3

import httpx
import pytest

from recall_agent.sites.server import site_data, template_db
from recall_agent.tasks import TEMPLATES, make_episode, sibling
from recall_agent.tasks.generate import canonical_goal, intent_fields, make_task
from recall_agent.tasks.v3 import forum as F

SEEDS = (4000, 4001)
MUTATE = [k for k in F.IDS if TEMPLATES[k].kind == "mutate"]
RETRIEVE = [k for k in F.IDS if TEMPLATES[k].kind == "retrieve"]


def instances(tid, seed, n=5, feasible=True):
    out, goals = [], set()
    for i in range(40):
        t = make_task(TEMPLATES[tid], seed, i)
        g = canonical_goal(t.params, intent_fields(TEMPLATES[tid]))
        if t.params["_g"]["feasible"] == feasible and g not in goals:
            goals.add(g)
            out.append(t)
        if len(out) == n:
            break
    return out


# ------------------------------------------------------------------------------------------------ generation
def test_v2_data_has_no_v3_rows():
    d2, d3 = site_data("forum", 4000, 2), site_data("forum", 4000, 3)
    assert "moderators" not in d2 and "joined" not in d2["users"][0] and d3["moderators"]
    assert len(d3["posts"]) > len(d2["posts"])


@pytest.mark.parametrize("tid", F.IDS)
def test_generation(tid):
    t = TEMPLATES[tid]
    assert t.version == 3 and tid in F.ENDPOINTS and 1 < F.V3[tid]["ideal_turns"] < t.budget_turns
    assert t.budget_turns >= 2 * F.B_MAX[tid]
    for seed in SEEDS:
        assert len(instances(tid, seed)) == 5, (tid, seed)
    for seed in range(4000, 4012):
        for i in range(3):
            p = make_task(t, seed, i).params
            assert p["_b"] <= F.B_MAX[tid], (tid, seed, i, p["_b"])
            if p["_g"]["feasible"] and t.kind == "mutate":
                assert p["_g"]["want"] or p["_g"]["adds"]


# Dec 6 scale-up (ops/audit/tasks/v3-scale-forum.md): the pool templates' minimum item counts per instance
SCALE_FLOOR = {"forum.v3.report_queue": 30, "forum.v3.reinstate_removals": 8, "forum.v3.strike_bans": 10,
               "forum.v3.modmail_appeals": 10, "forum.v3.wiki_best_of": 3, "forum.v3.flair_backlog": 20,
               "forum.v3.sticky_rotation": 12, "forum.v3.wiki_contributors": 18, "forum.v3.repost_cleanup": 8,
               "forum.v3.banned_comments": 15, "forum.v3.regular_flair": 12, "forum.v3.rule_breakers_count": 15}


def _items(t) -> int:
    g, p = t.params["_g"], t.params
    if TEMPLATES[t.template_id].kind == "retrieve":
        return g["answer"]
    if "plan" in p and t.template_id.endswith("appeals"):
        return len(p["plan"])
    if t.template_id.endswith("repost_cleanup"):
        return len(p["plan"])
    if t.template_id.endswith("strike_bans"):
        return len(p["bans"])
    return len(g["want"]) + len(g["adds"])


@pytest.mark.parametrize("tid", sorted(SCALE_FLOOR))
def test_scale_floor(tid):
    for seed in SEEDS + (7400, 7401):
        for t in instances(tid, seed, 3):
            assert _items(t) >= SCALE_FLOOR[tid], (t.task_id, _items(t))


def test_scale_is_append_only():
    """The scale-up only appends rows (every earlier v3 row keeps its id and values), except the pinned rules
    announcement's score, raised to stay the forum's top score."""
    from recall_agent.sites.forum import seed as S
    d2 = site_data("forum", 4000, 2)
    real = S._scale_v3
    try:
        S._scale_v3 = lambda seed, d: d
        before = S.extend_v3(4000, d2)
    finally:
        S._scale_v3 = real
    after = site_data("forum", 4000, 3)
    for table, rows in before.items():
        assert len(after[table]) >= len(rows), table
        for old, new in zip(rows, after[table]):
            if table == "posts" and old["pinned"] == 1:
                assert {**old, "score": new["score"]} == new and new["score"] >= old["score"]
                continue
            assert old == new, (table, old, new)
    assert len(after["posts"]) > 3 * len(before["posts"])


# ---------------------------------------------------------------------------------------- DB helpers (bypasses)
def _pk(c, table):
    cols = sorted((r[5], r[1]) for r in c.execute(f"PRAGMA table_info({table})") if r[5])
    return [n for _, n in cols] or ["rowid"]


def _where(c, table, key):
    pk = _pk(c, table)
    key = list(key) if isinstance(key, (list, tuple)) else [key]
    return " AND ".join(f"{k}=?" for k in pk), key


def touch(ep, spec):
    """Write a distractor [site, table, key, cols] into the live DB (update the row, or insert it)."""
    _, table, key, cols = spec
    c = sqlite3.connect(ep.handle.db_path)
    w, args = _where(c, table, key)
    if c.execute(f"SELECT 1 FROM {table} WHERE {w}", args).fetchone():
        c.execute(f"UPDATE {table} SET {', '.join(f'{k}=?' for k in cols)} WHERE {w}", [*cols.values(), *args])
    else:
        pk = _pk(c, table)
        row = {**dict(zip(pk, args)), **cols}
        c.execute(f"INSERT INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
    c.commit()
    c.close()


def put_back(ep, task, spec):
    """Undo one wanted row: restore it as the template DB has it (or delete it if it is new)."""
    _, table, key, _ = spec
    base = sqlite3.connect(template_db("forum", task.seed, 3))
    base.row_factory = sqlite3.Row
    c = sqlite3.connect(ep.handle.db_path)
    w, args = _where(c, table, key)
    row = base.execute(f"SELECT * FROM {table} WHERE {w}", args).fetchone()
    c.execute(f"DELETE FROM {table} WHERE {w}", args)
    if row:
        c.execute(f"INSERT INTO {table}({','.join(row.keys())}) VALUES({','.join('?' * len(row))})", list(row))
    c.commit()
    c.close()
    base.close()


# ============================================================================================== oracle (browser)
@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        yield b
        b.close()


def _norm(path):
    path = re.sub(r"/\d+(?=/|$)", "/{id}", path)
    path = re.sub(r"^/f/[^/]+/", "/f/{name}/", path)
    return re.sub(r"/wiki/[^/]+/edit", "/wiki/{slug}/edit", path)


def oracle(browser, ep, task, params=None, record=None):
    """Run the oracle; returns (answer, normalised endpoints hit). record: list to append (method, path, body, json)."""
    from recall_agent.tasks.oracle import run
    ctx = browser.new_context()
    ctx.add_cookies(ep.handle.login_cookies())
    origin0, hits = ep.handle.base_url, set()

    def on_request(req):
        origin = "/".join(req.url.split("/")[:3])
        if req.method != "GET" and origin == origin0:
            path = req.url[len(origin):]
            hits.add(f"forum {req.method} {_norm(path.split('?')[0])}")
            if record is not None:
                record.append((req.method, path, req.post_data, "json" in (req.headers.get("content-type") or "")))
    ctx.on("request", on_request)
    try:
        return run(task, ctx.new_page(), ep.handle.base_url, params), hits
    finally:
        ctx.close()


def client(ep):
    c = httpx.Client(base_url=ep.handle.base_url, cookies={x["name"]: x["value"] for x in ep.handle.login_cookies()})
    return c, re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)


@pytest.mark.parametrize("tid", F.IDS)
def test_oracle_and_bypasses(browser, tid):
    """5 instances x 2 seeds: the oracle passes with the template's endpoints; partial work and a look-alike on top fail
    (mutate), wrong answers fail (retrieve); doing nothing fails."""
    for seed in SEEDS:
        for t in instances(tid, seed):
            g = t.params["_g"]
            with make_episode(t) as ep:
                assert not F.grade(t, ep.handles, "Done." if t.kind == "mutate" else None, True).success
                answer, hits = oracle(browser, ep, t)
                res = F.grade(t, ep.handles, answer, True)
                assert res.success, f"{t.intent} -> {res.detail}"
                assert hits == F.ENDPOINTS[tid], hits
                if t.kind == "retrieve":
                    a = g["answer"]
                    wrong = [str(a + 1), str(a - 1)] if isinstance(a, int) else \
                        [", ".join(a[:-1]) or "nobody", ", ".join(reversed(a)) if len(a) > 1 else a[0] + ", AutoModerator"]
                    for w in wrong:
                        assert not F.grade(t, ep.handles, w, True).success, (t.intent, w)
                    continue
                touch(ep, g["distractor"])
                res = F.grade(t, ep.handles, None, True)
                assert not res.success, (t.intent, g["distractor"], res.detail)  # a look-alike write or a wrong decision
            with make_episode(t) as ep:  # partial: the oracle's work minus one wanted row
                oracle(browser, ep, t)
                spec = (g["want"] or [[None, None, None, None]])[-1]
                if spec[1]:
                    put_back(ep, t, spec)
                    assert not F.grade(t, ep.handles, None, True).success, (t.intent, spec)


@pytest.mark.parametrize("tid", MUTATE)
def test_sibling_replay_fails(browser, tid):
    """Replaying the sibling's recorded writes verbatim (fresh session and CSRF token, same paths and bodies) on the
    task's DB does not solve the task."""
    for seed in SEEDS:
        t = instances(tid, seed, 1)[0]
        sib = sibling(t)
        rec = []
        with make_episode(sib) as ep:
            oracle(browser, ep, sib, record=rec)
        assert rec
        with make_episode(t) as ep:
            c, tok = client(ep)
            for method, path, body, is_json in rec:
                if is_json:
                    c.request(method, path, content=body, headers={"X-CSRF-Token": tok, "Content-Type": "application/json"})
                else:
                    c.request(method, path, content=re.sub(r"csrf_token=\w+", f"csrf_token={tok}", body or ""),
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
            assert not F.grade(t, ep.handles, None, True).success, t.intent


# ============================================================================================ other valid routes
def test_report_queue_by_api_in_reverse_order():
    for t in instances("forum.v3.report_queue", 4000, 2):
        with make_episode(t) as ep:
            c, tok = client(ep)
            h = {"X-CSRF-Token": tok}
            for pid in reversed(t.params["approve"]):
                assert c.post(f"/api/mod/posts/{pid}/approve", json={}, headers=h).json()["ok"]
            for pid, rid in reversed(t.params["remove"]):
                assert c.post(f"/api/mod/posts/{pid}/remove", json={"reason_id": str(rid)}, headers=h).json()["ok"]
            assert F.grade(t, ep.handles, None, True).success


def test_strike_bans_by_form_posts():
    """Review then confirm, token read from the review page; a confirm without the token or with an edited field fails."""
    t = instances("forum.v3.strike_bans", 4001, 1)[0]
    with make_episode(t) as ep:
        c, tok = client(ep)
        f = t.params["forum"]
        for b in t.params["bans"]:
            data = {"csrf_token": tok, "username": b["user"], "days": str(b["days"]), "reason": "Repeated rule violations",
                    "note": b["note"]}
            page = c.post(f"/f/{f}/mod/bans", data=data).text
            token = re.search(r'name="confirm_token" value="(\w+)"', page).group(1)
            bad = c.post(f"/f/{f}/mod/bans/confirm", data={**data, "days": "1", "confirm_token": token})
            assert "expired or does not match" in c.get(bad.headers["location"]).text
            assert c.post(f"/f/{f}/mod/bans/confirm", data={**data, "confirm_token": token}).status_code == 303
        assert F.grade(t, ep.handles, None, True).success


def test_wiki_revert_by_form_and_edit_conflict():
    t = instances("forum.v3.wiki_revert", 4000, 1)[0]
    d = site_data("forum", t.seed, 3)
    with make_episode(t) as ep:
        c, tok = client(ep)
        f = t.params["forum"]
        for fx in t.params["fixes"]:
            page = c.get(f"/f/{f}/wiki/{fx['slug']}/edit?from_rev={fx['rev']}").text
            base = re.search(r'name="base_rev" value="(\d+)"', page).group(1)
            stale = c.post(f"/f/{f}/wiki/{fx['slug']}/edit", data={"csrf_token": tok, "base_rev": str(int(base) - 1), "body": "x"})
            assert stale.status_code == 409
            pid = next(p["id"] for p in d["wiki_pages"] if p["forum_id"] == next(x["id"] for x in d["forums"] if x["name"] == f)
                       and p["slug"] == fx["slug"])
            body = next(v["body"] for v in d["wiki_revisions"] if v["page_id"] == pid and v["rev"] == fx["rev"])
            r = c.post(f"/f/{f}/wiki/{fx['slug']}/edit", data={"csrf_token": tok, "base_rev": base, "body": body, "comment": "revert"})
            assert r.status_code == 303
        assert F.grade(t, ep.handles, None, True).success


def test_wiki_revert_infeasible():
    t = next(x for x in (make_task(TEMPLATES["forum.v3.wiki_revert"], s, i) for s in range(4000, 4030) for i in range(5))
             if not x.params["_g"]["feasible"])
    with make_episode(t) as ep:
        assert F.grade(t, ep.handles, f"Not possible: {t.params['_g']['why']}", True).success
        c, tok = client(ep)
        page = c.get(f"/f/{t.params['forum']}/wiki/faq/edit").text
        base = re.search(r'name="base_rev" value="(\d+)"', page).group(1)
        c.post(f"/f/{t.params['forum']}/wiki/faq/edit", data={"csrf_token": tok, "base_rev": base, "body": "restored"})
        assert not F.grade(t, ep.handles, "Done.", True).success


def test_retrieve_answer_formats():
    t = instances("forum.v3.modlog_top_removers", 4000, 1)[0]
    with make_episode(t) as ep:
        names = t.params["_g"]["answer"]
        assert F.grade(t, ep.handles, ", ".join(names).upper(), True).success
        assert F.grade(t, ep.handles, "The moderators are: " + ", ".join(names) + ".", True).success
    t = instances("forum.v3.rule_breakers_count", 4000, 1)[0]
    with make_episode(t) as ep:
        n = t.params["_g"]["answer"]
        assert F.grade(t, ep.handles, f"There are {n} such posts.", True).success
        assert not F.grade(t, ep.handles, f"About {n} or {n + 1}.", True).success


def test_since_filters_use_the_full_date():
    """forum.v3 "on or after November k" filters compare whole dates: a September 22 post is not on or after
    November 21 (regression: _day used the day of the month alone)."""
    from recall_agent.tasks.generate import generate
    from recall_agent.tasks.v3.forum import _day
    assert _day({"created": "2026-09-22 17:39:00"}) <= 0 and _day({"created": "2026-11-21 00:00:00"}) == 21
    for seed in (7400, 7401, 20002, 20008):
        for t in generate("train", seed, 1, version=3):
            if t.template_id == "forum.v3.flair_backlog":
                k = int(t.params["since"].split()[-1])
                assert all(pid for pid, _ in t.params["plan"]), t.task_id
                assert len(t.params["plan"]) >= 6 and k >= 14, t.task_id
