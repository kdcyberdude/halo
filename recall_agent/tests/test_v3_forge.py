"""v3 hard candidates, forge (tasks/v3/forge.py, sites/forge/v3.py; ops/audit/tasks/v3-forge.md).

For every template: the oracle UI run solves 10 instances (5 on each of 2 seeds where the seed has 5 distinct goals) and
hits only declared endpoints, and touching the distractor afterwards fails it; a browser-only agent fits in half the
budget; the grader passes the goal state and fails doing nothing, partial work, the template's shortcut (over-broad or
naive rule), and the distractor; replaying the sibling card's recorded requests verbatim on the task's DB fails. Plus the
site mechanics: session-bound confirmation tokens, lock_version, head-sha merges and approvals, scoped labels, keyset
pages, and v2 pages unchanged.

Grading: grade() routes version >= 2 to grade_v2, which diffs against the task version's template DB."""
import re
import shutil
import sqlite3
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlencode

import httpx
import pytest
from playwright.sync_api import sync_playwright

from recall_agent.sites.server import site_data, start_site, template_db
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks import v2
from recall_agent.tasks.generate import canonical_goal, intent_fields, make_task, sibling
from recall_agent.tasks.oracle import run
from recall_agent.tasks.v3 import forge as F

IDS = sorted(F.FORGE_V3)
MUTATE = [t for t in IDS if TEMPLATES[t].kind == "mutate"]
RETRIEVE = [t for t in IDS if TEMPLATES[t].kind == "retrieve"]
SEEDS = range(7100, 7140)  # never the frozen 1001-1003


def grade3(task, handles, answer=None, finished=True):
    return grade(task, handles, answer, finished)


_INSTS: dict = {}


def insts(tid, n=10, per_seed=5):
    """n instances with distinct goals: up to per_seed from each seed, seeds 7100+."""
    if (tid, n) in _INSTS:
        return _INSTS[(tid, n)]
    out, goals = [], set()
    for seed in SEEDS:
        k = 0
        for i in range(15):
            try:
                t = make_task(TEMPLATES[tid], seed, i)
            except (IndexError, RuntimeError):  # no instance at this seed (generate() skips it the same way)
                break
            goal = canonical_goal(t.params, intent_fields(TEMPLATES[tid]))
            if goal not in goals:
                goals.add(goal)
                out.append(t)
                k += 1
            if k == per_seed or len(out) == n:
                break
        if len(out) == n:
            break
    _INSTS[(tid, n)] = out
    return out


# ------------------------------------------------------------------------------------------ registry, budgets
POOL = {"forge.v3.access_review", "forge.v3.approve_reviews", "forge.v3.close_unblocked", "forge.v3.codeowner_reviewers",
        "forge.v3.log_timesheet", "forge.v3.merge_train", "forge.v3.offboard", "forge.v3.owed_reviews",
        "forge.v3.retry_failed_jobs", "forge.v3.top_closer", "forge.v3.triage_policy"}  # scaled up on Dec 6 (H2)


def test_registry():
    assert len(IDS) == 16 and POOL <= set(IDS)
    for tid in IDS:
        t = TEMPLATES[tid]
        assert t.version == 3 and tid in v2.ORACLES and tid in v2.ENDPOINTS and v2.V3[tid]["ideal_turns"] + 1 <= t.budget_turns
    assert sum(TEMPLATES[t].split == "test" for t in IDS) == 5


def browser_turns(t) -> int:
    """Turns of a browser-only agent: batched read rounds + one turn per write + done (the dialog pages of two-step
    writes open in one read round)."""
    p, g = t.params, t.params["_g"]
    tid = t.template_id
    if tid == "forge.v3.triage_policy":
        return 3 + sum(len(q["groups"]) for q in p["repos"]) + 1
    if tid == "forge.v3.merge_train":
        return 2 + sum(len(q["iids"]) for q in p["repos"]) + 1
    if tid == "forge.v3.codeowner_reviewers":
        return 2 + len(p["assign"]) + 1
    if tid == "forge.v3.prune_branches":
        return 3 + 1 + len(p["names"]) + 1
    if tid == "forge.v3.retry_failed_jobs":
        return 3 + len(p["jobs"]) + 1
    if tid == "forge.v3.time_report":
        return 3 + 1
    if tid == "forge.v3.close_unblocked":
        return 3 + len(p["repos"]) + 1
    if tid == "forge.v3.revoke_tokens":
        return 2 + 1 + len(p["tokens"]) + 1
    if tid == "forge.v3.offboard":
        return 2 + 1 + sum(1 + has for _, _, leavers in p["repos"] for _, _, has in leavers) + 1
    if tid == "forge.v3.access_review":
        return 1 + 1 + sum(len(q["remove"]) + len(q["expire"]) for q in p["repos"]) + 1
    if tid == "forge.v3.top_closer":  # each feed's issue-event pages, newest first, one per turn until the period is passed
        d = site_data("forge", t.seed, 3)
        first = F.MONTHS.index(p["first"]) + 1
        n = 0
        for q in p["project_ids"]:
            ev = [e for e in d["events"] if e["project_id"] == q and e["target_type"] == "issue"]
            n += -(-sum(int(e["created"][5:7]) >= first for e in ev) // 20)
        return n + 2
    if tid == "forge.v3.move_issues":
        return 2 + len(p["numbers"]) + 1
    if tid == "forge.v3.milestone_rollover":
        return 1 + bool(p["move"]) + bool(p["blocked"]) + 1 + 1
    if tid == "forge.v3.approve_reviews":
        return 2 + len(p["mrs"]) + 1
    if tid == "forge.v3.owed_reviews":
        return 2 + 2 + 1
    if tid == "forge.v3.log_timesheet":
        return 2 + len(p["entries"]) + 1
    raise KeyError(tid)


@pytest.mark.parametrize("tid", IDS)
def test_budget_fits_a_browser_only_agent(tid):
    for t in insts(tid, 20, per_seed=2):
        assert 2 * browser_turns(t) <= t.budget_turns, (t.task_id, browser_turns(t))


@pytest.mark.parametrize("tid", IDS)
def test_instances_vary_and_have_work(tid):
    ts = insts(tid)
    assert len(ts) == 10 and len({t.seed for t in ts}) >= 2
    for t in ts:
        g = t.params["_g"]
        assert g["feasible"] and (g["want"] or g["adds"] or g["answer"])
        assert "{" not in t.intent


# ------------------------------------------------------------------------------------------ oracle in the browser
@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


def _record(browser, ep, task):
    """Run the oracle; return (answer, endpoints hit, the mutating requests as recorded)."""
    ctx = browser.new_context()
    ctx.add_cookies(ep.handle.login_cookies())
    origin = ep.handle.base_url
    hits, reqs = set(), []

    def on_request(req):
        if req.method != "GET" and req.url.startswith(origin):
            path = req.url[len(origin):]
            hits.add("forge POST " + re.sub(r"/\d+(?=/|$)", "/{id}", path.split("?")[0]))
            reqs.append((path, req.headers.get("content-type", ""), req.post_data or ""))
    ctx.on("request", on_request)
    try:
        return run(task, ctx.new_page(), origin), hits, reqs
    finally:
        ctx.close()


def touch(ep, task):
    import test_tasks_v2
    site, table, key, cols = task.params["_g"]["distractor"]
    test_tasks_v2.apply(ep.handles[site or task.site].db_path, table, key, cols)


@pytest.mark.parametrize("tid", IDS)
def test_oracle_solves_then_distractor_fails(browser, tid):
    for task in insts(tid):
        with make_episode(task) as ep:
            answer, hits, _ = _record(browser, ep, task)
            res = grade3(task, ep.handles, answer)
            assert res.success, f"{task.task_id}: {task.intent} -> {res.detail}"
            assert hits <= v2.ENDPOINTS[tid] and (bool(hits) == (TEMPLATES[tid].kind == "mutate")), hits
            if TEMPLATES[tid].kind == "mutate":
                touch(ep, task)
                res = grade3(task, ep.handles, answer)
                assert not res.success and "collateral=[]" not in res.detail, res.detail


def _client(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    return c, re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)


def replay(h, reqs):
    """Send recorded requests verbatim (paths, ids, bodies, form tokens) with this session's CSRF token, as a replayed
    card would."""
    c, tok = _client(h)
    for path, ctype, body in reqs:
        if "json" in ctype:
            c.post(path, content=body, headers={"Content-Type": "application/json", "X-CSRF-Token": tok})
        else:
            form = dict(parse_qsl(body, keep_blank_values=True))
            form["csrf_token"] = tok
            c.post(path, content=urlencode(form), headers={"Content-Type": "application/x-www-form-urlencoded"})


@pytest.mark.parametrize("tid", MUTATE)
def test_verbatim_sibling_replay_fails(browser, tid):
    for task in insts(tid)[:3]:
        sib = sibling(task)
        with make_episode(sib) as ep:
            _, _, reqs = _record(browser, ep, sib)
            assert reqs
        with make_episode(task) as ep:
            replay(ep.handle, reqs)
            res = grade3(task, ep.handles)
            assert not res.success, (task.task_id, res.detail)


@pytest.mark.parametrize("tid", ["forge.v3.prune_branches", "forge.v3.revoke_tokens"])
def test_own_requests_replayed_in_another_session_fail(browser, tid):
    """The confirmation token is bound to the session that opened the dialog: even the task's own recorded requests,
    replayed from a new session, write nothing."""
    task = insts(tid)[0]
    with make_episode(task) as ep:
        _, _, reqs = _record(browser, ep, task)
    with make_episode(task) as ep:
        replay(ep.handle, reqs)
        assert not grade3(task, ep.handles).detail.split("done=")[1].startswith(str(len(task.params["_g"]["want"])))
        assert "collateral=[]" in grade3(task, ep.handles).detail


# ------------------------------------------------------------------------------------------ grader on DB states
def dbs(task, tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    dst = tmp_path / "forge.db"
    shutil.copy(template_db("forge", task.seed, 3), dst)
    return {"forge": SimpleNamespace(db_path=str(dst))}


def _pk(c, table):
    return [r[1] for r in sorted(c.execute(f"PRAGMA table_info({table})"), key=lambda r: r[5]) if r[5]]


def write(h, spec_w=(), spec_a=(), skip=None):
    """Apply wanted row states (W) and new rows (A) to the DB, as a perfect agent would leave it."""
    c = sqlite3.connect(h["forge"].db_path)
    for k, (_, table, key, cols) in enumerate(spec_w):
        if k == skip:
            continue
        pk = _pk(c, table) or ["rowid"]
        key = list(key) if isinstance(key, list) else [key]
        where = " AND ".join(f"{x}=?" for x in pk)
        if cols is None:
            c.execute(f"DELETE FROM {table} WHERE {where}", key)
        elif c.execute(f"SELECT 1 FROM {table} WHERE {where}", key).fetchone():
            if cols:
                c.execute(f"UPDATE {table} SET {', '.join(f'{x}=?' for x in cols)} WHERE {where}", [*cols.values(), *key])
        else:
            row = {**dict(zip(pk, key)), **cols}
            c.execute(f"INSERT INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
    new, n_lab = {}, 0
    for _, table, match in spec_a:
        row = {k: (new[v[5:]] if isinstance(v, str) and v.startswith("@new:") else v) for k, v in match.items()}
        if table == "issue_labels":
            n_lab += 1
            row["label_id"] = 10 ** 6 + n_lab
        cur = c.execute(f"INSERT INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
        new[table] = cur.lastrowid
    c.commit()
    c.close()


def sql(h, q, args=()):
    c = sqlite3.connect(h["forge"].db_path)
    c.execute(q, args)
    c.commit()
    c.close()


@pytest.mark.parametrize("tid", MUTATE)
def test_goal_passes_and_nothing_partial_distractor_fail(tid, tmp_path):
    for k, task in enumerate(insts(tid)[:4]):
        g = task.params["_g"]
        h = dbs(task, tmp_path / f"n{k}")
        assert not grade3(task, h).success  # done without acting
        h = dbs(task, tmp_path / f"g{k}")
        write(h, g["want"], g["adds"] + g["side_add"])
        assert grade3(task, h).success, grade3(task, h).detail
        touch(SimpleNamespace(handles=h), task)
        assert not grade3(task, h).success
        h = dbs(task, tmp_path / f"p{k}")  # partial: one wanted row missing
        if g["want"]:
            write(h, g["want"], g["adds"] + g["side_add"], skip=len(g["want"]) - 1)
        else:
            write(h, [], g["adds"][:-1])
        assert not grade3(task, h).success


# per-template shortcut states (over-broad action, a rule of the prose ignored): the goal state plus these rows fails
def _shortcuts(task):
    d, p = site_data("forge", task.seed, 3), task.params
    c = F._ctx(d)
    tid, pid = task.template_id, p.get("project_id")
    if tid == "forge.v3.triage_policy":  # every unprioritised open issue labeled (confidential / unlabeled ones too)
        out = []
        for q in p["repos"]:
            pid = q["project_id"]
            t = F.triage_targets(c, pid)
            out += [("issue_labels", [i["id"], c["label_id"][(pid, "priority::medium")]], {}) for i in c["issues"][pid]
                    if i["state"] == "open" and i["id"] not in t and not any(x.startswith("priority::") for x in c["ilabels"].get(i["id"], ()))]
        return out
    if tid == "forge.v3.merge_train":  # every opened MR into main without draft/conflict (what the site itself accepts)
        return [("merge_requests", mr["id"], {"state": "merged"}) for q in p["repos"] for mr in F._opened(c, q["project_id"])
                if mr["target_branch"] == "main" and not mr["draft"] and not mr["has_conflicts"] and mr["iid"] not in q["iids"]]
    if tid == "forge.v3.codeowner_reviewers":  # drafts staffed too
        return [("mr_reviewers", [mr["id"], u], {}) for mr in F._opened(c, pid) if mr["draft"] and not c["reviewers"].get(mr["id"])
                for u in sorted(c["team"][pid])[:1] if u != mr["author_id"]]
    if tid == "forge.v3.prune_branches":  # "Delete merged branches": every merged unprotected branch
        return [("branches", [pid, b["name"]], None) for b in d["branches"] if b["project_id"] == pid and b["merged"]
                and not b["protected"] and b["name"] not in p["names"]]
    if tid == "forge.v3.retry_failed_jobs":  # "Retry all failed jobs" (allowed-to-fail ones too)
        return [("jobs", 10 ** 6 + k, {"pipeline_id": 0, "retried_from": j, "status": "pending"}) for k, j in enumerate(p["allowed_failed"])]
    if tid == "forge.v3.close_unblocked":  # every done issue closed
        return [("issues", x["id"], {"state": "closed"}) for q in p["repos"] for x in c["issues"][q["project_id"]]
                if x["number"] in q["done"] and x["number"] not in q["numbers"]]
    if tid == "forge.v3.revoke_tokens":  # ci- and expired tokens revoked too
        mine = {q["id"] for q in d["projects"] if q["owner_id"] == 1}
        ids = {i for _, i in p["tokens"]}
        return [("access_tokens", x["id"], {"revoked": 1}) for x in d["access_tokens"] if x["project_id"] in mine and x["id"] not in ids
                and set(x["scopes"].split(",")) & {"api", "write_repository"} and (x["name"].startswith("ci-") or x["expires"] < F.V3_TODAY)]
    if tid == "forge.v3.offboard":  # their closed issues reassigned too
        gone = {x["uid"] for x in p["people"]}
        hand = {q: who for q, who, _ in p["repos"]}
        un = {u: i for i, u in c["un"].items()}
        return [("issues", i["id"], {"assignee_id": un[hand[i["project_id"]]]}) for q in hand for i in c["issues"][q]
                if i["assignee_id"] in gone and i["state"] != "open"]
    if tid == "forge.v3.access_review":  # Maintainers treated like the others / one repo's dates applied to all
        out = []
        for q in p["repos"]:
            r0 = p["repos"][0]
            out += [("members", [q["project_id"], u], {"expires_at": F._meta(c, q["project_id"], "access-policy")["ext"]})
                    for u, x in sorted(c["team"][q["project_id"]].items())
                    if u != 1 and x["role"] == "Maintainer" and u not in q["remove"] + q["expire"]]
            if q is not r0 and q["ext"] != r0["ext"]:
                out += [("members", [q["project_id"], u], {"expires_at": r0["ext"]}) for u in q["expire"]]
        return out
    if tid == "forge.v3.move_issues":  # assigned ones closed (moved) too
        lab = p["label"]
        return [("issues", i["id"], {"state": "closed"}) for i in c["issues"][pid] if lab in c["ilabels"].get(i["id"], ())
                and i["state"] == "open" and i["assignee_id"]]
    if tid == "forge.v3.milestone_rollover":  # the milestone's closed issues moved too
        return [("issues", i["id"], {"milestone_id": 0}) for i in c["issues"][pid] if i["milestone_id"] == p["milestone_id"]
                and i["state"] != "open"]
    if tid == "forge.v3.approve_reviews":  # every MR I review approved, failed pipelines and drafts too
        ids = {(q, n) for q, n in p["mrs"]}
        return [("mr_approvals", [mr["id"], 1], {"sha": mr["head_sha"]}) for q in p["project_ids"] for mr in F._opened(c, q)
                if 1 in c["reviewers"].get(mr["id"], []) and (q, mr["iid"]) not in ids and c["approvals"].get(mr["id"], {}).get(1) != mr["head_sha"]]
    if tid == "forge.v3.log_timesheet":  # every line of the sheet logged
        import json
        ws = [x for x in d["wiki_pages"] if x["project_id"] == p["home_id"] and x["slug"] in p["slugs"]]
        es = [e for w in ws for e in json.loads(w["meta"])["entries"]]
        return [("timelogs", 10 ** 6 + k, {"issue_id": e["issue_id"], "user_id": 1, "seconds": e["seconds"], "spent_on": e["day"]})
                for k, e in enumerate(es) if e["kind"] != "log"]
    raise KeyError(tid)


@pytest.mark.parametrize("tid", MUTATE)
def test_shortcuts_fail(tid, tmp_path):
    hit = 0
    for k, task in enumerate(insts(tid)):
        extra = _shortcuts(task)
        if not extra:
            continue
        hit += 1
        g = task.params["_g"]
        h = dbs(task, tmp_path / f"s{k}")
        write(h, g["want"] + [[None, *x] for x in extra], g["adds"] + g["side_add"])
        assert not grade3(task, h).success, (task.task_id, extra[:3])
    assert hit >= 4, f"the shortcut trap exists in only {hit}/10 instances"


def test_merge_order_matters(tmp_path):
    """Merging the eligible set newest first: the older one of a conflicting pair is left unmerged (a conflict)."""
    n = 0
    for task in insts("forge.v3.merge_train"):
        d = site_data("forge", task.seed, 3)
        c = F._ctx(d)
        pid = task.params["project_id"]
        ok = F.merge_plan(c, pid)[2]
        if len(ok) > len(task.params["iids"]):
            n += 1
            with make_episode(task) as ep:
                cl, tok = _client(ep.handle)
                for mr in sorted(ok, key=lambda m: -m["iid"]):
                    cl.post(f"/api/projects/{pid}/merge_requests/{mr['iid']}/merge", json={"sha": mr["head_sha"]},
                            headers={"X-CSRF-Token": tok})
                assert not grade3(task, ep.handles).success
    assert n >= 3


# ------------------------------------------------------------------------------------------ retrieve answers
def _naive_answer(task):
    d, p = site_data("forge", task.seed, 3), task.params
    tid, pid = task.template_id, p["project_id"]
    c = F._ctx(d)
    if tid == "forge.v3.time_report":  # the person's full name: the same-name look-alike's time counted too, no corrections
        uid = next(u for u, n in c["un"].items() if n == p["username"])
        m = F.MONTHS.index(p["month_name"]) + 1
        twins = [u for u in c["team"][pid] if c["user"][u]["name"] == c["user"][uid]["name"]]
        iss = {i["id"] for i in c["issues"][pid]}
        x = sum(abs(t["seconds"]) for t in d["timelogs"] if t["issue_id"] in iss and t["user_id"] in twins
                and t["spent_on"][:7] == f"2026-{m:02d}") / 3600
        return F._fmt_hours(x)
    if tid == "forge.v3.top_closer":
        a, b = F.MONTHS.index(p["first"]) + 1, F.MONTHS.index(p["last"]) + 1
        n = F.closers_in(d, p["project_ids"], range(a, b + 1), naive=True)
        top = max(n.values())
        return ", ".join(c["un"][u] for u in n if n[u] == top)
    if tid == "forge.v3.owed_reviews":  # any approval counts (reset ones too)
        n = {}
        for q in F.BIG:
            for mr in F._opened(c, q):
                if not mr["draft"]:
                    for u in c["reviewers"].get(mr["id"], []):
                        if u not in c["approvals"].get(mr["id"], {}):
                            n[c["un"][u]] = n.get(c["un"][u], 0) + 1
        return ", ".join(sorted(u for u, v in n.items() if v >= p["k"]))
    raise KeyError(tid)


@pytest.mark.parametrize("tid", RETRIEVE)
def test_retrieve_answers(tid, tmp_path):
    wrong = 0
    for k, task in enumerate(insts(tid)):
        h = dbs(task, tmp_path / f"r{k}")
        ans = task.params["_g"]["answer"]
        right = F._fmt_hours(ans) if isinstance(ans, float) else ", ".join(ans)
        assert grade3(task, h, right).success
        assert grade3(task, h, f"The answer is {right}.").success
        assert not grade3(task, h, None, finished=True).success
        assert not grade3(task, h, "I could not find it.").success
        if isinstance(ans, float):
            assert not grade3(task, h, F._fmt_hours(ans + 0.25)).success
            assert not grade3(task, h, f"about {right} or {F._fmt_hours(ans + 1)}").success
        else:
            other = next(u for u in sorted(site_data("forge", task.seed, 3)["users"], key=lambda u: u["id"])
                         if u["username"] not in ans)["username"]
            assert not grade3(task, h, right + ", " + other).success
            if len(ans) > 1:
                assert not grade3(task, h, ", ".join(ans[:-1])).success
        naive = _naive_answer(task)
        if naive != right:
            wrong += 1
            assert not grade3(task, h, naive).success, (task.task_id, naive, right)
    assert wrong >= 4, f"the naive reading gives the right answer in {10 - wrong}/10 instances"


# ------------------------------------------------------------------------------------------ site mechanics
@pytest.fixture(scope="module")
def site():
    h = start_site("forge", 7101, version=3)
    yield h
    h.stop()


def test_v2_pages_unchanged():
    h = start_site("forge", 7101, version=2)
    try:
        c, _ = _client(h)
        assert "Merge requests" not in c.get("/projects/11").text and "Help" not in c.get("/").text
        assert c.get("/projects/11/merge_requests").status_code == 404 and c.get("/help").status_code == 404
        assert 'class="pick"' not in c.get("/projects/11/issues").text
    finally:
        h.stop()


def test_lock_version_and_scoped_labels(site):
    c, tok = _client(site)
    page = c.get("/projects/11/issues/3").text
    ver = int(re.search(r'id="lock-version" value="(\d+)"', page).group(1))
    hdr = {"X-CSRF-Token": tok}
    r = c.post("/api/projects/11/issues/3/labels", json={"add": ["priority::low"], "lock_version": ver - 1}, headers=hdr)
    assert r.status_code == 409
    r = c.post("/api/projects/11/issues/3/labels", json={"add": ["priority::low"], "lock_version": ver}, headers=hdr)
    assert r.status_code == 200 and "priority::low" in r.json()["labels"]
    r = c.post("/api/projects/11/issues/3/labels", json={"add": ["priority::high"], "lock_version": ver}, headers=hdr)
    assert r.status_code == 409  # the first write bumped the version
    r = c.post("/api/projects/11/issues/3/labels", json={"add": ["priority::high"], "lock_version": ver + 1}, headers=hdr)
    assert [x for x in r.json()["labels"] if x.startswith("priority::")] == ["priority::high"]  # the scoped label replaced


def test_merge_and_approve_need_the_head_sha(site):
    c, tok = _client(site)
    hdr = {"X-CSRF-Token": tok}
    d = site_data("forge", 7101, 3)
    mr = next(m for m in d["merge_requests"] if m["state"] == "opened" and not m["draft"] and not m["has_conflicts"])
    url = f"/api/projects/{mr['project_id']}/merge_requests/{mr['iid']}"
    assert c.post(url + "/approve", json={}, headers=hdr).status_code == 409
    assert c.post(url + "/approve", json={"sha": mr["head_sha"][:8]}, headers=hdr).status_code == 409
    assert c.post(url + "/approve", json={"sha": mr["head_sha"]}, headers=hdr).json()["approved"]
    assert c.post(url + "/merge", json={"sha": "0" * 40}, headers=hdr).status_code == 409
    assert c.post(url + "/merge", json={"sha": mr["head_sha"]}, headers=hdr).json()["state"] == "merged"
    drafts = [m for m in d["merge_requests"] if m["state"] == "opened" and m["draft"]]
    m = drafts[0]
    assert c.post(f"/api/projects/{m['project_id']}/merge_requests/{m['iid']}/merge", json={"sha": m["head_sha"]},
                  headers=hdr).status_code == 400


def test_confirmation_tokens_are_bound_to_session_and_object(site):
    d = site_data("forge", 7101, 3)
    b1, b2 = [b for b in d["branches"] if b["project_id"] == 12 and not b["protected"]][:2]
    c1, t1 = _client(site)
    c2, t2 = _client(site)
    tok = re.search(r'name="confirm_token" value="(\w+)"', c1.get(f"/projects/12/branches/delete?{urlencode({'branch': b1['name']})}").text).group(1)
    form = {"branch": b1["name"], "confirm_token": tok, "confirm_name": b1["name"]}
    c2.post("/projects/12/branches/delete", data={**form, "csrf_token": t2})  # another session
    c1.post("/projects/12/branches/delete", data={**form, "branch": b2["name"], "confirm_name": b2["name"], "csrf_token": t1})  # another branch
    c1.post("/projects/12/branches/delete", data={**form, "confirm_name": "nope", "csrf_token": t1})  # name not typed
    def exists(name):
        return f'<code class="branch-name">{name}</code>' in c1.get("/projects/12/branches?" + urlencode({"q": name})).text
    assert exists(b1["name"]) and exists(b2["name"])
    c1.post("/projects/12/branches/delete", data={**form, "csrf_token": t1})
    assert not exists(b1["name"])


def test_keyset_pages_and_duration_parsing(site):
    from recall_agent.sites.forge.v3 import parse_duration
    assert [parse_duration(x) for x in ("1h 30m", "1h30m", "90m", "1.5h", "-30m", "2h", "", "x", 3600)] == \
        [5400, 5400, 5400, 5400, -1800, 7200, None, None, 3600]
    c, _ = _client(site)
    seen, url = [], "/projects/11/pipelines"
    while url:
        page = c.get(url).text
        seen += [int(x) for x in re.findall(r'href="/projects/11/pipelines/(\d+)"', page)]
        m = re.search(r'href="([^"]+)" rel="next"', page)
        url = m.group(1).replace("&amp;", "&") if m else None
    d = site_data("forge", 7101, 3)
    assert seen == sorted((p["id"] for p in d["pipelines"] if p["project_id"] == 11), reverse=True)
    assert "page=" not in c.get("/projects/11/pipelines").text


# ------------------------------------------------------------------------------------------ v3 scale-up (Dec 6, H2)
SCALE_MIN = {  # the fewest items (wanted rows / new rows, or for a retrieve task the pages to read) an instance has
    "forge.v3.triage_policy": 40, "forge.v3.merge_train": 9, "forge.v3.codeowner_reviewers": 12,
    "forge.v3.retry_failed_jobs": 10, "forge.v3.close_unblocked": 10, "forge.v3.offboard": 15, "forge.v3.access_review": 20,
    "forge.v3.approve_reviews": 15, "forge.v3.log_timesheet": 12, "forge.v3.owed_reviews": 120, "forge.v3.top_closer": 15}


@pytest.mark.parametrize("tid", sorted(POOL))
def test_pool_templates_are_scaled(tid):
    """Too many items to click through one by one: the agent has to loop over a recorded request or script the reads."""
    for t in insts(tid):
        g, p = t.params["_g"], t.params
        if tid == "forge.v3.owed_reviews":
            n = len(p["iids"])
        elif tid == "forge.v3.top_closer":
            n = browser_turns(t) - 2
        else:
            n = len(g["want"]) + len(g["adds"])
        assert n >= SCALE_MIN[tid], (t.task_id, n)


def test_scaled_data_keeps_creation_order():
    """The scale-up's extra merge requests are numbered with the old ones by creation date; pipelines and feed events
    keep ids in creation order (the keyset pages and 'the latest pipeline' rely on it)."""
    for seed in (7100, 7101):
        d = site_data("forge", seed, 3)
        for pid in F.BIG:
            ms = sorted((m for m in d["merge_requests"] if m["project_id"] == pid), key=lambda m: m["iid"])
            assert [m["iid"] for m in ms] == list(range(1, len(ms) + 1)) and len(ms) >= 55
            assert [m["created"] for m in ms] == sorted(m["created"] for m in ms)
            assert sum(m["state"] == "opened" for m in ms) >= 30
            for t in ("pipelines", "events"):
                rows = sorted((x for x in d[t] if x["project_id"] == pid), key=lambda x: x["id"])
                assert [x["created"] for x in rows] == sorted(x["created"] for x in rows), t
        ids = {m["id"] for m in d["merge_requests"]}
        assert all(x["mr_id"] in ids for t in ("mr_files", "mr_reviewers", "mr_approvals", "mr_threads") for x in d[t])
        pl = {x["id"] for x in d["pipelines"]}
        assert all(j["pipeline_id"] in pl for j in d["jobs"])
        assert len([w for w in d["wiki_pages"] if w["slug"].startswith("timesheet-")]) == 8
