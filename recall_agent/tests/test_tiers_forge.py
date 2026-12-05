"""Forge difficulty tiers (ops/audit/tasks/tiers-forge.md): for every forge template and tier 1-3, tier 1 is the original
generation; the oracle UI run solves sampled instances of every tier and hits only the declared endpoints; a
browser-only agent's turns stay within half the cold budget; and the grader takes valid alternative routes (direct
requests as a replay makes them, another order, @usernames, other answer formats) while rejecting done-without-acting,
a false infeasible claim, partial work, acting on every candidate, look-alikes and confident wrong answers."""
import hashlib
import json
import re
from contextlib import contextmanager

import httpx
import pytest
from playwright.sync_api import sync_playwright

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks import v2
from recall_agent.tasks.v2 import ENDPOINTS, FORGE_TIER_IDEAL, FORGE_TIER_OVERRIDE, FORGE_TIERS, V2
from test_sites_v2 import _oracle
from test_tasks_v2 import touch_distractor

FORGE = sorted(FORGE_TIERS)
SEEDS = range(7000, 7060)  # checks use seeds >= 7000 (never the frozen 1001-1003)
TIERS = (1, 2, 3)


@contextmanager
def tier(n):
    old = dict(FORGE_TIER_OVERRIDE)
    FORGE_TIER_OVERRIDE.clear()
    FORGE_TIER_OVERRIDE["*"] = n
    try:
        yield
    finally:
        FORGE_TIER_OVERRIDE.clear()
        FORGE_TIER_OVERRIDE.update(old)


def inst(tid, n, feasible=True, cond=lambda t: True, seeds=SEEDS):
    with tier(n):
        for seed in seeds:
            for i in range(4):
                try:
                    t = make_task(TEMPLATES[tid], seed, i)
                except (IndexError, RuntimeError):
                    break
                if t.params["_g"]["feasible"] == feasible and cond(t):
                    assert t.params["tier"] == n
                    return t
    raise AssertionError(f"no {tid} tier {n} instance (feasible={feasible})")


def client(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    return c, re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)


class Forge:
    """What a replaying agent sends: the site's own requests, by username / project id / issue number."""

    def __init__(self, ep, task):
        self.c, self.tok = client(ep.handle)
        self.d = site_data("forge", task.seed, 2)
        self.uid = {u["username"]: u["id"] for u in self.d["users"]}
        self.pid = {p["name"]: p["id"] for p in self.d["projects"]}

    def api(self, path, body):
        r = self.c.post(path, json=body, headers={"X-CSRF-Token": self.tok})
        assert r.status_code in (200, 400), r.text
        return r

    def follow(self, username, want=True):
        self.api(f"/api/users/{self.uid[username]}/follow", {"follow": want})

    def invite(self, pid, username, role):
        r = self.c.post(f"/projects/{pid}/members", data={"csrf_token": self.tok, "username": username, "access_level": role})
        assert r.status_code == 303, r.text

    def issue(self, pid, title, body="Opening this one."):
        r = self.c.post(f"/projects/{pid}/issues", data={"csrf_token": self.tok, "title": title, "description": body})
        assert r.status_code == 303, r.text

    def assign(self, pid, num, username):
        return self.api(f"/api/projects/{pid}/issues/{num}/assignee", {"assignee_username": username})

    def star(self, pid, want=True):
        self.api(f"/api/projects/{pid}/star", {"star": want})

    def team(self, pid):
        return {m["user_id"]: m["role"] for m in self.d["members"] if m["project_id"] == pid}

    def name(self, uid):
        return next(u["username"] for u in self.d["users"] if u["id"] == uid)


# ------------------------------------------------------------------------------------------- generation per tier
def test_tier1_is_the_original_generation():
    """Tier 1 samples exactly what the templates sampled before tiers existed (same rng draws, intents and targets):
    the hash below was taken from the pre-tier code with the tier-only keys left out."""
    new_keys = {"also", "named", "tier", "stay", "skip", "same_role", "purpose", "cond", "pages", "labels", "label_names",
                "by_label", "kind", "which", "any_label", "keep", "milestones", "ms_phrase", "kept"}
    h = hashlib.sha256()
    with tier(1):
        for tid in FORGE:
            for seed in range(7000, 7006):
                t = make_task(TEMPLATES[tid], seed, 0)
                p = {k: v for k, v in t.params.items() if k not in new_keys}
                if "issues" in p:
                    p["issues"] = [{k: v for k, v in x.items() if k != "milestone"} for x in p["issues"]]
                h.update(json.dumps([t.intent, p], sort_keys=True, default=str).encode())
                assert t.params["tier"] == 1
    assert h.hexdigest()[:16] == "14d4ca5c6fe55743"


def test_default_tiers_and_override():
    assert set(FORGE_TIERS) == {k for k in V2 if k.startswith("forge.")}
    assert {k for k, v in FORGE_TIERS.items() if v == 3} == {  # >= 85% in the 2026-12-04 baseline
        "forge.wa330.follow", "forge.wa298.members_of_my_repo", "forge.wa354.star_top", "forge.chore.assign_to_author"}
    for tid in FORGE:
        assert make_task(TEMPLATES[tid], 7001, 0).params["tier"] == FORGE_TIERS[tid]
        with tier(1):
            assert make_task(TEMPLATES[tid], 7001, 0).params["tier"] == 1


def test_env_var_tier(monkeypatch):
    monkeypatch.setenv("RECALLBENCH_TIER", "forge.wa351.add_members=3,1")
    assert make_task(TEMPLATES["forge.wa351.add_members"], 7001, 0).params["tier"] == 3
    assert make_task(TEMPLATES["forge.wa330.follow"], 7001, 0).params["tier"] == 1


def _reads(t):
    """Sequential read rounds a browser-only agent needs before the writes (independent page loads batched per round)."""
    p, n = t.params, t.params["tier"]
    return {"forge.wa330.follow": 1 + bool(p.get("named")),  # user searches; the named people's repo member pages
            "forge.wa351.add_members": 1 + (n > 1),           # project search; its members page (who is in already)
            "forge.wa293.invite_collaborators": 1 + (n > 1),  # project search; the other repo's members page (roles)
            "forge.wa328.open_issue": 1 + (n > 1),            # project searches; each repo's issue search for the title
            "forge.wa298.members_of_my_repo": 2 + (n > 1),    # search (+ your profile: your repos); members; open lists
            "forge.wa999.assign_issues": 3,                   # project search; filtered list page 1; its other pages
            "forge.wa354.star_top": 2 + (n == 3),             # the sorted list page 1; its other pages (+ candidates' pages)
            "forge.chore.staff_by_workload": 3 + (n > 1),     # both repos; the src list(s), 2 rounds (dst members in round 2)
            "forge.chore.assign_to_author": 4 + (n == 3)}[t.template_id]  # repo (+ milestones); filtered list(s), 2 rounds; issue + members


def _writes(t):
    p, tid = t.params, t.template_id
    if tid == "forge.wa330.follow":
        return len(p["needs"]) + len(p["named"])
    if tid in ("forge.wa354.star_top", "forge.wa999.assign_issues"):
        return len(p["needs"])
    return len(p["_g"]["want"]) + len(p["_g"]["adds"])


@pytest.mark.parametrize("tid", FORGE)
def test_every_tier_solvable_within_budget(tid):
    """Each tier: instances exist on most seeds, the ideal warm plan + 1 (par) fits budget_turns, and a browser-only agent
    (one turn per write, reads batched per round, then done) needs at most half the cold budget (3 x budget_turns)."""
    budget = TEMPLATES[tid].budget_turns
    for n in TIERS:
        assert FORGE_TIER_IDEAL[tid][n - 1] + 1 <= budget
        ok, worst = 0, 0
        with tier(n):
            for seed in range(7000, 7030):
                try:
                    t = make_task(TEMPLATES[tid], seed, 0)
                except (IndexError, RuntimeError):
                    continue
                ok += 1
                if t.params["_g"]["feasible"]:
                    worst = max(worst, _reads(t) + _writes(t) + 1)
        assert ok >= 26, (tid, n, ok)
        # tier 1 is unchanged: wa999's 13-15-issue instances already need up to 17 of its 30 cold turns
        assert 2 * worst <= 3 * budget or (n == 1 and tid == "forge.wa999.assign_issues" and worst <= 17), (tid, n, worst, budget)


@pytest.mark.parametrize("tid", FORGE)
def test_tier_intents_read_naturally(tid):
    for n in TIERS:
        t = inst(tid, n)
        assert "{" not in t.intent and "  " not in t.intent and " ." not in t.intent and ",," not in t.intent, t.intent


# --------------------------------------------------------------------------------------- oracle UI run per tier
@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


CASES = [(tid, n) for tid in FORGE for n in TIERS]


@pytest.mark.parametrize("tid,n", CASES, ids=[f"{t}-t{n}" for t, n in CASES])
def test_oracle_solves_every_tier(browser, tid, n):
    task = inst(tid, n, seeds=range(7100, 7160))
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        res = grade(task, ep.handles, answer)
        assert res.success, f"{task.intent} -> {res.detail}"
        assert hits == ENDPOINTS[tid], hits
        touch_distractor(ep, task)
        assert not grade(task, ep.handles, answer).success


@pytest.mark.parametrize("tid,n", [(t, n) for t in ("forge.wa999.assign_issues", "forge.chore.assign_to_author") for n in (2, 3)])
def test_infeasible_tiers(browser, tid, n):
    task = inst(tid, n, feasible=False)
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        assert not hits and grade(task, ep.handles, answer).success, answer
        # graded on the outcome since 2026-12-05: nothing was written, so any wording passes; no done or a write fails
        assert grade(task, ep.handles, "Done, all assigned.").success and grade(task, ep.handles, "This is not possible.").success
        assert not grade(task, ep.handles, None).success
        touch_distractor(ep, task)
        assert not grade(task, ep.handles, answer).success


# ------------------------------------------------------------------------------------- grader, per template
def common_fails(task, ep):
    assert not grade(task, ep, None).success                           # done without acting
    assert not grade(task, ep, "Done: all of them are handled.").success
    assert not grade(task, ep, "This is not possible: nothing matches.").success  # infeasible claimed on a feasible task


@pytest.mark.parametrize("n", TIERS)
def test_follow(n):
    task = inst("forge.wa330.follow", n)
    p = task.params
    todo = p["needs"] + [x["username"] for x in p["named"]]
    with make_episode(task) as ep:
        f = Forge(ep, task)
        common_fails(task, ep)
        for u in todo[:-1]:
            f.follow(u)
        assert not grade(task, ep, "Done").success                     # partial
        f.follow(todo[-1])
        assert grade(task, ep, "Followed them all.").success
        for u in [u for u in p["usernames"] if u not in todo][:1]:   # re-following an already followed account: no change
            f.follow(u)
        assert grade(task, ep, "Followed them all.").success
    with make_episode(task) as ep:  # clicking the button on every listed profile unfollows the ones already followed
        f = Forge(ep, task)
        for u in json.loads(p["account_list"]):
            f.follow(u, u in p["needs"])
        for u in [x["username"] for x in p["named"]]:
            f.follow(u)
        assert not grade(task, ep, "Done").success
    if n == 3:  # the named person's same-name look-alike instead of / as well as them
        with make_episode(task) as ep:
            f = Forge(ep, task)
            touch_distractor(ep, task)  # follows the first named person's look-alike
            for u in todo:
                f.follow(u)
            r = grade(task, ep, "Done")
            assert not r.success and "collateral=[]" not in r.detail
        with make_episode(task) as ep:
            f = Forge(ep, task)
            for u in p["needs"]:
                f.follow(u)
            _, _, (_, tw), _ = p["_g"]["distractor"]
            f.follow(f.name(tw))
            f.follow(p["named"][1]["username"])
            assert not grade(task, ep, "Done").success


@pytest.mark.parametrize("n", TIERS)
def test_add_members(n):
    task = inst("forge.wa351.add_members", n)
    p = task.params
    with make_episode(task) as ep:
        f = Forge(ep, task)
        common_fails(task, ep)
        for i, u in enumerate(reversed(p["usernames"])):  # another order, @usernames
            if i == len(p["usernames"]) - 1:
                assert not grade(task, ep, "Done").success
            f.invite(p["project_id"], "@" + u if i % 2 else u, p["role_value"])
        assert grade(task, ep, "Added.").success
        for u in p["stay"]:  # re-adding a member with the role they already have changes nothing
            f.invite(p["project_id"], u, f.team(p["project_id"])[f.uid[u]])
        assert grade(task, ep, "Added.").success
        for u in p["stay"]:  # adding everyone listed, members included, changes their role
            f.invite(p["project_id"], u, p["role_value"])
        assert not grade(task, ep, "Added.").success or not p["stay"]
    if n == 3:  # a new user whose same-name look-alike is a member must still be added
        d = site_data("forge", task.seed, 2)
        name = {u["username"]: u["name"] for u in d["users"]}
        team = {u["username"] for u in d["users"] for m in d["members"] if m["project_id"] == p["project_id"] and m["user_id"] == u["id"]}
        twin_new = next(u for u in p["usernames"] if any(name[v] == name[u] for v in team))
        with make_episode(task) as ep:
            f = Forge(ep, task)
            for u in p["usernames"]:
                if u != twin_new:
                    f.invite(p["project_id"], u, p["role_value"])
            assert not grade(task, ep, "Skipped the existing members.").success


@pytest.mark.parametrize("n", TIERS)
def test_invite_collaborators(n):
    task = inst("forge.wa293.invite_collaborators", n)
    p = task.params
    roles = p.get("roles") or {u: "Reporter" for u in p["usernames"]}  # tier 1: any role
    with make_episode(task) as ep:
        f = Forge(ep, task)
        common_fails(task, ep)
        for u in p["usernames"][:-1]:
            f.invite(p["project_id"], u, roles[u])
        assert not grade(task, ep, "Done").success
        f.invite(p["project_id"], p["usernames"][-1], roles[p["usernames"][-1]])
        assert grade(task, ep, "Invited.").success
    if n == 1:
        return
    with make_episode(task) as ep:  # one role for everyone (the roles differ)
        f = Forge(ep, task)
        for u in p["usernames"]:
            f.invite(p["project_id"], u, "Developer")
        assert not grade(task, ep, "Invited.").success
    if n == 3:  # inviting everyone listed with their role in the other repo changes the existing member's role
        with make_episode(task) as ep:
            f = Forge(ep, task)
            held = {f.name(u): r for u, r in f.team(p["src_id"]).items()}
            for u in p["usernames"] + p["stay"]:
                f.invite(p["project_id"], u, held[u])
            r = grade(task, ep, "Invited.")
            assert not r.success and "collateral=[]" not in r.detail


@pytest.mark.parametrize("n", TIERS)
def test_open_issue(n):
    task = inst("forge.wa328.open_issue", n)
    p = task.params
    with make_episode(task) as ep:
        f = Forge(ep, task)
        common_fails(task, ep)
        for name in p["repo_names"]:
            f.issue(f.pid[name], p["title"], "a different description")
        assert grade(task, ep, "Opened.").success
        f.issue(f.pid[p["repo_names"][0]], p["title"])  # a second issue in one repo
        assert not grade(task, ep, "Opened.").success
    with make_episode(task) as ep:
        f = Forge(ep, task)
        for name in p["repo_names"][1:]:
            f.issue(f.pid[name], p["title"])
        assert not grade(task, ep, "Opened.").success  # partial
    if n > 1:
        with make_episode(task) as ep:  # every listed repo, also those that already have it open
            f = Forge(ep, task)
            for name in p["listed"]:
                f.issue(f.pid[name], p["title"])
            r = grade(task, ep, "Opened.")
            assert not r.success and "collateral=[]" not in r.detail
        with make_episode(task) as ep:  # a slightly different title
            f = Forge(ep, task)
            for name in p["repo_names"]:
                f.issue(f.pid[name], p["title"] + "s")
            assert not grade(task, ep, "Opened.").success


@pytest.mark.parametrize("n", TIERS)
def test_members_of_my_repo(n):
    task = inst("forge.wa298.members_of_my_repo", n)
    p = task.params
    want = p["_g"]["answer"]
    d = site_data("forge", task.seed, 2)
    un = {u["id"]: u["username"] for u in d["users"]}
    members = sorted(un[m["user_id"]] for m in d["members"] if m["project_id"] == p["project_id"] and m["user_id"] != 1)
    with make_episode(task) as ep:
        assert grade(task, ep, ", ".join(reversed(want))).success
        assert grade(task, ep, "The members are: " + _and_list(want) + ".").success
        assert grade(task, ep, "\n".join(f"- @{x}" for x in want)).success
        assert not grade(task, ep, None).success
        assert not grade(task, ep, "None of them.").success
        assert not grade(task, ep, f"Not possible: {p['repo']} does not exist.").success
        if want != members:
            assert not grade(task, ep, ", ".join(members)).success  # every member (tiers 2-3: the condition matters)
        if len(want) > 1:
            assert not grade(task, ep, ", ".join(want[:-1])).success
        other = next(x for x in members if x not in want) if want != members else un[next(
            u["id"] for u in d["users"] if u["username"] not in members and u["id"] != 1)]
        assert not grade(task, ep, ", ".join(want + [other])).success  # one wrong name added
        assert not grade(task, ep, ", ".join([other] + want[1:])).success  # a confident wrong list
        assert not grade(task, ep, ", ".join(want) + f", {p['me']}").success
    if n > 1:
        assert want != members and 1 <= len(want) < len(members)


def _and_list(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


@pytest.mark.parametrize("n", TIERS)
def test_assign_issues(n):
    task = inst("forge.wa999.assign_issues", n, cond=lambda t: n == 1 or len(t.params["by_label"]) > 1)
    p = task.params
    d = site_data("forge", task.seed, 2)
    labs = {lab["id"]: lab["name"] for lab in d["labels"]}
    tagged = {il["issue_id"] for il in d["issue_labels"] if labs[il["label_id"]] in p["label_names"]}
    every = [i["number"] for i in d["issues"] if i["project_id"] == p["project_id"] and i["state"] == "open" and i["id"] in tagged]
    with make_episode(task) as ep:
        f = Forge(ep, task)
        common_fails(task, ep)
        for k in reversed(p["needs"][1:]):
            assert f.assign(p["project_id"], k, p["account"]).json()["ok"]
        assert not grade(task, ep, "Done").success
        f.assign(p["project_id"], p["needs"][0], p["account"])
        assert grade(task, ep, "Assigned.").success
    with make_episode(task) as ep:  # every open issue with the label(s), the assigned ones too
        f = Forge(ep, task)
        for k in every:
            f.assign(p["project_id"], k, p["account"])
        r = grade(task, ep, "Assigned.")
        assert r.success == (n == 1), r.detail
    if n > 1:  # tier 2: either of two labels, tier 3: any of three
        assert set(p["by_label"]) <= set(p["label_names"]) and len(p["label_names"]) == n
        with make_episode(task) as ep:  # only one label's issues
            f = Forge(ep, task)
            for k in next(iter(p["by_label"].values())):
                f.assign(p["project_id"], k, p["account"])
            assert not grade(task, ep, "Assigned.").success


@pytest.mark.parametrize("n", TIERS)
def test_star_top(n):
    task = inst("forge.wa354.star_top", n)
    p = task.params
    d = site_data("forge", task.seed, 2)
    ps = sorted(d["projects"], key=lambda x: (-x["stars"], x["name"]))
    with make_episode(task) as ep:
        f = Forge(ep, task)
        common_fails(task, ep)
        for i in reversed(p["needs"][1:]):
            f.star(i)
        assert not grade(task, ep, "Done").success
        f.star(p["needs"][0])
        already = [i for i in p["project_ids"] if i not in p["needs"]]
        for i in already[:1]:  # Unstar, then Star again: back to starred
            f.star(i, False)
            f.star(i, True)
        assert grade(task, ep, "Starred.").success
        for i in already[:1]:  # pressing the button on an already starred top repo unstars it
            f.star(i, False)
            assert not grade(task, ep, "Starred.").success
    if n == 3:  # the top k of all repos, ignoring the condition
        with make_episode(task) as ep:
            f = Forge(ep, task)
            for x in ps[:p["k"]]:
                f.star(x["id"])
            assert not grade(task, ep, "Starred.").success
        _star_top_t3(task, ps)
    with make_episode(task) as ep:  # one too many
        f = Forge(ep, task)
        for i in p["needs"]:
            f.star(i)
        touch_distractor(ep, task)
        assert not grade(task, ep, "Starred.").success


def _star_top_t3(task, ps):
    """Tier 3 counts only the repos I have not starred yet (the star state shows on each repo's page)."""
    p, d = task.params, site_data("forge", task.seed, 2)
    mine = {s["project_id"] for s in d["stars"] if s["user_id"] == 1}
    kind, cond = p["kind"].strip(), p["cond"]
    pool = [x for x in ps if (not kind or x["visibility"] == kind) and ("do not own" not in cond or x["owner_id"] != 1)]
    un = [x for x in pool if x["id"] not in mine]
    assert p["needs"] == p["project_ids"] == [x["id"] for x in un[:p["k"]]] and not set(p["needs"]) & mine
    assert cond.endswith("have not starred yet") and un[p["k"] - 1]["stars"] - un[p["k"]]["stars"] >= 2
    assert p["starred_above"] == [x["id"] for x in pool if x["id"] in mine and x["stars"] > un[p["k"] - 1]["stars"]]
    with make_episode(task) as ep:  # Unstar then Star again on a starred repo above the cut: no change, passes
        f = Forge(ep, task)
        for i in p["needs"]:
            f.star(i)
        for i in p["starred_above"][:1]:
            f.star(i, False)
            f.star(i, True)
        assert grade(task, ep, "Starred.").success
        for i in p["starred_above"][:1]:  # pressing the button on it once unstars it
            f.star(i, False)
            assert not grade(task, ep, "Starred.").success
    if p["starred_above"]:
        with make_episode(task) as ep:  # the top k of the list with the starred ones skipped: the cut not pushed down
            f = Forge(ep, task)
            for x in pool[:p["k"]]:
                if x["id"] not in mine:
                    f.star(x["id"])
            assert not grade(task, ep, "Starred.").success
    if pool is not ps and len(pool) < len(ps):  # the top k not yet starred repos of all repos (list condition ignored)
        un_all = [x for x in ps if x["id"] not in mine][:p["k"]]
        if [x["id"] for x in un_all] != p["needs"]:
            with make_episode(task) as ep:
                f = Forge(ep, task)
                for x in un_all:
                    f.star(x["id"])
                assert not grade(task, ep, "Starred.").success


def test_star_top_t3_traps_are_common():
    """Most tier-3 instances have an already starred repo above the cut and (for a filtered list) an excluded one."""
    tasks = [inst("forge.wa354.star_top", 3, seeds=[s]) for s in range(7000, 7040)]
    assert sum(bool(t.params["starred_above"]) for t in tasks) >= 36
    assert all(5 <= len(t.params["needs"]) <= 8 or len(t.params["needs"]) == 4 for t in tasks)


@pytest.mark.parametrize("n", TIERS)
def test_staff_by_workload(n):
    task = inst("forge.chore.staff_by_workload", n)
    p = task.params
    d = site_data("forge", task.seed, 2)
    un = {u["id"]: u["username"] for u in d["users"]}
    load = {}
    for i in d["issues"]:
        if i["project_id"] == p["src_id"] and i["state"] == "open" and i["assignee_id"]:
            load[i["assignee_id"]] = load.get(i["assignee_id"], 0) + 1
    rule = {un[u]: p["hi"] if c >= p["k"] else p["lo"] for u, c in load.items()}
    assert all(x["role"] == rule[x["username"]] for x in p["people"])
    with make_episode(task) as ep:
        f = Forge(ep, task)
        common_fails(task, ep)
        for x in reversed(p["people"]):
            f.invite(p["dst_id"], x["username"], x["role"])
        assert grade(task, ep, "Added.").success
        f.invite(p["dst_id"], p["people"][0]["username"], p["lo"] if p["people"][0]["role"] == p["hi"] else p["hi"])
        assert not grade(task, ep, "Added.").success  # a wrong role
    if n > 1:
        with make_episode(task) as ep:  # every open-issue assignee of src (the label condition ignored)
            f = Forge(ep, task)
            for u, role in rule.items():
                f.invite(p["dst_id"], u, role)
            assert not grade(task, ep, "Added.").success
    if n == 3:
        assert p["kept"]
        with make_episode(task) as ep:  # re-adding the people already in dst with the computed role
            f = Forge(ep, task)
            for x in p["people"]:
                f.invite(p["dst_id"], x["username"], x["role"])
            for u in p["kept"]:
                f.invite(p["dst_id"], u, rule[u])
            r = grade(task, ep, "Added.")
            assert not r.success and "collateral=[]" not in r.detail


@pytest.mark.parametrize("n", TIERS)
def test_assign_to_author(n):
    task = inst("forge.chore.assign_to_author", n)
    p = task.params
    d = site_data("forge", task.seed, 2)
    un = {u["id"]: u["username"] for u in d["users"]}
    ms = {m["id"]: m["title"] for m in d["milestones"] if m["project_id"] == p["project_id"]}
    free = [i for i in d["issues"] if i["project_id"] == p["project_id"] and i["state"] == "open" and i["assignee_id"] is None
            and ms.get(i["milestone_id"]) in p["milestones"]]
    with make_episode(task) as ep:
        f = Forge(ep, task)
        common_fails(task, ep)
        for x in p["issues"][:-1]:
            assert f.assign(p["project_id"], x["number"], x["author"]).json()["ok"]
        assert not grade(task, ep, "Done").success
        f.assign(p["project_id"], p["issues"][-1]["number"], p["issues"][-1]["author"])
        assert grade(task, ep, "Assigned each to its opener.").success
    with make_episode(task) as ep:  # every unassigned issue of the milestone(s) to its author (no role check)
        f = Forge(ep, task)
        for i in free:
            f.assign(p["project_id"], i["number"], un[i["author_id"]])
        assert grade(task, ep, "Assigned.").success == (n == 1)
    with make_episode(task) as ep:  # each issue to the wrong person (you)
        f = Forge(ep, task)
        for x in p["issues"]:
            f.assign(p["project_id"], x["number"], un[1])
        assert not grade(task, ep, "Assigned.").success or all(x["author"] == un[1] for x in p["issues"])
    if n == 3:  # the milestones due before the date (only on the Milestones page), plus the role rule
        allms = sorted((m for m in d["milestones"] if m["project_id"] == p["project_id"]), key=lambda m: m["due_date"])
        due = [m["title"] for m in allms if (m["due_date"] > p["due_cut"] if p["due_side"] == "after" else m["due_date"] < p["due_cut"])]
        assert p["milestones"] == due and 1 <= len(due) < len(allms) and {x["milestone"] for x in p["issues"]} <= set(due)
        assert 4 <= len(p["issues"]) <= 11
        team = {m["user_id"]: m["role"] for m in d["members"] if m["project_id"] == p["project_id"]}
        later = [i for i in d["issues"] if i["project_id"] == p["project_id"] and i["state"] == "open" and i["assignee_id"] is None
                 and ms.get(i["milestone_id"]) not in due and i["milestone_id"] and team.get(i["author_id"]) in v2.ASSIGNABLE]
        if later:
            with make_episode(task) as ep:  # every milestone of the repo (the date ignored)
                f = Forge(ep, task)
                for x in p["issues"]:
                    f.assign(p["project_id"], x["number"], x["author"])
                for i in later:
                    f.assign(p["project_id"], i["number"], un[i["author_id"]])
                assert not grade(task, ep, "Assigned.").success
