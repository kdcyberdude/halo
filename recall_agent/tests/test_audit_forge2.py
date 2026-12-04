"""Forge audit (2026-12-04), slice 2: forge.wa351.add_members, forge.chore.assign_to_author, forge.wa354.star_top,
forge.wa999.assign_issues. Targets match what the site lists, grading through the real site endpoints (member form,
assign and star APIs), the traps (lower-case role, look-alike user, toggling off an existing star, a non-member
assignee) and infeasible reports seen in the practice traces. No browser."""
import re

import httpx
import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import FORGE_TIER_OVERRIDE

TRAIN, TEST = range(4000, 4060), range(6000, 6060)  # practice seeds (never 1001-1003)


@pytest.fixture(autouse=True)
def _tier1():
    """These audits pin the tier-1 generation (the original one); tiers 2-3 are covered in test_tiers_forge.py."""
    FORGE_TIER_OVERRIDE["*"] = 1
    yield
    FORGE_TIER_OVERRIDE.pop("*", None)


def first(tid, feasible, seeds, cond=lambda t: True):
    for seed in seeds:
        for i in range(10):
            t = make_task(TEMPLATES[tid], seed, i)
            if t.params["_g"]["feasible"] == feasible and cond(t):
                return t
    raise AssertionError(f"no instance of {tid} feasible={feasible}")


def client(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    token = re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)
    return c, token


def invite(c, tok, pid, username, role):
    r = c.post(f"/projects/{pid}/members", data={"csrf_token": tok, "username": username, "access_level": role})
    assert r.status_code == 303, r.text


def assign(c, tok, pid, num, username):
    return c.post(f"/api/projects/{pid}/issues/{num}/assignee", json={"assignee_username": username},
                  headers={"X-CSRF-Token": tok})


def star(c, tok, pid, want=True):
    r = c.post(f"/api/projects/{pid}/star", json={"star": want}, headers={"X-CSRF-Token": tok})
    assert r.status_code == 200 and r.json()["ok"], r.text


def listed(c, url):
    """Every issue number a filtered issue list shows, over all its pages."""
    out, page = [], 1
    while True:
        html = c.get(url + f"&page={page}").text
        nums = [int(n) for n in re.findall(r'<a href="/projects/\d+/issues/(\d+)">', html)]
        if not nums or nums[0] in out or page > 20:  # past the last page the site shows the last page again
            return out
        out += nums
        page += 1


# ------------------------------------------------------------------------------------------------- generators
def test_generators_valid_over_many_seeds():
    for tid, seeds in (("forge.wa351.add_members", TRAIN), ("forge.chore.assign_to_author", TEST),
                       ("forge.wa354.star_top", TEST), ("forge.wa999.assign_issues", TEST)):
        for seed in seeds:
            p = make_task(TEMPLATES[tid], seed, 0).params
            d = site_data("forge", seed, 2)
            un = {u["id"]: u["username"] for u in d["users"]}
            g = p["_g"]
            if tid.endswith("add_members"):
                mem = {m["user_id"] for m in d["members"] if m["project_id"] == p["project_id"]}
                assert 5 <= len(p["usernames"]) <= 8 and not {u for u, n in un.items() if n in p["usernames"]} & mem
                assert p["role_value"].lower() == p["role"]
            elif tid.endswith("star_top"):
                ps = sorted(d["projects"], key=lambda x: -x["stars"])
                assert p["project_ids"] == [x["id"] for x in ps[:p["k"]]] and ps[p["k"] - 1]["stars"] - ps[p["k"]]["stars"] >= 2
                assert p["needs"]  # never a no-op
            elif not g["feasible"]:
                continue
            elif tid.endswith("assign_issues"):
                assert 5 <= len(p["numbers"]) <= 15 and p["needs"]
            else:
                assert 4 <= len(p["issues"]) <= 10


# ------------------------------------------------------------------------------------------- wa351 add_members
def test_add_members_via_member_form():
    task = first("forge.wa351.add_members", True, TRAIN, lambda t: t.params["role_value"] != "Guest")
    p = task.params
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        invite(c, tok, p["project_id"], p["usernames"][0], p["role"])  # lower-case role: the site rejects it, no change
        invite(c, tok, p["project_id"], p["usernames"][0], "Guest")      # wrong role first, fixed below
        for i, u in enumerate(p["usernames"]):
            invite(c, tok, p["project_id"], "@" + u if i % 2 else u, p["role_value"])
        assert grade(task, ep, "Added them all.").success
        _, _, (pid, dis), _ = p["_g"]["distractor"]
        invite(c, tok, pid, un := next(u["username"] for u in site_data("forge", task.seed, 2)["users"] if u["id"] == dis),
               p["role_value"])
        r = grade(task, ep, "Added them all.")
        assert not r.success and "collateral" in r.detail, un


def test_add_members_wrong_role_fails():
    task = first("forge.wa351.add_members", True, TRAIN, lambda t: t.params["role_value"] != "Developer")
    p = task.params
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for u in p["usernames"]:
            invite(c, tok, p["project_id"], u, "Developer")
        assert not grade(task, ep, "Done").success


# ------------------------------------------------------------------------------------------------ wa354 star_top
def test_star_top_targets_are_the_most_stars_listing():
    task = first("forge.wa354.star_top", True, TEST, lambda t: t.params["k"] > 8)  # spills onto page 2
    with make_episode(task) as ep:
        c, _ = client(ep.handle)
        ids = [int(x) for pg in (1, 2) for x in re.findall(r'<a href="/projects/(\d+)">', c.get(f"/?sort=stars&page={pg}").text)]
        assert ids[:task.params["k"]] == task.params["project_ids"]


def test_star_top_via_site_and_unstar_trap():
    task = first("forge.wa354.star_top", True, TEST, lambda t: len(t.params["needs"]) < t.params["k"])
    p = task.params
    already = [i for i in p["project_ids"] if i not in p["needs"]]
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for i in p["needs"]:
            star(c, tok, i)
        star(c, tok, already[0], False)  # pressing the "Unstar" button of an already starred repo, then fixing it
        star(c, tok, already[0], True)
        assert grade(task, ep, "Starred the top repos.").success
        star(c, tok, already[0], False)  # pressing it on every top repo leaves the already starred one unstarred
        r = grade(task, ep, "Starred the top repos.")
        assert not r.success and "missing=['stars" in r.detail
    with make_episode(task) as ep:  # one repo too many
        c, tok = client(ep.handle)
        for i in p["needs"]:
            star(c, tok, i)
        star(c, tok, p["_g"]["distractor"][2][1])
        assert not grade(task, ep, "Done").success


# ------------------------------------------------------------------------------------------- wa999 assign_issues
def test_assign_issues_targets_are_the_label_filtered_open_list():
    for seed in range(6000, 6008):
        task = make_task(TEMPLATES["forge.wa999.assign_issues"], seed, 0)
        p = task.params
        with make_episode(task) as ep:
            c, _ = client(ep.handle)
            assert listed(c, f"/projects/{p['project_id']}/issues?state=open&label={p['label']}") == p["numbers"]


def test_assign_issues_via_site():
    task = first("forge.wa999.assign_issues", True, TEST)
    p = task.params
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for n in p["numbers"][:-1]:
            assert assign(c, tok, p["project_id"], n, p["account"]).json()["ok"]
        assert not grade(task, ep, "Done").success
        assign(c, tok, p["project_id"], p["numbers"][-1], p["account"])
        assert grade(task, ep, "Assigned all.").success


def test_assign_issues_infeasible_non_member():
    """wa999:6000:0 cold passed with this kind of report; the site refuses the assignment, so no write is possible."""
    task = first("forge.wa999.assign_issues", False, TEST)
    p = task.params
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        r = assign(c, tok, p["project_id"], p["numbers"][0], p["account"])
        assert r.status_code == 400 and "not a member" in r.text
        good = (f"Not possible as stated - no assignments were made. {p['account']} is not a member of the {p['repo']} "
                f"repo, so the issues cannot be assigned to them.")
        assert grade(task, ep, good).success
        # graded on the outcome since 2026-12-05: nothing was written, so any wording passes (these were rejected)
        for a in ("Not possible: there is no such item.", "This task is not possible.",
                  f"Could not assign issues to {p['account']}.", f"Assigned all {len(p['numbers'])} issues to {p['account']}."):
            assert grade(task, ep, a).success, a
        member = next(u["username"] for u in site_data("forge", task.seed, 2)["users"]
                      if u["id"] in {m["user_id"] for m in site_data("forge", task.seed, 2)["members"] if m["project_id"] == p["project_id"]})
        assert assign(c, tok, p["project_id"], p["numbers"][0], member).json()["ok"]  # assigning to someone else is a write
        assert not grade(task, ep, good).success


# -------------------------------------------------------------------------------------- chore.assign_to_author
def test_assign_to_author_targets_and_authors_match_the_site():
    for seed in range(6000, 6008):
        task = make_task(TEMPLATES["forge.chore.assign_to_author"], seed, 0)
        p = task.params
        with make_episode(task) as ep:
            c, _ = client(ep.handle)
            base = f"/projects/{p['project_id']}/issues"
            if not p["_g"]["feasible"]:  # the milestone is not one of this repo's
                assert f">{p['milestone']}<" not in c.get(base).text
                continue
            nums = listed(c, f"{base}?state=open&assignee=none&milestone={p['milestone']}")
            assert nums == [x["number"] for x in p["issues"]]
            for x in p["issues"]:
                assert f'id="author">{x["author"]}</a>' in c.get(f"{base}/{x['number']}").text


def test_assign_to_author_via_site():
    task = first("forge.chore.assign_to_author", True, TEST)
    p = task.params
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for x in p["issues"]:  # every author is assignable (a member of the repo)
            assert assign(c, tok, p["project_id"], x["number"], x["author"]).json()["ok"]
        assert grade(task, ep, "Assigned each issue to its opener.").success
        _, _, iid, cols = p["_g"]["distractor"]
        num = next(i["number"] for i in site_data("forge", task.seed, 2)["issues"] if i["id"] == iid)
        author = next(u["username"] for u in site_data("forge", task.seed, 2)["users"] if u["id"] == cols["assignee_id"])
        assign(c, tok, p["project_id"], num, author)
        assert not grade(task, ep, "Done").success


@pytest.mark.parametrize("seed", [6000, 6003, 6010])
def test_assign_to_author_infeasible_report(seed):
    task = first("forge.chore.assign_to_author", False, range(seed, seed + 30))
    p = task.params
    with make_episode(task) as ep:
        assert grade(task, ep, f"Not possible: the {p['repo']} repo has no milestone called \"{p['milestone']}\", "
                               "so there is nothing to assign.").success
        assert grade(task, ep, "No issues matched, nothing to do.").success  # any wording (was rejected: no milestone named)
        assert not grade(task, ep, None).success  # never called done
