"""Audit regressions for the forge slice-1 templates (ops/audit/tasks/forge.md): staff_by_workload, wa293, wa298, wa328,
wa330. Generator invariants over non-frozen seeds and the wa298 set grader on answers recorded in base practice runs."""
from collections import Counter

import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import v2
from recall_agent.tasks.v2 import FORGE_TIER_OVERRIDE
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.templates import TEMPLATES

SEEDS = range(4000, 4040)  # train seeds (never 1001-1003)


@pytest.fixture(autouse=True)
def _tier1():
    """These audits pin the tier-1 generation (the original one); tiers 2-3 are covered in test_tiers_forge.py."""
    FORGE_TIER_OVERRIDE["*"] = 1
    yield
    FORGE_TIER_OVERRIDE.pop("*", None)


def _task(tid, seed, i=0):
    return make_task(TEMPLATES[tid], seed, i)


def test_staff_by_workload_instances_are_well_formed():
    for seed in SEEDS:
        p = _task("forge.chore.staff_by_workload", seed).params
        d = site_data("forge", seed, 2)
        load = Counter(i["assignee_id"] for i in d["issues"]
                       if i["project_id"] == p["src_id"] and i["state"] == "open" and i["assignee_id"])
        assert {x["user_id"]: x["open"] for x in p["people"]} == dict(load)
        assert 1 not in load  # you are never one of the people to add
        assert all(x["role"] == (p["hi"] if x["open"] >= p["k"] else p["lo"]) for x in p["people"])
        assert 6 <= len(p["people"]) <= 11
        assert any(x["role"] == p["hi"] for x in p["people"]) and any(x["role"] == p["lo"] for x in p["people"])
        dst_team = {m["user_id"] for m in d["members"] if m["project_id"] == p["dst_id"]}
        assert not dst_team & set(load)  # nobody to add is already a member of the destination repo
        src_team = {m["user_id"] for m in d["members"] if m["project_id"] == p["src_id"]}
        assert set(load) <= src_team  # every assignee shows in the issue list's assignee filter


@pytest.mark.parametrize("tid", ["forge.wa293.invite_collaborators", "forge.wa351.add_members"])
def test_invitees_are_existing_non_members(tid):
    for seed in SEEDS:
        p = _task(tid, seed).params
        d = site_data("forge", seed, 2)
        users = {u["username"]: u["id"] for u in d["users"]}
        team = {m["user_id"] for m in d["members"] if m["project_id"] == p["project_id"]}
        assert len(set(p["usernames"])) == len(p["usernames"]) and 5 <= len(p["usernames"]) <= 8
        assert all(u in users and users[u] not in team and users[u] != 1 for u in p["usernames"])


def test_open_issue_repos_exist_and_title_is_new():
    for seed in SEEDS:
        p = _task("forge.wa328.open_issue", seed).params
        d = site_data("forge", seed, 2)
        names = {x["name"] for x in d["projects"]}
        assert set(p["repo_names"]) <= names and len(set(p["repo_names"])) == len(p["repo_names"])
        assert not any(i["title"] == p["title"] for i in d["issues"])  # nothing to find or dedupe against


def test_follow_list_has_lookalikes_and_one_already_followed():
    for seed in SEEDS:
        p = _task("forge.wa330.follow", seed).params
        d = site_data("forge", seed, 2)
        users = {u["username"]: u["id"] for u in d["users"]}
        followed = {f["followee_id"] for f in d["follows"] if f["follower_id"] == 1}
        ids = [users[u] for u in p["usernames"]]
        assert 1 not in ids and len(set(ids)) == len(ids)
        assert sum(i in followed for i in ids) == 1 and len(p["needs"]) == len(ids) - 1
        dis = p["_g"]["distractor"][2][1]
        assert dis not in ids and dis not in followed


def test_members_of_my_repo_answer_is_the_listed_members():
    for seed in SEEDS:
        p = _task("forge.wa298.members_of_my_repo", seed).params
        d = site_data("forge", seed, 2)
        un = {u["id"]: u["username"] for u in d["users"]}
        proj = next(x for x in d["projects"] if x["id"] == p["project_id"])
        assert proj["owner_id"] == 1 and p["me"] == un[1]
        want = sorted(un[m["user_id"]] for m in d["members"] if m["project_id"] == proj["id"] and m["user_id"] != 1)
        assert p["_g"]["answer"] == want and 3 <= len(want) <= 6


def _g298(seed):
    task = _task("forge.wa298.members_of_my_repo", seed)
    return task.params, {u["username"] for u in site_data("forge", seed, 2)["users"]}


def test_members_of_my_repo_grader_accepts_plain_lists_and_rejects_wrong_ones():
    p, users = _g298(4001)
    g, want, me = p["_g"], p["_g"]["answer"], p["me"]
    ok = ", ".join(want)
    for good in (ok, "\n".join(f"- @{u}" for u in want), f"The other members of {p['repo']} (excluding the owner {me}) are: {ok}.",
                 ", ".join(f"{u} (Developer)" for u in want), f"{ok} ({me} is the owner)"):
        assert v2.set_answer_ok(g, good, users), good
    lookalike = next(u for u in sorted(users) if u != want[0] and u.startswith(want[0].split(".")[0] + ".")
                     and u not in want and u != me)
    for bad in (f"{ok}, {me}", ", ".join(want[:-1]), f"{ok}, {lookalike}", f"{ok}, {want[0]}"):
        assert not v2.set_answer_ok(g, bad, users), bad


# Correct answers recorded in base_s4000-4029 (bench_rev 2026-12-04.2, graded success there) that the current set
# grader rejects: the owner (you) is named as the repo's owner ("X's repo", "X/repo", "owned by X"), not listed.
# Pending the shared _list_shape_ok change proposed in ops/audit/tasks/forge.md; strict, so drop the marker once applied.
RECORDED_OWNER_MENTIONS = [
    (4001, "The other users listed as members of {me}'s repo {repo} (excluding {me}, the owner) are: {list}."),
    (4005, "The other users listed as members of {me}'s repo {repo} (excluding the owner) are: {list}."),
    (4016, "The other members of {me}'s repo {repo} (excluding me, the owner) are: {list}."),
    (4021, "The other members of {me}'s repo {repo} are: {list}."),
    (4009, "The other members of the repo owned by {me} are: {list}."),
    (4009, "The other members of {me}/{repo} are: {list}."),
]


@pytest.mark.parametrize("seed,fmt", RECORDED_OWNER_MENTIONS)
def test_members_of_my_repo_owner_mention_is_not_a_listing(seed, fmt):
    p, users = _g298(seed)
    want = p["_g"]["answer"]
    answer = fmt.format(me=p["me"], repo=p["repo"], list=", ".join(want[:-1]) + " and " + want[-1])
    assert v2.set_answer_ok(p["_g"], answer, users), answer
