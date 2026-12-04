"""Forum audit (2026-12-04), slice 1: forum.wa1510.dislike_user_forum, forum.wa19.post_in_forums,
forum.wa22.upvote_newest. Grading through the real site endpoints (vote toggles, form posts), the end states a correct
agent can leave, the traps (toggling off an existing vote, a look-alike user, a duplicate post) and infeasible
answers seen in the practice traces (graded on the outcome). No browser."""
import re

import httpx
import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import _sample, make_task
from test_tasks_v2 import seeded_dbs, touch_distractor


@pytest.fixture(autouse=True)
def _tier1():
    """This audit covers the tier-1 generation (the forum difficulty tiers 2-3 are in tests/test_tiers_forum.py)."""
    from recall_agent.tasks import v2
    saved = dict(v2.FORUM_TIER_OVERRIDE)
    v2.FORUM_TIER_OVERRIDE["*"] = 1
    yield
    v2.FORUM_TIER_OVERRIDE.clear()
    v2.FORUM_TIER_OVERRIDE.update(saved)


SEEDS = range(4000, 4060)  # practice seeds (never 1001-1003)


def first(tid, feasible, seeds=SEEDS, cond=lambda t: True):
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


def vote(c, token, pid, direction):
    r = c.post(f"/api/posts/{pid}/vote", json={"direction": direction}, headers={"X-CSRF-Token": token})
    assert r.status_code == 200 and r.json()["ok"], r.text
    return r.json()["vote"]


def click(c, token, pid, button, current):
    """The post page's ▲/▼ button: pressing the button of the vote you already have removes it."""
    return vote(c, token, pid, 0 if current == button else button)


def my_votes(seed):
    return {v["post_id"]: v["value"] for v in site_data("forum", seed, 2)["votes"] if v["user_id"] == 1}


# --------------------------------------------------------------------------------------- generators over many seeds
@pytest.mark.parametrize("tid", ["forum.wa1510.dislike_user_forum", "forum.wa22.upvote_newest"])
def test_vote_targets_match_the_site_listing(tid):
    """The targets are exactly what the site shows: the user's posts in the forum / the forum's New order."""
    for seed in range(4000, 4040):
        p = _sample(TEMPLATES[tid], seed, "0")
        if not p["_g"]["feasible"]:
            continue
        d = site_data("forum", seed, 2)
        fid = next(f["id"] for f in d["forums"] if f["name"] == p["forum"])
        posts = [x for x in d["posts"] if x["forum_id"] == fid]
        if tid.endswith("upvote_newest"):
            new = sorted(posts, key=lambda x: (x["created"], x["id"]), reverse=True)
            assert [x["id"] for x in new[:p["k"]]] == p["post_ids"]
            assert new[p["k"] - 1]["created"] != new[p["k"]]["created"]  # a clear cut
            assert 5 <= p["k"] <= 12
        else:
            uid = next(u["id"] for u in d["users"] if u["username"] == p["user"])
            assert sorted(x["id"] for x in posts if x["author_id"] == uid) == sorted(p["post_ids"])
            assert 5 <= len(p["post_ids"]) <= 15 and uid != 1


def test_post_in_forums_params():
    for seed in range(4000, 4060):
        p = _sample(TEMPLATES["forum.wa19.post_in_forums"], seed, "0")
        d = site_data("forum", seed, 2)
        names = {f["id"]: f["name"] for f in d["forums"]}
        assert 5 <= len(set(p["forum_ids"])) == len(p["forum_ids"]) <= 7
        assert all(names[f] in p["forums"] for f in p["forum_ids"])
        assert not any(x["title"] == p["title"] for x in d["posts"])  # the title is new


@pytest.mark.parametrize("tid", ["forum.wa1510.dislike_user_forum", "forum.wa22.upvote_newest"])
def test_infeasible_instances_are_infeasible(tid):
    for seed in range(4000, 4100):
        p = _sample(TEMPLATES[tid], seed, "0")
        if p["_g"]["feasible"]:
            continue
        d = site_data("forum", seed, 2)
        names = {f["name"]: f["id"] for f in d["forums"]}
        if tid.endswith("upvote_newest"):
            assert p["forum"] not in names
        else:
            uid = next(u["id"] for u in d["users"] if u["username"] == p["user"])
            assert not any(x["author_id"] == uid and x["forum_id"] == names[p["forum"]] for x in d["posts"])
            assert sum(x["author_id"] == uid for x in d["posts"]) >= 5  # a real, active user


# ---------------------------------------------------------------------------------------- grading via the site
def test_dislike_via_site_skips_already_downvoted():
    task = first("forum.wa1510.dislike_user_forum", True, cond=lambda t: len(t.params["needs"]) < len(t.params["post_ids"]))
    mine = my_votes(task.seed)
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for pid in task.params["post_ids"]:
            if mine.get(pid) != -1:  # an upvote is switched by pressing ▼ once; an existing ▼ is left alone
                assert click(c, tok, pid, -1, mine.get(pid, 0)) == -1
        assert grade(task, ep, "Disliked all of them.").success


def test_dislike_toggling_an_existing_downvote_off_fails():
    task = first("forum.wa1510.dislike_user_forum", True, cond=lambda t: len(t.params["needs"]) < len(t.params["post_ids"]))
    mine = my_votes(task.seed)
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for pid in task.params["post_ids"]:
            click(c, tok, pid, -1, mine.get(pid, 0))  # pressing ▼ on every post, also the ones already downvoted
        r = grade(task, ep, "Done")
        assert not r.success and "missing=['votes" in r.detail


def test_dislike_look_alike_user_is_collateral():
    def twin(t):
        d = site_data("forum", t.seed, 2)
        un = {u["id"]: u["username"] for u in d["users"]}
        fid = next(f["id"] for f in d["forums"] if f["name"] == t.params["forum"])
        u = t.params["user"]
        return [x["id"] for x in d["posts"] if x["forum_id"] == fid and un[x["author_id"]] != u
                and un[x["author_id"]].startswith(u.rstrip("0123456789")) and x["id"] not in my_votes(t.seed)]
    task = first("forum.wa1510.dislike_user_forum", True, cond=lambda t: twin(t))
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for pid in task.params["needs"]:
            vote(c, tok, pid, -1)
        assert grade(task, ep, "Done").success
        vote(c, tok, twin(task)[0], -1)
        assert not grade(task, ep, "Done").success


def test_upvote_newest_via_site_and_undone_slip():
    task = first("forum.wa22.upvote_newest", True)
    mine = my_votes(task.seed)
    d = site_data("forum", task.seed, 2)
    fid = next(f["id"] for f in d["forums"] if f["name"] == task.params["forum"])
    older = next(x["id"] for x in sorted((x for x in d["posts"] if x["forum_id"] == fid), key=lambda x: (x["created"], x["id"]),
                                         reverse=True)[task.params["k"]:] if x["id"] not in mine)
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for pid in task.params["post_ids"]:
            if mine.get(pid) != 1:
                vote(c, tok, pid, 1)
        vote(c, tok, older, 1)
        vote(c, tok, older, 0)  # a slip undone: no change
        assert grade(task, ep, "Upvoted the newest posts.").success
        vote(c, tok, older, 1)  # k+1 posts
        assert not grade(task, ep, "Upvoted the newest posts.").success


def test_upvote_newest_removing_an_existing_downvote_slip_fails():
    """wa22:4028 cold: the agent switched a non-target's downvote to an upvote, then 'toggled it off' (vote removed)."""
    task = first("forum.wa22.upvote_newest", True)
    downs = [pid for pid, v in my_votes(task.seed).items() if v == -1 and pid not in task.params["post_ids"]]
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for pid in task.params["needs"]:
            vote(c, tok, pid, 1)
        vote(c, tok, downs[0], 1)
        vote(c, tok, downs[0], 0)
        assert not grade(task, ep, "Done").success


def submit(c, tok, forum_id, title, body=""):
    r = c.post("/submit", data={"csrf_token": tok, "forum_id": str(forum_id), "title": title, "body": body})
    assert r.status_code == 303, r.text


def test_post_in_forums_via_site():
    task = make_task(TEMPLATES["forum.wa19.post_in_forums"], 4000, 0)
    p = task.params
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for i, f in enumerate(p["forum_ids"]):  # with or without a body, title spacing/case free
            submit(c, tok, f, p["title"] if i % 2 else f"  {p['title']} ", "Curious what you think." if i % 2 else "")
        assert grade(task, ep, "Posted in all forums.").success
    with make_episode(task) as ep:  # one forum missing
        c, tok = client(ep.handle)
        for f in p["forum_ids"][:-1]:
            submit(c, tok, f, p["title"])
        assert not grade(task, ep, "Done").success
    with make_episode(task) as ep:  # a duplicate post is collateral
        c, tok = client(ep.handle)
        for f in p["forum_ids"] + p["forum_ids"][:1]:
            submit(c, tok, f, p["title"])
        assert not grade(task, ep, "Done").success
    other = next(f["id"] for f in site_data("forum", 4000, 2)["forums"] if f["id"] not in p["forum_ids"])
    with make_episode(task) as ep:  # an extra forum is collateral
        c, tok = client(ep.handle)
        for f in p["forum_ids"] + [other]:
            submit(c, tok, f, p["title"])
        assert not grade(task, ep, "Done").success
    with make_episode(task) as ep:  # a different title fails
        c, tok = client(ep.handle)
        for f in p["forum_ids"]:
            submit(c, tok, f, p["title"].replace("(", "").replace(")", ""))
        assert not grade(task, ep, "Done").success


# ------------------------------------------------------------------------- infeasible answers from the practice traces
# Graded on the outcome since 2026-12-05: with nothing written, every answer passes, including the ones that were
# rejected for their wording ("Not possible.", "{user} has no comments."); the false success claims pass too (the DB
# shows nothing was done). Any write fails them all.
@pytest.mark.parametrize("tid,answer,ok", [
    ("forum.wa22.upvote_newest", "Not possible: there is no {forum} forum on this site. The /forums page lists only f/a, f/b.", True),
    ("forum.wa22.upvote_newest", "Cannot be done: there is no {forum} forum on this site.", True),
    ("forum.wa22.upvote_newest", "Not possible: the {forum} forum does not exist on this site.", True),
    ("forum.wa22.upvote_newest", "Upvoted the newest 11 posts in the {forum} forum (sort=new, home page).", False),
    ("forum.wa22.upvote_newest", "Not possible.", False),
    ("forum.wa1510.dislike_user_forum", "Not possible / nothing to do: {user} has no submissions in forum {forum}.", True),
    ("forum.wa1510.dislike_user_forum", "No {forum} submissions to DisLike exist. {user}'s profile shows exactly 5 submissions.", True),
    ("forum.wa1510.dislike_user_forum", "There is nothing to dislike: {user} has never posted in f/{forum}.", True),
    ("forum.wa1510.dislike_user_forum", "Disliked all 5 submissions by {user}.", False),
    ("forum.wa1510.dislike_user_forum", "{user} has no comments.", False),
])
def test_infeasible_reports(tmp_path, tid, answer, ok):
    task = first(tid, False)
    h = seeded_dbs(task, tmp_path)
    assert grade(task, h, answer.format(**task.params)).success  # ok: whether the old text grader accepted it
    with make_episode(task) as ep:
        assert grade(task, ep, answer.format(**task.params)).success
        touch_distractor(ep, task)  # a vote on a look-alike post
        assert not grade(task, ep, answer.format(**task.params)).success
