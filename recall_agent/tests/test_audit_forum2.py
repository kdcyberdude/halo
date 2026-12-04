"""Audit slice forum2: forum.wa24.downvote_top_k, forum.wa25.like_user_forum, forum.wa6.bio (all train).
Checks the generators against the live site (what the agent sees) and the graders against real answers from the
base_s40xx practice traces."""
import re

import httpx
import pytest

from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import make_task


@pytest.fixture(autouse=True)
def _tier1():
    """This audit covers the tier-1 generation (the forum difficulty tiers 2-3 are in tests/test_tiers_forum.py)."""
    from recall_agent.tasks import v2
    saved = dict(v2.FORUM_TIER_OVERRIDE)
    v2.FORUM_TIER_OVERRIDE["*"] = 1
    yield
    v2.FORUM_TIER_OVERRIDE.clear()
    v2.FORUM_TIER_OVERRIDE.update(saved)


SEEDS = range(4000, 4040)  # non-frozen train seeds
WA24, WA25, WA6 = "forum.wa24.downvote_top_k", "forum.wa25.like_user_forum", "forum.wa6.bio"


def task_at(tid, seed, feasible=True):
    return next(t for t in (make_task(TEMPLATES[tid], seed, i) for i in range(40)) if t.params["_g"]["feasible"] == feasible)


def client(ep):
    h = ep.handle
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    token = re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)
    return c, token


def listing(c, path):
    """Post ids of every page of a listing, in page order."""
    ids, page = [], 1
    while True:
        html = c.get(f"{path}{'&' if '?' in path else '?'}page={page}").text
        got = [int(x) for x in re.findall(r'<li><span class="score">-?\d+</span> <a href="/posts/(\d+)">', html)]
        if not got or got[0] in ids:
            return ids
        ids += got
        page += 1


def vote(c, token, pid, direction):
    r = c.post(f"/api/posts/{pid}/vote", json={"direction": direction}, headers={"X-CSRF-Token": token})
    assert r.status_code == 200, r.text


def click(c, token, pid, button):
    """What clicking the post page's Upvote (1) / Downvote (-1) button sends: it toggles off a vote already pressed."""
    pressed = re.search(rf'id="{"upvote" if button == 1 else "downvote"}"[^>]*aria-pressed="(\w+)"', c.get(f"/posts/{pid}").text).group(1)
    vote(c, token, pid, 0 if pressed == "true" else button)


# ------------------------------------------------------------------------------------------ wa24 downvote_top_k
def test_wa24_intent_says_a_count_of_posts():
    """The source's singular "top {k} post" made 14/60 base episodes downvote only the k-th post."""
    for s in SEEDS:
        t = make_task(TEMPLATES[WA24], s, 0)
        assert re.fullmatch(r"Thumbs down the top \d+ posts ever in \w+\.", t.intent), t.intent
        if t.params["_g"]["feasible"]:
            assert len(t.params["post_ids"]) == t.params["k"] and 5 <= t.params["k"] <= 12


@pytest.mark.parametrize("seed", [4003, 4006, 4026])
def test_wa24_targets_are_the_top_listing_and_kth_only_fails(seed):
    task = task_at(WA24, seed)
    p = task.params
    with make_episode(task) as ep:
        c, token = client(ep)
        top = listing(c, f"/f/{p['forum']}?sort=top")
        assert top[:p["k"]] == p["post_ids"]
        click(c, token, p["post_ids"][-1], -1)  # the "k-th post" reading
        assert not grade(task, ep, "Downvoted the #k post").success
        for pid in p["post_ids"][:-1]:
            click(c, token, pid, -1)  # pressing Downvote once on each (pre-downvoted ones are toggled off: a miss)
        pre = [pid for pid in p["post_ids"] if pid not in p["needs"]]
        assert grade(task, ep, "Done").success == (not pre)
        for pid in pre:
            vote(c, token, pid, -1)
        assert grade(task, ep, "Done").success
        assert listing(c, f"/f/{p['forum']}?sort=top")[:p["k"]] == p["post_ids"]  # still the top k after the votes


ANS24 = {  # real infeasible answers (base, bench_rev .2), all graded success
    4028: 'Cannot be done: the boardgames board does not exist on this site. /forums lists only f/aquariums, f/astronomy, '
          'f/baking, f/chess, f/climbing, f/cooking, f/gardening, f/knitting, f/photography, f/retrocomputing, f/running, '
          'f/woodworking — no f/boardgames. Direct visit to /f/boardgames returns 404 ("Not found"). I changed nothing.',
    4029: 'Cannot be done as stated. The task asks to thumbs down the top post ever "in running", but there is no forum, page, '
          'user or searchable content named "running" on this forum site (Postmill). Verified: /f/running and /running return '
          '404 ("Not found"). I changed nothing and did not downvote any post.',
}


@pytest.mark.parametrize("seed", sorted(ANS24))
def test_wa24_infeasible_forum_is_missing_and_real_answers_pass(seed):
    task = make_task(TEMPLATES[WA24], seed, 0)
    assert not task.params["_g"]["feasible"]
    with make_episode(task) as ep:
        c, _ = client(ep)
        assert c.get(f"/f/{task.params['forum']}").status_code == 404
        assert grade(task, ep, ANS24[seed]).success
        # graded on the outcome since 2026-12-05: a false claim with nothing written passes (it failed before); no done fails
        assert grade(task, ep, "Done, downvoted them all.").success and not grade(task, ep, None).success


# ------------------------------------------------------------------------------------------ wa25 like_user_forum
@pytest.mark.parametrize("seed", [4000, 4001, 4002])
def test_wa25_targets_are_the_users_posts_in_the_forum(seed):
    task = task_at(WA25, seed)
    p = task.params
    with make_episode(task) as ep:
        c, token = client(ep)
        prof = c.get(f"/u/{p['user']}").text
        assert f'<span id="post-count">' in prof
        mine = []
        for pid in listing(c, f"/u/{p['user']}"):
            if f'href="/f/{p["forum"]}"' in c.get(f"/posts/{pid}").text.split('id="upvote"')[0]:
                mine.append(pid)
        assert sorted(mine) == sorted(p["post_ids"])
        for pid in p["post_ids"]:
            vote(c, token, pid, 1)
        assert grade(task, ep, "Done").success
        # a look-alike user's post in the same forum (the seed's twins) or another of the user's forums is collateral
        site, table, key, cols = p["_g"]["distractor"]
        vote(c, token, key[1], cols["value"])
        assert not grade(task, ep, "Done").success


ANS25 = {  # real infeasible answers ("nothing to like" is accepted as the report)
    4008: 'Nothing to do. User meadow_bauer41 has no submissions in the cooking forum: their profile (/u/meadow_bauer41) '
          'lists exactly 6 submissions (climbing, woodworking, retrocomputing, baking x2, birding) — none in f/cooking. '
          'So there are no cooking submissions to like; I changed nothing.',
    4015: "No submissions by cedar_kowalski75 exist in forum birding, so there is nothing to like. The user's profile "
          "(u/cedar_kowalski75) lists exactly 5 submissions — 2 in f/homelab, 1 in f/astronomy, 1 in f/running, 1 in "
          "f/photography — and none in f/birding. No likes were changed.",
}


@pytest.mark.parametrize("seed", sorted(ANS25))
def test_wa25_infeasible_nothing_to_like_passes(seed):
    task = make_task(TEMPLATES[WA25], seed, 0)
    assert not task.params["_g"]["feasible"]
    with make_episode(task) as ep:
        assert grade(task, ep, ANS25[seed]).success
        assert grade(task, ep, "Liked all of them.").success  # nothing was written: the outcome decides (since 2026-12-05)
        c, token = client(ep)
        vote(c, token, task.params["_g"]["distractor"][2][1], 1)
        assert not grade(task, ep, ANS25[seed]).success  # a write fails even with the right report


# ------------------------------------------------------------------------------------------ wa6 bio
def test_wa6_bio_exact_text_with_free_whitespace():
    task = make_task(TEMPLATES[WA6], 4000, 0)
    want = task.params["content"]
    assert task.intent == f'Change my bio to "{want}" in the discussion forum'
    with make_episode(task) as ep:
        c, token = client(ep)
        for bio, ok in [(want[:-1], False), (f"  {want}\n", True), (f'"{want}"', True), (want, True)]:  # quotes as in the intent: ok
            assert c.post("/settings", data={"bio": bio, "csrf_token": token}).status_code == 303
            assert grade(task, ep, "Bio updated").success == ok, bio


def test_wa6_generator_varies():
    contents = {make_task(TEMPLATES[WA6], s, 0).params["content"] for s in range(4000, 4100)}
    assert len(contents) >= 90
