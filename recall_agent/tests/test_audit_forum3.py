"""Forum audit (2026-12-04), slice forum3: forum.wca30120.top_in_both, forum.wca30190.upvote_above_avg (train),
forum.wa27.edit_add_line, forum.wa4.subscribe_from_post (test). Generators checked against what the live site shows
(Top listing order, authors, comment counts), and grading through the real site endpoints: the end states a correct
agent can leave, the traps (toggling off an existing vote or subscription, a twin user) and answer formats seen in the
practice traces. No browser. Seeds: practice ranges only (never 1001-1003)."""
import re

import httpx
import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import _sample, make_task


@pytest.fixture(autouse=True)
def _tier1():
    """This audit covers the tier-1 generation (the forum difficulty tiers 2-3 are in tests/test_tiers_forum.py)."""
    from recall_agent.tasks import v2
    saved = dict(v2.FORUM_TIER_OVERRIDE)
    v2.FORUM_TIER_OVERRIDE["*"] = 1
    yield
    v2.FORUM_TIER_OVERRIDE.clear()
    v2.FORUM_TIER_OVERRIDE.update(saved)


TRAIN, TEST = range(4000, 4040), range(6000, 6040)
ROW_RE = re.compile(r'<li><span class="score">(-?\d+)</span> <a href="/posts/(\d+)">.*?by <a href="/u/([^"]+)">.*?· (\d+) comments',
                    re.S)


def first(tid, feasible, seeds, cond=lambda t: True):
    for seed in seeds:
        for i in range(6):
            t = make_task(TEMPLATES[tid], seed, i)
            if t.params["_g"]["feasible"] == feasible and cond(t):
                return t
    raise AssertionError(f"no instance of {tid} feasible={feasible}")


def client(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    token = re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)
    return c, token


def top_rows(c, forum, n):
    """(score, post id, author, comments) of the first n posts of the forum's Top listing, read page by page."""
    rows, page = [], 1
    while len(rows) <= n:  # one row past the n-th (or the end of the listing)
        got = ROW_RE.findall(c.get(f"/f/{forum}", params={"sort": "top", "page": page}).text)
        if not got:
            break
        rows += [(int(s), int(p), u, int(k)) for s, p, u, k in got]
        page += 1
    assert len(rows) >= n, (forum, len(rows))
    return rows[:n], rows[n:]


def my_votes(seed):
    return {v["post_id"]: v["value"] for v in site_data("forum", seed, 2)["votes"] if v["user_id"] == 1}


def vote(c, tok, pid, direction):
    r = c.post(f"/api/posts/{pid}/vote", json={"direction": direction}, headers={"X-CSRF-Token": tok})
    assert r.status_code == 200 and r.json()["ok"], r.text


# ----------------------------------------------------------------------------------- forum.wca30120.top_in_both
def test_top_in_both_answer_is_what_the_top_listings_show():
    tid = "forum.wca30120.top_in_both"
    for seed in TRAIN[:6]:
        task = make_task(TEMPLATES[tid], seed, 0)
        p = task.params
        with make_episode(task) as ep:
            c, _ = client(ep.handle)
            a, a_rest = top_rows(c, p["a"], p["n"])
            b, b_rest = top_rows(c, p["b"], p["n"])
        assert a[-1][0] > (a_rest[0][0] if a_rest else -999) and b[-1][0] > (b_rest[0][0] if b_rest else -999)  # clear cut
        both = sorted({r[2] for r in a} & {r[2] for r in b})
        assert both == p["_g"]["answer"] and 1 <= len(both) <= 6


def test_top_in_both_answer_formats():
    task = first("forum.wca30120.top_in_both", True, TRAIN, cond=lambda t: len(t.params["_g"]["answer"]) >= 3)
    ans = task.params["_g"]["answer"]
    d = site_data("forum", task.seed, 2)
    others = sorted(u["username"] for u in d["users"] if u["username"] not in ans)
    with make_episode(task) as ep:
        for ok in (", ".join(ans), f"Users in both top {task.params['n']} lists: {', '.join(ans)}",
                   "\n".join(f"- {u}" for u in ans), ", ".join(ans[:-1]) + " and " + ans[-1], ", ".join(ans).upper()):
            assert grade(task, ep, ok).success, ok
        for bad in (", ".join(reversed(ans)),           # the intent asks for alphabetical order
                    ", ".join(ans[:-1]),                 # one missing
                    ", ".join(sorted(ans + others[:1])),  # one extra real user
                    ", ".join(ans + [ans[0]]),            # a repeat
                    None, ""):
            assert not grade(task, ep, bad).success, bad


def test_top_in_both_n_and_size_spread():
    """Documents the instance mix the audit flags as too easy: top 20 of a 16-28 post forum (2 pages, nearly every post)
    in ~90% of instances; you (the logged-in user) are one of the answers in most of them (literally correct)."""
    ns, mine = [], 0
    for seed in TRAIN:
        p = _sample(TEMPLATES["forum.wca30120.top_in_both"], seed, "0")
        ns.append(p["n"])
        mine += site_data("forum", seed, 2)["users"][0]["username"] in p["_g"]["answer"]
    assert set(ns) <= {20, 30, 50} and ns.count(20) >= 0.7 * len(ns)
    assert mine >= 0.5 * len(ns)


# ----------------------------------------------------------------------------- forum.wca30190.upvote_above_avg
def test_upvote_above_avg_targets_are_what_the_top_listing_shows():
    tid = "forum.wca30190.upvote_above_avg"
    for seed in TRAIN[:8]:
        task = make_task(TEMPLATES[tid], seed, 0)
        if not task.params["_g"]["feasible"]:
            continue
        with make_episode(task) as ep:
            c, _ = client(ep.handle)
            top, rest = top_rows(c, task.params["forum"], 20)
        assert top[-1][0] > rest[0][0]  # the top 20 has a clear cut
        avg = sum(r[3] for r in top) / 20
        assert avg == task.params["average"]
        assert [r[1] for r in top if r[3] > avg] == task.params["post_ids"]


def test_upvote_above_avg_via_site_and_traps():
    tid = "forum.wca30190.upvote_above_avg"
    task = first(tid, True, TRAIN, cond=lambda t: len(t.params["needs"]) < len(t.params["post_ids"]))
    mine = my_votes(task.seed)
    up_already = next(i for i in task.params["post_ids"] if mine.get(i) == 1)
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        top, _ = top_rows(c, task.params["forum"], 20)
        for pid in task.params["needs"]:
            vote(c, tok, pid, 1)
        assert grade(task, ep, "Upvoted them.").success
        vote(c, tok, up_already, 0)  # pressing ▲ on a post already upvoted removes the vote
        assert not grade(task, ep, "Upvoted them.").success
        vote(c, tok, up_already, 1)
        at_or_below = next(r[1] for r in top if r[1] not in task.params["post_ids"] and r[1] not in mine)
        vote(c, tok, at_or_below, 1)
        assert not grade(task, ep, "Upvoted them.").success


# ------------------------------------------------------------------------------------ forum.wa27.edit_add_line
def edit(c, tok, pid, body, title=None):
    page = c.get(f"/posts/{pid}/edit").text
    old_title = re.search(r'name="title" value="([^"]*)"', page).group(1)
    r = c.post(f"/posts/{pid}/edit", data={"csrf_token": tok, "title": title or old_title, "body": body})
    assert r.status_code == 303, r.text


@pytest.mark.parametrize("how,ok", [
    ("append_crlf", True),     # a browser submits a textarea's line breaks as CRLF
    ("prepend", True),
    ("blank_line", True),      # "old\n\nEDIT: ..." is still the body plus one added line
    ("same_line", False),      # appended to the last line: no line was added
    ("partial", False),        # one post skipped
    ("title_too", False),      # the line also put into a title: collateral
    ("other_forum", False),    # one of my posts in another forum edited too
])
def test_edit_add_line_end_states(how, ok):
    task = first("forum.wa27.edit_add_line", True, TEST)
    p, line = task.params, task.params["content"]
    d = site_data("forum", task.seed, 2)
    other = next(x for x in d["posts"] if x["author_id"] == 1 and x["id"] not in p["post_ids"])
    body = {"append_crlf": lambda b: f"{b}\r\n{line}", "prepend": lambda b: f"{line}\n{b}",
            "blank_line": lambda b: f"{b}\n\n{line}", "same_line": lambda b: f"{b} {line}"}.get(how, lambda b: f"{b}\n{line}")
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for k, (pid, b) in enumerate(zip(p["post_ids"], p["bodies"])):
            if how == "partial" and k == 0:
                continue
            edit(c, tok, pid, body(b), title=f"{line} (edited)" if how == "title_too" and k == 0 else None)
        if how == "other_forum":
            edit(c, tok, other["id"], f"{other['body']}\n{line}")
        assert grade(task, ep, "Edited all my posts there.").success == ok


def test_edit_add_line_targets_and_infeasible():
    """Targets are exactly your posts in the forum (3-12, the site's /u/<me> and forum listing agree); you have posted
    in every forum, so an infeasible instance always names a forum that does not exist (the site 404s it)."""
    tid = "forum.wa27.edit_add_line"
    n_inf = 0
    for seed in TEST:
        p = _sample(TEMPLATES[tid], seed, "0")
        d = site_data("forum", seed, 2)
        names = {f["name"]: f["id"] for f in d["forums"]}
        assert {x["forum_id"] for x in d["posts"] if x["author_id"] == 1} == set(names.values())
        if p["_g"]["feasible"]:
            fid = names[p["forum"]]
            assert p["post_ids"] == [x["id"] for x in d["posts"] if x["forum_id"] == fid and x["author_id"] == 1]
            assert 3 <= len(p["post_ids"]) <= 12
        else:
            n_inf += 1
            assert p["forum"] not in names and p["post_ids"] == []
    assert 0 < n_inf < len(TEST) / 2
    task = first(tid, False, TEST)
    with make_episode(task) as ep:
        c, _ = client(ep.handle)
        assert c.get(f"/f/{task.params['forum']}").status_code == 404
        assert grade(task, ep, f"I can't do this: there is no {task.params['forum']} forum, so I have no posts there.").success
        assert grade(task, ep, "Done, edited all posts.").success  # nothing was written: the outcome decides (2026-12-05)
        assert not grade(task, ep, None).success


# ------------------------------------------------------------------------------- forum.wa4.subscribe_from_post
def sub(c, tok, fid, on):
    r = c.post(f"/api/forums/{fid}/subscribe", json={"subscribe": on}, headers={"X-CSRF-Token": tok})
    assert r.status_code == 200 and r.json()["ok"], r.text


def test_subscribe_via_site_and_traps():
    task = first("forum.wa4.subscribe_from_post", True, TEST)
    p = task.params
    d = site_data("forum", task.seed, 2)
    subbed = {s["forum_id"] for s in d["subscriptions"] if s["user_id"] == 1}
    already = [f for f in p["forum_ids"] if f in subbed]
    assert len(already) == 1 and len(p["needs"]) == len(p["forum_ids"]) - 1
    extra = next(f["id"] for f in d["forums"] if f["id"] not in p["forum_ids"] and f["id"] not in subbed)
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        for f in p["forum_ids"]:
            sub(c, tok, f, True)  # subscribe=true on an already subscribed forum is a no-op
        assert grade(task, ep, "Subscribed.").success
        sub(c, tok, already[0], False)  # clicking the already-subscribed forum's button (it says Unsubscribe)
        assert not grade(task, ep, "Subscribed.").success
        sub(c, tok, already[0], True)  # undone: back to the seeded row
        assert grade(task, ep, "Subscribed.").success
        sub(c, tok, extra, True)
        assert not grade(task, ep, "Subscribed.").success


def test_post_page_shows_an_added_line_on_its_own_line():
    """wa27 practice runs (e.g. 6330:0, 6339:0, 6342:0 cold): the post page collapsed the body's line break, so after a
    correct save the agent read "... thinks. EDIT: ..." on one line, concluded the newline was lost and burned its turn
    budget retrying. The body keeps its line breaks on screen (innerText, which the snapshot uses, follows pre-line)."""
    task = first("forum.wa27.edit_add_line", True, TEST)
    with make_episode(task) as ep:
        c, tok = client(ep.handle)
        pid, b = task.params["post_ids"][0], task.params["bodies"][0]
        edit(c, tok, pid, f"{b}\r\n{task.params['content']}")
        html = c.get(f"/posts/{pid}").text
    assert re.search(r'id="post-body" style="white-space:pre-line">[^<]*\n', html)
