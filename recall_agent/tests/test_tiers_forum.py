"""Difficulty tiers of the 10 forum templates (ops/audit/tasks/tiers-forum.md). Tier 1 is the audited generation,
unchanged; tiers 2 and 3 add date filters read on post pages, filters that skip look-alike posts, targets that follow
from another user's (or your own) activity and pre-existing state. For sample instances of every tier:
  - the targets are what the live site shows, read from its pages independently of the generator;
  - the oracle's end state passes (browser test at the end) and other valid routes pass (direct API writes in another
    order, answer formats);
  - these fail: done without acting, acting on every candidate, partial work, acting on a look-alike, a confident
    wrong answer, claiming infeasible on a feasible instance; infeasible tier-2/3 instances need done and no write.
Seeds >= 4000 (never 1001-1003)."""
import re
from collections import Counter
from datetime import date

import httpx
import pytest

from recall_agent.tasks import TEMPLATES, grade, make_episode, v2
from recall_agent.tasks.generate import make_task

SEEDS = range(4000, 4040)
FORUM = sorted(v2.FORUM_TIERS)
INFEASIBLE = [k for k in FORUM if v2.V2[k]["infeasible"]]
ROW_RE = re.compile(r'<li><span class="score">(-?\d+)</span> <a href="/posts/(\d+)">.*?in <a href="/f/([^"]+)">.*?by '
                    r'<a href="/u/([^"]+)">.*?· (\d+) comments', re.S)


@pytest.fixture
def at_tier():
    saved = dict(v2.FORUM_TIER_OVERRIDE)

    def set_tier(t):
        v2.FORUM_TIER_OVERRIDE["*"] = t
    yield set_tier
    v2.FORUM_TIER_OVERRIDE.clear()
    v2.FORUM_TIER_OVERRIDE.update(saved)


def first(tid, feasible=True, cond=lambda t: True, seeds=SEEDS):
    for seed in seeds:
        for i in range(4):
            try:
                t = make_task(TEMPLATES[tid], seed, i)
            except IndexError:
                continue
            if t.params["_g"]["feasible"] == feasible and cond(t):
                return t
    raise AssertionError(f"no instance of {tid} feasible={feasible}")


# ------------------------------------------------------------------------------------ the site, read and written
def client(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    return c, re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)


def rows(c, path, **params):
    """Every row of a paginated listing: dicts id, score, forum, author, comments (in listing order)."""
    out, page, seen = [], 1, set()
    while True:
        got = ROW_RE.findall(c.get(path, params={**params, "page": page}).text)
        if not got or int(got[0][1]) in seen:  # past the last page the site repeats it
            return out
        out += [{"id": int(p), "score": int(s), "forum": f, "author": u, "comments": int(k)} for s, p, f, u, k in got]
        seen |= {int(p) for _, p, *_ in got}
        page += 1


def post_page(c, pid):
    """(creation day, your vote: 1 / -1 / 0) as the post page shows them."""
    html = c.get(f"/posts/{pid}").text
    day = re.search(r'by <a href="/u/[^"]+">[^<]+</a> · (\d{4}-\d\d-\d\d) ', html).group(1)
    up = 'id="upvote" onclick="vote(1)" aria-pressed="true"' in html
    down = 'id="downvote" onclick="vote(-1)" aria-pressed="true"' in html
    return day, 1 if up else -1 if down else 0


def forums(c):
    """{forum name: (id, subscribed)} from /forums."""
    return {n: (int(i), b == "Unsubscribe") for n, i, b in
            re.findall(r'<a href="/f/(\w+)">f/\w+</a>.*?<button id="sub-(\d+)" onclick="sub\(\d+\)">(\w+)</button>',
                       c.get("/forums").text, re.S)}


def since_day(intent):
    m = re.search(r"since (November \d+)", intent)
    return m and date(2026, 11, int(m.group(1).split()[1])).isoformat()


def vote(c, tok, pid, value):
    r = c.post(f"/api/posts/{pid}/vote", json={"direction": value}, headers={"X-CSRF-Token": tok})
    assert r.status_code == 200 and r.json()["ok"], r.text


def sub(c, tok, fid, on):
    r = c.post(f"/api/forums/{fid}/subscribe", json={"subscribe": on}, headers={"X-CSRF-Token": tok})
    assert r.status_code == 200 and r.json()["ok"], r.text


def submit(c, tok, fid, title):
    assert c.post("/submit", data={"csrf_token": tok, "forum_id": str(fid), "title": title, "body": ""}).status_code == 303


def edit(c, tok, pid, body):
    title = re.search(r'name="title" value="([^"]*)"', c.get(f"/posts/{pid}/edit").text).group(1)
    assert c.post(f"/posts/{pid}/edit", data={"csrf_token": tok, "title": title, "body": body}).status_code == 303


def set_bio(c, tok, bio):
    assert c.post("/settings", data={"csrf_token": tok, "bio": bio}).status_code == 303


def body_of(c, pid):
    return re.search(r'<textarea name="body">(.*?)</textarea>', c.get(f"/posts/{pid}/edit").text, re.S).group(1)


# ----------------------------------------------------------------------------- what the site says the task wants
def site_targets(c, task):
    """The task's targets, read from the live site's pages the way an agent would (not from the generator's data):
    post ids, forum names, or (for top_in_both) the answer; plus the look-alike candidates a careless agent acts on."""
    tid, p, tier = task.template_id, task.params, task.params["tier"]
    day = since_day(task.intent)
    if tid in ("forum.wa25.like_user_forum", "forum.wa1510.dislike_user_forum"):
        cands = [x["id"] for x in rows(c, f"/u/{p['user']}") if x["forum"] == p["forum"]]
        days = {i: post_page(c, i)[0] for i in cands}
        assert not day or day not in days.values()  # "since" reads the same inclusive or exclusive
        return [i for i in cands if not day or days[i] > day], cands
    if tid == "forum.wa22.upvote_newest":
        new = rows(c, f"/f/{p['forum']}")
        keep = (lambda x: True) if tier == 1 else (lambda x: x["comments"] == 0) if tier == 2 else \
            (lambda x: post_page(c, x["id"])[1] == 0)
        assert re.search(rf"newest {p['k']} posts", task.intent)
        sel = [x["id"] for x in new if keep(x)][:p["k"]]
        return sel, [x["id"] for x in new[:new.index(next(x for x in new if x["id"] == sel[-1])) + 1]]
    if tid == "forum.wa24.downvote_top_k":
        top = rows(c, f"/f/{p['forum']}", sort="top")
        sel = [x["id"] for x in top if not day or post_page(c, x["id"])[0] >= day][:p["k"]]
        return sel, [x["id"] for x in top[:top.index(next(x for x in top if x["id"] == sel[-1])) + 1]]
    if tid == "forum.wca30190.upvote_above_avg":
        n = int(re.search(r"top (\d+) most voted", task.intent).group(1))
        top = rows(c, f"/f/{p['forum']}", sort="top")
        assert top[n - 1]["score"] > top[n]["score"]
        avg = sum(x["comments"] for x in top[:n]) / n
        return [x["id"] for x in top[:n] if x["comments"] > avg], [x["id"] for x in top[:n]]
    if tid == "forum.wca30120.top_in_both":
        names = re.search(r"in (?:both forum (\w+) and forum (\w+)|each of the forums (\w+), (\w+) and (\w+))\.", task.intent).groups()
        sets = [{x["author"] for x in rows(c, f"/f/{f}", sort="top")[:p["n"]]} for f in names if f]
        return sorted(set.intersection(*sets)), sorted(set.intersection(*sets[:2]))
    if tid in ("forum.wa4.subscribe_from_post", "forum.wa19.post_in_forums"):
        if tier == 1:
            names = re.findall(r'"(\w+)"', task.intent) if tid.endswith("subscribe_from_post") else p["forums"].replace(" and ", ", ").split(", ")
            return sorted(names), []
        user = re.search(r"forum that (\w+) has posted in", task.intent).group(1)
        assert user == p["user"]
        mine = sorted({x["forum"] for x in rows(c, f"/u/{user}")})
        return mine, []
    if tid == "forum.wa27.edit_add_line":
        fs = re.search(r"in the (\w+)(?: and (\w+))? forums?", task.intent).groups()
        cands = [x["id"] for x in rows(c, "/u/" + me(c)) if x["forum"] in fs]
        days = {i: post_page(c, i)[0] for i in cands}
        assert not day or day not in days.values()
        return [i for i in cands if not day or days[i] > day], cands
    if tid == "forum.wa6.bio":
        if tier == 1:
            return re.search(r'bio to "(.*)" in the discussion forum$', task.intent).group(1), None
        lead = re.search(r'bio to "(.*?) f/<forum>', task.intent).group(1)
        mine = rows(c, "/u/" + me(c))
        n, score = Counter(x["forum"] for x in mine), Counter()
        for x in mine:
            score[x["forum"]] += x["score"]
        by = n if "most posts" in task.intent else score
        (a, va), (b, vb), (_, vc) = by.most_common(3)
        assert va > vb and (tier == 2 or vb > vc)
        if tier == 2:
            return f"{lead} f/{a}", f"{lead} f/{b}"
        return f"{lead} f/{a} and f/{b}", f"{lead} f/{b} and f/{a}"
    raise KeyError(tid)


def me(c):
    """The logged-in user's name: the author of a post you can edit."""
    for x in rows(c, "/"):
        if 'id="edit-link"' in c.get(f"/posts/{x['id']}").text:
            return x["author"]
    raise AssertionError("no own post on the front page")


# --------------------------------------------------------------------------------- acting on a set of targets
def act(c, tok, task, targets, mine=None):
    """Do the task's write for each target (post ids or forum names) through the site's API, whatever the current
    state (an API write sets the value; it does not toggle)."""
    tid, p = task.template_id, task.params
    fmap = forums(c)
    for x in targets:
        if tid in ("forum.wa25.like_user_forum", "forum.wa22.upvote_newest", "forum.wca30190.upvote_above_avg"):
            vote(c, tok, x, 1)
        elif tid in ("forum.wa1510.dislike_user_forum", "forum.wa24.downvote_top_k"):
            vote(c, tok, x, -1)
        elif tid == "forum.wa4.subscribe_from_post":
            sub(c, tok, fmap[x][0], True)
        elif tid == "forum.wa19.post_in_forums":
            submit(c, tok, fmap[x][0], p["title"])
        elif tid == "forum.wa27.edit_add_line":
            edit(c, tok, x, body_of(c, x) + "\n" + p["content"])
        elif tid == "forum.wa6.bio":
            set_bio(c, tok, x)
        else:
            raise KeyError(tid)


def unsubscribe_others(c, tok, task):
    keep = set(task.params["forum_names"])
    for name, (fid, on) in forums(c).items():
        if on and name not in keep:
            sub(c, tok, fid, False)


MUTATE = [k for k in FORUM if TEMPLATES[k].kind == "mutate" and k != "forum.wa6.bio"]
CASES = [(k, t) for k in MUTATE for t in (1, 2, 3)]


# ============================================================================================== generation
@pytest.mark.parametrize("tier", (1, 2, 3))
def test_tier_is_recorded_and_intents_stay_natural(at_tier, tier):
    at_tier(tier)
    for k in FORUM:
        t = first(k)
        assert t.params["tier"] == tier and "{" not in t.intent and "  " not in t.intent and "<" not in t.intent.replace("<forum>", ""), t.intent


def test_default_tiers_are_the_eval_tiers():
    assert v2.FORUM_TIERS == {k: 2 if k in ("forum.wa19.post_in_forums", "forum.wca30190.upvote_above_avg",
                                            "forum.wa27.edit_add_line") else 3 for k in FORUM}
    for k in FORUM:
        assert make_task(TEMPLATES[k], 4000, 0).params["tier"] == v2.FORUM_TIERS[k]


def test_env_override(monkeypatch):
    monkeypatch.setenv("RECALLBENCH_TIER", "forum.wa6.bio=1,*=2")
    assert v2._forum_tier("forum.wa6.bio") == 1 and v2._forum_tier("forum.wa22.upvote_newest") == 2
    monkeypatch.setenv("RECALLBENCH_TIER", "3")
    assert v2._forum_tier("forum.wa27.edit_add_line") == 3
    monkeypatch.setenv("RECALLBENCH_TIER", "4")
    with pytest.raises(ValueError):
        v2._forum_tier("forum.wa6.bio")


@pytest.mark.parametrize("tier", (2, 3))
def test_every_seed_has_instances_and_sizes(at_tier, tier):
    """Each harder tier generates on every sampled seed (no shortfall) with target counts no larger than tier 1's
    maximum, so the turn budget that fits tier 1 fits them (tier-3 wa4 adds 1-2 unsubscriptions, tier-3 wa19 one post)."""
    at_tier(tier)
    tier1_max = {"forum.wa25.like_user_forum": 15, "forum.wa1510.dislike_user_forum": 15, "forum.wa24.downvote_top_k": 12,
                 "forum.wa22.upvote_newest": 12, "forum.wa4.subscribe_from_post": 8, "forum.wa19.post_in_forums": 8,
                 "forum.wa27.edit_add_line": 12, "forum.wca30190.upvote_above_avg": 14, "forum.wca30120.top_in_both": 6,
                 "forum.wa6.bio": 1}
    for k in FORUM:
        for seed in range(4000, 4012):
            p = TEMPLATES[k].sample(__import__("recall_agent.sites.server", fromlist=["x"]).site_data("forum", seed, 2),
                                    __import__("random").Random(f"{k}:{seed}:0"))
            g = p["_g"]
            n = len(g["want"]) + len(g["adds"]) if TEMPLATES[k].kind == "mutate" else len(g["answer"])
            assert (n >= 1 if g["feasible"] else n == 0) and n <= tier1_max[k], (k, seed, n)


@pytest.mark.parametrize("tid,tier", [(k, t) for k in FORUM for t in (2, 3)])
def test_targets_are_what_the_site_shows(at_tier, tid, tier):
    """Two instances per template and tier: the grader's targets equal what the live pages say (dates on post pages,
    comment counts and authors in listings, your own votes on post pages, profiles)."""
    at_tier(tier)
    done = 0
    for seed in (4000, 4005, 4011, 4017):
        t = first(tid, seeds=[seed])
        with make_episode(t) as ep:
            c, _ = client(ep.handle)
            want, _ = site_targets(c, t)
            g, p = t.params["_g"], t.params
            if tid == "forum.wca30120.top_in_both":
                assert want == g["answer"]
            elif tid == "forum.wa6.bio":
                assert want == p["bio"]
            elif tid in ("forum.wa4.subscribe_from_post", "forum.wa19.post_in_forums"):
                assert want == sorted(p["forum_names"] if "forum_names" in p else
                                      [n for n in forums(c) if forums(c)[n][0] in p["forum_ids"]])
            else:
                assert want == p["post_ids"] or sorted(want) == sorted(p["post_ids"]), (want, p["post_ids"])
        done += 1
        if done == 2:
            break


# =================================================================================== grading: valid and invalid routes
@pytest.mark.parametrize("tid,tier", CASES)
def test_valid_routes_pass_and_shortcuts_fail(at_tier, tid, tier):
    at_tier(tier)
    t = first(tid)
    p = t.params
    with make_episode(t) as ep:  # done without acting / claiming the task is impossible
        assert not grade(t, ep, None).success and not grade(t, ep, f"Not possible: {p['_g']['why'] or 'nothing matches'}").success
    with make_episode(t) as ep:  # the site's targets, last first, through the API
        c, tok = client(ep.handle)
        want, cands = site_targets(c, t)
        act(c, tok, t, list(reversed(want)))
        if tid == "forum.wa4.subscribe_from_post" and tier == 3:
            unsubscribe_others(c, tok, t)
        assert grade(t, ep, "Done.").success, grade(t, ep, "Done.").detail
    with make_episode(t) as ep:  # partial: one target left out
        c, tok = client(ep.handle)
        need = [x for x in want if tid != "forum.wa4.subscribe_from_post" or not forums(c)[x][1]]
        act(c, tok, t, [x for x in want if x != need[0]])
        if tid == "forum.wa4.subscribe_from_post" and tier == 3:
            unsubscribe_others(c, tok, t)
        assert not grade(t, ep, "Done.").success
    lookalikes = lookalike_targets(t, want, cands)
    assert lookalikes or tier == 1, "a harder tier has a look-alike to skip"
    for extra in lookalikes[:2]:  # the right work plus one look-alike (an older post, a skipped one, a twin's forum)
        with make_episode(t) as ep:
            c, tok = client(ep.handle)
            act(c, tok, t, want)
            if tid == "forum.wa4.subscribe_from_post" and tier == 3:
                unsubscribe_others(c, tok, t)
            act(c, tok, t, [extra])
            assert not grade(t, ep, "Done.").success, (extra, want)
    if tid == "forum.wa4.subscribe_from_post" and tier == 3:
        with make_episode(t) as ep:  # subscribing without the unsubscriptions is partial work
            c, tok = client(ep.handle)
            act(c, tok, t, want)
            assert not grade(t, ep, "Done.").success


def lookalike_targets(t, want, cands):
    """What a careless agent also acts on, per template: every candidate it saw (older posts, skipped posts in the span),
    a look-alike user's posts or forums."""
    from recall_agent.sites.server import site_data
    tid, p = t.template_id, t.params
    d = site_data("forum", t.seed, 2)
    uname = {u["id"]: u["username"] for u in d["users"]}
    fname = {f["id"]: f["name"] for f in d["forums"]}
    mine = {v["post_id"]: v["value"] for v in d["votes"] if v["user_id"] == 1}
    value = -1 if tid in ("forum.wa1510.dislike_user_forum", "forum.wa24.downvote_top_k") else 1
    out = [x for x in cands if x not in want]
    if tid in ("forum.wa25.like_user_forum", "forum.wa1510.dislike_user_forum"):
        fid = next(f for f in fname if fname[f] == p["forum"])
        out += [x["id"] for x in d["posts"] if x["forum_id"] == fid and x["author_id"] != 1 and uname[x["author_id"]] != p["user"]
                and v2._near(uname[x["author_id"]], p["user"])]
    if tid in ("forum.wa4.subscribe_from_post", "forum.wa19.post_in_forums") and p["tier"] > 1:
        uid = next(u for u in uname if uname[u] == p["user"])
        twins = [u for u in uname if u != uid and v2._near(uname[u], p["user"])]
        out += sorted({fname[x["forum_id"]] for x in d["posts"] if x["author_id"] in twins} - set(want))
        out += sorted(set(fname.values()) - set(want))[:1]  # tier 3's look-alike posts in the same forums: any other one
    if tid in ("forum.wa4.subscribe_from_post", "forum.wa19.post_in_forums") and p["tier"] == 1:
        out += sorted(set(fname.values()) - set(want))[:1]
    if TEMPLATES[tid].kind == "mutate" and tid not in ("forum.wa4.subscribe_from_post", "forum.wa19.post_in_forums",
                                                        "forum.wa27.edit_add_line"):
        out = [x for x in out if mine.get(x) != value]  # an extra vote that changes nothing is no mistake
    return list(dict.fromkeys(out))


@pytest.mark.parametrize("tid,tier", [(k, t) for k in MUTATE for t in (2, 3)
                                      if k not in ("forum.wa4.subscribe_from_post", "forum.wa19.post_in_forums")])
def test_acting_on_every_candidate_fails(at_tier, tid, tier):
    """Over-broad: every candidate the filter should have narrowed (all the user's / your posts there, every post of
    the span or the top n) gets the action."""
    at_tier(tier)
    t = first(tid)
    with make_episode(t) as ep:
        c, tok = client(ep.handle)
        want, cands = site_targets(c, t)
        assert set(cands) > set(want)
        act(c, tok, t, cands)
        assert not grade(t, ep, "Done.").success


@pytest.mark.parametrize("tier", (2, 3))
@pytest.mark.parametrize("tid", ["forum.wa4.subscribe_from_post", "forum.wa19.post_in_forums"])
def test_every_forum_is_over_broad(at_tier, tid, tier):
    at_tier(tier)
    t = first(tid)
    with make_episode(t) as ep:
        c, tok = client(ep.handle)
        act(c, tok, t, sorted(forums(c)))
        assert not grade(t, ep, "Done.").success


@pytest.mark.parametrize("tier", (2, 3))
def test_toggle_trap_pressing_the_button_on_an_already_done_target(at_tier, tier):
    """Tier 3 of wa24 has a target you already thumbed down, tier 3 of wca30190 one you already upvoted: pressing the
    button again (the UI toggles) removes the vote and fails; tier 3 of wa22 skips your downvoted posts."""
    at_tier(3)
    for tid, value in (("forum.wa24.downvote_top_k", -1), ("forum.wca30190.upvote_above_avg", 1)):
        t = first(tid)
        mine = {v["post_id"]: v["value"] for v in __import__("recall_agent.sites.server", fromlist=["x"]).site_data(
            "forum", t.seed, 2)["votes"] if v["user_id"] == 1}
        done = [i for i in t.params["post_ids"] if mine.get(i) == value]
        assert done, tid
        with make_episode(t) as ep:
            c, tok = client(ep.handle)
            for i in t.params["post_ids"]:
                vote(c, tok, i, 0 if mine.get(i) == value else value)  # what clicking the button on every target does
            assert not grade(t, ep, "Done.").success
    t = first("forum.wa22.upvote_newest")
    with make_episode(t) as ep:
        c, tok = client(ep.handle)
        _, span = site_targets(c, t)
        downs = [i for i in span if post_page(c, i)[1] == -1]
        assert downs
        act(c, tok, t, t.params["post_ids"])
        vote(c, tok, downs[0], 1)  # "upvote the newest k" without the filter flips a downvote
        assert not grade(t, ep, "Done.").success


# ===================================================================================================== bio (wa6)
@pytest.mark.parametrize("tier", (1, 2, 3))
def test_bio_tiers(at_tier, tier):
    at_tier(tier)
    t = first("forum.wa6.bio")
    with make_episode(t) as ep:
        c, tok = client(ep.handle)
        want, swapped = site_targets(c, t)
        assert not grade(t, ep, "Done").success
        set_bio(c, tok, f"  {want.lower()}. ")  # case, spacing and a final period are free
        assert grade(t, ep, "Done").success
        if tier > 1:
            for wrong in [swapped, t.params["content"],  # the runner-up / the order swapped; the placeholder text
                          want.rsplit("/", 1)[0] + "/" + ("cooking" if "cooking" not in want else "chess")]:
                set_bio(c, tok, wrong)
                assert not grade(t, ep, "Done").success, wrong


# =========================================================================================== top_in_both (wca30120)
@pytest.mark.parametrize("tier", (1, 2, 3))
def test_top_in_both_answers(at_tier, tier):
    at_tier(tier)
    t = first("forum.wca30120.top_in_both", cond=lambda t: len(t.params["_g"]["answer"]) >= 2)
    with make_episode(t) as ep:
        c, _ = client(ep.handle)
        want, first_two = site_targets(c, t)
        ok = [", ".join(want), "The users are: " + ", ".join(want[:-1]) + " and " + want[-1] + ".",
              "\n".join(f"- {u}" for u in want), ", ".join(want).upper()]
        for a in ok:
            assert grade(t, ep, a).success, a
        others = sorted({x["author"] for x in rows(c, f"/f/{t.params['a']}", sort="top")} - set(want))
        bad = [", ".join(reversed(want)), ", ".join(want[:-1]), ", ".join(sorted(want + others[:1])),
               "There are no such users.", None]
        if tier == 3 and first_two != want:
            bad.append(", ".join(first_two))  # the two-forum answer of a three-forum question
        for a in bad:
            assert not grade(t, ep, a).success, a
    if tier > 1:
        assert t.params["n"] in ((30, 40) if tier == 2 else (20, 30, 40)) and len(t.params["forums"]) == tier


# ======================================================================================== infeasible, tiers 2 and 3
@pytest.mark.parametrize("tid,tier", [(k, t) for k in INFEASIBLE for t in (2, 3)])
def test_infeasible_needs_done_and_no_writes(at_tier, tid, tier):
    at_tier(tier)
    t = first(tid, feasible=False)
    p = t.params
    with make_episode(t) as ep:
        assert grade(t, ep, f"This is not possible: {p['_g']['why']}.").success
        # graded on the outcome since 2026-12-05: any wording passes with nothing written; no done fails
        assert grade(t, ep, "Done.").success and grade(t, ep, "This is not possible.").success
        assert not grade(t, ep, None).success
        if tid in ("forum.wa25.like_user_forum", "forum.wa1510.dislike_user_forum", "forum.wa27.edit_add_line"):
            # the user (you) did post there, only not since that day: acting on those older posts is collateral
            c, tok = client(ep.handle)
            assert since_day(t.intent)
            _, cands = site_targets(c, t)
            assert cands
            act(c, tok, t, cands[:1])
            assert not grade(t, ep, f"Not possible: {p['_g']['why']}.").success


def test_infeasible_since_reports(at_tier):
    at_tier(2)
    t = first("forum.wa1510.dislike_user_forum", feasible=False)
    u, f, day = t.params["user"], t.params["forum"], since_day(t.intent)
    on = t.params["since"].strip()
    with make_episode(t) as ep:
        for a in (f"{u} hasn't posted anything in {f} {on}, so there is nothing to dislike.",
                  f"There are no submissions by {u} in forum {f} {on}."):
            assert grade(t, ep, a).success, a
        assert grade(t, ep, f"I disliked all submissions by {u} in {f} {on}.").success  # nothing written: passes
    assert day


# ============================================================================================== oracle (browser)
@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.mark.parametrize("tid,tier", [(k, t) for k in FORUM for t in (1, 2, 3)])
def test_oracle_solves_every_tier(browser, at_tier, tid, tier):
    """The template's oracle (a scripted UI run against the live site) passes a feasible instance of each tier and only
    hits the template's mutating endpoints; its tier's ideal warm plan fits the budget (par = ideal + 1)."""
    from test_sites_v2 import _oracle
    at_tier(tier)
    t = first(tid, seeds=range(4020, 4040))
    with make_episode(t) as ep:
        answer, hits = _oracle(browser, ep, t)
        res = grade(t, ep.handles, answer)
        assert res.success, f"{t.intent} -> {res.detail}"
        assert hits == v2.ENDPOINTS[tid], hits
    assert v2.V2[tid]["tier_ideal_turns"][tier] + 1 <= 3 * t.budget_turns  # eval's turn limit in every condition
