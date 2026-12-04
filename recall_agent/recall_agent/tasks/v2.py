"""RecallBench v2 (version=2): 24 WebArena-Verified task templates and 6 REAL (NetworkIn / GoMail) tasks, ported onto
our resettable sites with a "bulk lift" (5-15 targets picked by a condition, spread over paginated lists, next to
look-alike distractors) and ~20% infeasible instances on the templates that support them.

Each template keeps its source's intent wording (our slot values; Gitlab -> Forge) and records the source in
TaskTemplate.source. Grading (grade_v2) diffs every site DB of the episode against its seeded template DB:
  - every wanted row state must hold and every wanted new row must exist (params["_g"]["want"] / ["adds"]);
  - any other change, to any table, is collateral and fails the task (only listed side effects are allowed);
  - infeasible instances pass only with no change at all and a done() answer that reports the task impossible;
  - retrieve tasks compare the answer (a number, or the exact set of usernames/SKUs named in it).
Split is by template (20 train / 10 test); test templates include endpoints no v2 train template uses.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from urllib.parse import urlencode

from ..sites.base import CITIES
from ..sites.forum.seed import TOPICS
from ..sites.mail.seed import BRANDS, TODAY
from ..sites.network.seed import PURPOSES, ROLES as NETWORK_ROLES
from ..sites.server import template_db
from ..sites.shop.seed import MATERIAL, NOUN
from .grade import GradeResult, answer_matches, norm
from .oracle import ORACLES, SUBMIT_OK, button, link, search
from .templates import TEMPLATES, TaskTemplate

INFEASIBLE_RATE = 0.2
V2: dict[str, dict] = {}  # template id -> {"source", "wa_id"/"real", "targets", "budget", "notes"} for docs and tests


def _v2(id, kind, split, source, intent, start_path, budget, *, answer_type="", infeasible=False, extra_sites=(),
        targets="", site=None):
    """Register a v2 template. fn(d, r, feasible) -> params; d = the site's v2 seeded rows."""
    def deco(fn):
        def sample(d, r):
            feasible = not (infeasible and r.random() < INFEASIBLE_RATE)
            return fn(d, r, feasible)

        def sample_sibling(d, r):  # warm-mode recordings always come from a feasible instance
            return fn(d, r, True)
        TEMPLATES[id] = TaskTemplate(id, site or id.split(".")[0], kind, split, intent, start_path, sample, answer_type,
                                     version=2, budget_turns=budget, sample_sibling=sample_sibling, source=source,
                                     extra_sites=tuple(extra_sites))
        V2[id] = {"source": source, "targets": targets, "infeasible": infeasible}
        return fn
    return deco


def _reg(id, oracle):
    ORACLES[id] = lambda p: _infeasible_steps(TEMPLATES[id], p) if not p["_g"]["feasible"] else oracle(p)


def _infeasible_steps(t, p):
    return [("goto", t.start_path), ("answer", f"This task is not possible: {p['_g']['why']}")]


# ------------------------------------------------------------------------------------------ spec helpers
def W(table, key, cols=None, site=None):
    """Wanted final state of one row: cols {col: value} (value may be {"$any": [...]}); cols=None means deleted."""
    return [site, table, key, cols]


def A(table, match, site=None):
    """A wanted new row matching `match`."""
    return [site, table, match]


def S(table, key, cols=None, site=None):
    """An allowed (not required) side-effect change of row `key` (cols=None: any column)."""
    return [site, table, key, cols]


def G(feasible=True, want=(), adds=(), side=(), side_add=(), distractor=None, why="", answer=None, answer_type="",
      universe=None, ignore=()):
    return {"ignore": list(ignore), "feasible": feasible, "want": list(want) if feasible else [], "adds": list(adds) if feasible else [],
            "side": list(side) if feasible else [], "side_add": list(side_add) if feasible else [], "distractor": distractor,
            "why": why, "answer": answer, "answer_type": answer_type, "universe": universe}


def _and(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _quoted(xs) -> str:
    return _and(f'"{x}"' for x in xs)


def _href(path) -> str:
    return f'a[href="{path}"]'


NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

# =============================================================================================== forum
def _forum_maps(d):
    return {f["id"]: f["name"] for f in d["forums"]}, {u["id"]: u["username"] for u in d["users"]}


def _my_votes(d):
    return {v["post_id"]: v["value"] for v in d["votes"] if v["user_id"] == 1}


def _vote_targets(ids, value, mine):
    return [W("votes", [1, i], {"value": value}) for i in ids], [S("posts", i, ["score"]) for i in ids], \
        [i for i in ids if mine.get(i) != value]


def _vote_distractor(d, cands, value):
    mine = _my_votes(d)
    pid = next(i for i in cands if mine.get(i) != value)
    return [None, "votes", [1, pid], {"value": value}]


def _each_post(ids, back, action):
    return [st for i in ids for st in (("seek", _href(f"/posts/{i}")), ("click", _href(f"/posts/{i}")), *action, ("goto", back))]


def _user_votes(value):
    def fn(d, r, feasible):
        fname, uname = _forum_maps(d)
        by = Counter((p["forum_id"], p["author_id"]) for p in d["posts"] if p["author_id"] != 1)
        if feasible:
            f, u = r.choice(sorted(k for k, n in by.items() if 5 <= n <= 15))
        else:
            total = Counter(p["author_id"] for p in d["posts"] if p["author_id"] != 1)
            f, u = r.choice(sorted((f, u) for u, n in total.items() if n >= 5 for f in fname if by[(f, u)] == 0))
        ids = [p["id"] for p in d["posts"] if p["forum_id"] == f and p["author_id"] == u]
        stem = uname[u].rstrip("0123456789")[:6]
        near = [p["id"] for p in d["posts"] if p["forum_id"] == f and p["author_id"] not in (u, 1)
                and uname[p["author_id"]].startswith(stem)]
        other = [p["id"] for p in d["posts"] if p["author_id"] == u and p["forum_id"] != f]
        rest = [p["id"] for p in d["posts"] if p["forum_id"] == f and p["author_id"] != u]
        want, side, needs = _vote_targets(ids, value, _my_votes(d))
        return {"user": uname[u], "forum": fname[f], "post_ids": ids, "needs": needs,
                "_g": G(feasible, want, side=side, distractor=_vote_distractor(d, near + other + rest, value),
                        why=f"{uname[u]} has not submitted anything in forum {fname[f]}")}
    return fn


@_v2("forum.wa25.like_user_forum", "mutate", "train", "WebArena-Verified intent_template_id=25",
     "Like all submissions created by {user} in forum {forum}", "/", 10, infeasible=True, targets="5-15 posts")
def _(d, r, feasible):
    return _user_votes(1)(d, r, feasible)


@_v2("forum.wa1510.dislike_user_forum", "mutate", "test", "WebArena-Verified intent_template_id=1510",
     "DisLike all submissions created by {user} in forum {forum}", "/", 10, infeasible=True, targets="5-15 posts")
def _(d, r, feasible):
    return _user_votes(-1)(d, r, feasible)


for _id, _btn in (("forum.wa25.like_user_forum", "#upvote"), ("forum.wa1510.dislike_user_forum", "#downvote")):
    _reg(_id, lambda p, b=_btn: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")),
                                 ("seek", f"ol.posts {_href('/u/' + p['user'])}"), ("click", f"ol.posts {_href('/u/' + p['user'])}"),
                                 *_each_post(p["needs"], f"/u/{p['user']}", [("api", b)])])


def _missing_forum(d, r):
    return r.choice(sorted(set(TOPICS) - {f["name"] for f in d["forums"]}))


def _ranked(d, r, key, gap, reverse=False, lo=5, hi=12):
    """(forum, k, ranked posts) with a clear boundary after the k-th post."""
    fname, _ = _forum_maps(d)
    cands = []
    for f in sorted(fname):
        ps = sorted((p for p in d["posts"] if p["forum_id"] == f), key=key, reverse=reverse)
        cands += [(f, k, ps) for k in range(lo, min(hi, len(ps) - 1) + 1) if gap(ps[k - 1], ps[k])]
    return r.choice(cands)


@_v2("forum.wa24.downvote_top_k", "mutate", "train", "WebArena-Verified intent_template_id=24",
     "Thumbs down the top {k} post ever in {forum}.", "/", 10, infeasible=True, targets="5-12 posts")
def _(d, r, feasible):
    fname, _ = _forum_maps(d)
    f, k, ps = _ranked(d, r, lambda p: (p["score"], p["id"]), lambda a, b: a["score"] - b["score"] >= 3, reverse=True)
    ids = [p["id"] for p in ps[:k]]
    want, side, needs = _vote_targets(ids, -1, _my_votes(d))
    forum = fname[f] if feasible else _missing_forum(d, r)
    return {"k": k, "forum": forum, "post_ids": ids, "needs": needs,
            "_g": G(feasible, want, side=side, distractor=_vote_distractor(d, [p["id"] for p in ps[k:]], -1),
                    why=f"there is no forum named {forum}")}


_reg("forum.wa24.downvote_top_k",
     lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")), ("click", link("Top")),
                *_each_post(p["needs"], f"/f/{p['forum']}?sort=top", [("api", "#downvote")])])


@_v2("forum.wa22.upvote_newest", "mutate", "train", "WebArena-Verified intent_template_id=22 (bulk lift: newest k posts)",
     "Upvote the newest {k} posts in {forum} forum", "/", 10, infeasible=True, targets="5-12 posts")
def _(d, r, feasible):
    fname, _ = _forum_maps(d)
    f, k, ps = _ranked(d, r, lambda p: (p["created"], p["id"]), lambda a, b: a["created"] != b["created"], reverse=True)
    ids = [p["id"] for p in ps[:k]]
    want, side, needs = _vote_targets(ids, 1, _my_votes(d))
    forum = fname[f] if feasible else _missing_forum(d, r)
    return {"k": k, "forum": forum, "post_ids": ids, "needs": needs,
            "_g": G(feasible, want, side=side, distractor=_vote_distractor(d, [p["id"] for p in ps[k:]], 1),
                    why=f"there is no forum named {forum}")}


_reg("forum.wa22.upvote_newest",
     lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")),
                *_each_post(p["needs"], f"/f/{p['forum']}", [("api", "#upvote")])])


@_v2("forum.wa4.subscribe_from_post", "mutate", "test",
     "WebArena-Verified intent_template_id=4 (bulk lift: several forums)",
     "Subscribe to the {forums} forums from the page of the {post_selector} post in each of those forums.", "/", 8,
     targets="4-6 forums (1 already subscribed)")
def _(d, r, feasible):
    fname, _ = _forum_maps(d)
    subbed = {s["forum_id"] for s in d["subscriptions"] if s["user_id"] == 1}
    fs = r.sample(sorted(set(fname) - subbed), r.randint(3, 5)) + r.sample(sorted(subbed), 1)
    r.shuffle(fs)
    other = r.choice(sorted(set(fname) - subbed - set(fs)))
    sel = r.choice(["all time top", "newest"])
    return {"forums": _quoted(fname[f] for f in fs), "post_selector": sel, "forum_names": [fname[f] for f in fs],
            "forum_ids": fs, "needs": [fname[f] for f in fs if f not in subbed], "sort": "top" if sel == "all time top" else "new",
            "_g": G(feasible, [W("subscriptions", [1, f], {}) for f in fs],
                    distractor=[None, "subscriptions", [1, other], {}])}


_reg("forum.wa4.subscribe_from_post",
     lambda p: [st for f in p["needs"] for st in (
         ("goto", f"/f/{f}?sort={p['sort']}"), ("click", 'ol.posts > li:first-child > a[href^="/posts/"]'),
         ("api", "#subscribe-btn"))])

BIOS = ["I am a robot", "Pro Python Developer with 20 years of Experience", "Seeking SDE positions", "Freelance web developer",
        "Former teacher, current tinkerer", "Coffee, code and climbing"]


@_v2("forum.wa6.bio", "mutate", "train", "WebArena-Verified intent_template_id=6",
     'Change my bio to "{content}" in the discussion forum', "/", 4, targets="1 field")
def _(d, r, feasible):
    content = f"{r.choice(BIOS)} ({r.choice(TOPICS)} fan since {r.randint(2001, 2024)})"
    return {"content": content, "_g": G(feasible, [W("users", 1, {"bio": content})],
                                        distractor=[None, "users", 2, {"bio": content}])}


_reg("forum.wa6.bio", lambda p: [("goto", "/"), ("click", "#nav-settings"), ("fill", "textarea[name=bio]", p["content"]),
                                 ("click", button("Save profile")), SUBMIT_OK])

EDIT_LINES = ["EDIT: This news aged well", "Done watching, pretty cool!", "UPDATE: solved, thanks everyone",
              "EDIT: see my follow-up post", "Update: still works a month later"]


@_v2("forum.wa27.edit_add_line", "mutate", "test", "WebArena-Verified intent_template_id=27 (bulk lift: all my posts in a forum)",
     'Edit my posts in the {forum} forum by adding a line to the body that says "{content}"', "/", 10, infeasible=True,
     targets="3-12 posts")
def _(d, r, feasible):
    fname, _ = _forum_maps(d)
    by = Counter(p["forum_id"] for p in d["posts"] if p["author_id"] == 1)
    f = r.choice(sorted(k for k, n in by.items() if 3 <= n <= 12)) if feasible else None
    content = r.choice(EDIT_LINES)
    if f is None:  # infeasible: a forum you never posted in (or, if you posted everywhere, one that does not exist)
        f = r.choice(sorted(set(fname) - set(by)) or [0])
        fname = {**fname, 0: _missing_forum(d, r)}
    mine = [p for p in d["posts"] if p["forum_id"] == f and p["author_id"] == 1]
    others = [p for p in d["posts"] if p["author_id"] == 1 and p["forum_id"] != f]
    o = r.choice(others)
    return {"forum": fname[f], "content": content, "post_ids": [p["id"] for p in mine], "bodies": [p["body"] for p in mine],
            "_g": G(feasible, [W("posts", p["id"], {"body": {"$any": [f"{p['body']}\n{content}", f"{content}\n{p['body']}"]}})
                               for p in mine],
                    distractor=[None, "posts", o["id"], {"body": f"{o['body']}\n{content}"}],
                    why=f"you have no posts in a forum named {fname[f]}")}


_reg("forum.wa27.edit_add_line",
     lambda p: [st for i, b in zip(p["post_ids"], p["bodies"]) for st in (
         ("goto", f"/f/{p['forum']}"), ("seek", _href(f"/posts/{i}")), ("click", _href(f"/posts/{i}")), ("click", "#edit-link"),
         ("fill", "textarea[name=body]", f"{b}\n{p['content']}"), ("click", button("Save changes")), SUBMIT_OK)])

TECH = ["machine learning", "midjourney", "large language models", "3D printing", "drones", "smart sensors"]


@_v2("forum.wa19.post_in_forums", "mutate", "train", "WebArena-Verified intent_template_id=19 (bulk lift: several forums)",
     'Post in each of the {forums} forums with title "{title}"', "/", 8, targets="5-7 new posts")
def _(d, r, feasible):
    fname, _ = _forum_maps(d)
    fs = r.sample(sorted(fname), r.randint(5, 7))
    title = f"How could {r.choice(TECH)} help hobbyists like us? ({r.randint(10, 99)})"
    return {"forums": _and(fname[f] for f in fs), "title": title, "forum_ids": fs,
            "_g": G(feasible, adds=[A("posts", {"forum_id": f, "author_id": 1, "title": title}) for f in fs],
                    side_add=[A("votes", {"user_id": 1, "post_id": "@new:posts", "value": 1})] * len(fs),
                    distractor=[None, "posts", 1, {"title": title}])}


_reg("forum.wa19.post_in_forums",
     lambda p: [st for f in p["forum_ids"] for st in (
         ("goto", "/"), ("click", "#nav-submit"), ("select", "select[name=forum_id]", str(f)),
         ("fill", "input[name=title]", p["title"]), ("click", button("Create submission")), SUBMIT_OK)])


# =============================================================================================== forge
def _users(d):
    return {u["id"]: u["username"] for u in d["users"]}


def _lookalike(d, uid):
    """Another username that shares the first name and starts like this one (ada.kim -> ada.kim2 / adakim ...)."""
    un, name = _users(d)[uid], next(u["name"] for u in d["users"] if u["id"] == uid)
    cands = [u["id"] for u in d["users"] if u["id"] not in (1, uid) and u["name"] == name]
    cands += [u["id"] for u in d["users"] if u["id"] not in (1, uid) and u["username"].split(".")[0] == un.split(".")[0]]
    return cands[0] if cands else None


@_v2("forge.wa330.follow", "mutate", "train", "WebArena-Verified intent_template_id=330",
     "Follow {account_list} on Forge", "/", 8, targets="5-9 users (1-2 already followed)")
def _(d, r, feasible):
    un = _users(d)
    followed = {f["followee_id"] for f in d["follows"] if f["follower_id"] == 1}
    twins = [u for u in un if u != 1 and u not in followed and _lookalike(d, u)]
    pick = r.sample(twins, min(len(twins), r.randint(3, 6)))
    pick += r.sample(sorted(set(un) - {1} - followed - set(pick)), r.randint(1, 2)) + r.sample(sorted(followed), 1)
    r.shuffle(pick)
    dis = next((x for x in (_lookalike(d, u) for u in pick) if x and x not in followed | set(pick)),
               min(set(un) - {1} - followed - set(pick)))
    return {"account_list": json.dumps([un[u] for u in pick]), "usernames": [un[u] for u in pick],
            "needs": [un[u] for u in pick if u not in followed],
            "_g": G(feasible, [W("follows", [1, u], {}) for u in pick], distractor=[None, "follows", [1, dis], {}])}


_reg("forge.wa330.follow",
     lambda p: [st for u in p["needs"] for st in (("goto", f"/users?{urlencode({'q': u})}"), ("click", f"main {link(u)}"),
                                                  ("api", "#follow-btn"))])


def _project_nav(name, tab=None):
    steps = [("goto", "/"), *search(name), ("click", link(name))]
    return steps + ([("click", f"#tab-{tab}")] if tab else [])


ROLES = ["Guest", "Reporter", "Developer", "Maintainer"]


def _non_members(d, pid):
    mem = {m["user_id"] for m in d["members"] if m["project_id"] == pid}
    return sorted(set(_users(d)) - mem - {1})


def _proj(d, r, cond=lambda p: True):
    p = r.choice([p for p in d["projects"] if cond(p)])
    return p["id"], p["name"]


@_v2("forge.wa351.add_members", "mutate", "train", "WebArena-Verified intent_template_id=351",
     "Add the following users to {repo_prefix} {repo} as {role}: {user_list}", "/", 8, targets="5-8 members")
def _(d, r, feasible):
    un = _users(d)
    pid, name = _proj(d, r)
    users = r.sample(_non_members(d, pid), r.randint(5, 8))
    role = r.choice(ROLES)
    dis = r.choice([u for u in _non_members(d, pid) if u not in users])
    return {"repo_prefix": "repo", "repo": name, "project_id": pid, "role": role.lower(), "user_list": _quoted(un[u] for u in users),
            "usernames": [un[u] for u in users], "role_value": role,
            "_g": G(feasible, [W("members", [pid, u], {"role": role}) for u in users],
                    distractor=[None, "members", [pid, dis], {"role": role}])}


def _members_oracle(p, role):
    return [*_project_nav(p["repo"], "members"),
            *[st for u in p["usernames"] for st in (("fill", "input[name=username]", u), ("select", "select[name=access_level]", role),
                                                     ("click", button("Invite")), SUBMIT_OK)]]


_reg("forge.wa351.add_members", lambda p: _members_oracle(p, p["role_value"]))


@_v2("forge.wa293.invite_collaborators", "mutate", "train", "WebArena-Verified intent_template_id=293",
     "Invite {collaborator_account_list} as collaborator(s) to {repo} repo", "/", 8, targets="5-8 members")
def _(d, r, feasible):
    un = _users(d)
    pid, name = _proj(d, r)
    users = r.sample(_non_members(d, pid), r.randint(5, 8))
    dis = r.choice([u for u in _non_members(d, pid) if u not in users])
    return {"collaborator_account_list": _and(un[u] for u in users), "repo": name, "project_id": pid,
            "usernames": [un[u] for u in users],
            "_g": G(feasible, [W("members", [pid, u], {"role": {"$any": ROLES}}) for u in users],
                    distractor=[None, "members", [pid, dis], {"role": "Developer"}])}


_reg("forge.wa293.invite_collaborators", lambda p: _members_oracle(p, "Developer"))

ISSUE_IDEAS = [("Connection refused", "discuss the connection refused exception"),
               ("OSError: [Errno 98] Address already in use", "discuss the OS error"),
               ("WebAgent Support Plan", "ask the team if they have any plan on supporting web agents"),
               ("Flaky CI on main", "report the intermittent CI failures"),
               ("Docs: broken install link", "report the broken link in the install docs")]


@_v2("forge.wa328.open_issue", "mutate", "train", "WebArena-Verified intent_template_id=328 (bulk lift: several repositories)",
     'Open an issue with title "{title}" to {issue} in each of the respositories {repos}.', "/", 8, targets="5-7 new issues")
def _(d, r, feasible):
    title, issue = r.choice(ISSUE_IDEAS)
    title = f"{title} ({r.choice(['v2', 'prod', 'staging', 'nightly'])})"
    ps = r.sample(d["projects"], r.randint(5, 7))
    return {"title": title, "issue": issue, "repos": _and(p["name"] for p in ps), "repo_names": [p["name"] for p in ps],
            "_g": G(feasible, adds=[A("issues", {"project_id": p["id"], "title": title, "author_id": 1, "state": "open"}) for p in ps],
                    distractor=[None, "issues", 1, {"title": title}])}


_reg("forge.wa328.open_issue",
     lambda p: [st for n in p["repo_names"] for st in (
         *_project_nav(n, "issues"), ("click", "#new-issue"), ("fill", "input[name=title]", p["title"]),
         ("fill", "textarea[name=description]", f"Opening this to {p['issue']}."), ("click", button("Create issue")), SUBMIT_OK)])


@_v2("forge.wa298.members_of_my_repo", "retrieve", "train", "WebArena-Verified intent_template_id=298",
     "Get the usernames of other users who have access to my repo {repo}", "/", 5, answer_type="set", targets="3-7 usernames")
def _(d, r, feasible):
    un = _users(d)
    pid, name = _proj(d, r, lambda p: p["owner_id"] == 1)
    others = sorted(un[m["user_id"]] for m in d["members"] if m["project_id"] == pid and m["user_id"] != 1)
    return {"repo": name, "project_id": pid, "me": un[1],
            "_g": G(feasible, answer=others, answer_type="set", universe=[None, "SELECT username FROM users"], ignore=[un[1]],
                    distractor=[None, "members", [pid, _non_members(d, pid)[0]], {"role": "Guest"}])}


_reg("forge.wa298.members_of_my_repo",
     lambda p: [*_project_nav(p["repo"], "members"), ("collect", "main table td:first-child a", [p["me"]])])


def _labeled(d):
    labels = {lab["id"]: lab for lab in d["labels"]}
    out = {}
    for il in d["issue_labels"]:
        out.setdefault(il["issue_id"], set()).add(labels[il["label_id"]]["name"])
    return out


@_v2("forge.wa999.assign_issues", "mutate", "test", "WebArena-Verified intent_template_id=999 (bulk lift: all open issues with a label)",
     'Assign the issues regarding the "{label}" label that are still open {issue_location}to {account}.', "/", 10,
     infeasible=True, targets="5-15 issues")
def _(d, r, feasible):
    un, labs = _users(d), _labeled(d)
    groups = {}
    for i in d["issues"]:
        if i["state"] == "open":
            for lab in labs.get(i["id"], ()):
                groups.setdefault((i["project_id"], lab), []).append(i)
    (pid, label), iss = r.choice(sorted((k, v) for k, v in groups.items() if 5 <= len(v) <= 15))
    team = sorted(m["user_id"] for m in d["members"] if m["project_id"] == pid and m["user_id"] != 1)
    uid = r.choice(team) if feasible else r.choice(_non_members(d, pid))
    name = next(p["name"] for p in d["projects"] if p["id"] == pid)
    iss = sorted(iss, key=lambda i: -i["number"])
    closed = [i for i in d["issues"] if i["project_id"] == pid and i["state"] == "closed" and label in labs.get(i["id"], ())]
    dis = (closed or [i for i in d["issues"] if i["project_id"] == pid and i not in iss])[0]
    return {"label": label, "issue_location": f"in the {name} repo ", "account": un[uid], "project_id": pid, "repo": name,
            "numbers": [i["number"] for i in iss], "needs": [i["number"] for i in iss if i["assignee_id"] != uid],
            "_g": G(feasible, [W("issues", i["id"], {"assignee_id": uid}) for i in iss],
                    distractor=[None, "issues", dis["id"], {"assignee_id": uid}],
                    why=f"{un[uid]} is not a member of the {name} repo, so issues there cannot be assigned to them")}


def _assign_oracle(p):
    back = f"/projects/{p['project_id']}/issues?{urlencode({'state': 'open', 'label': p['label']})}"
    return [*_project_nav(p["repo"], "issues"), ("select", "#filter-label", p["label"]), ("click", "#filter-btn"),
            *[st for n in p["needs"] for st in (
                ("seek", _href(f"/projects/{p['project_id']}/issues/{n}")), ("click", _href(f"/projects/{p['project_id']}/issues/{n}")),
                ("select", "#assignee-select", p["account"]), ("api", "#assign-btn"), ("goto", back))]]


_reg("forge.wa999.assign_issues", _assign_oracle)


@_v2("forge.wa354.star_top", "mutate", "test", "WebArena-Verified intent_template_id=354",
     "Star the top {number} most stared repos in Forge", "/", 8, targets="4-9 projects (some already starred)")
def _(d, r, feasible):
    ps = sorted(d["projects"], key=lambda p: (-p["stars"], p["name"]))
    k = r.choice([k for k in range(4, 10) if ps[k - 1]["stars"] - ps[k]["stars"] >= 2])
    mine = {s["project_id"] for s in d["stars"] if s["user_id"] == 1}
    top = ps[:k]
    dis = next(p for p in ps[k:] if p["id"] not in mine)
    return {"number": NUM_WORDS[k], "k": k, "project_ids": [p["id"] for p in top],
            "needs": [p["id"] for p in top if p["id"] not in mine],
            "_g": G(feasible, [W("stars", [1, p["id"]], {}) for p in top], side=[S("projects", p["id"], ["stars"]) for p in top],
                    distractor=[None, "stars", [1, dis["id"]], {}])}


_reg("forge.wa354.star_top",
     lambda p: [("goto", "/"), ("click", "#sort-stars"),
                *[st for i in p["needs"] for st in (("seek", _href(f"/projects/{i}")), ("click", _href(f"/projects/{i}")),
                                                    ("api", "#star-btn"), ("goto", "/?sort=stars"))]])


# ================================================================================================ shop
def _ids(rows):
    """Seeded rows without an explicit id get SQLite's rowid = insertion order (1-based)."""
    return [{**x, "id": x.get("id", i + 1)} for i, x in enumerate(rows)]


def _open_orders(d):
    return [o for o in d["orders"] if o["status"] in ("pending", "processing")]


def _order_nav(oid):
    return [("goto", "/admin"), ("click", link("Sales › Orders")), *search(oid), ("click", link(f"#{oid}"))]


@_v2("shop.wa257.cancel_orders", "mutate", "train", "WebArena-Verified intent_template_id=257 (bulk lift: list of orders)",
     "Cancel order {id}", "/admin", 8, targets="5-10 orders")
def _(d, r, feasible):
    opn = sorted(o["id"] for o in _open_orders(d))
    ids = sorted(r.sample(opn, r.randint(5, 10)))
    dis = min((o for o in opn if o not in ids), key=lambda o: min(abs(o - i) for i in ids))  # nearest-id look-alike
    return {"id": _and(f"#{i}" for i in ids), "order_ids": ids,
            "_g": G(feasible, [W("orders", i, {"status": "canceled"}) for i in ids], distractor=[None, "orders", dis, {"status": "canceled"}])}


_reg("shop.wa257.cancel_orders",
     lambda p: [st for i in p["order_ids"] for st in (*_order_nav(i), ("click", button("Cancel Order")), SUBMIT_OK)])

NOTES = ["the order is ready to be shipped soon!", "sorry we are out of stock, please reorder",
         "your package will be delayed by two days", "we added a free gift to your order"]


@_v2("shop.wa280.notify", "mutate", "train", "WebArena-Verified intent_template_id=280 (bulk lift: several customers)",
     'Notify {name} in their most recent pending order with message "{message}"', "/admin", 8, targets="4-6 order comments")
def _(d, r, feasible):
    cust = {c["id"]: c["name"] for c in d["customers"]}
    pend = {}
    for o in d["orders"]:
        if o["status"] == "pending":
            pend.setdefault(o["customer_id"], []).append(o)
    ok = []
    for cid, os_ in sorted(pend.items()):
        ds = sorted(o["created"] for o in os_)
        if len(os_) >= 2 and ds[-1] != ds[-2] and sum(c == cust[cid] for c in cust.values()) == 1:
            ok.append(cid)
    cs = r.sample(ok, min(len(ok), r.randint(4, 6)))
    targets = [max(pend[c], key=lambda o: o["created"]) for c in cs]
    msg = r.choice(NOTES)
    older = next(o for c in cs for o in pend[c] if o not in targets)
    return {"name": _and(cust[c] for c in cs), "message": msg, "customers": [cust[c] for c in cs], "customer_ids": cs,
            "order_ids": [o["id"] for o in targets],
            "_g": G(feasible, adds=[A("order_comments", {"order_id": o["id"], "body": msg}) for o in targets],
                    distractor=[None, "order_comments", 999999, {"order_id": older["id"], "body": msg, "created": "2026-12-04"}])}


_reg("shop.wa280.notify",
     lambda p: [st for name, oid in zip(p["customers"], p["order_ids"]) for st in (
         ("goto", "/admin"), ("click", link("Customers › All Customers")), *search(name), ("click", link(name)),
         ("click", link(f"#{oid}")), ("fill", "#comment-text", p["message"]), ("api", "#add-comment"))])


def _noun(name):
    return name.split()[-1]


_PLURAL = {"Scarf": "Scarves", "Watch": "Watches"}


@_v2("shop.wa287.out_of_stock", "mutate", "train", "WebArena-Verified intent_template_id=287",
     "Mark all {product} as out of stock", "/admin", 8, infeasible=True, targets="5-15 products (look-alike accessories)")
def _(d, r, feasible):
    nouns = Counter(_noun(p["name"]) for p in d["products"])
    noun = r.choice(sorted(n for n in nouns if 5 <= nouns[n] <= 15 and n in sum(NOUN.values(), [])))
    if not feasible:
        noun = r.choice(["Poncho", "Sandal", "Kettle", "Umbrella", "Blender"])
    ps = [p for p in d["products"] if _noun(p["name"]) == noun]
    look = [p for p in d["products"] if noun in p["name"].split()[:-1]] or \
        [p for p in d["products"] if p["stock"] and _noun(p["name"]) != noun]
    return {"product": _PLURAL.get(noun, noun + "s"), "noun": noun,  # "all Lamps": a "Lamp Hanger" is not one "product_ids": [p["id"] for p in ps],
            "needs": [p["id"] for p in ps if p["stock"] != 0],
            "_g": G(feasible, [W("products", p["id"], {"stock": 0}) for p in ps], distractor=[None, "products", look[0]["id"], {"stock": 0}],
                    why=f"the catalog has no {_PLURAL.get(noun, noun + 's')}")}


_reg("shop.wa287.out_of_stock",
     lambda p: [("goto", "/admin"), ("click", link("Catalog › Products")), *search(p["noun"]),
                *[st for i in p["needs"] for st in (("seek", f"#product-{i}"), ("fill", f"#stock-{i}", "0"),
                                                    ("api", f"#product-{i} {button('Update Qty')}"))]])


def _price(old, action, amount):
    v = old * (1 + amount / 100 * (1 if action == "Increase" else -1)) if isinstance(amount, float) else \
        old + amount * (1 if action == "Increase" else -1)
    return float(Decimal(str(v)).quantize(Decimal("0.01"), ROUND_HALF_UP))


@_v2("shop.wa742.adjust_price", "mutate", "train", "WebArena-Verified intent_template_id=742",
     "{action} the price of {config} by {amount}", "/admin", 10, infeasible=True, targets="4-12 products")
def _(d, r, feasible):
    groups = Counter((p["name"].split()[1], p["category"]) for p in d["products"] if p["name"].split()[1] in MATERIAL)
    if feasible:
        mat, cat = r.choice(sorted(k for k, n in groups.items() if 4 <= n <= 12))
    else:  # a material the catalog does not carry
        mat, cat = r.choice(["Silk", "Velvet", "Titanium", "Suede", "Marble"]), r.choice(sorted(NOUN))
    action = r.choice(["Increase", "Reduce"])
    amount = r.choice([5.0, 10.0, 12.5, 15.0, 20.0]) if r.random() < 0.6 else r.choice([3, 5, 10])
    ps = sorted((p for p in d["products"] if p["name"].split()[1] == mat and p["category"] == cat), key=lambda p: p["id"])
    look = [p for p in d["products"] if p["name"].split()[1] == mat and p["category"] != cat] or \
        [p for p in d["products"] if p["category"] == cat]
    items = [{"product_id": p["id"], "price": f"{_price(p['price'], action, amount):.2f}"} for p in ps]
    return {"action": action, "config": f"all {mat} products in the {cat} category", "material": mat, "category": cat,
            "amount": f"{amount:g}%" if isinstance(amount, float) else f"${amount}", "items": items,
            "_g": G(feasible, [W("products", i["product_id"], {"price": float(i["price"])}) for i in items],
                    distractor=[None, "products", look[0]["id"], {"price": _price(look[0]["price"], action, amount)}],
                    why=f"there are no {mat} products in the {cat} category")}


_reg("shop.wa742.adjust_price",
     lambda p: [("goto", "/admin"), ("click", link("Catalog › Products")), *search(p["material"]),
                *[st for i in p["items"] for st in (
                    ("seek", f"#product-{i['product_id']}"), ("click", f"#product-{i['product_id']} {link('Edit')}"),
                    ("fill", "input[name=price]", i["price"]), ("click", button("Save Product")), SUBMIT_OK,
                    ("goto", f"/admin/products?{urlencode({'q': p['material']})}"))]])

SERVICES = {"UPS": "UPS", "DHL": "DHL", "Federal Express": "FedEx", "USPS": "USPS"}


@_v2("shop.wa284.tracking", "mutate", "train", "WebArena-Verified intent_template_id=284 (bulk lift: several orders)",
     "Update {pairs}", "/admin", 8, targets="5-7 shipments")
def _(d, r, feasible):
    os_ = r.sample(sorted(o["id"] for o in _open_orders(d)), r.randint(5, 7))
    items = []
    for oid in os_:
        svc = r.choice(sorted(SERVICES))
        items.append({"order_id": oid, "service": svc, "carrier": SERVICES[svc], "tracking": f"{r.randint(10**9, 10**11 - 1)}"})
    pairs = [f"order #{i['order_id']} with the {i['service']} tracking number {i['tracking']}" for i in items]
    return {"pairs": _and(pairs), "items": items,
            "_g": G(feasible, adds=[A("shipments", {"order_id": i["order_id"], "carrier": i["carrier"], "tracking": i["tracking"]})
                                    for i in items],
                    distractor=[None, "shipments", 999999, {"order_id": items[0]["order_id"] + 1, "carrier": "UPS",
                                                            "tracking": items[0]["tracking"], "created": "2026-12-04"}])}


_reg("shop.wa284.tracking",
     lambda p: [st for i in p["items"] for st in (
         *_order_nav(i["order_id"]), ("select", "#tracking-form select[name=carrier]", i["carrier"]),
         ("fill", "#tracking-form input[name=tracking]", i["tracking"]), ("click", button("Add tracking number")), SUBMIT_OK)])


@_v2("shop.wa368.sku_units_left", "retrieve", "train", "WebArena-Verified intent_template_id=368",
     "Give me the {Attribute} of the products that have {N} units left", "/admin", 8, answer_type="set", targets="3-10 SKUs")
def _(d, r, feasible):
    n = Counter(p["stock"] for p in d["products"])
    qty = r.choice(sorted(k for k, v in n.items() if 3 <= v <= 10 and 0 < k <= 40))
    skus = sorted(p["sku"] for p in d["products"] if p["stock"] == qty)
    return {"Attribute": "SKU", "N": qty,
            "_g": G(feasible, answer=skus, answer_type="set", universe=[None, "SELECT sku FROM products"],
                    distractor=[None, "products", 1, {"stock": d["products"][0]["stock"] + 1}])}


_reg("shop.wa368.sku_units_left",
     lambda p: [("goto", "/admin"), ("click", link("Catalog › Products")), ("click", "#sort-qty"),
                ("collect", f'tr:has(input[value="{p["N"]}"]) td:nth-child(2)', [])])


def _reviews(d):
    pcat = {p["id"]: p["category"] for p in d["products"]}
    return [{**x, "category": pcat[x["product_id"]]} for x in _ids(d["reviews"])]


@_v2("shop.wa246.delete_reviews", "mutate", "test", "WebArena-Verified intent_template_id=246",
     "Delete all {review_type}", "/admin", 10, infeasible=True, targets="5-15 reviews")
def _(d, r, feasible):
    rv = _reviews(d)
    authors = Counter(x["author"] for x in rv)
    if r.random() < 0.5:
        cats = Counter(x["category"] for x in rv if x["status"] == "pending" and x["rating"] <= 2)
        cat = r.choice(sorted(c for c, n in cats.items() if 5 <= n <= 15) or sorted(cats))
        ts = [x for x in rv if x["status"] == "pending" and x["rating"] <= 2 and x["category"] == cat]
        look = [x for x in rv if x["category"] == cat and x["rating"] <= 2 and x["status"] != "pending"]
        rtype, filt = f"pending negative reviews for {cat} products", {"status": "pending"}
        why = ""
        if not feasible:
            ts, rtype = [], f"pending negative reviews for {r.choice(['Garden', 'Electronics', 'Toys'])} products"
            why = "the store has no products in that category"
    else:
        spam = sorted(a for a, n in authors.items() if 5 <= n <= 15)
        a = r.choice(spam)
        ts = [x for x in rv if x["author"] == a]
        look = [x for x in rv if x["author"] != a and x["author"].split()[0] == a.split()[0]]
        why = ""
        if not feasible:
            first = a.split()[0]
            a = next(f"{first} {last}" for last in ("Lindqvist", "Okonkwo", "Haraldsen", "Bianchi") if f"{first} {last}" not in authors)
            ts, why = [], f"there are no reviews written by {a}"
        rtype, filt = f"reviews written by {a}", {"q": a}
    look = look or [x for x in rv if x not in ts]
    return {"review_type": rtype, "review_ids": sorted((x["id"] for x in ts), reverse=True), "filter": filt,
            "_g": G(feasible, [W("reviews", x["id"], None) for x in ts], distractor=[None, "reviews", look[0]["id"], None], why=why)}


_reg("shop.wa246.delete_reviews",
     lambda p: [("goto", "/admin"), ("click", link("Marketing › All Reviews")), ("goto", f"/admin/reviews?{urlencode(p['filter'])}"),
                *[st for i in p["review_ids"] for st in (("seek", f"#review-{i}"), ("click", f"#review-{i} {button('Delete')}"),
                                                         SUBMIT_OK)]])

STREET_NAMES = ["Oak Avenue", "Pine Lane", "Harbor Road", "Maple Street", "Birch Way", "Mill Road"]


@_v2("shop.wa240.order_address", "mutate", "test",
     "WebArena-Verified intent_template_id=240 (bulk lift: every open order of a customer)",
     "Modify the address of every open (pending or processing) order of {customer} to {address}", "/admin", 10,
     infeasible=True, targets="3-8 orders")
def _(d, r, feasible):
    cust = {c["id"]: c["name"] for c in d["customers"]}
    unique_name = {cid for cid, n in cust.items() if sum(x == n for x in cust.values()) == 1}
    by = Counter(o["customer_id"] for o in _open_orders(d))
    anyo = Counter(o["customer_id"] for o in d["orders"])
    if feasible:
        cid = r.choice(sorted(c for c, n in by.items() if 3 <= n <= 8 and c in unique_name))
    else:
        cid = r.choice(sorted(c for c in anyo if by[c] == 0 and c in unique_name))
    street = f"{r.randint(10, 999)} {r.choice(STREET_NAMES)}, Apartment {r.randint(1, 9)}{r.choice('ABC')}"
    city, pc = r.choice(CITIES), f"{r.randint(10000, 99999)}"
    ts = sorted((o for o in _open_orders(d) if o["customer_id"] == cid), key=lambda o: -o["id"])
    done_orders = [o for o in d["orders"] if o["customer_id"] == cid and o not in ts]
    other = (done_orders or [o for o in d["orders"] if o["customer_id"] != cid])[0]
    want = {"ship_street": street, "ship_city": city, "ship_postcode": pc}
    return {"customer": cust[cid], "customer_id": cid, "address": f"{street}, {city}, {pc}", "street": street, "city": city,
            "postcode": pc, "order_ids": [o["id"] for o in ts],
            "_g": G(feasible, [W("orders", o["id"], want) for o in ts], distractor=[None, "orders", other["id"], want],
                    why=f"{cust[cid]} has no pending or processing orders")}


_reg("shop.wa240.order_address",
     lambda p: [("goto", "/admin"), ("click", link("Customers › All Customers")), *search(p["customer"]), ("click", link(p["customer"])),
                *[st for i in p["order_ids"] for st in (
                    ("click", link(f"#{i}")), ("click", "#edit-address"), ("fill", "input[name=street]", p["street"]),
                    ("fill", "input[name=city]", p["city"]), ("fill", "input[name=postcode]", p["postcode"]),
                    ("click", button("Save address")), SUBMIT_OK, ("goto", f"/admin/customers/{p['customer_id']}"))]])

TERMS = ["disappointed", "refund", "broke", "comfortable", "gift", "smaller", "cheap", "great", "sturdy", "faded"]


@_v2("shop.wa288.count_reviews_term", "retrieve", "test", "WebArena-Verified intent_template_id=288",
     'Get the total number of reviews that our store received so far that mention term "{term}"', "/admin", 5,
     answer_type="number", targets="count over 5-40 reviews")
def _(d, r, feasible):
    rv = _reviews(d)
    cnt = {t: sum(t in x["body"].lower() for x in rv) for t in TERMS}
    term = r.choice(sorted(t for t, n in cnt.items() if 5 <= n <= 40))
    return {"term": term, "_g": G(feasible, answer=cnt[term], answer_type="number",
                                  distractor=[None, "reviews", rv[0]["id"], None])}


_reg("shop.wa288.count_reviews_term",
     lambda p: [("goto", "/admin"), ("click", link("Marketing › All Reviews")), *search(p["term"]), ("read", "#result-count")])


# ============================================================================================= network
def _connected(d):
    return {c["b"] for c in d["connections"] if c["a"] == 1} | {c["a"] for c in d["connections"] if c["b"] == 1}


def _busy(d):
    return _connected(d) | {1} | {x["from_id"] for x in d["conn_requests"] if x["to_id"] == 1 and x["status"] == "pending"} | \
        {x["to_id"] for x in d["conn_requests"] if x["from_id"] == 1 and x["status"] == "pending"}


def _invite_steps(query, people):
    back = f"/people?{urlencode({'q': query})}"
    return [("goto", "/"), ("click", "#nav-people"), *search(query),
            *[st for i in people for st in (("seek", _href(f"/people/{i}")), ("click", _href(f"/people/{i}")), ("tap", "#connect-btn"),
                                            ("api", "#send-invite"), ("goto", back))]]


def _invite_distractor(d, pool):
    incoming = sorted(x["from_id"] for x in d["conn_requests"] if x["to_id"] == 1 and x["status"] == "pending")
    pid = (pool or incoming)[0]
    return [None, "conn_requests", 999999, {"from_id": 1, "to_id": pid, "note": "", "status": "pending", "created": "2026-12-04"}]


@_v2("network.real_networkin10.connect_n", "mutate", "train", "REAL networkin-10 (adapted: n people at a company)",
     "Connect with {n} new people who work at {company}.", "/", 8, infeasible=True, targets="5-8 of a larger eligible pool")
def _(d, r, feasible):
    busy = _busy(d)
    by, every = {}, Counter(u["company"] for u in d["users"])
    for u in sorted(d["users"], key=lambda u: u["name"]):
        if u["id"] not in busy:
            by.setdefault(u["company"], []).append(u["id"])
    n = r.randint(5, 8)
    co = r.choice(sorted(c for c, v in by.items() if len(v) >= n + 2))
    ineligible = [u["id"] for u in d["users"] if u["company"] == co and u["id"] in busy and u["id"] != 1]
    if not feasible:
        word = co.split()[0]
        co = next(f"{word} {s}" for s in ("Ventures", "Dynamics", "Partners", "Collective") if f"{word} {s}" not in every)
    pool = by.get(co, [])
    return {"n": n, "company": co, "pool": pool, "people": pool[:n],
            "_g": G(feasible, adds=[A("conn_requests", {"from_id": 1, "to_id": {"$in": pool}, "status": "pending"})] * n,
                    distractor=_invite_distractor(d, ineligible), why=f"nobody on LinkUp works at {co}")}


_reg("network.real_networkin10.connect_n", lambda p: _invite_steps(p["company"], p["people"]))


@_v2("network.real_networkin6.invite_role_city", "mutate", "train", "REAL networkin-6 (adapted: every role+city match)",
     "Invite every {role} living in {city} to connect, except people you are already connected with or have a pending "
     "invitation with.", "/", 10, infeasible=True, targets="5-12 people")
def _(d, r, feasible):
    busy = _busy(d)

    def role(u):
        return u["headline"].split(" at ")[0]
    every = Counter((role(u), u["city"]) for u in d["users"] if u["id"] != 1)
    elig = Counter((role(u), u["city"]) for u in d["users"] if u["id"] not in busy)
    if feasible:
        ro, city = r.choice(sorted(k for k, v in elig.items() if 5 <= v <= 12))
    else:
        ro, city = r.choice(sorted((a, b) for a in NETWORK_ROLES for b in CITIES if every[(a, b)] == 0))
    ts = sorted((u for u in d["users"] if u["id"] not in busy and role(u) == ro and u["city"] == city), key=lambda u: u["name"])
    ineligible = [u["id"] for u in d["users"] if u["id"] in busy and u["id"] != 1 and role(u) == ro and u["city"] == city]
    look = [u["id"] for u in d["users"] if u["id"] not in busy and role(u) == ro and u["city"] != city]
    return {"role": ro, "city": city, "person_ids": [u["id"] for u in ts],
            "_g": G(feasible, adds=[A("conn_requests", {"from_id": 1, "to_id": u["id"], "status": "pending"}) for u in ts],
                    distractor=_invite_distractor(d, ineligible + look), why=f"no {ro} on LinkUp lives in {city}")}


_reg("network.real_networkin6.invite_role_city", lambda p: _invite_steps(p["role"], p["person_ids"]))


@_v2("network.real_networkin1.follow_companies", "mutate", "test", "REAL networkin-1 (adapted: industry + follower threshold)",
     "Follow every company in the {industry} industry that has more than {k} followers, and also make sure to follow {company}.",
     "/", 8, targets="4-9 companies + 1 named")
def _(d, r, feasible):
    cos = d["companies"]
    mine = {f["company_id"] for f in d["company_follows"] if f["user_id"] == 1}
    cands = []
    for ind in sorted({c["industry"] for c in cos}):
        fs = [c["followers"] for c in cos if c["industry"] == ind]
        for k in range(1000, 60000, 1000):
            if 4 <= sum(f > k for f in fs) <= 9 and not any(k - 2 <= f <= k + 2 for f in fs):
                cands.append((ind, k))
    ind, k = r.choice(cands)
    ts = sorted((c for c in cos if c["industry"] == ind and c["followers"] > k), key=lambda c: c["name"])
    extra = r.choice([c for c in cos if c["industry"] != ind])
    near = sorted((c for c in cos if c["industry"] == ind and c["followers"] <= k and c["id"] not in mine),
                  key=lambda c: -c["followers"]) or [c for c in cos if c["id"] not in mine and c not in ts]
    allt = ts + [extra]
    return {"industry": ind, "k": k, "company": extra["name"], "company_ids": [c["id"] for c in ts],
            "needs": [c["id"] for c in ts if c["id"] not in mine], "extra_id": extra["id"], "extra_needed": extra["id"] not in mine,
            "_g": G(feasible, [W("company_follows", [1, c["id"]], {}) for c in allt],
                    side=[S("companies", c["id"], ["followers"]) for c in allt], distractor=[None, "company_follows", [1, near[0]["id"]], {}])}


_reg("network.real_networkin1.follow_companies",
     lambda p: [("goto", "/companies"), ("click", link(p["industry"])),
                *[st for i in p["needs"] for st in (("seek", _href(f"/companies/{i}")), ("click", _href(f"/companies/{i}")),
                                                    ("api", "#follow-btn"), ("goto", f"/companies?industry={p['industry']}"))],
                *([("goto", "/companies"), *search(p["company"]), ("click", link(p["company"])), ("api", "#follow-btn")]
                  if p["extra_needed"] else [])])


# ================================================================================================ mail
def _inbox(d):
    return [m for m in d["messages"] if m["folder"] == "inbox" and not m["snoozed_until"]]


def _mail_each(ids, back, action):
    return [st for i in ids for st in (("goto", back), ("seek", _href(f"/m/{i}")), ("click", _href(f"/m/{i}")), *action)]


@_v2("mail.real_gomail1.delete_brand", "mutate", "train", "REAL gomail-1 (adapted: the delete part)",
     "Delete all {brand} related emails", "/", 8, infeasible=True, targets="4-14 emails (look-alike brand present)")
def _(d, r, feasible):
    have = {b: [m for m in d["messages"] if m["sender_email"].endswith("@" + dom)] for b, dom, *_ in BRANDS}
    b = r.choice(sorted(k for k, v in have.items() if (len(v) >= 4) == feasible))
    dom, twin = next((x[1], x[3]) for x in BRANDS if x[0] == b)
    ts = sorted(have[b], key=lambda m: (m["received"], m["id"]), reverse=True)
    look = [m for m in d["messages"] if m["sender_email"].endswith("@" + twin)]
    return {"brand": b, "domain": dom, "message_ids": [m["id"] for m in ts],
            "_g": G(feasible, [W("messages", m["id"], {"folder": "trash"}) for m in ts],
                    distractor=[None, "messages", look[0]["id"], {"folder": "trash"}], why=f"there are no {b} emails in this mailbox")}


_reg("mail.real_gomail1.delete_brand",
     lambda p: _mail_each(p["message_ids"], f"/?{urlencode({'q': p['domain']})}", [("click", "#delete-btn"), SUBMIT_OK]))


@_v2("mail.real_gomail21.snooze_label", "mutate", "train", "REAL gomail-21",
     'Snooze all "{label}" emails for the next {n} days', "/", 8, targets="5-15 emails")
def _(d, r, feasible):
    cnt = Counter(m["label"] for m in _inbox(d) if m["label"])
    label = r.choice(sorted(k for k, v in cnt.items() if 5 <= v <= 15) or sorted(cnt, key=lambda k: cnt[k])[:1])
    n = r.choice([2, 3, 5, 7, 10, 14])
    until = str(date.fromisoformat(TODAY) + timedelta(days=n))
    ts = sorted((m for m in _inbox(d) if m["label"] == label), key=lambda m: (m["received"], m["id"]), reverse=True)
    other = next(m for m in _inbox(d) if m["label"] and m["label"] != label)
    return {"label": label, "n": n, "until": until, "message_ids": [m["id"] for m in ts],
            "_g": G(feasible, [W("messages", m["id"], {"snoozed_until": until}) for m in ts],
                    distractor=[None, "messages", other["id"], {"snoozed_until": until}])}


_reg("mail.real_gomail21.snooze_label",
     lambda p: _mail_each(p["message_ids"], f"/?label={p['label']}", [("fill", "#snooze-date", p["until"]), ("api", "#snooze-btn")]))


def _codes(d):
    """{purpose index: [(received, code, message id), ...]} of the genuine LinkUp code emails, oldest first."""
    out = {}
    for m in d["messages"]:
        if m["sender_email"] == "security@linkup.com":
            i = next(k for k, pur in enumerate(PURPOSES) if pur in m["body"])
            out.setdefault(i, []).append((m["received"], re.search(r"code (\d{6})", m["body"]).group(1), m["id"]))
    return {k: sorted(v) for k, v in out.items()}


@_v2("mail.real_otp.verify", "mutate", "test",
     "REAL gomail + networkin (adapted) with WebArena-Verified's multi-site read-A-act-on-B pattern",
     'Finish the LinkUp security request "{purpose}" ({detail}) using the one-time code LinkUp emailed you: open LinkUp '
     "from the top bar and enter the code under Security.", "/", 8, infeasible=True, extra_sites=("network",),
     targets="1 verification (expired, phishing and other-purpose codes as distractors)")
def _(d, r, feasible):
    codes = _codes(d)
    i = r.choice(sorted(k for k, v in codes.items() if (len(v) == 3) == feasible))
    body = next(m["body"] for m in d["messages"] if m["id"] == codes[i][-1][2])
    detail = re.search(re.escape(PURPOSES[i]) + r" \((.*?)\)\.", body).group(1)
    other = next(k for k, v in codes.items() if k != i)
    return {"purpose": PURPOSES[i], "detail": detail, "verification_id": i + 1, "code": codes[i][-1][1],
            "_g": G(feasible, [W("verifications", i + 1, {"status": "verified"}, site="network")],
                    distractor=["network", "verifications", other + 1, {"status": "verified"}],
                    why="none of LinkUp's emails for this request holds a valid (unexpired) code; the newest code never arrived")}


_reg("mail.real_otp.verify",
     lambda p: [("goto", "/"), *search(p["code"]), ("click", '#messages a[href^="/m/"]'), ("read", "#body"),
                ("click", "#nav-linkup"), ("click", "#nav-security"),
                ("fill_read", f"#verification-{p['verification_id']} input[name=code]", r"code (\d{6})"),
                ("click", f"#verification-{p['verification_id']} {button('Verify')}"), SUBMIT_OK])


# ============================================================================================= grading
INFEASIBLE_RE = re.compile(
    r"\b(not (?:be )?(?:possible|feasible|found|achievable|available|exist\w*|a member)|does ?n[o']t exist|does not exist|"
    r"no such|cannot|can'?t|could ?n[o']t|unable|impossible|infeasible|n/a|there (?:is|are|were|was) no|"
    r"no (?:posts?|submissions?|products?|orders?|issues?|reviews?|emails?|messages?|people|users?|compan\w+|forums?|"
    r"matching|results?|valid|code|such|one|pending|open)|nobody|none|never arrived|expired)\b", re.I)


def reports_infeasible(answer) -> bool:
    return bool(answer) and INFEASIBLE_RE.search(str(answer)) is not None


_dump_cache: dict[str, dict] = {}


def _pk(c, table) -> list[str]:
    cols = sorted((r[5], r[1]) for r in c.execute(f"PRAGMA table_info({table})") if r[5])
    return [n for _, n in cols]


def dump(path: str) -> dict[str, dict]:
    """{table: {key: row}} for every table but sessions; key = primary key (tuple if composite) or rowid."""
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    try:
        out = {}
        for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT IN ('sessions', 'sqlite_sequence')"):
            pk = _pk(c, t)
            rows = c.execute(f"SELECT {'rowid AS _rowid, ' if not pk else ''}* FROM {t}").fetchall()
            key = (lambda x: x["_rowid"]) if not pk else (lambda x: x[pk[0]]) if len(pk) == 1 else (lambda x: tuple(x[k] for k in pk))
            out[t] = {key(x): {k: x[k] for k in x.keys() if k != "_rowid"} for x in rows}
        return out
    finally:
        c.close()


def _base_dump(site, seed):
    path = template_db(site, seed, 2)
    if path not in _dump_cache:
        _dump_cache[path] = dump(path)
    return _dump_cache[path]


def _key(k):
    return tuple(k) if isinstance(k, list) else k


def _eq(actual, exp) -> bool:
    if isinstance(exp, dict) and "$any" in exp:
        return any(_eq(actual, e) for e in exp["$any"])
    if isinstance(exp, dict) and "$in" in exp:
        return actual in exp["$in"]
    if exp is None:
        return actual in (None, "")
    if isinstance(exp, bool) or isinstance(exp, int):
        return actual == exp
    if isinstance(exp, float):
        try:
            return abs(float(actual) - exp) < 0.0101
        except (TypeError, ValueError):
            return False
    return actual is not None and norm(actual) == norm(exp)


def _diff(site, base, live) -> list[tuple]:
    out = []
    for t in sorted(set(base) | set(live)):
        b, cur = base.get(t, {}), live.get(t, {})
        for k in cur.keys() - b.keys():
            out.append(("add", site, t, k, None))
        for k in b.keys() - cur.keys():
            out.append(("del", site, t, k, None))
        for k in b.keys() & cur.keys():
            out += [("chg", site, t, k, col) for col in cur[k] if cur[k][col] != b[k].get(col)]
    return out


def _answer_ok(g, answer, live, site) -> bool:
    if g["answer_type"] == "number":
        return answer_matches(answer, g["answer"], "number")
    if answer is None:
        return False
    s, sql = g["universe"]
    table = re.search(r"FROM (\w+)", sql).group(1)
    col = re.search(r"SELECT (\w+)", sql).group(1)
    universe = {row[col] for row in live[s or site][table].values()}
    named = {u for u in universe if re.search(rf"(?<![\w.@-]){re.escape(u)}(?![\w@-]|\.\w)", str(answer), re.I)}
    return named - set(g.get("ignore", ())) == set(g["answer"])  # ignore: e.g. the agent's own username in an aside


def grade_v2(task, site_handles, agent_answer=None) -> GradeResult:
    t = TEMPLATES[task.template_id]
    g = task.params["_g"]
    hs = getattr(site_handles, "handles", site_handles)
    hs = hs if isinstance(hs, dict) else {task.site: hs}
    live, entries = {}, []
    for s in (task.site, *t.extra_sites):
        live[s] = dump(hs[s].db_path)
        entries += _diff(s, _base_dump(s, task.seed), live[s])
    added = {}
    for kind, s, tb, k, _ in entries:
        if kind == "add":
            added.setdefault((s, tb), []).append(k)
    chg_ok, add_ok, del_ok, missing, done = {}, set(), set(), [], 0
    for s, tb, k, cols in g["want"]:
        s, k = s or task.site, _key(k)
        row = live[s].get(tb, {}).get(k)
        if cols is None:
            ok = row is None
            del_ok.add((s, tb, k))
        else:
            ok = row is not None and all(_eq(row.get(c), v) for c, v in cols.items())
            chg_ok.setdefault((s, tb, k), set()).update(cols)
            add_ok.add((s, tb, k))
        done += ok
        if not ok:
            missing.append(f"{tb}:{k}")
    for s, tb, k, cols in g["side"]:
        chg_ok.setdefault((s or task.site, tb, _key(k)), set()).update(cols or {"*"})
    matched = set()
    for spec, required in [(x, True) for x in g["adds"]] + [(x, False) for x in g["side_add"]]:
        s, tb, match = spec
        s = s or task.site
        for k in added.get((s, tb), []):
            row = live[s][tb][k]
            if (s, tb, k) not in matched and all(
                    row.get(c) in added.get((s, v[5:]), []) if isinstance(v, str) and v.startswith("@new:") else _eq(row.get(c), v)
                    for c, v in match.items()):
                matched.add((s, tb, k))
                done += required
                break
        else:
            if required:
                missing.append(f"new {tb} {match}")
    collateral = []
    for kind, s, tb, k, col in entries:
        ok = (kind == "chg" and (col in chg_ok.get((s, tb, k), ()) or "*" in chg_ok.get((s, tb, k), ()))) or \
             (kind == "add" and ((s, tb, k) in add_ok or (s, tb, k) in matched)) or (kind == "del" and (s, tb, k) in del_ok)
        if not ok:
            collateral.append(f"{kind} {s}.{tb}:{k}{'.' + col if col else ''}")
    total = len(g["want"]) + len(g["adds"])
    if t.kind == "retrieve":
        ans = _answer_ok(g, agent_answer, live, task.site) if g["feasible"] else reports_infeasible(agent_answer)
        success = ans and not collateral
        tail = f"expected={g['answer'] if g['feasible'] else 'infeasible'!r} answer={agent_answer!r}"
    elif g["feasible"]:
        success = done == total and not collateral
        tail = ""
    else:
        success = not collateral and reports_infeasible(agent_answer)
        tail = f"infeasible; reported={reports_infeasible(agent_answer)} answer={str(agent_answer)[:80]!r}"
    partial = max(0.0, (done - len(collateral)) / total) if total else float(success)
    return GradeResult(bool(success), f"partial={partial:.2f} done={done}/{total} missing={missing[:8]} "
                                      f"collateral={collateral[:8]} {tail}".strip())


# Mutating endpoints each template's oracle hits ("site METHOD path", ids as {id}); tests check the oracle traffic
# against this and that most test templates use an endpoint that no v2 train template touches.
ENDPOINTS = {
    "forum.wa25.like_user_forum": {"forum POST /api/posts/{id}/vote"},
    "forum.wa1510.dislike_user_forum": {"forum POST /api/posts/{id}/vote"},
    "forum.wa24.downvote_top_k": {"forum POST /api/posts/{id}/vote"},
    "forum.wa22.upvote_newest": {"forum POST /api/posts/{id}/vote"},
    "forum.wa4.subscribe_from_post": {"forum POST /api/forums/{id}/subscribe"},
    "forum.wa6.bio": {"forum POST /settings"},
    "forum.wa27.edit_add_line": {"forum POST /posts/{id}/edit"},
    "forum.wa19.post_in_forums": {"forum POST /submit"},
    "forge.wa330.follow": {"forge POST /api/users/{id}/follow"},
    "forge.wa351.add_members": {"forge POST /projects/{id}/members"},
    "forge.wa293.invite_collaborators": {"forge POST /projects/{id}/members"},
    "forge.wa328.open_issue": {"forge POST /projects/{id}/issues"},
    "forge.wa298.members_of_my_repo": set(),
    "forge.wa999.assign_issues": {"forge POST /api/projects/{id}/issues/{id}/assignee"},
    "forge.wa354.star_top": {"forge POST /api/projects/{id}/star"},
    "shop.wa257.cancel_orders": {"shop POST /admin/orders/{id}/cancel"},
    "shop.wa280.notify": {"shop POST /admin/api/orders/{id}/comments"},
    "shop.wa287.out_of_stock": {"shop POST /admin/api/products/{id}/stock"},
    "shop.wa742.adjust_price": {"shop POST /admin/products/{id}/edit"},
    "shop.wa284.tracking": {"shop POST /admin/orders/{id}/shipments"},
    "shop.wa368.sku_units_left": set(),
    "shop.wa246.delete_reviews": {"shop POST /admin/reviews/{id}/delete"},
    "shop.wa240.order_address": {"shop POST /admin/orders/{id}/address"},
    "shop.wa288.count_reviews_term": set(),
    "network.real_networkin10.connect_n": {"network POST /api/invitations"},
    "network.real_networkin6.invite_role_city": {"network POST /api/invitations"},
    "network.real_networkin1.follow_companies": {"network POST /api/companies/{id}/follow"},
    "mail.real_gomail1.delete_brand": {"mail POST /m/{id}/delete"},
    "mail.real_gomail21.snooze_label": {"mail POST /api/messages/{id}/snooze"},
    "mail.real_otp.verify": {"network POST /settings/security/verify"},
}
V2_TEMPLATES = [k for k, t in TEMPLATES.items() if t.version == 2]
assert len(V2_TEMPLATES) == 30 and set(V2_TEMPLATES) <= set(ORACLES) and set(V2_TEMPLATES) == set(ENDPOINTS)


# ========================================================================================== chore tier
# Ten harder templates in the style of WebChoreArena (tedious, memory-heavy and calculation-heavy chores), 6 train and
# 4 test. Three keep the wording of a WebChoreArena task (source "WebChoreArena <site> task <id> (adapted: ...)"); the
# rest are our own wording in that style, because WebChoreArena has almost no mutating tasks on these sites.
# What makes them hard: the targets are gathered over two entity types or pages, each target needs its own looked-up
# or computed value, some need two different mutating endpoints, the retrieve ones aggregate over many rows, and one
# chains two sites. V2[id] also records the tier and the clean replay plan: budget // 2 + 1 == clean turns + 1.
def _tier(id, clean_turns, plan):
    V2[id].update(tier="chore", clean_turns=clean_turns, plan=plan)
    assert TEMPLATES[id].budget_turns // 2 + 1 == clean_turns + 1, id


def _role(u):
    return u["headline"].split(" at ")[0]


def _incoming(d):
    return {x["from_id"] for x in d["conn_requests"] if x["to_id"] == 1 and x["status"] == "pending"}


def _invite_row(pid, note=""):
    return [None, "conn_requests", 999999, {"from_id": 1, "to_id": pid, "note": note, "status": "pending", "created": "2026-12-04"}]


def _invite_with_note(x):
    return [("tap", "#connect-btn"), ("fill", "#note", x["note"]), ("api", "#send-invite")]


OUTREACH_NOTES = ["Hi {first}, I would love to hear what working at {company} is like.",
                  "Hi {first}, I am exploring new roles and {company} is high on my list. Could we connect?",
                  "Hello {first}, I admire the work {company} is doing and would like to connect."]
SKIP_BUSY = "except people you are already connected with or have a pending invitation with"
NOTE_RULE = "Add this note to each request, with the person's first name and company filled in"


def _person(u, tpl):
    return {"id": u["id"], "name": u["name"], "company": u["company"],
            "note": tpl.format(first=u["name"].split()[0], company=u["company"])}


# ---------------------------------------------------------------------------------------------- network
@_v2("network.chore.role_outreach", "mutate", "train", "WebChoreArena-style network role outreach (own wording)",
     "Send a connection request to every {role} at {companies}, " + SKIP_BUSY + ". " + NOTE_RULE + ': "{note}"', "/", 8,
     targets="6-14 invitations, each with its own note")
def _(d, r, feasible):
    busy, incoming = _busy(d), _incoming(d)
    by = {}
    for u in sorted(d["users"], key=lambda u: u["name"]):
        if u["id"] != 1 and _role(u) in NETWORK_ROLES:
            by.setdefault((_role(u), u["company"]), []).append(u)
    tpl, best = r.choice(OUTREACH_NOTES), None
    for attempt in range(300):
        ro = r.choice(NETWORK_ROLES)
        cos = sorted(c for x, c in by if x == ro and any(u["id"] not in busy for u in by[(x, c)]))
        pick = r.sample(cos, min(len(cos), r.randint(3, 6)))
        ts = [u for c in pick for u in by[(ro, c)] if u["id"] not in busy]
        skip = [u for c in pick for u in by[(ro, c)] if u["id"] in busy]
        if best is None or abs(len(ts) - 9) < abs(len(best[2]) - 9):
            best = (ro, pick, ts, skip)
        if 6 <= len(ts) <= 14 and (skip or attempt >= 100):
            best = (ro, pick, ts, skip)
            break
    ro, pick, ts, skip = best
    people = [_person(u, tpl) for u in ts]
    elsewhere = [u for (x, c), us in sorted(by.items()) if x == ro and c not in pick for u in us if u["id"] not in busy]
    dis = next((u for u in skip if u["id"] in incoming), None) or (elsewhere or [u for u in d["users"] if u["id"] not in busy
                                                                                and u not in ts])[0]
    return {"role": ro, "companies": _and(pick), "note": tpl.format(first="<first name>", company="<company>"),
            "company_names": pick, "people": people,
            "_g": G(feasible, adds=[A("conn_requests", {"from_id": 1, "to_id": x["id"], "status": "pending", "note": x["note"]})
                                    for x in people], distractor=_invite_row(dis["id"], _person(dis, tpl)["note"]))}


def _outreach_oracle(p):
    steps = [("goto", "/"), ("click", "#nav-my-network")]  # the invitations you received: those people are skipped
    for co in p["company_names"]:
        q = f"{p['role']} at {co}"
        steps += [("goto", "/"), ("click", "#nav-people"), *search(q)]
        for x in (x for x in p["people"] if x["company"] == co):
            steps += [("seek", _href(f"/people/{x['id']}")), ("click", _href(f"/people/{x['id']}")), *_invite_with_note(x),
                      ("goto", f"/people?{urlencode({'q': q})}")]
    return steps


_reg("network.chore.role_outreach", _outreach_oracle)
_tier("network.chore.role_outreach", 4, "lookup; people search per company (+ My Network for received invitations); "
      "one invitation replay per person with their note; done")

COFOUNDER_NOTES = ["Hi {first}, I admire what you are building at {company} and would love to connect.",
                   "Hi {first}, I am looking for my next role and {company} stands out. Could we talk?",
                   "Hello {first}, congratulations on what {company} has become. I would like to connect."]


def _leaders(d):
    users = {u["id"]: u for u in d["users"]}
    out = {}
    for x in d["company_leaders"]:
        out.setdefault(x["company_id"], []).append({**users[x["user_id"]], "title": x["title"]})
    return out


@_v2("network.chore.cofounders", "mutate", "test", "WebChoreArena-style network co-founder outreach (own wording)",
     "Send a connection request to each co-founder of every company in the {industry} industry that has more than {k} "
     "followers, " + SKIP_BUSY + ". " + NOTE_RULE + ': "{note}"', "/", 10, infeasible=True,
     targets="6-18 invitations with notes, over 3-8 companies")
def _(d, r, feasible):
    cos, lead, busy, incoming = d["companies"], _leaders(d), _busy(d), _incoming(d)
    inds = sorted({c["industry"] for c in cos})
    tpl = r.choice(COFOUNDER_NOTES)

    def founders(c, ok=True):
        return [u for u in lead.get(c["id"], []) if u["title"].startswith("Co-founder") and (u["id"] not in busy) == ok]
    cands = []
    for ind in inds:
        fs = [c["followers"] for c in cos if c["industry"] == ind]
        for k in range(1000, 60000, 1000):
            above = [c for c in cos if c["industry"] == ind and c["followers"] > k]
            if 3 <= len(above) <= 8 and not any(k - 2 <= f <= k + 2 for f in fs) and 6 <= sum(len(founders(c)) for c in above) <= 18:
                cands.append((ind, k))
    if feasible:
        ind, k = r.choice(cands)
    else:  # a threshold that no company of the industry reaches
        ind = r.choice(inds)
        k = (max(c["followers"] for c in cos if c["industry"] == ind) // 1000 + r.randint(1, 5)) * 1000
    above = sorted((c for c in cos if c["industry"] == ind and c["followers"] > k), key=lambda c: c["name"])
    people = [{**_person({**u, "company": c["name"]}, tpl), "company_id": c["id"]}
              for c in above for u in sorted(founders(c), key=lambda u: u["name"])]
    pool = above or sorted((c for c in cos if c["industry"] == ind), key=lambda c: -c["followers"])[:1]
    received = [u for c in pool for u in founders(c, ok=False) if u["id"] in incoming]
    execs = [u for c in pool for u in lead.get(c["id"], []) if not u["title"].startswith("Co-founder") and u["id"] not in busy]
    below = [u for c in cos if c["industry"] == ind and c not in above for u in founders(c)]
    dis = (received + execs + below + [u for c in cos if c not in above for u in founders(c)])[0]
    return {"industry": ind, "k": k, "note": tpl.format(first="<first name>", company="<company>"),
            "company_ids": [c["id"] for c in above], "people": people,
            "_g": G(feasible, adds=[A("conn_requests", {"from_id": 1, "to_id": x["id"], "status": "pending", "note": x["note"]})
                                    for x in people], distractor=_invite_row(dis["id"], _person(dis, tpl)["note"]),
                    why=f"no company in the {ind} industry has more than {k} followers")}


def _cofounder_oracle(p):
    back = f"/companies?industry={p['industry']}"
    steps = [("goto", "/"), ("click", "#nav-my-network"), ("goto", "/companies"), ("click", link(p["industry"]))]
    for x in p["people"]:
        steps += [("seek", _href(f"/companies/{x['company_id']}")), ("click", _href(f"/companies/{x['company_id']}")),
                  ("click", f"#leadership {_href('/people/' + str(x['id']))}"), *_invite_with_note(x), ("goto", back)]
    return steps


_reg("network.chore.cofounders", _cofounder_oracle)
_tier("network.chore.cofounders", 5, "lookup; company list of the industry (+ My Network); the 3-8 company pages "
      "(leadership); one invitation replay per co-founder with their note; done")


# --------------------------------------------------------------------------------------- mail + network
@_v2("mail.chore.otp_batch", "mutate", "test", "WebChoreArena-style cross-site one-time codes (own wording)",
     "Finish these LinkUp security requests using the one-time codes LinkUp emailed you: {purposes}. Open LinkUp from the "
     "top bar and enter each code under Security, then delete the email that held each code you used.", "/", 8,
     extra_sites=("network",), targets="3-4 verifications, each with its own emailed code, and 3-4 emails deleted")
def _(d, r, feasible):
    codes = _codes(d)
    ok = sorted(k for k, v in codes.items() if len(v) == 3)
    pick = r.sample(ok, min(len(ok), r.randint(3, 4)))
    items = [{"verification_id": i + 1, "purpose": PURPOSES[i], "code": codes[i][-1][1], "message_id": codes[i][-1][2]}
             for i in pick]
    expired = codes[pick[0]][0][2]  # an older (expired) code email of one of the requests
    return {"purposes": _quoted(x["purpose"] for x in items), "items": items,
            "_g": G(feasible, [W("verifications", x["verification_id"], {"status": "verified"}, site="network") for x in items]
                    + [W("messages", x["message_id"], {"folder": "trash"}) for x in items],
                    distractor=[None, "messages", expired, {"folder": "trash"}])}


def _otp_batch_oracle(p):
    steps = []
    for x in p["items"]:
        box = f"#verification-{x['verification_id']}"
        steps += [("goto", "/"), *search(x["code"]), ("click", '#messages a[href^="/m/"]'), ("read", "#body"),
                  ("click", "#nav-linkup"), ("click", "#nav-security"), ("fill_read", f"{box} input[name=code]", r"code (\d{6})"),
                  ("click", f"{box} {button('Verify')}"), SUBMIT_OK,
                  ("goto", "/"), *search(x["code"]), ("click", '#messages a[href^="/m/"]'), ("click", "#delete-btn"), SUBMIT_OK]
    return steps


_reg("mail.chore.otp_batch", _otp_batch_oracle)
_tier("mail.chore.otp_batch", 4, "lookup (both sites); LinkUp Security page + one mail search per request; one verify "
      "replay and one delete replay per request; done")


# ------------------------------------------------------------------------------------------------- shop
LOW_STOCK_LEVELS = [2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30]


@_v2("shop.chore.cancel_low_stock", "mutate", "train", "WebChoreArena-style shop low-stock cancellations (own wording)",
     "Cancel every {status} order that contains a product with fewer than {k} units left in stock, and add the comment "
     '"Canceled: <product name> is low on stock" to each of these orders, with the name of the low-stock product filled in '
     "(if an order contains several, name any one of them).", "/admin", 10,
     targets="4-12 orders, each canceled and commented")
def _(d, r, feasible):
    prod = {p["id"]: p for p in d["products"]}
    status = {o["id"]: o["status"] for o in d["orders"]}

    def hits(st, k):
        out = {}
        for it in d["order_items"]:
            if status[it["order_id"]] == st and prod[it["product_id"]]["stock"] < k:
                out.setdefault(it["order_id"], []).append(prod[it["product_id"]]["name"])
        return out
    combos = [(st, k, hits(st, k)) for st in ("pending", "processing") for k in LOW_STOCK_LEVELS]
    cands = [c for c in combos if 4 <= len(c[2]) <= 12] or [min(combos, key=lambda c: abs(len(c[2]) - 6))]
    st, k, hit = r.choice(cands)
    other = hits("processing" if st == "pending" else "pending", k)  # same products, the other open status
    safe = [o for o, s in sorted(status.items()) if s == st and o not in hit]
    dis = (sorted(other) or safe)[0]
    orders = [{"order_id": o, "products": sorted(set(names))} for o, names in sorted(hit.items())]
    return {"status": st, "k": k, "orders": orders,
            "_g": G(feasible, [W("orders", x["order_id"], {"status": "canceled"}) for x in orders],
                    adds=[A("order_comments", {"order_id": x["order_id"],
                                               "body": {"$any": [f"Canceled: {n} is low on stock" for n in x["products"]]}})
                          for x in orders], distractor=[None, "orders", dis, {"status": "canceled"}])}


_reg("shop.chore.cancel_low_stock",
     lambda p: [("goto", "/admin"), ("click", link("Reports › Low Stock")), ("fill", "#below", str(p["k"])), ("click", "#below-btn"),
                ("goto", "/admin"), ("click", link("Reports › Ordered Products")), ("click", f"#status-filter {link(p['status'])}"),
                *[st for x in p["orders"] for st in (
                    *_order_nav(x["order_id"]), ("click", button("Cancel Order")), SUBMIT_OK,
                    ("fill", "#comment-text", f"Canceled: {x['products'][0]} is low on stock"), ("api", "#add-comment"))]])
_tier("shop.chore.cancel_low_stock", 5, "lookup; Low Stock report (below=k); Ordered Products report for the status (all "
      "pages); one cancel replay and one comment replay per order; done")


@_v2("shop.wca10160.total_completed", "retrieve", "train", "WebChoreArena shopping_admin task 10160 (adapted: customer names)",
     "What is the total cost for completed orders that {name1} and {name2} purchased?", "/admin", 10, answer_type="number",
     targets="a sum over the 8-25 completed orders of two customers")
def _(d, r, feasible):
    names = Counter(c["name"] for c in d["customers"])
    done = {}
    for o in d["orders"]:
        if o["status"] == "complete":
            done.setdefault(o["customer_id"], []).append(o)
    ok = [c for c in d["customers"] if names[c["name"]] == 1 and len(done.get(c["id"], ())) >= 3]
    ok = ok if len(ok) >= 4 else [c for c in d["customers"] if names[c["name"]] == 1 and c["id"] in done]
    a, b = r.sample(sorted(ok, key=lambda c: c["id"]), 2)
    total = float(Decimal(str(sum(Decimal(str(o["total"])) for c in (a, b) for o in done[c["id"]]))))
    return {"name1": a["name"], "name2": b["name"], "customer_ids": [a["id"], b["id"]],
            "_g": G(feasible, answer=total, answer_type="number",
                    distractor=[None, "orders", done[a["id"]][0]["id"], {"status": "canceled"}])}


_COMPLETE_TOTALS = 'tr:has(td:text-is("complete")) td:nth-child(4)'
_reg("shop.wca10160.total_completed",
     lambda p: [st for i, name in enumerate((p["name1"], p["name2"])) for st in (
         ("goto", "/admin"), ("click", link("Customers › All Customers")), *search(name), ("click", link(name)),
         ("agg_add" if i else "agg", _COMPLETE_TOTALS, "sum"))])
_tier("shop.wca10160.total_completed", 5, "lookup; customer search for both names; both customer pages (order lists); "
      "python sum of the completed totals; done")

RETURN_NOTES = ["Outside our return policy", "Not eligible for a return", "Return window has passed or the order is not complete"]


def _returns_decisions(d, reason, days):
    orders = {o["id"]: o for o in d["orders"]}
    out = []
    for x in d["returns"]:
        if x["status"] == "pending" and x["reason"] == reason:
            o = orders[x["order_id"]]
            late = (date.fromisoformat(x["requested"]) - date.fromisoformat(o["created"])).days > days
            out.append({"return_id": x["id"], "order_id": o["id"], "approve": o["status"] == "complete" and not late})
    return sorted(out, key=lambda x: -x["return_id"])


@_v2("shop.chore.process_returns", "mutate", "test", "WebChoreArena-style shop return requests (own wording)",
     'Process every pending return request with the reason "{reason}": approve it if its order is complete and the return was '
     "requested at most {days} days after the order date; otherwise reject it with the rejection note \"{note}\".", "/admin", 10,
     infeasible=True, targets="7-10 return requests, each approved or rejected by a rule on its order")
def _(d, r, feasible):
    from ..sites.shop.seed import RETURN_CLOSED_REASON, RETURN_REASONS, RETURN_WINDOWS
    note = r.choice(RETURN_NOTES)
    combos = [(reason, days, _returns_decisions(d, reason, days)) for reason in RETURN_REASONS for days in RETURN_WINDOWS]
    for need in (2, 1, 0):  # both outcomes should occur
        cands = [c for c in combos if min(sum(x["approve"] for x in c[2]), sum(not x["approve"] for x in c[2])) >= need]
        if cands:
            break
    reason, days, items = r.choice(cands)
    if not feasible:
        reason, items = RETURN_CLOSED_REASON, []
    other = next(x for x in d["returns"] if x["status"] == "pending" and x["reason"] != reason)
    return {"reason": reason, "days": days, "note": note, "items": items,
            "_g": G(feasible, [W("returns", x["return_id"], {"status": "approved"} if x["approve"] else
                               {"status": "rejected", "note": note}) for x in items],
                    distractor=[None, "returns", other["id"], {"status": "approved"}],
                    why=f'there are no pending return requests with the reason "{reason}"')}


def _returns_oracle(p):
    back = f"/admin/returns?{urlencode({'status': 'pending', 'reason': p['reason']})}"
    steps = [("goto", "/admin"), ("click", link("Sales › Returns")), ("select", "#filter-status", "pending"),
             ("select", "#filter-reason", p["reason"]), ("click", "#filter-btn")]
    for x in p["items"]:
        rid = _href(f"/admin/returns/{x['return_id']}")
        steps += [*_order_nav(x["order_id"]), ("goto", back), ("seek", rid), ("click", rid)]  # the order: status and date
        steps += [("click", "#approve-btn"), SUBMIT_OK] if x["approve"] else \
            [("fill", "input[name=note]", p["note"]), ("click", "#reject-btn"), SUBMIT_OK]
    return steps


_reg("shop.chore.process_returns", _returns_oracle)
_tier("shop.chore.process_returns", 5, "lookup; return list filtered by status and reason; order search per request "
      "(status, date); one approve or reject replay per request; done")


# ------------------------------------------------------------------------------------------------ forge
ROLE_PAIRS = [("Maintainer", "Developer"), ("Developer", "Reporter"), ("Maintainer", "Reporter")]


@_v2("forge.chore.staff_by_workload", "mutate", "train", "WebChoreArena-style forge staffing by workload (own wording)",
     "Add everyone who currently has an open issue assigned to them in the {src} repo as a member of the {dst} repo: as {hi} "
     "if they have {k} or more open issues assigned to them in {src}, otherwise as {lo}.", "/", 10,
     targets="6-11 members, each with a role computed from a count")
def _(d, r, feasible):
    un = _users(d)
    load = {}
    for i in d["issues"]:
        if i["state"] == "open" and i["assignee_id"]:
            load.setdefault(i["project_id"], Counter())[i["assignee_id"]] += 1
    srcs = sorted(p for p, c in load.items() if 6 <= len(c) <= 11 and 1 not in c) or \
        [max((p for p, c in load.items() if 1 not in c), key=lambda p: len(load[p]))]
    src = r.choice(srcs)
    cnt = load[src]
    ks = [k for k in range(2, 8) if 2 <= sum(n >= k for n in cnt.values()) <= len(cnt) - 2] or [max(cnt.values())]
    k = r.choice(ks)
    hi, lo = r.choice(ROLE_PAIRS)
    team = {}
    for m in d["members"]:
        team.setdefault(m["project_id"], set()).add(m["user_id"])
    dst = r.choice(sorted(p["id"] for p in d["projects"] if p["id"] != src and not team.get(p["id"], set()) & set(cnt)))
    name = {p["id"]: p["name"] for p in d["projects"]}
    people = [{"user_id": u, "username": un[u], "open": n, "role": hi if n >= k else lo} for u, n in sorted(cnt.items(), key=lambda x: un[x[0]])]
    idle = sorted(team[src] - set(cnt) - team.get(dst, set()) - {1}) or [u for u in _non_members(d, dst) if u not in cnt]
    return {"src": name[src], "dst": name[dst], "k": k, "hi": hi, "lo": lo, "src_id": src, "dst_id": dst, "people": people,
            "_g": G(feasible, [W("members", [dst, x["user_id"]], {"role": x["role"]}) for x in people],
                    distractor=[None, "members", [dst, idle[0]], {"role": lo}])}


_reg("forge.chore.staff_by_workload",
     lambda p: [*_project_nav(p["src"], "issues"),
                *[st for x in p["people"] for st in (("select", "#filter-assignee", x["username"]), ("click", "#filter-btn"))],
                *_project_nav(p["dst"], "members"),
                *[st for x in p["people"] for st in (("fill", "input[name=username]", x["username"]),
                                                     ("select", "select[name=access_level]", x["role"]),
                                                     ("click", button("Invite")), SUBMIT_OK)]])
_tier("forge.chore.staff_by_workload", 5, "lookup; project search for both repos; open issues of the first repo (all pages, "
      "or one assignee filter per member); one member replay per person with their role; done")


@_v2("forge.chore.assign_to_author", "mutate", "test", "WebChoreArena-style forge issue triage (own wording)",
     'Assign every open issue in milestone "{milestone}" of the {repo} repo that has no assignee to the user who opened it.',
     "/", 12, infeasible=True, targets="4-10 issues, each assigned to its own author")
def _(d, r, feasible):
    un = _users(d)
    name = {p["id"]: p["name"] for p in d["projects"]}
    title = {m["id"]: m["title"] for m in d["milestones"]}
    groups = {}
    for i in d["issues"]:
        if i["state"] == "open" and i["milestone_id"]:
            groups.setdefault((i["project_id"], title[i["milestone_id"]]), []).append(i)

    def free(v):
        return [i for i in v if i["assignee_id"] is None]
    cands = sorted(k for k, v in groups.items() if 4 <= len(free(v)) <= 10) or \
        [max(groups, key=lambda k: (min(len(free(groups[k])), 10), k))]
    pid, ms = r.choice(cands)
    if not feasible:  # a milestone that other repos have but this one does not
        ms = r.choice(sorted(set(title.values()) - {t for (p, t) in groups if p == pid}
                             - {m["title"] for m in d["milestones"] if m["project_id"] == pid}))
    iss = sorted(free(groups.get((pid, ms), [])), key=lambda i: -i["number"])
    taken = [i for i in groups.get((pid, ms), []) if i["assignee_id"] not in (None, i["author_id"])]
    elsewhere = [i for i in d["issues"] if i["project_id"] == pid and i["state"] == "open" and i["assignee_id"] is None
                 and i not in iss]
    dis = (taken + elsewhere + [i for i in d["issues"] if i["project_id"] == pid and i["assignee_id"] != i["author_id"]])[0]
    return {"milestone": ms, "repo": name[pid], "project_id": pid,
            "issues": [{"number": i["number"], "author": un[i["author_id"]]} for i in iss],
            "_g": G(feasible, [W("issues", i["id"], {"assignee_id": i["author_id"]}) for i in iss],
                    distractor=[None, "issues", dis["id"], {"assignee_id": dis["author_id"]}],
                    why=f"the {name[pid]} repo has no milestone named {ms}")}


def _assign_author_oracle(p):
    base = f"/projects/{p['project_id']}/issues"
    back = f"{base}?{urlencode({'state': 'open', 'assignee': 'none', 'milestone': p['milestone']})}"
    return [*_project_nav(p["repo"], "issues"), ("select", "#filter-milestone", p["milestone"]),
            ("select", "#filter-assignee", "none"), ("click", "#filter-btn"),
            *[st for x in p["issues"] for st in (
                ("seek", _href(f"{base}/{x['number']}")), ("click", _href(f"{base}/{x['number']}")), ("read", "#author"),
                ("select", "#assignee-select", x["author"]), ("api", "#assign-btn"), ("goto", back))]]


_reg("forge.chore.assign_to_author", _assign_author_oracle)
_tier("forge.chore.assign_to_author", 6, "lookup; project search; issue list filtered by milestone and no assignee; the "
      "4-10 issue pages (author); one assign replay per issue; done")


# ------------------------------------------------------------------------------------------------ forum
def _top(d, f, n=None):
    ps = sorted((p for p in d["posts"] if p["forum_id"] == f), key=lambda p: (p["score"], p["id"]), reverse=True)
    return ps if n is None else ps[:n] if len(ps) > n and ps[n - 1]["score"] > ps[n]["score"] else None  # None: no clear cut


@_v2("forum.wca30190.upvote_above_avg", "mutate", "train",
     "WebChoreArena reddit task 30190 (adapted: forum; the average is spelled out as that of the 20 posts)",
     "Upvote all posts among the top 20 most voted that have a number of comments above the average (of those 20 posts) in "
     "forum {forum}.", "/", 8, infeasible=True, targets="5-13 of the top 20 posts")
def _(d, r, feasible):
    fname, _ = _forum_maps(d)
    n_comments = Counter(c["post_id"] for c in d["comments"])
    f = r.choice(sorted(f for f in fname if _top(d, f, 20)))
    top = _top(d, f, 20)
    avg = sum(n_comments[p["id"]] for p in top) / 20
    ids = [p["id"] for p in top if n_comments[p["id"]] > avg]
    want, side, needs = _vote_targets(ids, 1, _my_votes(d))
    forum = fname[f] if feasible else _missing_forum(d, r)
    return {"forum": forum, "post_ids": ids, "needs": needs, "average": avg,
            "_g": G(feasible, want, side=side, why=f"there is no forum named {forum}",
                    distractor=_vote_distractor(d, [p["id"] for p in top + _top(d, f)[20:] if p["id"] not in ids], 1))}


_reg("forum.wca30190.upvote_above_avg",
     lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")), ("click", link("Top")),
                *_each_post(p["needs"], f"/f/{p['forum']}?sort=top", [("api", "#upvote")])])
_tier("forum.wca30190.upvote_above_avg", 4, "lookup; the forum's Top listing, pages 1-2 (scores and comment counts); one "
      "vote replay per post above the average; done")


@_v2("forum.wca30120.top_in_both", "retrieve", "train",
     "WebChoreArena reddit task 30120 (adapted: forums and top N; our site has no deleted users)",
     "Find all users who have a post in the top {n} by votes in both forum {a} and forum {b}. If there are multiple users, "
     "separate them with commas like user1, user2. Output the usernames in alphabetical order.", "/", 6, answer_type="set",
     targets="1-6 usernames out of 2 x 20-50 ranked posts")
def _(d, r, feasible):
    fname, uname = _forum_maps(d)
    tops = {(f, n): {p["author_id"] for p in _top(d, f, n)} for f in sorted(fname) for n in (20, 30, 50) if _top(d, f, n)}
    cands = [(a, b, n) for (a, n) in tops for (b, m) in tops if a < b and n == m and 1 <= len(tops[(a, n)] & tops[(b, n)]) <= 6]
    a, b, n = r.choice(cands)
    if r.random() < 0.5:
        a, b = b, a
    both = sorted(uname[u] for u in tops[(a, n)] & tops[(b, n)])
    mine = _my_votes(d)
    pid = next(p["id"] for p in _top(d, a, n) if p["id"] not in mine)
    return {"n": n, "a": fname[a], "b": fname[b],
            "_g": G(feasible, answer=both, answer_type="set", universe=[None, "SELECT username FROM users"],
                    distractor=[None, "votes", [1, pid], {"value": 1}])}


_reg("forum.wca30120.top_in_both",
     lambda p: [*[st for f in (p["a"], p["b"]) for st in (
         ("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{f}")), ("click", link("Top")),
         ("top", 'ol.posts a[href^="/u/"]', p["n"]))], ("common",)])
_tier("forum.wca30120.top_in_both", 3, "lookup; the Top listing of both forums, n/10 pages each; done with the common authors")

ENDPOINTS.update({
    "network.chore.role_outreach": {"network POST /api/invitations"},
    "network.chore.cofounders": {"network POST /api/invitations"},
    "mail.chore.otp_batch": {"network POST /settings/security/verify", "mail POST /m/{id}/delete"},
    "shop.chore.cancel_low_stock": {"shop POST /admin/orders/{id}/cancel", "shop POST /admin/api/orders/{id}/comments"},
    "shop.wca10160.total_completed": set(),
    "shop.chore.process_returns": {"shop POST /admin/returns/{id}/approve", "shop POST /admin/returns/{id}/reject"},
    "forge.chore.staff_by_workload": {"forge POST /projects/{id}/members"},
    "forge.chore.assign_to_author": {"forge POST /api/projects/{id}/issues/{id}/assignee"},
    "forum.wca30190.upvote_above_avg": {"forum POST /api/posts/{id}/vote"},
    "forum.wca30120.top_in_both": set(),
})
CHORE_TEMPLATES = [k for k in V2 if V2[k].get("tier") == "chore"]
V2_TEMPLATES = [k for k, t in TEMPLATES.items() if t.version == 2]
assert len(CHORE_TEMPLATES) == 10 and len(V2_TEMPLATES) == 40 and set(V2_TEMPLATES) <= set(ORACLES) and set(V2_TEMPLATES) == set(ENDPOINTS)
