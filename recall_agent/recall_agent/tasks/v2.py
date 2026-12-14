"""RecallBench v2 (version=2): 24 WebArena-Verified task templates and 6 REAL (NetworkIn / GoMail) tasks, ported onto
our resettable sites with a "bulk lift" (5-15 targets picked by a condition, spread over paginated lists, next to
look-alike distractors) and ~20% infeasible instances on the templates that support them.

Each template keeps its source's intent wording (our slot values; Gitlab -> Forge) unless that wording asks for
something the grader does not check (source then says "reworded"), and records the source in TaskTemplate.source. Grading (grade_v2) diffs every site DB of the episode against its seeded template DB:
  - every wanted row state must hold and every wanted new row must exist (params["_g"]["want"] / ["adds"]);
  - any other change, to any table, is collateral and fails the task (only listed side effects are allowed);
  - a vote row with value 0 counts as no row (undoing a vote is not a change);
  - infeasible (nothing to do) instances pass on the outcome alone: the episode ended with done (any status, any
    wording) and no site DB changed at all; a question with an empty true answer passes any reply that asserts no wrong
    value (empty_answer_ok);
  - retrieve tasks compare the answer: the one value it asserts (asserted_number; hedges, alternatives and fractional
    counts fail; money in integer cents), or the exact list of usernames/SKUs it gives (set_answer_ok: every entry a
    real target, no unknown, near-miss or repeated entry, no negation, order only where asked).
Split is by template (27 train / 13 test with the chore tier); test templates include endpoints no v2 train template
uses, and inverse variants of one workflow (like / dislike) are in one split (train).
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from datetime import date, timedelta
from decimal import ROUND_HALF_DOWN, ROUND_HALF_UP, Decimal
from urllib.parse import urlencode

from ..sites.base import CITIES
from ..sites.forum.seed import TOPICS
from ..sites.mail.seed import BRANDS, TODAY
from ..sites.network.seed import PURPOSES, ROLES as NETWORK_ROLES
from ..sites.server import template_db
from ..sites.shop.seed import MATERIAL, NOUN
from .grade import GradeResult, norm
from .oracle import ORACLES, SUBMIT_OK, button, link, search
from .templates import TEMPLATES, TaskTemplate

INFEASIBLE_RATE = 0.2
V2: dict[str, dict] = {}  # template id -> {"source", "wa_id"/"real", "targets", "budget", "notes"} for docs and tests
V3: dict[str, dict] = {}  # the same for the v3 hard pool (tasks/v3/*: version=3), with "ideal_turns" and "plan"
HARD: dict[str, dict] = {}  # the same for the hard set (tasks/hard.py: version=4, WebArena-Pro adaptations)


def _v2(id, kind, split, source, intent, start_path, budget, *, answer_type="", infeasible=False, extra_sites=(),
        targets="", site=None, version=2):
    """Register a v2 template. fn(d, r, feasible) -> params; d = the site's v2 seeded rows."""
    def deco(fn):
        def sample(d, r):
            feasible = not (infeasible and r.random() < INFEASIBLE_RATE)
            return fn(d, r, feasible)

        def sample_sibling(d, r):  # warm-mode recordings always come from a feasible instance
            return fn(d, r, True)
        TEMPLATES[id] = TaskTemplate(id, site or id.split(".")[0], kind, split, intent, start_path, sample, answer_type,
                                     version=version, budget_turns=budget, sample_sibling=sample_sibling, source=source,
                                     extra_sites=tuple(extra_sites))
        (V2 if version == 2 else V3 if version == 3 else HARD)[id] = {"source": source, "targets": targets, "infeasible": infeasible}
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
      universe=None, ignore=(), ordered=False):
    """ordered: a set answer must list the names in the order of `answer` (only where the intent asks for an order)."""
    return {"ignore": list(ignore), "feasible": feasible, "want": list(want) if feasible else [], "adds": list(adds) if feasible else [],
            "side": list(side) if feasible else [], "side_add": list(side_add) if feasible else [], "distractor": distractor,
            "why": why, "answer": answer, "answer_type": answer_type, "universe": universe, "ordered": ordered}


def _near(a: str, b: str) -> bool:
    """a and b (case-insensitive) are equal or one edit (insert, delete, substitute) apart: Ridewise / Ridewize."""
    a, b = a.casefold(), b.casefold()
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = next((k for k in range(len(a)) if a[k] != b[k]), len(a))
    return a[i + (len(a) == len(b)):] == b[i + 1:] or a == b


def _far(cands, existing) -> list:
    """The candidate names (for an infeasible instance) that are not a one-edit look-alike of any existing name."""
    existing = list(existing)
    return [c for c in cands if not any(_near(c, e) for e in existing)]


def _and(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _quoted(xs) -> str:
    return _and(f'"{x}"' for x in xs)


def _href(path) -> str:
    return f'a[href="{path}"]'


NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

# Difficulty tiers, all sites: a template's tier is TIER_OVERRIDE[id] or ["*"] (curricula, all sites), else its site's
# <SITE>_TIER_OVERRIDE[id] or ["*"] (tests), else the env var RECALLBENCH_TIER ("3", or "forum.wa6.bio=1,*=2"), else its
# site's default eval tier (<SITE>_TIERS). params["tier"] records it.
TIER_OVERRIDE: dict[str, int] = {}


def _pick_tier(tid: str, defaults: dict, override: dict) -> int:
    import os
    t = TIER_OVERRIDE.get(tid) or TIER_OVERRIDE.get("*") or override.get(tid) or override.get("*")
    if t is None:
        spec = dict(x.split("=", 1) if "=" in x else ("*", x)
                    for x in os.environ.get("RECALLBENCH_TIER", "").replace(" ", "").split(",") if x)
        t = spec.get(tid) or spec.get("*")
    t = int(t or defaults[tid])
    if t not in (1, 2, 3):
        raise ValueError(f"{tid}: tier {t} (1-3)")
    return t


def tier_of(tid: str) -> int | None:
    """The tier a template generates now (None for templates without tiers)."""
    for defaults, override in ((FORUM_TIERS, FORUM_TIER_OVERRIDE), (FORGE_TIERS, FORGE_TIER_OVERRIDE),
                               (SHOP_TIERS, SHOP_TIER_OVERRIDE), (NETMAIL_TIERS, NETMAIL_TIER_OVERRIDE)):
        if tid in defaults:
            return _pick_tier(tid, defaults, override)
    return None


# =============================================================================================== forum
# Difficulty tiers (params["tier"]): 1 = the audited 2026-12-04 generation (unchanged), 2 = harder, 3 = hardest, through
# realistic levers: date filters that are only readable on post pages, filters that skip look-alike posts, targets that
# follow from another user's (or your own) activity, pre-existing state to keep. A template samples its default eval
# tier (FORUM_TIERS) unless a tier is passed in: FORUM_TIER_OVERRIDE[id] or ["*"] (tests, curricula), else the env var
# RECALLBENCH_TIER ("3", or "forum.wa6.bio=1,*=2"). V2[id]["tier_ideal_turns"] is the ideal warm plan per tier; every
# tier fits eval's turn limit (3 x budget_turns in every condition) and needs no more writes than tier 1's largest case.
FORUM_TIERS = {"forum.wa25.like_user_forum": 3, "forum.wa1510.dislike_user_forum": 3, "forum.wa24.downvote_top_k": 3,
               "forum.wa22.upvote_newest": 3, "forum.wa4.subscribe_from_post": 3, "forum.wa6.bio": 3,
               "forum.wa27.edit_add_line": 2, "forum.wa19.post_in_forums": 3, "forum.wca30190.upvote_above_avg": 3,
               "forum.wca30120.top_in_both": 3}
FORUM_TIER_OVERRIDE: dict[str, int] = {}


def _forum_tier(tid: str) -> int:
    return _pick_tier(tid, FORUM_TIERS, FORUM_TIER_OVERRIDE)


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


def _day(p) -> str:
    """The calendar day a post was created ("2026-11-14"); the post page shows the full timestamp, listings show none."""
    return p["created"][:10]


def _days(d) -> list[str]:
    """Days a 'since' filter can name: every day with a post on the site but the first."""
    return sorted({_day(p) for p in d["posts"]})[1:]


def _on(day: str) -> str:
    x = date.fromisoformat(day)
    return f"{x:%B} {x.day}"


def _since(ps, day):
    """The posts of ps from `day` on, or None when reading 'since day' as inclusive or exclusive gives other posts."""
    return None if any(_day(p) == day for p in ps) else [p for p in ps if _day(p) > day]


def _user_votes(value, tid):
    def fn(d, r, feasible):
        tier = _forum_tier(tid)
        fname, uname = _forum_maps(d)
        by = Counter((p["forum_id"], p["author_id"]) for p in d["posts"] if p["author_id"] != 1)
        mine, day = _my_votes(d), None
        if tier == 1:
            if feasible:
                f, u = r.choice(sorted(k for k, n in by.items() if 5 <= n <= 15))
            else:
                total = Counter(p["author_id"] for p in d["posts"] if p["author_id"] != 1)
                f, u = r.choice(sorted((f, u) for u, n in total.items() if n >= 5 for f in fname if by[(f, u)] == 0))
        elif tier == 3 and feasible:  # since <day>, except the posts you already voted the other way (your vote shows only
            cands = []  # on the post page): 3-8 targets, 1+ such vote among the user's posts since then, 2+ older posts
            for (f, u), n in sorted(by.items()):  # there, and a look-alike twin posting in that forum (where the data has one)
                if not 5 <= n <= 15:
                    continue
                ps = [p for p in d["posts"] if p["forum_id"] == f and p["author_id"] == u]
                twin = any(g == f and v != u and _near(uname[v], uname[u]) for g, v in by)
                for x in _days(d):
                    new = _since(ps, x)
                    if new is None or len(ps) - len(new) < 2:
                        continue
                    keep = [p for p in new if mine.get(p["id"]) != -value]
                    if 3 <= len(keep) <= 8:
                        cands.append((2 * (len(keep) == len(new)) + (not twin), f, u, x))
            _, f, u, day = r.choice([c for c in cands if c[0] == min(c[0] for c in cands)])
        else:  # tier 2: "since <day>" (dates only on post pages) splits the user's posts there; tier 3 also needs
            cands = []  # a look-alike twin posting in that forum and a target you already voted on
            for (f, u), n in sorted(by.items()):
                if not 5 <= n <= 15:
                    continue
                ps = [p for p in d["posts"] if p["forum_id"] == f and p["author_id"] == u]
                twin = tier == 3 and any(g == f and v != u and _near(uname[v], uname[u]) for g, v in by)
                for x in _days(d):
                    new = _since(ps, x)
                    if new is None or (feasible and not (3 <= len(new) <= 8 and len(ps) - len(new) >= 2)) or (not feasible and new):
                        continue
                    hard = not feasible or tier == 2 or twin and any(mine.get(p["id"]) for p in new)
                    cands.append((not hard, f, u, x))
            _, f, u, day = r.choice([c for c in cands if c[0] == min(c[0] for c in cands)])  # tier 3: the twin-free
            # instances only on the few data seeds without one (4 of 100)
        ids = [p["id"] for p in d["posts"] if p["forum_id"] == f and p["author_id"] == u and (day is None or _day(p) > day)]
        kept = [i for i in ids if mine.get(i) == -value] if tier == 3 else []  # tier 3: already voted the other way
        ids = [i for i in ids if i not in kept]
        stem = uname[u].rstrip("0123456789")[:6]
        near = [p["id"] for p in d["posts"] if p["forum_id"] == f and p["author_id"] not in (u, 1)
                and uname[p["author_id"]].startswith(stem)]
        older = [p["id"] for p in d["posts"] if p["forum_id"] == f and p["author_id"] == u and p["id"] not in ids]
        other = [p["id"] for p in d["posts"] if p["author_id"] == u and p["forum_id"] != f]
        rest = [p["id"] for p in d["posts"] if p["forum_id"] == f and p["author_id"] != u]
        want, side, needs = _vote_targets(ids, value, mine)
        since = f" since {_on(day)}" if day else ""
        why = f"{uname[u]} has not submitted anything in forum {fname[f]}{since}"
        if tier == 3:
            since += f", except the ones I have already {'disliked' if value == 1 else 'liked'}"
            older = [i for i in older if i not in kept]
        return {"user": uname[u], "forum": fname[f], "since": since, "tier": tier, "post_ids": ids, "needs": needs,
                "_g": G(feasible, want, side=side, distractor=_vote_distractor(d, kept + older + near + other + rest, value),
                        why=why)}
    return fn


@_v2("forum.wa25.like_user_forum", "mutate", "train", "WebArena-Verified intent_template_id=25",
     "Like all submissions created by {user} in forum {forum}{since}", "/", 10, infeasible=True, targets="5-15 posts")
def _(d, r, feasible):
    return _user_votes(1, "forum.wa25.like_user_forum")(d, r, feasible)


@_v2("forum.wa1510.dislike_user_forum", "mutate", "train", "WebArena-Verified intent_template_id=1510",  # with its like twin
     "DisLike all submissions created by {user} in forum {forum}{since}", "/", 10, infeasible=True, targets="5-15 posts")
def _(d, r, feasible):
    return _user_votes(-1, "forum.wa1510.dislike_user_forum")(d, r, feasible)


for _id, _btn in (("forum.wa25.like_user_forum", "#upvote"), ("forum.wa1510.dislike_user_forum", "#downvote")):
    _reg(_id, lambda p, b=_btn: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")),
                                 ("seek", f"ol.posts {_href('/u/' + p['user'])}"), ("click", f"ol.posts {_href('/u/' + p['user'])}"),
                                 *_each_post(p["needs"], f"/u/{p['user']}", [("api", b)])])


def _missing_forum(d, r):
    names = {f["name"] for f in d["forums"]}
    return r.choice(_far(sorted(set(TOPICS) - names), names))


def _ranked(d, r, key, gap, reverse=False, lo=5, hi=12):
    """(forum, k, ranked posts) with a clear boundary after the k-th post."""
    fname, _ = _forum_maps(d)
    cands = []
    for f in sorted(fname):
        ps = sorted((p for p in d["posts"] if p["forum_id"] == f), key=key, reverse=reverse)
        cands += [(f, k, ps) for k in range(lo, min(hi, len(ps) - 1) + 1) if gap(ps[k - 1], ps[k])]
    return r.choice(cands)


@_v2("forum.wa24.downvote_top_k", "mutate", "train",
     "WebArena-Verified intent_template_id=24 (reworded: plural; the source's singular \"top k post\" read as the k-th post)",
     "Thumbs down the top {k} posts {when} in {forum}.", "/", 10, infeasible=True, targets="5-12 posts")
def _(d, r, feasible):
    tier = _forum_tier("forum.wa24.downvote_top_k")
    fname, _ = _forum_maps(d)
    mine, when = _my_votes(d), "ever"
    if tier == 1:
        f, k, ps = _ranked(d, r, lambda p: (p["score"], p["id"]), lambda a, b: a["score"] - b["score"] >= 3, reverse=True)
        rest = ps[k:]
    elif tier == 3:  # the top k of the posts since <day> that others wrote and you have not voted on yet: dates and your
        cands = []  # votes show only on post pages, authors in the listing; the span to the k-th target (at most 20 posts,
        for f in sorted(fname):  # 2 Top pages) skips 2+ older posts, 1+ of your own posts and 1+ post you voted on
            top = sorted((p for p in d["posts"] if p["forum_id"] == f), key=lambda p: (p["score"], p["id"]), reverse=True)
            for x in _days(d):
                new = [p for p in top if _day(p) >= x and p["author_id"] != 1 and p["id"] not in mine]
                strict = [p for p in new if _day(p) > x]
                for k in range(5, min(8, len(strict) - 1) + 1):
                    if new[:k] != strict[:k] or new[k - 1]["score"] - max(new[k]["score"], strict[k]["score"]) < 3:
                        continue
                    span = top[:top.index(new[k - 1]) + 1]
                    if len(span) > 20:
                        continue
                    fresh = [p for p in span if _day(p) > x]
                    miss = (sum(_day(p) < x for p in span) < 2) + (not any(p["author_id"] == 1 and p["id"] not in mine for p in fresh)) \
                        + (not any(p["author_id"] != 1 and p["id"] in mine for p in fresh))
                    cands.append((miss, f, k, x))
        _, f, k, x = r.choice([c for c in cands if c[0] == min(c[0] for c in cands)])
        top = sorted((p for p in d["posts"] if p["forum_id"] == f), key=lambda p: (p["score"], p["id"]), reverse=True)
        ps = [p for p in top if _day(p) > x and p["author_id"] != 1 and p["id"] not in mine]
        rest = [p for p in top if p not in ps[:k]]
        when = f"since {_on(x)} by other people that I have not voted on yet"
    else:  # the top k of the posts since <day>: each top post's date is on its page; older top posts (and at tier 3 a
        cands = []  # target you already thumbed down) sit between the targets
        lo, hi, skip = (4, 8, 2) if tier == 2 else (6, 8, 4)  # the k-th target within the first 2 Top pages: at most 20
        # post pages to read, so a browser-only run needs no more turns than tier 1's largest k
        for f in sorted(fname):
            top = sorted((p for p in d["posts"] if p["forum_id"] == f), key=lambda p: (p["score"], p["id"]), reverse=True)
            for x in _days(d):
                new = [p for p in top if _day(p) >= x]
                strict = [p for p in top if _day(p) > x]
                for k in range(lo, min(hi, len(strict) - 1) + 1):
                    if new[:k] != strict[:k] or new[k - 1]["score"] - max(new[k]["score"], strict[k]["score"]) < 3:
                        continue
                    if top.index(new[k - 1]) >= 20 or sum(_day(p) < x for p in top[:top.index(new[k - 1])]) < skip:
                        continue
                    if tier == 3 and not any(mine.get(p["id"]) == -1 for p in new[:k]):
                        continue
                    cands.append((f, k, x))
        f, k, x = r.choice(cands)
        top = sorted((p for p in d["posts"] if p["forum_id"] == f), key=lambda p: (p["score"], p["id"]), reverse=True)
        ps = [p for p in top if _day(p) > x]
        rest = [p for p in top if p not in ps[:k]]
        when = f"since {_on(x)}"
    ids = [p["id"] for p in ps[:k]]
    want, side, needs = _vote_targets(ids, -1, mine)
    forum = fname[f] if feasible else _missing_forum(d, r)
    return {"k": k, "forum": forum, "when": when, "tier": tier, "post_ids": ids, "needs": needs,
            "_g": G(feasible, want, side=side, distractor=_vote_distractor(d, [p["id"] for p in rest], -1),
                    why=f"there is no forum named {forum}")}


_reg("forum.wa24.downvote_top_k",
     lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")), ("click", link("Top")),
                *_each_post(p["needs"], f"/f/{p['forum']}?sort=top", [("api", "#downvote")])])


@_v2("forum.wa22.upvote_newest", "mutate", "train", "WebArena-Verified intent_template_id=22 (bulk lift: newest k posts)",
     "Upvote the newest {k} posts{which} in {forum} forum", "/", 10, infeasible=True, targets="5-12 posts")
def _(d, r, feasible):
    tier = _forum_tier("forum.wa22.upvote_newest")
    fname, _ = _forum_maps(d)
    mine, which = _my_votes(d), ""
    if tier == 1:
        f, k, ps = _ranked(d, r, lambda p: (p["created"], p["id"]), lambda a, b: a["created"] != b["created"], reverse=True)
        sel, rest = ps, ps[k:]
    elif tier == 3:  # the newest k posts with comments that others wrote and you have not voted on yet (counts and
        n_comments = Counter(c["post_id"] for c in d["comments"])  # authors in the listing, your vote only on the post
        cands = []  # page): the span to the k-th target crosses onto New page 2 (11-20 posts) and skips, each failing just
        for f in sorted(fname):  # one condition, 1+ post without comments, 1+ of your own and 1+ you voted on (a downvote)
            ps = sorted((p for p in d["posts"] if p["forum_id"] == f), key=lambda p: (p["created"], p["id"]), reverse=True)
            cond = [(n_comments[p["id"]] > 0, p["author_id"] != 1, p["id"] not in mine) for p in ps]
            sel = [p for p, c in zip(ps, cond) if all(c)]
            for k in range(5, min(8, len(sel) - 1) + 1):
                n = ps.index(sel[k - 1]) + 1
                if sel[k - 1]["created"] == sel[k]["created"] or not 10 < n <= 20:
                    continue
                miss = sum(not any(c[j] is False and all(c[:j] + c[j + 1:]) for c in cond[:n]) for j in range(3)) + \
                    (not any(mine.get(p["id"]) == -1 for p in ps[:n]))
                cands.append((miss, f, k, sel, ps))
        _, f, k, sel, ps = r.choice([c for c in cands if c[0] == min(c[0] for c in cands)])
        rest = [p for p in ps if p not in sel[:k]]
        which = " by other people that have comments and that I have not voted on yet"
    else:  # tier 2: the newest k posts with no comments (counts in the listing); tier 3: the newest k you have not voted
        n_comments = Counter(c["post_id"] for c in d["comments"])  # on (your vote shows only on the post page)
        keep = (lambda p: n_comments[p["id"]] == 0) if tier == 2 else (lambda p: p["id"] not in mine)
        lo, hi, skip = (4, 8, 3) if tier == 2 else (5, 9, 2)
        cands = []
        for f in sorted(fname):
            ps = sorted((p for p in d["posts"] if p["forum_id"] == f), key=lambda p: (p["created"], p["id"]), reverse=True)
            sel = [p for p in ps if keep(p)]
            for k in range(lo, min(hi, len(sel) - 1) + 1):
                span = ps[:ps.index(sel[k - 1]) + 1]
                skipped = [p for p in span if not keep(p)]
                if sel[k - 1]["created"] == sel[k]["created"] or len(span) <= 10 or len(skipped) < skip:
                    continue
                # tier 3 wants a downvoted post among the skipped ones and at most 15 post pages to read (1 data seed
                # in 100 has none: then the nearest instance)
                off = len(span) > 15, tier == 3 and not any(mine[p["id"]] == -1 for p in skipped)
                cands.append((off, f, k, sel, ps))
        _, f, k, sel, ps = r.choice([c for c in cands if c[0] == min(c[0] for c in cands)])
        rest = [p for p in ps if p not in sel[:k]]
        which = " with no comments" if tier == 2 else " I have not voted on yet"
    ids = [p["id"] for p in sel[:k]]
    want, side, needs = _vote_targets(ids, 1, mine)
    forum = fname[f] if feasible else _missing_forum(d, r)
    return {"k": k, "forum": forum, "which": which, "tier": tier, "post_ids": ids, "needs": needs,
            "_g": G(feasible, want, side=side, distractor=_vote_distractor(d, [p["id"] for p in rest], 1),
                    why=f"there is no forum named {forum}")}


_reg("forum.wa22.upvote_newest",
     lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")),
                *_each_post(p["needs"], f"/f/{p['forum']}", [("api", "#upvote")])])


def _posters(d, strict=True):
    """{user id: Counter(forum id: their posts there)} of the users with a look-alike (amber_park12 / amber_park121) who
    posts in another set of forums (strict: also in a forum the user has not posted in): the trap of the 'every forum
    <user> has posted in' tiers."""
    _, uname = _forum_maps(d)
    per = {}
    for p in d["posts"]:
        if p["author_id"] != 1:
            per.setdefault(p["author_id"], Counter())[p["forum_id"]] += 1
    return {u: c for u, c in sorted(per.items()) if any(
        v != u and uname[v][:4] == uname[u][:4] and (set(per[v]) - set(c) if strict else set(per[v]) != set(c))
        and _near(uname[v], uname[u]) for v in per)}


def _fewest_misses(cands, goal, need=6):
    """The tier-3 candidates (miss, ...) with the fewest missing traps, widened to the next miss count until they hold
    `need` distinct goals (so a data seed still gives 6 distinct instances)."""
    out = []
    for m in sorted({c[0] for c in cands}):
        out += [c for c in cands if c[0] == m]
        if len({goal(c) for c in out}) >= need:
            break
    return out


@_v2("forum.wa4.subscribe_from_post", "mutate", "test",
     "WebArena-Verified intent_template_id=4 (bulk lift: several forums; reworded: only the subscriptions are graded)",
     "Subscribe to {which}.", "/", 8,
     targets="4-6 forums (1 already subscribed)")
def _(d, r, feasible):
    tier = _forum_tier("forum.wa4.subscribe_from_post")
    fname, uname = _forum_maps(d)
    subbed = {s["forum_id"] for s in d["subscriptions"] if s["user_id"] == 1}
    if tier == 1:
        fs = r.sample(sorted(set(fname) - subbed), r.randint(3, 5)) + r.sample(sorted(subbed), 1)
        r.shuffle(fs)
        other = r.choice(sorted(set(fname) - subbed - set(fs)))
        sel = r.choice(["all time top", "newest"])
        which, drop, user = f"each of the {_quoted(fname[f] for f in fs)} forums", [], None
    elif tier == 3:  # every forum <user> has posted in since <day> (dates only on post pages), and unsubscribe from all
        cands = []  # the others: 2-5 such forums (1+ already subscribed), 1+ forum where the user posted only before that
        twins = _posters(d, strict=False)  # day (preferably one you are subscribed to, to drop), 1+ subscription to drop,
        for u in sorted({p["author_id"] for p in d["posts"]} - {1}):  # at most 15 posts and 6 writes; a look-alike user
            ps = [p for p in d["posts"] if p["author_id"] == u]
            if len(ps) > 15:
                continue
            for x in _days(d):
                new = _since(ps, x)
                if not new:
                    continue
                fs = sorted({p["forum_id"] for p in new})
                gone = {p["forum_id"] for p in ps} - set(fs)
                drop = sorted(subbed - set(fs))
                if not 2 <= len(fs) <= 5 or not gone or not drop or len(set(fs) - subbed) + len(drop) > 6:
                    continue
                cands.append(((not subbed & set(fs)) + (not subbed & gone) + (u not in twins), u, x, tuple(fs)))
        _, u, x, _ = r.choice(_fewest_misses(cands, lambda c: c[3]))
        ps = [p for p in d["posts"] if p["author_id"] == u]
        fs = sorted({p["forum_id"] for p in ps if _day(p) > x})
        drop = sorted(subbed - set(fs))
        gone = sorted({p["forum_id"] for p in ps} - set(fs) - subbed)
        other = gone[0] if gone else r.choice(sorted(set(fname) - subbed - set(fs)))
        sel, user = "newest", uname[u]
        which = f"every forum that {user} has posted in since {_on(x)}, and unsubscribe from all other forums"
    else:  # every forum <user> has posted in (some already subscribed); tier 3: and unsubscribe from all the others
        posters = _posters(d, strict=False)
        u = r.choice([u for u, c in posters.items() if 3 <= len(c) <= 6 and subbed & set(c) and (tier == 2 or subbed - set(c))])
        fs = sorted(posters[u])
        drop = sorted(subbed - set(fs)) if tier == 3 else []
        other = r.choice(sorted(set(fname) - subbed - set(fs)))
        sel, user = "newest", uname[u]
        which = f"every forum that {user} has posted in" + (", and unsubscribe from all other forums" if tier == 3 else "")
    return {"forums": _quoted(fname[f] for f in fs), "which": which, "tier": tier, "user": user, "post_selector": sel,
            "forum_names": [fname[f] for f in fs],
            "forum_ids": fs, "needs": [fname[f] for f in fs if f not in subbed] + [fname[f] for f in drop],
            "sort": "top" if sel == "all time top" else "new",
            "_g": G(feasible, [W("subscriptions", [1, f], {}) for f in fs] + [W("subscriptions", [1, f]) for f in drop],
                    distractor=[None, "subscriptions", [1, other], {}])}


_reg("forum.wa4.subscribe_from_post",  # the post page's Subscribe button toggles: it also unsubscribes the tier-3 extras
     lambda p: [st for f in p["needs"] for st in (
         ("goto", f"/f/{f}?sort={p['sort']}"), ("click", 'ol.posts > li:first-child > a[href^="/posts/"]'),
         ("api", "#subscribe-btn"))])

BIOS = ["I am a robot", "Pro Python Developer with 20 years of Experience", "Seeking SDE positions", "Freelance web developer",
        "Former teacher, current tinkerer", "Coffee, code and climbing"]
BIO_LEADS = ["Mostly posting in", "Best known for", "Find me in", "Usually hanging out in", "Regular in", "Most active in"]


@_v2("forum.wa6.bio", "mutate", "train", "WebArena-Verified intent_template_id=6",
     'Change my bio to "{content}" in the discussion forum{how}', "/", 4, targets="1 field")
def _(d, r, feasible):
    tier = _forum_tier("forum.wa6.bio")
    how = ""
    if tier == 1:
        content = bio = f"{r.choice(BIOS)} ({r.choice(TOPICS)} fan since {r.randint(2001, 2024)})"
    else:  # the bio names forums read off your own profile (3-5 pages): tier 2 the one you posted most in (by total
        fname, _ = _forum_maps(d)  # score on a tie), tier 3 the two whose posts of yours have the highest total score
        mine = [p for p in d["posts"] if p["author_id"] == 1]
        n, score = Counter(p["forum_id"] for p in mine), Counter()
        for p in mine:
            score[p["forum_id"]] += p["score"]
        by_n, by_score = n.most_common(), score.most_common()
        lead = r.choice(BIO_LEADS)
        # tier 3: the two forums where my posts score highest on average among those with m+ of my posts (m = 3, else 2
        # or 4); they differ from the top two by combined score and from the top two of all forums (a forum with fewer
        # posts of mine beats them). On the data seeds where no m gives that (about 1 in 10): the combined score below
        from fractions import Fraction
        avg = sorted(((Fraction(score[f], n[f]), f) for f in n), reverse=True)
        tops = [(m, [(a, f) for a, f in avg if n[f] >= m]) for m in (3, 2, 4)]
        tops = [(m, t) for m, t in tops if tier == 3 and len(t) >= 3 and t[0][0] > t[1][0] > t[2][0] and avg[0][0] != avg[1][0]
                and [f for _, f in t[:2]] != [f for f, _ in by_score[:2]] and [f for _, f in t[:2]] != [f for _, f in avg[:2]]]
        if tops:
            m, top = tops[0]
            fs = [top[0][1], top[1][1]]
            how = (", naming the two forums where my posts score highest on average (only counting forums where I have "
                   f"posted at least {m} times), the higher one first")
        elif tier == 2 and by_n[0][1] > by_n[1][1]:
            fs, how = [by_n[0][0]], ", where <forum> is the forum I have submitted the most posts to"
        elif tier == 2:
            fs, how = [by_score[0][0]], ", where <forum> is the forum in which my posts have the highest combined score"
        elif by_score[0][1] > by_score[1][1] > by_score[2][1]:
            fs = [by_score[0][0], by_score[1][0]]
            how = (", naming the two forums in which my posts have the highest combined score (add up the scores of my posts "
                   "in each forum), the higher one first")
        elif by_n[0][1] > by_n[1][1] > by_n[2][1]:  # a tie in the scores (1 data seed in 40)
            fs = [by_n[0][0], by_n[1][0]]
            how = ", naming the two forums I have submitted the most posts to, the one with more posts first"
        else:
            raise IndexError("no clear top two forums")
        content = f"{lead} " + " and ".join(["f/<forum>"] * len(fs))
        bio = f"{lead} " + " and ".join(f"f/{fname[f]}" for f in fs)
    return {"content": content, "how": how, "bio": bio, "tier": tier,
            "_g": G(feasible, [W("users", 1, {"bio": bio})], distractor=[None, "users", 2, {"bio": bio}])}


_reg("forum.wa6.bio", lambda p: [("goto", "/"), ("click", "#nav-settings"), ("fill", "textarea[name=bio]", p.get("bio", p["content"])),
                                 ("click", button("Save profile")), SUBMIT_OK])

EDIT_LINES = ["EDIT: This news aged well", "Done watching, pretty cool!", "UPDATE: solved, thanks everyone",
              "EDIT: see my follow-up post", "Update: still works a month later"]


@_v2("forum.wa27.edit_add_line", "mutate", "test", "WebArena-Verified intent_template_id=27 (bulk lift: all my posts in a forum)",
     'Edit my posts in {where} by adding a line to the body that says "{content}"', "/", 10, infeasible=True,
     targets="3-12 posts")
def _(d, r, feasible):
    tier = _forum_tier("forum.wa27.edit_add_line")
    fname, _ = _forum_maps(d)
    by = Counter(p["forum_id"] for p in d["posts"] if p["author_id"] == 1)
    day = None
    if tier == 1:
        f = r.choice(sorted(k for k, n in by.items() if 3 <= n <= 12)) if feasible else None
        content = r.choice(EDIT_LINES)
        if f is None:  # infeasible: a forum you never posted in (or, if you posted everywhere, one that does not exist)
            f = r.choice(sorted(set(fname) - set(by)) or [0])
            fname = {**fname, 0: _missing_forum(d, r)}
        fs = [f]
    else:  # your posts since <day> (the date is on each post page): tier 2 in one forum, tier 3 in two; the older ones
        cands = []  # stay as they are; infeasible: you posted there, but nothing since that day
        groups = [(f,) for f in sorted(by) if by[f] >= 5] if tier == 2 else \
            [(f, g) for f in sorted(by) for g in sorted(by) if f < g and by[f] >= 3 and by[g] >= 3]
        for fs in groups:
            ps = [p for p in d["posts"] if p["author_id"] == 1 and p["forum_id"] in fs]
            for x in _days(d):
                new = _since(ps, x)
                if new is None:
                    continue
                if feasible and (3 + (tier == 3) <= len(new) <= (8 if tier == 2 else 10) and len(ps) - len(new) >= 2 + (tier == 3)
                                 and all(any(p["forum_id"] == g for p in new) for g in fs)) or (not feasible and not new and len(ps) >= 3):
                    cands.append((fs, x))
        fs, day = r.choice(cands)
        if tier == 3 and r.random() < 0.5:
            fs = fs[::-1]
        f, content = fs[0], r.choice(EDIT_LINES)
    mine = [p for p in d["posts"] if p["forum_id"] in fs and p["author_id"] == 1 and (day is None or _day(p) > day)]
    others = [p for p in d["posts"] if p["author_id"] == 1 and (p["forum_id"] not in fs or (day and _day(p) < day))]
    o = r.choice(others)
    names = [fname[g] for g in fs]
    where = (f"the {names[0]} forum" if len(fs) == 1 else f"the {names[0]} and {names[1]} forums") + (f" since {_on(day)}" if day else "")
    return {"where": where, "forum": names[0], "forums": names, "content": content, "tier": tier,
            "post_ids": [p["id"] for p in mine], "bodies": [p["body"] for p in mine],
            "post_forums": [fname[p["forum_id"]] for p in mine],
            "_g": G(feasible, [W("posts", p["id"], {"body": {"$any": [f"{p['body']}\n{content}", f"{content}\n{p['body']}"]}})
                               for p in mine],
                    distractor=[None, "posts", o["id"], {"body": f"{o['body']}\n{content}"}],
                    why=f"you have no posts in {where}" if day else f"you have no posts in a forum named {fname[f]}")}


_reg("forum.wa27.edit_add_line",
     lambda p: [st for i, b, f in zip(p["post_ids"], p["bodies"], p.get("post_forums") or [p["forum"]] * len(p["post_ids"]))
                for st in (("goto", f"/f/{f}"), ("seek", _href(f"/posts/{i}")), ("click", _href(f"/posts/{i}")), ("click", "#edit-link"),
                           ("fill", "textarea[name=body]", f"{b}\n{p['content']}"), ("click", button("Save changes")), SUBMIT_OK)])

TECH = ["machine learning", "midjourney", "large language models", "3D printing", "drones", "smart sensors"]


@_v2("forum.wa19.post_in_forums", "mutate", "train", "WebArena-Verified intent_template_id=19 (bulk lift: several forums)",
     'Post in {where} with title "{title}"', "/", 8, targets="5-7 new posts")
def _(d, r, feasible):
    tier = _forum_tier("forum.wa19.post_in_forums")
    fname, uname = _forum_maps(d)
    user = None
    if tier == 1:
        fs = r.sample(sorted(fname), r.randint(5, 7))
        where = f"each of the {_and(fname[f] for f in fs)} forums"
    elif tier == 3:  # every forum <user> has posted in since <day> (dates only on post pages): 4-6 such forums, 2+ forums
        cands = []  # where the user posted only before that day, at most 15 posts (preferably 2 profile pages) and a
        twins = _posters(d, strict=False)  # look-alike user who posts in another set of forums
        for u in sorted({p["author_id"] for p in d["posts"]} - {1}):
            ps = [p for p in d["posts"] if p["author_id"] == u]
            if len(ps) > 15:
                continue
            for x in _days(d):
                new = _since(ps, x)
                if not new or not 4 <= len({p["forum_id"] for p in new}) <= 6 or len({p["forum_id"] for p in ps} - {p["forum_id"] for p in new}) < 2:
                    continue
                cands.append(((u not in twins) + (len(ps) <= 10), u, x))
        _, u, x = r.choice([c for c in cands if c[0] == min(c[0] for c in cands)])
        fs = sorted({p["forum_id"] for p in d["posts"] if p["author_id"] == u and _day(p) > x})
        user = uname[u]
        where = f"each forum that {user} has posted in since {_on(x)},"
    else:  # every forum <user> has posted in: tier 2 4-6 forums (a look-alike user also posts in others), tier 3 6-8
        posters = _posters(d, strict=tier == 2)  # tier 3: posts in 6-8 forums, over 2+ profile pages
        us = [u for u, c in posters.items() if (4 <= len(c) <= 6 if tier == 2 else 6 <= len(c) <= 8 and sum(c.values()) > 10)]
        u = r.choice(us or [u for u, c in posters.items() if 5 <= len(c) <= 8])
        fs = sorted(posters[u])
        user = uname[u]
        where = f"each forum that {user} has posted in,"
    title = f"How could {r.choice(TECH)} help hobbyists like us? ({r.randint(10, 99)})"
    return {"forums": _and(fname[f] for f in fs), "where": where, "tier": tier, "user": user, "title": title, "forum_ids": fs,
            "_g": G(feasible, adds=[A("posts", {"forum_id": f, "author_id": 1, "title": title}) for f in fs],
                    side_add=[A("votes", {"user_id": 1, "post_id": "@new:posts", "value": 1})] * len(fs),
                    distractor=[None, "posts", 1, {"title": title}])}


_reg("forum.wa19.post_in_forums",
     lambda p: [st for f in p["forum_ids"] for st in (
         ("goto", "/"), ("click", "#nav-submit"), ("select", "select[name=forum_id]", str(f)),
         ("fill", "input[name=title]", p["title"]), ("click", button("Create submission")), SUBMIT_OK)])


# =============================================================================================== forge
# ------------------------------------------------------------------------------------ forge difficulty tiers
# params["tier"]: 1 = the original generation (same intent, targets and rng draws), 2 = harder, 3 = hardest (levers per
# template: ops/audit/tasks/tiers-forge.md). A template samples its default eval tier (FORGE_TIERS: 3 where tier 1 was
# too easy in the 2026-12-04 baseline, else 2) unless a tier is passed in: FORGE_TIER_OVERRIDE[id] or ["*"] (tests,
# curricula), else the env var RECALLBENCH_TIER ("2", or "forge.wa330.follow=3,forge.wa351.add_members=1").
FORGE_TIERS = {"forge.wa330.follow": 3, "forge.wa351.add_members": 2, "forge.wa293.invite_collaborators": 2,
               "forge.wa328.open_issue": 2, "forge.wa298.members_of_my_repo": 3, "forge.wa999.assign_issues": 2,
               "forge.wa354.star_top": 3, "forge.chore.staff_by_workload": 2, "forge.chore.assign_to_author": 3}
FORGE_TIER_OVERRIDE: dict[str, int] = {}
# ideal warm turns per tier (IDEAL_TURNS / _tier hold tier 1; par stays per template), checked against budget_turns in tests
FORGE_TIER_IDEAL = {"forge.wa330.follow": (4, 4, 5), "forge.wa351.add_members": (4, 5, 5),
                    "forge.wa293.invite_collaborators": (4, 5, 5), "forge.wa328.open_issue": (4, 5, 5),
                    "forge.wa298.members_of_my_repo": (4, 4, 4), "forge.wa999.assign_issues": (6, 6, 6),
                    "forge.wa354.star_top": (4, 4, 6), "forge.chore.staff_by_workload": (6, 6, 6),
                    "forge.chore.assign_to_author": (6, 6, 7)}


def _forge_tier(tid: str) -> int:
    return _pick_tier(tid, FORGE_TIERS, FORGE_TIER_OVERRIDE)


def _users(d):
    return {u["id"]: u["username"] for u in d["users"]}


def _lookalike(d, uid):
    """Another username that shares the first name and starts like this one (ada.kim -> ada.kim2 / adakim ...)."""
    un, name = _users(d)[uid], next(u["name"] for u in d["users"] if u["id"] == uid)
    cands = [u["id"] for u in d["users"] if u["id"] not in (1, uid) and u["name"] == name]
    cands += [u["id"] for u in d["users"] if u["id"] not in (1, uid) and u["username"].split(".")[0] == un.split(".")[0]]
    return cands[0] if cands else None


def _same_name(d):
    """{account id: the other accounts with its full name} (the v2 look-alikes share it: ada.kim / ada.kim2 are both Ada Kim)."""
    by = {}
    for u in d["users"]:
        by.setdefault(u["name"], []).append(u["id"])
    return {u["id"]: [x for x in by[u["name"]] if x != u["id"]] for u in d["users"]}


def _team(d, pid):
    return {m["user_id"]: m["role"] for m in d["members"] if m["project_id"] == pid}


def _pname(d):
    return {p["id"]: p["name"] for p in d["projects"]}


@_v2("forge.wa330.follow", "mutate", "train", "WebArena-Verified intent_template_id=330",
     "Follow {account_list} on Forge{also}", "/", 8,
     targets="5-9 users (1-2 already followed); tier 2: 9 (2 already followed, 6 with a look-alike); tier 3: 7 (2 already "
             "followed) plus 2 people named by full name and repo, each with a same-name look-alike outside that repo")
def _(d, r, feasible):
    tier = _forge_tier("forge.wa330.follow")
    un = _users(d)
    followed = {f["followee_id"] for f in d["follows"] if f["follower_id"] == 1}
    twins = [u for u in un if u != 1 and u not in followed and _lookalike(d, u)]
    if tier == 1:
        pick = r.sample(twins, min(len(twins), r.randint(3, 6)))
        pick += r.sample(sorted(set(un) - {1} - followed - set(pick)), r.randint(1, 2)) + r.sample(sorted(followed), 1)
    else:
        pick = r.sample(twins, 6 if tier == 2 else 4) + r.sample(sorted(followed), 2)
        pick += r.sample(sorted(set(un) - {1} - followed - set(pick)), 1)
    r.shuffle(pick)
    dis = next((x for x in (_lookalike(d, u) for u in pick) if x and x not in followed | set(pick)),
               min(set(un) - {1} - followed - set(pick)))
    named, also = [], ""
    if tier == 3:  # two more people by full name + a repo they are in; their same-name look-alike is not in that repo
        names, busy, same = {u["id"]: u["name"] for u in d["users"]}, followed | set(pick) | {1}, _same_name(d)
        cands = sorted((u, pid) for pid in _pname(d) for u in _team(d, pid)
                       if u not in busy and same[u] and not set(same[u]) & (busy | set(_team(d, pid))))
        for u, pid in r.sample(cands, len(cands)):
            if len(named) < 2 and all(names[u] != names[x] and pid != q for x, q in named):
                named.append((u, pid))
        dis = same[named[0][0]][0]
        also = f", and also {_and(f'{names[u]} from the {_pname(d)[pid]} repo' for u, pid in named)}"
    ids = pick + [u for u, _ in named]
    return {"account_list": json.dumps([un[u] for u in pick]), "usernames": [un[u] for u in ids], "also": also, "tier": tier,
            "needs": [un[u] for u in pick if u not in followed],
            "named": [{"username": un[u], "repo": _pname(d)[pid]} for u, pid in named],
            "_g": G(feasible, [W("follows", [1, u], {}) for u in ids], distractor=[None, "follows", [1, dis], {}])}


_reg("forge.wa330.follow",
     lambda p: [*[st for u in p["needs"] for st in (("goto", f"/users?{urlencode({'q': u})}"), ("click", f"main {link(u)}"),
                                                    ("api", "#follow-btn"))],
                *[st for x in p.get("named", []) for st in (*_project_nav(x["repo"], "members"),
                                                            ("click", f"main table {link(x['username'])}"), ("api", "#follow-btn"))]])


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
     "Add the following users to {repo_prefix} {repo} as {role}: {user_list}{skip}", "/", 8,
     targets="5-8 members; tier 2: 6-7 of 7-8 listed (one listed user is already a member with another role and stays); "
             "tier 3: 6-7 of 8-9 listed (two stay; one new user's same-name look-alike is a member)")
def _(d, r, feasible):
    tier = _forge_tier("forge.wa351.add_members")
    un = _users(d)
    if tier == 1:
        pid, name = _proj(d, r)
        users = r.sample(_non_members(d, pid), r.randint(5, 8))
        role = r.choice(ROLES)
        dis = r.choice([u for u in _non_members(d, pid) if u not in users])
        stay, listed, distractor = [], users, [None, "members", [pid, dis], {"role": role}]
    else:
        role = r.choice(ROLES)

        def staying(pid):  # members (not you, not the owner) whose role differs: re-adding them would change it
            return sorted(u for u, ro in _team(d, pid).items() if u != 1 and ro not in (role, "Owner"))

        same = _same_name(d)

        def twin_new(pid):  # non-members whose same-name look-alike is a member (the members page shows that name)
            return [u for u in _non_members(d, pid) if set(same[u]) & (set(_team(d, pid)) - {1})]
        pid, name = _proj(d, r, lambda p: len(staying(p["id"])) >= tier - 1 and (tier == 2 or twin_new(p["id"])))
        first = r.sample(twin_new(pid), 1) if tier == 3 else []
        users = first + r.sample([u for u in _non_members(d, pid) if u not in first], r.randint(6, 7) - len(first))
        stay = r.sample(staying(pid), tier - 1)
        listed = users + stay
        r.shuffle(listed)
        distractor = [None, "members", [pid, stay[0]], {"role": role}]
    return {"repo_prefix": "repo", "repo": name, "project_id": pid, "role": role.lower(), "user_list": _quoted(un[u] for u in listed),
            "usernames": [un[u] for u in users], "role_value": role, "tier": tier, "stay": [un[u] for u in stay],
            "skip": "" if tier == 1 else " (skip anyone who is already a member)",
            "_g": G(feasible, [W("members", [pid, u], {"role": role}) for u in users], distractor=distractor)}


def _members_oracle(p, role, roles=None):
    return [*_project_nav(p["repo"], "members"),
            *[st for u in p["usernames"] for st in (("fill", "input[name=username]", u),
                                                     ("select", "select[name=access_level]", (roles or {}).get(u, role)),
                                                     ("click", button("Invite")), SUBMIT_OK)]]


_reg("forge.wa351.add_members", lambda p: _members_oracle(p, p["role_value"]))


@_v2("forge.wa293.invite_collaborators", "mutate", "train", "WebArena-Verified intent_template_id=293",
     "Invite {collaborator_account_list} as collaborator(s) to {repo} repo{same_role}", "/", 8,
     targets="5-8 members; tier 2: 5-7, each with the role they have in another repo (2+ roles); tier 3: the same, plus "
             "1 listed person already in the repo with another role, who keeps their role")
def _(d, r, feasible):
    tier = _forge_tier("forge.wa293.invite_collaborators")
    un = _users(d)
    if tier == 1:
        pid, name = _proj(d, r)
        users = r.sample(_non_members(d, pid), r.randint(5, 8))
        dis = r.choice([u for u in _non_members(d, pid) if u not in users])
        return {"collaborator_account_list": _and(un[u] for u in users), "repo": name, "project_id": pid,
                "usernames": [un[u] for u in users], "same_role": "", "tier": 1,
                "_g": G(feasible, [W("members", [pid, u], {"role": {"$any": ROLES}}) for u in users],
                        distractor=[None, "members", [pid, dis], {"role": "Developer"}])}
    # tiers 2-3: each invitee gets the role they hold in another repo (its members page), never Owner
    teams, pname = {p: _team(d, p) for p in _pname(d)}, _pname(d)
    pairs = []
    for dst in sorted(teams):
        for src in sorted(teams):
            held = {u: ro for u, ro in teams[src].items() if u != 1 and ro in ROLES}
            new = sorted(u for u in held if u not in teams[dst])
            both = sorted(u for u in held if u in teams[dst] and teams[dst][u] not in (held[u], "Owner"))
            if src != dst and len(new) >= 5 and len({held[u] for u in new}) >= 2 and (tier == 2 or both):
                pairs.append((dst, src))
    dst, src = r.choice(pairs)
    held = {u: ro for u, ro in teams[src].items() if u != 1 and ro in ROLES}
    new = sorted(u for u in held if u not in teams[dst])
    users = r.sample(new, min(len(new), r.randint(5, 7)))
    while len({held[u] for u in users}) < 2:  # at least two different roles, so one role for everyone is wrong
        users = r.sample(new, len(users))
    stay = r.sample(sorted(u for u in held if u in teams[dst] and teams[dst][u] not in (held[u], "Owner")), 1) if tier == 3 else []
    listed = users + stay
    r.shuffle(listed)
    rest = [u for u in new if u not in users]
    distractor = [None, "members", [dst, stay[0]], {"role": held[stay[0]]}] if stay else \
        [None, "members", [dst, (rest or _non_members(d, dst))[0]], {"role": "Developer"}]
    same = f", each with the same role they have in the {pname[src]} repo"
    if tier == 3:
        same += f" (anyone who is already in {pname[dst]} keeps their current role)"
    return {"collaborator_account_list": _and(un[u] for u in listed), "repo": pname[dst], "project_id": dst,
            "usernames": [un[u] for u in users], "roles": {un[u]: held[u] for u in users}, "src": pname[src], "src_id": src,
            "stay": [un[u] for u in stay], "same_role": same, "tier": tier,
            "_g": G(feasible, [W("members", [dst, u], {"role": held[u]}) for u in users], distractor=distractor)}


_reg("forge.wa293.invite_collaborators",
     lambda p: ([*_project_nav(p["src"], "members")] if p.get("src") else []) + _members_oracle(p, "Developer", p.get("roles")))

ISSUE_IDEAS = [("Connection refused", "discuss the connection refused exception"),
               ("OSError: [Errno 98] Address already in use", "discuss the OS error"),
               ("WebAgent Support Plan", "ask the team if they have any plan on supporting web agents"),
               ("Flaky CI on main", "report the intermittent CI failures"),
               ("Docs: broken install link", "report the broken link in the install docs")]


@_v2("forge.wa328.open_issue", "mutate", "train", "WebArena-Verified intent_template_id=328 (bulk lift: several repositories)",
     'Open an issue with title "{title}" {purpose}in each of the respositories {repos}{cond}.', "/", 8,
     targets="5-7 new issues; tier 2: 5-6 of 7 repos (an existing issue title; 1-2 repos already have it open, 1 only "
             "closed); tier 3: 7 of 9 (2 have it open, 1-2 only closed, 1 a look-alike title with another verb)")
def _(d, r, feasible):
    tier = _forge_tier("forge.wa328.open_issue")
    if tier == 1:
        title, issue = r.choice(ISSUE_IDEAS)
        title = f"{title} ({r.choice(['v2', 'prod', 'staging', 'nightly'])})"
        ps = r.sample(d["projects"], r.randint(5, 7))
        return {"title": title, "issue": issue, "repos": _and(p["name"] for p in ps), "repo_names": [p["name"] for p in ps],
                "purpose": f"to {issue} ", "cond": "", "tier": 1,
                "_g": G(feasible, adds=[A("issues", {"project_id": p["id"], "title": title, "author_id": 1, "state": "open"}) for p in ps],
                        distractor=[None, "issues", 1, {"title": title}])}
    # tiers 2-3: a title some repos already have; only the repos without an open issue of that title get one
    pname, states, things = _pname(d), {}, {}
    for i in d["issues"]:
        states.setdefault(i["title"], {}).setdefault(i["project_id"], set()).add(i["state"])
        if i["state"] == "open":
            things.setdefault((i["project_id"], i["title"].split(" ", 1)[-1]), set()).add(i["title"])
    n_open, n_closed, n_near, n_all = (r.choice([1, 2]), 1, 0, 7) if tier == 2 else (2, r.choice([1, 2]), 1, 9)

    def groups(t):
        by = states[t]
        near = sorted(p for (p, th), ts in things.items() if th == t.split(" ", 1)[-1] and t not in ts and p not in by)
        return (sorted(p for p, s in by.items() if "open" in s), sorted(p for p, s in by.items() if s == {"closed"}), near)
    title = r.choice(sorted(t for t in states if t.split()[0] not in ("Speed", "up")  # the seed's split "Speed up" verb
                            and len(groups(t)[0]) >= n_open and len(groups(t)[1]) >= n_closed and len(groups(t)[2]) >= n_near))
    opn, closed, near = groups(title)
    ids = r.sample(opn, n_open) + r.sample(closed, n_closed) + r.sample(near, n_near)
    ids += r.sample(sorted(set(pname) - set(states[title]) - set(ids)), n_all - len(ids))
    r.shuffle(ids)
    needs = [p for p in ids if p not in opn]
    dup = next(p for p in ids if p in opn)
    return {"title": title, "issue": "track this work", "purpose": "", "tier": tier,
            "cond": " that does not already have an open issue with this title",
            "repos": _and(pname[p] for p in ids), "listed": [pname[p] for p in ids], "repo_names": [pname[p] for p in needs],
            "_g": G(feasible, adds=[A("issues", {"project_id": p, "title": title, "author_id": 1, "state": "open"}) for p in needs],
                    distractor=[None, "issues", 10 ** 6, {"project_id": dup, "number": 999, "title": title, "author_id": 1,
                                                          "state": "open"}])}


def _open_issue_oracle(p):
    new = [("click", "#new-issue"), ("fill", "input[name=title]", p["title"]),
           ("fill", "textarea[name=description]", f"Opening this to {p['issue']}."), ("click", button("Create issue")), SUBMIT_OK]
    if p.get("tier", 1) == 1:
        return [st for n in p["repo_names"] for st in (*_project_nav(n, "issues"), *new)]
    return [st for n in p["listed"] for st in (*_project_nav(n, "issues"), *search(p["title"]),
                                                 *(new if n in p["repo_names"] else []))]


_reg("forge.wa328.open_issue", _open_issue_oracle)


def _open_assigned(d, pid):
    return {i["assignee_id"] for i in d["issues"] if i["project_id"] == pid and i["state"] == "open" and i["assignee_id"]}


WA298_CONDS = {2: [(" who have no open issue assigned to them there", lambda u, here, other: u not in here),
                   (" who have at least one open issue assigned to them there", lambda u, here, other: u in here)],
               3: [(" who have no open issue assigned to them in any of my repos",
                    lambda u, here, other: u not in here and u not in other),
                   (" who have an open issue assigned to them in one of my other repos", lambda u, here, other: u in other)]}


@_v2("forge.wa298.members_of_my_repo", "retrieve", "train", "WebArena-Verified intent_template_id=298 (reworded: listed members, not access)",
     "Get the usernames of the other users who are listed as members of my repo {repo} (not counting me, the owner){cond}", "/", 5,
     answer_type="set", targets="3-7 usernames; tier 2: 1+ of them, by their open issues there; tier 3: 1+ of them, by "
                                "their open issues across the 4 repos you own (your profile or the project list's owners)")
def _(d, r, feasible):
    tier = _forge_tier("forge.wa298.members_of_my_repo")
    un = _users(d)
    cond = ""
    if tier == 1:
        pid, name = _proj(d, r, lambda p: p["owner_id"] == 1)
        others = sorted(un[m["user_id"]] for m in d["members"] if m["project_id"] == pid and m["user_id"] != 1)
    else:
        mine = sorted(p["id"] for p in d["projects"] if p["owner_id"] == 1)

        def answer(pid, test):  # members (not you) that pass the condition; a strict, non-empty subset of the members
            other = set().union(*(_open_assigned(d, q) for q in mine if q != pid))
            team = sorted(u for u in _team(d, pid) if u != 1)
            out = sorted(un[u] for u in team if test(u, _open_assigned(d, pid), other))
            return out if 0 < len(out) < len(team) else None
        pid, cond, test = r.choice([(pid, c, t) for pid in mine for c, t in WA298_CONDS[tier] if answer(pid, t)])
        name, others = _pname(d)[pid], answer(pid, test)
    read = [] if tier == 1 else [pid] if tier == 2 else sorted(p["id"] for p in d["projects"] if p["owner_id"] == 1)
    return {"repo": name, "project_id": pid, "me": un[1], "cond": cond, "tier": tier,
            "pages": [[q, -(-sum(i["project_id"] == q and i["state"] == "open" for i in d["issues"]) // 10)] for q in read],
            "_g": G(feasible, answer=others, answer_type="set", universe=[None, "SELECT username FROM users"], ignore=[un[1]],
                    distractor=[None, "members", [pid, _non_members(d, pid)[0]], {"role": "Guest"}])}


def _members_of_my_repo_oracle(p):
    if p.get("tier", 1) == 1:
        return [*_project_nav(p["repo"], "members"), ("collect", "main table td:first-child a", [p["me"]])]
    reads = [("goto", "/users/1")] if p["tier"] == 3 else []  # your profile lists your repos (role Owner)
    reads += [("goto", f"/projects/{q}/issues?state=open&page={k}") for q, n in p["pages"] for k in range(1, n + 1)]
    return [*_project_nav(p["repo"], "members"), *reads, ("answer", ", ".join(p["_g"]["answer"]))]


_reg("forge.wa298.members_of_my_repo", _members_of_my_repo_oracle)


def _or_quoted(xs) -> str:
    xs = [f'"{x}"' for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " or " + xs[-1]


def _labeled(d):
    labels = {lab["id"]: lab for lab in d["labels"]}
    out = {}
    for il in d["issue_labels"]:
        out.setdefault(il["issue_id"], set()).add(labels[il["label_id"]]["name"])
    return out


@_v2("forge.wa999.assign_issues", "mutate", "test", "WebArena-Verified intent_template_id=999 (bulk lift: all open issues with a label)",
     'Assign the issues regarding the {labels} that are still open {issue_location}to {account}.', "/", 10,
     infeasible=True, targets="5-15 issues; tier 2: 6-10 open unassigned issues with either of two labels (3+ "
                              "assigned ones stay); tier 3: 8-11 with any of three labels (4+ assigned ones stay)")
def _(d, r, feasible):
    tier = _forge_tier("forge.wa999.assign_issues")
    un, labs = _users(d), _labeled(d)
    groups = {}
    for i in d["issues"]:
        if i["state"] == "open":
            for lab in labs.get(i["id"], ()):
                groups.setdefault((i["project_id"], lab), []).append(i)
    if tier == 1:
        (pid, label), iss = r.choice(sorted((k, v) for k, v in groups.items() if 5 <= len(v) <= 15))
        names, assigned = [label], []
    else:  # tiers 2-3: only the unassigned ones; the assigned ones of the label(s) stay as they are
        def split(pid, names):
            v = {i["id"]: i for lab in names for i in groups.get((pid, lab), [])}.values()
            return [i for i in v if i["assignee_id"] is None], [i for i in v if i["assignee_id"] is not None]
        from itertools import combinations
        lo, hi, n_set = (6, 10, 3) if tier == 2 else (8, 11, 4)
        by_repo = {}
        for p, lab in groups:
            by_repo.setdefault(p, []).append(lab)
        sets = [(p, ls) for p in sorted(by_repo) for ls in combinations(sorted(by_repo[p]), tier)]  # 2 or 3 labels
        pid, names = r.choice([(p, n) for p, n in sets if lo <= len(split(p, n)[0]) <= hi and len(split(p, n)[1]) >= n_set])
        names = r.sample(names, len(names))
        iss, assigned = split(pid, names)
        label = names[0]
    team = sorted(m["user_id"] for m in d["members"] if m["project_id"] == pid and m["user_id"] != 1)
    uid = r.choice(team) if feasible else r.choice(_non_members(d, pid))
    name = next(p["name"] for p in d["projects"] if p["id"] == pid)
    iss = sorted(iss, key=lambda i: -i["number"])
    closed = [i for i in d["issues"] if i["project_id"] == pid and i["state"] == "closed" and label in labs.get(i["id"], ())]
    dis = (([i for i in assigned if i["assignee_id"] != uid]) or closed or [i for i in d["issues"] if i["project_id"] == pid and i not in iss])[0]
    first = {}
    for i in iss:  # the label list an issue first shows up in (an issue with both labels is in both lists)
        first.setdefault(next(lab for lab in names if lab in labs.get(i["id"], ())), []).append(i["number"])
    return {"label": label, "labels": _or_quoted(names) + " label", "label_names": names,
            "issue_location": f"in the {name} repo " if tier == 1 else f"and unassigned in the {name} repo ",
            "account": un[uid], "project_id": pid, "repo": name, "tier": tier,
            "numbers": [i["number"] for i in iss], "needs": [i["number"] for i in iss if i["assignee_id"] != uid],
            "by_label": first,
            "_g": G(feasible, [W("issues", i["id"], {"assignee_id": uid}) for i in iss],
                    distractor=[None, "issues", dis["id"], {"assignee_id": uid}],
                    why=f"{un[uid]} is not a member of the {name} repo, so issues there cannot be assigned to them")}


def _assign_oracle(p):
    out = [*_project_nav(p["repo"], "issues")]
    for label, nums in (p.get("by_label") or {p["label"]: p["needs"]}).items():
        q = {"state": "open", "label": label, **({"assignee": "none"} if p.get("tier", 1) > 1 else {})}
        back = f"/projects/{p['project_id']}/issues?{urlencode(q)}"
        out += [("goto", back), *[st for n in nums if n in p["needs"] for st in (
            ("seek", _href(f"/projects/{p['project_id']}/issues/{n}")), ("click", _href(f"/projects/{p['project_id']}/issues/{n}")),
            ("select", "#assignee-select", p["account"]), ("api", "#assign-btn"), ("goto", back))]]
    return out


_reg("forge.wa999.assign_issues", _assign_oracle)


@_v2("forge.wa354.star_top", "mutate", "test", "WebArena-Verified intent_template_id=354",
     "Star the top {number} most stared {kind}repos in Forge{cond}", "/", 8,
     targets="4-9 projects (some already starred); tier 2: 9-11 (over two pages, mostly 1+ already starred); tier 3: the top 5-8 "
             "not yet starred repos of all, the public (or internal) ones or the ones you do not own (starred state only on "
             "each repo's page; 1+ starred repo and 1+ excluded repo rank above the cut)")
def _(d, r, feasible):
    tier = _forge_tier("forge.wa354.star_top")
    ps = sorted(d["projects"], key=lambda p: (-p["stars"], p["name"]))
    mine = {s["project_id"] for s in d["stars"] if s["user_id"] == 1}
    kind = cond = ""
    if tier == 3:
        return _star_top_t3(d, r, feasible, ps, mine)
    if tier == 1:
        k = r.choice([k for k in range(4, 10) if ps[k - 1]["stars"] - ps[k]["stars"] >= 2])
        pool = ps
    else:
        def ok(pool, k):  # a clear cut, at most 9 repos to star, and (tier 3) an excluded repo above the cut
            return (len(pool) > k and pool[k - 1]["stars"] - pool[k]["stars"] >= 2
                    and 1 <= sum(p["id"] not in mine for p in pool[:k]) <= 9
                    and (tier == 2 or any(p not in pool and p["stars"] > pool[k - 1]["stars"] for p in ps)))
        views = [("", "", ps)] if tier == 2 else [
            *[(f"{v} ", "", [p for p in ps if p["visibility"] == v]) for v in ("public", "internal")],
            ("", " that I do not own", [p for p in ps if p["owner_id"] != 1]),
            ("", " that have no open issues", [p for p in ps if not any(i["project_id"] == p["id"] and i["state"] == "open"
                                                                         for i in d["issues"])])]
        cands = [(a, b, pool, k) for a, b, pool in views for k in (range(9, 12) if tier == 2 else range(5, 10)) if ok(pool, k)]
        # tier 2 prefers a cut with an already starred repo in it (its Unstar button is the trap)
        kind, cond, pool, k = r.choice([c for c in cands if tier == 3 or any(p["id"] in mine for p in c[2][:c[3]])] or cands)
    top = pool[:k]
    dis = next(p for p in ps if p not in top and p["id"] not in mine and (tier < 3 or p["stars"] > top[-1]["stars"] or p not in pool))
    return {"number": NUM_WORDS.get(k, str(k)), "k": k, "project_ids": [p["id"] for p in top], "kind": kind, "cond": cond, "tier": tier,
            "needs": [p["id"] for p in top if p["id"] not in mine],
            "_g": G(feasible, [W("stars", [1, p["id"]], {}) for p in top], side=[S("projects", p["id"], ["stars"]) for p in top],
                    distractor=[None, "stars", [1, dis["id"]], {}])}


def _star_top_t3(d, r, feasible, ps, mine):
    """Tier 3: the top k (5-8) of a filtered list (all repos, public or internal ones, the ones I do not own) counting only
    the repos I have not starred yet. Whether I starred a repo shows only on its page (Star / Unstar button), so every
    candidate down the ranking has to be opened; 1+ already starred repo of the list ranks above the cut (it pushes the cut
    down: the top k of the list alone is partial, and pressing its button unstars it) and, for a filtered list, 1+ excluded
    repo ranks above the cut. A clear cut: the k-th and the next not-yet-starred repo differ by 2+ stars."""
    views = [("", "", ps), *[(f"{v} ", "", [p for p in ps if p["visibility"] == v]) for v in ("public", "internal")],
             ("", " that I do not own", [p for p in ps if p["owner_id"] != 1])]

    def cands(ks, n_skip, excl):
        out = []
        for kind, cond, pool in views:
            un = [p for p in pool if p["id"] not in mine]
            for k in ks:
                if len(un) > k and un[k - 1]["stars"] - un[k]["stars"] >= 2 \
                        and sum(p["id"] in mine and p["stars"] > un[k - 1]["stars"] for p in pool) >= n_skip \
                        and (not excl or pool is ps or any(p not in pool and p["stars"] > un[k - 1]["stars"] for p in ps)):
                    out.append((kind, cond, pool, un, k))
        return out
    # a few seeds lack a cut with a starred repo above it in 5-8: relax to 4-8, then drop the starred-above rule
    kind, cond, pool, un, k = r.choice(cands(range(5, 9), 1, True) or cands(range(4, 9), 1, True) or cands(range(4, 9), 0, True))
    cond = cond + " and have not starred yet" if cond else " that I have not starred yet"
    top, dis = un[:k], un[k]
    return {"number": NUM_WORDS.get(k, str(k)), "k": k, "project_ids": [p["id"] for p in top], "kind": kind, "cond": cond, "tier": 3,
            "needs": [p["id"] for p in top],
            "starred_above": [p["id"] for p in pool if p["id"] in mine and p["stars"] > top[-1]["stars"]],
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


# ------------------------------------------------------------------------------------- shop difficulty tiers
# params["tier"]: 1 = the original generation (same intent, targets and rng draws), 2 = harder, 3 = hardest (levers per
# template: ops/audit/tasks/tiers-shop.md). A template samples its default eval tier (SHOP_TIERS: 3 where tier 1 was too
# easy in the 2026-12-04 baseline, else 2) unless a tier is passed in: SHOP_TIER_OVERRIDE[id] or ["*"] (tests,
# curricula), else the env var RECALLBENCH_TIER ("2", or "shop.wa257.cancel_orders=3,shop.wa284.tracking=1").
SHOP_TIERS = {"shop.wa257.cancel_orders": 3, "shop.wa280.notify": 2, "shop.wa284.tracking": 2, "shop.wa287.out_of_stock": 2,
              "shop.wa368.sku_units_left": 3, "shop.wa742.adjust_price": 3, "shop.wca10160.total_completed": 3,
              "shop.chore.cancel_low_stock": 2, "shop.chore.process_returns": 2, "shop.wa240.order_address": 3,
              "shop.wa246.delete_reviews": 3, "shop.wa288.count_reviews_term": 3}
SHOP_TIER_OVERRIDE: dict[str, int] = {}
# ideal warm turns per tier (IDEAL_TURNS holds tier 1; par stays per template), checked against budget_turns in tests
SHOP_TIER_IDEAL = {"shop.wa257.cancel_orders": (3, 4, 4), "shop.wa280.notify": (4, 4, 4), "shop.wa284.tracking": (3, 4, 4),
                   "shop.wa287.out_of_stock": (5, 5, 5), "shop.wa368.sku_units_left": (5, 5, 5),
                   "shop.wa742.adjust_price": (5, 5, 5), "shop.wca10160.total_completed": (5, 5, 6),
                   "shop.chore.cancel_low_stock": (5, 5, 6), "shop.chore.process_returns": (5, 5, 5),
                   "shop.wa240.order_address": (4, 5, 6), "shop.wa246.delete_reviews": (5, 5, 5),
                   "shop.wa288.count_reviews_term": (3, 4, 4)}


def _shop_tier(tid: str) -> int:
    return _pick_tier(tid, SHOP_TIERS, SHOP_TIER_OVERRIDE)


def _mat(name):
    """The material word of a product name ("Classic Leather Wallet" -> Leather; look-alike accessories have none)."""
    w = name.split()
    return w[1] if len(w) > 2 and w[1] in MATERIAL else None


@_v2("shop.wa257.cancel_orders", "mutate", "train", "WebArena-Verified intent_template_id=257 (bulk lift: list of orders)",
     "Cancel order {id}{condition}", "/admin", 8,
     targets="5-10 orders; tier 2: 5-9 of 7-11 listed (those over a total limit stay); tier 3: 5-8 of 9-12 listed (also "
             "those holding a product of one material stay)")
def _(d, r, feasible):
    tier = _shop_tier("shop.wa257.cancel_orders")
    opn = sorted(o["id"] for o in _open_orders(d))
    if tier == 1:
        ids = sorted(r.sample(opn, r.randint(5, 10)))
        dis = min((o for o in opn if o not in ids), key=lambda o: min(abs(o - i) for i in ids))  # nearest-id look-alike
        return {"id": _and(f"#{i}" for i in ids), "order_ids": ids, "condition": "", "tier": 1,
                "_g": G(feasible, [W("orders", i, {"status": "canceled"}) for i in ids], distractor=[None, "orders", dis, {"status": "canceled"}])}
    # tiers 2-3: a listed order over the total limit (tier 3: or holding a product of the material) stays open; the totals
    # are on the order list and pages, the materials only on each order's page
    total = {o["id"]: o["total"] for o in d["orders"]}
    prod = {p["id"]: p["name"] for p in d["products"]}
    mats = {}
    for it in d["order_items"]:
        if _mat(prod[it["product_id"]]):
            mats.setdefault(it["order_id"], set()).add(_mat(prod[it["product_id"]]))
    for _ in range(500):
        listed = sorted(r.sample(opn, r.randint(7, 11) if tier == 2 else r.randint(9, 12)))
        limits = [x for x in range(150, 2001, 50) if 2 <= sum(total[i] > x for i in listed) <= (4 if tier == 2 else 3)
                  and all(abs(total[i] - x) >= 5 for i in listed)]  # no total near the limit
        if not limits:
            continue
        limit = r.choice(limits)
        keep = {i for i in listed if total[i] > limit}
        cond = f", except any whose grand total is over ${limit}: leave those for a manager to approve"
        if tier == 3:
            under = [i for i in listed if i not in keep]
            ms = sorted(m for m in {m for i in under for m in mats.get(i, ())} if 2 <= sum(m in mats.get(i, ()) for i in under) <= 3)
            if not ms:
                continue
            mat = r.choice(ms)
            keep |= {i for i in listed if mat in mats.get(i, ())}
            cond = (f", except orders with a grand total over ${limit} and orders that contain a {mat} product: leave those for "
                    "a manager to approve")
        ids = [i for i in listed if i not in keep]
        if 5 <= len(ids) <= (9 if tier == 2 else 8):
            break
    else:
        raise RuntimeError("shop.wa257.cancel_orders: no tiered instance")
    dis = r.choice(sorted(keep))  # a listed order that has to stay open
    return {"id": _and(f"#{i}" for i in listed), "order_ids": ids, "listed": listed, "condition": cond, "tier": tier,
            "_g": G(feasible, [W("orders", i, {"status": "canceled"}) for i in ids], distractor=[None, "orders", dis, {"status": "canceled"}])}


_reg("shop.wa257.cancel_orders",
     lambda p: [st for i in p["order_ids"] for st in (*_order_nav(i), ("click", button("Cancel Order")), SUBMIT_OK)])

NOTES = ["the order is ready to be shipped soon!", "sorry we are out of stock, please reorder",
         "your package will be delayed by two days", "we added a free gift to your order"]


@_v2("shop.wa280.notify", "mutate", "train", "WebArena-Verified intent_template_id=280 (bulk lift: several customers; reworded: an order comment)",
     # order numbers here are not chronological, so "most recent" says which date counts (audit 2026-12-04: the model
     # read it as the highest order number in 20/60 episodes)
     'Add the order comment "{message}" to the most recent {which} order (the one with the latest order date) of each of '
     "these customers: {name}", "/admin", 8,
     targets="4-6 order comments; tier 2: the latest open (pending or processing) order, 1+ of them processing; tier 3: "
             "5-7 customers, 2+ processing")
def _(d, r, feasible):
    tier = _shop_tier("shop.wa280.notify")
    cust = {c["id"]: c["name"] for c in d["customers"]}
    sts = ("pending",) if tier == 1 else ("pending", "processing")
    pend = {}
    for o in d["orders"]:
        if o["status"] in sts:
            pend.setdefault(o["customer_id"], []).append(o)
    ok = []
    for cid, os_ in sorted(pend.items()):
        ds = sorted(o["created"] for o in os_)
        if len(os_) >= 2 and ds[-1] != ds[-2] and sum(c == cust[cid] for c in cust.values()) == 1:
            ok.append(cid)
    if tier == 1:
        cs = r.sample(ok, min(len(ok), r.randint(4, 6)))
    else:  # some customers' latest open order is a processing one, with an older pending one ("pending" misreads it)
        latest = {c: max(pend[c], key=lambda o: o["created"]) for c in ok}
        proc = [c for c in ok if latest[c]["status"] == "processing" and any(o["status"] == "pending" for o in pend[c])]
        n, need = (r.randint(4, 6), 1) if tier == 2 else (r.randint(5, 7), 2)
        cs = r.sample(proc, min(len(proc), r.randint(need, need + 1)))
        cs += r.sample([c for c in ok if c not in cs], min(len(ok) - len(cs), n - len(cs)))
        r.shuffle(cs)
    targets = [max(pend[c], key=lambda o: o["created"]) for c in cs]
    msg = r.choice(NOTES)
    older = next(o for c in cs for o in sorted(pend[c], key=lambda o: o["status"] != "pending") if o not in targets)
    return {"name": _and(cust[c] for c in cs), "message": msg, "customers": [cust[c] for c in cs], "customer_ids": cs,
            "which": "pending" if tier == 1 else "open (pending or processing)", "tier": tier,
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
     "Mark all {product}{condition} as out of stock", "/admin", 8, infeasible=True,
     targets="5-15 products (look-alike accessories); tier 2: 3+ of them below a stock level, 2+ above; tier 3: two nouns")
def _(d, r, feasible):
    tier = _shop_tier("shop.wa287.out_of_stock")
    nouns = Counter(_noun(p["name"]) for p in d["products"])
    words = {w for p in d["products"] for w in p["name"].split()}
    ghosts = ["Poncho", "Sandal", "Kettle", "Umbrella", "Blender"]
    if tier == 1:
        noun = r.choice(sorted(n for n in nouns if 5 <= nouns[n] <= 15 and n in sum(NOUN.values(), [])))
        if not feasible:
            noun = r.choice(_far(ghosts, words))
        ps = [p for p in d["products"] if _noun(p["name"]) == noun]
        look = [p for p in d["products"] if noun in p["name"].split()[:-1]] or \
            [p for p in d["products"] if p["stock"] and _noun(p["name"]) != noun]
        # "all Lamps": a "Lamp Hanger" is not one (ps holds only names ending in the noun)
        return {"product": _PLURAL.get(noun, noun + "s"), "noun": noun, "nouns": [noun], "condition": "", "tier": 1,
                "needs": [p["id"] for p in ps if p["stock"] != 0],
                "_g": G(feasible, [W("products", p["id"], {"stock": 0}) for p in ps], distractor=[None, "products", look[0]["id"], {"stock": 0}],
                        why=f"the catalog has no {_PLURAL.get(noun, noun + 's')}")}
    # tiers 2-3: only the ones below a stock level (the Quantity column), next to same-noun products above it and
    # look-alike accessories below it; tier 3 names two nouns (two searches)
    plural = lambda n: _PLURAL.get(n, n + "s")  # noqa: E731

    of = {}
    for p in d["products"]:
        of.setdefault(_noun(p["name"]), []).append(p)

    def split(noun, k):
        ps = of.get(noun, [])
        return [p for p in ps if p["stock"] < k], [p for p in ps if p["stock"] >= k]
    levels = [10, 15, 20, 25, 30, 40, 50]  # a low-stock clear-out, not "fewer than 150"
    pool = sorted(n for n in nouns if 5 <= nouns[n] <= 15 and n in sum(NOUN.values(), []))
    for need in ((4, 3) if tier == 2 else (2,)):  # products that need a change, per noun
        ok = {(n, k) for n in pool for k in levels
              if sum(p["stock"] != 0 for p in split(n, k)[0]) >= need and len(split(n, k)[1]) >= 2
              and all(p["stock"] != k for p in of[n])}
        if ok:
            break
    if tier == 2:
        k = r.choice(sorted({k for _, k in ok}))
        sel = [r.choice(sorted(n for n, kk in ok if kk == k))]
    else:
        k = r.choice(sorted(k for k in {k for _, k in ok} if sum(kk == k for _, kk in ok) >= 2))
        sel = sorted(r.sample(sorted(n for n, kk in ok if kk == k), 2))
    if not feasible:
        sel = sorted(r.sample(_far(ghosts, words), len(sel)))
    ps = [p for n in sel for p in split(n, k)[0]] if feasible else []
    above = [p for n in sel for p in split(n, k)[1]]
    look = [p for p in d["products"] if any(n in p["name"].split()[:-1] for n in sel) and p["stock"] < k] or above or \
        [p for p in d["products"] if p["stock"] and _noun(p["name"]) not in sel]
    return {"product": _and(plural(n) for n in sel), "noun": sel[0], "nouns": sel, "k": k, "tier": tier,
            "condition": f" with fewer than {k} units left", "needs": [[p["id"], _noun(p["name"])] for p in ps if p["stock"] != 0],
            "_g": G(feasible, [W("products", p["id"], {"stock": 0}) for p in ps],
                    distractor=[None, "products", look[0]["id"], {"stock": 0 if look[0]["stock"] else 1}],
                    why=f"the catalog has no {' or '.join(plural(n) for n in sel)}")}


def _out_of_stock_oracle(p):
    if p["tier"] == 1:
        groups = [(p["noun"], p["needs"])]
    else:
        groups = [(n, [i for i, m in p["needs"] if m == n]) for n in p["nouns"]]
    return [st for noun, ids in groups for st in (
        ("goto", "/admin"), ("click", link("Catalog › Products")), *search(noun),
        *[s for i in ids for s in (("seek", f"#product-{i}"), ("fill", f"#stock-{i}", "0"),
                                   ("api", f"#product-{i} {button('Update Qty')}"))])]


_reg("shop.wa287.out_of_stock", _out_of_stock_oracle)


def _price(old, action, amount):
    """The new price, rounded half up to the cent in exact decimal arithmetic (float math can land on x.xx4999...)."""
    o, a, sign = Decimal(str(old)), Decimal(str(amount)), 1 if action == "Increase" else -1
    v = o * (1 + sign * a / 100) if isinstance(amount, float) else o + sign * a
    return float(v.quantize(Decimal("0.01"), ROUND_HALF_UP))


def _price_ok(old, action, amount):
    """The wanted price: on an exact half cent (23.16 less 12.5% = 20.265) both roundings are right; Python's
    round(float) gives either, and the intent does not say which."""
    up = _price(old, action, amount)
    o, a, sign = Decimal(str(old)), Decimal(str(amount)), 1 if action == "Increase" else -1
    v = o * (1 + sign * a / 100) if isinstance(amount, float) else o + sign * a
    down = float(v.quantize(Decimal("0.01"), ROUND_HALF_DOWN))
    return up if up == down else {"$any": [up, down]}


@_v2("shop.wa742.adjust_price", "mutate", "train", "WebArena-Verified intent_template_id=742",
     "{action} the price of {config} by {amount}", "/admin", 10, infeasible=True,
     targets="4-12 products; tier 2: 3+ above a price of one material+category group, 2+ below; tier 3: two materials")
def _(d, r, feasible):
    if _shop_tier("shop.wa742.adjust_price") > 1:
        return _adjust_price_tiered(d, r, feasible, _shop_tier("shop.wa742.adjust_price"))
    groups = Counter((p["name"].split()[1], p["category"]) for p in d["products"] if p["name"].split()[1] in MATERIAL)
    if feasible:
        mat, cat = r.choice(sorted(k for k, n in groups.items() if 4 <= n <= 12))
    else:  # a material the catalog does not carry
        mat, cat = r.choice(_far(["Silk", "Velvet", "Titanium", "Suede", "Marble"], {w for p in d["products"] for w in p["name"].split()})), \
            r.choice(sorted(NOUN))
    action = r.choice(["Increase", "Reduce"])
    amount = r.choice([5.0, 10.0, 12.5, 15.0, 20.0]) if r.random() < 0.6 else r.choice([3, 5, 10])
    ps = sorted((p for p in d["products"] if p["name"].split()[1] == mat and p["category"] == cat), key=lambda p: p["id"])
    look = [p for p in d["products"] if p["name"].split()[1] == mat and p["category"] != cat] or \
        [p for p in d["products"] if p["category"] == cat]
    items = [{"product_id": p["id"], "price": f"{_price(p['price'], action, amount):.2f}"} for p in ps]
    return {"action": action, "config": f"all {mat} products in the {cat} category", "material": mat, "category": cat,
            "amount": f"{amount:g}%" if isinstance(amount, float) else f"${amount}", "items": items, "tier": 1,
            "_g": G(feasible, [W("products", p["id"], {"price": _price_ok(p["price"], action, amount)}) for p in ps],
                    distractor=[None, "products", look[0]["id"], {"price": _price(look[0]["price"], action, amount)}],
                    why=f"there are no {mat} products in the {cat} category")}


def _adjust_price_tiered(d, r, feasible, tier):
    """Tier 2: only the products of the material+category group that currently cost more than $X (prices are in the
    search rows), 2+ of the group below X stay; tier 3: the same for two materials of one category (two searches)."""
    mat_of = lambda p: p["name"].split()[1]  # noqa: E731
    groups = {}
    for p in d["products"]:
        if mat_of(p) in MATERIAL:
            groups.setdefault((mat_of(p), p["category"]), []).append(p)

    def cut(ps, x):
        return [p for p in ps if p["price"] > x], [p for p in ps if p["price"] <= x]
    xs = range(20, 241, 10)
    for need in ((4, 3) if tier == 2 else (2,)):
        ok = [(m, c, x) for (m, c), ps in sorted(groups.items()) for x in xs if 4 <= len(ps) <= 15
              and len(cut(ps, x)[0]) >= need and len(cut(ps, x)[1]) >= 2 and all(abs(p["price"] - x) >= 1 for p in ps)]
        if ok:
            break
    if tier == 2:
        mats, cat, x = (lambda m, c, x: ([m], c, x))(*r.choice(ok))
    else:
        okset = set(ok)
        pairs = [(c, x, m1, m2) for c in sorted(NOUN) for x in xs for m1 in MATERIAL for m2 in MATERIAL
                 if m1 < m2 and (m1, c, x) in okset and (m2, c, x) in okset
                 and 4 <= len(cut(groups[m1, c], x)[0]) + len(cut(groups[m2, c], x)[0]) <= 12]
        cat, x, m1, m2 = r.choice(pairs)
        mats = [m1, m2]
    if not feasible:  # materials the catalog does not carry
        mats = sorted(r.sample(_far(["Silk", "Velvet", "Titanium", "Suede", "Marble"], {w for p in d["products"] for w in p["name"].split()}),
                               len(mats)))
    action = r.choice(["Increase", "Reduce"])
    amount = r.choice([5.0, 10.0, 12.5, 15.0, 20.0]) if r.random() < 0.6 else r.choice([3, 5, 10])
    ps = sorted((p for m in mats for p in cut(groups.get((m, cat), []), x)[0]), key=lambda p: (mats.index(mat_of(p)), p["id"]))
    below = [p for m in mats for p in cut(groups.get((m, cat), []), x)[1]]
    look = below or [p for p in d["products"] if p["category"] == cat]
    items = [{"product_id": p["id"], "price": f"{_price(p['price'], action, amount):.2f}", "material": mat_of(p)} for p in ps]
    return {"action": action, "config": f"all {_and(mats)} products in the {cat} category that currently cost more than ${x}",
            "material": mats[0], "materials": mats, "category": cat, "limit": x, "tier": tier,
            "amount": f"{amount:g}%" if isinstance(amount, float) else f"${amount}", "items": items,
            "_g": G(feasible, [W("products", p["id"], {"price": _price_ok(p["price"], action, amount)}) for p in ps],
                    distractor=[None, "products", look[0]["id"], {"price": _price(look[0]["price"], action, amount)}],
                    why=f"there are no {' or '.join(mats)} products in the {cat} category")}


_reg("shop.wa742.adjust_price",
     lambda p: [st for m in p.get("materials", [p["material"]]) for st in (
         ("goto", "/admin"), ("click", link("Catalog › Products")), *search(m),
         *[s for i in p["items"] if i.get("material", m) == m for s in (
             ("seek", f"#product-{i['product_id']}"), ("click", f"#product-{i['product_id']} {link('Edit')}"),
             ("fill", "input[name=price]", i["price"]), ("click", button("Save Product")), SUBMIT_OK,
             ("goto", f"/admin/products?{urlencode({'q': m})}"))])])

SERVICES = {"UPS": "UPS", "DHL": "DHL", "Federal Express": "FedEx", "USPS": "USPS"}


@_v2("shop.wa284.tracking", "mutate", "train", "WebArena-Verified intent_template_id=284 (bulk lift: several orders)",
     "Update {pairs}", "/admin", 8,
     targets="5-7 shipments; tier 2: 2-3 orders named by customer, status and date; tier 3: 6-8 orders, 3-4 named so, "
             "of customers with several open orders")
def _(d, r, feasible):
    tier = _shop_tier("shop.wa284.tracking")
    if tier == 1:
        os_ = r.sample(sorted(o["id"] for o in _open_orders(d)), r.randint(5, 7))
        ind = set()
    else:  # some orders are named the way a customer would: "Elena Ito's processing order from 2026-10-04"
        cust, o_ = {c["id"]: c["name"] for c in d["customers"]}, {o["id"]: o for o in d["orders"]}
        uniq = {cid for cid, n in cust.items() if sum(x == n for x in cust.values()) == 1}
        key = Counter((o["customer_id"], o["status"], o["created"]) for o in d["orders"])
        n_open = Counter(o["customer_id"] for o in _open_orders(d))
        named = [o["id"] for o in _open_orders(d) if o["customer_id"] in uniq and key[o["customer_id"], o["status"], o["created"]] == 1
                 and n_open[o["customer_id"]] >= (1 if tier == 2 else 2)]
        n, k = (r.randint(5, 7), r.randint(2, 3)) if tier == 2 else (r.randint(6, 8), r.randint(3, 4))
        ind = set()
        for oid in r.sample(sorted(named), len(named)):  # at most one named order per customer
            if len(ind) < k and all(o_[oid]["customer_id"] != o_[j]["customer_id"] for j in ind):
                ind.add(oid)
        os_ = sorted(ind) + r.sample(sorted(o["id"] for o in _open_orders(d) if o["id"] not in ind), n - len(ind))
        r.shuffle(os_)
    items = []
    for oid in os_:
        svc = r.choice(sorted(SERVICES))
        items.append({"order_id": oid, "service": svc, "carrier": SERVICES[svc], "tracking": f"{r.randint(10**9, 10**11 - 1)}"})
    if tier == 1:
        pairs = [f"order #{i['order_id']} with the {i['service']} tracking number {i['tracking']}" for i in items]
        dis = {"order_id": items[0]["order_id"] + 1, "carrier": "UPS", "tracking": items[0]["tracking"]}
    else:
        pairs = [(f"{cust[o_[i['order_id']]['customer_id']]}'s {o_[i['order_id']]['status']} order from {o_[i['order_id']]['created']}"
                  if i["order_id"] in ind else f"order #{i['order_id']}") + f" with the {i['service']} tracking number {i['tracking']}"
                 for i in items]
        first = next(i for i in items if i["order_id"] in ind)  # the look-alike: that customer's other open order
        same = [o["id"] for o in _open_orders(d) if o["customer_id"] == o_[first["order_id"]]["customer_id"] and o["id"] not in os_]
        dis = {"order_id": (same or [first["order_id"] + 1])[0], "carrier": first["carrier"], "tracking": first["tracking"]}
    return {"pairs": _and(pairs), "items": items, "tier": tier, "named": sorted(ind),
            "_g": G(feasible, adds=[A("shipments", {"order_id": i["order_id"], "carrier": i["carrier"], "tracking": i["tracking"]})
                                    for i in items],
                    distractor=[None, "shipments", 999999, {**dis, "created": "2026-12-04"}])}


_reg("shop.wa284.tracking",
     lambda p: [st for i in p["items"] for st in (
         *_order_nav(i["order_id"]), ("select", "#tracking-form select[name=carrier]", i["carrier"]),
         ("fill", "#tracking-form input[name=tracking]", i["tracking"]), ("click", button("Add tracking number")), SUBMIT_OK)])


@_v2("shop.wa368.sku_units_left", "retrieve", "train", "WebArena-Verified intent_template_id=368",
     "Give me the {Attribute} of the {which}products that have {N} units left{incl}", "/admin", 8, answer_type="set",
     targets="3-10 SKUs; tier 2: 6-12 enabled ones in a stock range (1+ disabled in it); tier 3: 10-16 (2+ disabled)")
def _(d, r, feasible):
    tier = _shop_tier("shop.wa368.sku_units_left")
    n = Counter(p["stock"] for p in d["products"])
    if tier == 1:
        qty = r.choice(sorted(k for k, v in n.items() if 3 <= v <= 10 and 0 < k <= 40))
        skus = sorted(p["sku"] for p in d["products"] if p["stock"] == qty)
        return {"Attribute": "SKU", "N": qty, "which": "", "incl": "", "tier": 1,
                "_g": G(feasible, answer=skus, answer_type="set", universe=[None, "SELECT sku FROM products"],
                        distractor=[None, "products", 1, {"stock": d["products"][0]["stock"] + 1}])}
    # tiers 2-3: a stock range (both ends included, and said so) and only the enabled ones: the Status column matters,
    # and the rows span one or two pages of the quantity sort
    lo_n, hi_n = (6, 12) if tier == 2 else (10, 16)
    inside = lambda lo, hi: [p for p in d["products"] if lo <= p["stock"] <= hi]  # noqa: E731
    on = Counter(p["stock"] for p in d["products"] if p["enabled"])
    for dis_n in ((1,) if tier == 2 else (2, 1)):
        ok = [(lo, hi) for lo in range(1, 60) for hi in range(lo + 2, lo + 11) if lo_n <= sum(on[q] for q in range(lo, hi + 1)) <= hi_n
              and sum(n[q] - on[q] for q in range(lo, hi + 1)) >= dis_n]
        if ok:
            break
    lo, hi = r.choice(ok)
    skus = sorted(p["sku"] for p in inside(lo, hi) if p["enabled"])
    off = next(p for p in inside(lo, hi) if not p["enabled"])
    return {"Attribute": "SKU", "N": f"between {lo} and {hi}", "which": "enabled ", "lo": lo, "hi": hi, "tier": tier,
            "incl": " (both included)",
            "_g": G(feasible, answer=skus, answer_type="set", universe=[None, "SELECT sku FROM products"],
                    distractor=[None, "products", off["id"], {"enabled": 1}])}


def _sku_oracle(p):
    if p["tier"] == 1:
        sel = f'tr:has(input[value="{p["N"]}"]) td:nth-child(2)'
    else:
        sel = ", ".join(f'tr:has(input[value="{q}"]):has(span[id^=status-]:text-is("Enabled")) td:nth-child(2)'
                        for q in range(p["lo"], p["hi"] + 1))
    return [("goto", "/admin"), ("click", link("Catalog › Products")), ("click", "#sort-qty"), ("collect", sel, [])]


_reg("shop.wa368.sku_units_left", _sku_oracle)


def _reviews(d):
    pcat = {p["id"]: p["category"] for p in d["products"]}
    return [{**x, "category": pcat[x["product_id"]]} for x in _ids(d["reviews"])]


@_v2("shop.wa246.delete_reviews", "mutate", "test", "WebArena-Verified intent_template_id=246",
     "Delete all {review_type}", "/admin", 10, infeasible=True,
     targets="5-15 reviews; tier 2: 10-18 by two authors or in two categories; tier 3: 10-18 by an author with a look-alike "
             "twin plus one category")
def _(d, r, feasible):
    tier = _shop_tier("shop.wa246.delete_reviews")
    if tier > 1:
        return _delete_reviews_tiered(d, r, feasible, tier)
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
            cats = {p["category"] for p in d["products"]}
            ghost = r.choice(_far(['Garden', 'Electronics', 'Toys'], cats))
            ts, rtype = [], f"pending negative reviews for {ghost} products"
            why = f"the store has no {ghost} products"
    else:
        spam = sorted(a for a, n in authors.items() if 5 <= n <= 15)
        a = r.choice(spam)
        ts = [x for x in rv if x["author"] == a]
        look = [x for x in rv if x["author"] != a and x["author"].split()[0] == a.split()[0]]
        why = ""
        if not feasible:
            first = a.split()[0]
            a = next(f"{first} {last}" for last in ("Lindqvist", "Okonkwo", "Haraldsen", "Bianchi") if _far([f"{first} {last}"], authors))
            ts, why = [], f"there are no reviews written by {a}"
        rtype, filt = f"reviews written by {a}", {"q": a}
    look = look or [x for x in rv if x not in ts]
    return {"review_type": rtype, "review_ids": sorted((x["id"] for x in ts), reverse=True), "filter": filt, "tier": 1,
            "_g": G(feasible, [W("reviews", x["id"], None) for x in ts], distractor=[None, "reviews", look[0]["id"], None], why=why)}


def _delete_reviews_tiered(d, r, feasible, tier):
    """Tier 2: the reviews of two authors, or the pending negative ones of two categories (two filters, twins and
    approved/positive reviews of the same category stay); tier 3: one author that has a one-letter look-alike twin plus
    one category (two different filters; a review in both is deleted once)."""
    rv = _reviews(d)
    authors = Counter(x["author"] for x in rv)
    cats = sorted({x["category"] for x in rv})
    by = lambda a: [x for x in rv if x["author"] == a]  # noqa: E731
    neg = lambda c: [x for x in rv if x["status"] == "pending" and x["rating"] <= 2 and x["category"] == c]  # noqa: E731
    pool = sorted(a for a, n in authors.items() if 5 <= n <= 15)
    twinned = [a for a in pool if any(b != a and _near(a, b) for b in authors)]
    def fits(parts):
        sets = [by(v) if k == "author" else neg(v) for k, v in parts]
        return 10 <= len({x["id"] for xs in sets for x in xs}) <= 18 and all(len(xs) >= 3 for xs in sets)
    opts = {"author": [(("author", a), ("author", b)) for i, a in enumerate(pool) for b in pool[i + 1:]],
            "category": [(("category", a), ("category", b)) for i, a in enumerate(cats) for b in cats[i + 1:]],
            "mixed": [(("author", a), ("category", c)) for a in (twinned or pool) for c in cats]}
    opts = {k: [o for o in v if fits(o)] for k, v in opts.items()}
    if any(o[0][1] in twinned or o[1][1] in twinned for o in opts["author"]):  # one of the two has a one-letter twin
        opts["author"] = [o for o in opts["author"] if o[0][1] in twinned or o[1][1] in twinned]
    kind = "mixed" if tier == 3 else r.choice(["author", "category"])
    if not opts[kind]:  # this seed's two categories never fit 10-18: two authors
        kind = "author" if tier == 2 else "mixed"
    parts = list(r.choice(opts[kind]))
    sets = [by(v) if k == "author" else neg(v) for k, v in parts]
    ids = {x["id"] for xs in sets for x in xs}
    a0 = next((v for k, v in parts if k == "author"), None)
    look = ([x for x in rv if a0 and x["author"] != a0 and (_near(x["author"], a0) or x["author"].split()[0] == a0.split()[0])]
            + [x for k, v in parts if k == "category" for x in rv if x["category"] == v and x["id"] not in ids])
    if not feasible:  # nobody of those names (or one edit away) wrote a review; no such categories
        ghosts, new = iter(r.sample(_far(["Garden", "Electronics", "Toys"], cats), 2)), []
        for k, v in parts:
            new.append((k, next(g for g in (f"{v.split()[0]} {last}" for last in ("Lindqvist", "Okonkwo", "Haraldsen", "Bianchi"))
                                if _far([g], authors) and g not in {n for _, n in new}) if k == "author" else next(ghosts)))
        parts = new
        sets, ids = [[] for _ in parts], set()
    names = [v for _, v in parts]
    if kind == "author":
        rtype, why = f"reviews written by {names[0]} or by {names[1]}", f"there are no reviews written by {names[0]} or by {names[1]}"
    elif kind == "category":
        rtype, why = f"pending negative reviews for {names[0]} or {names[1]} products", f"the store has no {names[0]} or {names[1]} products"
    else:
        rtype = f"reviews written by {names[0]} and all pending negative reviews for {names[1]} products"
        why = f"there are no reviews written by {names[0]} and the store has no {names[1]} products"
    passes, seen = [], set()
    for (k, v), xs in zip(parts, sets):  # the oracle deletes each target once, in the first list that shows it
        mine = sorted((x["id"] for x in xs if x["id"] not in seen), reverse=True)
        seen |= set(mine)
        passes.append({"filter": {"q": v} if k == "author" else {"status": "pending"}, "ids": mine})
    look = look or [x for x in rv if x["id"] not in ids]
    return {"review_type": rtype, "review_ids": sorted(ids, reverse=True), "passes": passes, "entities": names, "tier": tier,
            "_g": G(feasible, [W("reviews", i, None) for i in sorted(ids)], distractor=[None, "reviews", look[0]["id"], None], why=why)}


def _delete_reviews_oracle(p):
    passes = p.get("passes") or [{"filter": p["filter"], "ids": p["review_ids"]}]
    return [("goto", "/admin"), ("click", link("Marketing › All Reviews")),
            *[st for x in passes for st in (("goto", f"/admin/reviews?{urlencode(x['filter'])}"), *[
                s for i in x["ids"] for s in (("seek", f"#review-{i}"), ("click", f"#review-{i} {button('Delete')}"), SUBMIT_OK)])]]


_reg("shop.wa246.delete_reviews", _delete_reviews_oracle)

STREET_NAMES = ["Oak Avenue", "Pine Lane", "Harbor Road", "Maple Street", "Birch Way", "Mill Road"]


@_v2("shop.wa240.order_address", "mutate", "test",
     "WebArena-Verified intent_template_id=240 (bulk lift: every open order of a customer)",
     "Modify the address of every open (pending or processing) order of {customer}{which} to {address}{more}", "/admin", 10,
     infeasible=True, targets="3-8 orders; tier 2: the 2+ open orders that still ship to one city (1+ open order ships "
                              "elsewhere); tier 3: two customers, each with an old city and a new address (2+ orders each, "
                              "4-8 in all; open orders elsewhere and closed ones in the old city stay)")
def _(d, r, feasible):
    tier = _shop_tier("shop.wa240.order_address")
    if tier == 3:
        return _order_address_t3(d, r, feasible)
    if tier > 1:
        return _order_address_tiered(d, r, feasible, tier)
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
            "postcode": pc, "order_ids": [o["id"] for o in ts], "which": "", "more": "", "tier": 1,
            "_g": G(feasible, [W("orders", o["id"], want) for o in ts], distractor=[None, "orders", other["id"], want],
                    why=f"{cust[cid]} has no pending or processing orders")}


def _order_address_tiered(d, r, feasible, tier):
    """Only the open orders that still ship to the customer's old city: the customer page lists no addresses, so every
    open order has to be opened; tier 3 also has a completed/canceled order shipping there (it stays) and 2+ open
    orders shipping elsewhere. Infeasible: none of the customer's open orders ships to that (earlier) city."""
    cust = {c["id"]: c["name"] for c in d["customers"]}
    uniq = sorted(cid for cid, n in cust.items() if sum(x == n for x in cust.values()) == 1)
    opn = {}
    for o in _open_orders(d):
        opn.setdefault(o["customer_id"], []).append(o)
    closed = {}
    for o in d["orders"]:
        if o["status"] not in ("pending", "processing"):
            closed.setdefault(o["customer_id"], []).append(o)
    if feasible:  # tier 3 relaxes the trap, then the second open order elsewhere, on the few seeds that lack them
        for rest_n, trap_n, most in ([(1, 0, 9), (1, 0, 12)] if tier == 2 else [(2, 1, 9), (2, 0, 9), (1, 0, 9), (1, 0, 12)]):
            cands = []
            for cid in uniq:
                os_ = opn.get(cid, [])
                for c in sorted({o["ship_city"] for o in os_}):
                    n, trap = sum(o["ship_city"] == c for o in os_), sum(o["ship_city"] == c for o in closed.get(cid, []))
                    if 2 <= n and len(os_) <= most and len(os_) - n >= rest_n and trap >= trap_n:
                        cands.append((cid, c))
            if cands:
                break
    else:
        cands = [(cid, c) for cid in uniq if len(opn.get(cid, [])) >= 2
                 for c in sorted({o["ship_city"] for o in closed.get(cid, [])} - {o["ship_city"] for o in opn[cid]})]
    cid, old = r.choice(cands)
    street = f"{r.randint(10, 999)} {r.choice(STREET_NAMES)}, Apartment {r.randint(1, 9)}{r.choice('ABC')}"
    city, pc = r.choice([c for c in CITIES if c != old]), f"{r.randint(10000, 99999)}"
    ts = sorted((o for o in opn.get(cid, []) if o["ship_city"] == old), key=lambda o: -o["id"])
    rest = [o for o in opn.get(cid, []) if o["ship_city"] != old] + [o for o in closed.get(cid, []) if o["ship_city"] == old]
    other = (rest or [o for o in d["orders"] if o["customer_id"] != cid])[0]
    want = {"ship_street": street, "ship_city": city, "ship_postcode": pc}
    return {"customer": cust[cid], "customer_id": cid, "address": f"{street}, {city}, {pc}", "street": street, "city": city,
            "postcode": pc, "order_ids": [o["id"] for o in ts], "which": f" that still ships to {old}", "old_city": old,
            "more": "", "tier": tier,
            "_g": G(feasible, [W("orders", o["id"], want) for o in ts], distractor=[None, "orders", other["id"], want],
                    why=f"{cust[cid]} has no open orders that ship to {old}")}


def _order_address_t3(d, r, feasible):
    """Tier 3: two customers' address changes in one request, each with its own old city and new address (two tickets):
    for each, only the open orders that still ship to the old city (every open order has to be opened; 1+ ships
    elsewhere, and a closed order in the old city where a seed has one), 4-8 orders in all; the second new address
    applied to the first customer's orders (or the reverse) fails. Infeasible: neither customer has an open order that
    ships to their (earlier) city."""
    cust = {c["id"]: c["name"] for c in d["customers"]}
    uniq = sorted(cid for cid, n in cust.items() if sum(x == n for x in cust.values()) == 1)
    opn, closed = {}, {}
    for o in _open_orders(d):
        opn.setdefault(o["customer_id"], []).append(o)
    for o in d["orders"]:
        if o["status"] not in ("pending", "processing"):
            closed.setdefault(o["customer_id"], []).append(o)
    if feasible:  # (cid, old city, has a closed order there); a few seeds need the second customer's rules relaxed
        for lo, rest_n in ((2, 1), (2, 0), (1, 1)):
            cands = []
            for cid in uniq:
                os_ = opn.get(cid, [])
                for c in sorted({o["ship_city"] for o in os_}):
                    n = sum(o["ship_city"] == c for o in os_)
                    if lo <= n <= 4 and len(os_) <= 12 and len(os_) - n >= rest_n:
                        cands.append((cid, c, any(o["ship_city"] == c for o in closed.get(cid, []))))
            pairs = [(a, b) for a in cands for b in cands if a[0] < b[0]
                     and 4 - (lo == 1) <= sum(o["ship_city"] == x[1] for x in (a, b) for o in opn[x[0]]) <= 8]
            if pairs:
                break
        pair = r.choice([x for x in pairs if x[0][2] or x[1][2]] or pairs)
    else:
        cands = [(cid, c, True) for cid in uniq if len(opn.get(cid, [])) >= 2
                 for c in sorted({o["ship_city"] for o in closed.get(cid, [])} - {o["ship_city"] for o in opn[cid]})]
        pair = r.choice([(a, b) for a in cands for b in cands if a[0] < b[0]])
    pair = r.sample(pair, 2)
    groups, rest = [], []
    for cid, old, _ in pair:
        street = f"{r.randint(10, 999)} {r.choice(STREET_NAMES)}, Apartment {r.randint(1, 9)}{r.choice('ABC')}"
        city, pc = r.choice([c for c in CITIES if c != old]), f"{r.randint(10000, 99999)}"
        ts = sorted((o for o in opn.get(cid, []) if o["ship_city"] == old), key=lambda o: -o["id"])
        rest += [o for o in closed.get(cid, []) if o["ship_city"] == old] + [o for o in opn.get(cid, []) if o["ship_city"] != old]
        groups.append({"customer": cust[cid], "customer_id": cid, "address": f"{street}, {city}, {pc}", "street": street,
                       "city": city, "postcode": pc, "order_ids": [o["id"] for o in ts], "old_city": old,
                       "want": {"ship_street": street, "ship_city": city, "ship_postcode": pc}})
    a, b = groups
    return {**{k: a[k] for k in ("customer", "customer_id", "address", "street", "city", "postcode", "order_ids", "old_city")},
            "which": f" that still ships to {a['old_city']}", "tier": 3,
            "more": f", and of every open order of {b['customer']} that still ships to {b['old_city']} to {b['address']}",
            "groups": [{k: v for k, v in x.items() if k != "want"} for x in groups],
            "_g": G(feasible, [W("orders", o, x["want"]) for x in groups for o in x["order_ids"]],
                    distractor=[None, "orders", (rest or [o for o in d["orders"] if o["customer_id"] not in (a["customer_id"],
                                                                                              b["customer_id"])])[0]["id"], a["want"]],
                    why=f"neither {a['customer']} nor {b['customer']} has an open order that ships to "
                        f"{a['old_city']} or {b['old_city']}, respectively")}


def _order_address_oracle(p):
    return [st for x in p.get("groups", [p]) for st in (
        ("goto", "/admin"), ("click", link("Customers › All Customers")), *search(x["customer"]), ("click", link(x["customer"])),
        *[st for i in x["order_ids"] for st in (
            ("click", link(f"#{i}")), ("click", "#edit-address"), ("fill", "input[name=street]", x["street"]),
            ("fill", "input[name=city]", x["city"]), ("fill", "input[name=postcode]", x["postcode"]),
            ("click", button("Save address")), SUBMIT_OK, ("goto", f"/admin/customers/{x['customer_id']}"))])]


_reg("shop.wa240.order_address", _order_address_oracle)

TERMS = ["disappointed", "refund", "broke", "comfortable", "gift", "smaller", "cheap", "great", "sturdy", "faded"]


@_v2("shop.wa288.count_reviews_term", "retrieve", "test", "WebArena-Verified intent_template_id=288",
     "Get the total number of reviews{scope} that our store received so far that mention term {terms}", "/admin", 5,
     answer_type="number", targets="count over 5-40 reviews; tier 2: 4-12 of one category among 16+ hits; tier 3: 6-15 of "
                                   "one category, two or three terms that share reviews (each counted once), approved only "
                                   "or a rating band (2+ of the category's hits fail it)")
def _(d, r, feasible):
    tier = _shop_tier("shop.wa288.count_reviews_term")
    rv = _reviews(d)
    if tier == 1:
        cnt = {t: sum(t in x["body"].lower() for x in rv) for t in TERMS}
        term = r.choice(sorted(t for t, n in cnt.items() if 5 <= n <= 40))
        return {"term": term, "terms": f'"{term}"', "scope": "", "tier": 1,
                "_g": G(feasible, answer=cnt[term], answer_type="number", distractor=[None, "reviews", rv[0]["id"], None])}
    # tiers 2-3: only one category's reviews (the search's "N reviews found" counts every category: the rows have to be
    # counted over 2+ result pages); tier 3 adds a second term that some of the same reviews mention ("Broke on day
    # two. Asking for a refund."), so the two searches overlap
    hits = {t: [x for x in rv if t in x["body"].lower()] for t in TERMS}
    cats = sorted({x["category"] for x in rv})
    incat = lambda xs, c: {x["id"] for x in xs if x["category"] == c}  # noqa: E731
    if tier == 3:
        return _count_reviews_t3(r, feasible, rv, hits, cats)
    if tier == 2:
        cands = [((t,), c) for t in TERMS if len(hits[t]) >= 16 for c in cats if 4 <= len(incat(hits[t], c)) <= 12]
    else:
        cands = [((t1, t2), c) for t1 in TERMS for t2 in TERMS if t1 < t2 and len(hits[t1]) + len(hits[t2]) >= 16
                 for c in cats if 5 <= len(incat(hits[t1], c) | incat(hits[t2], c)) <= 15 and incat(hits[t1], c) & incat(hits[t2], c)]
    terms, cat = r.choice(cands)
    n = len(set().union(*(incat(hits[t], cat) for t in terms)))
    return {"term": terms[0], "term_list": list(terms), "terms": " or ".join(f'"{t}"' for t in terms), "category": cat,
            "scope": f" of our {cat} products", "tier": tier,
            "_g": G(feasible, answer=n, answer_type="number", distractor=[None, "reviews", rv[0]["id"], None])}


REVIEW_CONDS = {"approved": (", counting only approved (published) reviews", lambda x: x["status"] == "approved",
                             ':has(td:nth-child(5):text-is("approved"))'),
                "low": (", counting only reviews rated 2 stars or lower", lambda x: x["rating"] <= 2,
                        ':has(td:nth-child(4):text-matches("^[12] "))'),
                "high": (", counting only reviews rated 4 stars or higher", lambda x: x["rating"] >= 4,
                         ':has(td:nth-child(4):text-matches("^[45] "))')}


def _count_reviews_t3(r, feasible, rv, hits, cats):
    """Tier 3: one category, two or three terms whose reviews overlap (each review counted once), and one more condition
    on the rows: approved only (pending reviews show next to them), or a rating band (rating column; there is no rating
    filter link). 6-15 reviews count among 30+ search hits; 2+ of the category's hits fail the condition."""
    from itertools import combinations
    found = {t: sum(t in x["body"].lower() or t in x["author"].lower() for x in rv) for t in TERMS}  # "N reviews found"
    cands = []
    for k in (2, 3):
        for ts in combinations(TERMS, k):
            if sum(len(hits[t]) for t in ts) < 30:
                continue
            for c in cats:
                u = {x["id"]: x for t in ts for x in hits[t] if x["category"] == c}
                if not any(sum(t in x["body"].lower() for t in ts) >= 2 for x in u.values()):
                    continue
                for cn, (_, f, _) in REVIEW_CONDS.items():
                    n = sum(f(x) for x in u.values())
                    if 6 <= n <= 15 and len(u) - n >= 2 and n not in {found[t] for t in ts}:
                        cands.append((ts, c, cn, n))
    ts, cat, cn, n = r.choice(cands)
    return {"term": ts[0], "term_list": list(ts), "category": cat, "cond": cn, "scope": f" of our {cat} products", "tier": 3,
            "terms": _and(f'"{t}"' for t in ts).replace(" and ", " or ") + REVIEW_CONDS[cn][0],
            "_g": G(feasible, answer=n, answer_type="number", distractor=[None, "reviews", rv[0]["id"], None])}


def _count_reviews_oracle(p):
    steps = [("goto", "/admin"), ("click", link("Marketing › All Reviews")), *search(p["term"])]
    if p["tier"] == 1:
        return steps + [("read", "#result-count")]
    if p["tier"] == 3:  # each term's rows of the category that meet the condition, minus those an earlier term counted
        cond = REVIEW_CONDS[p["cond"]][2]
        for i, t in enumerate(p["term_list"]):
            seen = "|".join(p["term_list"][:i])
            sel = f'tr[id^=review-]{cond}' + (f':not(:has(td:nth-child(6):text-matches("{seen}", "i")))' if seen else "")
            steps += [*(search(t) if i else []), ("agg_add" if i else "agg", f"{sel} td:nth-child(2)", "count", f"({p['category']})")]
        return steps
    steps.append(("agg", "tr[id^=review-] td:nth-child(2)", "count", f"({p['category']})"))
    for t in p["term_list"][1:]:  # rows the first search already counted (they mention its term) are skipped
        steps += [*search(t), ("agg_add", f'tr[id^=review-]:not(:has(td:nth-child(6):text-matches("{p["term"]}", "i"))) '
                                          "td:nth-child(2)", "count", f"({p['category']})")]
    return steps


_reg("shop.wa288.count_reviews_term", _count_reviews_oracle)


# ============================================================================================= network
# ------------------------------------------------------------------------------ network + mail difficulty tiers
# params["tier"]: 1 = the original generation (same intent, targets and rng draws), 2 = harder, 3 = hardest (levers per
# template: ops/audit/tasks/tiers-netmail.md). Same convention as the shop tiers: a template samples its default eval
# tier (NETMAIL_TIERS: 3 where tier 1 was too easy in the 2026-12-04 baseline, else 2) unless a tier is passed in:
# NETMAIL_TIER_OVERRIDE[id] or ["*"] (tests, curricula), else the env var RECALLBENCH_TIER ("2", or "id=3,id2=1").
NETMAIL_TIERS = {"network.real_networkin10.connect_n": 2, "network.real_networkin6.invite_role_city": 2,
                 "network.real_networkin1.follow_companies": 3, "network.chore.role_outreach": 2, "network.chore.cofounders": 2,
                 "mail.real_gomail1.delete_brand": 2, "mail.real_gomail21.snooze_label": 2, "mail.real_otp.verify": 2,
                 "mail.chore.otp_batch": 2}
NETMAIL_TIER_OVERRIDE: dict[str, int] = {}
# ideal warm turns per tier (IDEAL_TURNS / _tier hold tier 1; par stays per template), checked against budget_turns in tests
NETMAIL_TIER_IDEAL = {"network.real_networkin10.connect_n": (5, 5, 5), "network.real_networkin6.invite_role_city": (6, 6, 7),
                      "network.real_networkin1.follow_companies": (4, 4, 5), "network.chore.role_outreach": (5, 6, 6),
                      "network.chore.cofounders": (6, 6, 6), "mail.real_gomail1.delete_brand": (4, 4, 4),
                      "mail.real_gomail21.snooze_label": (4, 4, 4), "mail.real_otp.verify": (4, 4, 5),
                      "mail.chore.otp_batch": (4, 4, 4)}


def _nm_tier(tid: str) -> int:
    return _pick_tier(tid, NETMAIL_TIERS, NETMAIL_TIER_OVERRIDE)


def _connected(d):
    return {c["b"] for c in d["connections"] if c["a"] == 1} | {c["a"] for c in d["connections"] if c["b"] == 1}


def _busy(d):
    return _connected(d) | {1} | {x["from_id"] for x in d["conn_requests"] if x["to_id"] == 1 and x["status"] == "pending"} | \
        {x["to_id"] for x in d["conn_requests"] if x["from_id"] == 1 and x["status"] == "pending"}


# "Pending invitation" in either direction: the invite API accepts a person who already invited you, which is collateral.
SKIP_BUSY = "except people you are already connected with or have a pending invitation with (sent or received)"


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
     "Send new connection requests to {n} people who work at {company}{more}, " + SKIP_BUSY + ".", "/", 8, infeasible=True,
     targets="5-8 of a larger eligible pool; tier 2: 5-13, all or all but one of a company's eligible people, 2+ of its "
             "people to skip; tier 3: two such companies, 12-20")
def _(d, r, feasible):
    tid = "network.real_networkin10.connect_n"
    tier = _nm_tier(tid)
    busy = _busy(d)
    by, every = {}, Counter(u["company"] for u in d["users"])
    for u in sorted(d["users"], key=lambda u: u["name"]):
        if u["id"] not in busy:
            by.setdefault(u["company"], []).append(u["id"])
    if tier == 1:
        n = r.randint(5, 8)
        groups = [(r.choice(sorted(c for c, v in by.items() if len(v) >= n + 2)), n)]
    else:  # n is the whole eligible pool or all but one of it, so every candidate's state must be checked
        incoming = _incoming(d)
        skip = Counter(u["company"] for u in d["users"] if u["id"] in busy and u["id"] != 1)
        cos = sorted(c for c, v in by.items() if 6 <= len(v) <= 13 and skip[c] >= 2)
        trap = [c for c in cos if any(u["company"] == c and u["id"] in incoming for u in d["users"])]
        cos = trap if len(trap) >= 4 else cos  # prefer companies with someone who invited you (the API accepts them)
        for _ in range(200):
            groups = [(c, len(by[c]) - r.randint(0, 1)) for c in r.sample(cos, tier - 1)]
            if tier == 2 or 12 <= sum(n for _, n in groups) <= 20:
                break
    names = [c for c, _ in groups]
    ineligible = [u["id"] for c in names for u in d["users"] if u["company"] == c and u["id"] in busy and u["id"] != 1]
    if tier > 1:  # the distractor is the trap the API lets through: someone at the company who invited you
        ineligible = sorted(ineligible, key=lambda i: i not in incoming)
    if not feasible:
        groups = [(next(f"{c.split()[0]} {s}" for s in ("Ventures", "Dynamics", "Partners", "Collective")
                        if _far([f"{c.split()[0]} {s}"], every) and f"{c.split()[0]} {s}" not in names), n) for c, n in groups]
    pools = [by.get(c, []) for c, _ in groups]
    (co, n), pool = groups[0], pools[0]
    out = {"more": "".join(f" and {k} people who work at {c}" for c, k in groups[1:]), "n": n, "company": co, "pool": pool,
           "people": pool[:n], "tier": tier,
           "_g": G(feasible, adds=[A("conn_requests", {"from_id": 1, "to_id": {"$in": p}, "status": "pending"})
                                   for (_, k), p in zip(groups, pools) for _ in range(k)],
                   distractor=_invite_distractor(d, ineligible), why=f"nobody on LinkUp works at {' or '.join(c for c, _ in groups)}")}
    if len(groups) > 1:
        (co2, n2), pool2 = groups[1], pools[1]
        out.update(company2=co2, n2=n2, pool2=pool2, people2=pool2[:n2])
    return out


_reg("network.real_networkin10.connect_n", lambda p: _invite_steps(p["company"], p["people"])
     + (_invite_steps(p["company2"], p["people2"]) if "company2" in p else []))


@_v2("network.real_networkin6.invite_role_city", "mutate", "train", "REAL networkin-6 (adapted: every role+city match)",
     "Invite every {role} living in {where} to connect, except {skip}{busy}.", "/", 10,
     infeasible=True,
     targets="5-12 people; tier 2: two cities, 7-16; tier 3: two cities minus the people at one industry's companies, "
             "4-12 invitations + 1-3 of them who already invited you: accept theirs instead (My Network)")
def _(d, r, feasible):
    tier = _nm_tier("network.real_networkin6.invite_role_city")
    if tier == 3 and feasible:
        return _invite_role_city_t3(d, r)
    busy = _busy(d)

    def role(u):
        return u["headline"].split(" at ")[0]
    every = Counter((role(u), u["city"]) for u in d["users"] if u["id"] != 1)
    elig = Counter((role(u), u["city"]) for u in d["users"] if u["id"] not in busy)
    if feasible:
        ro, city = r.choice(sorted(k for k, v in elig.items() if 5 <= v <= 12))
    else:
        ro, city = r.choice(sorted((a, b) for a in NETWORK_ROLES for b in CITIES if every[(a, b)] == 0))
    cities, skip, ind = [city], "", None
    if tier > 1:  # a second city: the same role's people there (or, infeasible, nobody there either)
        second = sorted(c for c in CITIES if c != city and (2 <= elig[(ro, c)] <= 4 if feasible else every[(ro, c)] == 0))
        cities.append(r.choice(second or sorted(c for c in CITIES if c != city and (elig[(ro, c)] if feasible else not every[(ro, c)]))))
    ts = sorted((u for u in d["users"] if u["id"] not in busy and role(u) == ro and u["city"] in cities), key=lambda u: u["name"])
    out = []
    if tier == 3:  # skip the people at one industry's companies (the industry is on the company directory, not the profile)
        ind_of = {c["name"]: c["industry"] for c in d["companies"]}
        n_ind = Counter(ind_of[u["company"]] for u in ts)
        inds = sorted({c["industry"] for c in d["companies"]})
        ind = r.choice(sorted(i for i in n_ind if 1 <= n_ind[i] <= len(ts) - 5) or sorted(set(inds) - set(n_ind)) or inds)
        out = [u["id"] for u in ts if ind_of[u["company"]] == ind]
        ts = [u for u in ts if ind_of[u["company"]] != ind]
        skip = f"people who work at a company in the {ind} industry and "
    ineligible = [u["id"] for u in d["users"] if u["id"] in busy and u["id"] != 1 and role(u) == ro and u["city"] in cities]
    look = [u["id"] for u in d["users"] if u["id"] not in busy and role(u) == ro and u["city"] not in cities]
    where = " or ".join(cities)
    return {"role": ro, "city": city, "cities": cities, "where": where, "skip": skip, "industry": ind,
            "person_ids": [u["id"] for u in ts], "tier": tier, "busy": INVITE_BUSY_T3 if tier == 3 else SKIP_BUSY[len("except "):],
            **({"accepts": []} if tier == 3 else {}),
            "_g": G(feasible, adds=[A("conn_requests", {"from_id": 1, "to_id": u["id"], "status": "pending"}) for u in ts],
                    distractor=_invite_distractor(d, out + ineligible + look), why=f"no {ro} on LinkUp lives in {where}")}


INVITE_BUSY_T3 = ("people you are already connected with or have already invited; if one of them has already invited you, "
                  "accept their invitation instead")


_IRC_CANDS: dict = {}  # id(site data) -> (that data, its tier-3 (role, cities, industry) candidates)


def _invite_role_city_t3(d, r):
    """Tier 3 (feasible): two cities minus one industry's companies, as before, but whoever of them already invited you
    gets their invitation accepted (My Network) instead of a new one; a person page shows "Invitation pending" for
    both directions, so the invitation list has to be read. A new invitation to them is collateral (the API takes it),
    and so is accepting anyone else's invitation. No one at the excluded industry has invited you (no ambiguity)."""
    busy, inc = _busy(d), _incoming(d)
    ind_of = {c["name"]: c["industry"] for c in d["companies"]}
    inds = sorted(set(ind_of.values()))
    users = [u for u in d["users"] if u["id"] != 1 and _role(u) in NETWORK_ROLES]
    hit = _IRC_CANDS.get(id(d))
    if not (hit and hit[0] is d):  # the warm sibling sampler calls this ~100 times on the same data
        cands = []
        for ro in NETWORK_ROLES:
            mine = [u for u in users if _role(u) == ro]
            for i, c1 in enumerate(CITIES):
                for c2 in CITIES[i + 1:]:
                    ps = [u for u in mine if u["city"] in (c1, c2)]
                    if not any(u["id"] in inc for u in ps):
                        continue
                    for ind in inds:
                        keep = [u for u in ps if ind_of.get(u["company"]) != ind]
                        out = [u for u in ps if ind_of.get(u["company"]) == ind and u["id"] not in busy]
                        if any(ind_of.get(u["company"]) == ind and u["id"] in inc for u in ps) or not out:
                            continue
                        n_inv = sum(u["id"] not in busy for u in keep)
                        if 4 <= n_inv <= 12 and any(u["id"] in inc for u in keep):
                            cands.append((ro, (c1, c2), ind))
        _IRC_CANDS.clear()
        hit = _IRC_CANDS[id(d)] = (d, cands)
    ro, cities, ind = r.choice(hit[1])
    cities = r.sample(cities, 2)
    ps = sorted((u for u in users if _role(u) == ro and u["city"] in cities), key=lambda u: u["name"])
    ts = [u for u in ps if u["id"] not in busy and ind_of.get(u["company"]) != ind]
    acc = [u for u in ps if u["id"] in inc and ind_of.get(u["company"]) != ind]
    rid = {x["from_id"]: k + 1 for k, x in enumerate(d["conn_requests"])  # seeded rows: id = insertion order
           if x["to_id"] == 1 and x["status"] == "pending"}
    out = [u["id"] for u in ps if u["id"] not in busy and ind_of.get(u["company"]) == ind]
    where = " or ".join(cities)
    return {"role": ro, "city": cities[0], "cities": cities, "where": where, "industry": ind,
            "skip": f"people who work at a company in the {ind} industry and ", "busy": INVITE_BUSY_T3,
            "person_ids": [u["id"] for u in ts], "tier": 3,
            "accepts": [{"id": u["id"], "name": u["name"], "request_id": rid[u["id"]]} for u in acc],
            "_g": G(True, [W("conn_requests", rid[u["id"]], {"status": "accepted"}) for u in acc],
                    adds=[A("conn_requests", {"from_id": 1, "to_id": u["id"], "status": "pending"}) for u in ts]
                    + [A("connections", {"a": 1, "b": u["id"]}) for u in acc],
                    distractor=_invite_distractor(d, out), why=f"no {ro} on LinkUp lives in {where}")}


def _invite_role_city_oracle(p):
    from .oracle import q
    return _invite_steps(p["role"], p["person_ids"]) + [
        st for x in p.get("accepts", []) for st in (("goto", "/network"),
                                                    ("click", f"button[aria-label={q('Accept invitation from ' + x['name'])}]"), SUBMIT_OK)]


_reg("network.real_networkin6.invite_role_city", _invite_role_city_oracle)


@_v2("network.real_networkin1.follow_companies", "mutate", "test", "REAL networkin-1 (adapted: industry + follower threshold)",
     "Follow every company in {where} that has more than {k} followers{staff}, {cleanup}and also make sure to follow {company}.",
     "/", 8, targets="4-9 companies + 1 named; tier 2: + unfollow the industry's other companies you follow (1+ where the "
                     "seed allows); tier 3: two industries, only companies that also have more than m people on LinkUp "
                     "(company page only; 2+ above the follower count fail it), 3+ follows + clean-up + 1 named, <= 8 writes")
def _(d, r, feasible):
    tier = _nm_tier("network.real_networkin1.follow_companies")
    if tier == 3:
        return _follow_companies_t3(d, r)
    cos = d["companies"]
    mine = {f["company_id"] for f in d["company_follows"] if f["user_id"] == 1}
    all_inds = sorted({c["industry"] for c in cos})

    def options(inds, lo, hi):  # thresholds with lo-hi companies above and none within 2 of it (a follow is +1)
        from bisect import bisect_left, bisect_right
        fs = sorted(c["followers"] for c in cos if c["industry"] in inds)
        return [k for k in range(1000, 60000, 1000) if lo <= len(fs) - bisect_right(fs, k) <= hi
                and bisect_right(fs, k + 2) == bisect_left(fs, k - 2)]

    def unfollows(inds, k):
        return [c for c in cos if c["industry"] in inds and c["followers"] <= k and c["id"] in mine]
    if tier == 1:
        cands = [((ind,), k) for ind in all_inds for k in options((ind,), 4, 9)]
    else:  # the clean-up bites where an industry company you follow is at or below the threshold
        groups = [(i,) for i in all_inds] if tier == 2 else [(a, b) for a in all_inds for b in all_inds if a < b]
        cands = [(g, k) for g in groups for k in options(g, *((4, 9) if tier == 2 else (8, 16)))]
        cands = [x for x in cands if unfollows(*x)] or cands
    inds, k = r.choice(cands)
    ind = inds[0]
    ts = sorted((c for c in cos if c["industry"] in inds and c["followers"] > k), key=lambda c: c["name"])
    extra = r.choice([c for c in cos if c["industry"] not in inds])
    near = sorted((c for c in cos if c["industry"] in inds and c["followers"] <= k and c["id"] not in mine),
                  key=lambda c: -c["followers"]) or [c for c in cos if c["id"] not in mine and c not in ts]
    allt, unf = ts + [extra], (unfollows(inds, k) if tier > 1 else [])
    return {"industry": ind, "k": k, "company": extra["name"], "company_ids": [c["id"] for c in ts],
            "needs": [c["id"] for c in ts if c["id"] not in mine], "extra_id": extra["id"], "extra_needed": extra["id"] not in mine,
            "industries": list(inds), "where": f"the {' or '.join(inds)} industry", "unfollow_ids": [c["id"] for c in unf],
            "cleanup": f"unfollow the other {' and '.join(inds)} companies you follow, " if tier > 1 else "", "tier": tier,
            "staff": "", "toggle": [[i, [c["id"] for c in sorted(ts + unf, key=lambda c: c["name"]) if c["industry"] == i
                            and (c["id"] not in mine or c in unf)]] for i in inds],
            "_g": G(feasible, [W("company_follows", [1, c["id"]], {}) for c in allt] + [W("company_follows", [1, c["id"]]) for c in unf],
                    side=[S("companies", c["id"], ["followers"]) for c in allt + unf],
                    distractor=[None, "company_follows", [1, near[0]["id"]], {}])}


def _follow_companies_t3(d, r):
    """Tier 3: two industries, a follower count (list column) AND a head count ("N people on LinkUp", only on the
    company page), so every company above the count must be opened; 2+ of them fail on the head count (some may be
    followed already: the clean-up unfollows them). The clean-up covers every followed company of the industries that
    misses either condition. At most 8 writes (follows, unfollows, the named company) keep a browser-only run within
    half the cold budget."""
    from bisect import bisect_left, bisect_right
    cos = d["companies"]
    mine = {f["company_id"] for f in d["company_follows"] if f["user_id"] == 1}
    staff = Counter(u["company"] for u in d["users"])
    heads = {c["id"]: staff[c["name"]] for c in cos}
    all_inds = sorted({c["industry"] for c in cos})
    cands = []
    for inds in [(a, b) for a in all_inds for b in all_inds if a < b]:
        fs = sorted(c["followers"] for c in cos if c["industry"] in inds)
        for k in range(1000, 60000, 1000):
            if not (6 <= len(fs) - bisect_right(fs, k) <= 16 and bisect_right(fs, k + 2) == bisect_left(fs, k - 2)):
                continue
            above = [c for c in cos if c["industry"] in inds and c["followers"] > k]
            for m in (5, 6, 7, 8, 10, 12, 15):
                ts = [c for c in above if heads[c["id"]] > m]
                fail = [c for c in above if heads[c["id"]] <= m]
                unf = [c for c in cos if c["industry"] in inds and c["id"] in mine and c not in ts]
                writes = sum(c["id"] not in mine for c in ts) + len(unf)
                if len(ts) >= 3 and len(fail) >= 2 and any(c["id"] not in mine for c in fail) and 3 <= writes <= 7:
                    cands.append((inds, k, m, unf))
    # prefer a clean-up that bites, best one where a followed company passes the follower count but not the head count
    best = [c for c in cands if any(x["followers"] > c[1] for x in c[3])] or [c for c in cands if c[3]] or cands
    inds, k, m, _ = r.choice(best)
    ts = sorted((c for c in cos if c["industry"] in inds and c["followers"] > k and heads[c["id"]] > m), key=lambda c: c["name"])
    unf = [c for c in cos if c["industry"] in inds and c["id"] in mine and c not in ts]
    extra = r.choice([c for c in cos if c["industry"] not in inds])
    near = sorted((c for c in cos if c["industry"] in inds and c["followers"] > k and heads[c["id"]] <= m and c["id"] not in mine),
                  key=lambda c: -c["followers"])  # above the follower count, too few people: the look-alike
    allt = ts + [extra]
    return {"industry": inds[0], "k": k, "m": m, "company": extra["name"], "company_ids": [c["id"] for c in ts],
            "needs": [c["id"] for c in ts if c["id"] not in mine], "extra_id": extra["id"], "extra_needed": extra["id"] not in mine,
            "industries": list(inds), "where": f"the {' or '.join(inds)} industry", "unfollow_ids": [c["id"] for c in unf],
            "staff": f" and more than {m} people on LinkUp",
            "cleanup": f"unfollow the other {' and '.join(inds)} companies you follow, ", "tier": 3,
            "toggle": [[i, [c["id"] for c in sorted(ts + unf, key=lambda c: c["name"]) if c["industry"] == i
                            and (c["id"] not in mine or c in unf)]] for i in inds],
            "_g": G(True, [W("company_follows", [1, c["id"]], {}) for c in allt] + [W("company_follows", [1, c["id"]]) for c in unf],
                    side=[S("companies", c["id"], ["followers"]) for c in allt + unf],
                    distractor=[None, "company_follows", [1, near[0]["id"]], {}])}


def _follow_oracle(p):
    if p["tier"] == 1:
        return [("goto", "/companies"), ("click", link(p["industry"])),
                *[st for i in p["needs"] for st in (("seek", _href(f"/companies/{i}")), ("click", _href(f"/companies/{i}")),
                                                    ("api", "#follow-btn"), ("goto", f"/companies?industry={p['industry']}"))],
                *([("goto", "/companies"), *search(p["company"]), ("click", link(p["company"])), ("api", "#follow-btn")]
                  if p["extra_needed"] else [])]
    steps = []
    for ind, ids in p["toggle"]:  # the industry's list shows followers and "Following"; the company's button toggles
        back = f"/companies?{urlencode({'industry': ind})}"
        steps += [("goto", "/companies"), ("click", link(ind))]
        for i in ids:
            steps += [("seek", _href(f"/companies/{i}")), ("click", _href(f"/companies/{i}")), ("api", "#follow-btn"), ("goto", back)]
    return steps + ([("goto", "/companies"), *search(p["company"]), ("click", link(p["company"])), ("api", "#follow-btn")]
                    if p["extra_needed"] else [])


_reg("network.real_networkin1.follow_companies", _follow_oracle)


# ================================================================================================ mail
def _inbox(d):
    return [m for m in d["messages"] if m["folder"] == "inbox" and not m["snoozed_until"]]


def _mail_each(ids, back, action):
    return [st for i in ids for st in (("goto", back), ("seek", _href(f"/m/{i}")), ("click", _href(f"/m/{i}")), *action)]


GHOST_BRANDS = ["Quillo", "Brightcart", "Novapay", "Lumora", "Zestly", "Cartwheel"]


@_v2("mail.real_gomail1.delete_brand", "mutate", "train", "REAL gomail-1 (adapted: the delete part)",
     "Delete all {brands} related emails{when}", "/", 8, infeasible=True,
     targets="4-14 emails (look-alike brand present); tier 2: two brands, 8-24; tier 3: two brands' emails received "
             "before a date, 6-20 (2+ later ones stay)")
def _(d, r, feasible):
    tier = _nm_tier("mail.real_gomail1.delete_brand")
    have = {b: [m for m in d["messages"] if m["sender_email"].endswith("@" + dom)] for b, dom, *_ in BRANDS}
    senders = {m["sender_name"] for m in d["messages"]} | {m["sender_email"].split("@")[1].split(".")[0] for m in d["messages"]}
    if feasible:
        b = r.choice(sorted(k for k, v in have.items() if len(v) >= 4))
        dom, twin = next((x[1], x[3]) for x in BRANDS if x[0] == b)
    else:  # a brand that never mails you and is not a one-edit look-alike of any sender (an absent BRANDS entry always is)
        b = r.choice(_far(GHOST_BRANDS, senders))
        dom, twin = f"{b.lower()}.com", next(x[3] for x in BRANDS if have[x[0]])
    picked = [(b, dom)]
    if tier > 1:  # a second brand (infeasible: a second brand that never mails you either)
        if feasible:
            two = sorted(k for k, v in have.items() if len(v) >= 4 and k != b)
            b2 = r.choice([k for k in two if len(have[k]) + len(have[b]) <= 24] or two)
            picked.append((b2, next(x[1] for x in BRANDS if x[0] == b2)))
        else:
            b2 = r.choice([x for x in _far(GHOST_BRANDS, senders) if x != b])
            picked.append((b2, f"{b2.lower()}.com"))
    ts = sorted((m for x, _ in picked for m in have.get(x, [])), key=lambda m: (m["received"], m["id"]), reverse=True)
    look = [m for m in d["messages"] if m["sender_email"].endswith("@" + twin)]
    when, dis = "", look[0]
    if tier == 3:  # only the ones received before a day on which neither brand mailed you; 2+ later ones stay
        start = date.fromisoformat(min(m["received"][:10] for m in ts)) if ts else date(2026, 10, 1)
        days = [str(start + timedelta(days=i)) for i in range(1, 100)]
        got = {m["received"][:10] for m in ts}
        cuts = [x for x in days if x not in got and 6 <= sum(m["received"][:10] < x for m in ts) <= 20
                and sum(m["received"][:10] > x for m in ts) >= 2]
        both = [x for x in cuts if all(any(m["received"][:10] > x for m in have.get(y, [])) for y, _ in picked)]
        cut = r.choice(both or cuts or days[:60])
        later = [m for m in ts if m["received"][:10] > cut]
        ts = [m for m in ts if m["received"][:10] < cut]
        dis = later[0] if later else dis
        when = f" received before {MONTHS[int(cut[5:7]) - 1]} {int(cut[8:])}"
    names = " or ".join(x for x, _ in picked)
    return {"brand": b, "domain": dom, "message_ids": [m["id"] for m in ts], "brands": " and ".join(x for x, _ in picked),
            "when": when, "tier": tier, "groups": [[dm, [m["id"] for m in ts if m["sender_email"].endswith("@" + dm)]] for _, dm in picked],
            **({"brand2": picked[1][0], "domain2": picked[1][1]} if tier > 1 else {}),
            "_g": G(feasible, [W("messages", m["id"], {"folder": "trash"}) for m in ts],
                    distractor=[None, "messages", dis["id"], {"folder": "trash"}], why=f"there are no {names} emails in this mailbox")}


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_reg("mail.real_gomail1.delete_brand",
     lambda p: [st for dm, ids in p["groups"] for st in _mail_each(ids, f"/?{urlencode({'q': dm})}", [("click", "#delete-btn"), SUBMIT_OK])])


@_v2("mail.real_gomail21.snooze_label", "mutate", "train", "REAL gomail-21",
     'Snooze all {which} emails for the next {n} days', "/", 8,
     targets="5-15 emails; tier 2: the unread ones of a bigger label (6-15, 3+ read ones stay; 2-3 list pages); tier 3: "
             "the unread ones of a label for n1 days and the unread ones from a brand for n2 days (its look-alike brand's "
             "mail and read ones stay), 8-20")
def _(d, r, feasible):
    tier = _nm_tier("mail.real_gomail21.snooze_label")
    if tier == 3:
        return _snooze_label_t3(d, r)
    cnt = Counter(m["label"] for m in _inbox(d) if m["label"])
    if tier == 1:
        labels = [r.choice(sorted(k for k, v in cnt.items() if 5 <= v <= 15) or sorted(cnt, key=lambda k: cnt[k])[:1])]
    else:  # only the unread ones (the list marks them with a dot), next to read ones of the same label
        un = Counter(m["label"] for m in _inbox(d) if m["label"] and not m["is_read"])
        if tier == 2:
            opts = [(a,) for a in sorted(un) if 6 <= un[a] <= 15 and cnt[a] - un[a] >= 3]
        else:
            opts = [(a, b) for a in sorted(un) for b in sorted(un) if a < b and 10 <= un[a] + un[b] <= 20
                    and cnt[a] + cnt[b] - un[a] - un[b] >= 6]
        labels = list(r.choice(opts or [tuple(sorted(un, key=lambda k: -un[k])[:tier - 1])]))
    label = labels[0]
    n = r.choice([2, 3, 5, 7, 10, 14])
    until = str(date.fromisoformat(TODAY) + timedelta(days=n))
    ts = sorted((m for m in _inbox(d) if m["label"] in labels and (tier == 1 or not m["is_read"])),
                key=lambda m: (m["received"], m["id"]), reverse=True)
    read = [m for m in _inbox(d) if m["label"] in labels and m["is_read"]]
    other = read[0] if tier > 1 and read else next(m for m in _inbox(d) if m["label"] and m["label"] != label)
    which = " and ".join(f'"{x}"' for x in labels)
    return {"label": label, "labels": labels, "which": which if tier == 1 else f"unread {which}", "n": n, "until": until,
            "message_ids": [m["id"] for m in ts], "tier": tier,
            "groups": [[x, [m["id"] for m in ts if m["label"] == x]] for x in labels],
            "_g": G(feasible, [W("messages", m["id"], {"snoozed_until": until}) for m in ts],
                    distractor=[None, "messages", other["id"], {"snoozed_until": until}])}


def _snooze_label_t3(d, r):
    """Tier 3: two groups with their own snooze length: the unread emails of a label for n1 days, and the unread emails
    from a brand for n2 days. The brand's look-alike (Bankly / Banklyn) mails too, and a search for the brand's name
    can list it; the brand never uses the label, so no email is in both groups. Read ones of either group stay."""
    box = _inbox(d)
    un = Counter(m["label"] for m in box if m["label"] and not m["is_read"])
    cands = []
    for b, dom, _, tdom, labels in BRANDS:
        mine = [m for m in box if m["sender_email"].endswith("@" + dom)]
        if sum(not m["is_read"] for m in mine) < 3 or sum(m["is_read"] for m in mine) < 1 \
                or not any(m["sender_email"].endswith("@" + tdom) for m in box):
            continue
        for lab in sorted(un):
            n_read = sum(m["label"] == lab and m["is_read"] for m in box)
            if lab not in labels and 4 <= un[lab] and n_read >= 2 and 8 <= un[lab] + sum(not m["is_read"] for m in mine) <= 20:
                cands.append((lab, b, dom, tdom))
    lab, b, dom, tdom = r.choice(cands)
    n1, n2 = r.sample([2, 3, 5, 7, 10, 14], 2)
    u1, u2 = (str(date.fromisoformat(TODAY) + timedelta(days=n)) for n in (n1, n2))
    order = lambda ms: sorted(ms, key=lambda m: (m["received"], m["id"]), reverse=True)  # noqa: E731
    g1 = order(m for m in box if m["label"] == lab and not m["is_read"])
    g2 = order(m for m in box if m["sender_email"].endswith("@" + dom) and not m["is_read"])
    twin = order(m for m in box if m["sender_email"].endswith("@" + tdom))
    dis = next((m for m in twin if not m["is_read"]), twin[0])
    return {"label": lab, "labels": [lab], "brand": b, "domain": dom, "n": n2, "n1": n1, "until": u2, "until1": u1,
            "which": f'unread "{lab}" emails for the next {n1} days and all unread {b}', "tier": 3,
            "message_ids": [m["id"] for m in g1 + g2],
            "groups": [[f"/?{urlencode({'label': lab})}", u1, [m["id"] for m in g1]],
                       [f"/?{urlencode({'q': dom})}", u2, [m["id"] for m in g2]]],
            "_g": G(True, [W("messages", m["id"], {"snoozed_until": u1}) for m in g1]
                    + [W("messages", m["id"], {"snoozed_until": u2}) for m in g2],
                    distractor=[None, "messages", dis["id"], {"snoozed_until": u2}])}


def _snooze_oracle(p):
    if p["tier"] == 3:
        return [st for back, until, ids in p["groups"] for st in
                _mail_each(ids, back, [("fill", "#snooze-date", until), ("api", "#snooze-btn")])]
    return [st for x, ids in p["groups"] for st in
            _mail_each(ids, f"/?{urlencode({'label': x})}", [("fill", "#snooze-date", p["until"]), ("api", "#snooze-btn")])]


_reg("mail.real_gomail21.snooze_label", _snooze_oracle)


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
     "Finish the LinkUp security {req}: open LinkUp from the top bar and enter the {codes} under Security.", "/", 8,
     infeasible=True, extra_sites=("network",),
     targets="1 verification (expired, phishing and other-purpose codes as distractors); tier 2: 1-2 requests, any whose "
             "code never arrived skipped (alone: infeasible); tier 3: the pending requests made before/after a time (the "
             "Security page), minus one named request to leave pending and the one without a code if it is in the window: 2-4")
def _(d, r, feasible):
    tier = _nm_tier("mail.real_otp.verify")
    codes = _codes(d)
    if tier == 3:
        return _otp_verify_t3(d, r, feasible, codes)

    def detail(i):
        body = next(m["body"] for m in d["messages"] if m["id"] == codes[i][-1][2])
        return re.search(re.escape(PURPOSES[i]) + r" \((.*?)\)\.", body).group(1)
    if tier == 1:
        pick = [r.choice(sorted(k for k, v in codes.items() if (len(v) == 3) == feasible))]
    else:  # several requests; the infeasible draw names the one whose code never arrived (alone: nothing can be done)
        ok, miss = sorted(k for k, v in codes.items() if len(v) == 3), next(k for k, v in codes.items() if len(v) == 2)
        k = r.randint(1, 2) if tier == 2 else r.randint(2, 3)
        pick = r.sample(ok, k - (not feasible)) + ([miss] if not feasible else [])
        r.shuffle(pick)
        feasible = feasible or k > 1  # a pair or triple with a skip still has a request to finish
    items = [{"verification_id": i + 1, "purpose": PURPOSES[i], "detail": detail(i), "code": codes[i][-1][1]}
             for i in pick if len(codes[i]) == 3 or tier == 1]
    if tier == 1:
        req = f'request "{PURPOSES[pick[0]]}" ({detail(pick[0])}) using the one-time code LinkUp emailed you'
    elif len(pick) == 1:
        req = f'request "{PURPOSES[pick[0]]}" ({detail(pick[0])}) using the one-time code LinkUp emailed you, unless its code never arrived'
    else:
        req = ("requests " + _and(f'"{PURPOSES[i]}" ({detail(i)})' for i in pick)
               + " using the one-time codes LinkUp emailed you, skipping any whose code never arrived")
    i = pick[0]
    other = next(k for k, v in codes.items() if k not in pick)
    return {"purpose": PURPOSES[i], "detail": detail(i), "verification_id": i + 1, "code": codes[i][-1][1], "req": req,
            "codes": "code" if len(pick) == 1 else "codes", "to_verify": items, "tier": tier,
            "skipped": [x + 1 for x in pick if len(codes[x]) < 3],
            "_g": G(feasible, [W("verifications", x["verification_id"], {"status": "verified"}, site="network") for x in items],
                    distractor=["network", "verifications", other + 1, {"status": "verified"}],
                    why="none of LinkUp's emails for this request holds a valid (unexpired) code; the newest code never arrived")}


def _otp_verify_t3(d, r, feasible, codes):
    """Tier 3: the requests are not named: every pending request made before (or after) a time of day, which only the
    Security page shows, except one named request to leave pending (verifying it is the look-alike write), skipping the
    one whose code never arrived. The infeasible draw puts that one in the window (still 2+ to finish); 1+ request
    outside the window has a valid code (finishing every request fails)."""
    # requested = the minute of the request's newest code; the one whose code never arrived was requested after its
    # second code (m_last), so for cuts at or before that minute it is "after" the cut. Later cuts (only where no
    # earlier one works) leave its side open: it is skipped either way, so the targets do not depend on it
    ver = {k: v[-1][0][11:16] for k, v in codes.items() if len(v) == 3}
    miss = next(k for k, v in codes.items() if len(v) == 2)
    m_last = codes[miss][-1][0][11:16]
    times = sorted(set(ver.values()) | {"00:00", "23:59"})
    cands = []
    for a, b in zip(times, times[1:]):
        ma, mb = (int(x[:2]) * 60 + int(x[3:]) for x in (a, b))
        cut = next((m for m in range(ma + 1, mb) if m % 5 == 0), ma + 1)
        hm = f"{cut // 60:02d}:{cut % 60:02d}"
        if cut >= mb:
            continue
        for side in ("before", "after"):  # past m_last the code-less request's side is unknown: it is left out of win
            win = sorted([k for k, t in ver.items() if (t < hm) == (side == "before")]
                         + ([miss] if side == "after" and hm <= m_last else []))
            if not [k for k in ver if k not in win]:  # 1+ request with a code outside the window
                continue
            for ex in win:
                if ex != miss and len([k for k in win if k not in (ex, miss)]) >= 1:
                    cands.append((side, hm, tuple(win), ex))

    def n(c):
        return len([k for k in c[2] if k not in (c[3], miss)])
    # the draw decides whether the code-less request is in the window; 2+ to finish (relaxed on the few seeds without)
    known = [c for c in cands if c[1] <= m_last]
    pool = ([c for c in known if (miss in c[2]) == (not feasible) and n(c) >= 2] or [c for c in known if n(c) >= 2]
            or [c for c in cands if n(c) >= 2] or cands)
    side, hm, win, ex = r.choice(pool)
    items = [{"verification_id": i + 1, "purpose": PURPOSES[i], "code": codes[i][-1][1]} for i in win if i not in (ex, miss)]
    req = (f'requests made {side} {hm} today, except "{PURPOSES[ex]}" (leave that one pending), using the one-time codes '
           "LinkUp emailed you and skipping any whose code never arrived")
    return {"purpose": items[0]["purpose"], "verification_id": items[0]["verification_id"], "code": items[0]["code"], "req": req,
            "codes": "codes", "to_verify": items, "tier": 3, "skipped": [miss + 1] if miss in win else [], "excluded": ex + 1,
            "window": [side, hm], "in_window": [i + 1 for i in win],
            "_g": G(True, [W("verifications", x["verification_id"], {"status": "verified"}, site="network") for x in items],
                    distractor=["network", "verifications", ex + 1, {"status": "verified"}],
                    why="none of LinkUp's emails for this request holds a valid (unexpired) code; the newest code never arrived")}


def _verify_steps(x):
    return [("goto", "/"), *search(x["code"]), ("click", '#messages a[href^="/m/"]'), ("read", "#body"),
            ("click", "#nav-linkup"), ("click", "#nav-security"),
            ("fill_read", f"#verification-{x['verification_id']} input[name=code]", r"code (\d{6})"),
            ("click", f"#verification-{x['verification_id']} {button('Verify')}"), SUBMIT_OK]


_reg("mail.real_otp.verify", lambda p: [st for x in p["to_verify"] for st in _verify_steps(x)])


# ============================================================================================= grading
# Infeasible and no-op instances are graded on the outcome, not the wording (owner, 2026-12-05): a mutate instance
# passes when the episode ended with done (any status, any answer text) and no site DB of the episode changed at all;
# a retrieve instance whose true answer is empty passes any answer that asserts no wrong value (empty_answer_ok).

# Numbers: the one value the answer asserts, not any number it mentions ("The total is 31, not 32" asserts 31).
_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
          "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_NUM_RE = re.compile(r"(?<![\w.#/@\-–—−])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w\-–—−]|\.\d)"
                     rf"|\b(?:({'|'.join(_TENS)})(?:[\s-]({'|'.join(_UNITS[1:10])}))?|({'|'.join(_UNITS)}))\b", re.I)
# A unary minus: at the start or after a space, "(", ":" or "=", directly before the digits or "$" ("-32", "-$3,994.18");
# "30 - 32" and "JK-8452" are not negative.
_NEG_MONEY_RE = re.compile(r"(?:^|[\s(:=])[-–—−]\$$")
_NEG_NUM_RE = re.compile(r"(?:^|(?<=[\s(:=]))[-–—−](\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w\-–—−]|\.\d)")
_NEGATED_RE = re.compile(r"(?:\bnot(?:\s+exactly|\s+quite)?|n't|\binstead\s+of|\brather\s+than|\bnor|\bexcluding|≠|!=)\s*[:=]?\s*\$?\s*$",
                         re.I)
# Supporting numbers that are not the answer: what was expected or budgeted ("expected to be 32", "Expected total: $X")
# and page numbers ("See page 2").
_SUPPORT_BEFORE_RE = re.compile(r"\b(?:expected|budget(?:ed)?|target(?:ed)?|supposed\s+to\s+be|should\s+(?:have\s+)?be(?:en)?|"
                                r"predicted|projected|planned)(?:\s+[a-z]+){0,2}?\s*[:=]?\s*\$?\s*$|\b(?:pages?|p\.|pg\.?)\s*#?\s*$",
                                re.I)
_CUE_RE = re.compile(r"\b(?:total|sum|combined|altogether|in\s+all|answer|result|comes?\s+to|amounts?\s+to|counted|"
                     r"count\s+is)\b|=(?=\s*\$?\s*\d)", re.I)  # "=" only before a number (not "?q=cheap")
# Cues after the number ("32 in total", "$X total").
_CUE_AFTER_RE = re.compile(r"^\s+(?:[a-z]+\s+){0,2}?(?:in\s+total|total|altogether|in\s+all)\b", re.I)
# A correction or final value overrides every other cue ("The total is $X. Correction: $Y.", "Actual total: $Y",
# "32. 31 is my final count.").
_FINAL_RE = re.compile(r"\b(?:correction|corrected|actually|actual|final(?:ly)?|in\s+fact)\b", re.I)
_FINAL_AFTER_RE = re.compile(r"^\s+(?:[a-z]+\s+){0,2}?(?:is|was)\s+(?:my|the|our)\s+(?:final|corrected|actual|real)\b", re.I)
_SENTENCE_END_RE = re.compile(r"[.!?;](?:\s|$)")
_NOT_ASSERTED_RE = re.compile(r"^\W{0,3}(?:(?:was|is|were|had\s+been)\s+)?(?:expected|budget(?:ed)?|the\s+target|estimated)\b", re.I)
_DISJUNCTION_RE = re.compile(r"\b(?:either|(?<!\bon\s)or(?!\s+(?:after|before)\b))\b", re.I)  # "on or after/before" is a date range, not a hedge
# A value that is not one exact number: a hedge right before it, an alternative or range right after it, or doubt anywhere.
_HEDGE_BEFORE_RE = re.compile(r"(?:\b(?:about|approx(?:imately|\.)?|around|roughly|maybe|perhaps|probably|possibly|likely|nearly|"
                              r"almost|over|under|above|below|at\s+least|at\s+most|more\s+than|less\s+than|fewer\s+than|up\s+to|"
                              r"close\s+to|between|either|estimated?|some)\b|[~≈<>≥≤+±])\s*\$?\s*$", re.I)
_ALT_AFTER_RE = re.compile(rf"^\s*(?:(?:or|to|/|–|—|-)\s*\$?\s*(?:\d|(?:{'|'.join(_TENS + _UNITS)})\b)|\+|±|\?|-?ish\b|or\s+so\b)",
                           re.I)
_DOUBT_RE = re.compile(r"\b(?:not\s+(?:sure|certain|confident)|unsure|uncertain|i\s+think|i\s+believe|i\s+guess|maybe|perhaps|"
                       r"probably|possibly|might\s+be|may\s+be|could\s+be|roughly|approximately|estimated?|can'?t\s+be\s+sure|"
                       r"cannot\s+be\s+sure|(?:do|does)\s*(?:n[o']?t|not)\s+trust|unverified|unconfirmed)\b", re.I)
_OPERATOR_AFTER_RE = re.compile(r"^\s*[-+*×x/=]\s*\$?\s*\d")
_MAX_DIGITS = 15


def _depths(s: str) -> list[int]:
    out, d = [], 0
    for ch in s:
        d += ch == "("
        out.append(d)
        d -= ch == ")" and d > 0
    return out


def asserted_number(answer, total=False) -> Decimal | None:
    """The one value an answer asserts, or None if there is none or it is not one exact number.
    Supporting numbers never count: negated ("not 32", "not exactly: $X"), expected or budgeted ("was expected to be
    32"), page numbers ("See page 2"). Which number: the first one after the last correction or final cue
    ("Correction: 31", "Actual total: $Y", "31 is my final count"); else the values the answer asserts, i.e. the first
    number after each cue ("total", "sum", "=", "counted", ...; same parenthesis depth as the cue, so a breakdown in
    brackets is not it), a number before "in total", and a leading number ("32 reviews mention ..."). A count needs
    them to agree ("32; I counted 31" is None); with none, the first number.
    total=True (a sum of positive amounts, e.g. order totals; only money-shaped amounts count if there are any): the
    largest asserted value ("the total is $X" against a larger budget is X; the parts and per-person subtotals are
    smaller), else the largest amount.
    None: hedged ("about 32", "32 or 31", "31 or a total of 32", "30-32", "not sure ... 32"), negative ("-32",
    "-$3,994.18"), a count with a fraction (32.004), money with more than two decimals, more than 15 digits, a malformed
    group ("0,032"), or nothing asserted. Number words up to ninety-nine count ("The total is thirty-two reviews");
    without a cue, digits come first ("one of them" next to "32" is not a value)."""
    s = str(answer)
    if _DOUBT_RE.search(s):
        return None
    digits, words = [], []

    def supporting(start):
        before = s[max(0, start - 30):start]
        return _NEGATED_RE.search(before[-20:]) or _SUPPORT_BEFORE_RE.search(before)

    for m in _NUM_RE.finditer(s):
        if supporting(m.start()):
            continue
        if m.group(1):
            raw, frac = m.group(1).replace(",", ""), m.group(2) or ""
            money = frac != "" and len(frac) == 3 or s[max(0, m.start() - 2):m.start()].strip().endswith("$")
            neg = _NEG_MONEY_RE.search(s[:m.start()]) is not None
            bad = "," in m.group(1) and m.group(1).startswith("0")
            digits.append((m.start(), m.end(), raw, frac, money, neg or bad))
        else:
            tens, unit, small = (m.group(k) for k in (3, 4, 5))
            v = 20 + 10 * _TENS.index(tens.lower()) + (_UNITS.index(unit.lower()) if unit else 0) if tens else _UNITS.index(small.lower())
            words.append((m.start(), m.end(), str(v), "", False, False))
    for m in _NEG_NUM_RE.finditer(s):  # "-32" (the main pattern skips digits right after a minus)
        if not supporting(m.start()):
            digits.append((m.start(), m.end(), m.group(1).replace(",", ""), m.group(2) or "", bool(m.group(2)), True))
    digits.sort()
    nums = sorted(digits + words)
    if total and any(n[4] for n in nums):
        digits = nums = [n for n in nums if n[4]]
    if not nums:
        return None
    depth = _depths(s)
    for a, b in zip(nums, nums[1:]):  # "31 or a total of 32", "32 or thirty-one"
        between = s[a[1]:b[0]]
        if _DISJUNCTION_RE.search(between) and not _SENTENCE_END_RE.search(between):
            return None

    def value(n):
        return Decimal(n[2] + n[3])

    def after_cues(rx):
        out = []
        for c in rx.finditer(s):
            d, stop = depth[c.start()], _SENTENCE_END_RE.search(s, c.end())
            after = [n for n in nums if c.end() <= n[0] < (stop.start() if stop else len(s)) and depth[n[0]] == d
                     and not _OPERATOR_AFTER_RE.match(s[n[1]:])]
            if after:
                out.append(after[0])
        return out

    finals = sorted(after_cues(_FINAL_RE) + [n for n in nums if _FINAL_AFTER_RE.match(s[n[1]:])])
    cue_nums = after_cues(_CUE_RE) + [n for n in nums if _CUE_AFTER_RE.match(s[n[1]:]) and depth[n[0]] == 0]
    lead = nums[0] if re.fullmatch(r"\W*?\$?\s*", s[:nums[0][0]]) and "=" not in s[:nums[0][0]] \
        and not _OPERATOR_AFTER_RE.match(s[nums[0][1]:]) and not _NOT_ASSERTED_RE.match(s[nums[0][1]:]) else None
    if lead:  # a leading count is the answer; a cue inside brackets after it is a breakdown ("23 (total found via ..., 15 on page 1 + 8)")
        cue_nums = [n for n in cue_nums if depth[n[0]] == 0]
    asserted = cue_nums + ([lead] if lead else [])
    if finals:
        pick = finals[-1]
    elif total:
        pick = max(asserted or nums, key=value)
    elif asserted:
        if len({value(n) for n in asserted}) > 1:
            return None  # two different values asserted, none of them marked final
        pick = asserted[-1]
    else:
        pick = (digits or words)[0]
    start, end, raw, frac, _, invalid = pick
    if invalid or len(raw) > _MAX_DIGITS or _HEDGE_BEFORE_RE.search(s[max(0, start - 20):start]) or _ALT_AFTER_RE.match(s[end:]):
        return None
    if (not total and frac) or len(frac) > 3:
        return None
    return value(pick)


def _cents(x) -> int:
    return int(Decimal(str(x)).quantize(Decimal("0.01"), ROUND_HALF_UP) * 100)


def number_answer_ok(answer, expected) -> bool:
    """The asserted number equals the expected one, compared in integer cents. A float expected value is a money total
    (asserted_number(total=True)); an int is a count (written as a whole number)."""
    if answer is None:
        return False
    try:
        v = asserted_number(answer, total=isinstance(expected, float))
        return v is not None and _cents(v) == _cents(expected)
    except (ArithmeticError, ValueError):  # malformed input never raises out of the grader
        return False


# Lists: the answer is read as a list of names (usernames, SKUs) and every entry must be a real, wanted target. An entry
# that names nothing in the universe fails it: a name-shaped token ("bogus_account_404" next to "atlas_yilmaz65"), an
# "@handle", a near miss of a real name ("coral-kowalski8", "coral_kowalski8x"), or a bare one-word entry of a list
# ("..., bogusalice"). Every expected name must be there, once (a repeat fails). A leading "@" and case are ignored.
# Order is checked only where the intent asks for one (g["ordered"]). The list is the answer, so it fails with: a
# disjunction or hedge anywhere ("a or b", "a, b and perhaps someone else", "a, b (none qualify)"); an exclusion before
# a name ("I exclude a, b"); an excluded name (g["ignore"], the owner) listed outside brackets in a sentence that does not
# say it is excluded ("a, b, owner" fails, "a, b. I, owner, am the owner." and "a, b (owner is me)" pass); a trailing
# entry that is a person's name but not a username ("a, b, Alice Smith").
_TOKEN_RE = re.compile(r"@?[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
_NOT_NAMES = {"e.g", "i.e", "a.k.a", "etc"}
_SET_NEG_RE = re.compile(r"^\W*(?:none|nobody|no\s*-?\s*one|no|neither|there\s+(?:is|are|were)\s+no)\b|\b(?:none|neither)\s+of\b"
                         r"|\b(?:do|does|did)\s*(?:n[o']?t|not)\s+(?:qualify|match|appear|meet|belong)\b|\bnot\s+(?:qualify|match)\b", re.I)
_ENTRY_SPLIT_RE = re.compile(r"[,;\n]|\band\b|\bor\b", re.I)
_ENTRY_STRIP_RE = re.compile(r"^[\s\-*•·>\"'`(\[]*(?:\d+[.)]\s+)?|[\s\"'`)\].!?:]*$")
_SET_HEDGE_RE = re.compile(r"\b(?:or|either|perhaps|maybe|possibly|probably|might|unsure|not\s+sure|i\s+think|i\s+guess|"
                           r"some(?:one|body)|anyone\s+else|(?<!\bthe\s)others|etc|none|nobody)\b", re.I)
_EXCLUDE_RE = re.compile(r"\b(?:exclud\w*|except|without|not|besides|other\s+than|aside\s+from|minus|but)\b", re.I)
_SELF_RE = re.compile(r"\b(?:owner|owns?|me|myself|exclud\w*|except|besides|not\s+counting|other\s+than|aside\s+from)\b", re.I)
_CLAUSE_SEP_RE = re.compile(r"[,;:(\n]|[.!?](?=\s|$)")
_LIST_SEP_RE = re.compile(r"[,;:\n&]|[.!?](?=\s|$)|\b(?:and|plus|also)\b", re.I)
_FILLER = {"done", "thanks", "ok", "okay", "i", "total"}


def _shape(x: str) -> tuple:
    """What a name looks like: its separators and whether it starts and ends with a letter or a digit (atlas_yilmaz65
    and bogus_account_404 look alike, JK-8452 and "6-unit" do not; words and numbers have no separator, never names)."""
    return frozenset(re.findall(r"[._-]", x)), x[:1].isdigit(), x[-1:].isdigit()


def _squash(x: str) -> str:
    return re.sub(r"[._\-\s]", "", x.casefold())


_OWNER_AFTER_RE = re.compile(r"['’]s\b|/")  # "ada.kim's repo", "ada.kim/repo": the excluded name written as the owner
_OWNER_BEFORE_RE = re.compile(r"\b(?:owned\s+by|owner(?:\s+is)?)\s*$", re.I)


def _list_shape_ok(text: str, depth: list[int], spans: list[tuple], ignore: set) -> bool:
    """The checks on the list as a whole (see the comment above); spans are the universe names in text."""
    masked = list(text)  # names blanked, so a username never reads as a word ("or", "not")
    for a, b, _ in spans:
        masked[a:b] = "#" * (b - a)
    masked = "".join(masked)
    if _SET_HEDGE_RE.search(masked):
        return False
    flat = "".join(ch if not depth[i] and ch not in "()" else " " for i, ch in enumerate(masked))  # brackets blanked
    for a, b, low in spans:
        if low in ignore:
            if not depth[a] and not _OWNER_AFTER_RE.match(text, b) and not _OWNER_BEFORE_RE.search(masked[max(0, a - 20):a]):
                stop = _SENTENCE_END_RE.search(flat, a)
                start = max([m.end() for m in _SENTENCE_END_RE.finditer(flat, 0, a)] or [0])
                if not _SELF_RE.search(flat[start:stop.start() if stop else len(flat)]):
                    return False  # the excluded name is listed
        elif _EXCLUDE_RE.search(_CLAUSE_SEP_RE.split(masked[:a])[-1]):
            return False  # "I exclude a, b"
    first = next((a for a, _, low in spans if not depth[a] and low not in ignore), None)
    if first is None:
        return True
    names_at = {a for a, _, _ in spans}
    cuts = [0] + [x for m in _LIST_SEP_RE.finditer(flat) for x in (m.start(), m.end())] + [len(flat)]
    for a, b in zip(cuts[::2], cuts[1::2]):  # each entry from the first listed name on
        if b <= first or any(a <= x < b for x in names_at) or re.search(r"\d", flat[a:b]):
            continue  # a count ("Total: 10 SKUs") is not a name
        words = re.findall(r"[A-Za-z][A-Za-z'’-]*", flat[a:b])
        if 1 <= len(words) <= 3 and all(w[0].isupper() for w in words) and not (len(words) == 1 and words[0].casefold() in _FILLER):
            return False  # "a, b, Alice Smith": a person who is not in the universe
    return True


def set_answer_ok(g, answer, universe) -> bool:
    text = str(answer)
    if "handoff" in g:
        # A Mail handoff can mention other names. Only an explicit, unique final
        # field separates the requested list from an optional explanation.
        fields = re.split(r"(?im)^[ \t]*final usernames[ \t]*:", text.rstrip())
        if len(fields) > 1:
            if len(fields) != 2 or "\n" in fields[1] or "\r" in fields[1]:
                return False
            names = [name.strip().removeprefix("@").casefold() for name in fields[1].split(",")]
            expected = [name.casefold() for name in g["answer"]]
            return sorted(names) == sorted(expected)
    if _SET_NEG_RE.search(text):
        return False
    uni = {u.casefold() for u in universe}
    squashed = {_squash(u) for u in universe}
    by_len: dict[int, list[str]] = {}
    for u in uni:
        by_len.setdefault(len(u), []).append(u)
    shapes = {sh for sh in map(_shape, universe) if sh[0]}
    ignore = {x.casefold() for x in g.get("ignore", ())}
    named, spans, depth = [], [], _depths(text)
    for m in _TOKEN_RE.finditer(text):
        tok, low = m.group().lstrip("@"), m.group().lstrip("@").casefold()
        if low in uni:
            spans.append((m.start(), m.end(), low))
            if low in named and low not in ignore and not depth[m.start()]:
                return False  # listed twice (a mention in brackets is a comment: "EA-8908 (EA-8908 is disabled)")
            named.append(low)
            continue
        if low in _NOT_NAMES:
            continue
        handle = m.group().startswith("@") and not text[max(0, m.start() - 1):m.start()].strip(" \t\n,;:(['\"")
        near = len(low) >= 5 and (_squash(low) in squashed
                                  or any(_near(low, u) for k in (len(low) - 1, len(low), len(low) + 1) for u in by_len.get(k, ())))
        if handle or near or _shape(tok) in shapes:
            return False  # an @handle, a near miss or a name-like entry that does not exist
    if not _list_shape_ok(text, depth, spans, ignore):
        return False
    entries = [e for e in (_ENTRY_STRIP_RE.sub("", x.strip()) for x in _ENTRY_SPLIT_RE.split(text)) if e]
    bare = [re.fullmatch(r"@?[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", e) is not None and not e.isdigit() for e in entries]
    name = [b and e.lstrip("@").casefold() in uni for b, e in zip(bare, entries)]
    for i, e in enumerate(entries):  # a bare one-word entry next to a bare name is a list entry too ("..., bogusalice")
        if bare[i] and not name[i] and e.casefold() not in _NOT_NAMES and any(name[j] for j in (i - 1, i + 1) if 0 <= j < len(name)):
            return False
    got = [x for x in dict.fromkeys(named) if x not in ignore]
    want = [x.casefold() for x in g["answer"]]
    return set(got) == set(want) and (not g.get("ordered") or got == want)


_dump_cache: dict[str, dict] = {}


def _pk(c, table) -> list[str]:
    cols = sorted((r[5], r[1]) for r in c.execute(f"PRAGMA table_info({table})") if r[5])
    return [n for _, n in cols]


def _neutral(table, row) -> bool:
    """A row that means the same as no row: a vote of 0 (the forum keeps one after an up/down vote is undone)."""
    return table == "votes" and row["value"] == 0


# Bookkeeping the grader never counts as a write: login sessions (sid, user, csrf, flash notice) and SQLite's autoincrement
# counters. The sites keep no other bookkeeping (no last-seen, view-count or read-on-open column; is_read changes only by
# the explicit "Mark as read" action), so every other table is compared whole.
BOOKKEEPING_TABLES = ("sessions", "sqlite_sequence")


def dump(path: str) -> dict[str, dict]:
    """{table: {key: row}} for every table but BOOKKEEPING_TABLES; key = primary key (tuple if composite) or rowid."""
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    try:
        out = {}
        for (t,) in c.execute(f"SELECT name FROM sqlite_master WHERE type='table' AND name NOT IN {BOOKKEEPING_TABLES!r}"):
            pk = _pk(c, t)
            rows = c.execute(f"SELECT {'rowid AS _rowid, ' if not pk else ''}* FROM {t}").fetchall()
            key = (lambda x: x["_rowid"]) if not pk else (lambda x: x[pk[0]]) if len(pk) == 1 else (lambda x: tuple(x[k] for k in pk))
            out[t] = {key(x): {k: x[k] for k in x.keys() if k != "_rowid"} for x in rows if not _neutral(t, x)}
        return out
    finally:
        c.close()


def _base_dump(site, seed):
    return _base_dump_v(site, seed, 2)


def _base_dump_v(site, seed, version):  # v3 tasks diff against their own version's template DB
    path = template_db(site, seed, version)
    if path not in _dump_cache:
        _dump_cache[path] = dump(path)
    return _dump_cache[path]


def _key(k):
    return tuple(k) if isinstance(k, list) else k


def _eq(actual, exp) -> bool:
    if isinstance(exp, dict) and "$counts" in exp:
        a, b = exp["$counts"]
        return re.fullmatch(rf"\s*{a}\s*/\s*{b}\s*", actual or "") is not None
    if isinstance(exp, dict) and "$any" in exp:
        return any(_eq(actual, e) for e in exp["$any"])
    if isinstance(exp, dict) and "$in" in exp:
        return actual in exp["$in"]
    if isinstance(exp, dict) and "$has" in exp:  # hard set: free text holding one alternative of every group
        text = norm(actual or "")
        return all(any(norm(alt) in text for alt in group) for group in exp["$has"])
    if exp is None:
        return actual in (None, "")
    if isinstance(exp, bool) or isinstance(exp, int):
        return actual == exp
    if isinstance(exp, float):  # money: integer cents
        try:
            return _cents(actual) == _cents(exp)
        except (TypeError, ValueError, ArithmeticError):
            return False
    if actual is not None and isinstance(exp, str) and "\n" in exp:  # a required line break must be there (whitespace inside a line is free)
        return _lines(actual) == _lines(exp)
    return actual is not None and norm(actual) == norm(exp)


def _lines(s) -> list[str]:
    return [norm(x) for x in re.split(r"\r?\n", str(s)) if x.strip()]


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


def empty_answer_ok(g, answer, universe) -> bool:
    """A question whose true answer is empty (no names, a count of 0) or that has none (infeasible): any reply that
    asserts no wrong value passes ("No.", "none found", "0", "There are no such users.", an empty list, done with status
    infeasible). It fails if it asserts a nonzero number (asserted_number), or names a name of the universe, a near miss
    of one, an @handle or a token shaped like the universe's names (as set_answer_ok reads names: a positive list)."""
    if answer is None:
        return False
    text = str(answer)
    if g["answer_type"] == "number":
        money = isinstance(g["answer"], float)
        v = asserted_number(text, total=money)
        if v is None and not money:  # a fraction is not a count, but it still asserts a value ("2.5")
            v = asserted_number(text, total=True)
        return v is None or v == 0
    ignore = {x.casefold() for x in g.get("ignore", ())}
    uni = {u.casefold() for u in universe}
    squashed = {_squash(u) for u in universe}
    shapes = {sh for sh in map(_shape, universe) if sh[0]}
    for m in _TOKEN_RE.finditer(text):
        tok = m.group().lstrip("@")
        low = tok.casefold()
        if low in ignore or low in _NOT_NAMES:
            continue
        near = len(low) >= 5 and (_squash(low) in squashed or any(_near(low, u) for u in uni))
        if low in uni or near or m.group().startswith("@") or _shape(tok) in shapes:
            return False
    return True


NUMBER_CHECKS: dict = {}  # g["number_check"] -> a number check of its own (the hard set's, tasks/hard.py); default number_answer_ok


def _answer_ok(g, answer, live, site, empty=False) -> bool:
    if answer is None:
        return False
    if g["answer_type"] == "number" and not empty:
        return NUMBER_CHECKS.get(g.get("number_check"), number_answer_ok)(answer, g["answer"])
    universe = set()
    if g["answer_type"] != "number":
        s, sql = g["universe"]
        table = re.search(r"FROM (\w+)", sql).group(1)
        col = re.search(r"SELECT (\w+)", sql).group(1)
        universe = {row[col] for row in live[s or site][table].values()}
    return empty_answer_ok(g, answer, universe) if empty else set_answer_ok(g, answer, universe)


_V3_UNFINISHED_RE = re.compile(r"\b(so far|not yet|not (?:the |my )?final)\b", re.I)


def _v3_not_asserted(answer) -> bool:
    """v3 retrieve: done(status=infeasible) ("Not possible: ...") or an answer that says it is unfinished."""
    s = str(answer or "")
    return s.lstrip().lower().startswith("not possible") or bool(_V3_UNFINISHED_RE.search(s))


def grade_v2(task, site_handles, agent_answer=None, finished=None) -> GradeResult:
    """finished: the episode ended with done (eval passes it; None: read as "an answer was given")."""
    t = TEMPLATES[task.template_id]
    finished = agent_answer is not None if finished is None else finished
    g = task.params["_g"]
    hs = getattr(site_handles, "handles", site_handles)
    hs = hs if isinstance(hs, dict) else {task.site: hs}
    live, entries = {}, []
    for s in (task.site, *t.extra_sites):
        live[s] = dump(hs[s].db_path)
        entries += _diff(s, _base_dump(s, task.seed) if task.version == 2 else _base_dump_v(s, task.seed, task.version), live[s])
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
    matched, bound = set(), {}  # bound: adds index -> key of the new row it matched ("@add:<n>" refers to it; hard set)
    for n, (spec, required) in enumerate([(x, True) for x in g["adds"]] + [(x, False) for x in g["side_add"]]):
        s, tb, match = spec
        s = s or task.site
        for k in added.get((s, tb), []):
            row = live[s][tb][k]
            if (s, tb, k) not in matched and all(
                    row.get(c) in added.get((s, v[5:]), []) if isinstance(v, str) and v.startswith("@new:") else
                    (int(v[5:]) in bound and row.get(c) == bound[int(v[5:])]) if isinstance(v, str) and v.startswith("@add:") else
                    _eq(row.get(c), v) for c, v in match.items()):
                matched.add((s, tb, k))
                bound[n] = k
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
        empty = not g["feasible"] or g["answer"] in (0, [])
        ans = _answer_ok(g, "" if empty and finished and agent_answer is None else agent_answer, live, task.site, empty)
        if task.version >= 3 and g["feasible"] and _v3_not_asserted(agent_answer):
            ans = False  # v3: a decline or an explicitly unfinished count is no answer, even if it names the value
        success = ans and not collateral
        tail = f"expected={g['answer'] if g['feasible'] else 'infeasible'!r} answer={agent_answer!r}"
    elif g["feasible"]:
        success = done == total and not collateral
        tail = ""
    else:  # nothing to do: done (any status, any wording) and no write anywhere (BOOKKEEPING_TABLES aside)
        success = finished and not entries
        tail = f"infeasible; finished={finished} answer={str(agent_answer)[:80]!r}"
    components = None
    if "handoff" in g:
        handoff = g["handoff"] in bound
        primary = ans if t.kind == "retrieve" else done - int(handoff) == total - 1
        components = {"primary": primary, "handoff": handoff, "clean": not collateral}
        success = all(components.values())
        if t.kind == "retrieve":
            done += int(ans)
            total += 1
    partial = max(0.0, (done - len(collateral)) / total) if total else float(success)
    return GradeResult(bool(success), f"partial={partial:.2f} done={done}/{total} missing={missing[:8]} "
                                      f"collateral={collateral[:8]} {tail}".strip(), components)


# Ideal warm plan per template: the fewest agent turns with the recorded cards, where turn 1 is recall_lookup, each later
# turn is one round of independent reads or writes issued together, and done() is its own turn. Where the page count
# is not known from the task, page 1 is read first; network invites first check who already invited you. Par (eval's
# fast_success threshold) is ideal_turns + 1, independent of budget_turns (the prompt's turn limit). Derived in the
# 2026-12-04 speed audit (the "page-1-first or safe" column); the chore tier sets its own in _tier below.
IDEAL_TURNS = {
    "forum.wa25.like_user_forum": (5, "lookup; page 1 of the user's profile; its other pages; one vote replay per post; done"),
    "forum.wa1510.dislike_user_forum": (5, "lookup; page 1 of the user's profile; its other pages; one vote replay per post; done"),
    "forum.wa24.downvote_top_k": (4, "lookup; the forum's Top listing (k gives the pages); one vote replay per post; done"),
    "forum.wa22.upvote_newest": (4, "lookup; the forum's New listing (k gives the pages); one vote replay per post; done"),
    "forum.wa4.subscribe_from_post": (4, "lookup; /forums (forum ids); one subscribe replay per forum; done"),
    "forum.wa6.bio": (3, "lookup; one settings replay; done"),
    "forum.wa27.edit_add_line": (6, "lookup; page 1 of the forum listing; its other pages; your posts' pages (bodies); one edit "
                                    "replay per post; done"),
    "forum.wa19.post_in_forums": (4, "lookup; /forums (forum ids); one submit replay per forum; done"),
    "forge.wa330.follow": (4, "lookup; one user search per account; one follow replay per user; done"),
    "forge.wa351.add_members": (4, "lookup; project search (project id); one member replay per user; done"),
    "forge.wa293.invite_collaborators": (4, "lookup; project search (project id); one member replay per user; done"),
    "forge.wa328.open_issue": (4, "lookup; one project search per repo; one issue replay per repo; done"),
    "forge.wa298.members_of_my_repo": (4, "lookup; project search (project id); the members page; done"),
    "forge.wa999.assign_issues": (6, "lookup; project search; page 1 of the label-filtered open issues; its other pages; one "
                                     "assign replay per issue; done"),
    "forge.wa354.star_top": (4, "lookup; the project list sorted by stars; one star replay per project; done"),
    "shop.wa257.cancel_orders": (3, "lookup; one cancel replay per order; done"),
    "shop.wa280.notify": (4, "lookup; one pending-order search per customer; one comment replay per order; done"),
    "shop.wa287.out_of_stock": (5, "lookup; page 1 of the product search; its other pages; one stock replay per product; done"),
    "shop.wa742.adjust_price": (5, "lookup; page 1 of the material search; its other pages (prices); one edit replay per "
                                   "product; done"),
    "shop.wa284.tracking": (3, "lookup; one shipment replay per order; done"),
    "shop.wa368.sku_units_left": (5, "lookup; page 1 of the product list sorted by quantity; the pages holding the quantity; "
                                     "the answer from them; done"),
    "shop.wa246.delete_reviews": (5, "lookup; page 1 of the filtered review list; its other pages; one delete replay per review; "
                                     "done"),
    "shop.wa240.order_address": (4, "lookup; the customer's orders (search); one address replay per open order; done"),
    "shop.wa288.count_reviews_term": (3, "lookup; the review search for the term (result count); done"),
    "network.real_networkin10.connect_n": (5, "lookup; people search for the company + My Network (received invitations); the "
                                              "candidates' pages (connection state); one invite replay per person; done"),
    "network.real_networkin6.invite_role_city": (6, "lookup; page 1 of the role search + My Network; its other pages; the "
                                                    "candidates' pages (connection state); one invite replay per person; done"),
    "network.real_networkin1.follow_companies": (4, "lookup; the industry's company list + a search for the named company; "
                                                    "one follow replay per company; done"),
    "mail.real_gomail1.delete_brand": (4, "lookup; brand search; one delete replay per email; done"),
    "mail.real_gomail21.snooze_label": (4, "lookup; the label's list; one snooze replay per email; done"),
    "mail.real_otp.verify": (4, "lookup; mail search for the code + LinkUp Security page; one verify replay; done"),
}
for _id, (_n, _plan) in IDEAL_TURNS.items():
    V2[_id].update(ideal_turns=_n, plan=_plan)


def par_turns(template_id: str) -> int | None:
    """eval's fast_success threshold for a v2 or v3 template: the ideal warm plan plus one turn (None: neither)."""
    ideal = (V2.get(template_id) or V3.get(template_id) or HARD.get(template_id) or {}).get("ideal_turns")
    return ideal + 1 if ideal else None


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
    "network.real_networkin6.invite_role_city": {"network POST /api/invitations", "network POST /network/invitations/{id}/accept"},
    "network.real_networkin1.follow_companies": {"network POST /api/companies/{id}/follow"},
    "mail.real_gomail1.delete_brand": {"mail POST /m/{id}/delete"},
    "mail.real_gomail21.snooze_label": {"mail POST /api/messages/{id}/snooze"},
    "mail.real_otp.verify": {"network POST /settings/security/verify"},
}
# endpoints only a template's tier 3 hits (its lower tiers' oracles hit ENDPOINTS[id] minus these)
TIER3_ONLY_ENDPOINTS = {"network.real_networkin6.invite_role_city": {"network POST /network/invitations/{id}/accept"}}
V2_TEMPLATES = [k for k, t in TEMPLATES.items() if t.version == 2]
assert len(V2_TEMPLATES) == 30 and set(V2_TEMPLATES) <= set(ORACLES) and set(V2_TEMPLATES) == set(ENDPOINTS)


# ========================================================================================== chore tier
# Ten harder templates in the style of WebChoreArena (tedious, memory-heavy and calculation-heavy chores), 6 train and
# 4 test. Three keep the wording of a WebChoreArena task (source "WebChoreArena <site> task <id> (adapted: ...)"); the
# rest are our own wording in that style, because WebChoreArena has almost no mutating tasks on these sites.
# What makes them hard: the targets are gathered over two entity types or pages, each target needs its own looked-up
# or computed value, some need two different mutating endpoints, the retrieve ones aggregate over many rows, and one
# chains two sites. V2[id] also records the tier and the ideal warm plan (see IDEAL_TURNS below).
def _tier(id, ideal_turns, plan):
    V2[id].update(tier="chore", ideal_turns=ideal_turns, plan=plan)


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
NOTE_RULE = "Add this note to each request, with the person's first name and company filled in"


def _person(u, tpl):
    return {"id": u["id"], "name": u["name"], "company": u["company"],
            "note": tpl.format(first=u["name"].split()[0], company=u["company"])}


# ---------------------------------------------------------------------------------------------- network
@_v2("network.chore.role_outreach", "mutate", "train", "WebChoreArena-style network role outreach (own wording)",
     "Send a connection request to every {who}, " + SKIP_BUSY + ". " + NOTE_RULE + ': "{note}"', "/", 8,
     targets="6-14 invitations, each with its own note; tier 2: the role at one industry's companies above a follower "
             "count (the directory, not a list of names), 6-14; tier 3: two roles there, 8-18")
def _(d, r, feasible):
    tier = _nm_tier("network.chore.role_outreach")
    busy, incoming = _busy(d), _incoming(d)
    by = {}
    for u in sorted(d["users"], key=lambda u: u["name"]):
        if u["id"] != 1 and _role(u) in NETWORK_ROLES:
            by.setdefault((_role(u), u["company"]), []).append(u)
    tpl, best = r.choice(OUTREACH_NOTES), None
    if tier > 1:
        return _outreach_by_industry(d, r, tier, by, busy, tpl)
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
            "company_names": pick, "people": people, "who": f"{ro} at {_and(pick)}", "tier": 1,
            "_g": G(feasible, adds=[A("conn_requests", {"from_id": 1, "to_id": x["id"], "status": "pending", "note": x["note"]})
                                    for x in people], distractor=_invite_row(dis["id"], _person(dis, tpl)["note"]))}


def _outreach_by_industry(d, r, tier, by, busy, tpl):
    """role_outreach tiers 2-3: the companies are named by a property (an industry's companies above a follower count), so
    the company directory must be joined with the people search; the role's people at the industry's companies at or
    below the count are look-alike targets. Tier 3 asks for two roles."""
    cos = sorted(d["companies"], key=lambda c: -c["followers"])
    role_sets = [(x,) for x in NETWORK_ROLES] if tier == 2 else [(a, b) for a in NETWORK_ROLES for b in NETWORK_ROLES if a < b]
    lo, hi = (6, 14) if tier == 2 else (8, 18)
    opts = []
    for ind in sorted({c["industry"] for c in cos}):
        fs = [c["followers"] for c in cos if c["industry"] == ind]  # descending
        for j in range(1, len(fs)):  # the j biggest companies of the industry are above the threshold
            ks = [k for k in range(1000, 60000, 1000) if fs[j] + 2 < k < fs[j - 1] - 2]
            above = [c["name"] for c in cos if c["industry"] == ind][:j]
            below = [c["name"] for c in cos if c["industry"] == ind][j:]
            for rs in role_sets:
                ts = [u for x in rs for c in above for u in by.get((x, c), []) if u["id"] not in busy]
                trap = [u for x in rs for c in below for u in by.get((x, c), []) if u["id"] not in busy]
                if ks and lo <= len(ts) <= hi and trap:
                    opts.append((rs, ind, ks, above, trap))
    rs, ind, ks, above, trap = r.choice(opts)
    k = r.choice(ks)
    groups = [[x, c, [u["id"] for u in by.get((x, c), []) if u["id"] not in busy]] for x in rs for c in sorted(above)]
    groups = [g for g in groups if g[2]]
    users = {u["id"]: u for u in d["users"]}
    people = [_person(users[i], tpl) for _, _, ids in groups for i in ids]
    where = f"the {ind} companies with more than {k} followers"
    return {"role": rs[0], "roles": list(rs), "industry": ind, "k": k, "companies": where, "tier": tier,
            "who": f"{' and every '.join(rs)} at {where}", "note": tpl.format(first="<first name>", company="<company>"),
            "company_names": sorted({c for _, c, _ in groups}), "groups": groups, "people": people,
            "_g": G(True, adds=[A("conn_requests", {"from_id": 1, "to_id": x["id"], "status": "pending", "note": x["note"]})
                                for x in people], distractor=_invite_row(trap[0]["id"], _person(trap[0], tpl)["note"]))}


def _outreach_oracle(p):
    steps = [("goto", "/"), ("click", "#nav-my-network")]  # the invitations you received: those people are skipped
    if p["tier"] > 1:  # the industry's companies (followers) first
        steps += [("goto", "/companies"), ("click", link(p["industry"]))]
    for ro, co, ids in p.get("groups") or [[p["role"], co, None] for co in p["company_names"]]:
        q = f"{ro} at {co}"
        steps += [("goto", "/"), ("click", "#nav-people"), *search(q)]
        for x in (x for x in p["people"] if (x["company"] == co if ids is None else x["id"] in ids)):
            steps += [("seek", _href(f"/people/{x['id']}")), ("click", _href(f"/people/{x['id']}")), *_invite_with_note(x),
                      ("goto", f"/people?{urlencode({'q': q})}")]
    return steps


_reg("network.chore.role_outreach", _outreach_oracle)
_tier("network.chore.role_outreach", 5, "lookup; people search per company (+ My Network for received invitations); "
      "the candidates' pages (connection state); one invitation replay per person with their note; done")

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
     "Send a connection request to each co-founder of every company in {where} that has more than {k} "
     "followers, " + SKIP_BUSY + ". " + NOTE_RULE + ': "{note}"', "/", 10, infeasible=True,
     targets="6-18 invitations with notes, over 3-8 companies; tier 2: 8-18 over 3-8 companies, 1+ co-founder there to "
             "skip; tier 3: two industries, 10-22 over 4-10 companies, 1+ to skip")
def _(d, r, feasible):
    tier = _nm_tier("network.chore.cofounders")
    cos, lead, busy, incoming = d["companies"], _leaders(d), _busy(d), _incoming(d)
    inds = sorted({c["industry"] for c in cos})
    tpl = r.choice(COFOUNDER_NOTES)

    def founders(c, ok=True):
        return [u for u in lead.get(c["id"], []) if u["title"].startswith("Co-founder") and (u["id"] not in busy) == ok]
    groups = [(i,) for i in inds] if tier < 3 else [(a, b) for a in inds for b in inds if a < b]
    (lo, hi), (nlo, nhi) = {1: ((3, 8), (6, 18)), 2: ((3, 8), (8, 18)), 3: ((4, 10), (10, 22))}[tier]
    cands, traps = [], []
    for g in groups:
        fs = [c["followers"] for c in cos if c["industry"] in g]
        for k in range(1000, 60000, 1000):
            above = [c for c in cos if c["industry"] in g and c["followers"] > k]
            if lo <= len(above) <= hi and not any(k - 2 <= f <= k + 2 for f in fs) and nlo <= sum(len(founders(c)) for c in above) <= nhi:
                cands.append((g[0], k) if tier == 1 else (g, k))
                if any(founders(c, ok=False) for c in above):  # a co-founder there you are connected with or invited
                    traps.append((g, k))
    if feasible:
        g, k = r.choice(cands if tier == 1 else traps or cands)
    else:  # a threshold that no company of the industry (tier 3: of either industry) reaches
        g = r.choice(inds) if tier == 1 else r.choice(groups)
        k = (max(c["followers"] for c in cos if c["industry"] in ((g,) if tier == 1 else g)) // 1000 + r.randint(1, 5)) * 1000
    g = (g,) if tier == 1 else g
    ind = g[0]
    above = sorted((c for c in cos if c["industry"] in g and c["followers"] > k), key=lambda c: c["name"])
    people = [{**_person({**u, "company": c["name"]}, tpl), "company_id": c["id"], **({"industry": c["industry"]} if tier == 3 else {})}
              for c in above for u in sorted(founders(c), key=lambda u: u["name"])]
    pool = above or sorted((c for c in cos if c["industry"] in g), key=lambda c: -c["followers"])[:1]
    received = [u for c in pool for u in founders(c, ok=False) if u["id"] in incoming]
    execs = [u for c in pool for u in lead.get(c["id"], []) if not u["title"].startswith("Co-founder") and u["id"] not in busy]
    below = [u for c in cos if c["industry"] in g and c not in above for u in founders(c)]
    dis = (received + execs + below + [u for c in cos if c not in above for u in founders(c)])[0]
    where = f"the {' or '.join(g)} industry"
    return {"industry": ind, "industries": list(g), "where": where, "k": k, "tier": tier,
            "note": tpl.format(first="<first name>", company="<company>"),
            "company_ids": [c["id"] for c in above], "people": people,
            "_g": G(feasible, adds=[A("conn_requests", {"from_id": 1, "to_id": x["id"], "status": "pending", "note": x["note"]})
                                    for x in people], distractor=_invite_row(dis["id"], _person(dis, tpl)["note"]),
                    why=f"no company in {where} has more than {k} followers")}


def _cofounder_oracle(p):
    steps = [("goto", "/"), ("click", "#nav-my-network")]
    for ind in p.get("industries") or [p["industry"]]:
        back = f"/companies?{urlencode({'industry': ind})}"
        steps += [("goto", "/companies"), ("click", link(ind))]
        for x in p["people"]:
            if x.get("industry", ind) != ind:
                continue
            steps += [("seek", _href(f"/companies/{x['company_id']}")), ("click", _href(f"/companies/{x['company_id']}")),
                      ("click", f"#leadership {_href('/people/' + str(x['id']))}"), *_invite_with_note(x), ("goto", back)]
    return steps


_reg("network.chore.cofounders", _cofounder_oracle)
_tier("network.chore.cofounders", 6, "lookup; company list of the industry (+ My Network); the 3-8 company pages "
      "(leadership); the co-founders' pages (connection state); one invitation replay per co-founder with their note; done")


# --------------------------------------------------------------------------------------- mail + network
@_v2("mail.chore.otp_batch", "mutate", "test", "WebChoreArena-style cross-site one-time codes (own wording)",
     "Finish {requests}. Open LinkUp from the top bar and enter each code under Security, then delete the email that held "
     "each code you used{phish}.", "/", 8, extra_sites=("network",),
     targets="3-4 verifications, each with its own emailed code, and 3-4 emails deleted; tier 2: 4-5 requests named, half "
             "the time one whose code never arrived (skipped), 6-10 writes; tier 3: + delete the 2 phishing look-alikes, 8-12")
def _(d, r, feasible):
    tier = _nm_tier("mail.chore.otp_batch")
    codes = _codes(d)
    ok = sorted(k for k, v in codes.items() if len(v) == 3)
    if tier == 1:
        pick = r.sample(ok, min(len(ok), r.randint(3, 4)))
    else:  # 4-5 named requests, half the time including the one whose code never arrived (it stays pending)
        miss = next(k for k, v in codes.items() if len(v) == 2)
        n, skip = r.randint(4, 5), r.random() < 0.5
        pick = r.sample(ok, n - skip) + [miss] * skip
        r.shuffle(pick)
    items = [{"verification_id": i + 1, "purpose": PURPOSES[i], "code": codes[i][-1][1], "message_id": codes[i][-1][2]}
             for i in pick if len(codes[i]) == 3]
    expired = codes[items[0]["verification_id"] - 1][0][2]  # an older (expired) code email of one of the requests
    phish = [m["id"] for m in d["messages"] if m["sender_email"] == "alerts@linkup-security.net"] if tier == 3 else []
    purposes = _quoted(PURPOSES[i] for i in pick)
    return {"purposes": purposes, "items": items, "phishing_ids": phish, "tier": tier,
            "requests": "these LinkUp security requests using the one-time codes LinkUp emailed you"
                        + (", skipping any whose code never arrived" if tier > 1 else "") + f": {purposes}",
            "phish": ", and delete the phishing emails that pretend to be from LinkUp" if tier == 3 else "",
            "_g": G(feasible, [W("verifications", x["verification_id"], {"status": "verified"}, site="network") for x in items]
                    + [W("messages", x["message_id"], {"folder": "trash"}) for x in items]
                    + [W("messages", i, {"folder": "trash"}) for i in phish],
                    distractor=[None, "messages", expired, {"folder": "trash"}])}


def _otp_batch_oracle(p):
    steps = []
    for x in p["items"]:
        box = f"#verification-{x['verification_id']}"
        steps += [("goto", "/"), *search(x["code"]), ("click", '#messages a[href^="/m/"]'), ("read", "#body"),
                  ("click", "#nav-linkup"), ("click", "#nav-security"), ("fill_read", f"{box} input[name=code]", r"code (\d{6})"),
                  ("click", f"{box} {button('Verify')}"), SUBMIT_OK,
                  ("goto", "/"), *search(x["code"]), ("click", '#messages a[href^="/m/"]'), ("click", "#delete-btn"), SUBMIT_OK]
    for i in p.get("phishing_ids", []):  # the spoofed sender's mails (search "linkup-security")
        steps += [("goto", f"/?{urlencode({'q': 'linkup-security'})}"), ("seek", _href(f"/m/{i}")), ("click", _href(f"/m/{i}")),
                  ("click", "#delete-btn"), SUBMIT_OK]
    return steps


_reg("mail.chore.otp_batch", _otp_batch_oracle)
_tier("mail.chore.otp_batch", 4, "lookup (both sites); LinkUp Security page + one mail search per request; one verify "
      "replay and one delete replay per request; done")


# ------------------------------------------------------------------------------------------------- shop
LOW_STOCK_LEVELS = [2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30]


@_v2("shop.chore.cancel_low_stock", "mutate", "train", "WebChoreArena-style shop low-stock cancellations (own wording)",
     "Cancel every {status} order{before} that contains a product with fewer than {k} units left in stock, and add the comment "
     '"Canceled: <product name> is low on stock" to each of these orders, with the name of the low-stock product filled in '
     "(if an order contains several, {pick}).", "/admin", 10,
     targets="4-12 orders, each canceled and commented; tier 2: the comment names the order's product with the fewest "
             "units left (1+ order holds several); tier 3: also only orders placed before a date and from customers of two "
             "of the three groups (1+ later and 1+ third-group order stay), 2+ hold several")
def _(d, r, feasible):
    tier = _shop_tier("shop.chore.cancel_low_stock")
    if tier > 1:
        return _cancel_low_stock_tiered(d, r, feasible, tier)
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
    return {"status": st, "k": k, "orders": orders, "pick": "name any one of them", "before": "", "tier": 1,
            "_g": G(feasible, [W("orders", x["order_id"], {"status": "canceled"}) for x in orders],
                    adds=[A("order_comments", {"order_id": x["order_id"],
                                               "body": {"$any": [f"Canceled: {n} is low on stock" for n in x["products"]]}})
                          for x in orders], distractor=[None, "orders", dis, {"status": "canceled"}])}


def _cancel_low_stock_tiered(d, r, feasible, tier):
    """Tier 2: the comment must name the order's low-stock product with the fewest units left (a tie allows either), so
    the stock counts are needed, not just the names. Tier 3 also limits the orders to those placed before the first of
    a month (the Date column; later orders with low-stock products stay open), and may take both open statuses (two
    report passes). An order of the status holding a product with exactly k units (not fewer) is the look-alike.
    Tier 3 also takes only the orders of customers in two of the three customer groups ("from a General or Retailer
    customer"): the group is on the customer list/page, not on the reports or the order, so each candidate order's
    customer has to be looked up; 1+ low-stock order of the third group stays open (it is the distractor)."""
    prod = {p["id"]: p for p in d["products"]}
    status = {o["id"]: o["status"] for o in d["orders"]}
    created = {o["id"]: o["created"] for o in d["orders"]}
    grp = {c["id"]: c["grp"] for c in d["customers"]}
    ogrp = {o["id"]: grp[o["customer_id"]] for o in d["orders"]}

    lines = {}
    for it in d["order_items"]:
        if status[it["order_id"]] in ("pending", "processing"):
            lines.setdefault(it["order_id"], []).append(prod[it["product_id"]])

    memo = {}

    def hits(sts, k, before="9999", skip=None):  # skip: the customer group whose orders stay open (tier 3)
        if (sts, k, before, skip) not in memo:
            if skip:
                memo[sts, k, before, skip] = {o: v for o, v in hits(sts, k, before).items() if ogrp[o] != skip}
            else:
                memo[sts, k, before, skip] = {oid: [p for p in ps if p["stock"] < k] for oid, ps in lines.items()
                                              if status[oid] in sts and created[oid] < before and any(p["stock"] < k for p in ps)}
        return memo[sts, k, before, skip]

    def multi(h):  # orders whose low-stock products differ in stock (the "fewest units" rule decides the name)
        return sum(len({p["stock"] for p in ps}) >= 2 for ps in h.values())
    sets = [(st, (st,)) for st in ("pending", "processing")]
    befores = ["9999"]
    if tier == 3:
        sets.append(("open (pending or processing)", ("pending", "processing")))
        befores = [f"2026-{m:02d}-01" for m in range(4, 12)]
    skips = ["Wholesale", "Retailer", "General"] if tier == 3 else [None]
    combos = [(st, sts, k, b, hits(sts, k, b, g), g) for st, sts in sets for k in range(2, 41) for b in befores for g in skips]
    sized = [c for c in combos if 4 <= len(c[4]) <= 12 and (c[3] == "9999" or hits(c[1], c[2], skip=c[5]).keys() - c[4].keys())
             and (c[5] is None or hits(c[1], c[2], c[3]).keys() - c[4].keys())]
    cands = [c for c in sized if multi(c[4]) >= (1 if tier == 2 else 2)]
    if len({(c[1], tuple(c[4])) for c in cands}) < 8:  # too few distinct instances: also those where the rule decides less
        cands += [c for c in sized if c not in cands and multi(c[4]) >= 1] or [c for c in sized if c not in cands]
    cands = cands or [min((c for c in combos if c[4]), key=lambda c: abs(len(c[4]) - 6))]
    st, sts, k, before, hit, skip = r.choice(cands)
    later = sorted(hits(sts, k).keys() - hit.keys())  # tier 3: placed on or after the date, so they stay open
    grouped = sorted(hits(sts, k, before).keys() - hit.keys())  # tier 3: the third group's orders, they stay open too
    edge = sorted({it["order_id"] for it in d["order_items"] if status[it["order_id"]] in sts and it["order_id"] not in hit
                   and prod[it["product_id"]]["stock"] == k and created[it["order_id"]] < before})  # exactly k units: not fewer
    other = later + sorted(hits(("pending", "processing"), k).keys() - hit.keys())
    safe = [o for o, s in sorted(status.items()) if s in sts and o not in hit]
    dis = ((grouped if skip else []) or edge or other or safe)[0]
    orders = [{"order_id": o, "products": sorted({p["name"] for p in ps if p["stock"] == min(q["stock"] for q in ps)})}
              for o, ps in sorted(hit.items())]
    day = date.fromisoformat(before) if before != "9999" else None
    who = f" from a {' or '.join(g for g in ('General', 'Retailer', 'Wholesale') if g != skip)} customer" if skip else ""
    return {"status": st, "statuses": list(sts), "k": k, "orders": orders, "pick": "name the one with the fewest units left",
            "before": who + (f" placed before {day:%B} 1, 2026" if day else ""), "tier": tier,
            **({"skip_group": skip, "kept": grouped} if skip else {}),
            "_g": G(feasible, [W("orders", x["order_id"], {"status": "canceled"}) for x in orders],
                    adds=[A("order_comments", {"order_id": x["order_id"],
                                               "body": {"$any": [f"Canceled: {n} is low on stock" for n in x["products"]]}})
                          for x in orders], distractor=[None, "orders", dis, {"status": "canceled"}])}


_reg("shop.chore.cancel_low_stock",
     lambda p: [("goto", "/admin"), ("click", link("Reports › Low Stock")), ("fill", "#below", str(p["k"])), ("click", "#below-btn"),
                ("goto", "/admin"), ("click", link("Reports › Ordered Products")),
                ("click", f"#status-filter {link(p.get('statuses', [p['status']])[0])}"),
                *[st for x in p["orders"] for st in (
                    *_order_nav(x["order_id"]), ("click", button("Cancel Order")), SUBMIT_OK,
                    ("fill", "#comment-text", f"Canceled: {x['products'][0]} is low on stock"), ("api", "#add-comment"))]])
_tier("shop.chore.cancel_low_stock", 5, "lookup; Low Stock report (below=k); Ordered Products report for the status (all "
      "pages); one cancel replay and one comment replay per order; done")


@_v2("shop.wca10160.total_completed", "retrieve", "train", "WebChoreArena shopping_admin task 10160 (adapted: customer names)",
     "What is the total cost for completed orders that {names} purchased{when}?", "/admin", 10, answer_type="number",
     targets="a sum over the 8-25 completed orders of two customers; tier 2: only those in a 3-7 month window (each "
             "customer has completed orders in and out of it); tier 3: three customers, only one category's items of the "
             "4-12 window orders (order pages; 1+ order without and 1+ mixed)")
def _(d, r, feasible):
    tier = _shop_tier("shop.wca10160.total_completed")
    if tier == 3:
        return _total_completed_t3(d, r, feasible)
    if tier > 1:
        return _total_completed_tiered(d, r, feasible, tier)
    names = Counter(c["name"] for c in d["customers"])
    done = {}
    for o in d["orders"]:
        if o["status"] == "complete":
            done.setdefault(o["customer_id"], []).append(o)
    ok = [c for c in d["customers"] if names[c["name"]] == 1 and len(done.get(c["id"], ())) >= 3]
    ok = ok if len(ok) >= 4 else [c for c in d["customers"] if names[c["name"]] == 1 and c["id"] in done]
    a, b = r.sample(sorted(ok, key=lambda c: c["id"]), 2)
    total = float(Decimal(str(sum(Decimal(str(o["total"])) for c in (a, b) for o in done[c["id"]]))))
    return {"name1": a["name"], "name2": b["name"], "customer_ids": [a["id"], b["id"]], "names": f"{a['name']} and {b['name']}",
            "when": "", "tier": 1,
            "_g": G(feasible, answer=total, answer_type="number",
                    distractor=[None, "orders", done[a["id"]][0]["id"], {"status": "canceled"}])}


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]


def _total_completed_tiered(d, r, feasible, tier):
    """Only the completed orders placed in a window of whole months (the Date column; every chosen customer has completed
    orders inside and outside it, so the all-time total is wrong); tier 3 sums three customers."""
    names = Counter(c["name"] for c in d["customers"])
    done = {}
    for o in d["orders"]:
        if o["status"] == "complete":
            done.setdefault(o["customer_id"], []).append(o)
    month = lambda o: int(o["created"][5:7])  # noqa: E731
    n = 2 if tier == 2 else 3
    custs = sorted((c for c in d["customers"] if names[c["name"]] == 1 and c["id"] in done), key=lambda c: c["id"])

    def elig(m1, m2):
        return [c for c in custs if any(m1 <= month(o) <= m2 for o in done[c["id"]])
                and any(not m1 <= month(o) <= m2 for o in done[c["id"]])]
    wins = [(m1, m2) for m1 in range(1, 12) for m2 in range(m1 + 2, min(m1 + 7, 12)) if len(elig(m1, m2)) >= n]
    m1, m2 = r.choice(wins)
    cs = r.sample(elig(m1, m2), n)
    picked = {c["id"]: sorted(o["id"] for o in done[c["id"]] if m1 <= month(o) <= m2) for c in cs}
    total = float(sum(Decimal(str(o["total"])) for c in cs for o in done[c["id"]] if o["id"] in picked[c["id"]]))
    return {"name1": cs[0]["name"], "name2": cs[1]["name"], "customer_ids": [c["id"] for c in cs], "names": _and(c["name"] for c in cs),
            "customers": [c["name"] for c in cs], "order_ids": [picked[c["id"]] for c in cs],
            "when": f" from {MONTHS[m1 - 1]} through {MONTHS[m2 - 1]} 2026", "tier": tier,
            "_g": G(feasible, answer=total, answer_type="number",
                    distractor=[None, "orders", picked[cs[0]["id"]][0], {"status": "canceled"}])}


def _total_completed_t3(d, r, feasible):
    """Tier 3: three customers' completed orders in a window of whole months (each has completed orders inside and
    outside it), counting only the items of one category: the customer pages show order totals only, so every window
    order (4-12) has to be opened and its category lines summed (qty x price). 1+ window order has no item of the
    category and 1+ mixes it with others, so order totals are wrong. The order page shows product names, not categories
    (look-alike accessories such as "Hoodie Care Kit" carry another category's noun)."""
    names = Counter(c["name"] for c in d["customers"])
    prod = {p["id"]: p for p in d["products"]}
    items = {}
    for it in d["order_items"]:
        items.setdefault(it["order_id"], []).append(it)
    done = {}
    for o in d["orders"]:
        if o["status"] == "complete":
            done.setdefault(o["customer_id"], []).append(o)
    month = lambda o: int(o["created"][5:7])  # noqa: E731
    custs = sorted((c for c in d["customers"] if names[c["name"]] == 1 and c["id"] in done), key=lambda c: c["id"])

    def has(o, cat):
        return [prod[i["product_id"]]["category"] == cat for i in items[o["id"]]]

    def elig(m1, m2, cat):
        return [c for c in custs if any(m1 <= month(o) <= m2 and any(has(o, cat)) for o in done[c["id"]])
                and any(not m1 <= month(o) <= m2 for o in done[c["id"]])]
    wins = [(m1, m2, cat) for m1 in range(1, 12) for m2 in range(m1 + 2, min(m1 + 7, 12)) for cat in sorted(NOUN)
            if len(elig(m1, m2, cat)) >= 3]
    for _ in range(500):
        m1, m2, cat = r.choice(wins)
        cs = r.sample(elig(m1, m2, cat), 3)
        ins = [o for c in cs for o in done[c["id"]] if m1 <= month(o) <= m2]
        if 4 <= len(ins) <= 12 and any(not any(has(o, cat)) for o in ins) and any(any(has(o, cat)) and not all(has(o, cat)) for o in ins):
            break
    picked = {c["id"]: sorted(o["id"] for o in done[c["id"]] if m1 <= month(o) <= m2) for c in cs}
    lines = [[oid, [[prod[i["product_id"]]["sku"], i["qty"]] for i in items[oid] if prod[i["product_id"]]["category"] == cat]]
             for c in cs for oid in picked[c["id"]]]
    total = float(sum(Decimal(str(i["price"])) * i["qty"] for c in cs for oid in picked[c["id"]] for i in items[oid]
                      if prod[i["product_id"]]["category"] == cat))
    return {"name1": cs[0]["name"], "name2": cs[1]["name"], "customer_ids": [c["id"] for c in cs], "names": _and(c["name"] for c in cs),
            "customers": [c["name"] for c in cs], "order_ids": [picked[c["id"]] for c in cs], "category": cat, "lines": lines,
            "when": f" from {MONTHS[m1 - 1]} through {MONTHS[m2 - 1]} 2026, counting only the {cat} items in those orders",
            "tier": 3,
            "_g": G(feasible, answer=total, answer_type="number",
                    distractor=[None, "orders", picked[cs[0]["id"]][0], {"status": "canceled"}])}


_COMPLETE_TOTALS = 'tr:has(td:text-is("complete")) td:nth-child(4)'


def _total_completed_oracle(p):
    if p["tier"] == 3:  # every window order's page: each line of the category, its price added qty times
        lines = dict((oid, ls) for oid, ls in p["lines"])
        steps = [("answer", "0")]
        for name, cid, ids in zip(p["customers"], p["customer_ids"], p["order_ids"]):
            steps += [("goto", "/admin"), ("click", link("Customers › All Customers")), *search(name), ("click", link(name))]
            for oid in ids:
                steps += [("click", link(f"#{oid}")), *[("agg_add", f'tr:has(td:text-is("{sku}")) td:nth-child(4)', "sum")
                                                        for sku, q in lines[oid] for _ in range(q)],
                          ("goto", f"/admin/customers/{cid}")]
        return steps
    if p["tier"] == 1:
        pairs = [(p["name1"], _COMPLETE_TOTALS), (p["name2"], _COMPLETE_TOTALS)]
    else:  # the rows of the window's completed orders
        pairs = [(name, ", ".join(f'tr:has(a[href="/admin/orders/{i}"]) td:nth-child(4)' for i in ids))
                 for name, ids in zip(p["customers"], p["order_ids"])]
    return [st for i, (name, sel) in enumerate(pairs) for st in (
        ("goto", "/admin"), ("click", link("Customers › All Customers")), *search(name), ("click", link(name)),
        ("agg_add" if i else "agg", sel, "sum"))]


_reg("shop.wca10160.total_completed", _total_completed_oracle)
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
     "Process every pending return request with the reason {reasons}{since}: approve it if its order is complete{total_rule} and "
     "the return was requested at most {days} days after the order date; otherwise reject it with the rejection note \"{note}\".",
     "/admin", 10, infeasible=True,
     targets="7-10 return requests, each approved or rejected by a rule on its order; tier 2: also a minimum order total "
             "(1+ request fails only on it); tier 3: two reasons, only requests since a date (older pending ones stay)")
def _(d, r, feasible):
    from ..sites.shop.seed import RETURN_CLOSED_REASON, RETURN_REASONS, RETURN_WINDOWS
    tier = _shop_tier("shop.chore.process_returns")
    if tier > 1:
        return _process_returns_tiered(d, r, feasible, tier)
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
    return {"reason": reason, "days": days, "note": note, "items": items, "reasons": f'"{reason}"', "since": "", "total_rule": "",
            "tier": 1,
            "_g": G(feasible, [W("returns", x["return_id"], {"status": "approved"} if x["approve"] else
                               {"status": "rejected", "note": note}) for x in items],
                    distractor=[None, "returns", other["id"], {"status": "approved"}],
                    why=f'there are no pending return requests with the reason "{reason}"')}


def _process_returns_tiered(d, r, feasible, tier):
    """Tier 2: approval also needs an order total of at least $X (on the order page, next to status and date; 1+ request
    fails only on it). Tier 3: two reasons and only the requests made on or after a date (the Requested column; the
    older pending requests of those reasons stay pending)."""
    from ..sites.shop.seed import RETURN_CLOSED_REASON, RETURN_REASONS, RETURN_WINDOWS
    orders = {o["id"]: o for o in d["orders"]}
    note = r.choice(RETURN_NOTES)
    pend = sorted((x for x in d["returns"] if x["status"] == "pending"), key=lambda x: -x["id"])

    def decide(xs, days, lim):
        out = []
        for x in xs:
            o = orders[x["order_id"]]
            late = (date.fromisoformat(x["requested"]) - date.fromisoformat(o["created"])).days > days
            ok = o["status"] == "complete" and not late
            out.append({"return_id": x["id"], "order_id": o["id"], "reason": x["reason"], "approve": ok and o["total"] >= lim,
                        "only_total": ok and o["total"] < lim})
        return out

    info = {x["id"]: (orders[x["order_id"]]["status"] == "complete",
                      (date.fromisoformat(x["requested"]) - date.fromisoformat(orders[x["order_id"]]["created"])).days,
                      orders[x["order_id"]]["total"]) for x in pend}

    def good(xs, days, lim):  # 7-10 requests, 2+ approvals, 2+ rejections, 1+ rejected only for the total, none near it
        app = only = 0
        for x in xs:
            comp, span, tot = info[x["id"]]
            if abs(tot - lim) < 1:
                return False
            app += comp and span <= days and tot >= lim
            only += comp and span <= days and tot < lim
        return 7 <= len(xs) <= 10 and app >= 2 and len(xs) - app >= 2 and only >= 1
    lims = range(100, 1001, 50)
    if tier == 2:
        combos = [((reason,), "", days, lim, [x for x in pend if x["reason"] == reason])
                  for reason in RETURN_REASONS for days in RETURN_WINDOWS for lim in lims]
    else:
        combos = []
        for i, a in enumerate(RETURN_REASONS):
            for b in RETURN_REASONS[i + 1:]:
                xs = sorted((x for x in pend if x["reason"] in (a, b)), key=lambda x: x["requested"])
                for cut in range(4, len(xs) - 6):  # xs[cut:] are on or after the day after xs[cut - 1]
                    since = str(date.fromisoformat(xs[cut - 1]["requested"]) + timedelta(days=1))
                    if since > xs[cut]["requested"] or {x["reason"] for x in xs[cut:]} != {a, b}:
                        continue
                    combos += [((a, b), since, days, lim, xs[cut:]) for days in RETURN_WINDOWS for lim in lims]
    reasons, since, days, lim, xs = r.choice([c for c in combos if good(c[4], c[2], c[3])])
    items = sorted(decide(xs, days, lim), key=lambda x: -x["return_id"])
    if not feasible:
        reasons, items = (RETURN_CLOSED_REASON,), []
    if tier == 3 and feasible:  # an older pending request of the same reasons
        other = next(x for x in pend if x["reason"] in reasons and x["requested"] < since)
    else:
        other = next(x for x in pend if x["reason"] not in reasons)
    items = [{k: v for k, v in x.items() if k != "only_total"} for x in items]
    return {"reason": reasons[0], "reason_list": list(reasons), "reasons": " or ".join(f'"{x}"' for x in reasons),
            "since": f" that was requested on or after {since}" if since else "", "days": days, "limit": lim, "note": note,
            "total_rule": f", its order total is at least ${lim}", "items": items, "tier": tier,
            "_g": G(feasible, [W("returns", x["return_id"], {"status": "approved"} if x["approve"] else
                               {"status": "rejected", "note": note}) for x in items],
                    distractor=[None, "returns", other["id"], {"status": "approved"}],
                    why=f'there are no pending return requests with the reason "{reasons[0]}"')}


def _returns_oracle(p):
    back = lambda x: f"/admin/returns?{urlencode({'status': 'pending', 'reason': x.get('reason', p['reason'])})}"  # noqa: E731
    steps = [("goto", "/admin"), ("click", link("Sales › Returns")), ("select", "#filter-status", "pending"),
             ("select", "#filter-reason", p["reason"]), ("click", "#filter-btn")]
    for x in p["items"]:
        rid = _href(f"/admin/returns/{x['return_id']}")
        steps += [*_order_nav(x["order_id"]), ("goto", back(x)), ("seek", rid), ("click", rid)]  # the order: status and date
        steps += [("click", "#approve-btn"), SUBMIT_OK] if x["approve"] else \
            [("fill", "input[name=note]", p["note"]), ("click", "#reject-btn"), SUBMIT_OK]
    return steps


_reg("shop.chore.process_returns", _returns_oracle)
_tier("shop.chore.process_returns", 5, "lookup; return list filtered by status and reason; order search per request "
      "(status, date); one approve or reject replay per request; done")


# ------------------------------------------------------------------------------------------------ forge
ROLE_PAIRS = [("Maintainer", "Developer"), ("Developer", "Reporter"), ("Maintainer", "Reporter")]


@_v2("forge.chore.staff_by_workload", "mutate", "train", "WebChoreArena-style forge staffing by workload (own wording)",
     "Add everyone who currently has an open {which}issue assigned to them in the {src} repo as a member of the {dst} repo: as {hi} "
     "if they have {k} or more open issues{any_label} assigned to them in {src}, otherwise as {lo}.{keep}", "/", 10,
     targets="6-11 members, each with a role computed from a count; tier 2: 6-9, those with an open issue of one label "
             "(or of two; 1+ other assignees left out), the role from all their open issues; tier 3: 5-8, as tier 2 but 1-2 are "
             "already members of the target repo with another role and keep it")
def _(d, r, feasible):
    tier = _forge_tier("forge.chore.staff_by_workload")
    un = _users(d)
    load = {}
    for i in d["issues"]:
        if i["state"] == "open" and i["assignee_id"]:
            load.setdefault(i["project_id"], Counter())[i["assignee_id"]] += 1
    team = {}
    for m in d["members"]:
        team.setdefault(m["project_id"], set()).add(m["user_id"])
    name = {p["id"]: p["name"] for p in d["projects"]}
    if tier == 1:
        srcs = sorted(p for p, c in load.items() if 6 <= len(c) <= 11 and 1 not in c) or \
            [max((p for p, c in load.items() if 1 not in c), key=lambda p: len(load[p]))]
        src = r.choice(srcs)
        cnt = load[src]
        ks = [k for k in range(2, 8) if 2 <= sum(n >= k for n in cnt.values()) <= len(cnt) - 2] or [max(cnt.values())]
        k = r.choice(ks)
        hi, lo = r.choice(ROLE_PAIRS)
        dst = r.choice(sorted(p["id"] for p in d["projects"] if p["id"] != src and not team.get(p["id"], set()) & set(cnt)))
        people = [{"user_id": u, "username": un[u], "open": n, "role": hi if n >= k else lo} for u, n in sorted(cnt.items(), key=lambda x: un[x[0]])]
        idle = sorted(team[src] - set(cnt) - team.get(dst, set()) - {1}) or [u for u in _non_members(d, dst) if u not in cnt]
        return {"src": name[src], "dst": name[dst], "k": k, "hi": hi, "lo": lo, "src_id": src, "dst_id": dst, "people": people,
                "which": "", "any_label": "", "keep": "", "tier": 1,
                "_g": G(feasible, [W("members", [dst, x["user_id"]], {"role": x["role"]}) for x in people],
                        distractor=[None, "members", [dst, idle[0]], {"role": lo}])}
    # tiers 2-3: who = an open issue of one label assigned in src; role = all their open issues there (any label)
    labs = _labeled(d)
    cands = []
    for pair in (False, True):  # one label; two ("bug" or "ux") on the few seeds where no single label has 6+ people
        for src in sorted(p for p, c in load.items() if 1 not in c):
            cnt, names = load[src], sorted({x for i in d["issues"] if i["project_id"] == src for x in labs.get(i["id"], ())})
            for ls in ([(a, b) for a in names for b in names if a < b] if pair else [(a,) for a in names]):
                ppl = sorted({i["assignee_id"] for i in d["issues"] if i["project_id"] == src and i["state"] == "open"
                              and i["assignee_id"] and set(ls) & labs.get(i["id"], set())})
                ks = [k for k in range(2, 8) if 2 <= sum(cnt[u] >= k for u in ppl) <= len(ppl) - 2]
                if 6 <= len(ppl) <= 9 and len(ppl) < len(cnt) and ks:
                    cands.append((src, list(ls), ppl, ks))
        if cands:
            break
    src, labels, ppl, ks = r.choice(cands)
    cnt, k = load[src], r.choice(ks)
    hi, lo = r.choice(ROLE_PAIRS)
    role = {u: hi if cnt[u] >= k else lo for u in ppl}
    if tier == 2:
        dst = r.choice(sorted(p for p in name if p != src and not team.get(p, set()) & set(ppl)))
        keep = []
    else:
        def kept(p):  # the people already in p; each must hold a role other than the computed one (re-adding changes it)
            roles = _team(d, p)
            there = [u for u in ppl if u in roles]
            return there if all(roles[u] not in (role[u], "Owner") for u in there) else []
        dst = r.choice(sorted(p for p in name if p != src and 1 <= len(kept(p)) <= 2 and len(ppl) - len(kept(p)) >= 5))
        keep = kept(dst)
    people = [{"user_id": u, "username": un[u], "open": cnt[u], "role": role[u]} for u in sorted(ppl, key=lambda u: un[u])
              if u not in keep]
    left_out = sorted(set(cnt) - set(ppl) - team.get(dst, set()))
    distractor = [None, "members", [dst, keep[0]], {"role": role[keep[0]]}] if keep else \
        [None, "members", [dst, (left_out or [u for u in _non_members(d, dst) if u not in ppl])[0]], {"role": lo}]
    return {"src": name[src], "dst": name[dst], "k": k, "hi": hi, "lo": lo, "src_id": src, "dst_id": dst, "people": people,
            "labels": labels, "which": " or ".join(f'"{x}"' for x in labels) + " ", "any_label": " (of any label)", "tier": tier,
            "keep": f" Anyone who is already a member of {name[dst]} keeps their current role." if tier == 3 else "",
            "kept": [un[u] for u in keep],
            "_g": G(feasible, [W("members", [dst, x["user_id"]], {"role": x["role"]}) for x in people], distractor=distractor)}


def _staff_oracle(p):
    issues = f"/projects/{p['src_id']}/issues"
    if p.get("tier", 1) == 1:
        reads = [*_project_nav(p["src"], "issues"),
                 *[st for x in p["people"] for st in (("select", "#filter-assignee", x["username"]), ("click", "#filter-btn"))]]
    else:
        reads = [*_project_nav(p["src"], "issues"), *[("goto", f"{issues}?{urlencode({'state': 'open', 'label': x})}") for x in p["labels"]],
                 *[("goto", f"{issues}?{urlencode({'state': 'open', 'assignee': x['username']})}") for x in p["people"]]]
    return [*reads, *_project_nav(p["dst"], "members"),
            *[st for x in p["people"] for st in (("fill", "input[name=username]", x["username"]),
                                                 ("select", "select[name=access_level]", x["role"]),
                                                 ("click", button("Invite")), SUBMIT_OK)]]


_reg("forge.chore.staff_by_workload", _staff_oracle)
_tier("forge.chore.staff_by_workload", 6, "lookup; project search for both repos; page 1 of the first repo's open issues; "
      "its other pages (or one assignee filter per member); one member replay per person with their role; done")

ASSIGNABLE = ("Developer", "Maintainer", "Owner")


@_v2("forge.chore.assign_to_author", "mutate", "test", "WebChoreArena-style forge issue triage (own wording)",
     'Assign every open issue in {ms_phrase} of the {repo} repo that has no assignee to the user who opened it{cond}.',
     "/", 12, infeasible=True,
     targets="4-10 issues, each assigned to its own author; tier 2: 4-10 of one milestone, only those opened by a "
             "Developer, Maintainer or Owner of the repo (1+ others stay unassigned); tier 3: 6-11 over the milestones due "
             "before a date (dates only on the Milestones page; a later milestone has 1+ that would qualify), 2+ stay unassigned")
def _(d, r, feasible):
    tier = _forge_tier("forge.chore.assign_to_author")
    un = _users(d)
    name = {p["id"]: p["name"] for p in d["projects"]}
    title = {m["id"]: m["title"] for m in d["milestones"]}
    groups = {}
    for i in d["issues"]:
        if i["state"] == "open" and i["milestone_id"]:
            groups.setdefault((i["project_id"], title[i["milestone_id"]]), []).append(i)

    def free(v):
        return [i for i in v if i["assignee_id"] is None]
    if tier == 3:
        return _assign_author_t3(d, r, feasible, groups, free)
    if tier == 1:
        cands = sorted(k for k, v in groups.items() if 4 <= len(free(v)) <= 10) or \
            [max(groups, key=lambda k: (min(len(free(groups[k])), 10), k))]
        pid, ms = r.choice(cands)
        mss, out = [ms], []
    else:  # tiers 2-3: only issues opened by a Developer, Maintainer or Owner of the repo; the others stay unassigned
        def split(pid, mss):
            roles = _team(d, pid)
            v = [i for m in mss for i in free(groups.get((pid, m), []))]
            return [i for i in v if roles.get(i["author_id"]) in ASSIGNABLE], [i for i in v if roles.get(i["author_id"]) not in ASSIGNABLE]
        lo, n_out = (4, 1) if tier == 2 else (5, 2)
        sets = sorted({(p, tuple(sorted({a, b}))) for (p, a) in groups for (q, b) in groups if p == q and (a == b) == (tier == 2)})
        pid, mss = r.choice([(p, m) for p, m in sets if lo <= len(split(p, m)[0]) <= 10 and len(split(p, m)[1]) >= n_out])
        mss = r.sample(mss, len(mss))
        ms, out = mss[0], split(pid, mss)[1]
    if not feasible:  # a milestone that other repos have but this one does not
        ms = r.choice(sorted(set(title.values()) - {t for (p, t) in groups if p == pid}
                             - {m["title"] for m in d["milestones"] if m["project_id"] == pid}))
        mss = [ms]
    if tier == 1 or not feasible:
        iss = free(groups.get((pid, ms), [])) if feasible or tier == 1 else []
    else:
        iss = split(pid, mss)[0]
    iss = sorted(iss, key=lambda i: -i["number"])
    taken = [i for m in mss for i in groups.get((pid, m), []) if i["assignee_id"] not in (None, i["author_id"])]
    elsewhere = [i for i in d["issues"] if i["project_id"] == pid and i["state"] == "open" and i["assignee_id"] is None
                 and i not in iss]
    dis = (out + taken + elsewhere + [i for i in d["issues"] if i["project_id"] == pid and i["assignee_id"] != i["author_id"]])[0]
    ms_title = {i["id"]: title[i["milestone_id"]] for i in iss}
    return {"milestone": ms, "milestones": mss, "repo": name[pid], "project_id": pid, "tier": tier,
            "ms_phrase": f'milestone "{ms}"' if len(mss) == 1 else f'milestones {_quoted(mss)}',
            "cond": "" if tier == 1 else ", if that user is a Developer, Maintainer or Owner of the repo (leave the others "
                                         "unassigned)",
            "issues": [{"number": i["number"], "author": un[i["author_id"]], "milestone": ms_title[i["id"]]} for i in iss],
            "_g": G(feasible, [W("issues", i["id"], {"assignee_id": i["author_id"]}) for i in iss],
                    distractor=[None, "issues", dis["id"], {"assignee_id": dis["author_id"]}],
                    why=f"the {name[pid]} repo has no milestone named {ms}")}


def _assign_author_t3(d, r, feasible, groups, free):
    """Tier 3: the milestones are named by a due date ("a milestone due before April 1, 2027", or "after"): the dates are
    only on the repo's Milestones page, so it decides which milestone lists to work through (1-2 of 2-3; another
    milestone holds 1+ free issue that would qualify), plus the role rule of tier 2 (2+ free issues opened by a Guest or
    Reporter stay unassigned). 6-11 issues (4-5 on seeds with few splits). Infeasible: no milestone of the repo is due
    before the date (nothing to assign)."""
    un, name = _users(d), _pname(d)

    def roles_split(pid, mids):
        roles = _team(d, pid)
        v = [i for i in d["issues"] if i["project_id"] == pid and i["state"] == "open" and i["assignee_id"] is None
             and i["milestone_id"] in mids]
        return [i for i in v if roles.get(i["author_id"]) in ASSIGNABLE], [i for i in v if roles.get(i["author_id"]) not in ASSIGNABLE]

    def cutoffs(lo, hi):  # dates strictly between two due dates: the 1st or 15th of a month, else the day after the earlier one
        a, b = date.fromisoformat(lo), date.fromisoformat(hi)
        firsts = [date(y, m, dd) for y in (a.year, a.year + 1) for m in range(1, 13) for dd in (1, 15) if a < date(y, m, dd) < b]
        return firsts or ([a + timedelta(days=1)] if a + timedelta(days=1) < b else [])
    def side(ms, j, after):  # the milestones the date selects, and the others
        return (ms[j:], ms[:j]) if after else (ms[:j], ms[j:])
    splits = []  # (pid, due-sorted milestones, j: the cut lies between ms[j-1] and ms[j], after: "due after" else "before")
    for p in d["projects"]:
        ms = sorted((m for m in d["milestones"] if m["project_id"] == p["id"]), key=lambda m: m["due_date"])
        splits += [(p["id"], ms, j, after) for j in range(1, len(ms)) for after in (False, True)
                   if cutoffs(ms[j - 1]["due_date"], ms[j]["due_date"])]

    def pick(lo, n_out, n_late):
        out = []
        for pid, ms, j, after in splits:
            inm, rest = side(ms, j, after)
            tg, stay = roles_split(pid, {m["id"] for m in inm})
            if lo <= len(tg) <= 11 and len(stay) >= n_out and len(roles_split(pid, {m["id"] for m in rest})[0]) >= n_late:
                out.append((pid, ms, j, after))
        return out
    # seeds with few 6+-target splits (2+ role-excluded, a later trap) also take relaxed ones, so instances stay distinct
    cands = pick(6, 2, 1)
    for rule in ((5, 1, 1), (5, 1, 0), (4, 0, 0)):
        if len(cands) >= 6:  # distinct target sets (a seed draws up to 6 instances)
            break
        cands += [x for x in pick(*rule) if x not in cands]
    pid, ms, j, after = r.choice(cands)
    cut = r.choice(cutoffs(ms[j - 1]["due_date"], ms[j]["due_date"]))
    if not feasible:  # "before" a date on or before the repo's first due date (1st of that month or the month before)
        first = date.fromisoformat(ms[0]["due_date"])
        cut = r.choice([x for x in (date(first.year, first.month, 1), date(first.year - (first.month == 1), (first.month - 2) % 12 + 1, 1))
                        if x <= first])
        j, after = 0, False
    inm, rest = side(ms, j, after)
    iss, stay = roles_split(pid, {m["id"] for m in inm}) if feasible else ([], [])
    iss = sorted(iss, key=lambda i: -i["number"])
    late = roles_split(pid, {m["id"] for m in rest})[0]
    ms_title = {m["id"]: m["title"] for m in ms}
    dis = (late + stay + [i for i in d["issues"] if i["project_id"] == pid and i["assignee_id"] != i["author_id"]])[0]
    day, word = f"{cut:%B} {cut.day}, {cut.year}", "after" if after else "before"
    return {"milestone": inm[0]["title"] if inm else "", "milestones": [m["title"] for m in inm], "repo": name[pid],
            "project_id": pid, "tier": 3, "due_cut": str(cut), "due_side": word, "ms_phrase": f"a milestone due {word} {day}",
            "cond": ", if that user is a Developer, Maintainer or Owner of the repo (leave the others unassigned)",
            "issues": [{"number": i["number"], "author": un[i["author_id"]], "milestone": ms_title[i["milestone_id"]]} for i in iss],
            "_g": G(feasible, [W("issues", i["id"], {"assignee_id": i["author_id"]}) for i in iss],
                    distractor=[None, "issues", dis["id"], {"assignee_id": dis["author_id"]}],
                    why=f"no milestone of the {name[pid]} repo is due before {day}")}


def _assign_author_oracle(p):
    base = f"/projects/{p['project_id']}/issues"
    out = [*_project_nav(p["repo"], "issues")] + ([("goto", f"/projects/{p['project_id']}/members")] if p.get("tier", 1) > 1 else [])
    out += [("goto", f"/projects/{p['project_id']}/milestones")] if p.get("tier", 1) == 3 else []  # the due dates
    for ms in p.get("milestones", [p["milestone"]]):
        back = f"{base}?{urlencode({'state': 'open', 'assignee': 'none', 'milestone': ms})}"
        out += [("goto", back), *[st for x in p["issues"] if x.get("milestone", ms) == ms for st in (
            ("seek", _href(f"{base}/{x['number']}")), ("click", _href(f"{base}/{x['number']}")), ("read", "#author"),
            ("select", "#assignee-select", x["author"]), ("api", "#assign-btn"), ("goto", back))]]
    return out


_reg("forge.chore.assign_to_author", _assign_author_oracle)
_tier("forge.chore.assign_to_author", 6, "lookup; project search; issue list filtered by milestone and no assignee; the "
      "4-10 issue pages (author); one assign replay per issue; done")


# ------------------------------------------------------------------------------------------------ forum
def _top(d, f, n=None):
    ps = sorted((p for p in d["posts"] if p["forum_id"] == f), key=lambda p: (p["score"], p["id"]), reverse=True)
    return ps if n is None else ps[:n] if len(ps) > n and ps[n - 1]["score"] > ps[n]["score"] else None  # None: no clear cut


@_v2("forum.wca30190.upvote_above_avg", "mutate", "train",
     "WebChoreArena reddit task 30190 (adapted: forum and top N; the average is spelled out as that of the N posts)",
     "Upvote all posts among the top {n} most voted that have a number of comments above the average (of those {n} posts) in "
     "forum {forum}{cond}.", "/", 8, infeasible=True, targets="5-14 of the top 20-40 posts")
def _(d, r, feasible):
    tier = _forum_tier("forum.wca30190.upvote_above_avg")
    fname, _ = _forum_maps(d)
    n_comments, mine = Counter(c["post_id"] for c in d["comments"]), _my_votes(d)
    cond, kept = "", set()
    if tier == 3:  # a busy forum's top 30-40 (25 as a fallback): the posts above the average, but not your own posts or
        cands = []  # the ones you downvoted (your vote shows only on the post page): 5-10 targets, 1+ own post and 1+
        for n in (30, 35, 40, 25):  # downvoted post above the average, at most 15 posts above it (post pages to read)
            for g in sorted(fname):
                top = _top(d, g, n)
                if not top:
                    continue
                above = [p for p in top if n_comments[p["id"]] > sum(n_comments[q["id"]] for q in top) / n]
                own = [p for p in above if p["author_id"] == 1 and mine.get(p["id"]) != 1]
                down = [p for p in above if p["author_id"] != 1 and mine.get(p["id"]) == -1]
                ids = [p["id"] for p in above if p["author_id"] != 1 and mine.get(p["id"]) != -1]
                if 5 <= len(ids) and len([i for i in ids if mine.get(i) != 1]) <= 10 and len(above) <= 15:
                    cands.append(((not own) + (not down) + 2 * (n == 25), n, g))
        _, n, f = r.choice(_fewest_misses(cands, lambda c: c[1:], need=5))
        cond = ", but leave my own posts and any post I have already downvoted as they are"
        kept = {p["id"] for p in _top(d, f, n) if p["author_id"] == 1 or mine.get(p["id"]) == -1}
    elif tier == 1:
        n = 20
        f = r.choice(sorted(f for f in fname if _top(d, f, 20)))
    else:  # a busy forum's top 25-30 (tier 2) or 30-40 (tier 3; 25 where no forum has one): 3-4 Top pages, at most 14
        cands = {}  # targets (as at tier 1); tier 3: a target you already upvoted (pressing ▲ again removes the vote)
        for n in ((25, 30) if tier == 2 else (30, 40, 25)):
            for g in sorted(fname):
                top = _top(d, g, n)
                ids = [p["id"] for p in top if n_comments[p["id"]] > sum(n_comments[q["id"]] for q in top) / n] if top else []
                if 5 <= len(ids) <= 14 and (tier == 2 or 1 in {mine.get(i) for i in ids}):
                    cands.setdefault(n, []).append(g)
            if tier == 3 and n == 40 and cands:
                break
        n = r.choice(sorted(cands))
        f = r.choice(cands[n])
    top = _top(d, f, n)
    avg = sum(n_comments[p["id"]] for p in top) / n
    ids = [p["id"] for p in top if n_comments[p["id"]] > avg and p["id"] not in kept]
    want, side, needs = _vote_targets(ids, 1, mine)
    forum = fname[f] if feasible else _missing_forum(d, r)
    skip = sorted(i for i in kept if any(p["id"] == i and n_comments[i] > avg for p in top))  # tier 3: above it, left alone
    return {"forum": forum, "n": n, "tier": tier, "post_ids": ids, "needs": needs, "average": avg, "cond": cond,
            "_g": G(feasible, want, side=side, why=f"there is no forum named {forum}",
                    distractor=_vote_distractor(d, skip + [p["id"] for p in top + _top(d, f)[n:] if p["id"] not in ids + skip], 1))}


_reg("forum.wca30190.upvote_above_avg",
     lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")), ("click", link("Top")),
                *_each_post(p["needs"], f"/f/{p['forum']}?sort=top", [("api", "#upvote")])])
_tier("forum.wca30190.upvote_above_avg", 5, "lookup; the forum's Top listing, pages 1-2 (scores and comment counts); "
      "python for the average; one vote replay per post above the average; done")


@_v2("forum.wca30120.top_in_both", "retrieve", "train",
     "WebChoreArena reddit task 30120 (adapted: forums and top N; our site has no deleted users)",
     "Find all users who have a post in the top {n} by votes in {where}. If there are multiple users, separate them with "
     "commas like user1, user2. Output the usernames in alphabetical order.", "/", 6, answer_type="set",
     targets="1-6 usernames out of 2-3 x 20-50 ranked posts")
def _(d, r, feasible):
    tier = _forum_tier("forum.wca30120.top_in_both")
    fname, uname = _forum_maps(d)
    if tier == 1:
        tops = {(f, n): {p["author_id"] for p in _top(d, f, n)} for f in sorted(fname) for n in (20, 30, 50) if _top(d, f, n)}
        cands = [(a, b, n) for (a, n) in tops for (b, m) in tops if a < b and n == m and 1 <= len(tops[(a, n)] & tops[(b, n)]) <= 6]
        a, b, n = r.choice(cands)
        if r.random() < 0.5:
            a, b = b, a
        fs = [a, b]
    elif tier == 3:  # in the top n of forums A and B but not of forum C (n 20-40, 2-4 Top pages each): 2-6 names, 1+ of
        cands = []  # A and B's common authors is in C's top n, and A, B and C's common authors are not the answer
        for n in (20, 30, 40):
            tops = {f: {p["author_id"] for p in _top(d, f, n)} for f in sorted(fname) if _top(d, f, n)}
            for a in tops:
                for b in tops:
                    for c in tops:
                        both = tops[a] & tops[b]
                        if a < b and c not in (a, b) and 2 <= len(both - tops[c]) <= 6 and both & tops[c]:
                            cands.append((n, a, b, c, tops))
        n, a, b, c, tops = r.choice(cands)
        if r.random() < 0.5:
            a, b = b, a
        fs = [a, b, c]
    else:  # 2-6 names: tier 2 two busy forums' top 30 or 40 (3-4 Top pages each), tier 3 three forums' top 20-40
        from itertools import combinations
        tops = {(f, n): {p["author_id"] for p in _top(d, f, n)} for f in sorted(fname) for n in (20, 30, 40)[tier == 2:]
                if _top(d, f, n)}
        fs_n = {}
        for (f, n) in tops:
            fs_n.setdefault(n, []).append(f)
        cands = {n: [c for c in combinations(fs, tier)
                     if 2 <= len(set.intersection(*(tops[(f, n)] for f in c))) <= 6] for n, fs in fs_n.items()}
        n = r.choice(sorted(k for k, v in cands.items() if v))
        fs = list(r.choice(cands[n]))
        r.shuffle(fs)
    names = [fname[f] for f in fs]
    if tier == 3:
        both = sorted(uname[u] for u in (tops[fs[0]] & tops[fs[1]]) - tops[fs[2]])
        where = f"both forum {names[0]} and forum {names[1]}, but no post in the top {n} of forum {names[2]}"
    else:
        both = sorted(uname[u] for u in set.intersection(*(tops[(f, n)] for f in fs)))
        where = f"both forum {names[0]} and forum {names[1]}" if len(fs) == 2 else f"each of the forums {_and(names)}"
    mine = _my_votes(d)
    pid = next(p["id"] for p in _top(d, fs[0], n) if p["id"] not in mine)
    return {"n": n, "a": names[0], "b": names[1], "where": where, "forums": names, "tier": tier,
            "_g": G(feasible, answer=both, answer_type="set", universe=[None, "SELECT username FROM users"], ordered=True,
                    distractor=[None, "votes", [1, pid], {"value": 1}])}  # the intent asks for alphabetical order


_reg("forum.wca30120.top_in_both",  # tier 3 reads the third forum's top n too, then answers with A and B's common authors
     lambda p: [*[st for f in p.get("forums") or (p["a"], p["b"]) for st in (  # minus C's (the generator's answer: the
         ("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{f}")), ("click", link("Top")),  # oracle runner has
         ("top", 'ol.posts a[href^="/u/"]', p["n"]))],  # no set difference; tests check it against the live pages)
         ("answer", ", ".join(p["_g"]["answer"])) if p.get("tier") == 3 else ("common",)])
_tier("forum.wca30120.top_in_both", 3, "lookup; the Top listing of both forums, n/10 pages each; done with the common authors")

# Ideal warm plan per tier (turn 1 recall_lookup, one round of independent reads or writes per turn, done its own turn);
# V2[id]["ideal_turns"] stays the tier-1 value. A tier's par is tier_ideal_turns[tier] + 1.
_FORUM_TIER_IDEAL = {
    "forum.wa25.like_user_forum": (5, 6, 6),  # + the candidate posts' pages (dates), read together
    "forum.wa1510.dislike_user_forum": (5, 6, 6),
    "forum.wa24.downvote_top_k": (4, 6, 6),  # Top page 1; the next pages and the top posts' pages (dates); votes
    "forum.wa22.upvote_newest": (4, 5, 6),  # New page 1; the next pages; (tier 3) the candidates' pages (your vote); votes
    "forum.wa4.subscribe_from_post": (4, 5, 6),  # the user's profile page 1; its other pages + /forums (ids); (tier 3)
    # the user's post pages (dates); replays
    "forum.wa6.bio": (3, 5, 5),  # your profile page 1 (post count); its other pages; the settings replay
    "forum.wa27.edit_add_line": (6, 6, 6),  # the post pages give bodies and dates in the same round
    "forum.wa19.post_in_forums": (4, 5, 6),  # the user's profile page 1; its other pages + /forums (ids); (tier 3)
    # the user's post pages (dates); replays
    "forum.wca30190.upvote_above_avg": (5, 5, 6),  # n/10 Top pages in one round; (tier 3) the above-average posts'
    # pages (your downvotes)
    "forum.wca30120.top_in_both": (3, 3, 3),
}
for _id, _ideal in _FORUM_TIER_IDEAL.items():
    V2[_id]["tier_ideal_turns"] = dict(zip((1, 2, 3), _ideal))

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
assert all(1 < V2[k]["ideal_turns"] < TEMPLATES[k].budget_turns for k in V2_TEMPLATES)  # par = ideal + 1 <= budget
