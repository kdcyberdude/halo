"""v3 hard candidates: forum (Postmill). See ops/audit/tasks/HARD_BRIEF.md and ops/audit/tasks/v3-forum.md.

Fourteen moderation templates over the v3 site data (sites/forum/seed.extend_v3; pages and endpoints in
sites/forum/app.py, add_v3_routes). You (user 1) moderate six forums. Every selection rule is on a site page (the
forum's numbered rules, the wiki's flair guide, strike policy, appeals policy, contributor requirements, the best-of
page's own header) or in the intent; the facts the rules need are spread over post pages (body, flair, timestamp, user
flair, comments), profiles (join date, post scores), the moderation log, the ban list and wiki histories. Writes go
through mechanics real moderation tools use: per-forum removal-reason and flair ids, a review-then-confirm ban form
with a session-bound token, wiki saves that must carry the base revision (stale ones are an edit conflict), two
announcement slots that must be freed before reuse. Dec 6 scale-up (ops/audit/tasks/v3-scale-forum.md): the pool
templates have about 3x the items (seed._scale_v3), so clicking through them one by one no longer fits; the agent must
find the request behind one item and loop it. Grading is v2's DB diff (tasks/v2.grade_v2) against the v3
template DB (grade.grade() routes version >= 2 to it; `grade` below is an alias).
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
from functools import lru_cache

from ...sites.forum.seed import (DECLINE_WIKI, DENY_APPEAL, REGULAR_AGE, SITE_NOW, SPAM, STRIKE_REASON, breaks, dt,
                                 first_broken, guide_flair, regular_k, rule_ctx)
from ..oracle import SUBMIT_OK, button
from ..v2 import ENDPOINTS, IDEAL_TURNS, V3, A, G, S, W, _reg, _v2, grade_v2

IDS: list[str] = []
B_MAX: dict[str, int] = {}  # template id -> the largest browser-only step count (B) over the audited seeds (tests check)


def _register(tid, ideal, plan, endpoints, b_max):
    IDS.append(tid)
    IDEAL_TURNS[tid] = (ideal, plan)
    V3[tid].update(ideal_turns=ideal, plan=plan, tier="v3")
    ENDPOINTS[tid] = set(endpoints)
    B_MAX[tid] = b_max


grade = grade_v2  # grade.grade() routes version >= 2 to grade_v2, which diffs against the task version's template DB


# ------------------------------------------------------------------------------------------ shared data views
_CACHE: dict = {}


def _x(d) -> dict:
    """Per-seed lookups (samplers run many times on the same cached data dict)."""
    hit = _CACHE.get(id(d))
    if hit and hit[0] is d:
        return hit[1]
    x = rule_ctx(d)
    x["uname"] = {u["id"]: u["username"] for u in d["users"]}
    x["post"] = {p["id"]: p for p in d["posts"]}
    x["mods"] = {}
    for m in d["moderators"]:
        x["mods"].setdefault(m["forum_id"], set()).add(m["user_id"])
    x["modded"] = sorted(f for f, ms in x["mods"].items() if 1 in ms)
    x["rules"] = {}
    for rl in d["rules"]:
        x["rules"].setdefault(rl["forum_id"], []).append(rl)
    x["reason"] = {(rr["forum_id"], rr["title"]): rr["id"] for rr in d["removal_reasons"]}
    x["flair_id"] = {(fl["forum_id"], fl["name"]): fl["id"] for fl in d["flairs"]}
    x["comments"] = {}
    for c in d["comments"]:
        x["comments"].setdefault(c["post_id"], []).append(c)
    x["log"] = {}
    for e in d["modlog"]:
        x["log"].setdefault(e["forum_id"], []).append(e)
    x["bans"] = {(b["forum_id"], b["user_id"]): b for b in d["bans"]}
    x["broken"] = {p["id"]: first_broken(p, x["rules"][p["forum_id"]], x) for p in d["posts"] if p["forum_id"] in x["modded"]}
    _CACHE[id(d)] = (d, x)
    return x


def _active(b) -> bool:
    return b is not None and (not b["days"] or dt(b["created"]) + timedelta(days=b["days"]) > dt(SITE_NOW))


def _rule_label(rl) -> str:
    return f"Rule {rl['num']}: {rl['title']}"


def _on(day: int) -> str:
    return f"November {day}"


def _day(p) -> int:
    """Day of November 2026 (Nov 1 = 1); earlier months come out <= 0, so "on or after November k" never matches them.
    (Was the day of the month alone, which let e.g. Sep 22 count as on or after November 21.)"""
    return _day_of(p["created"])


@lru_cache(maxsize=None)
def _day_of(created: str) -> int:
    return (dt(created).date() - dt("2026-10-31 00:00:00").date()).days


def _modlog_adds(fid, n=2, **match):
    """Allowed moderation-log rows for one target (n of them: a corrected action logs twice)."""
    return [A("modlog", {"forum_id": fid, "mod_id": 1, **match}) for _ in range(n)]


def _reports_side(d, ids):
    ids = set(ids)
    return [S("reports", rp["id"], ["resolved"]) for rp in d["reports"] if rp["post_id"] in ids and not rp["resolved"]]


def _fname(d, fid) -> str:
    return _x(d)["fname"][fid]


def _post_url(pid) -> str:
    return f"/posts/{pid}"


# ============================================================================================ 1. report queue
@_v2("forum.v3.report_queue", "mutate", "test", "own (v3: Reddit-style mod queue against the forum's numbered rules)",
     "Work through the report queue of f/{forum}: remove each reported post that breaks one of the forum's rules, with "
     "the removal reason of the rule it breaks, and approve every other reported post.", "/", 116,
     targets="36 reported posts over 4 queue pages: about 20 that break a rule, 16 that do not (near misses and ordinary "
             "posts)", version=3)
def _(d, r, feasible):
    x = _x(d)
    fid = r.choice(x["modded"])
    open_ids = sorted({rp["post_id"] for rp in d["reports"] if not rp["resolved"]})
    queue = [x["post"][i] for i in open_ids if x["post"][i]["forum_id"] == fid and x["post"][i]["status"] != "removed"]
    want, remove, approve = [], [], []
    for p in queue:
        rl = x["broken"][p["id"]]
        if rl:
            rid = x["reason"][(fid, _rule_label(rl))]
            want.append(W("posts", p["id"], {"status": "removed", "removal_reason_id": rid}))
            remove.append((p["id"], rid))
        else:
            want.append(W("posts", p["id"], {"status": "approved", "removal_reason_id": None}))
            approve.append(p["id"])
    ids = [p["id"] for p in queue]
    authors = len({p["author_id"] for p in queue})
    return {"forum": _fname(d, fid), "forum_id": fid, "remove": remove, "approve": approve,
            "_b": 2 + -(-len(ids) // 5) + -(-authors // 5) + 1 + len(ids) + 1,
            "_g": G(True, want, side=_reports_side(d, ids), side_add=[a for i in ids for a in _modlog_adds(fid, post_id=i)],
                    distractor=[None, "posts", approve[0] if approve else ids[0], {"status": "removed"}])}


def _remove_steps(pid, rid):
    return [("goto", _post_url(pid)), ("select", "#mod-reason", str(rid)), ("api", "#mod-remove")]


_reg("forum.v3.report_queue", lambda p: [("goto", f"/f/{p['forum']}/mod/queue"),
                                         *[st for pid, rid in p["remove"] for st in _remove_steps(pid, rid)],
                                         *[st for pid in p["approve"] for st in (("goto", _post_url(pid)), ("api", "#mod-approve"))]])
_register("forum.v3.report_queue", 8, "lookup; queue pages 1-4; the reported posts' pages; their authors' profiles (join "
          "dates, user flair) + the forum's rules + title searches for reposts; one remove/approve replay per post; done",
          {"forum POST /api/mod/posts/{id}/remove", "forum POST /api/mod/posts/{id}/approve"}, 58)


# ===================================================================================== 2. reinstate removals
@_v2("forum.v3.reinstate_removals", "mutate", "train", "own (v3: audit one moderator's removals against the rules)",
     "Audit the posts u/{mod} removed (per the moderation log) in f/{forum} on or after {since}: reinstate (approve) each of them that breaks "
     "none of the forum's rules, and leave the others removed.", "/", 60,
     targets="8-16 wrongly removed posts among 20-45 removals by that moderator", version=3)
def _(d, r, feasible):
    x = _x(d)
    cands = []
    for fid in x["modded"]:
        for mod in sorted(x["mods"][fid] - {1}):
            rem = [e for e in x["log"][fid] if e["action"] == "remove post" and e["mod_id"] == mod]
            for k in range(3, 28):
                mine = [e for e in rem if _day(e) >= k]
                wrong = [e["post_id"] for e in mine if x["post"][e["post_id"]]["status"] == "removed" and not x["broken"][e["post_id"]]]
                older = [e for e in rem if _day(e) < k and x["post"][e["post_id"]]["status"] == "removed"
                         and not x["broken"][e["post_id"]]]
                other = [e for e in mine if x["post"][e["post_id"]]["status"] == "removed" and x["broken"][e["post_id"]]]
                if 8 <= len(wrong) <= 16 and other:
                    cands.append((not older, fid, mod, k, sorted(wrong), len(mine)))
    best = min(c[0] for c in cands)
    _, fid, mod, k, wrong, n = r.choice([c for c in cands if c[0] == best])
    return {"forum": _fname(d, fid), "mod": x["uname"][mod], "since": _on(k), "post_ids": wrong,
            "_b": 1 + 1 + -(-n // 5) + 1 + len(wrong) + 1,
            "_g": G(True, [W("posts", i, {"status": "approved", "removal_reason_id": None}) for i in wrong],
                    side=_reports_side(d, wrong), side_add=[a for i in wrong for a in _modlog_adds(fid, post_id=i)],
                    distractor=[None, "posts", next(e["post_id"] for e in x["log"][fid] if e["action"] == "remove post"
                                                    and x["post"][e["post_id"]]["status"] == "removed" and e["post_id"] not in wrong),
                                {"status": "approved"}])}


_reg("forum.v3.reinstate_removals", lambda p: [("goto", f"/f/{p['forum']}/mod/log?mod={p['mod']}&action=remove+post"),
                                               *[st for i in p["post_ids"] for st in (("goto", _post_url(i)), ("api", "#mod-approve"))]])
_register("forum.v3.reinstate_removals", 7, "lookup; the moderator's removals in the log (filtered) + the rules; the removed "
          "posts' pages + their authors' profiles; one approve replay per wrongly removed post; done",
          {"forum POST /api/mod/posts/{id}/approve"}, 30)


# ============================================================================================ 3. strike bans
def _strikes(d, fid):
    """{user: strikes in the policy window} and the window's length (from the strike policy page)."""
    x = _x(d)
    page = next(pg for pg in d["wiki_pages"] if pg["forum_id"] == fid and pg["slug"] == "strikes")
    window = int(page["body"].split("from the last ")[1].split(" days")[0])
    start = dt(SITE_NOW) - timedelta(days=window)
    out = Counter()
    for e in x["log"][fid]:
        if e["action"] == "remove post" and dt(e["created"]) >= start and x["post"][e["post_id"]]["status"] == "removed":
            out[x["post"][e["post_id"]]["author_id"]] += 1
    return out, window


@_v2("forum.v3.strike_bans", "mutate", "train", "own (v3: strike policy in the wiki, review-then-confirm ban form)",
     "Apply the strike policy in the f/{forum} wiki as of today (November 30): ban every member the policy says to ban, "
     "with the length, reason and note it gives.", "/", 64,
     targets="about 12 bans (7 days, 30 days, permanent); members with reversed removals, strikes outside the window, a "
             "current ban, an earlier ban here (longer length) or only in another forum as traps", version=3)
def _(d, r, feasible):
    x = _x(d)
    fid = r.choice(x["modded"])
    strikes, window = _strikes(d, fid)
    bans, want, side = [], [], []
    for u, n in sorted(strikes.items()):
        if n < 3 or _active(x["bans"].get((fid, u))):
            continue
        days = 7 if n < 5 else 30
        if any(e["action"] == "ban user" and e["target_id"] == u for e in x["log"][fid]):
            days = 30 if days == 7 else 0  # banned here before: the next longer length
        bans.append({"user": x["uname"][u], "days": days, "note": f"{n} strikes"})
        want.append(W("bans", [fid, u], {"days": days, "reason": STRIKE_REASON, "note": f"{n} strikes"}))
        side.append(S("bans", [fid, u], ["created"]))
    near = [u for u, n in strikes.items() if n == 2] or [u for u in strikes if u not in {b["user"] for b in bans}]
    return {"forum": _fname(d, fid), "bans": bans, "window": window,
            "_b": 1 + 2 + 1 + 2 * len(bans) + 1,
            "_g": G(True, want, side=side, side_add=[a for b in want for a in _modlog_adds(fid, action="ban user", target_id=b[2][1])],
                    distractor=[None, "bans", [fid, near[0]], {"days": 7}])}


def _ban_steps(forum, user, days, reason, note):
    return [("goto", f"/f/{forum}/mod/bans"), ("fill", "#ban-username", user), ("select", "#ban-days", str(days)),
            ("select", "#ban-reason", reason), ("fill", "#ban-note", note), ("click", "#ban-submit"),
            ("click", "#ban-confirm"), SUBMIT_OK]


_reg("forum.v3.strike_bans", lambda p: [("goto", f"/f/{p['forum']}/wiki/strikes"),
                                        ("goto", f"/f/{p['forum']}/mod/log?action=remove+post"),
                                        *[st for b in p["bans"] for st in _ban_steps(p["forum"], b["user"], b["days"],
                                                                                    STRIKE_REASON, b["note"])]])
_register("forum.v3.strike_bans", 8, "lookup; strike policy + log pages (removals, approvals) + the ban list; the remaining "
          "log pages; one review replay per ban; one confirm replay per ban (token from the review page); done",
          {"forum POST /f/{name}/mod/bans", "forum POST /f/{name}/mod/bans/confirm"}, 32)


# ========================================================================================= 4. modmail appeals
APPEAL_WORDS = ("appeal", "lift", "unban", "why am i banned")


@_v2("forum.v3.modmail_appeals", "mutate", "test", "own (v3: modmail ban appeals under a written appeals policy)",
     "Handle the ban appeals in the f/{forum} modmail inbox according to the ban appeals policy in the forum's wiki.",
     "/", 66, targets="12-13 appeals over 2 inbox pages (lift + archive, or the policy's reply + archive); earlier bans here, "
             "lifted or in another forum, and other conversations as traps",
     version=3)
def _(d, r, feasible):
    x = _x(d)
    fid = r.choice(x["modded"])
    want, adds, side_add, plan = [], [], [], []
    for conv in d["modmail"]:
        if conv["forum_id"] != fid or conv["archived"]:
            continue
        msg = next(m for m in d["modmail_messages"] if m["conv_id"] == conv["id"])
        b = x["bans"].get((fid, conv["user_id"]))
        if not _active(b) or not any(w in (conv["subject"] + " " + msg["body"]).casefold() for w in APPEAL_WORDS):
            continue
        n_bans = sum(e["action"] == "ban user" and e["target_id"] == conv["user_id"] for e in x["log"][fid])
        lift = n_bans == 1 and b["reason"] != SPAM
        want.append(W("modmail", conv["id"], {"archived": 1}))
        if lift:
            want.append(W("bans", [fid, conv["user_id"]], None))
            side_add += [A("modlog", {"forum_id": fid, "mod_id": 1, "action": "lift ban", "target_id": conv["user_id"]}),
                         A("modmail_messages", {"conv_id": conv["id"], "author_id": 1})]
        else:
            adds.append(A("modmail_messages", {"conv_id": conv["id"], "author_id": 1, "body": DENY_APPEAL}))
        plan.append({"conv": conv["id"], "lift": lift})
    other = next(c["id"] for c in d["modmail"] if c["forum_id"] == fid and not c["archived"] and c["id"] not in {q["conv"] for q in plan})
    return {"forum": _fname(d, fid), "plan": plan,
            "_b": 1 + 1 + 1 + 1 + 2 * len(plan) + 1,
            "_g": G(True, want, adds, side_add=side_add, distractor=[None, "modmail", other, {"archived": 1}])}


def _appeal_steps(p):
    out = [("goto", f"/f/{p['forum']}/wiki/appeals"), ("goto", f"/f/{p['forum']}/mod/log?action=ban+user")]
    for q in p["plan"]:
        out.append(("goto", f"/f/{p['forum']}/mod/mail/{q['conv']}"))
        out += [("api", "#lift-ban")] if q["lift"] else [("fill", "#reply-body", DENY_APPEAL), ("click", "#reply-send"), SUBMIT_OK]
        out.append(("api", "#archive-btn"))
    return out


_reg("forum.v3.modmail_appeals", _appeal_steps)
_register("forum.v3.modmail_appeals", 7, "lookup; appeals policy + inbox pages 1-2 + ban log; the conversations (ban reason); one lift "
          "or reply replay per appeal; one archive replay per appeal; done",
          {"forum POST /api/mod/forums/{id}/bans/{id}/lift", "forum POST /f/{name}/mod/mail/{id}/reply",
           "forum POST /api/mod/mail/{id}/archive"}, 33)


# ============================================================================================ 5. wiki revert
def _revisions(d, page_id):
    return sorted((v for v in d["wiki_revisions"] if v["page_id"] == page_id), key=lambda v: v["rev"])


@_v2("forum.v3.wiki_revert", "mutate", "train", "own (v3: wiki vandalism clean-up through revision history)",
     "u/{vandal} vandalized the f/{forum} wiki. On every page whose current version is an edit by u/{vandal}, restore "
     "the newest earlier version that is not by u/{vandal}.", "/", 20, infeasible=True,
     targets="2-4 pages; pages fixed since, a second vandal, a look-alike editor and other forums' wikis as traps", version=3)
def _(d, r, feasible):
    x = _x(d)
    edited = {}
    for v in d["wiki_revisions"]:
        pg = next(p for p in d["wiki_pages"] if p["id"] == v["page_id"])
        edited.setdefault(v["author_id"], set()).add(pg["forum_id"])
    cands = []
    for fid in x["modded"]:
        for u in sorted(edited):
            if u in x["mods"][fid]:
                continue
            pages = [pg for pg in d["wiki_pages"] if pg["forum_id"] == fid and _revisions(d, pg["id"])[-1]["author_id"] == u]
            if feasible and 2 <= len(pages) <= 4:
                cands.append((fid, u, pages))
            if not feasible and fid not in edited[u] and len(edited[u]) >= 1 and any(
                    2 <= sum(_revisions(d, pg["id"])[-1]["author_id"] == u for pg in d["wiki_pages"] if pg["forum_id"] == g)
                    for g in edited[u]):
                cands.append((fid, u, []))
    fid, u, pages = r.choice(cands)
    fixes = []
    for pg in pages:
        good = next(v for v in reversed(_revisions(d, pg["id"])) if v["author_id"] != u)
        fixes.append({"slug": pg["slug"], "rev": good["rev"], "body": good["body"], "page_id": pg["id"]})
    want = [W("wiki_pages", f["page_id"], {"body": f["body"]}) for f in fixes]
    return {"forum": _fname(d, fid), "vandal": x["uname"][u], "fixes": [{k: f[k] for k in ("slug", "rev")} for f in fixes],
            "_b": 1 + 1 + 1 + 2 * len(fixes) + 1,
            "_g": G(feasible, want, side=[S("wiki_pages", f["page_id"], ["rev"]) for f in fixes],
                    side_add=[A("wiki_revisions", {"page_id": f["page_id"], "author_id": 1}) for f in fixes for _ in range(3)],
                    why=f"u/{x['uname'][u]} has not edited the f/{_fname(d, fid)} wiki",
                    distractor=[None, "wiki_pages", next(pg["id"] for pg in d["wiki_pages"] if pg["forum_id"] == fid
                                                         and pg["slug"] == "faq"), {"body": "x"}])}


_reg("forum.v3.wiki_revert", lambda p: [("goto", f"/f/{p['forum']}/wiki"),
                                        *[st for f in p["fixes"] for st in (
                                            ("goto", f"/f/{p['forum']}/wiki/{f['slug']}/history"),
                                            ("goto", f"/f/{p['forum']}/wiki/{f['slug']}/edit?from_rev={f['rev']}"),
                                            ("fill", "#wiki-comment", f"Revert vandalism by u/{p['vandal']}"),
                                            ("click", "#wiki-save"), SUBMIT_OK)]])
_register("forum.v3.wiki_revert", 6, "lookup; wiki index; every page's history; the revisions to restore; one save replay "
          "per page (base revision from the edit page); done", {"forum POST /f/{name}/wiki/{slug}/edit"}, 10)


# ============================================================================================ 6. wiki best-of
def _best_of(d, fid, k):
    x = _x(d)
    ps = sorted((p for p in d["posts"] if p["forum_id"] == fid and p["status"] != "removed" and not p["pinned"]
                 and p["created"].startswith("2026-11")),
                key=lambda p: (-p["score"], p["id"]))
    scores = [p["score"] for p in ps[:k + 1]]
    if len(set(scores)) < len(scores):
        return None
    return [f"- [{p['title']}](/posts/{p['id']}) by u/{x['uname'][p['author_id']]}" for p in ps[:k]]


@_v2("forum.v3.wiki_best_of", "mutate", "test", "own (v3: wiki list maintained by the page's own rules, base revision)",
     "Bring the November section of the best-of page in the wikis of f/{forum}, f/{forum2} and f/{forum3} up to date: "
     "each must list the top {k} posts of November in its forum by score, highest first, following the rules and the "
     "line format the page already uses.", "/", 30,
     targets="three pages of 8-12 lines; listed removed posts, the announcement, removed and October posts among the top "
             "scores as traps", version=3)
def _(d, r, feasible):
    x = _x(d)
    ks = [k for k in (8, 10, 12) if sum(1 for fid in x["modded"] if _best_of(d, fid, k)) >= 3]
    k = r.choice(ks)
    fids = r.sample([fid for fid in x["modded"] if _best_of(d, fid, k)], 3)
    pages, want = [], []
    for fid in fids:
        pg = next(p for p in d["wiki_pages"] if p["forum_id"] == fid and p["slug"] == "best-of")
        body = pg["body"].split("\n## November 2026")[0] + "\n## November 2026\n" + "\n".join(_best_of(d, fid, k))
        pages.append({"forum": _fname(d, fid), "body": body, "page_id": pg["id"]})
        want.append(W("wiki_pages", pg["id"], {"body": body}))
    pg0 = next(p for p in d["wiki_pages"] if p["id"] == pages[0]["page_id"])
    return {"forum": pages[0]["forum"], "forum2": pages[1]["forum"], "forum3": pages[2]["forum"], "k": k,
            "pages": [{"forum": q["forum"], "body": q["body"]} for q in pages],
            "_b": 1 + 4 * len(pages) + 1,
            "_g": G(True, want, side=[S("wiki_pages", q["page_id"], ["rev"]) for q in pages],
                    side_add=[A("wiki_revisions", {"page_id": q["page_id"], "author_id": 1}) for q in pages for _ in range(3)],
                    distractor=[None, "wiki_pages", pg0["id"], {"body": pages[0]["body"] + "\n- extra"}])}


_reg("forum.v3.wiki_best_of", lambda p: [st for q in p["pages"] for st in (
    ("goto", f"/f/{q['forum']}/wiki/best-of"), ("goto", f"/f/{q['forum']}?sort=top"),
    ("goto", f"/f/{q['forum']}/wiki/best-of/edit"), ("fill", "#wiki-text", q["body"]),
    ("fill", "#wiki-comment", "November picks"), ("click", "#wiki-save"), SUBMIT_OK)])
_register("forum.v3.wiki_best_of", 6, "lookup; per forum: the best-of page + the forum's Top listing (pages 1-3, removed, "
          "pinned tags; post dates on the post pages); the edit page (base revision); one save replay per page; done",
          {"forum POST /f/{name}/wiki/{slug}/edit"}, 14)


# =========================================================================================== 7. flair backlog
@_v2("forum.v3.flair_backlog", "mutate", "train", "own (v3: post flair by the wiki's flair guide, with exceptions)",
     "Flair every post in f/{forum} submitted on or after {since} that is still up and has no flair yet, following the "
     "flair guide in the forum's wiki. Leave posts that already have a flair alone.", "/", 116,
     targets="20-45 posts; Solved/Mod post exceptions, flaired, removed and older posts as traps", version=3)
def _(d, r, feasible):
    x = _x(d)
    cands = []
    for fid in x["modded"]:
        unflaired = [p for p in x["by_forum"][fid] if p["status"] != "removed" and p["flair_id"] is None]
        for k in range(14, 29):
            ps = [p for p in unflaired if _day(p) >= k]
            if 20 <= len(ps) <= 45:
                cands.append((fid, k, ps))
    fid, k, ps = r.choice(cands)
    plan = [(p["id"], x["flair_id"][(fid, guide_flair(p, x["mods"][fid], x["comments"].get(p["id"], [])))]) for p in ps]
    n_all = sum(1 for p in x["by_forum"][fid] if _day(p) >= k)
    return {"forum": _fname(d, fid), "since": _on(k), "plan": plan,
            "_b": 1 + 1 + -(-len(ps) // 5) + 1 + len(ps) + 1 + 0 * n_all,
            "_g": G(True, [W("posts", i, {"flair_id": f}) for i, f in plan],
                    side_add=[a for i, _ in plan for a in _modlog_adds(fid, post_id=i)],
                    distractor=[None, "posts", next(p["id"] for p in d["posts"] if p["forum_id"] == fid and p["flair_id"]
                                                     and _day(p) >= k), {"flair_id": None}])}


_reg("forum.v3.flair_backlog", lambda p: [("goto", f"/f/{p['forum']}/wiki/flair-guide"),
                                          *[st for i, f in p["plan"] for st in (("goto", _post_url(i)),
                                                                                ("select", "#flair-select", str(f)),
                                                                                ("api", "#flair-save"))]])
_register("forum.v3.flair_backlog", 7, "lookup; flair guide + forum listing page 1 (moderators in the sidebar); its other "
          "pages; the unflaired posts' pages (dates, comments); one flair replay per post; done",
          {"forum POST /api/mod/posts/{id}/flair"}, 58)


# ======================================================================================== 8. sticky rotation
STICKY_VARIANTS = {
    "both_q": "make the newest Weekly Questions thread and the newest Weekly Marketplace thread posted by AutoModerator "
              "the forum's two announcements, the Questions thread in slot 1",
    "both_m": "make the newest Weekly Marketplace thread and the newest Weekly Questions thread posted by AutoModerator "
              "the forum's two announcements, the Marketplace thread in slot 1",
    "keep_q": "keep the rules announcement in slot 1 and put the newest Weekly Questions thread posted by AutoModerator in "
              "slot 2",
    "keep_m": "keep the rules announcement in slot 1 and put the newest Weekly Marketplace thread posted by AutoModerator "
              "in slot 2",
}


@_v2("forum.v3.sticky_rotation", "mutate", "train", "own (v3: two announcement slots that must be freed first)",
     "In f/{forum}, {what}, and lock every older weekly thread of AutoModerator that is still unlocked.", "/", 72,
     targets="2-4 pin changes in order + 12-24 locks (weekly threads back to August); member look-alike threads as "
             "traps", version=3)
def _(d, r, feasible):
    x = _x(d)
    fid = r.choice(x["modded"])
    variant = r.choice(sorted(STICKY_VARIANTS))
    bot = next(u for u, n in x["uname"].items() if n == "AutoModerator")
    weekly = [p for p in d["posts"] if p["forum_id"] == fid and p["author_id"] == bot and p["title"].startswith("Weekly")]
    newest = {kind: max((p for p in weekly if p["title"].startswith(f"Weekly {kind}")), key=lambda p: p["created"])
              for kind in ("Questions", "Marketplace")}
    pinned = {p["pinned"]: p["id"] for p in d["posts"] if p["forum_id"] == fid and p["pinned"]}
    first = "Questions" if variant.endswith("q") else "Marketplace"
    other = "Marketplace" if first == "Questions" else "Questions"
    goal = {1: newest[first]["id"], 2: newest[other]["id"]} if variant.startswith("both") else \
        {1: pinned[1], 2: newest[first]["id"]}
    final = {pid: slot for slot, pid in goal.items()}
    unpin = [pid for slot, pid in sorted(pinned.items()) if final.get(pid) != slot]
    pin = [(pid, slot) for slot, pid in sorted(goal.items()) if pinned.get(slot) != pid]
    lock = sorted(p["id"] for p in weekly if p["id"] not in (newest["Questions"]["id"], newest["Marketplace"]["id"])
                  and not p["locked"])
    want = {}
    for pid in unpin:
        want.setdefault(pid, {})["pinned"] = final.get(pid, 0)
    for pid, slot in pin:
        want.setdefault(pid, {})["pinned"] = slot
    for pid in lock:
        want.setdefault(pid, {})["locked"] = 1
    fake = next(p["id"] for p in d["posts"] if p["forum_id"] == fid and p["author_id"] != bot and p["title"].startswith("Weekly"))
    return {"forum": _fname(d, fid), "what": STICKY_VARIANTS[variant], "variant": variant,
            "unpin": [pid for pid in unpin if pid not in final], "pin": pin, "lock": lock,
            "_b": 1 + 1 + len(unpin) + len(pin) + len(lock) + 1,
            "_g": G(True, [W("posts", pid, cols) for pid, cols in sorted(want.items())],
                    side_add=[a for pid in want for a in _modlog_adds(fid, n=3, post_id=pid)],
                    distractor=[None, "posts", fake, {"locked": 1}])}


def _pin_steps(pid, slot):
    return [("goto", _post_url(pid)), ("select", "#pin-slot", str(slot)), ("api", "#pin-btn")]


_reg("forum.v3.sticky_rotation", lambda p: [("goto", f"/f/{p['forum']}"),
                                            *[st for pid in p["unpin"] for st in _pin_steps(pid, 0)],
                                            *[st for pid, slot in p["pin"] for st in _pin_steps(pid, slot)],
                                            *[st for pid in p["lock"] for st in (("goto", _post_url(pid)), ("api", "#lock-btn"))]])
_register("forum.v3.sticky_rotation", 7, "lookup; forum listing (announcements, authors); a search for the weekly threads "
          "(locked tags); unpin replays; pin replays (in slot order); one lock replay per thread; done",
          {"forum POST /api/mod/posts/{id}/pin", "forum POST /api/mod/posts/{id}/lock"}, 36)


# ===================================================================================== 9. top removers (retrieve)
@_v2("forum.v3.modlog_top_removers", "retrieve", "train", "own (v3: moderation-log statistics net of reversals)",
     "Which moderators of f/{forum} removed at least {n} posts on or after {since} that are still removed today? Count "
     "only post removals in the moderation log. Answer with their usernames in alphabetical order, separated by commas.",
     "/", 12, answer_type="set", targets="1-3 usernames out of 5 moderators; reversed removals and older ones as traps",
     version=3)
def _(d, r, feasible):
    x = _x(d)
    cands = []
    for fid in x["modded"]:
        rem = [e for e in x["log"][fid] if e["action"] == "remove post"]
        for k in (3, 6, 9, 12, 15, 18):
            raw = Counter(e["mod_id"] for e in rem if _day(e) >= k)
            kept = Counter(e["mod_id"] for e in rem if _day(e) >= k and x["post"][e["post_id"]]["status"] == "removed")
            for n in range(2, 40):  # (the Dec 6 scale-up gave each moderator many more removals)
                ans = sorted(x["uname"][m] for m in kept if kept[m] >= n)
                trap = any(raw[m] >= n > kept[m] for m in raw) or any(
                    sum(1 for e in rem if e["mod_id"] == m and x["post"][e["post_id"]]["status"] == "removed") >= n > kept[m]
                    for m in kept)
                if 1 <= len(ans) <= 3 and trap:
                    cands.append((fid, k, n, ans))
    fid, k, n, ans = r.choice(cands)
    n_log = len(x["log"][fid])
    return {"forum": _fname(d, fid), "since": _on(k), "n": n,
            "_b": 1 + 1 + 1 + 1 + 0 * n_log,
            "_g": G(True, answer=ans, answer_type="set", universe=[None, "SELECT username FROM users"], ordered=True)}


_reg("forum.v3.modlog_top_removers", lambda p: [("goto", f"/f/{p['forum']}/mod/log?action=remove+post"),
                                                ("goto", f"/f/{p['forum']}/mod/log?action=approve+post"),
                                                ("answer", ", ".join(p["_g"]["answer"]))])
_register("forum.v3.modlog_top_removers", 4, "lookup; the log's removals and approvals (filtered, pages 1-2); python for "
          "the counts; done with the names", set(), 4)


# ===================================================================================== 10. wiki contributors
def _requests(d, fid):
    """Open requests in the forum's contributor requests thread: [(comment, eligible)]."""
    x = _x(d)
    req = next(p for p in d["posts"] if p["forum_id"] == fid and p["title"] == "Wiki contributor requests")
    page = next(pg for pg in d["wiki_pages"] if pg["forum_id"] == fid and pg["slug"] == "contributing")
    age = int(page["body"].split("at least ")[1].split(" days")[0])
    n_pos = int(page["body"].split("has at least ")[1].split(" posts")[0])
    cs = x["comments"].get(req["id"], [])
    replied = {c["parent_id"] for c in cs if c["parent_id"] and c["author_id"] in x["mods"][fid]}
    positive = Counter(p["author_id"] for p in d["posts"] if p["score"] > 0)
    out = []
    for c in cs:
        if c["parent_id"] or c["id"] in replied or c["author_id"] in x["mods"][fid]:
            continue
        joined = dt(x["users"][c["author_id"]]["joined"]).date()
        ok = (dt(c["created"]).date() - joined).days >= age and positive[c["author_id"]] >= n_pos and \
            not _active(x["bans"].get((fid, c["author_id"])))
        out.append((c, ok))
    return req, out


@_v2("forum.v3.wiki_contributors", "mutate", "test", "own (v3: access requests checked against written requirements)",
     "Handle the open requests in the f/{forum} wiki contributor requests thread (the ones no moderator has replied to "
     "yet), following the requirements on the wiki's contributing page.", "/", 62,
     targets="about 22 requests: 9-10 to approve, 12-13 to decline (too young, too few positive posts, banned); expired "
             "bans, removed posts that count, handled requests as traps",
     version=3)
def _(d, r, feasible):
    x = _x(d)
    fid = r.choice(x["modded"])
    req, reqs = _requests(d, fid)
    want = [W("wiki_contributors", [fid, c["author_id"]], {"user_id": c["author_id"]}) for c, ok in reqs if ok]
    adds = [A("comments", {"post_id": req["id"], "parent_id": c["id"], "author_id": 1, "body": DECLINE_WIKI}) for c, ok in reqs if not ok]
    contrib = {w["user_id"] for w in d["wiki_contributors"] if w["forum_id"] == fid}
    handled = next((c for c in x["comments"][req["id"]] if c["parent_id"] is None and c["id"] not in {q["id"] for q, _ in reqs}
                    and c["author_id"] not in contrib),  # declined earlier: adding them now is a look-alike write
                   next(c for c, ok in reqs if not ok))  # (else an open request that must be declined)
    return {"forum": _fname(d, fid), "thread": req["id"], "approve": [x["uname"][c["author_id"]] for c, ok in reqs if ok],
            "decline": [c["id"] for c, ok in reqs if not ok],
            "_b": 1 + 1 + 2 + 1 + len(reqs) + 1,
            "_g": G(True, want, adds, side_add=[a for w in want for a in _modlog_adds(fid, 1, action="add wiki contributor",
                                                                                     target_id=w[2][1])] +
                    [A("comments", {"post_id": req["id"], "parent_id": c["id"], "author_id": 1}) for c, ok in reqs if ok],
                    distractor=[None, "wiki_contributors", [fid, handled["author_id"]], {"user_id": handled["author_id"]}])}


_reg("forum.v3.wiki_contributors", lambda p: [
    ("goto", f"/f/{p['forum']}/wiki/contributing"), ("goto", _post_url(p["thread"])),
    *[st for u in p["approve"] for st in (("goto", f"/f/{p['forum']}/mod/wiki-contributors"), ("fill", "#contrib-username", u),
                                          ("click", "#contrib-add"), SUBMIT_OK)],
    *[st for cid in p["decline"] for st in (("goto", f"/posts/{p['thread']}/comments/{cid}/reply"),
                                            ("fill", "textarea[name=body]", DECLINE_WIKI), ("click", button("Post reply")),
                                            SUBMIT_OK)]])
_register("forum.v3.wiki_contributors", 8, "lookup; contributing page + the requests thread (comment dates, replies); the "
          "requesters' profiles page 1 (join date, scores); their other profile pages + the ban list; one add or reply "
          "replay per request; done", {"forum POST /f/{name}/mod/wiki-contributors", "forum POST /posts/{id}/comments"}, 31)


# ========================================================================================== 11. repost clean-up
@_v2("forum.v3.repost_cleanup", "mutate", "train", "own (v3: repost rule with a time window, remove + explain)",
     "Clean up reposts in f/{forum} submitted on or after {since}: remove each one that is still up, with the forum's "
     "repost removal reason, and comment on it \"Repost of /posts/<id>\" with the id of the earlier post it repeats.",
     "/", 94, targets="8-20 reposts (remove + comment); same titles outside the window and removed reposts as traps",
     version=3)
def _(d, r, feasible):
    x = _x(d)
    cands = []
    for fid in x["modded"]:
        rl = next((q for q in x["rules"][fid] if q["kind"] == "repost"), None)
        if not rl:
            continue
        reps = [p for p in d["posts"] if p["forum_id"] == fid and breaks("repost", rl["n"], p, x)]
        for k in range(5, 27):
            live = [p for p in reps if _day(p) >= k and p["status"] != "removed"]
            if 8 <= len(live) <= 20:
                cands.append((fid, rl, k, live))
    fid, rl, k, live = r.choice(cands)
    rid = x["reason"][(fid, _rule_label(rl))]
    plan = []
    for p in sorted(live, key=lambda p: p["id"]):
        orig = max((q for q in x["by_forum"][fid] if q["id"] != p["id"] and q["title"].casefold() == p["title"].casefold()
                    and q["created"] < p["created"]), key=lambda q: q["created"])
        plan.append((p["id"], orig["id"]))
    ids = [i for i, _ in plan]
    return {"forum": _fname(d, fid), "since": _on(k), "reason_id": rid, "plan": plan,
            "_b": 1 + 1 + 2 + 2 + 2 * len(plan) + 1,
            "_g": G(True, [W("posts", i, {"status": "removed", "removal_reason_id": rid}) for i in ids],
                    adds=[A("comments", {"post_id": i, "author_id": 1, "body": f"Repost of /posts/{o}"}) for i, o in plan],
                    side=_reports_side(d, ids), side_add=[a for i in ids for a in _modlog_adds(fid, post_id=i)],
                    distractor=[None, "posts", plan[0][1], {"status": "removed"}])}


_reg("forum.v3.repost_cleanup", lambda p: [("goto", f"/f/{p['forum']}/rules"),
                                           *[st for i, o in p["plan"] for st in (
                                               *_remove_steps(i, p["reason_id"]), ("fill", "#comment-form textarea", f"Repost of /posts/{o}"),
                                               ("click", button("Post comment")), SUBMIT_OK)]])
_register("forum.v3.repost_cleanup", 8, "lookup; rules + forum listing page 1; its other pages (titles); the candidates' "
          "pages (dates, status); one remove replay per repost; one comment replay per repost; done",
          {"forum POST /api/mod/posts/{id}/remove", "forum POST /posts/{id}/comments"}, 47)


# ======================================================================================== 12. banned comments
def _ban_week(d, fid, days=7):
    """{comment id: comment} for the live comments in the forum that members banned now wrote in the `days` days before
    their ban, or None when a comment of theirs is within 6 hours of the window's start (a day-level reading differs)."""
    x = _x(d)
    out, week = {}, timedelta(days=days)
    if "by_author" not in x:
        x["by_author"] = {}
        for c in d["comments"]:
            x["by_author"].setdefault(c["author_id"], []).append(c)
    for (f, u), b in x["bans"].items():
        if f != fid or not _active(b):
            continue
        start = dt(b["created"])
        for c in x["by_author"].get(u, []):
            if x["post"][c["post_id"]]["forum_id"] != fid:
                continue
            t = dt(c["created"])
            if abs(t - (start - week)) < timedelta(hours=6):
                return None
            if start - week <= t < start and c["status"] != "removed":
                out[c["id"]] = c
    return out


@_v2("forum.v3.banned_comments", "mutate", "train", "own (v3: clean-up after bans, ban list x user comment history)",
     "Several members are banned from f/{forum} right now. For each of them, remove every comment they wrote in "
     "f/{forum} during the {days} days before their ban started. Comments that are already removed stay as they are.", "/", 110,
     targets="15-50 comments of 5-12 banned members; older comments, expired bans, other forums and removed comments as "
             "traps", version=3)
def _(d, r, feasible):
    x = _x(d)
    cands = [(fid, n, w) for fid in x["modded"] for n in (3, 5, 7) for w in [_ban_week(d, fid, n)] if w and 15 <= len(w) <= 50]
    fid, days, week = r.choice(cands)
    cs = sorted(week.values(), key=lambda c: c["id"])
    banned = {u for (f, u), b in x["bans"].items() if f == fid and _active(b)}
    older = [c["id"] for c in d["comments"] if c["author_id"] in banned and x["post"][c["post_id"]]["forum_id"] == fid
             and c["id"] not in week and c["status"] != "removed"]
    pages = sum(-(-sum(1 for c in d["comments"] if c["author_id"] == u) // 10) for u in banned)
    return {"forum": _fname(d, fid), "days": days, "plan": [(c["post_id"], c["id"]) for c in cs],
            "_b": 1 + 1 + 1 + (pages > len(banned)) + len(cs) + 1,
            "_g": G(True, [W("comments", c["id"], {"status": "removed"}) for c in cs],
                    side_add=[a for c in cs for a in _modlog_adds(fid, 1, comment_id=c["id"])],
                    distractor=[None, "comments", (older or [c["id"] for c in d["comments"] if c["author_id"] in banned
                                                             and x["post"][c["post_id"]]["forum_id"] != fid])[0],
                                {"status": "removed"}])}


_reg("forum.v3.banned_comments", lambda p: [("goto", f"/f/{p['forum']}/mod/bans"),
                                            *[st for pid, cid in p["plan"] for st in (("goto", _post_url(pid)),
                                                                                      ("api", f"#rm-comment-{cid}"))]])
_register("forum.v3.banned_comments", 6, "lookup; the ban list (ban dates); the banned members' comment pages (dates, "
          "forums); one remove replay per comment; done", {"forum POST /api/mod/comments/{id}/remove"}, 55)


# ========================================================================================= 13. Regular flair
@_v2("forum.v3.regular_flair", "mutate", "test", "own (v3: user flair synced to the flair guide's Regular rule)",
     "Bring the \"Regular\" user flairs in f/{forum} in line with the flair guide in the forum's wiki.", "/", 68,
     targets="12-25 flair changes (adds and removals); young accounts, past bans, custom flairs, removed posts and "
             "moderators as traps", version=3)
def _(d, r, feasible):
    x = _x(d)
    now = dt(SITE_NOW)
    age = {u["id"]: (now - dt(u["joined"])).total_seconds() / 86400 for u in d["users"] if u.get("joined")}
    cands = []
    for fid in x["modded"]:
        k = regular_k(fid)
        n = Counter(p["author_id"] for p in d["posts"] if p["forum_id"] == fid and p["status"] != "removed")
        banned = {e["target_id"] for e in x["log"][fid] if e["action"] == "ban user"} | \
                 {u for (f, u) in x["bans"] if f == fid}
        fl = {u: t for (f, u), t in x["uflair"].items() if f == fid}
        counted = [u for u in n if n[u] >= k and u not in x["mods"][fid]]
        if any(REGULAR_AGE - 1 <= age.get(u, 1e9) < REGULAR_AGE + 1 for u in counted):
            continue  # no account within a day of the age limit
        q = {u for u in counted if age.get(u, 1e9) >= REGULAR_AGE and u not in banned}
        add = sorted(u for u in q if u not in fl)
        drop = sorted(u for u, t in fl.items() if t == "Regular" and u not in q)
        if 12 <= len(add) + len(drop) <= 25:
            cands.append((fid, k, add, drop))
    fid, k, add, drop = r.choice(cands)
    pages = -(-sum(1 for p in d["posts"] if p["forum_id"] == fid) // 10)
    return {"forum": _fname(d, fid), "set": [(x["uname"][u], "Regular") for u in add] + [(x["uname"][u], "") for u in drop],
            "_b": 1 + 1 + (pages > 1) + -(-len(add + drop) // 5) + len(add) + len(drop) + 1,
            "_g": G(True, [W("user_flairs", [fid, u], {"text": "Regular"}) for u in add] + [W("user_flairs", [fid, u], None) for u in drop],
                    side_add=[a for u in add + drop for a in _modlog_adds(fid, action="user flair", target_id=u)],
                    distractor=[None, "user_flairs", [fid, next(u for (f, u), t in x["uflair"].items() if f == fid and t != "Regular")],
                                {"text": "Regular"}])}


_reg("forum.v3.regular_flair", lambda p: [("goto", f"/f/{p['forum']}/wiki/flair-guide"), ("goto", f"/f/{p['forum']}"),
                                          *[st for u, t in p["set"] for st in (
                                              ("goto", f"/f/{p['forum']}/mod/flair"), ("fill", "#uflair-username", u),
                                              ("fill", "#uflair-text", t), ("api", "#uflair-save"))]])
_register("forum.v3.regular_flair", 7, "lookup; flair guide + flair list + forum listing page 1 (moderators); its other "
          "pages (authors, removed tags) + the ban entries of the moderation log; candidates' profiles (join dates); one "
          "flair replay per change; done", {"forum POST /api/mod/forums/{id}/user-flair"}, 34)


# ==================================================================================== 14. rule breakers (count)
@_v2("forum.v3.rule_breakers_count", "retrieve", "train", "own (v3: rules applied to every recent post, a count)",
     "How many posts in f/{forum} submitted on or after {since} are still up (not removed) even though they break at "
     "least one of the forum's rules?", "/", 58, answer_type="number",
     targets="a count of 15-40 over up to 240 posts; near misses and removed posts as traps", version=3)
def _(d, r, feasible):
    x = _x(d)
    cands = []
    for fid in x["modded"]:
        for k in range(8, 27):
            ps = [p for p in x["by_forum"][fid] if _day(p) >= k]
            n = sum(1 for p in ps if p["status"] != "removed" and x["broken"][p["id"]])
            if 15 <= n <= 40 and len(ps) <= 240:
                cands.append((fid, k, n, len(ps)))
    fid, k, n, m = r.choice(cands)
    return {"forum": _fname(d, fid), "since": _on(k), "_b": 1 + 1 + 1 + -(-m // 5) // 2 + 1 + 1,
            "_g": G(True, answer=n, answer_type="number")}


_reg("forum.v3.rule_breakers_count", lambda p: [("goto", f"/f/{p['forum']}/rules"), ("goto", f"/f/{p['forum']}"),
                                                ("answer", str(p["_g"]["answer"]))])
_register("forum.v3.rule_breakers_count", 7, "lookup; rules + forum listing page 1; its other pages; the recent posts' "
          "pages (bodies, dates, flair) + authors' profiles; python for the count; done", set(), 29)

assert len(IDS) == 14
