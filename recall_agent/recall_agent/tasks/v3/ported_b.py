"""DéjàWeb v3: templates adapted from ideas in existing web-agent benchmarks (see ops/audit/tasks/LOOP_BRIEF.md). No site code here: uses existing v2+v3 site data and routes.

Module ported_b: task TYPES from WorkArena / WorkArena++ (ServiceNow-style list filtering with compound conditions,
request processing by stated rules, workload balancing) and TheAgentCompany (HR attendance checks, PM chores), rebuilt on
our own sites from the rows and routes v2 + v3 already have. Template ids `<site>.v3.pb_<name>`."""
from __future__ import annotations

from collections import Counter
from datetime import date
from itertools import combinations

from ..oracle import SUBMIT_OK
from ..v2 import ENDPOINTS, IDEAL_TURNS, V3, A, G, S, W, _and, _reg, _v2
from .forge import _ctx as _fctx

PB: list[str] = []
SRC = "DéjàWeb v3 ported_b (idea: {}; own wording and data)"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]


def _register(tid, ideal, plan, endpoints):
    PB.append(tid)
    IDEAL_TURNS[tid] = (ideal, plan)
    V3[tid].update(ideal_turns=ideal, plan=plan, tier="hard")
    ENDPOINTS[tid] = set(endpoints)


def _day(iso: str) -> str:
    x = date.fromisoformat(iso)
    return f"{MONTHS[x.month - 1]} {x.day}, {x.year}"


def _ceil5(n: int) -> int:
    """Read rounds for n detail pages a browser-only agent opens five per turn."""
    return -(-n // 5)


def _pick(r, combos, tid):
    """A random candidate of the best quality: combos = [(quality, candidate)]."""
    if not combos:
        raise RuntimeError(f"{tid}: no instance on this seed")
    best = max(q for q, _ in combos)
    return r.choice([c for q, c in combos if q == best])


# ==================================================================== 1. forge: workload rebalancing (WorkArena++)
def rebalance_plan(c, pid, me=1):
    """[(issue, new assignee id)] in issue-number order, greedy on the live open-issue counts, plus the pool."""
    team, user = c["team"].get(pid, {}), c["user"]
    opn = [i for i in c["issues"][pid] if i["state"] == "open"]

    def stuck(i):
        a = i["assignee_id"]
        return a is not None and (a not in team or team[a]["role"] in ("Guest", "Reporter") or user[a]["state"] == "blocked")
    pool = sorted((u for u, m in team.items() if m["role"] in ("Developer", "Maintainer") and u != me
                   and user[u]["state"] == "active" and not user[u]["external"]), key=lambda u: c["un"][u])
    load = Counter(i["assignee_id"] for i in opn if i["assignee_id"] is not None)
    out = []
    for i in sorted((i for i in opn if stuck(i)), key=lambda i: i["number"]):
        if not pool:
            return [], pool
        u = min(pool, key=lambda u: (load[u], c["un"][u]))
        out.append((i, u))
        load[u] += 1
    return out, pool


def _naive(c, pid, pool, plan):
    """What a static (non-updating) assignment gives: every issue to the initially least-loaded person."""
    opn = [i for i in c["issues"][pid] if i["state"] == "open"]
    load = Counter(i["assignee_id"] for i in opn if i["assignee_id"] is not None)
    u = min(pool, key=lambda u: (load[u], c["un"][u]))
    return [(i, u) for i, _ in plan]


REB_MAX, REB_BUDGET = 48, 110


def _reb_turns(repos: int, moves: int) -> int:
    """Browser-only turns: per repo the members page and the open list, one turn per reassignment, done."""
    return 2 * repos + moves + 1


@_v2("forge.v3.pb_rebalance", "mutate", "train", SRC.format("WorkArena++ workload balancing"),
     "Some open issues of the {repos_text} repos are still assigned to people who can't work on them: blocked accounts, "
     "people who are no longer members of that repo, and members with only Guest or Reporter access. Reassign each of "
     "these issues to a Developer or Maintainer of the same repo: within each repo, go in order of issue number and give "
     "each issue to the one who has the fewest open issues in that repo at that moment (counting the ones you have already "
     "handed over). Only members whose role is Developer or Maintainer can take issues (the Owner doesn't count), and "
     "never give an issue to me, to an external account or to a blocked account; on a tie, pick the alphabetically first "
     "username.", "/", REB_BUDGET, version=3,
     targets="15-48 stuck open issues over 2-3 repos, each to its repo's greedy least-loaded active internal "
             "Developer/Maintainer (counts update as you go); twins (same-name Reporter accounts), external and blocked "
             "developers, and me are not candidates")
def _(d, r, feasible):
    c = _fctx(d)
    per = {}
    for pid in range(1, 15):
        if c["team"].get(pid, {}).get(1, {}).get("role") not in ("Owner", "Maintainer"):
            continue
        plan, pool = rebalance_plan(c, pid)
        if len(plan) < 3 or len(pool) < 2:
            continue
        spread = len({u for _, u in plan}) >= 2
        static = _naive(c, pid, pool, plan) != plan
        excluded = [u for u, m in c["team"][pid].items() if m["role"] in ("Developer", "Maintainer") and u not in pool]
        per[pid] = (len(plan), spread + static + bool(excluded))
    combos = []
    for k in (2, 3):
        for pids in combinations(sorted(per), k):
            n = sum(per[q][0] for q in pids)
            if 15 <= n <= REB_MAX and _reb_turns(len(pids), n) * 2 <= REB_BUDGET:
                combos.append((sum(per[q][1] for q in pids) + 2 * (k == 3) + 3 * (18 <= n <= 40), pids))
    pids = _pick(r, combos, "forge.v3.pb_rebalance")
    repos, want, side = [], [], []
    for pid in pids:
        plan, pool = rebalance_plan(c, pid)
        repos.append({"repo": c["pname"][pid], "project_id": pid, "moves": [[i["number"], c["un"][u]] for i, u in plan]})
        want += [W("issues", i["id"], {"assignee_id": u}) for i, u in plan]
        side += [S("issues", i["id"], ["lock_version"]) for i, _ in plan]
    pid = pids[0]
    plan, pool = rebalance_plan(c, pid)
    keep = [i for i in c["issues"][pid] if i["state"] == "open" and i["assignee_id"] in pool]
    dis = keep[0] if keep else plan[0][0]
    other = next(u for u in pool if u != dis["assignee_id"])
    return {"repos_text": _and(q["repo"] for q in repos), "repos": repos,
            "_g": G(feasible, want, side=side, distractor=[None, "issues", dis["id"], {"assignee_id": other}])}


_reg("forge.v3.pb_rebalance", lambda p: [
    st for q in p["repos"] for st in (
        ("goto", f"/projects/{q['project_id']}/members"), ("goto", f"/projects/{q['project_id']}/issues?state=open&per_page=100"),
        *[x for n, who in q["moves"] for x in (
            ("goto", f"/projects/{q['project_id']}/issues/{n}"), ("select", "#assignee-select", who), ("api", "#assign-btn"))])])
_register("forge.v3.pb_rebalance", 6, "lookup; per repo the members page + open issue list (100 per page); then one "
          "assignee replay per issue (scripted loop over 15-48), in issue order per repo; done",
          ["forge POST /api/projects/{id}/issues/{id}/assignee", "forge POST /projects/{id}/issues/bulk_update"])


# ==================================================================== 2. forge: low-hours check (TheAgentCompany HR attendance)
def logged(d, c, pids, month, gross=False):
    iss = {i["id"] for pid in pids for i in c["issues"][pid]}
    out = Counter()
    for t in d["timelogs"]:
        if t["issue_id"] in iss and t["spent_on"][:7] == f"2026-{month:02d}" and (t["seconds"] > 0 or not gross):
            out[t["user_id"]] += t["seconds"]
    return out


def _hours_pages(d, c, pids):
    """Issue pages (repo id, number) that carry time logs, in the given repos."""
    return sorted({(c["issue"][t["issue_id"]]["project_id"], c["issue"][t["issue_id"]]["number"]) for t in d["timelogs"]
                   if c["issue"][t["issue_id"]]["project_id"] in pids})


def _hours_turns(repos: int, pages: int) -> int:
    """Browser-only turns: per repo the members page and the issue list (100 per page, all states), the issue pages
    five per turn, done."""
    return 2 * repos + _ceil5(pages) + 1


HRS_BUDGET = 76


@_v2("forge.v3.pb_low_hours", "retrieve", "test", SRC.format("TheAgentCompany HR attendance check"),
     "Who logged less than {h} hours in total on issues of the {repos_text} repos in {month_name} 2026, net of any time "
     "they removed? Check everyone whose role is Developer or Maintainer in at least one of these three repos (even if "
     "they own another of them), including external and blocked accounts (someone who logged nothing logged 0 hours), "
     "and count their time on all three repos' issues together. People who are only Owners, Guests or Reporters there "
     "don't count, and leave me out. List their usernames.", "/", HRS_BUDGET, version=3, answer_type="set",
     targets="3-10 of 10-20 Developers/Maintainers over 3 repos; logs only on ~135 issue pages; time on a repo where the "
             "person is only a Reporter still counts; negative corrections, members with no logs, same-name Reporter "
             "twins, Guests/Reporters and neighbouring months")
def _(d, r, feasible):
    c = _fctx(d)
    combos = []
    for pids in combinations((11, 12, 13, 14), 3):
        roles = {}
        for pid in pids:
            for u, m in c["team"][pid].items():
                roles.setdefault(u, set()).add(m["role"])
        pool = [u for u, rs in roles.items() if rs & {"Developer", "Maintainer"} and u != 1]
        if _hours_turns(3, len(_hours_pages(d, c, pids))) * 2 > HRS_BUDGET:
            continue
        twins = any(v != u and c["user"][v]["name"] == c["user"][u]["name"] for u in pool for v in roles)
        side = [u for u in pool if any(c["team"][q].get(u, {}).get("role") in ("Guest", "Reporter") for q in pids)]
        for month in range(7, 12):
            got, pos = logged(d, c, pids, month), logged(d, c, pids, month, gross=True)
            dev = {u: sum(logged(d, c, [q], month)[u] for q in pids
                          if c["team"][q].get(u, {}).get("role") in ("Developer", "Maintainer")) for u in pool}
            neg = got != pos
            for h in range(2, 25):
                ans = sorted(c["un"][u] for u in pool if got[u] < h * 3600)
                if not 3 <= len(ans) <= min(10, len(pool) - 3):
                    continue
                zero = any(got[u] == 0 for u in pool)
                gross = sorted(c["un"][u] for u in pool if pos[u] < h * 3600)
                split = sorted(c["un"][u] for u in pool if dev[u] < h * 3600) != ans  # only Dev/Maint repos: wrong
                low = [u for u in roles if u not in pool and u != 1 and got[u] < h * 3600]
                combos.append((zero + twins + (gross != ans) + bool(low) + neg + 2 * split + bool(side), (pids, month, h, ans)))
    pids, month, h, ans = _pick(r, combos, "forge.v3.pb_low_hours")
    return {"repos_text": _and(c["pname"][q] for q in pids), "project_ids": list(pids), "month_name": MONTHS[month - 1],
            "h": h, "pages": [list(x) for x in _hours_pages(d, c, pids)],
            "_g": G(feasible, answer=ans, answer_type="set", universe=[None, "SELECT username FROM users"])}


_reg("forge.v3.pb_low_hours", lambda p: [
    *[("goto", f"/projects/{q}/members") for q in p["project_ids"]],
    *[("goto", f"/projects/{q}/issues/{n}") for q, n in p["pages"]], ("answer", ", ".join(p["_g"]["answer"]))])
_register("forge.v3.pb_low_hours", 6, "lookup; the 3 repos' members pages + issue lists (100 per page, all states); "
          "every issue's time tracking by a scripted loop over ~135 issue pages (or the time-log API if found); done "
          "with the set", [])


# ==================================================================== 3. shop: process return requests by rules (WorkArena++)
_RET: dict = {}


def _ret_rows(d):
    """[(pending return, order, age in days, first request for its line?, shares its date with another request?)]."""
    hit = _RET.get(id(d))
    if hit and hit[0] is d:
        return hit[1]
    orders = {o["id"]: o for o in d["orders"]}
    first = {}
    for x in sorted(d["returns"], key=lambda x: (x["requested"], x["id"])):
        first.setdefault((x["order_id"], x["product_id"]), x["id"])
    same_day = Counter((x["order_id"], x["product_id"], x["requested"]) for x in d["returns"])
    rows = []
    for x in d["returns"]:
        if x["status"] == "pending":
            o = orders[x["order_id"]]
            rows.append((x, o, (date.fromisoformat(x["requested"]) - date.fromisoformat(o["created"])).days,
                         first[(x["order_id"], x["product_id"])] == x["id"],
                         same_day[(x["order_id"], x["product_id"], x["requested"])] > 1))
    _RET.clear()
    _RET[id(d)] = (d, rows)
    return rows


def return_decisions(d, lo, hi, k):
    """{return id: 'approved'|'rejected'} for the pending requests requested in [lo, hi], and which rule decided each."""
    out, why = {}, {}
    for x, o, age, is_first, same_day in _ret_rows(d):
        if not lo <= x["requested"] <= hi:
            continue
        if same_day:  # "first request" undefined: no instance
            return {}, {}
        if o["status"] != "complete":
            out[x["id"]], why[x["id"]] = "rejected", "status"
        elif not is_first:
            out[x["id"]], why[x["id"]] = "rejected", "dup"
        elif age in (k, k + 1) and x["reason"] != "Damaged on arrival":  # "within k days" read inclusively or not
            return {}, {}
        elif age > k and x["reason"] != "Damaged on arrival":
            out[x["id"]], why[x["id"]] = "rejected", "late"
        else:
            out[x["id"]], why[x["id"]] = "approved", "late-damaged" if age > k else "ok"
    return out, why


RET_MAX, RET_BUDGET = 30, 84


def _ret_turns(n: int) -> int:
    """Browser-only turns: the returns list (all statuses, ~16 pages) five pages per turn, the n orders' pages five per
    turn, one turn per decision, done."""
    return 4 + _ceil5(n) + n + 1


@_v2("shop.v3.pb_return_requests", "mutate", "train", SRC.format("WorkArena++ request processing by rules"),
     "Process the pending return requests that were requested from {lo} through {hi}. Approve a request only if its order "
     "is complete, it was requested within {k} days of the order date (damaged-on-arrival requests are exempt from that "
     "time limit), and it is the first return request ever made for that product on that order; reject every other one. "
     "Leave requests outside those dates alone.", "/admin", RET_BUDGET, version=3,
     targets="18-30 pending returns (of ~40) decided by 3 rules with an exception; earlier requests for the same line may "
             "be outside the window or already decided; requests just outside the date range stay pending; no request "
             "sits on the day-k boundary")
def _(d, r, feasible):
    reqs = sorted({x["requested"] for x, *_ in _ret_rows(d)})
    combos = []
    for a in range(len(reqs)):
        for b in range(a + 1, len(reqs)):
            lo, hi = reqs[a], reqs[b]
            for k in (21, 30, 45):
                dec, why = return_decisions(d, lo, hi, k)
                if not 18 <= len(dec) <= RET_MAX:
                    continue
                kinds = set(why.values())
                n_app = sum(v == "approved" for v in dec.values())
                if n_app < 4 or len(dec) - n_app < 4:
                    continue
                outside = a > 0 or b + 1 < len(reqs)  # some pending request falls outside the window
                combos.append((len(kinds & {"status", "dup", "late", "late-damaged"}) + outside + 2 * (20 <= len(dec) <= 28),
                               (lo, hi, k)))
    lo, hi, k = _pick(r, combos, "shop.v3.pb_return_requests")
    dec, why = return_decisions(d, lo, hi, k)
    outside = [x for x in d["returns"] if x["status"] == "pending" and not lo <= x["requested"] <= hi]
    dis = outside[0]["id"] if outside else next(iter(dec))
    return {"lo": lo, "hi": hi, "k": k, "decisions": sorted([rid, st] for rid, st in dec.items()), "why": why,
            "_g": G(feasible, [W("returns", rid, {"status": st}) for rid, st in sorted(dec.items())],
                    side=[S("returns", rid, ["note"]) for rid in dec],
                    distractor=[None, "returns", dis, {"status": "rejected" if outside else
                                                        ("approved" if dec[dis] == "rejected" else "rejected")}])}


_reg("shop.v3.pb_return_requests", lambda p: [
    ("goto", "/admin/returns?status=pending"),
    *[st for rid, status in p["decisions"] for st in (
        ("goto", f"/admin/returns/{rid}"), ("click", "#order-link"), ("goto", f"/admin/returns/{rid}"),
        *([("click", "#approve-btn"), SUBMIT_OK] if status == "approved" else
          [("fill", "input[name=note]", "Does not meet the return rules"), ("click", "#reject-btn"), SUBMIT_OK]))]])
_register("shop.v3.pb_return_requests", 6, "lookup; returns list (all pages, all statuses: earlier requests); the 18-30 "
          "orders' pages (status, date) by a scripted loop; one approve/reject replay per request in a loop; done",
          ["shop POST /admin/returns/{id}/approve", "shop POST /admin/returns/{id}/reject"])


# ==================================================================== 4. forge: sprint planning with capacity (WorkArena++)
PRIO = {"priority::high": 0, "priority::medium": 1, "priority::low": 2}


def sprint_plan(c, d, pid, cap):
    """[(issue, milestone)] for the unscheduled open issues (not blocked / done), by priority then number; greedy fill."""
    ms = sorted((m for m in d["milestones"] if m["project_id"] == pid and m["state"] == "active"), key=lambda m: (m["due_date"], m["id"]))
    load = Counter(i["milestone_id"] for i in c["issues"][pid] if i["state"] == "open" and i["milestone_id"])
    todo = [i for i in c["issues"][pid] if i["state"] == "open" and not i["milestone_id"]
            and not {"workflow::blocked", "workflow::done"} & c["ilabels"].get(i["id"], set())]

    def prio(i):
        return min([PRIO[x] for x in c["ilabels"].get(i["id"], ()) if x in PRIO] or [3])
    out = []
    for i in sorted(todo, key=lambda i: (prio(i), i["number"])):
        m = next((m for m in ms if load[m["id"]] < cap), None)
        if m:
            out.append((i, m))
            load[m["id"]] += 1
    return out, todo


SPR_MAX, SPR_BUDGET = 40, 100


def _sprint_turns(repos: int, moves: int, groups: int) -> int:
    """Browser-only turns: per repo the milestones page, the open list and its milestone filters (one round), one tick
    per issue, then a milestone pick + submit per bulk update, done."""
    return 2 * repos + moves + 2 * groups + 1


@_v2("forge.v3.pb_sprint_plan", "mutate", "train", SRC.format("WorkArena++ planning under capacity"),
     "Schedule the open issues of the {repos_text} repos that have no milestone yet, except those labeled "
     "workflow::blocked or workflow::done. Do each repo separately with its own milestones: go through its issues by "
     "priority (priority::high first, then priority::medium, then priority::low, then issues with no priority label; within "
     "a priority by issue number) and put each one into the repo's active milestone with the earliest due date that has "
     "fewer than {cap} open issues at that moment, counting the ones you have already added. If no milestone has room, "
     "leave the issue unscheduled.", "/", SPR_BUDGET, version=3,
     targets="15-40 unscheduled issues over 3 repos filled greedily into each repo's 2+ active milestones; the milestones "
             "page counts closed issues too, a closed sprint milestone sits between active ones, blocked/done issues stay "
             "out")
def _(d, r, feasible):
    c = _fctx(d)
    combos = []
    for cap in range(8, 24):
        per = {}
        for pid in (11, 12, 13, 14):
            plan, todo = sprint_plan(c, d, pid, cap)
            if not plan:
                continue
            used = len({m["id"] for _, m in plan})
            full = len(plan) < len(todo)
            allcnt = Counter(i["milestone_id"] for i in c["issues"][pid] if i["milestone_id"])
            opn = Counter(i["milestone_id"] for i in c["issues"][pid] if i["state"] == "open" and i["milestone_id"])
            stale = any(allcnt[m["id"]] >= cap > opn[m["id"]] for _, m in plan)  # the page's count says full, it is not
            per[pid] = (len(plan), used, (used >= 2) + full + 2 * stale)
        for pids in combinations(sorted(per), 3):
            n = sum(per[q][0] for q in pids)
            if 15 <= n <= SPR_MAX and _sprint_turns(3, n, sum(per[q][1] for q in pids)) * 2 <= SPR_BUDGET:
                combos.append((sum(per[q][2] for q in pids) + 3 * (n >= 18), (pids, cap)))
    pids, cap = _pick(r, combos, "forge.v3.pb_sprint_plan")
    repos, want, side = [], [], []
    for pid in pids:
        plan, todo = sprint_plan(c, d, pid, cap)
        repos.append({"repo": c["pname"][pid], "project_id": pid, "moves": [[i["number"], m["title"]] for i, m in plan]})
        want += [W("issues", i["id"], {"milestone_id": m["id"]}) for i, m in plan]
        side += [S("issues", i["id"], ["lock_version"]) for i, _ in plan]
    pid = pids[0]
    plan, todo = sprint_plan(c, d, pid, cap)
    left = [i for i in todo if i not in [x for x, _ in plan]]
    blocked = [i for i in c["issues"][pid] if i["state"] == "open" and not i["milestone_id"] and i not in todo]
    dis = (left or blocked or [plan[0][0]])[0]
    mid = plan[0][1]["id"] if dis is not plan[0][0] else \
        next(m["id"] for m in d["milestones"] if m["project_id"] == pid and m["id"] != plan[0][1]["id"])
    return {"repos_text": _and(q["repo"] for q in repos), "repos": repos, "cap": cap,
            "_g": G(feasible, want, side=side, distractor=[None, "issues", dis["id"], {"milestone_id": mid}])}


def _sprint_oracle(p):
    steps = []
    for q in p["repos"]:
        pid = q["project_id"]
        steps += [("goto", f"/projects/{pid}/milestones"), ("goto", f"/projects/{pid}/issues?state=open&per_page=100")]
        by = {}
        for n, title in q["moves"]:
            by.setdefault(title, []).append(n)
        for title, nums in by.items():
            steps += [("goto", f"/projects/{pid}/issues?state=open&per_page=100"), *[("tap", f"#pick-{n}") for n in nums],
                      ("select", "#bulk-milestone", title), ("click", "#bulk-submit"), SUBMIT_OK]
    return steps


_reg("forge.v3.pb_sprint_plan", _sprint_oracle)
_register("forge.v3.pb_sprint_plan", 6, "lookup; per repo the milestones page + open issue list (100 per page) and its "
          "filter by milestone (open counts); the greedy fill computed in a script; one bulk update per milestone; "
          "done", ["forge POST /projects/{id}/issues/bulk_update"])


# ==================================================================== 5. network: one active application per candidate (WorkArena++ dedupe)
ACTIVE = ("Offer", "Interview", "Phone Screen", "Applied")


def dup_apps(d, roles):
    """Applications to Withdraw: for candidates active in 2+ of our open postings of these roles, all but the furthest
    along (tie: applied first, then lowest id). Returns (withdraw, keep)."""
    me = next(u for u in d["users"] if u["id"] == 1)
    co = next(x for x in d["companies"] if x["name"] == me["company"])
    jobs = {j["id"]: j for j in d["jobs"] if j["company_id"] == co["id"] and j["status"] == "open" and j["role"] in roles}
    by = {}
    for a in d["applications"]:
        if a["job_id"] in jobs and a["stage"] in ACTIVE:
            by.setdefault(a["user_id"], []).append(a)
    out, keep = [], []
    for u, xs in sorted(by.items()):
        if len({a["job_id"] for a in xs}) < 2:
            if len(xs) > 1:  # two active applications to one posting: the rule says nothing about it, no instance
                return None, None, jobs
            continue
        if len({a["job_id"] for a in xs}) < len(xs):
            return None, None, jobs
        xs = sorted(xs, key=lambda a: (ACTIVE.index(a["stage"]), a["created"], a["id"]))
        if (xs[0]["stage"], xs[0]["created"]) == (xs[1]["stage"], xs[1]["created"]):
            return None, None, jobs  # same stage, same day (dates have no time): the rule cannot pick one, no instance
        keep.append(xs[0])
        out += xs[1:]
    return out, keep, jobs


DUP_MAX, DUP_BUDGET = 32, 84


def _dup_turns(d, jobs, n: int) -> int:
    """Browser-only turns: the hiring list, every posting's applicant pages (10 per cursor page) five per turn, one turn
    per withdrawal, done."""
    apps = Counter(a["job_id"] for a in d["applications"] if a["job_id"] in jobs)
    return 1 + _ceil5(sum(max(1, -(-apps[j] // 10)) for j in jobs)) + n + 1


@_v2("network.v3.pb_dedupe_candidates", "mutate", "test", SRC.format("WorkArena++ duplicate-record cleanup"),
     "Clean up candidates who are in the running for more than one of our open {roles_text} postings (at any level, so "
     "Senior and Staff ones count too): anyone with an "
     "active application (Applied, Phone Screen, Interview or Offer) in two or more of these postings should stay only in "
     "the one where they are furthest along (Offer, then Interview, then Phone Screen, then Applied; on a tie, the one they "
     "applied to first). Move their other active applications in these postings to Withdrawn. Don't touch anything else.",
     "/hiring", DUP_BUDGET, version=3,
     targets="15-32 applications to Withdrawn over 3 roles' open postings (cursor-paged applicant lists, If-Match writes); "
             "rejected/withdrawn ones, closed postings and other roles do not count; ties by application date")
def _(d, r, feasible):
    me = next(u for u in d["users"] if u["id"] == 1)
    co = next(x for x in d["companies"] if x["name"] == me["company"])
    roles = sorted({j["role"] for j in d["jobs"] if j["company_id"] == co["id"] and j["status"] == "open"})
    combos = []
    for trio in combinations(roles, 3):
        out, keep, jobs = dup_apps(d, trio)
        if out is None or not 15 <= len(out) <= DUP_MAX or 2 * _dup_turns(d, jobs, len(out)) > DUP_BUDGET:
            continue
        cross = any(jobs[a["job_id"]]["role"] != jobs[k["job_id"]]["role"] for a in out for k in keep if a["user_id"] == k["user_id"])
        tie = any(a["stage"] == k["stage"] for a in out for k in keep if a["user_id"] == k["user_id"])
        later = any(a["created"] < k["created"] for a in out for k in keep if a["user_id"] == k["user_id"])
        combos.append((cross + tie + later + 2 * (len(out) <= 28), trio))
    trio = _pick(r, combos, "network.v3.pb_dedupe_candidates")
    out, keep, jobs = dup_apps(d, trio)
    return {"roles_text": _and(trio), "roles": list(trio), "ids": sorted(a["id"] for a in out), "jobs": sorted(jobs),
            "_g": G(feasible, [W("applications", a["id"], {"stage": "Withdrawn"}) for a in sorted(out, key=lambda a: a["id"])],
                    side=[S("applications", a["id"], ["version", "reason"]) for a in out],
                    distractor=[None, "applications", keep[0]["id"], {"stage": "Withdrawn"}])}


_reg("network.v3.pb_dedupe_candidates", lambda p: [
    ("goto", "/hiring"), *[("goto", f"/hiring/jobs/{j}") for j in p["jobs"]],
    *[st for a in p["ids"] for st in (("goto", f"/hiring/applications/{a}"), ("select", "#stage-select", "Withdrawn"),
                                       ("api", "#move-btn"))]])
_register("network.v3.pb_dedupe_candidates", 6, "lookup; the hiring list (open postings, roles); every posting's applicant "
          "list (all cursor pages) read by a scripted loop; one stage replay per application with If-Match, in a loop "
          "over 15-32; done",
          ["network POST /api/hiring/applications/{id}/stage"])


# ==================================================================== 6. shop: report-driven reorder (WorkArena++ dashboard -> action)
def reorder_plan(d, cats, k, since):
    """[(product, units sold, target stock)] for enabled products of `cats` below k with sales since `since`."""
    orders = {o["id"]: o for o in d["orders"]}
    sold = Counter()
    for it in d["order_items"]:
        o = orders[it["order_id"]]
        if o["status"] in ("processing", "complete") and o["created"] >= since:
            sold[it["product_id"]] += it["qty"]
    out = []
    for p in sorted(d["products"], key=lambda p: p["id"]):
        if p["category"] in cats and p["enabled"] and p["stock"] < k and sold[p["id"]]:
            out.append((p, sold[p["id"]], k + 2 * sold[p["id"]]))
    return out, sold


ORD_MAX, ORD_BUDGET = 36, 90


def _ord_turns(d, k, since, n: int) -> int:
    """Browser-only turns: the low-stock report (20 per page) and the ordered-products report since the date (20 per
    page), five pages per turn, one turn per adjustment, done."""
    low = sum(p["stock"] < k for p in d["products"])
    orders = {o["id"] for o in d["orders"] if o["created"] >= since}
    lines = sum(it["order_id"] in orders for it in d["order_items"])
    return _ceil5(-(-low // 20)) + _ceil5(-(-lines // 20)) + n + 1


@_v2("shop.v3.pb_reorder", "mutate", "train", SRC.format("WorkArena++ report-driven action"),
     "Reorder our {cats_text} products that are running low: every enabled product in those categories with fewer than "
     "{k} units in stock that sold at least one unit on processing or complete orders placed on or after {since_text} gets "
     "a stock adjustment that brings its stock up to {k} plus twice the units it sold in that period, with the reason "
     "\"{reason}\". Leave all other products alone.", "/admin", ORD_BUDGET, version=3,
     targets="18-36 stock adjustments over 2-3 categories; sales only from processing/complete orders since the date "
             "(pending, canceled and older orders do not count); disabled and unsold low-stock products and low-stock "
             "products of other categories stay")
def _(d, r, feasible):
    cats = sorted({p["category"] for p in d["products"]})
    orders = {o["id"]: o for o in d["orders"]}
    combos = []
    for n_cats in (2, 3):
        for cs in combinations(cats, n_cats):
            for k in (15, 20, 25, 30, 40):
                for m in range(6, 11):
                    since = f"2026-{m:02d}-01"
                    plan, sold = reorder_plan(d, cs, k, since)
                    if not 18 <= len(plan) <= ORD_MAX or 2 * _ord_turns(d, k, since, len(plan)) > ORD_BUDGET:
                        continue
                    low = [p for p in d["products"] if p["category"] in cs and p["stock"] < k]
                    disabled = any(not p["enabled"] and sold[p["id"]] for p in low)
                    unsold = any(p["enabled"] and not sold[p["id"]] for p in low)
                    ids = {p["id"] for p, _, _ in plan}
                    noisy = any(orders[it["order_id"]]["status"] in ("pending", "canceled") and orders[it["order_id"]]["created"] >= since
                                for it in d["order_items"] if it["product_id"] in ids)
                    other = bool(reorder_plan(d, [x for x in cats if x not in cs], k, since)[0])
                    combos.append((disabled + unsold + noisy + other + 2 * (20 <= len(plan) <= 32), (cs, k, since)))
    cs, k, since = _pick(r, combos, "shop.v3.pb_reorder")
    plan, sold = reorder_plan(d, cs, k, since)
    reason = f"Reorder {''.join(x[0] for x in cs).upper()}-{since[5:7]}{k}"
    low = [p for p in d["products"] if p["category"] in cs and p["stock"] < k and p["id"] not in {x["id"] for x, _, _ in plan}]
    dis = (low or [plan[0][0]])[0]
    return {"cats_text": _and(cs), "cats": list(cs), "k": k, "since": since, "since_text": _day(since), "reason": reason,
            "plan": [[p["id"], t - p["stock"]] for p, _, t in plan],
            "_g": G(feasible, [W("products", p["id"], {"stock": t}) for p, _, t in plan],
                    adds=[A("stock_adjustments", {"product_id": p["id"], "delta": t - p["stock"], "reason": reason}) for p, _, t in plan],
                    distractor=[None, "products", dis["id"], {"stock": dis["stock"] + (k if dis in low else 1)}])}


_reg("shop.v3.pb_reorder", lambda p: [
    ("goto", f"/admin/reports/low-stock?below={p['k']}"), ("goto", "/admin/reports/ordered"),
    *[st for pid, delta in p["plan"] for st in (
        ("goto", f"/admin/products/{pid}/pricing"), ("fill", "#adjust-form input[name=delta]", str(delta)),
        ("fill", "#adjust-form input[name=reason]", p["reason"]), ("click", "#adjust-form button"), SUBMIT_OK)]])
_register("shop.v3.pb_reorder", 6, "lookup; low-stock report (below k) + ordered-products report pages (status, date) "
          "read by a script; one stock-adjustment replay per product in a loop over 18-36; done",
          ["shop POST /admin/products/{id}/adjust-stock"])
