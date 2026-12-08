"""v3 hard candidates: network (LinkUp). See ops/audit/tasks/HARD_BRIEF.md and ops/audit/tasks/v3-network.md.

Fifteen templates over the v3 site data (sites/network/seed.extend_v3, pages in sites/network/app_v3.py): you are the
Head of Talent at your company (applicant screening, interview decisions, phone-screen booking, posting hand-over,
promotions, referral requests, referral bonus), a job seeker (Easy Apply), a group admin (requests, moderation), an
event host (waitlist), and a networker (endorsement requests, sent invitations, contacts, talent pools).
Every selection rule is stated on a site page (playbook, policy, rota, group rules, admission policy, job preferences)
or in the intent; every write goes through a mechanic real sites use (If-Match versions, session-bound form tokens,
quote-then-confirm, draft-then-submit, opaque cursors). Grading is v2's DB diff (tasks/v2.grade_v2) against the v3
template DB (grade.grade() routes version >= 2 to it; `grade` below is an alias).
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import date, timedelta

from ...sites.network.seed import BONUS, PROMO_RATES, TODAY3, YESNO_QUESTIONS
from ..oracle import SUBMIT_OK
from ..v2 import ENDPOINTS, IDEAL_TURNS, V3, A, G, S, W, _and, _reg, _v2, grade_v2

TODAY = TODAY3.isoformat()
NEEDS_DONE = ()  # no infeasible instances: every template's selection is non-empty by construction
IDS: list[str] = []


def _register(tid, ideal, plan, endpoints):
    IDS.append(tid)
    IDEAL_TURNS[tid] = (ideal, plan)
    V3[tid].update(ideal_turns=ideal, plan=plan, tier="v3")
    ENDPOINTS[tid] = set(endpoints)


grade = grade_v2  # grade.grade() routes version >= 2 to grade_v2, which diffs against the task version's template DB


# ------------------------------------------------------------------------------------------ shared data views
_CACHE: dict = {}


def _ctx(d) -> dict:
    """Per-seed lookups (the samplers run ~100x per instance on the same data)."""
    hit = _CACHE.get(id(d))
    if hit and hit[0] is d:
        return hit[1]
    users = {u["id"]: u for u in d["users"]}
    cos = {c["name"]: c for c in d["companies"]}
    co_by_id = {c["id"]: c for c in d["companies"]}
    me = users[1]
    my_co = cos[me["company"]]
    jobs = {j["id"]: j for j in d["jobs"]}
    conns = {c["b"] for c in d["connections"] if c["a"] == 1} | {c["a"] for c in d["connections"] if c["b"] == 1}
    x = {"users": users, "cos": cos, "co_by_id": co_by_id, "me": me, "my_co": my_co, "jobs": jobs, "conns": conns,
         "since": {c["user_id"]: c["since"] for c in d["connection_since"]},
         "prefs": {p["key"]: p["value"] for p in d["prefs"]},
         "apps": d["applications"], "exp": {}, "skills": {}, "recruiters": {r["user_id"]: r for r in d["recruiters"]},
         "open_co": sorted((j for j in d["jobs"] if j["company_id"] == my_co["id"] and j["status"] == "open"), key=lambda j: j["priority"])}
    for e in d["experience"]:
        x["exp"].setdefault(e["user_id"], []).append(e)
    for k in d["skills"]:
        x["skills"].setdefault(k["user_id"], []).append(k)
    names = Counter((j["title"], j["city"]) for j in x["open_co"])
    x["named"] = [j for j in x["open_co"] if names[(j["title"], j["city"])] == 1]  # postings a person can name unambiguously
    if len(_CACHE) > 64:
        _CACHE.clear()
    _CACHE[id(d)] = (d, x)
    return x


def _memo(d, key, fn):
    """fn() computed once per seed's data (candidate searches)."""
    m = _ctx(d).setdefault("_memo", {})
    if key not in m:
        m[key] = fn()
    return m[key]


def _role(u) -> str:
    return u["headline"].split(" at ")[0]


def _posting(j) -> str:
    return f"{j['title']} posting in {j['city']}" if j["city"] != "Remote" else f"remote {j['title']} posting"


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _fmt(x: date) -> str:
    return f"{x.strftime('%B')} {x.day}, {x.year}"


def _app_move(aid, stage, reason=""):
    return [("goto", f"/hiring/applications/{aid}"), ("select", "#stage-select", stage)] + \
        ([("select", "#reason-select", reason)] if reason else []) + [("api", "#move-btn")]


def _list_click(path, sel):
    """A form button on a paginated list (each submit redirects to page 1 of the list)."""
    return [("goto", path), ("seek", sel), ("click", sel), SUBMIT_OK]


# =========================================================================================== 1. Easy Apply
def _easy_targets(d, role, since):
    x = _ctx(d)
    p = x["prefs"]
    cities = p["cities"].split(",")
    recent = {x["jobs"][a["job_id"]]["company_id"] for a in x["apps"] if a["user_id"] == 1 and a["status"] == "submitted"
              and _d(a["created"]) >= TODAY3 - timedelta(days=90)}
    applied = {a["job_id"] for a in x["apps"] if a["user_id"] == 1 and a["status"] == "submitted"}
    out, traps, blocked = [], [], False
    for j in sorted(x["jobs"].values(), key=lambda j: j["id"]):
        if j["role"] != role or j["posted"] < since:
            continue
        fails = [j["status"] != "open", j["salary_max"] < int(p["min_salary"]), not j["sponsorship"],
                 j["workplace"] != "Remote" and j["city"] not in cities,
                 x["co_by_id"][j["company_id"]]["industry"] == p["blocked_industry"], j["company_id"] in recent]
        if j["company_id"] == x["my_co"]["id"]:
            blocked = blocked or not any(fails)  # a fitting job at your own employer: the prefs don't rule it out, skip
            continue
        if j["id"] in applied and not any(fails):
            blocked = True  # a fitting job you already applied to (long ago): ambiguous, skip such instances
        (traps if any(fails) else out).append(j)
    return out, traps, blocked


def _answers(d, j) -> str:
    p = _ctx(d)["prefs"]
    val = {"years_python": p["years_python"], "years_sql": p["years_sql"], "years_ml": p["years_ml"],
           "years_management": p["years_management"], "sponsorship": "Yes", "relocate": "No",
           "notice_weeks": p["notice_weeks"], "salary": p["min_salary"]}
    return json.dumps({k: val[k] for k in j["questions"].split(",") if k}, sort_keys=True)


def _easy_all(d, roles, since):
    """_easy_targets over one or two roles (a job seeker's search terms)."""
    ts, traps, blocked = [], [], False
    for role in roles:
        a, b, c = _easy_targets(d, role, since)
        ts, traps, blocked = ts + a, traps + b, blocked or c
    return sorted(ts, key=lambda j: j["id"]), sorted(traps, key=lambda j: j["id"]), blocked


EASY_PAIRS = [("Software Engineer", "Engineering Manager"), ("Data Scientist", "Software Engineer"), ("Product Manager", "Designer"),
              ("Sales Lead", "Account Executive"), ("Marketing Manager", "Sales Lead"), ("Product Manager", "Founder"),
              ("Recruiter", "Marketing Manager"), ("Data Scientist", "Product Manager")]


@_v2("network.v3.easy_apply", "mutate", "train", "v3 hard pool: job seeker Easy Apply against prose preferences (own wording)",
     'Apply with Easy Apply to every open {role} job on LinkUp posted on or after {since_text} that fits my job preferences '
     '(Jobs › Job preferences). Use my "{resume}" resume and answer the screening questions from my preferences.', "/", 44,
     targets="12-25 applications among 70-180 same-role jobs in the window (job board of ~830; scale: one draft + submit each)",
     version=3)
def _(d, r, feasible):
    x = _ctx(d)
    def search():
        out = []
        for roles in [(k,) for k in sorted({j["role"] for j in x["jobs"].values()})] + EASY_PAIRS:
            for k in range(0, 50, 3):
                since = (date(2026, 10, 1) + timedelta(days=k)).isoformat()
                ts, traps, blocked = _easy_all(d, roles, since)
                if 12 <= len(ts) <= 25 and len(traps) >= 8 and not blocked:
                    out.append((roles, since))
        return out
    cands = _memo(d, "easy", search)
    singles = [c for c in cands if len(c[0]) == 1]
    roles, since = r.choice(singles if singles and r.random() < 0.7 else cands)
    ts, traps, _ = _easy_all(d, roles, since)
    resume = r.choice(d["resumes"])["name"]
    drafts = {a["job_id"]: a["id"] for a in x["apps"] if a["user_id"] == 1 and a["status"] == "draft"}
    want, adds, side = [], [], []
    for j in ts:
        cols = {"status": "submitted", "answers": _answers(d, j), "resume": resume}
        if j["id"] in drafts:
            want.append(W("applications", drafts[j["id"]], cols))
            side.append(S("applications", drafts[j["id"]]))
        else:
            adds.append(A("applications", {"job_id": j["id"], "user_id": 1, **cols}))
    trap = traps[0]
    items = [{"job_id": j["id"], "questions": [k for k in j["questions"].split(",") if k],
              "answers": json.loads(_answers(d, j))} for j in ts]
    return {"role": " or ".join(roles), "roles": list(roles), "since": since, "since_text": _fmt(_d(since)), "resume": resume,
            "items": items, "job_ids": [j["id"] for j in ts], "trap_ids": [j["id"] for j in traps],
            "_g": G(True, want, adds=adds, side=side,
                    # Easy Apply opened on a job that then turns out not to fit leaves an unsubmitted draft: harmless
                    side_add=[A("applications", {"user_id": 1, "status": "draft"})] * (len(traps) + len(ts)),
                    distractor=[None, "applications", 999999, {"job_id": trap["id"], "user_id": 1, "status": "submitted",
                                                               "stage": "Applied", "answers": "{}", "resume": resume, "version": 2}])}


def _easy_oracle(p):
    steps = [("goto", "/jobs"), ("click", "#job-prefs"), ("goto", "/applications")]
    for it in p["items"]:
        steps += [("goto", f"/jobs/{it['job_id']}"), ("click", "#easy-apply"), ("select", "#resume", p["resume"])]
        for k in it["questions"]:
            steps.append(("select" if k in YESNO_QUESTIONS else "fill", f"#q-{k}", it["answers"][k]))
        steps += [("click", "#submit-application"), SUBMIT_OK]
    return steps


_reg("network.v3.easy_apply", _easy_oracle)
_register("network.v3.easy_apply", 8, "lookup; job preferences + My applications + page 1 of the role search; the other search "
          "pages (scripted); the candidate jobs' pages + their companies (industry); one start-draft replay per target; the draft pages (form "
          "token); one submit replay per target; done",
          {"network POST /jobs/{id}/apply", "network POST /applications/{id}/submit"})


# =========================================================================================== 2. screening
def _screen(a, j):
    if a["sponsorship"] and not j["sponsorship"]:
        return "Rejected", "Work authorization"
    short = j["years"] - a["years"]
    if short > 0 and not (a["source"] == "referral" and short <= 1):
        return "Rejected", "Experience"
    if a["salary"] > j["salary_max"] * 1.10:
        return "Rejected", "Compensation"
    return "Phone Screen", ""


def _stage_want(aid, stage, reason=""):
    return [W("applications", aid, {"stage": stage, "reason": reason})], [S("applications", aid, ["version"])]


def _scopes(x):
    """Recruiter scopes of our open postings: me, one teammate, two teammates (who covers whose postings)."""
    team = sorted(uid for uid in x["recruiters"] if uid != 1)
    return [(1,)] + [(u,) for u in team] + [(u, v) for i, u in enumerate(team) for v in team[i + 1:]]


def _scope_text(x, rids) -> str:
    if rids == (1,):
        return "the open postings I am the recruiter for"
    names = [x["users"][u]["name"] for u in rids]
    return f"the open postings {_and(names)} {'is' if len(names) == 1 else 'are'} the recruiter{'s' if len(names) > 1 else ''} for"


def _scope_jobs(x, rids):
    return [j for j in x["open_co"] if j["recruiter_id"] in rids]


@_v2("network.v3.screen_applicants", "mutate", "train", "v3 hard pool: ATS screening by a prose playbook (own wording)",
     "Screen every applicant in the Applied stage of {scope}, following our hiring playbook.", "/", 48,
     targets="20-50 Applied applicants over one or two recruiters' 4-12 postings (cursor-paged lists), each moved to Phone "
             "Screen or rejected with the playbook's reason; one If-Match write each",
     version=3)
def _(d, r, feasible):
    x = _ctx(d)
    def search():
        out = []
        for rids in _scopes(x):
            js = {j["id"]: j for j in _scope_jobs(x, rids)}
            apps = [a for a in x["apps"] if a["job_id"] in js and a["stage"] == "Applied"]
            dec = Counter(_screen(a, js[a["job_id"]]) for a in apps)
            if 20 <= len(apps) <= 50 and len({st for st, _ in dec}) == 2 and len(dec) >= 3:
                out.append(rids)
        return out
    rids = r.choice(_memo(d, "screen", search))
    js = {j["id"]: j for j in _scope_jobs(x, rids)}
    apps = sorted((a for a in x["apps"] if a["job_id"] in js and a["stage"] == "Applied"), key=lambda a: a["id"])
    want, side, items = [], [], []
    for a in apps:
        st, why = _screen(a, js[a["job_id"]])
        w, s_ = _stage_want(a["id"], st, why)
        want += w
        side += s_
        items.append({"id": a["id"], "stage": st, "reason": why})
    other = next(a for a in x["apps"] if a["stage"] == "Applied" and a["job_id"] not in js
                 and x["jobs"][a["job_id"]] in x["open_co"])  # another recruiter's applicant: out of scope
    return {"scope": _scope_text(x, rids), "recruiters": list(rids), "job_ids": sorted(js), "items": items,
            "_g": G(True, want, side=side, distractor=[None, "applications", other["id"], {"stage": "Phone Screen"}])}


_reg("network.v3.screen_applicants", lambda p: [("goto", "/hiring/playbook"), ("goto", "/hiring")]
     + [("goto", f"/hiring/jobs/{j}?stage=Applied") for j in p["job_ids"]]
     + [st for it in p["items"] for st in _app_move(it["id"], it["stage"], it["reason"])])
_register("network.v3.screen_applicants", 7, "lookup; playbook + the open postings list (recruiter per posting); the scoped "
          "postings (minimum years, range, sponsorship) + their Applied lists and next cursor pages; every applicant's detail "
          "(years, sponsorship, salary, source) and version, scripted; one stage replay per applicant with its If-Match "
          "version; done", {"network POST /api/hiring/applications/{id}/stage"})


# =========================================================================================== 3. interview decisions
def _decide(cards, panel=None, naive=False):
    """The playbook: submitted scorecards of the posting's panel only, each interviewer's newest one (naive: every
    submitted card, the pre-hardening reading)."""
    sub = [c for c in cards if c["submitted"]]
    if not naive:
        sub = [c for c in sub if c["interviewer_id"] in panel]
        last = {}
        for c in sorted(sub, key=lambda c: (c["created"], c["id"])):
            last[c["interviewer_id"]] = c
        sub = list(last.values())
    if any(c["recommendation"] == "Strong no" for c in sub):
        return "Rejected", "Interview"
    if len(sub) < 2:
        return None
    avg = sum(c["rating"] for c in sub) / len(sub)
    if avg >= 3.0:
        return "Offer", ""
    if avg < 2.5:
        return "Rejected", "Interview"
    return None


def _interview_plan(d, rids, naive=False):
    x = _ctx(d)
    cards = {}
    for c in d["scorecards"]:
        cards.setdefault(c["application_id"], []).append(c)
    js = {j["id"]: j for j in _scope_jobs(x, rids)}
    out = []
    for z in sorted((a for a in x["apps"] if a["job_id"] in js and a["stage"] == "Interview"), key=lambda a: a["id"]):
        panel = {int(v) for v in js[z["job_id"]]["panel"].split(",") if v}
        out.append((z, _decide(cards.get(z["id"], []), panel, naive=naive)))
    return out


@_v2("network.v3.interview_decisions", "mutate", "test", "v3 hard pool: post-interview decisions from scorecards (own wording)",
     "Make the post-interview decisions for the candidates in the Interview stage of {scope}, following our hiring "
     "playbook.", "/", 25,
     targets="15-45 Interview candidates over one or two recruiters' postings; 6-20 move (Offer / Rejected), 3+ stay; "
             "3+ decisions change if shadow / superseded / draft scorecards are counted", version=3)
def _(d, r, feasible):
    x = _ctx(d)
    def search():
        out = []
        for rids in _scopes(x):
            dec = _interview_plan(d, rids)
            naive = _interview_plan(d, rids, naive=True)
            moved = sum(v is not None for _, v in dec)
            if (15 <= len(dec) <= 45 and 6 <= moved <= 20 and len(dec) - moved >= 3
                    and sum(u != v for (_, u), (_, v) in zip(dec, naive)) >= 3):
                out.append(rids)
        return out
    rids = r.choice(_memo(d, "interview", search))
    want, side, items, stay = [], [], [], None
    for z, dec in _interview_plan(d, rids):
        if dec is None:
            stay = stay or z
            continue
        w, s_ = _stage_want(z["id"], *dec)
        want += w
        side += s_
        items.append({"id": z["id"], "stage": dec[0], "reason": dec[1]})
    return {"scope": _scope_text(x, rids), "recruiters": list(rids), "job_ids": sorted(j["id"] for j in _scope_jobs(x, rids)),
            "items": items, "stay_id": stay["id"],
            "_g": G(True, want, side=side, distractor=[None, "applications", stay["id"], {"stage": "Offer"}])}


_reg("network.v3.interview_decisions", lambda p: [("goto", "/hiring/playbook"), ("goto", "/hiring")]
     + [("goto", f"/hiring/jobs/{j}?stage=Interview") for j in p["job_ids"]]
     + [st for it in p["items"] for st in _app_move(it["id"], it["stage"], it["reason"])])
_register("network.v3.interview_decisions", 7, "lookup; playbook + the open postings list (recruiter, panel per posting); the "
          "scoped postings' Interview lists (cursor pages); every candidate's scorecards (submitted vs draft, panel vs "
          "shadow, newest per interviewer) and version, scripted; one stage replay per decided candidate with If-Match; done",
          {"network POST /api/hiring/applications/{id}/stage"})


# =========================================================================================== 4. phone-screen booking
def _book_plan(d, job_ids, tie=1, cap=2):
    """The playbook's booking order. tie=-1 orders same-day applications the other way round (a ranking the UI does not
    show: instances where it matters are skipped); cap=99 ignores the per-day cap (the naive plan)."""
    x = _ctx(d)
    users = x["users"]
    booked = {}
    for s in d["slots"]:
        if s["application_id"] is not None:
            k = (s["interviewer_id"], s["start"][:10])
            booked[k] = booked.get(k, 0) + 1
    free = [s for s in d["slots"] if s["application_id"] is None]
    apps = sorted((a for a in x["apps"] if a["job_id"] in job_ids and a["stage"] == "Phone Screen"),
                  key=lambda a: (a["created"], tie * a["id"]))
    plan, taken = [], set()
    for a in apps:
        panel = {int(v) for v in x["jobs"][a["job_id"]]["panel"].split(",") if v}
        opts = sorted((s for s in free if s["interviewer_id"] in panel and s["id"] not in taken
                       and booked.get((s["interviewer_id"], s["start"][:10]), 0) < cap),
                      key=lambda s: (s["start"], users[s["interviewer_id"]]["name"]))
        if opts:
            s = opts[0]
            taken.add(s["id"])
            booked[(s["interviewer_id"], s["start"][:10])] = booked.get((s["interviewer_id"], s["start"][:10]), 0) + 1
            plan.append((a["id"], s["id"]))
        else:
            plan.append((a["id"], None))
    return sorted(plan)


@_v2("network.v3.schedule_screens", "mutate", "train", "v3 hard pool: phone-screen booking under a per-day cap (own wording)",
     "Book phone screens for every candidate in the Phone Screen stage of {scope}, following the booking rules in our "
     "hiring playbook.", "/", 30,
     targets="10-30 Phone Screen candidates over one or two recruiters' postings (shared panels); 8+ bookings in "
             "application order; the per-day cap and earlier bookings push later ones, some stay unbooked", version=3)
def _(d, r, feasible):
    x = _ctx(d)
    def search():
        out = []
        for rids in _scopes(x):
            ids = {j["id"] for j in _scope_jobs(x, rids)}
            plan = _book_plan(d, ids)
            n = sum(s is not None for _, s in plan)
            if (10 <= len(plan) <= 30 and n >= 8 and plan == _book_plan(d, ids, tie=-1)
                    and sum(u != v for u, v in zip(plan, _book_plan(d, ids, cap=99))) >= 2):
                out.append(rids)
        return out
    rids = r.choice(_memo(d, "screens", search))
    js = _scope_jobs(x, rids)
    plan = _book_plan(d, {j["id"] for j in js})
    want = [W("slots", s, {"application_id": aid}) for aid, s in plan if s]
    side = [S("applications", aid, ["version"]) for aid, s in plan if s]
    used = {s for _, s in plan}
    panel = {int(v) for j in js for v in j["panel"].split(",") if v}
    free_naive = sorted((s for s in d["slots"] if s["application_id"] is None and s["interviewer_id"] in panel),
                        key=lambda s: s["start"])
    trap = next((s for s in free_naive if s["id"] not in used), free_naive[0])
    first = next(aid for aid, s in plan if s)
    return {"scope": _scope_text(x, rids), "recruiters": list(rids), "job_ids": sorted(j["id"] for j in js),
            "items": [{"id": aid, "slot": s} for aid, s in plan if s], "unbooked": [aid for aid, s in plan if not s],
            "_g": G(True, want, side=side, distractor=[None, "slots", trap["id"], {"application_id": first}])}


_reg("network.v3.schedule_screens", lambda p: [("goto", "/hiring/playbook"), ("goto", "/hiring"), ("goto", "/hiring/slots")]
     + [("goto", f"/hiring/jobs/{j}?stage=Phone%20Screen") for j in p["job_ids"]]
     + [st for it in p["items"] for st in (("goto", f"/hiring/applications/{it['id']}"), ("select", "#slot-select", str(it["slot"])),
                                            ("api", "#book-btn"))])
_register("network.v3.schedule_screens", 8, "lookup; playbook + the open postings list (recruiters, panels) + the scoped "
          "postings' Phone Screen lists (cursor pages); the interview calendar days (existing load per interviewer and day) "
          "+ the candidates' pages (application dates, versions); simulate the bookings in application order (cap per day); "
          "one booking replay per booked candidate with If-Match; done", {"network POST /api/hiring/applications/{id}/interview"})


# =========================================================================================== 5. posting hand-over
def _handover(d, out_id):
    x = _ctx(d)
    rec = x["recruiters"]
    load = Counter(j["recruiter_id"] for j in x["open_co"])
    offices = {r_["office"] for uid, r_ in rec.items() if uid != out_id}
    plan = []
    for j in sorted((j for j in x["open_co"] if j["recruiter_id"] == out_id), key=lambda j: j["priority"]):
        pool = [uid for uid, r_ in rec.items() if uid != out_id and (j["city"] not in offices or r_["office"] == j["city"])]
        pick = min(pool, key=lambda uid: (load[uid], rec[uid]["joined"]))
        load[pick] += 1
        plan.append((j["id"], pick))
    return plan


def _handover_naive(d, out_id):
    x = _ctx(d)
    rec = x["recruiters"]
    load = Counter(j["recruiter_id"] for j in x["open_co"])
    offices = {r_["office"] for uid, r_ in rec.items() if uid != out_id}
    return [(j["id"], min((uid for uid, r_ in rec.items() if uid != out_id and (j["city"] not in offices or r_["office"] == j["city"])),
                          key=lambda uid: (load[uid], rec[uid]["joined"])))
            for j in sorted((j for j in x["open_co"] if j["recruiter_id"] == out_id), key=lambda j: j["priority"])]


@_v2("network.v3.reassign_postings", "mutate", "train", "v3 hard pool: posting hand-over by a load-balancing rota (own wording)",
     "{name} is out from tomorrow. Hand over all of {first}'s open postings following the cover rota of our recruiting team.",
     "/", 14, targets="3-7 postings reassigned one at a time; each hand-over changes the next one's least-loaded recruiter",
     version=3)
def _(d, r, feasible):
    x = _ctx(d)
    outs = [uid for uid in x["recruiters"] if uid != 1 and sum(j["recruiter_id"] == uid for j in x["open_co"]) >= 3]
    # only hand-overs where the order matters (static loads give another answer) and 2+ recruiters receive postings:
    # a hand-over to the one other recruiter in the office is a trivial loop (Luna solved one, r4)
    best = [u for u in outs if _handover(d, u) != _handover_naive(d, u) and len({t for _, t in _handover(d, u)}) >= 2]
    best = best or [u for u in outs if len({t for _, t in _handover(d, u)}) >= 2] or outs
    out_id = r.choice(best)
    plan = _handover(d, out_id)
    u = x["users"][out_id]
    keep = next(j for j in x["open_co"] if j["recruiter_id"] != out_id)
    return {"name": u["name"], "first": u["name"].split()[0], "out_id": out_id, "items": [{"id": j, "to": t} for j, t in plan],
            "_g": G(True, [W("jobs", j, {"recruiter_id": t}) for j, t in plan], side=[S("jobs", j, ["version"]) for j, _ in plan],
                    distractor=[None, "jobs", keep["id"], {"recruiter_id": out_id if keep["recruiter_id"] != out_id else 1}])}


_reg("network.v3.reassign_postings", lambda p: [("goto", "/hiring/team"), ("goto", "/hiring")]
     + [st for it in p["items"] for st in (("goto", f"/hiring/jobs/{it['id']}"), ("select", "#recruiter-select", str(it["to"])),
                                            ("api", "#reassign-btn"))])
_register("network.v3.reassign_postings", 5, "lookup; team page (offices, joined, open counts) + the open postings list (pages); "
          "the out recruiter's postings (city, priority, version); one reassign replay per posting in priority order with "
          "If-Match; done", {"network POST /api/hiring/jobs/{id}/recruiter"})


# =========================================================================================== 6. promotions
def _promo_plan(d, k, days):
    x = _ctx(d)
    n_apps = Counter(a["job_id"] for a in x["apps"])
    left = d["v3_meta"][0]["promo_budget"] - sum(p["cost"] for p in d["promotions"] if p["created"].startswith(TODAY[:7]))
    plan, skipped, promoted = [], [], []
    for j in x["open_co"]:
        if n_apps[j["id"]] >= k:
            continue
        if j["promoted_until"] and j["promoted_until"] > TODAY:
            promoted.append(j)
            continue
        cost = days * PROMO_RATES[j["level"]]
        if cost <= left:
            plan.append((j, cost))
            left -= cost
        else:
            skipped.append(j)
    return plan, skipped, promoted


@_v2("network.v3.promote_postings", "mutate", "train", "v3 hard pool: job promotions within a budget, quote then confirm (own wording)",
     "Promote each of our open postings that has fewer than {k} applicants and is not already promoted, for {days} days "
     "each. Go in hiring-priority order and stay within this month's promotion budget: when a posting no longer fits the "
     "remaining budget, skip it and go on with the next one.", "/", 16,
     targets="3-7 promotions; 1+ posting skipped for budget before a cheaper later one fits", version=3)
def _(d, r, feasible):
    def search():
        out, order = [], _ctx(d)["open_co"]
        for k in range(5, 31):
            for days in (5, 7, 10, 14, 21, 30):
                plan, skipped, promoted = _promo_plan(d, k, days)
                if not (3 <= len(plan) <= 7 and skipped):
                    continue
                last = order.index(plan[-1][0])
                n_apps = Counter(a["job_id"] for a in _ctx(d)["apps"])
                # traps inside the stretch the budget covers: a skip for budget plus 2+ postings at/over k applicants or
                # already promoted, so promoting "the next ones in priority order" without the filters fails
                if (any(order.index(s) < last for s in skipped)
                        and sum(n_apps[j["id"]] >= k for j in order[:last]) + sum(order.index(j) < last for j in promoted) >= 2):
                    out.append((k, days))
        return out
    cands = _memo(d, "promo", search)
    k, days = r.choice(cands)
    plan, skipped, promoted = _promo_plan(d, k, days)
    until = (TODAY3 + timedelta(days=days)).isoformat()
    return {"k": k, "days": days, "items": [{"id": j["id"], "cost": c} for j, c in plan],
            "_g": G(True, [W("jobs", j["id"], {"promoted_until": until}) for j, _ in plan],
                    adds=[A("promotions", {"job_id": j["id"], "days": days, "cost": c}) for j, c in plan],
                    side=[S("jobs", j["id"], ["version"]) for j, _ in plan],
                    distractor=[None, "promotions", 999999, {"job_id": skipped[0]["id"], "days": days,
                                                             "cost": days * PROMO_RATES[skipped[0]["level"]], "created": TODAY}])}


_reg("network.v3.promote_postings", lambda p: [("goto", "/hiring/plan"), ("goto", "/hiring")]
     + [st for it in p["items"] for st in (("goto", f"/hiring/jobs/{it['id']}"), ("fill", "#promo-days", str(p["days"])),
                                            ("api", "#quote-btn"), ("api", "#confirm-promo"))])
_register("network.v3.promote_postings", 6, "lookup; budget page (remaining, daily rates) + page 1 of the open postings; its other "
          "page; one quote replay per posting in priority order (cost, quote id); one confirm replay per posting that fits; done",
          {"network POST /api/hiring/jobs/{id}/promotion/quote", "network POST /api/hiring/jobs/{id}/promotion"})


# =========================================================================================== 7. referral requests
def _referral_plan(d, since, tie=1):
    """tie=-1 handles same-day requests the other way round (the list shows dates only): instances where that changes
    an outcome are skipped."""
    x = _ctx(d)
    cutoff = (TODAY3 - timedelta(days=90)).isoformat()
    applied = {(a["job_id"], a["user_id"]) for a in x["apps"]}
    used = Counter(f["job_id"] for f in d["referrals"] if f["referrer_id"] == 1 and f["created"].startswith(TODAY[:7]))
    plan = []
    for q in sorted((q for q in d["referral_requests"] if q["created"] >= since and q["status"] == "pending"),
                    key=lambda q: (q["created"], tie * q["id"])):
        j = x["jobs"][q["job_id"]]
        why = ("not a connection" if q["from_id"] not in x["conns"] else
               "connected < 90 days" if x["since"].get(q["from_id"], TODAY) > cutoff else
               "closed" if j["status"] != "open" else "applied" if (j["id"], q["from_id"]) in applied else
               "quota" if used[j["id"]] >= 2 else "")
        if not why:
            used[j["id"]] += 1
        plan.append((q, why))
    return sorted(plan, key=lambda p: (p[0]["created"], p[0]["id"]))


@_v2("network.v3.referral_requests", "mutate", "train", "v3 hard pool: referral requests under a policy with a monthly quota (own wording)",
     "Handle the referral requests I received on or after {since_text}, following our referral policy.", "/", 62,
     targets="30-60 requests (paged list of ~140): 6+ referred, the rest declined (not a 90-day connection, closed "
             "posting, already applied, quota: popular postings run out of referrals this month)",
     version=3)
def _(d, r, feasible):
    def search():
        out = []
        for k in range(4, 31):
            since = (TODAY3 - timedelta(days=k)).isoformat()
            plan = _referral_plan(d, since)
            reasons = Counter(w for _, w in plan)
            if (30 <= len(plan) <= 60 and reasons[""] >= 6 and reasons["quota"] >= 2 and len(reasons) >= 5
                    and [w for _, w in plan] == [w for _, w in _referral_plan(d, since, tie=-1)]):
                out.append(since)
        return out
    cands = _memo(d, "referrals", search)
    since = r.choice(sorted(set(cands)))
    plan = _referral_plan(d, since)
    want, adds = [], []
    for q, why in plan:
        want.append(W("referral_requests", q["id"], {"status": "declined" if why else "referred"}))
        if not why:
            adds.append(A("referrals", {"job_id": q["job_id"], "candidate_id": q["from_id"], "referrer_id": 1}))
    old = next((q for q in d["referral_requests"] if q["created"] < since), None)
    dis = ([None, "referral_requests", old["id"], {"status": "declined"}] if old else
           [None, "referral_requests", next(q["id"] for q, w in plan if w), {"status": "referred"}])
    return {"since": since, "since_text": _fmt(_d(since)), "items": [{"id": q["id"], "refer": not w, "why": w} for q, w in plan],
            "_g": G(True, want, adds=adds, distractor=dis)}


_reg("network.v3.referral_requests", lambda p: [("goto", "/hiring/referral-policy"), ("goto", "/network")]
     + [st for it in p["items"] for st in _list_click("/referrals", f"#{'refer' if it['refer'] else 'decline'}-{it['id']}")])
_register("network.v3.referral_requests", 7, "lookup; policy + the requests list pages + My Network (connection dates); requesters' "
          "profiles, the postings (open?) and their applicant lists, your referrals this month; one refer/decline replay per "
          "request, oldest first (scripted); done", {"network POST /referrals/{id}/refer", "network POST /referrals/{id}/decline"})


# =========================================================================================== 8. referral bonus (retrieve)
def _bonus_borderline(d, lo, hi) -> bool:
    """A window hire whose 90 days end within 3 days of today (today is on every page; an off-by-one in date arithmetic
    should not decide the total), or who applied the same day the referral was made (none since the scale-up)."""
    x = _ctx(d)
    refs = {(f["job_id"], f["candidate_id"]): f for f in sorted(d["referrals"], key=lambda f: -f["id"])}
    for a in x["apps"]:
        if a["stage"] == "Hired" and lo <= a["start_date"] <= hi and a["source"] == "referral":
            f = refs.get((a["job_id"], a["user_id"]))
            due = _d(a["start_date"]) + timedelta(days=90)
            if abs((due - TODAY3).days) <= 3 or (f and f["created"] == a["created"]):
                return True
    return False


def _bonus(d, lo, hi):
    x = _ctx(d)
    my = x["my_co"]["name"]
    first_ref = {}
    for f in sorted(d["referrals"], key=lambda f: f["id"]):
        first_ref.setdefault((f["job_id"], f["candidate_id"]), f)
    total, rows = 0, []
    for a in x["apps"]:
        if a["stage"] != "Hired" or not (lo <= a["start_date"] <= hi):
            continue
        j = x["jobs"][a["job_id"]]
        f = first_ref.get((a["job_id"], a["user_id"])) if a["source"] == "referral" else None
        due = _d(a["start_date"]) + timedelta(days=90)
        why = ("not a referral" if f is None else "recruiter referred" if f["referrer_id"] == j["recruiter_id"] else
               "applied first" if a["created"] < f["created"] else "under 90 days" if due > TODAY3 else
               "left early" if a["end_date"] and _d(a["end_date"]) < due else "")
        amt = 0
        if not why:
            boomer = any(e["company"] == my and e["start"] < a["start_date"] for e in x["exp"].get(a["user_id"], []))
            amt = BONUS[j["level"]] // (2 if boomer else 1)
            why = "rehire" if boomer else "paid"
        total += amt
        rows.append((a["id"], why, amt))
    return total, rows


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


@_v2("network.v3.referral_bonus", "retrieve", "test", "v3 hard pool: referral bonus owed per a policy with exceptions (own wording)",
     "How much referral bonus do we owe in total, under our referral policy, for hires who started from {m1} through {m2} "
     "2026?", "/", 24, answer_type="number",
     targets="one total over 25-60 hires (paged Hires list, one page per hire + its posting); 3+ exception kinds "
             "(recruiter referral, applied first, under 90 days, left early, rehire)",
     version=3)
def _(d, r, feasible):
    def search():
        out = []
        for a in range(1, 12):
            for b in range(a + 1, 12):
                total, rows = _bonus(d, f"2026-{a:02d}-01", f"2026-{b:02d}-31")
                kinds = {w for _, w, _ in rows} - {"paid", "not a referral"}
                if total > 0 and 25 <= len(rows) <= 60 and len(kinds) >= 3 and not _bonus_borderline(d, f"2026-{a:02d}-01", f"2026-{b:02d}-31"):
                    out.append((a, b))
        return out
    cands = _memo(d, "bonus", search)
    a, b = r.choice(cands)
    lo, hi = f"2026-{a:02d}-01", f"2026-{b:02d}-31"
    total, rows = _bonus(d, lo, hi)
    return {"m1": MONTHS[a - 1], "m2": MONTHS[b - 1], "hire_ids": [i for i, _, _ in rows],
            "_g": G(True, answer=float(total), answer_type="number",
                    distractor=[None, "referrals", 999999, {"job_id": 1, "candidate_id": 2, "referrer_id": 1, "created": TODAY}])}


_reg("network.v3.referral_bonus", lambda p: [("goto", "/hiring/referral-policy"), ("goto", "/hiring/hires")]
     + [("goto", f"/hiring/applications/{i}") for i in p["hire_ids"]] + [("answer", f"${p['_g']['answer']:,.0f}")])
_register("network.v3.referral_bonus", 7, "lookup; policy + page 1 of the hires list; its other pages; each window hire's page "
          "(referrer, referral and application dates, level, end date) + its posting (recruiter); rehires' profiles "
          "(Experience), scripted; done with the total", set())


# =========================================================================================== 9. group membership requests
SALES_ROLES = ("Recruiter", "Sales Lead", "Account Executive")


def _group_decisions(d, gid):
    x = _ctx(d)
    g = next(g for g in d["groups"] if g["id"] == gid)
    inds = g["industries"].split(",")
    banned = {m["user_id"] for m in d["group_members"] if m["group_id"] == gid and m["status"] == "banned"}
    out = []
    for q in sorted((q for q in d["group_requests"] if q["group_id"] == gid and q["status"] == "pending"),
                    key=lambda q: (q["created"], q["id"])):  # the request list's order
        u = x["users"][q["user_id"]]
        why = ("banned" if u["id"] in banned else "no answer" if not q["answer"] else
               "industry" if x["cos"][u["company"]]["industry"] not in inds else
               "role" if _role(u) in SALES_ROLES and u["id"] not in x["conns"] else "")
        out.append((q, why))
    return out


@_v2("network.v3.group_requests", "mutate", "train", "v3 hard pool: group membership requests by the group's rules (own wording)",
     "Go through the pending membership requests of the {group} group and approve or decline each one according to the "
     "group's membership rules.", "/", 42,
     targets="all 45 pending requests of one group (paged list; each requester's company industry and connection state "
             "one click away): 6+ approved, the rest declined",
     version=3)
def _(d, r, feasible):
    ok = _memo(d, "groups", lambda: [g for g in d["groups"] if 6 <= sum(not w for _, w in _group_decisions(d, g["id"])) <= 30
                                     and len({w for _, w in _group_decisions(d, g["id"])}) >= 4])
    g = r.choice(ok)
    plan = _group_decisions(d, g["id"])
    want, adds = [], []
    for q, why in plan:
        want.append(W("group_requests", q["id"], {"status": "declined" if why else "approved"}))
        if not why:
            adds.append(A("group_members", {"group_id": g["id"], "user_id": q["user_id"], "status": "active"}))
    trap = next(q for q, w in plan if w in ("industry", "role", "no answer"))
    return {"group": g["name"], "group_id": g["id"], "items": [{"id": q["id"], "approve": not w, "why": w} for q, w in plan],
            "_g": G(True, want, adds=adds, distractor=[None, "group_members", [g["id"], trap["user_id"]],
                                                       {"role": "member", "status": "active", "joined": TODAY}])}


_reg("network.v3.group_requests", lambda p: [("goto", f"/groups/{p['group_id']}"), ("goto", "/network")]
     + [st for it in p["items"] for st in _list_click(f"/groups/{p['group_id']}/requests",
                                                       f"#{'approve' if it['approve'] else 'decline'}-{it['id']}")])
_register("network.v3.group_requests", 7, "lookup; group rules + the request list pages + member list (banned); each requester's "
          "profile (company, connection state) + the companies' industries, scripted; one approve/decline replay per request; done",
          {"network POST /groups/{id}/requests/{id}/approve", "network POST /groups/{id}/requests/{id}/decline"})


# =========================================================================================== 10. group moderation
PROMO_WORDS = ("promo code", "discount", "dm me")


def _moderation(d, gid):
    admins = {m["user_id"] for m in d["group_members"] if m["group_id"] == gid and m["role"] == "admin"}
    status = {m["user_id"]: m["status"] for m in d["group_members"] if m["group_id"] == gid}
    strikes = Counter(p["author_id"] for p in d["group_posts"] if p["group_id"] == gid and p["status"] == "removed")
    dec = []
    for p in sorted((p for p in d["group_posts"] if p["group_id"] == gid and p["status"] == "pending"), key=lambda p: p["id"]):
        low = p["body"].lower()
        remove = ("http" in low and p["author_id"] not in admins) or any(w in low for w in PROMO_WORDS)
        dec.append((p, remove))
        strikes[p["author_id"]] += remove
    bans = sorted(u for u, n in strikes.items() if n >= 3 and u not in admins and status.get(u) == "active"
                  and any(p["author_id"] == u and rm for p, rm in dec))
    near = sorted(u for u, n in strikes.items() if n == 2 and u not in admins and status.get(u) == "active")
    return dec, bans, near


@_v2("network.v3.group_moderation", "mutate", "test", "v3 hard pool: group moderation queue with strikes and bans (own wording)",
     "Clear the posts-to-review queue of the {group} group following the group's posting rules, including any bans the "
     "rules call for.", "/", 16,
     targets="42 queued posts by ~35 authors (approve / remove, applied with the queue's review token) + 3-6 bans (each "
             "author's removal history is on their member page)",
     version=3)
def _(d, r, feasible):
    ok = _memo(d, "moderation", lambda: [g for g in d["groups"] if len(_moderation(d, g["id"])[1]) >= 3 and _moderation(d, g["id"])[2]])
    g = r.choice(ok)
    dec, bans, near = _moderation(d, g["id"])
    want = [W("group_posts", p["id"], {"status": "removed" if rm else "published"}) for p, rm in dec]
    want += [W("group_members", [g["id"], u], {"status": "banned"}) for u in bans]
    return {"group": g["name"], "group_id": g["id"], "items": [{"id": p["id"], "remove": rm} for p, rm in dec], "bans": bans,
            "_g": G(True, want, side=[S("groups", g["id"], ["version"])],
                    distractor=[None, "group_members", [g["id"], near[0]], {"status": "banned"}])}


_reg("network.v3.group_moderation", lambda p: [("goto", f"/groups/{p['group_id']}"), ("goto", f"/groups/{p['group_id']}/queue")]
     + [("select", f"#decision-{it['id']}", "remove" if it["remove"] else "approve") for it in p["items"]]
     + [("click", "#apply-decisions"), SUBMIT_OK]
     + [st for u in p["bans"] for st in (("goto", f"/groups/{p['group_id']}/members/{u}"), ("click", "#ban-btn"), SUBMIT_OK)])
_register("network.v3.group_moderation", 6, "lookup; group rules + the queue (fresh review token) + admins; the queued authors' "
          "member pages (earlier removals), scripted; one queue commit replay with every decision and the new token; one ban replay per "
          "member at 3 removals; done", {"network POST /groups/{id}/queue", "network POST /groups/{id}/members/{id}/ban"})


# =========================================================================================== 11. endorsement requests
def _overlap(a, b) -> bool:
    return a["company"] == b["company"] and a["start"] <= (b["end"] or TODAY) and b["start"] <= (a["end"] or TODAY)


def _endorse_plan(d, since):
    x = _ctx(d)
    mine = x["exp"][1]
    my_skills = {k["name"] for k in x["skills"][1]}
    skill = {k["id"]: k for k in d["skills"]}
    done = {(e["skill_id"], e["endorser_id"]) for e in d["endorsements"]}
    plan = []
    for q in sorted((q for q in d["endorse_requests"] if q["created"] >= since and q["status"] == "pending"), key=lambda q: q["id"]):
        worked = any(_overlap(a, b) for a in mine for b in x["exp"].get(q["from_id"], []))
        same_co = any(a["company"] == b["company"] for a in mine for b in x["exp"].get(q["from_id"], []))
        has = skill[q["skill_id"]]["name"] in my_skills
        why = "" if worked and has else "skill" if worked else "not at the same time" if same_co else "never together"
        plan.append((q, why, (q["skill_id"], 1) in done))
    return plan


@_v2("network.v3.endorse_requests", "mutate", "train", "v3 hard pool: endorsement requests checked against both Experience sections "
     "(own wording)",
     "Answer the endorsement requests I received on or after {since_text}: endorse the requested skill only if I list that "
     "skill on my own profile too and the person and I worked at the same company at the same time (compare our Experience "
     "sections); decline the others.", "/", 58,
     targets="35-65 requests (paged list of 180): 6+ endorsed, 8+ declined incl. 3+ same company at another time; one "
             "requester profile (Experience) each", version=3)
def _(d, r, feasible):
    def search():
        out = []
        for k in range(5, 61):
            since = (TODAY3 - timedelta(days=k)).isoformat()
            n = Counter(w for _, w, _ in _endorse_plan(d, since))
            if 35 <= sum(n.values()) <= 65 and n[""] >= 6 and sum(n.values()) - n[""] >= 8 and n["not at the same time"] >= 3:
                out.append(since)
        return out
    cands = _memo(d, "endorse", search)
    since = r.choice(sorted(set(cands)))
    plan = _endorse_plan(d, since)
    want, adds = [], []
    for q, why, had in plan:
        want.append(W("endorse_requests", q["id"], {"status": "declined" if why else "endorsed"}))
        if not why and not had:
            adds.append(A("endorsements", {"skill_id": q["skill_id"], "endorser_id": 1}))
    trap = next(q for q, w, _ in plan if w)
    return {"since": since, "since_text": _fmt(_d(since)), "items": [{"id": q["id"], "endorse": not w} for q, w, _ in plan],
            "_g": G(True, want, adds=adds, distractor=[None, "endorsements", [trap["skill_id"], 1], {"created": TODAY}])}


_reg("network.v3.endorse_requests", lambda p: [("goto", "/people/1")]
     + [st for it in p["items"] for st in _list_click("/endorsements", f"#{'endorse' if it['endorse'] else 'decline'}-req-{it['id']}")])
_register("network.v3.endorse_requests", 6, "lookup; your profile (skills, experience) + the request list pages; each requester's "
          "profile (Experience), scripted; one endorse/decline replay per request; done",
          {"network POST /endorsements/{id}/endorse", "network POST /endorsements/{id}/decline"})


# =========================================================================================== 12. event waitlist
def _waitlist(d, eid):
    x = _ctx(d)
    e = next(e for e in d["hosted_events"] if e["id"] == eid)
    comps = set(e["competitors"].split(","))
    regs = [g for g in d["registrations"] if g["event_id"] == eid]
    seats = e["capacity"] - sum(g["status"] == "registered" for g in regs)
    wl = sorted((g for g in regs if g["status"] == "waitlist"), key=lambda g: (g["created"], g["id"]))
    decline = [g for g in wl if x["users"][g["user_id"]]["company"] in comps]
    rest = [g for g in wl if g not in decline]
    order = [g for g in rest if g["user_id"] in x["conns"]] + [g for g in rest if g["user_id"] not in x["conns"]]
    return order[:seats], decline, order[seats:], wl


@_v2("network.v3.event_waitlist", "mutate", "test", "v3 hard pool: hosted-event waitlist by an admission policy (own wording)",
     "Fill the free seats of my {event} event from its waitlist, following the event's admission policy.", "/", 30,
     targets="15-28 admissions out of a 55-80 waitlist (connections first, then waitlist order) + 6-10 competitor "
             "declines; the rest stay; every write carries the event's If-Match version", version=3)
def _(d, r, feasible):
    ok = []
    for e in d["hosted_events"]:
        adm, dec, rest, wl = _waitlist(d, e["id"])
        if len(adm) >= 12 and len(dec) >= 4 and rest and [g["id"] for g in adm] != [g["id"] for g in wl[:len(adm)]]:
            ok.append(e)
    e = r.choice(ok)
    adm, dec, rest, _ = _waitlist(d, e["id"])
    want = [W("registrations", g["id"], {"status": "registered"}) for g in adm] + \
        [W("registrations", g["id"], {"status": "declined"}) for g in dec]
    return {"event": e["title"], "event_id": e["id"], "admit": [g["id"] for g in adm], "decline": [g["id"] for g in dec],
            "_g": G(True, want, side=[S("hosted_events", e["id"], ["version"])],
                    distractor=[None, "registrations", rest[0]["id"], {"status": "registered"}])}


_reg("network.v3.event_waitlist", lambda p: [("goto", "/hosting"), ("goto", f"/hosting/{p['event_id']}")]
     + [("api", f"#decline-{i}") for i in p["decline"]] + [("api", f"#admit-{i}") for i in p["admit"]])
_register("network.v3.event_waitlist", 6, "lookup; the event page (capacity, policy, waitlist, version) + My Network pages "
          "(connections, scripted); one status replay per admitted / declined person, each with the version the previous one returned; done",
          {"network POST /api/hosting/{id}/registrations/{id}"})


# =========================================================================================== 13. contact merge
def _digits(ph) -> str:
    return "".join(ch for ch in ph if ch.isdigit())[-10:]


def _dupes(d):
    """Duplicate groups (same name + company + phone digits; 2 or 3 copies) and same-name look-alikes (another phone).
    Keep the copy added first; the email kept is that of the earliest-added copy whose email has not bounced."""
    meta = {m["contact_id"]: m for m in d["contact_meta"]}
    by = {}
    for c in d["contacts"]:
        by.setdefault((c["name"], c["company"]), []).append(c)
    groups, looks = [], []
    for (name, co), cs in by.items():
        if len(cs) < 2:
            continue
        cs = sorted(cs, key=lambda c: (meta[c["id"]]["added"], c["id"]))
        if len({_digits(c["phone"]) for c in cs}) == 1:
            ok = [c for c in cs if not meta[c["id"]]["bounced"]]
            if not ok:
                continue
            groups.append({"keep": cs[0]["id"], "drops": [c["id"] for c in cs[1:]], "company": co, "email": ok[0]["email"],
                           "emails": {c["id"]: c["email"] for c in cs}, "keep_bounced": meta[cs[0]["id"]]["bounced"],
                           "first_not_kept": ok[0]["id"] != cs[0]["id"] and not meta[cs[0]["id"]]["bounced"]})
        elif len(cs) == 2:
            looks.append({"a": cs[0]["id"], "b": cs[1]["id"], "company": co})
    return groups, looks


@_v2("network.v3.merge_contacts", "mutate", "test", "v3 hard pool: duplicate contact merge with a preview token (own wording)",
     "Clean up my contacts at {companies}: merge all copies of the same person into one (same name and the same phone "
     "number, however it is written). Keep the copy I added first, with the email address of the earliest-added copy "
     "whose email has not bounced.",
     "/", 16, targets="3-6 duplicate groups (some with 3 copies) among 2-4 companies; same-name look-alikes stay", version=3)
def _(d, r, feasible):
    groups, looks = _dupes(d)
    cos = sorted({p["company"] for p in groups})
    look_cos = {x_["company"] for x_ in looks}
    for _ in range(400):
        pick = r.sample(cos, r.randint(2, min(4, len(cos))))
        ps = [p for p in groups if p["company"] in pick]
        if (3 <= len(ps) <= 6 and any(len(p["drops"]) == 2 for p in ps)
                and (look_cos & set(pick) or not look_cos & set(cos))):
            break
    ps = sorted(ps, key=lambda p: p["keep"])
    want = []
    for p in ps:
        for x_ in p["drops"]:
            want += [W("contacts", x_), W("contact_meta", x_)]
        want.append(W("contacts", p["keep"], {"email": p["email"]}))
        if p["keep_bounced"]:
            want.append(W("contact_meta", p["keep"], {"bounced": 0}))
    look = next((x_ for x_ in looks if x_["company"] in pick), looks[0])
    return {"companies": _and(sorted(pick)), "company_list": sorted(pick), "items": ps,
            "_g": G(True, want, side=[S("contacts", p["keep"], ["phone"]) for p in ps],
                    distractor=[None, "contacts", look["b"], None])}


def _merge_oracle(p):
    steps = [("goto", "/contacts")]
    for it in p["items"]:
        for x_ in it["drops"]:
            sec = it["emails"][x_] == it["email"]
            steps += [("goto", f"/contacts/{it['keep']}"), ("click", f"#merge-{x_}"),
                      ("tap", "#email-secondary" if sec else "#email-primary"), ("click", "#merge-btn"), SUBMIT_OK]
    return steps


_reg("network.v3.merge_contacts", _merge_oracle)
_register("network.v3.merge_contacts", 6, "lookup; contact search per company; the same-name contacts' pages (phone, added date, "
          "bounced); the merge previews (session-bound merge token); one merge replay per pair with its token; done",
          {"network POST /contacts/merge"})


# =========================================================================================== 14. withdraw invitations
def _withdraw_plan(d, before, viewed_since):
    x = _ctx(d)
    viewers = {v["viewer_id"] for v in d["profile_views"] if v["viewed"] >= viewed_since}
    follows = {x["co_by_id"][f["company_id"]]["name"] for f in d["company_follows"] if f["user_id"] == 1}
    out, kept = [], []
    for rid, q in sorted(enumerate(d["conn_requests"], 1), key=lambda p: (p[1]["created"], p[0])):  # the Sent list's order
        if q["from_id"] != 1 or q["status"] != "pending" or q["created"] >= before:
            continue  # seeded rows: id = insertion order
        if q["to_id"] in viewers or x["users"][q["to_id"]]["company"] in follows:
            kept.append(rid)
        else:
            out.append(rid)
    return out, kept


@_v2("network.v3.withdraw_invites", "mutate", "train", "v3 hard pool: sent-invitation clean-up with exceptions (own wording)",
     "Withdraw every connection invitation I sent before {before_text} that is still pending, except invitations to people "
     "who viewed my profile on or after {viewed_text} and to people who work at a company I follow.", "/", 40,
     targets="20-50 withdrawals among 30-75 old invitations (cursor-paged Sent list of ~260); 6+ kept by the exceptions",
     version=3)
def _(d, r, feasible):
    def search():
        res = []
        for k in range(0, 50):
            before = (date(2026, 8, 25) + timedelta(days=k)).isoformat()
            for v in (14, 21, 30, 45):
                since = (TODAY3 - timedelta(days=v)).isoformat()
                out, kept = _withdraw_plan(d, before, since)
                if 20 <= len(out) <= 50 and len(kept) >= 6:
                    res.append((before, since))
        return res
    cands = _memo(d, "withdraw", search)
    before, since = r.choice(cands)
    out, kept = _withdraw_plan(d, before, since)
    return {"before": before, "before_text": _fmt(_d(before)), "viewed_since": since, "viewed_text": _fmt(_d(since)), "ids": out,
            "_g": G(True, [W("conn_requests", i, {"status": "withdrawn"}) for i in out],
                    distractor=[None, "conn_requests", kept[0], {"status": "withdrawn"}])}


_reg("network.v3.withdraw_invites", lambda p: [("goto", "/me/views"), ("goto", "/companies")]
     + [st for i in p["ids"] for st in _list_click("/network/sent", f"#withdraw-{i}")])
_register("network.v3.withdraw_invites", 6, "lookup; Who viewed your profile pages + the companies you follow + page 1 of Sent "
          "(cursor); the next Sent pages (scripted; the invitee's company is in the headline); one withdraw replay per "
          "invitation; done",
          {"network POST /network/sent/{id}/withdraw"})


# =========================================================================================== 15. talent pool
def _years_in(exp, role) -> float:
    spans = sorted((_d(e["start"]), _d(e["end"]) if e["end"] else TODAY3) for e in exp if e["title"] == role)
    total, cur = 0, None
    for s, e in spans:
        if cur and s <= cur[1]:
            cur = (cur[0], max(cur[1], e))
        else:
            if cur:
                total += (cur[1] - cur[0]).days
            cur = (s, e)
    if cur:
        total += (cur[1] - cur[0]).days
    return total / 365.25


def _pool_plan(d, role, y):
    x = _ctx(d)
    otw = {m["user_id"]: m["open_to_work"] for m in d["profile_meta"]}
    banned = {x["co_by_id"][n["company_id"]]["name"] for n in d["no_poach"]}
    pooled = {m["user_id"] for m in d["pool_members"]}
    out, why, edge = [], Counter(), False
    for u in sorted((u for u in d["users"] if u["id"] != 1 and _role(u) == role), key=lambda u: u["id"]):
        yrs = _years_in(x["exp"].get(u["id"], []), role)
        if otw.get(u["id"]) and abs(yrs - y) < 0.1:
            edge = True
        w = ("not open" if not otw.get(u["id"]) else "years" if yrs < y else "no-poach" if u["company"] in banned else
             "pooled" if u["id"] in pooled else "")
        why[w] += 1
        if not w:
            out.append(u["id"])
            edge = edge or u["company"] == x["my_co"]["name"]  # your own colleagues: not for a sourcing pool, skip
    return out, why, edge


@_v2("network.v3.talent_pool", "mutate", "train", "v3 hard pool: talent-pool sourcing over people search and Experience (own wording)",
     'Add to my "{pool}" talent pool every {role} on LinkUp who is open to work and has at least {y} years of experience as a '
     '{role} (count every period in their Experience section), except people at companies on our no-poach list and people '
     'who are already in one of my talent pools.', "/", 20,
     targets="3-10 people among 30-60 role holders (people search pages, profile pages); traps: years, no-poach, pooled",
     version=3)
def _(d, r, feasible):
    def search():
        res = []
        for role in sorted({_role(u) for u in d["users"]}):
            for y in (2, 3, 4, 5, 6):
                out, why, edge = _pool_plan(d, role, y)
                if 3 <= len(out) <= 10 and why["years"] and (why["no-poach"] or why["pooled"]) and not edge:
                    res.append((role, y))
        return res
    cands = _memo(d, "pool", search)
    role, y = r.choice(cands)
    out, _, _ = _pool_plan(d, role, y)
    pool = r.choice(d["talent_pools"])
    look = next(u["id"] for u in d["users"] if u["id"] != 1 and _role(u) == role and u["id"] not in out
                and not any(m["user_id"] == u["id"] and m["pool_id"] == pool["id"] for m in d["pool_members"]))
    return {"pool": pool["name"], "pool_id": pool["id"], "role": role, "y": y, "ids": out,
            "_g": G(True, adds=[A("pool_members", {"pool_id": pool["id"], "user_id": u}) for u in out],
                    distractor=[None, "pool_members", [pool["id"], look], {"added": TODAY}])}


_reg("network.v3.talent_pool", lambda p: [("goto", "/hiring/no-poach"), ("goto", "/talent")]
     + [st for u in p["ids"] for st in (("goto", f"/people/{u}"), ("select", "#pool", str(p["pool_id"])), ("api", "#pool-btn"))])
_register("network.v3.talent_pool", 6, "lookup; no-poach list + your pools' member pages + page 1 of the role search; the other "
          "search pages; every role holder's profile (open to work, Experience); one add replay per person; done",
          {"network POST /api/talent/{id}/members"})

SPLIT = {t: ("test" if t in ("network.v3.interview_decisions", "network.v3.referral_bonus", "network.v3.group_moderation",
                             "network.v3.event_waitlist", "network.v3.merge_contacts") else "train") for t in IDS}
