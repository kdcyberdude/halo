"""v3 hard candidates: forge. See ops/audit/tasks/HARD_BRIEF.md and ops/audit/tasks/v3-forge.md.

Sixteen templates on the forge's v3 data (sites/forge/seed.py extend_v3, sites/forge/v3.py): code review (merge policy,
CODEOWNERS, approvals bound to the head commit), CI (keyset-paged pipelines, retries), branch and token hygiene with
two-step confirmations, wiki policies applied per item (triage, access review, on-call rota), issue graph chores
(blocking links, milestone rollover, moves), time tracking and the activity feed. Every target set is computed from the
seeded rows; the policy pages' machine-readable twin is wiki_pages.meta (never shown by the site).

Scale-up (Dec 6, ops/audit/tasks/v3-scale-forge.md): the eleven pool templates have about three times the items they had
(H2), so clicking through them one by one no longer fits: the big repos have ~3x the merge requests (seed._scale_v3), and
triage, close_unblocked, top_closer and access_review span 3-8 repos, offboard 3 leavers, retry 2 repos, log_timesheet
3-4 weekly pages."""
from __future__ import annotations

import json
from datetime import date
from urllib.parse import urlencode

from .. import v2
from ..oracle import SUBMIT_OK, button
from ..v2 import A, G, S, W, _and, _reg, _v2

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]
BIG = (11, 12, 13, 14)  # the four large v1 repos that carry the code-review and CI data
V3_TODAY = "2026-12-01"


def _day(iso: str) -> str:
    x = date.fromisoformat(iso)
    return f"{MONTHS[x.month - 1]} {x.day}, {x.year}"


_CTX: dict = {}


def _ctx(d) -> dict:
    """Indexes over one seed's v3 rows (memoized per data object)."""
    hit = _CTX.get(id(d))
    if hit and hit[0] is d:
        return hit[1]
    c = {"un": {u["id"]: u["username"] for u in d["users"]}, "user": {u["id"]: u for u in d["users"]},
         "pname": {p["id"]: p["name"] for p in d["projects"]}, "proj": {p["id"]: p for p in d["projects"]}}
    c["team"] = {}
    for m in d["members"]:
        c["team"].setdefault(m["project_id"], {})[m["user_id"]] = m
    c["label_name"] = {lab["id"]: lab["name"] for lab in d["labels"]}
    c["label_id"] = {(lab["project_id"], lab["name"]): lab["id"] for lab in d["labels"]}
    c["ilabels"] = {}
    for il in d["issue_labels"]:
        c["ilabels"].setdefault(il["issue_id"], set()).add(c["label_name"][il["label_id"]])
    c["issue"] = {i["id"]: i for i in d["issues"]}
    c["issues"] = {}
    for i in d["issues"]:
        c["issues"].setdefault(i["project_id"], []).append(i)
    c["wiki"] = {(w["project_id"], w["slug"]): w for w in d["wiki_pages"]}
    c["mrs"] = {}
    for mr in d["merge_requests"]:
        c["mrs"].setdefault(mr["project_id"], []).append(mr)
    c["files"], c["reviewers"], c["approvals"], c["threads"] = {}, {}, {}, {}
    for x in d["mr_files"]:
        c["files"].setdefault(x["mr_id"], []).append(x["path"])
    for x in d["mr_reviewers"]:
        c["reviewers"].setdefault(x["mr_id"], []).append(x["user_id"])
    for x in d["mr_approvals"]:
        c["approvals"].setdefault(x["mr_id"], {})[x["user_id"]] = x["sha"]
    for x in d["mr_threads"]:
        c["threads"].setdefault(x["mr_id"], []).append(x)
    c["latest"] = {}
    for pl in d["pipelines"]:  # ids grow with time: the last one seen per (repo, branch) is the latest
        c["latest"][(pl["project_id"], pl["ref"])] = pl
    c["links"] = d["issue_links"]
    c["mtitle"] = {m["id"]: m["title"] for m in d["milestones"]}
    c["jobs"] = {}
    for j in d["jobs"]:
        c["jobs"].setdefault(j["pipeline_id"], []).append(j)
    _CTX.clear()
    _CTX[id(d)] = (d, c)
    return c


def _meta(c, pid, slug):
    return json.loads(c["wiki"][(pid, slug)]["meta"])


def _opened(c, pid):
    return sorted((m for m in c["mrs"].get(pid, []) if m["state"] == "opened"), key=lambda m: m["iid"])


def _bulk(pid, query, picks, field, value, all_on_page=False):
    """Oracle: the issue list filtered by `query` (100 per page), pick issues, set one bulk field, submit."""
    steps = [("goto", f"/projects/{pid}/issues?{urlencode({**query, 'per_page': 100})}")]
    steps += [("tap", "#pick-all")] if all_on_page else [("tap", f"#pick-{n}") for n in picks]
    return steps + [("select", field, value), ("click", "#bulk-submit"), SUBMIT_OK]


def _lock(ids):
    return [S("issues", i, ["lock_version"]) for i in ids]


def _plan(id, ideal, plan, endpoints):
    v2.V3[id].update(ideal_turns=ideal, plan=plan, tier="hard")
    v2.ENDPOINTS[id] = set(endpoints)


BULK = "forge POST /projects/{id}/issues/bulk_update"


# ================================================================================ 1. triage by the wiki's policy
def triage_targets(c, pid):
    """{issue id: priority label} for the open issues the repo's Triage policy gives a priority to."""
    m = _meta(c, pid, "triage-policy")
    out = {}
    for i in c["issues"][pid]:
        labs = c["ilabels"].get(i["id"], set())
        if i["state"] != "open" or i["confidential"] or not labs or any(x.startswith("priority::") for x in labs):
            continue
        ms = c["mtitle"].get(i["milestone_id"]) if i["milestone_id"] else None
        if m["first"] in labs or (m["second"] in labs and i["created"] < m["cut"]):
            out[i["id"]] = "priority::high"
        elif ms == m["milestone"] or m["second"] in labs:
            out[i["id"]] = "priority::medium"
        elif set(m["low"]) & labs:
            out[i["id"]] = "priority::low"
        else:
            out[i["id"]] = "priority::medium"
    return out


@_v2("forge.v3.triage_policy", "mutate", "train", "RecallBench v3 (own wording: weekly issue triage by a wiki policy)",
     "It's my week on triage for the {repo_list} repos. Give the open issues of each of them their priority labels as the "
     "Triage policy page on that repo's wiki says.", "/", 40, version=3,
     targets="50-100 issues in 3 priority groups per repo out of 130-200 open ones in 3 repos whose policy pages differ "
             "(labels, cutoff date, milestone); exceptions in prose (has a priority, confidential, no labels); one rule needs "
             "each issue's opened date (issue page only: 15-40 pages); adding a priority:: label replaces another one")
def _(d, r, feasible):
    c = _ctx(d)
    ps = sorted(r.sample(BIG, 3))
    repos, want, side, dis = [], [], [], None
    for pid in ps:
        t = triage_targets(c, pid)
        groups = {lab: sorted(c["issue"][i]["number"] for i in t if t[i] == lab) for lab in sorted(set(t.values()))}
        repos.append({"project_id": pid, "groups": groups})
        want += [W("issue_labels", [i, c["label_id"][(pid, lab)]], {}) for i, lab in t.items()]
        side += _lock(t)
        if dis is None:
            conf = [i for i in c["issues"][pid] if i["state"] == "open" and i["confidential"] and c["ilabels"].get(i["id"])
                    and not any(x.startswith("priority::") for x in c["ilabels"][i["id"]])]
            pri = [i for i in c["issues"][pid] if i["state"] == "open"
                   and any(x.startswith("priority::") for x in c["ilabels"].get(i["id"], ()))]
            x = (conf or pri)[0]
            lab = next(y for y in ("priority::low", "priority::high") if y not in c["ilabels"].get(x["id"], ()))
            dis = [None, "issue_labels", [x["id"], c["label_id"][(pid, lab)]], {}]
    return {"repo_list": _and(c["pname"][p] for p in ps), "project_id": ps[0], "repos": repos, "n": len(want),
            "_g": G(feasible, want, side=side, distractor=dis)}


_reg("forge.v3.triage_policy", lambda p: [st for q in p["repos"] for st in (
    ("goto", f"/projects/{q['project_id']}/wikis/triage-policy"),
    *[st2 for lab, nums in q["groups"].items() for st2 in _bulk(q["project_id"], {"state": "open"}, nums, "#bulk-add-label", lab)])])
_plan("forge.v3.triage_policy", 6, "lookup; the 3 policy pages + the open-issue lists (100 per page); the opened dates of "
      "the rule-2 issues (issue pages, a script); one bulk edit per repo and priority (replayed in a loop); done", [BULK])


# ================================================================================ 2. merge what the merge policy allows
def merge_plan(c, pid):
    """(merged in order, the opened MRs into main that end up with conflicts) under the repo's Merge policy."""
    m = _meta(c, pid, "merge-policy")
    team = c["team"][pid]
    maint = {u for u, x in team.items() if x["role"] in ("Maintainer", "Owner")}
    opened = _opened(c, pid)
    conflicts = {mr["id"] for mr in opened if mr["has_conflicts"]}

    def ok(mr):
        pl = c["latest"].get((pid, mr["source_branch"]))
        appr = {u for u, sha in c["approvals"].get(mr["id"], {}).items() if sha == mr["head_sha"]}
        touches = any(f.startswith(m["path"]) for f in c["files"].get(mr["id"], []))
        return (mr["target_branch"] == "main" and not mr["draft"] and pl and pl["status"] == "passed" and pl["sha"] == mr["head_sha"]
                and len(appr) >= m["approvals"] and all(t["resolved"] for t in c["threads"].get(mr["id"], []))
                and (not touches or appr & maint))
    merged, hit = [], set()
    for mr in opened:
        if ok(mr) and mr["id"] not in conflicts:
            merged.append(mr)
            for o in opened:
                if o is not mr and o["target_branch"] == mr["target_branch"] and \
                        set(c["files"].get(o["id"], [])) & set(c["files"].get(mr["id"], [])):
                    conflicts.add(o["id"])
                    hit.add(o["id"])
    return merged, hit, [mr for mr in opened if ok(mr)]


@_v2("forge.v3.merge_train", "mutate", "test", "RecallBench v3 (own wording: merge by a team merge policy)",
     "Merge every open merge request of the {repo_a} and {repo_b} repos that its repo's merge policy (the Merge policy "
     "page on that repo's wiki) allows to merge right now.", "/", 44, version=3,
     targets="10-20 merges out of 70-95 open MRs in 2 repos whose policy pages differ (approval count, the path that needs "
             "a Maintainer approval): near misses fail one rule each (draft, pipeline, approvals reset by a newer commit, "
             "unresolved thread, a Maintainer approval for a path, a backport); merging in MR order puts a later eligible "
             "MR into conflict; the merge needs the head sha")
def _(d, r, feasible):
    c = _ctx(d)
    good = [p for p in BIG if len(merge_plan(c, p)[0]) >= 1]
    pairs = [(a, b) for a in good for b in good if a < b and len(merge_plan(c, a)[0]) + len(merge_plan(c, b)[0]) >= 10
             and _meta(c, a, "merge-policy") != _meta(c, b, "merge-policy")] or [(a, b) for a in good for b in good if a < b]
    pa, pb = r.choice(pairs)
    want, side, repos, dis = [], [], [], None
    for pid in (pa, pb):
        merged, hit, ok = merge_plan(c, pid)
        near = [mr for mr in _opened(c, pid) if mr not in merged and mr["target_branch"] == "main"]
        dis = dis or next((mr for mr in ok if mr not in merged), None) or (near[0] if near else None)
        want += [W("merge_requests", mr["id"], {"state": "merged"}) for mr in merged]
        side += [S("merge_requests", mr["id"], ["merged_at", "merged_by", "lock_version"]) for mr in merged]
        side += [S("branches", [pid, mr["source_branch"]], ["merged"]) for mr in merged]
        side += [S("merge_requests", i, ["has_conflicts"]) for i in hit]
        repos.append({"project_id": pid, "iids": [mr["iid"] for mr in merged]})
    return {"repo_a": c["pname"][pa], "repo_b": c["pname"][pb], "project_id": pa, "iids": repos[0]["iids"], "repos": repos,
            "_g": G(feasible, want, side=side, distractor=[None, "merge_requests", dis["id"], {"state": "merged"}])}


_reg("forge.v3.merge_train", lambda p: [st for q in p["repos"] for st in (
    ("goto", f"/projects/{q['project_id']}/wikis/merge-policy"), ("goto", f"/projects/{q['project_id']}/members"),
    ("goto", f"/projects/{q['project_id']}/merge_requests"),
    *[st2 for n in q["iids"] for st2 in (("goto", f"/projects/{q['project_id']}/merge_requests/{n}"), ("api", "#merge-btn"))])])
_plan("forge.v3.merge_train", 7, "lookup; per repo: the policy page + members (roles) + the open MR list; every open MR's "
      "page (pipeline, approvals by commit, threads, files); the merges in MR order (one per turn: each can create a "
      "conflict); done", ["forge POST /api/projects/{id}/merge_requests/{id}/merge"])


# ================================================================================ 3. code owners as reviewers
def owners_of(body: str, path: str) -> list[str]:
    """CODEOWNERS: the owners of the last pattern that matches the path ('*', '/dir/' prefix, '*.ext')."""
    out = []
    for line in body.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        pat, *names = line.split()
        hit = pat == "*" or (pat.startswith("/") and path.startswith(pat[1:])) or (pat.startswith("*.") and path.endswith(pat[1:]))
        if hit:
            out = [n.lstrip("@") for n in names]
    return out


@_v2("forge.v3.codeowner_reviewers", "mutate", "train", "RecallBench v3 (own wording: request reviews from code owners)",
     "Request reviews on the open merge requests of the {repo} repo that are not drafts and have no reviewers yet: make "
     "the code owners of the files each one changes (see the CODEOWNERS file in the repository) its reviewers, leaving "
     "out the merge request's own author.", "/", 50, version=3,
     targets="10-20 MRs (of 35-45 open ones over 2-3 list pages), 1-4 reviewers each; CODEOWNERS says the last matching pattern wins (the specific patterns come in "
             "a random order); the reviewers form carries the MR's lock_version (stale writes get 409)")
def _(d, r, feasible):
    c = _ctx(d)
    pid = r.choice(BIG)
    body = next(f["body"] for f in d["repo_files"] if f["project_id"] == pid and f["path"] == "CODEOWNERS")
    uid = {u: i for i, u in c["un"].items()}
    targets = {}
    for mr in _opened(c, pid):
        if mr["draft"] or c["reviewers"].get(mr["id"]):
            continue
        owners = {uid[n] for f in c["files"].get(mr["id"], []) for n in owners_of(body, f)} - {mr["author_id"]}
        targets[mr["iid"]] = (mr, sorted(owners))
    if not any(o for _, o in targets.values()):
        raise RuntimeError("no MR to staff")
    want = [W("mr_reviewers", [mr["id"], u], {}) for mr, owners in targets.values() for u in owners]
    taken = [mr for mr in _opened(c, pid) if c["reviewers"].get(mr["id"]) or mr["draft"]]
    dis = taken[0]
    extra = next(u for u in sorted(c["team"][pid]) if u not in c["reviewers"].get(dis["id"], []) and u != dis["author_id"])
    return {"repo": c["pname"][pid], "project_id": pid,
            "assign": {str(n): [c["un"][u] for u in o] for n, (mr, o) in targets.items() if o},
            "_g": G(feasible, want, side=[S("merge_requests", mr["id"], ["lock_version"]) for mr, o in targets.values() if o],
                    distractor=[None, "mr_reviewers", [dis["id"], extra], {}])}


_reg("forge.v3.codeowner_reviewers", lambda p: [
    ("goto", f"/projects/{p['project_id']}/blob/CODEOWNERS"), ("goto", f"/projects/{p['project_id']}/merge_requests"),
    *[st for n, names in p["assign"].items() for st in (
        ("goto", f"/projects/{p['project_id']}/merge_requests/{n}"),
        *[("tap", f'input.reviewer[value="{u}"]') for u in names], ("api", "#save-reviewers"))]])
_plan("forge.v3.codeowner_reviewers", 6, "lookup; CODEOWNERS + the open MR list pages; the candidate MRs' pages (files, "
      "reviewers, lock_version; a script); the reviewers writes (one per MR, replayed in a loop); done", ["forge POST /api/projects/{id}/merge_requests/{id}/reviewers"])


# ================================================================================ 4. prune stale merged branches
def _cut_dates():
    return [f"2026-{m:02d}-{d:02d}" for m in range(5, 11) for d in (1, 15)]


def prune_targets(d, pid, cut):
    keep = {mr["source_branch"] for mr in d["merge_requests"] if mr["project_id"] == pid and mr["state"] == "opened"}
    return [b for b in d["branches"] if b["project_id"] == pid and b["merged"] and not b["protected"]
            and b["last_commit"] < cut and b["name"] not in keep]


@_v2("forge.v3.prune_branches", "mutate", "train", "RecallBench v3 (own wording: branch clean-up)",
     "Clean up the branches of the {repo} repo: delete every branch that is already merged into main and has had no "
     "commits since {cut_text}, but keep protected branches and any branch that an open merge request still comes from.",
     "/", 24, version=3,
     targets="3-6 deletions out of 40-80 branches (2-4 pages); stale merged look-alikes: a protected release branch and "
             "a backport branch whose MR into the release branch is open; each delete is a two-step dialog whose form "
             "token is bound to the session and the branch; the list's 'Delete merged branches' is over-broad")
def _(d, r, feasible):
    c = _ctx(d)
    opts = []
    for pid in BIG:
        back = [mr["source_branch"] for mr in _opened(c, pid) if mr["target_branch"] != "main"]
        bdate = {b["name"]: b["last_commit"] for b in d["branches"] if b["project_id"] == pid}
        for cut in _cut_dates():
            n = len(prune_targets(d, pid, cut))
            if 3 <= n <= 6 and any(bdate.get(x, "9") < cut for x in back):
                opts.append((pid, cut))
    pid, cut = r.choice(opts)
    t = prune_targets(d, pid, cut)
    back = next(mr["source_branch"] for mr in _opened(c, pid) if mr["target_branch"] != "main")
    return {"repo": c["pname"][pid], "project_id": pid, "cut": cut, "cut_text": _day(cut), "names": [b["name"] for b in t],
            "_g": G(feasible, [W("branches", [pid, b["name"]], None) for b in t], distractor=[None, "branches", [pid, back], None])}


_reg("forge.v3.prune_branches", lambda p: [
    ("goto", f"/projects/{p['project_id']}/merge_requests"), ("goto", f"/projects/{p['project_id']}/branches"),
    *[st for n in p["names"] for st in (
        ("goto", f"/projects/{p['project_id']}/branches/delete?{urlencode({'branch': n})}"), ("fill", "#confirm-name", n),
        ("click", button("Yes, delete branch")), SUBMIT_OK)]])
_plan("forge.v3.prune_branches", 6, "lookup; the open MR list + branch list page 1; its other pages; the delete dialogs "
      "(confirm tokens); one delete per branch; done", ["forge POST /projects/{id}/branches/delete"])


# ================================================================================ 5. retry failed CI jobs
def retry_targets(c, pid):
    out = []
    for mr in _opened(c, pid):
        pl = c["latest"].get((pid, mr["source_branch"]))
        if pl and pl["status"] == "failed":
            out += [(pl, j) for j in c["jobs"][pl["id"]] if j["status"] == "failed" and not j["allow_failure"]]
    return out


@_v2("forge.v3.retry_failed_jobs", "mutate", "train", "RecallBench v3 (own wording: retry flaky CI)",
     "CI was flaky last night. For every branch of the {repo_a} and {repo_b} repos that has an open merge request, retry "
     "the failed jobs of that branch's latest pipeline, except jobs that are allowed to fail.", "/", 56, version=3,
     targets="10-22 job retries in 8-16 pipelines of ~80 open MRs' branches in 2 repos, among 500-600 keyset-paged "
             "pipelines; older failed pipelines of the same branches, branches without an open MR, and allowed-to-fail "
             "jobs (which 'Retry all failed jobs' retries too)")
def _(d, r, feasible):
    c = _ctx(d)
    n = {pid: len(retry_targets(c, pid)) for pid in BIG}
    pairs = [(a, b) for a in BIG for b in BIG if a < b and 10 <= n[a] + n[b] <= 24 and n[a] and n[b]] or \
        [(a, b) for a in BIG for b in BIG if a < b and n[a] and n[b]]
    pa, pb = r.choice(pairs)
    t, allowed, older = [], [], []
    for pid in (pa, pb):
        tp = retry_targets(c, pid)
        t += [(pid, pl, j) for pl, j in tp]
        branches = {mr["source_branch"] for mr in _opened(c, pid)}
        older += [j for pl in d["pipelines"] if pl["project_id"] == pid and pl["ref"] in branches and pl["status"] == "failed"
                  and c["latest"][(pid, pl["ref"])] is not pl for j in c["jobs"][pl["id"]] if j["status"] == "failed"]
        allowed += [j for pl in {pl["id"]: pl for pl, _ in tp}.values() for j in c["jobs"][pl["id"]]
                    if j["status"] == "failed" and j["allow_failure"]]
    dis = (allowed or older)[0]
    return {"repo_a": c["pname"][pa], "repo_b": c["pname"][pb], "project_id": pa, "project_ids": [pa, pb],
            "jobs": [[pid, pl["id"], j["id"]] for pid, pl, j in t], "allowed_failed": [j["id"] for j in allowed],
            "_g": G(feasible, adds=[A("jobs", {"retried_from": j["id"], "status": "pending"}) for _, _, j in t],
                    side=[S("pipelines", i, ["status"]) for i in sorted({pl["id"] for _, pl, _ in t})],
                    distractor=[None, "jobs", 10 ** 6, {"pipeline_id": dis["pipeline_id"], "name": dis["name"], "stage": dis["stage"],
                                                         "status": "pending", "allow_failure": dis["allow_failure"],
                                                         "retried_from": dis["id"]}])}


_reg("forge.v3.retry_failed_jobs", lambda p: [
    *[("goto", f"/projects/{q}/merge_requests") for q in p["project_ids"]],
    *[st for q, pl, j in p["jobs"] for st in (("goto", f"/projects/{q}/pipelines/{pl}"), ("api", f"#retry-{j}"))]])
_plan("forge.v3.retry_failed_jobs", 6, "lookup; the 2 repos' open MR lists; the MR pages (latest pipeline per branch; a "
      "script); those pipelines' pages (jobs); the retries (one per job, replayed in a loop); done",
      ["forge POST /api/projects/{id}/jobs/{id}/retry"])


# ================================================================================ 6. hours logged (retrieve)
def hours(d, pid, uid, month):
    iss = {i["id"] for i in d["issues"] if i["project_id"] == pid}
    return sum(t["seconds"] for t in d["timelogs"] if t["issue_id"] in iss and t["user_id"] == uid
               and t["spent_on"][:7] == f"2026-{month:02d}") / 3600


@_v2("forge.v3.time_report", "retrieve", "test", "RecallBench v3 (own wording: timesheet question)",
     "How many hours did @{username} log on issues of the {repo} repo in {month_name} 2026, net of any time they removed? "
     "Reply with just the number of hours, nothing else (for example 3.5).", "/", 12, version=3, answer_type="number",
     targets="the sum of 3-15 time-log entries spread over 3-10 of ~45 issues with time logs (each issue page only); "
             "negative corrections, a same-name look-alike account, neighbouring months")
def _(d, r, feasible):
    c = _ctx(d)
    opts = []
    for pid in BIG:
        iss = {i["id"] for i in c["issues"][pid]}
        logs = [t for t in d["timelogs"] if t["issue_id"] in iss]
        for uid in sorted(c["team"][pid]):
            twins = [v for v in c["team"][pid] if v != uid and c["user"][v]["name"] == c["user"][uid]["name"]]
            for month in range(7, 12):
                mine = [t for t in logs if t["user_id"] == uid and t["spent_on"][:7] == f"2026-{month:02d}"]
                traps = (any(t["seconds"] < 0 for t in mine) + any(t["user_id"] in twins for t in logs)
                         + any(t["user_id"] == uid and t["spent_on"][:7] != f"2026-{month:02d}" for t in logs))
                if len(mine) >= 3 and len({t["issue_id"] for t in mine}) >= 2 and traps >= 2 and sum(t["seconds"] for t in mine) >= 3600:
                    opts.append((pid, uid, month))
    pid, uid, month = r.choice(opts)
    ans = hours(d, pid, uid, month)
    pages = sorted({c["issue"][t["issue_id"]]["number"] for t in d["timelogs"] if c["issue"][t["issue_id"]]["project_id"] == pid})
    return {"repo": c["pname"][pid], "project_id": pid, "username": c["un"][uid], "month_name": MONTHS[month - 1],
            "pages": pages, "_g": G(feasible, answer=float(ans), answer_type="number",
                                    distractor=[None, "timelogs", 10 ** 6, {"issue_id": c["issues"][pid][0]["id"], "user_id": 1,
                                                                             "seconds": 3600, "spent_on": V3_TODAY}])}


def _fmt_hours(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


_reg("forge.v3.time_report", lambda p: [
    *[("goto", f"/projects/{p['project_id']}/issues/{n}") for n in p["pages"]], ("answer", _fmt_hours(p["_g"]["answer"]))])
_plan("forge.v3.time_report", 5, "lookup; the issue list (100 per page); every issue's page (time tracking entries); "
      "done with the sum", [])


# ================================================================================ 7. close done issues, respecting blockers
def unblocked_done(c, pid):
    done = {i["id"] for i in c["issues"][pid] if i["state"] == "open" and "workflow::done" in c["ilabels"].get(i["id"], ())}
    blockers = {}
    for x in c["links"]:
        if x["kind"] == "blocks" and x["target_id"] in done:
            blockers.setdefault(x["target_id"], []).append(x["source_id"])
    close = set(done)
    while True:
        stay = {i for i in close if any(c["issue"][b]["state"] == "open" and b not in close for b in blockers.get(i, []))}
        if not stay:
            return sorted(close), done
        close -= stay


@_v2("forge.v3.close_unblocked", "mutate", "test", "RecallBench v3 (own wording: close finished work)",
     "Close the open issues of the {repo_list} repos that are labeled workflow::done, except any issue that is blocked by "
     "an issue that will still be open afterwards.", "/", 28, version=3,
     targets="12-24 of 24-33 done issues over 3 repos; blocking links only on each issue's page: blocked by an open "
             "not-done issue, a two-step chain ending at one, blocked by a done issue (closes), by a closed one (closes), "
             "'relates to' links")
def _(d, r, feasible):
    c = _ctx(d)
    ps = sorted(r.sample(BIG, 3))
    repos, want, side, dis = [], [], [], None
    for pid in ps:
        close, done = unblocked_done(c, pid)
        repos.append({"project_id": pid, "numbers": [c["issue"][i]["number"] for i in close],
                      "done": [c["issue"][i]["number"] for i in sorted(done)]})
        want += [W("issues", i, {"state": "closed"}) for i in close]
        side += _lock(close)
        dis = dis or (sorted(done - set(close)) or [None])[0]
    return {"repo_list": _and(c["pname"][p] for p in ps), "project_id": ps[0], "repos": repos,
            "_g": G(feasible, want, side=side, distractor=[None, "issues", dis, {"state": "closed"}])}


_reg("forge.v3.close_unblocked", lambda p: [st for q in p["repos"] for st in (
    *[("goto", f"/projects/{q['project_id']}/issues/{n}") for n in q["done"]],
    *(_bulk(q["project_id"], {"state": "open", "label": "workflow::done"}, q["numbers"], "#bulk-state", "close")
      if q["numbers"] else []))])
_plan("forge.v3.close_unblocked", 5, "lookup; the done-labeled open issues of the 3 repos; their pages (blocking links) and "
      "their blockers' pages (a script); one bulk close per repo; done", [BULK])


# ================================================================================ 8. access-token review
def token_targets(d, cut):
    mine = {p["id"] for p in d["projects"] if p["owner_id"] == 1}
    out = []
    for t in d["access_tokens"]:
        if t["project_id"] not in mine or t["revoked"] or t["expires"] < V3_TODAY or t["name"].startswith("ci-"):
            continue
        if set(t["scopes"].split(",")) & {"api", "write_repository"} and \
                ((t["last_used"] or "") < cut if t["last_used"] else t["created"] < cut):
            out.append(t)
    return out


@_v2("forge.v3.revoke_tokens", "mutate", "test", "RecallBench v3 (own wording: quarterly token review)",
     "Review the project access tokens of all the repos I own, following our token review policy in Help, with "
     "{cut_text} as the cutoff date.", "/", 22, version=3,
     targets="3-7 revocations over the 4 repos you own (16-28 tokens); rules in prose with an order (ci- tokens never, "
             "expired ones left alone, never-used tokens by creation date, read-only scopes stay); each revoke is a "
             "confirmation dialog whose form token is bound to the session and the token")
def _(d, r, feasible):
    opts = []
    for cut in _cut_dates():
        t = token_targets(d, cut)
        ci = [x for x in d["access_tokens"] if x["name"].startswith("ci-") and x["project_id"] in {p["id"] for p in d["projects"]
                                                                                              if p["owner_id"] == 1}]
        if 2 <= len(t) <= 7:
            opts.append(cut)
    cut = r.choice(opts)
    t = token_targets(d, cut)
    ci = [x for x in d["access_tokens"] if x["name"].startswith("ci-") and x["project_id"] in {p["id"] for p in d["projects"]
                                                                                          if p["owner_id"] == 1}]
    return {"cut": cut, "cut_text": _day(cut), "tokens": [[x["project_id"], x["id"]] for x in t],
            "repos": sorted({p["id"] for p in d["projects"] if p["owner_id"] == 1}),
            "_g": G(feasible, [W("access_tokens", x["id"], {"revoked": 1}) for x in t],
                    distractor=[None, "access_tokens", (ci or [x for x in d["access_tokens"] if x not in t])[0]["id"],
                                {"revoked": 1}])}


_reg("forge.v3.revoke_tokens", lambda p: [
    ("goto", "/help/token-policy"), *[("goto", f"/projects/{q}/settings/access_tokens") for q in p["repos"]],
    *[st for q, t in p["tokens"] for st in (("goto", f"/projects/{q}/settings/access_tokens/{t}/revoke"),
                                            ("click", button("Revoke token")), SUBMIT_OK)]])
_plan("forge.v3.revoke_tokens", 6, "lookup; the policy + the project list (owners); the 4 repos' token pages; the revoke "
      "dialogs (confirm tokens); one revoke per token; done", ["forge POST /projects/{id}/settings/access_tokens/{id}/revoke"])


# ================================================================================ 9. offboard leavers
def rota_person(c, pid, week, leaver):
    """The repo's on-call person for that week, skipping the leaver(s) (an id or a collection of ids): the next week's
    person covers; None if the rota runs out."""
    gone = {leaver} if isinstance(leaver, int) else set(leaver)
    m = _meta(c, pid, "on-call-rota")
    k = m["weeks"].index(week)
    while k < len(m["rota"]) and m["rota"][k] in gone:
        k += 1
    return m["rota"][k] if k < len(m["rota"]) else None


def _leaver_repos(c, uid):
    return sorted(pid for pid, tm in c["team"].items() if uid in tm and pid <= 14)  # you maintain repos 1-14


@_v2("forge.v3.offboard", "mutate", "train", "RecallBench v3 (own wording: offboarding leavers)",
     "{names} have left the company. In each repo I maintain where any of them is a member, hand each of their open "
     "issues to that repo's on-call person for the week of {week_text} (see the repo's On-call rota wiki page), then "
     "remove them from the repo.", "/", 60, version=3,
     targets="3 leavers: 7-14 memberships to remove over 5-10 repos (each a confirmation page) and 12-30 open issues to "
             "reassign (closed ones stay); the rota page says the next week's person covers when the on-call person has "
             "left, and that person can be another leaver; memberships in repos you do not maintain stay")
def _(d, r, feasible):
    c = _ctx(d)
    weeks = _meta(c, 1, "on-call-rota")["weeks"][:7]
    cand = []
    for uid, u in sorted(c["user"].items()):
        if uid == 1 or u["state"] != "active":
            continue
        repos = _leaver_repos(c, uid)
        if not 2 <= len(repos) <= 5 or any(c["team"][p][uid]["role"] == "Owner" for p in repos):
            continue
        n = sum(i["assignee_id"] == uid and i["state"] == "open" for p in repos for i in c["issues"][p])
        if 2 <= n <= 12:
            cand.append(uid)
    opts, best = [], []
    for _ in range(300):
        gone = sorted(r.sample(cand, 3))
        week = r.choice(weeks)
        repos = sorted({p for u in gone for p in _leaver_repos(c, u)})
        hand = {p: rota_person(c, p, week, gone) for p in repos}
        n_iss = sum(i["assignee_id"] in gone and i["state"] == "open" for p in repos for i in c["issues"][p])
        n_mem = sum(len(_leaver_repos(c, u)) for u in gone)
        if None in hand.values() or not 12 <= n_iss <= 30 or not 7 <= n_mem <= 14:
            continue
        opts.append((tuple(gone), week))
        if any(_meta(c, p, "on-call-rota")["rota"][_meta(c, p, "on-call-rota")["weeks"].index(week)] in gone for p in repos):
            best.append((tuple(gone), week))  # the week's on-call person is a leaver somewhere: the cover rule matters
    gone, week = r.choice(sorted(set(best or opts)))
    repos = sorted({p for u in gone for p in _leaver_repos(c, u)})
    hand = {p: rota_person(c, p, week, gone) for p in repos}
    iss = [i for p in repos for i in c["issues"][p] if i["assignee_id"] in gone and i["state"] == "open"]
    closed = [i for p in repos for i in c["issues"][p] if i["assignee_id"] in gone and i["state"] != "open"]
    want = [W("members", [p, u], None) for u in gone for p in _leaver_repos(c, u)]
    want += [W("issues", i["id"], {"assignee_id": hand[i["project_id"]]}) for i in iss]
    dis = closed[0] if closed else iss[0]
    people = [{"uid": u, "username": c["un"][u], "name": c["user"][u]["name"]} for u in gone]
    return {"names": _and(f"{x['name']} (@{x['username']})" for x in people), "people": people, "week": week,
            "week_text": _day(week),
            "repos": [[p, c["un"][hand[p]], [[u, c["un"][u], any(i["project_id"] == p and i["assignee_id"] == u for i in iss)]
                                             for u in gone if p in _leaver_repos(c, u)]] for p in repos],
            "_g": G(feasible, want, side=_lock([i["id"] for i in iss]),
                    distractor=[None, "issues", dis["id"], {"assignee_id": hand[dis["project_id"]] if closed else 1}])}


_reg("forge.v3.offboard", lambda p: [
    *[("goto", f"/users/{x['uid']}") for x in p["people"]],
    *[st for q, who, leavers in p["repos"] for st in (
        ("goto", f"/projects/{q}/wikis/on-call-rota"),
        *[st2 for uid, un, has in leavers for st2 in (
            *(_bulk(q, {"state": "open", "assignee": un}, [], "#bulk-assignee", who, all_on_page=True) if has else []),
            ("goto", f"/projects/{q}/members/{uid}/remove"), ("click", button("Remove member")), SUBMIT_OK)])]])
_plan("forge.v3.offboard", 7, "lookup; the 3 leavers' profiles (repos); each repo's rota page and the leavers' open "
      "issues there (a script); the bulk reassignments (one per repo and leaver, replayed in a loop); the removal pages "
      "and removals (replayed in a loop); done",
      [BULK, "forge POST /projects/{id}/members/{id}/remove"])


# ================================================================================ 10. access review by policy
def access_plan(d, c, pid):
    m = _meta(c, pid, "access-policy")
    rm, exp = [], []
    for uid, mem in sorted(c["team"][pid].items()):
        u = c["user"][uid]
        if uid == 1 or mem["role"] in ("Maintainer", "Owner"):
            continue
        if u["state"] == "blocked" or (mem["role"] in ("Guest", "Reporter") and (mem["last_activity"] or "") < m["stale"]):
            rm.append(uid)
        elif u["external"] and (not mem["expires_at"] or mem["expires_at"] > m["ext"]):
            exp.append(uid)
    unassign = [i for i in c["issues"][pid] if i["assignee_id"] in rm and i["state"] == "open"] if m["unassign"] else []
    return m, rm, exp, unassign


@_v2("forge.v3.access_review", "mutate", "train", "RecallBench v3 (own wording: quarterly access review)",
     "Do the quarterly access review of the {repo_list} repos, each following the Access policy page on its own wiki.",
     "/", 80, version=3,
     targets="22-36 member changes over 8 repos whose policy pages differ (cutoff dates, expiry dates, unassign or not): "
             "removals (blocked accounts, Guests/Reporters inactive since a date, their open issues unassigned when that "
             "repo's page says so) and expiry dates for external members; Maintainers are exempt; a person can be a "
             "member of several of the repos with a different outcome in each; the pages' dates are written out")
def _(d, r, feasible):
    c = _ctx(d)
    ok = [p for p in range(1, 15) if 1 <= sum(map(len, access_plan(d, c, p)[1:3])) <= 8]
    opts = []
    for _ in range(300):
        ps = sorted(r.sample(ok, 8))
        plans = {p: access_plan(d, c, p) for p in ps}
        n = sum(len(plans[p][1]) + len(plans[p][2]) for p in ps)
        dates = {plans[p][0]["ext"] for p in ps} | {plans[p][0]["stale"] for p in ps}
        if 22 <= n <= 36 and len(dates) >= 8 and any(plans[p][3] for p in ps):
            opts.append(tuple(ps))
    ps = sorted(set(opts))[r.randrange(len(set(opts)))] if opts else sorted(r.sample(ok, 8))
    want, side, repos, stay = [], [], [], []
    for pid in ps:
        m, rm, exp, unassign = access_plan(d, c, pid)
        tm = c["team"][pid]
        want += [W("members", [pid, u], None) for u in rm]
        want += [W("members", [pid, u], {"expires_at": m["ext"], "role": tm[u]["role"]}) for u in exp]
        want += [W("issues", i["id"], {"assignee_id": None}) for i in unassign]
        side += _lock([i["id"] for i in unassign])
        stay += [(pid, u) for u in sorted(tm) if u not in rm + exp and u != 1 and tm[u]["role"] != "Owner"]
        repos.append({"project_id": pid, "remove": rm, "expire": exp, "ext": m["ext"], "unassign": bool(unassign)})
    stay = stay or [(ps[0], 1)]
    return {"repo_list": _and(c["pname"][p] for p in ps), "project_id": ps[0], "repos": repos,
            "_g": G(feasible, want, side=side, distractor=[None, "members", list(stay[0]), None])}


_reg("forge.v3.access_review", lambda p: [st for q in p["repos"] for st in (
    ("goto", f"/projects/{q['project_id']}/wikis/access-policy"), ("goto", f"/projects/{q['project_id']}/members"),
    *[st2 for u in q["remove"] for st2 in (("goto", f"/projects/{q['project_id']}/members/{u}/remove"),
                                          *([("tap", "#unassign-issues")] if q["unassign"] else []),
                                          ("click", button("Remove member")), SUBMIT_OK)],
    *[st2 for u in q["expire"] for st2 in (("goto", f"/projects/{q['project_id']}/members/{u}/edit"),
                                          ("fill", "input[name=expires_at]", q["ext"]), ("click", button("Save")), SUBMIT_OK)])])
_plan("forge.v3.access_review", 7, "lookup; the 8 policy pages + members pages (a script); the edit / removal forms; the "
      "writes (one per member, replayed in a loop per kind); done", ["forge POST /projects/{id}/members/{id}/remove", "forge POST /projects/{id}/members/{id}/edit"])


# ================================================================================ 11. top closer (retrieve, keyset feed)
def closers(d, pid, months, naive=False, label=None):
    """{user id: issues closed in those months, not counting a close the issue's reopening later in the period undid};
    naive: every close event (merge requests too), reopenings ignored; label: only issues that carry that label."""
    c = _ctx(d)
    lab_iids = None if label is None else {i["number"] for i in c["issues"][pid] if label in c["ilabels"].get(i["id"], ())}
    ev = [e for e in d["events"] if e["project_id"] == pid and int(e["created"][5:7]) in months]
    n = {}
    for k, e in enumerate(ev):
        if e["action"] != "closed" or (not naive and e["target_type"] != "issue"):
            continue
        if not naive and lab_iids is not None and e["target_iid"] not in lab_iids:
            continue
        if not naive and any(x["action"] == "reopened" and x["target_type"] == "issue" and x["target_iid"] == e["target_iid"]
                             for x in ev[k + 1:]):
            continue
        n[e["user_id"]] = n.get(e["user_id"], 0) + 1
    return n


def closers_in(d, ps, months, naive=False, label=None):
    """closers() summed over the repos ps (memoized per data object)."""
    n = {}
    for pid in ps:
        key = (id(d), pid, tuple(months), naive, label)
        if key not in _CLOSERS or _CLOSERS[key][0] is not d:
            _CLOSERS[key] = (d, closers(d, pid, months, naive=naive, label=label))
        for u, k in _CLOSERS[key][1].items():
            n[u] = n.get(u, 0) + k
    return n


_CLOSERS: dict = {}


@_v2("forge.v3.top_closer", "retrieve", "train", "RecallBench v3 (own wording: activity statistics)",
     "Who closed the most {label} issues (issues labeled {label}) across the {repo_list} repos from {first} through {last} "
     "2026, according to their activity feeds? Don't count a close if the issue was reopened later in that period. Give "
     "their username.", "/", 90, version=3,
     answer_type="set",
     targets="one username; the label's 6-30 counted closes in a 3-11 month window over 3 repos' feeds (~900 keyset-paged "
             "events, 20 per page, cursor links only; the feed shows issue numbers, the labels are on the issues); closes "
             "of other issues and of merge requests, closes undone by a reopen, per-repo leaders that differ from the "
             "overall one, a same-name look-alike account")
def _(d, r, feasible):
    from itertools import combinations
    c = _ctx(d)
    _CLOSERS.clear()
    labs_of = {pid: {c["label_name"][x["id"]] for x in d["labels"] if x["project_id"] == pid and "::" not in x["name"]}
               for pid in BIG}
    opts = []
    for ps in combinations(BIG, 3):
        labs = sorted(set.intersection(*(labs_of[p] for p in ps)))
        for a in range(1, 10):
            for b in range(a + 2, 12):
                months = range(a, b + 1)
                allc = closers_in(d, ps, months)
                naive = closers_in(d, ps, months, naive=True)
                for lab in labs:
                    n = closers_in(d, ps, months, label=lab)
                    if not n:
                        continue
                    top = sorted(n.values(), reverse=True)
                    best = max(n, key=n.get)
                    unl = max(allc.values())
                    trap = [u for u in allc if allc[u] == unl] != [best] and max(naive, key=naive.get) != best
                    one = {pid: closers_in(d, [pid], months, label=lab) for pid in ps}
                    split = any(x and max(x, key=x.get) != best for x in one.values())  # a repo's own leader differs
                    if (len(top) == 1 or top[0] > top[1]) and top[0] >= 3 and trap and split:
                        opts.append((ps, a, b, lab, best))
    ps, a, b, lab, best = r.choice(opts)
    return {"repo_list": _and(c["pname"][p] for p in ps), "project_id": ps[0], "project_ids": list(ps),
            "first": MONTHS[a - 1], "last": MONTHS[b - 1], "label": lab,
            "_g": G(feasible, answer=[c["un"][best]], answer_type="set", universe=[None, "SELECT username FROM users"],
                    distractor=[None, "issues", c["issues"][ps[0]][0]["id"], {"state": "closed"}])}


_reg("forge.v3.top_closer", lambda p: [st for q in p["project_ids"] for st in (
    ("goto", f"/projects/{q}/activity?filter=issue"),
    ("goto", f"/projects/{q}/issues?" + urlencode({"state": "all", "label": p["label"], "per_page": 100})))]
    + [("answer", p["_g"]["answer"][0])])
_plan("forge.v3.top_closer", 6, "lookup; the 3 feeds' issue events page 1; the older pages (cursor links, one per turn "
      "until the period is passed; a script follows them in one turn); the label's issue lists; done with the name", [])


# ================================================================================ 12. move issues to another repo
@_v2("forge.v3.move_issues", "mutate", "train", "RecallBench v3 (own wording: move issues between repos)",
     "Move the open issues of the {src} repo that are labeled {label} and not assigned to anyone into the {dst} repo.",
     "/", 18, version=3,
     targets="3-7 moves (each makes a new issue in the target with the same author and the labels that exist there, and "
             "closes the original with a note); assigned and closed issues with the label stay")
def _(d, r, feasible):
    c = _ctx(d)
    opts = []
    for a in BIG:
        names = {c["label_name"][x["id"]] for x in d["labels"] if x["project_id"] == a and "::" not in x["name"]}
        for lab in sorted(names):
            with_l = [i for i in c["issues"][a] if lab in c["ilabels"].get(i["id"], ())]
            t = [i for i in with_l if i["state"] == "open" and not i["assignee_id"]]
            if 3 <= len(t) <= 7 and any(i["state"] == "open" and i["assignee_id"] for i in with_l):
                opts += [(a, lab, b) for b in BIG if b != a]
    a, lab, b = r.choice(opts)
    t = [i for i in c["issues"][a] if lab in c["ilabels"].get(i["id"], ()) and i["state"] == "open" and not i["assignee_id"]]
    adds = [A("issues", {"project_id": b, "title": i["title"], "author_id": i["author_id"], "state": "open"}) for i in t]
    side_add = [A("issue_comments", {"issue_id": i["id"], "author_id": 1}) for i in t]
    side_add += [A("issue_labels", {"issue_id": "@new:issues"}) for i in t for x in c["ilabels"].get(i["id"], ())
                 if (b, x) in c["label_id"]]
    dis = next(i for i in c["issues"][a] if lab in c["ilabels"].get(i["id"], ()) and i["state"] == "open" and i["assignee_id"])
    g = G(feasible, [W("issues", i["id"], {"state": "closed"}) for i in t], adds=adds, side=_lock([i["id"] for i in t]),
          side_add=side_add, distractor=[None, "issues", dis["id"], {"state": "closed"}])
    return {"src": c["pname"][a], "dst": c["pname"][b], "label": lab, "project_id": a, "dst_id": b,
            "numbers": [i["number"] for i in t], "_g": g}


_reg("forge.v3.move_issues", lambda p: [
    ("goto", f"/projects/{p['project_id']}/issues?{urlencode({'state': 'open', 'label': p['label'], 'assignee': 'none'})}"),
    *[st for n in p["numbers"] for st in (("goto", f"/projects/{p['project_id']}/issues/{n}"),
                                          ("select", "#move-target", str(p["dst_id"])), ("click", "#move-btn"), SUBMIT_OK)]])
_plan("forge.v3.move_issues", 5, "lookup; the label-filtered unassigned open issues; their pages (move form); one move per "
      "issue; done", ["forge POST /projects/{id}/issues/{id}/move"])


# ================================================================================ 13. milestone rollover
@_v2("forge.v3.milestone_rollover", "mutate", "train", "RecallBench v3 (own wording: milestone rollover)",
     "Close the {milestone} milestone of the {repo} repo. Before you do, move its open issues to the next active milestone "
     "by due date, except issues labeled workflow::blocked: take those out of any milestone instead.", "/", 12, version=3,
     targets="8-25 issue changes in two groups plus the milestone close; a closed milestone can sit between it and the "
             "next active one; closed issues of the milestone stay")
def _(d, r, feasible):
    c = _ctx(d)
    opts = []
    for pid in BIG:
        act = sorted((m for m in d["milestones"] if m["project_id"] == pid and m["state"] == "active"), key=lambda m: m["due_date"])
        opts += [(pid, act[k], act[k + 1]) for k in range(len(act) - 1)]
    pid, m, nxt = r.choice(opts)
    iss = [i for i in c["issues"][pid] if i["milestone_id"] == m["id"] and i["state"] == "open"]
    blocked = [i for i in iss if "workflow::blocked" in c["ilabels"].get(i["id"], ())]
    move = [i for i in iss if i not in blocked]
    closed = [i for i in c["issues"][pid] if i["milestone_id"] == m["id"] and i["state"] != "open"]
    want = [W("issues", i["id"], {"milestone_id": nxt["id"]}) for i in move] + \
           [W("issues", i["id"], {"milestone_id": None}) for i in blocked] + [W("milestones", m["id"], {"state": "closed"})]
    dis = (closed or blocked)[0]
    return {"repo": c["pname"][pid], "project_id": pid, "milestone": m["title"], "milestone_id": m["id"], "next": nxt["title"],
            "move": [i["number"] for i in move], "blocked": [i["number"] for i in blocked],
            "_g": G(feasible, want, side=_lock([i["id"] for i in iss]),
                    distractor=[None, "issues", dis["id"], {"milestone_id": nxt["id"]}])}


_reg("forge.v3.milestone_rollover", lambda p: [
    ("goto", f"/projects/{p['project_id']}/milestones"),
    *(_bulk(p["project_id"], {"state": "open", "milestone": p["milestone"]}, p["move"], "#bulk-milestone", p["next"]) if p["move"] else []),
    *(_bulk(p["project_id"], {"state": "open", "milestone": p["milestone"]}, p["blocked"], "#bulk-milestone", "none")
      if p["blocked"] else []),
    ("goto", f"/projects/{p['project_id']}/milestones"), ("click", f"#close-milestone-{p['milestone_id']}"), SUBMIT_OK])
_plan("forge.v3.milestone_rollover", 5, "lookup; the milestones page + the milestone's open issues; two bulk edits; the "
      "milestone close; done", [BULK, "forge POST /projects/{id}/milestones/{id}/close"])


# ================================================================================ 14. approve my review requests
def approve_targets(c, pid):
    out = []
    for mr in _opened(c, pid):
        pl = c["latest"].get((pid, mr["source_branch"]))
        if 1 in c["reviewers"].get(mr["id"], []) and not mr["draft"] and pl and pl["status"] == "passed" \
                and c["approvals"].get(mr["id"], {}).get(1) != mr["head_sha"]:
            out.append(mr)
    return out


@_v2("forge.v3.approve_reviews", "mutate", "train", "RecallBench v3 (own wording: work through review requests)",
     "Approve the open merge requests in the {repos} repos on which I am a requested reviewer, if they are not drafts and "
     "their latest pipeline passed. Skip any whose latest commit I have already approved.", "/", 66, version=3,
     targets="15-30 approvals over 2-3 repos (75-125 open MRs, I review about half of them); approvals bound to the head sha (an approval of an older commit was reset and "
             "needs a new one; on an MR whose head I approved the button revokes); failed pipelines, drafts, MRs where "
             "I am not a reviewer")
def _(d, r, feasible):
    c = _ctx(d)
    from itertools import combinations
    opts = [ps for k in (2, 3) for ps in combinations(BIG, k) if 15 <= sum(len(approve_targets(c, p)) for p in ps) <= 30]
    ps = r.choice(opts)
    t = [mr for p in ps for mr in approve_targets(c, p)]
    done = [mr for p in ps for mr in _opened(c, p) if c["approvals"].get(mr["id"], {}).get(1) == mr["head_sha"]]
    other = [mr for p in ps for mr in _opened(c, p) if mr not in t]
    return {"repos": _and(c["pname"][p] for p in ps), "project_ids": list(ps), "mrs": [[mr["project_id"], mr["iid"]] for mr in t],
            "_g": G(feasible, [W("mr_approvals", [mr["id"], 1], {"sha": mr["head_sha"]}) for mr in t],
                    distractor=[None, "mr_approvals", [done[0]["id"], 1], None] if done else
                    [None, "mr_approvals", [other[0]["id"], 1], {"sha": other[0]["head_sha"]}])}


_reg("forge.v3.approve_reviews", lambda p: [
    *[("goto", f"/projects/{q}/merge_requests") for q in p["project_ids"]],
    *[st for q, n in p["mrs"] for st in (("goto", f"/projects/{q}/merge_requests/{n}"), ("api", "#approve-btn"))]])
_plan("forge.v3.approve_reviews", 6, "lookup; the repos' open MR list pages; the MR pages (reviewers, pipeline, my "
      "approval's commit; a script); the approvals (one per MR with its head sha, replayed in a loop); done", ["forge POST /api/projects/{id}/merge_requests/{id}/approve"])


# ================================================================================ 15. owed reviews (retrieve)
def owed(c, pid):
    out = set()
    for mr in _opened(c, pid):
        if mr["draft"]:
            continue
        for u in c["reviewers"].get(mr["id"], []):
            if c["approvals"].get(mr["id"], {}).get(u) != mr["head_sha"]:
                out.add(c["un"][u])
    return sorted(out)


def owed_counts(c, naive=False):
    """{username: open non-draft MRs over the four big repos where they are a reviewer without approving the head};
    naive: an approval of an older commit counts as approved."""
    n = {}
    for pid in BIG:
        for mr in _opened(c, pid):
            if mr["draft"]:
                continue
            for u in c["reviewers"].get(mr["id"], []):
                if (u not in c["approvals"].get(mr["id"], {})) if naive else \
                        c["approvals"].get(mr["id"], {}).get(u) != mr["head_sha"]:
                    n[c["un"][u]] = n.get(c["un"][u], 0) + 1
    return n


@_v2("forge.v3.owed_reviews", "retrieve", "test", "RecallBench v3 (own wording: who still owes a review)",
     "Across the {repo_list} repos, which reviewers owe reviews on at least {k} open merge requests that are not drafts? "
     "Someone owes a review on a merge request if they are one of its reviewers and have not approved its latest commit. "
     "List their usernames.",
     "/", 30, version=3, answer_type="set",
     targets="3-12 usernames from ~160 open MRs' pages (8-9 list pages) over 4 repos; per-person counts across repos; approvals of an older "
             "commit (reset), approvals by non-reviewers, drafts and merged MRs with reviewers, same-name look-alike accounts")
def _(d, r, feasible):
    c = _ctx(d)
    n, nv = owed_counts(c), owed_counts(c, naive=True)
    ks = [k for k in range(4, 16) if 3 <= sum(v >= k for v in n.values()) <= 12 and any(v == k - 1 for v in n.values())
          and {u for u, v in n.items() if v >= k} != {u for u, v in nv.items() if v >= k}]
    k = r.choice(ks)
    names = [c["pname"][p] for p in BIG]
    return {"repo_list": f"{names[0]}, {names[1]}, {names[2]} and {names[3]}", "k": k, "project_id": BIG[0],
            "iids": [[p, mr["iid"]] for p in BIG for mr in _opened(c, p)],
            "_g": G(feasible, answer=sorted(u for u, v in n.items() if v >= k), answer_type="set",
                    universe=[None, "SELECT username FROM users"],
                    distractor=[None, "mr_reviewers", [_opened(c, BIG[0])[0]["id"], 1], {}])}


_reg("forge.v3.owed_reviews", lambda p: [
    *[("goto", f"/projects/{q}/merge_requests") for q in BIG],
    *[("goto", f"/projects/{q}/merge_requests/{n}") for q, n in p["iids"][::8]], ("answer", ", ".join(p["_g"]["answer"]))])
_plan("forge.v3.owed_reviews", 5, "lookup; the 4 open MR lists (2-3 pages each); the ~160 MR pages (reviewers, approvals "
      "by commit; a script); count per person; done with the names", [])


# ================================================================================ 16. log a timesheet
@_v2("forge.v3.log_timesheet", "mutate", "train", "RecallBench v3 (own wording: log time from a timesheet)",
     "Log my time from my weekly timesheets for the weeks of {first_text} through {last_text} (pages on the wiki of my "
     "{home} repo) on the matching issues. Skip entries marked non-billable and entries I have already logged.", "/", 64,
     version=3,
     targets="14-28 time logs from 3-4 weekly pages (of 8), on issues named by title and repo over 14 repos (2 titles per "
             "week also exist in other repos); already-logged entries (a log of yours with that date and duration) and "
             "non-billable ones are skipped; neighbouring weeks' pages")
def _(d, r, feasible):
    c = _ctx(d)
    pages = sorted((w for w in d["wiki_pages"] if w["slug"].startswith("timesheet-")), key=lambda w: w["slug"])
    n = r.choice([3, 4])
    k = r.randrange(len(pages) - n + 1)
    ws = pages[k:k + n]
    ms = [json.loads(w["meta"]) for w in ws]
    t = [e for m in ms for e in m["entries"] if e["kind"] == "log"]
    skip = [e for m in ms for e in m["entries"] if e["kind"] != "log"] or t
    last = date.fromisoformat(ms[-1]["start"])
    return {"first_text": _day(ms[0]["start"]), "last_text": _day(str(last)), "home": c["pname"][ws[0]["project_id"]],
            "home_id": ws[0]["project_id"], "slugs": [w["slug"] for w in ws],
            "entries": [[c["issue"][e["issue_id"]]["project_id"], c["issue"][e["issue_id"]]["number"], e["day"], e["seconds"]]
                        for e in t],
            "_g": G(feasible, adds=[A("timelogs", {"issue_id": e["issue_id"], "user_id": 1, "seconds": e["seconds"], "spent_on": e["day"]})
                                    for e in t],
                    distractor=[None, "timelogs", 10 ** 6, {"issue_id": skip[0]["issue_id"], "user_id": 1,
                                                             "seconds": skip[0]["seconds"], "spent_on": skip[0]["day"]}])}


def _dur(secs):
    h, m = divmod(secs // 60, 60)
    return " ".join(x for x in (f"{h}h" if h else "", f"{m}m" if m else "") if x)


_reg("forge.v3.log_timesheet", lambda p: [
    *[("goto", f"/projects/{p['home_id']}/wikis/{x}") for x in p["slugs"]],
    *[st for q, n, day, secs in p["entries"] for st in (
        ("goto", f"/projects/{q}/issues/{n}"), ("fill", "#log-duration", _dur(secs)), ("fill", "#log-date", day),
        ("api", "#log-btn"))]])
_plan("forge.v3.log_timesheet", 6, "lookup; the 3-4 timesheet pages + a project search per repo; the issues' pages "
      "(existing logs; a script); the time logs (one per entry, replayed in a loop); done", ["forge POST /api/projects/{id}/issues/{id}/timelogs"])

FORGE_V3 = [k for k, t in v2.TEMPLATES.items() if k.startswith("forge.v3.")]
