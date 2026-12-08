"""Experts for the forge train templates (second half)."""
from __future__ import annotations

import re

from ..core import T_HELPER, card_note, expert, find_card, parse_cards  # noqa: F401


def _names(text):
    return re.split(r", | and ", text)


def _nocard(cards):
    return "No card for this." if cards else "No cards."


def _tup(xs):
    return "(" + ", ".join(str(x) for x in xs) + ("," if len(xs) == 1 else "") + ")"


def _start(c, note, names):
    """Turns 1-2 of every forge trace: the start page (who is signed in), then the repos' project ids from the project
    list and one project page (its tabs). Returns (me, {repo: project id}, the last output)."""
    out = yield c.first(note + " " + T_HELPER.format(page="projects"), 'print(view("/", tag="body"))')
    me = re.search(r"Signed in as (\S+)", out).group(1)
    said = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    out = yield c.py(
        f"Signed in as {me}. Let me find the {said} repositor{'y' if len(names) == 1 else 'ies'}.",
        f"""ps = [c[0] for c in rows(pages("/"), 5) if c[0].split(" [")[0] in {tuple(names)!r}]
print(ps)
print(view(re.search(r"\\[(.+?)\\]", ps[0]).group(1)))""")
    found = dict(re.findall(r"'([\w.-]+) \[/projects/(\d+)\]'", out))
    if sorted(found) != sorted(names):
        raise RuntimeError(f"repos not found: {names} in {found}")
    return me, {k: int(found[k]) for k in names}, out


@expert("forge.v3.pb_rebalance")
def pb_rebalance(c):
    names = _names(c.p["repos_text"])
    cards = parse_cards((yield c.lookup("assign an issue")))
    card = find_card(cards, "POST", "/assignee")
    me, pid, out = yield from _start(c, card_note(card, "sets an issue's assignee"), names)
    p0 = pid[names[0]]
    out = yield c.py(
        ", ".join(f"{k} is project {v}" for k, v in pid.items()) + ". Project page has Members and Issues links. "
        f"Let me look at the members page and the issues list of {names[0]}, and how blocked accounts show on the members pages.",
        f'print(view("/projects/{p0}/members"))\nprint(view("/projects/{p0}/issues")[:1900])\n'
        f'print([x.split(" | ")[0] for p in {_tup(pid.values())} for x in view("/projects/%d/members" % p).splitlines() if "locked" in x])')
    first = re.search(r"\[(/projects/%d/issues/\d+)\] #\d+ · open · \S+ \[\?state=open&assignee" % p0, out).group(1)
    blocked = bool(re.search(r"\[/users/\d+\] (?:External )?Blocked", out))
    badges = [b for b in ("External", "Blocked") if re.search(r"\[/users/\d+\] (?:\w+ )?%s\b" % b, out)]
    out = yield c.py(
        "Members page has username" + (f" with {' / '.join(badges)} badge" if badges else "") + ", and role"
        + ("" if blocked else "; no member of these repos shows a Blocked badge") + ". Issues list has number, assignee, "
        "up to 100 per page. Let me look at one issue page.",
        f'print(view("{first}"))')
    if not card and not re.search(r"JS api /api/projects/\d+/issues/\d+/assignee \{assignee_username", out):
        raise RuntimeError("no assignee api on the issue page")
    why = ('why = "not a member" if a not in role else role[a] if role[a] in ("Guest", "Reporter") else "Blocked" if "Blocked" in badge[a] else ""'
           if blocked else 'why = "not a member" if a not in role else role[a] if role[a] in ("Guest", "Reporter") else ""')
    out = yield c.py(
        "Issue page has Assignee" + ("" if card else " and the assignee api with assignee_username") + ". "
        "Let me get the members and open issues of each repo and deal out the stuck issues by running load.",
        f"""plan = []
for pid in {_tup(pid.values())}:
    role, badge = {{}}, {{}}
    for x in view("/projects/%d/members" % pid).splitlines():
        m = re.match(r"(\\S+) \\[/users/\\d+\\]([^|]*)\\| [^|]+ \\| (\\w+) \\|", x)
        if m:
            role[m.group(1)], badge[m.group(1)] = m.group(3), m.group(2).strip()
    pool = sorted(u for u in role if role[u] in ("Developer", "Maintainer") and not badge[u] and u != "{me}")
    issues = []
    for x in pages("/projects/%d/issues?state=open&per_page=100" % pid).splitlines():
        m = re.search(r"#(\\d+) · open", x)
        if m:
            a = re.search(r"assignee=([^\\]]+)\\]", x)
            issues.append((int(m.group(1)), a.group(1) if a else ""))
    load = {{u: sum(a == u for n, a in issues) for u in pool}}
    print(pid, len(issues), "open", load)
    for n, a in sorted(x for x in issues if x[1]):
        {why}
        if why:
            u = min(pool, key=lambda u: (load[u], u))
            load[u] += 1
            plan.append([pid, n, u])
            print(pid, n, a, why, "->", u)
json.dump(plan, open("plan.json", "w"))
print(len(plan), "issues to reassign")""")
    n = int(re.search(r"(\d+) issues to reassign", out).group(1))
    want = re.findall(r"^(\d+) (\d+) \S+ .*-> (\S+)$", out, re.M)
    act = (f'replay("{card.id}", {card.params[0]}=pid, {card.params[1]}=n, assignee_username=u)' if card
           else 'api("/api/projects/%d/issues/%d/assignee" % (pid, n), assignee_username=u)')
    how = f"with card {card.id}" if card else "with the assignee api"
    out = yield c.py(
        f"Now reassign the {n} issues {how} and verify.",
        f"""for pid, n, u in json.load(open("plan.json")):
    {act}
    now = re.search(r"Assignee: (\\S+)", view("/projects/%d/issues/%d" % (pid, n))).group(1)
    print(pid, n, "|", now)
    if now != u:
        raise RuntimeError("%d #%d is assigned to %s, not %s" % (pid, n, now, u))""")
    got = [tuple(re.split(r" \| | ", x)) for x in out.splitlines() if " | " in x]
    if got != want or len(want) != n or "RuntimeError" in out:
        raise RuntimeError(f"reassign read-back failed ({len(got)} of {n})")
    yield c.done(f"All {n} reassigned. Done.",
                 f"Reassigned {n} open issues of the {c.p['repos_text']} repos that were assigned to blocked accounts, "
                 "non-members, Guests or Reporters to the least-loaded Developer or Maintainer of the same repo.")


@expert("forge.v3.pb_sprint_plan")
def pb_sprint_plan(c):
    names, cap = _names(c.p["repos_text"]), int(c.p["cap"])
    cards = parse_cards((yield c.lookup("bulk update issues")))
    card = find_card(cards, "POST", "/bulk_update")
    me, pid, out = yield from _start(c, card_note(card, "edits the selected issues"), names)
    p0 = pid[names[0]]
    out = yield c.py(
        ", ".join(f"{k} is project {v}" for k, v in pid.items()) + ". Project page has Milestones and Issues links. "
        f"Let me look at the milestones page and the issues list of {names[0]}.",
        f'print(view("/projects/{p0}/milestones"))\nv = view("/projects/{p0}/issues")\nprint(v[:1900])\nprint(v[v.rindex("FORM"):])')
    if not re.search(r"FORM /projects/\d+/issues/bulk_update .*\n\{issue_numbers=\}.*\n(.*\n)*Milestone \{milestone=\}", out):
        raise RuntimeError("no bulk form on the issues list")
    out = yield c.py(
        "Milestones page has title, due date, state and a count of all issues, closed too; open counts come from the "
        "open issues list. Issues list has number, milestone, labels, up to 100 per page; bulk form has issue_numbers, "
        "milestone. "
        f"Let me get the active milestones and open issues of each repo and fill the milestones up to {cap} open issues.",
        f"""P = {{"priority::high": 0, "priority::medium": 1, "priority::low": 2}}
plan = []
for pid in {_tup(pid.values())}:
    ms = [c[0] for c in sorted(rows(view("/projects/%d/milestones" % pid), 4), key=lambda c: c[1]) if c[2] == "active"]
    load, todo = {{m: 0 for m in ms}}, []
    for x in pages("/projects/%d/issues?state=open&per_page=100" % pid).splitlines():
        n = re.search(r"#(\\d+) · open", x)
        if n:
            m = re.search(r"· ([^·\\[]+) \\[\\?state=open&milestone=", x)
            labs = re.findall(r"(\\S+) \\[\\?state=open&label=", x)
            if m:
                load[m.group(1)] = load.get(m.group(1), 0) + 1
            elif "workflow::blocked" not in labs and "workflow::done" not in labs:
                todo.append((min([P[l] for l in labs if l in P] or [3]), int(n.group(1))))
    print(pid, load, len(todo), "to schedule")
    for pr, n in sorted(todo):
        m = next((m for m in ms if load[m] < {cap}), None)
        if m:
            load[m] += 1
            plan.append([pid, n, m])
            print(pid, n, pr, "->", m)
json.dump(plan, open("plan.json", "w"))
print(len(plan), "issues to schedule")""")
    n = int(re.search(r"(\d+) issues to schedule", out).group(1))
    want = re.findall(r"^(\d+) (\d+) \d -> (.+)$", out, re.M)
    post_ = 'post("/projects/%d/issues/bulk_update" % pid, issue_numbers=nums, milestone=m)'
    note, act, how = "", post_, "with the bulk form"
    if card:
        opts = re.search(r"milestone\(form,str,(?:req,)?one of ([^,]*),", card.text).group(1).split("|")
        used = sorted({m for _, _, m in want})
        miss = [m for m in used if m not in opts]
        act = f'replay("{card.id}", project_id=pid, project_slug="issues", issue_numbers=nums, milestone=m)'
        how = f"with card {card.id}"
        if len(miss) == len(used):
            note, act, how = f"Card {card.id} takes only its own milestones ({', '.join(opts)}), not {', '.join(miss)}. ", post_, "with the bulk form"
        elif miss:
            note = f"Card {card.id} takes only its own milestones ({', '.join(opts)}): bulk form for {', '.join(miss)}. "
            act += f" if m not in {tuple(miss)!r} else " + post_
    out = yield c.py(
        f"{note}Now schedule the {n} issues {how}, one update per repo and milestone, and verify.",
        f"""groups = {{}}
for pid, n, m in json.load(open("plan.json")):
    groups.setdefault((pid, m), []).append(n)
for (pid, m), ns in groups.items():
    nums = ",".join(str(n) for n in ns)
    {act}
    v = pages("/projects/%d/issues?state=open&per_page=100" % pid)
    for n in ns:
        now = re.search(r"#%d · open.*?· ([^·\\[]+) \\[\\?state=open&milestone=" % n, v)
        now = now.group(1) if now else "no milestone"
        print(pid, n, "|", now)
        if now != m:
            raise RuntimeError("%d #%d is in %s, not %s" % (pid, n, now, m))""")
    got = [tuple(x.replace(" | ", " ").split(" ", 2)) for x in out.splitlines() if " | " in x]
    if sorted(got) != sorted(want) or len(want) != n or "RuntimeError" in out:
        raise RuntimeError(f"schedule read-back failed ({len(got)} of {n})")
    yield c.done(f"All {n} scheduled. Done.",
                 f"Scheduled {n} open issues of the {c.p['repos_text']} repos into their repo's active milestones by priority, "
                 f"earliest due date first, up to {cap} open issues per milestone.")


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]

# clue wording -> (test on the merge request page text v, word to look for on the pages first or None, how it shows)
CLUES = [
    (r"it is still open$", lambda m: 're.search(r"Status: (\\w+)", v).group(1) == "opened"', None, None),
    (r"it has been merged$", lambda m: 're.search(r"Status: (\\w+)", v).group(1) == "merged"', None, None),
    (r"it was closed without being merged$", lambda m: 're.search(r"Status: (\\w+)", v).group(1) == "closed"', None, None),
    (r"it was opened in (\w+) (\d{4})$",
     lambda m: f'"· opened {m.group(2)}-{MONTHS.index(m.group(1)) + 1:02d}-" in v', None, None),
    (r"it changes at least one file in (\S+)/$", lambda m: f'any(f.rsplit("/", 1)[0] == "{m.group(1)}" for f in v.split("\\nChanges\\n")[1].split("\\nThreads\\n")[0].split("\\n"))', None, None),
    (r"the latest pipeline of its source branch has the status (\w+)$",
     lambda m: f're.search(r"Pipeline: #\\d+ \\[\\S+\\] {m.group(1)} ", v)', None, None),
    (r"it targets (\S+)$", lambda m: f're.search(r"wants to merge \\S+ into {re.escape(m.group(1))} ", v)', None, None),
    (r"@(\S+) has approved its latest commit$",
     lambda m: f'"(@{m.group(1)}): approved the latest commit" in v', "latest commit", "(@user): approved the latest commit"),
    (r"@(\S+) approved it, but that approval was reset by newer commits$",
     lambda m: f're.search(r"\\(@{re.escape(m.group(1))}\\): approved \\w+ , before newer commits", v)', "reset",
     "(@user): approved <sha> , before newer commits were pushed (approval reset)"),
    (r"@(\S+) has an unresolved thread on it$",
     lambda m: f're.search(r"^{re.escape(m.group(1))} : .* · unresolved$", v, re.M)', "unresolved", "user : text · unresolved"),
    (r"it is marked as a draft$", lambda m: '"· Draft ·" in v', "Draft ·", "Status: <state> · Draft"),
    (r"it has merge conflicts$", lambda m: '"Merge conflicts" in v', "onflict", "Merge conflicts: the author has to rebase"),
]


@expert("forge.v3.pc_needle_mr")
def pc_needle_mr(c):
    names = _names(c.p["repos"])
    tests, greps = [], []
    for clue in c.p["clues"].split("; "):
        hit = [(fn(re.match(pat, clue)), word, shows) for pat, fn, word, shows in CLUES if re.match(pat, clue)]
        if len(hit) != 1:
            raise RuntimeError(f"unknown clue: {clue!r}")
        tests.append(hit[0][0])
        if hit[0][1] and hit[0][1:] not in greps:
            greps.append(hit[0][1:])
    cards = parse_cards((yield c.lookup("find a merge request")))
    me, pid, out = yield from _start(c, _nocard(cards), names)
    p0 = pid[names[0]]
    out = yield c.py(
        ", ".join(f"{k} is project {v}" for k, v in pid.items()) + ". Project page has Merge requests link. "
        f"Let me look at the merge requests list of {names[0]}.",
        f'v = view("/projects/{p0}/merge_requests")\nprint(v[:1500])\nprint(v[-150:])')
    first = re.search(r"\[(/projects/%d/merge_requests/\d+)\] !\d+ · " % p0, out).group(1)
    if "All [?state=all]" not in out:
        raise RuntimeError("merge request list has no All link")
    out = yield c.py("List shows the open merge requests, and has an All link and a Next link. Let me look at one merge request page.",
                     f'print(view("{first}"))')
    if not re.search(r"Status: \w+ .*· \S+ \[/users/\d+\] wants to merge \S+ into \S+ · opened \d{4}-\d\d-\d\d\n", out) \
            or not re.search(r"Pipeline: #\d+ \[\S+\] \w+ for", out) or "\nChanges\n" not in out or "\nThreads\n" not in out:
        raise RuntimeError("unexpected merge request page")
    load = f"""mrs = {{}}
for pid in {_tup(pid.values())}:
    for p in re.findall(r"\\[(/projects/%d/merge_requests/\\d+)\\] !" % pid, pages("/projects/%d/merge_requests?state=all" % pid)):
        mrs[p] = view(p)
print(len(mrs), "merge requests")"""
    find = "\n".join(["hits = [(p, v) for p, v in mrs.items()"] + [f"        {'if' if i == 0 else 'and'} {t}" for i, t in enumerate(tests)]) + """]
for p, v in hits:
    print(p, re.search(r"· (\\S+) \\[/users/\\d+\\] wants to merge", v).group(1))
print(len(hits), "merge requests match")"""
    page = "Merge request page has status, author, branches, opened date, latest pipeline status, approvals, changed files, threads. "
    if greps:
        out = yield c.py(
            page + f"Let me get every merge request page of the {len(names)} repos and see how "
            + ", ".join(repr(w) for w, _ in greps) + " shows on them.",
            load + "\njson.dump(mrs, open(\"mrs.json\", \"w\"))\nfor k in " + _tup([repr(w) for w, _ in greps]) + ":\n"
            "    print(k, \"->\", next(x for v in mrs.values() for x in v.splitlines() if k in x)[:160])")
        for w, shows in greps:
            line = re.search(r"^%s -> (.*)$" % re.escape(w), out, re.M).group(1)
            probe = re.sub(r"<\w+>|user|text", "\0", shows)
            if not re.search(".*".join(re.escape(x) for x in probe.split("\0")), line):
                raise RuntimeError(f"{w!r} shows as {line!r}, expected {shows!r}")
        out = yield c.py("Shows as: " + "; ".join(s for _, s in greps) + ". Let me filter the merge requests by every clue.",
                         'mrs = json.load(open("mrs.json"))\n' + find)
    else:
        out = yield c.py(page + f"Let me get every merge request page of the {len(names)} repos and filter by every clue.",
                         load + "\n" + find)
    hits = re.findall(r"^(/projects/\d+/merge_requests/\d+) (\S+)$", out, re.M)
    if len(hits) != 1 or "1 merge requests match" not in out:
        raise RuntimeError(f"{len(hits)} merge requests match the clues")
    yield c.done(f"Answer: {hits[0][1]}. Done.", hits[0][1])


@expert("forge.v3.retry_failed_jobs")
def retry_failed_jobs(c):
    names = [c.p["repo_a"], c.p["repo_b"]]
    cards = parse_cards((yield c.lookup("retry a failed job")))
    card = find_card(cards, "POST", "/jobs/")
    me, pid, out = yield from _start(c, card_note(card, "retries a job"), names)
    p0 = pid[names[0]]
    out = yield c.py(
        ", ".join(f"{k} is project {v}" for k, v in pid.items()) + ". Project page has Merge requests and Pipelines links. "
        f"Let me look at the merge requests list and the pipelines list of {names[0]}.",
        f'v = view("/projects/{p0}/merge_requests")\nprint(v[:1300])\nprint(v[-150:])\n'
        f'v = view("/projects/{p0}/pipelines")\nprint(v[:1300])\nprint(v[-150:])')
    if not re.search(r"Next \[/projects/%d/merge_requests\?page=2\]" % p0, out) or not re.search(r"Next \[/projects/%d/pipelines\?" % p0, out) \
            or "Pipeline | Status | Branch | Commit | Created | Triggered by" not in out \
            or not re.search(r"!\d+ · opened · by \S+ · \S+ → ", out):
        raise RuntimeError("unexpected merge requests / pipelines list")
    out = yield c.py(
        "Merge requests list shows the open ones with their branch. Pipelines list is newest first with status and branch. "
        "Both have a Next link. Let me get the newest pipeline of each open merge request's branch in both repos and look at one failed "
        "pipeline page and the HTML of its job table.",
        f"""failed = []
for pid in {_tup(pid.values())}:
    br = re.findall(r"!\\d+ · opened · by \\S+ · (\\S+) → ", pages("/projects/%d/merge_requests" % pid))
    seen = []
    for c in rows(pages("/projects/%d/pipelines" % pid), 6):
        if c[2] in br and c[2] not in seen:
            seen.append(c[2])
            if c[1] == "failed":
                failed.append(re.search(r"\\[(\\S+)\\]", c[0]).group(1))
    print(pid, len(br), "open merge requests,", len(seen), "branches with a pipeline")
json.dump(failed, open("failed.json", "w"))
print(len(failed), "failed newest pipelines")
print(view(failed[0]))
h = recall("fetch", BASE + failed[0])
print(h[h.index("<table"):h.index("</table>")])""")
    npl = int(re.search(r"(\d+) failed newest pipelines", out).group(1))
    if not re.search(r"JS api /api/projects/\d+/jobs/\d+/retry", out) or "allowed to fail</b>" not in out \
            or not re.search(r'<tr class="job" id="job-\d+"><td>[^<]*(<b[^>]*>[^<]*</b>)?</td><td>\w+</td><td class="status">failed</td>', out):
        raise RuntimeError("pipeline page: no job retry api / allowed to fail badge / job rows")
    out = yield c.py(
        f"{npl} failed newest pipelines. Job rows have id job-<id>, name with an allowed to fail badge, stage, status; "
        "the job retry api takes the job id. Let me list the failed jobs that are not allowed to fail.",
        """jobs = []
for p in json.load(open("failed.json")):
    h = recall("fetch", BASE + p)
    for j, name, stage, st in re.findall(r'<tr class="job" id="job-(\\d+)"><td>(.*?)</td><td>(.*?)</td><td class="status">(.*?)</td>', h):
        if st == "failed" and "allowed to fail" not in name:
            jobs.append([p, int(j)])
            print(p, j, name, stage, st)
json.dump(jobs, open("jobs.json", "w"))
print(len(jobs), "jobs to retry")""")
    n = int(re.search(r"(\d+) jobs to retry", out).group(1))
    want = re.findall(r"^(/projects/\d+/pipelines/\d+) (\d+) ", out, re.M)
    act = (f'replay("{card.id}", project_id=int(p.split("/")[2]), job_id=j)' if card
           else 'api("/api/projects/%s/jobs/%d/retry" % (p.split("/")[2], j))')
    how = f"with card {card.id}" if card else "with the job retry api"
    out = yield c.py(
        f"Now retry the {n} jobs {how} and verify.",
        f"""for p, j in json.load(open("jobs.json")):
    {act}
    now = re.search(r'id="job-%d">.*?<td class="status">(.*?)</td>' % j, recall("fetch", BASE + p)).group(1)
    print(p, j, "|", now)
    if now == "failed":
        raise RuntimeError("job %d is still failed" % j)""")
    got = [x for x in out.splitlines() if " | " in x]
    now = {x.rsplit(" | ", 1)[1].strip() for x in got}
    if [tuple(x.split(" | ")[0].split()) for x in got] != want or len(want) != n or len(now) != 1 or "RuntimeError" in out:
        raise RuntimeError(f"retry read-back failed: {now} ({len(got)} of {n})")
    yield c.done(f"All {n} retried, status {now.pop()}. Done.",
                 f"Retried {n} failed jobs (not allowed to fail) in the {npl} failed newest pipelines of the branches with "
                 f"an open merge request in {names[0]} and {names[1]}.")


@expert("forge.v3.top_closer", browser_first=True)
def top_closer(c):
    names, label = _names(c.p["repo_list"]), c.p["label"]
    lo = f"2026-{MONTHS.index(c.p['first']) + 1:02d}"
    hi = f"2026-{MONTHS.index(c.p['last']) + 1:02d}"
    cards = parse_cards((yield c.lookup("issue events in the activity feed")))
    yield c.browse(_nocard(cards) + " Let me open the projects list.", "/")
    me, pid, out = yield from _start(c, "Find the repositories.", names)
    p0 = pid[names[0]]
    out = yield c.py(
        ", ".join(f"{k} is project {v}" for k, v in pid.items()) + ". Project page has Activity and Issues links. "
        f"Let me look at the activity feed and the issues list of {names[0]}.",
        f'v = view("/projects/{p0}/activity")\nprint(v[:1500])\nprint(v[-150:])\nprint(view("/projects/{p0}/issues")[:1700])')
    if "Issue events [?filter=issue]" not in out or not re.search(r"Older events \[/projects/\d+/activity\?filter=all&before=\d+\]", out) \
            or "All [?state=all]" not in out or "{label=}" not in out or "{per_page=}" not in out \
            or not re.search(r"\d{4}-\d\d-\d\d · .* @\S+ closed issue #\d+ \[", out):
        raise RuntimeError("unexpected activity feed / issues list")
    out = yield c.py(
        "Feed is newest first: date, @user, action, issue #n; it has an Issue events filter and an Older events link. "
        "Issues list has All and Label filters, up to 100 per page. "
        f"Let me get the {label} issues and the issue events from {lo} through {hi} of each repo and count the closes.",
        f"""count = {{}}
for pid in {_tup(pid.values())}:
    labeled = set(re.findall(r"#(\\d+) · ", pages("/projects/%d/issues?state=all&label={label}&per_page=100" % pid)))
    path, reopened, n = "/projects/%d/activity?filter=issue" % pid, set(), 0
    while path:
        v = view(path)
        for d, u, act, i in re.findall(r"^(\\S+) · .* @(\\S+) (\\w+) issue #(\\d+) ", v, re.M):
            if d[:7] > "{hi}":
                continue
            if d[:7] < "{lo}":
                path = None
                break
            if act == "reopened":
                reopened.add(i)
            elif act == "closed" and i in labeled and i not in reopened:
                count[u] = count.get(u, 0) + 1
                n += 1
        else:
            m = re.search(r"Older events \\[([^\\]]+)\\]", v)
            path = m.group(1) if m else None
    print(pid, len(labeled), "{label} issues,", n, "closes counted")
for u in sorted(count, key=lambda u: (-count[u], u))[:5]:
    print(u, count[u])""")
    tally = re.findall(r"^(\S+) (\d+)$", out, re.M)
    if len(tally) < 1 or len(tally) > 1 and tally[0][1] == tally[1][1]:
        raise RuntimeError(f"no single top closer: {tally[:3]}")
    yield c.reply("Give the top closer.", tally[0][0])


@expert("forge.v3.triage_policy")
def triage_policy(c):
    names = _names(c.p["repo_list"])
    cards = parse_cards((yield c.lookup("bulk update issues")))
    card = find_card(cards, "POST", "/bulk_update")
    me, pid, out = yield from _start(c, card_note(card, "edits the selected issues"), names)
    p0 = pid[names[0]]
    out = yield c.py(
        ", ".join(f"{k} is project {v}" for k, v in pid.items()) + ". Project page has Wiki and Issues links. "
        f"Let me look at the wiki and the issues list of {names[0]}.",
        f'print(view("/projects/{p0}/wikis"))\nv = view("/projects/{p0}/issues")\nprint(v[:1900])\nprint(v[v.rindex("FORM"):])')
    slug = re.search(r"Triage policy \[/projects/%d/wikis/(\S+)\]" % p0, out).group(1)
    first = re.search(r"\[(/projects/%d/issues/\d+)\] #\d+ · open" % p0, out).group(1)
    if not re.search(r"FORM /projects/\d+/issues/bulk_update .*\n\{issue_numbers=\}.*\nAdd label \{add_label=\}", out):
        raise RuntimeError("no bulk form on the issues list")
    out = yield c.py(
        "Issues list has number, milestone, labels, up to 100 per page; bulk form has issue_numbers, add_label. "
        "Let me read the three Triage policy pages, and look at one issue page and how "
        "confidential issues show in the list.".replace("three", str(len(names))),
        "\n".join(f'print(view("/projects/{p}/wikis/{slug}"))' for p in pid.values())
        + f'\nprint(view("{first}")[:700])\n'
        + f'print([x for x in view("/projects/{p0}/issues?state=open&per_page=100").splitlines() if "onfidential" in x][:1])')
    rules = []
    for blk in re.split(r"(?m)^Triage policy for ", out)[1:]:
        m = re.search(r"1\. An issue labeled `([^`]+)` is priority::high\.\n2\. A `([^`]+)` issue opened before (\S+) is priority::high"
                      r".*\n3\. An issue in the (.+) milestone is priority::medium\.\n4\. Any other `([^`]+)` issue is priority::medium\.\n"
                      r"5\. An issue labeled (.+) is priority::low\.\n6\. Anything else is priority::medium\.", blk)
        if not m or m.group(2) != m.group(5) or "already have a priority label keep it" not in blk or "Confidential issues" not in blk \
                or "no labels at all" not in blk:
            raise RuntimeError("unexpected triage policy text")
        rules.append((m.group(1), m.group(2), m.group(3), m.group(4), re.findall(r"`([^`]+)`", m.group(6))))
    if len(rules) != len(names) or "· open · confidential" not in out or not re.search(r"· Opened \d{4}-\d\d-\d\d by", out):
        raise RuntimeError("policy pages / confidential mark / opened date not found")
    lit = "\n".join(f"    {p}: ({a!r}, {b!r}, {d!r}, {ms!r}, {low!r})," for p, (a, b, d, ms, low) in zip(pid.values(), rules))
    out = yield c.py(
        "Skip issues with a priority label, confidential issues, issues with no labels. First match:\n"
        + "\n".join(f"{k}: 1. `{a}` high. 2. `{b}` opened before {d} high. 3. {ms} milestone medium. 4. other `{b}` medium. "
                    f"5. {' or '.join('`%s`' % x for x in low)} low. 6. else medium." for k, (a, b, d, ms, low) in zip(names, rules))
        + " List marks confidential issues; opened date is on the issue page. Let me get the open issues of each repo and apply the rules.",
        f"""R = {{
{lit}
}}
plan = []
for pid, (A, B, D, M, L) in R.items():
    g = {{"priority::high": [], "priority::medium": [], "priority::low": []}}
    for x in pages("/projects/%d/issues?state=open&per_page=100" % pid).splitlines():
        n = re.search(r"#(\\d+) · open", x)
        labs = re.findall(r"(\\S+) \\[\\?state=open&label=", x)
        if not n or not labs or "· open · confidential" in x or any(l.startswith("priority::") for l in labs):
            continue
        n = int(n.group(1))
        m = re.search(r"· ([^·\\[]+) \\[\\?state=open&milestone=", x)
        if A in labs:
            p = "high"
        elif B in labs and re.search(r"Opened (\\S+)", view("/projects/%d/issues/%d" % (pid, n))).group(1) < D:
            p = "high"
        elif m and m.group(1) == M or B in labs:
            p = "medium"
        elif set(L) & set(labs):
            p = "low"
        else:
            p = "medium"
        g["priority::" + p].append(n)
    for p, ns in g.items():
        if ns:
            plan.append([pid, p, ns])
            print(pid, p, len(ns), ":", ",".join(str(n) for n in ns))
json.dump(plan, open("plan.json", "w"))
print(sum(len(x[2]) for x in plan), "issues to label")""")
    n = int(re.search(r"(\d+) issues to label", out).group(1))
    want = re.findall(r"^(\d+) (priority::\w+) (\d+) :", out, re.M)
    act = (f'replay("{card.id}", project_id=pid, project_slug="issues", issue_numbers=nums, add_label=p)' if card
           else 'post("/projects/%d/issues/bulk_update" % pid, issue_numbers=nums, add_label=p)')
    how = f"with card {card.id}" if card else "with the bulk form"
    out = yield c.py(
        f"Now label the {n} issues {how}, one update per repo and priority, and verify.",
        f"""done = []
for pid, p, ns in json.load(open("plan.json")):
    nums = ",".join(str(n) for n in ns)
    {act}
    v = pages("/projects/%d/issues?state=open&per_page=100" % pid)
    for n in ns:
        labs = re.findall(r"(\\S+) \\[\\?state=open&label=", re.search(r"#%d · open.*" % n, v).group(0))
        if p not in labs:
            raise RuntimeError("%d #%d has no %s" % (pid, n, p))
        done.append("%d %d | %s" % (pid, n, " ".join(l for l in labs if l.startswith("priority::"))))
print("\\n".join(done[:40]))
print(len(done), "issues labeled")""")
    m = re.search(r"(\d+) issues labeled", out)
    if not m or int(m.group(1)) != n or sum(int(w[2]) for w in want) != n or "RuntimeError" in out:
        raise RuntimeError("label read-back failed")
    yield c.done(f"All {n} labeled. Done.",
                 f"Gave {n} open issues of the {c.p['repo_list']} repos their priority label by each repo's Triage policy.")
