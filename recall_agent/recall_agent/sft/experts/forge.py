"""Experts for the forge train templates (first six)."""
from __future__ import annotations

import json
import re

from ..core import T_HELPER, card_note, expert, find_card, parse_cards


def _names(s: str) -> list[str]:
    """'a, b and c' -> ['a', 'b', 'c']"""
    return [x for x in re.split(r", | and ", s) if x]


def _notes(cards: list, *notes: tuple) -> str:
    """The card sentences of turn 1: one per card found; 'No card for this.' when the lookup gave only other cards."""
    found = [card_note(card, does) for card, does in notes if card]
    return " ".join(found) or ("No card for this." if cards else card_note(None, ""))


def _path_args(card, *values: str) -> str:
    """A replay call's keyword arguments for the card's path params, in URL order: 'project_id=int(pid), ...'."""
    return ", ".join(f"{n}={v}" for n, v in zip(re.findall(r"\{(\w+)\}", card.path), values))


def _lines(out: str) -> list[str]:
    return [x for x in out.splitlines() if x.strip()]


def _find_repos(names: list[str]) -> str:
    """Script: the project ids of the repos named in the task (repos.json), then the first one's page."""
    return f'''names = {json.dumps(names)}
ids = {{}}
for c in rows(pages("/"), 5):
    n = c[0].split(" [")[0]
    if n in names:
        ids[n] = re.search(r"/projects/(\\d+)", c[0]).group(1)
json.dump(ids, open("repos.json", "w"))
print(json.dumps(ids))
print(view("/projects/" + ids["{names[0]}"]))'''


def _find_repo(name: str) -> str:
    """Script: the one repo of the task in the project list, then its page."""
    return f'''c, = [c for c in rows(pages("/"), 5) if c[0].split(" [")[0] == "{name}"]
print(" | ".join(c))
print(view(re.search(r"\\[(\\S+)\\]", c[0]).group(1)))'''


T_REPO = "Let me find the {name} repository."
T_REPOS = "Let me find the {n} repositories."


def _repo_ids(out: str, names: list[str]) -> dict[str, str]:
    ids = json.loads(out.splitlines()[0])
    if sorted(ids) != sorted(names):
        raise RuntimeError(f"repos not found: {sorted(set(names) - set(ids))}")
    return ids


def _tab(out: str, name: str) -> str:
    """A project tab's URL from a project page."""
    return re.search(re.escape(name) + r" \[(\S+)\]", out).group(1)


def _check_writes(out: str, n: int, what: str) -> list[str]:
    """The read-back lines ('item | value') of a change script that raises on a wrong read-back: n of them, no error."""
    done = [x for x in out.splitlines() if " | " in x]
    if "RuntimeError" in out or "Traceback" in out or len(done) != n:
        raise RuntimeError(f"{what} read-back failed ({len(done)} of {n}): {out[-300:]}")
    return done


@expert("forge.v3.access_review")
def access_review(c):
    names = _names(c.p["repo_list"])
    cards = [x for x in parse_cards((yield c.lookup("remove or edit a project member"))) if x.method == "POST"]
    rm = next((x for x in cards if x.path.endswith("/remove") and "unassign_issues" not in x.params), None)
    rmu = next((x for x in cards if x.path.endswith("/remove") and "unassign_issues" in x.params), None)
    ed = next((x for x in cards if x.path.endswith("/edit")), None)
    out = yield c.first(_notes(cards, (rm, "removes a member"), (rmu, "removes a member and unassigns their issues"),
                               (ed, "edits a member's access")) + " " + T_HELPER.format(page="projects"), 'print(view("/"))')
    if not re.search(r"\[/projects/\d+\] \| ", out):
        raise RuntimeError("no project list on the start page")
    out = yield c.py(
        T_REPOS.format(n=len(names)),
        _find_repos(names))
    ids = _repo_ids(out, names)
    wiki, members = _tab(out, "Wiki"), _tab(out, "Members")
    out = yield c.py(
        f"Read {names[0]}'s wiki index, its Access policy page and its members page.",
        f'''w = view("{wiki}")
print(w)
print(view(re.search(r"Access policy \\[(\\S+)\\]", w).group(1)))
print(view("{members}"))''')
    policy = re.search(r"Access policy \[(\S+)\]", out).group(1)
    stale = re.search(r"no activity since (\w+ \d+, \d+)", out).group(1)
    ext = re.search(r"only until (\w+ \d+, \d+)", out).group(1)
    last = [x for x in out.splitlines() if x.startswith("- When you remove someone")][0]
    if "also unassign" in last:
        un_note, un_code = "Removed members are also unassigned from their issues.", '"also unassign" in pol'
    elif "leave their issue assignments" in last:
        un_note, un_code = "Removed members keep their issue assignments.", '"leave their issue assignments" not in pol'
    else:
        raise RuntimeError(f"unknown last rule: {last}")
    if not re.search(r"Edit \[\S+/edit\] · Remove \[\S+/remove\]", out):
        raise RuntimeError("no Edit / Remove links on the members page")
    out = yield c.py(
        f"Rules:\n1. Blocked accounts: remove. Guests and Reporters with no activity since {stale}: remove.\n"
        f"2. Every other external member: access expires on {ext}, unless it already expires earlier.\n"
        f"Maintainers and the Owner never change. {un_note} Let me apply each repo's own page to its members.",
        f'''from datetime import datetime
iso = lambda s: datetime.strptime(s, "%B %d, %Y").strftime("%Y-%m-%d")
todo = []
for name, pid in json.load(open("repos.json")).items():
    pol = view("{policy.replace("/" + ids[names[0]] + "/", "/%s/")}" % pid)
    stale = iso(re.search(r"no activity since (\\w+ \\d+, \\d+)", pol).group(1))
    ext = iso(re.search(r"only until (\\w+ \\d+, \\d+)", pol).group(1))
    un = {un_code}
    print(name, "| stale", stale, "| expire", ext, "|", [x for x in pol.splitlines() if x.startswith("- When you remove someone")][0][:60])
    for c in rows(view("{members.replace("/" + ids[names[0]] + "/", "/%s/")}" % pid), 6):
        if c[2] in ("Maintainer", "Owner"):
            continue
        user = c[0].split(" [")[0]
        if "blocked" in c[0].lower() or (c[2] in ("Guest", "Reporter") and c[3] < stale):
            todo.append([name, user, "remove", re.search(r"Remove \\[(\\S+)\\]", c[5]).group(1), un, c[2]])
        elif "external" in c[0].lower() and (c[4] == "Never" or c[4] > ext):
            todo.append([name, user, "expire", re.search(r"Edit \\[(\\S+)\\]", c[5]).group(1), ext, c[2]])
        else:
            continue
        print(" ", user, c[0].split("]")[1].strip() or "-", "|", " | ".join(c[2:5]), "->", todo[-1][2])
json.dump(todo, open("todo.json", "w"))
print(len(todo), "changes:", sum(t[2] == "remove" for t in todo), "removals,", sum(t[2] == "expire" for t in todo), "expiry dates")
ed = [t[3] for t in todo if t[2] == "expire"]
rm = [t[3] for t in todo if t[2] == "remove"]
if ed:
    print(view(ed[0]))
if rm:
    print(view(rm[0]))''')
    m = re.search(r"^(\d+) changes: (\d+) removals, (\d+) expiry dates$", out, re.M)
    if not m:
        raise RuntimeError("the review script printed no count")
    n, n_rm, n_ed = map(int, m.groups())
    if n == 0:
        raise RuntimeError("nothing to change")
    if n_ed and not re.search(r"FORM \S+/edit\n.*\{access_level=\}.*\n.*\{expires_at=", out):
        raise RuntimeError("edit form not as expected")
    if n_rm and not re.search(r"FORM \S+/remove\n\{unassign_issues=1\}", out):
        raise RuntimeError("remove form not as expected")
    args = lambda card: _path_args(card, "int(pid)", "int(uid)")
    act_un = f'replay("{rmu.id}", {args(rmu)}, unassign_issues=1)' if rmu else "post(link, unassign_issues=1)"
    act_rm = f'replay("{(rm or rmu).id}", {args(rm or rmu)})' if rm or rmu else "post(link)"
    act_ed = (f'replay("{ed.id}", {args(ed)}, access_level=role, expires_at=val)' if ed
              else "post(link, access_level=role, expires_at=val)")
    used = [x.id for x in (rm, rmu, ed) if x]
    forms = [f for f, x in (("remove form (unassign_issues)", rm or rmu), ("remove form with unassign_issues", rmu),
                            ("edit form (access_level, expires_at)", ed)) if not x]
    if not used:
        forms = ["remove form (unassign_issues) and the edit form (access_level, expires_at)"]
    how = "with " + " and ".join(([("cards " if len(used) > 1 else "card ") + ", ".join(used)] if used else []) + ["the " + f for f in forms])
    ids_line = '    pid, uid = re.findall(r"\\d+", link)\n' if used else ""
    out = yield c.py(
        f"{n} changes: {n_rm} removals, {n_ed} expiry dates. Now make the {n} changes {how} and verify.",
        f'''for name, user, kind, link, val, role in json.load(open("todo.json")):
{ids_line}    if kind == "remove":
        {act_un} if val else {act_rm}
    else:
        {act_ed}
    row = [c for c in rows(view(link.rsplit("/", 2)[0]), 6) if c[0].split(" [")[0] == user]
    got = " ".join(row[0][2:5]) if row else "gone"
    print(name, user, kind, "|", got)
    if got != "gone" if kind == "remove" else not got.endswith(val):
        raise RuntimeError(name + " " + user + ": " + got)''')
    _check_writes(out, n, "access review")
    yield c.done(f"All {n} changed: removed members gone, expiry dates set. Done.",
                 f"Access review done for the {len(names)} repos: removed {n_rm} members and set {n_ed} access expiry dates.")


@expert("forge.v3.approve_reviews")
def approve_reviews(c):
    names = _names(c.p["repos"])
    cards = parse_cards((yield c.lookup("approve a merge request")))
    card = find_card(cards, "POST", "/approve")
    out = yield c.first(_notes(cards, (card, "approves a merge request")) + " " + T_HELPER.format(page="projects"),
                        'print(view("/", tag="body"))')
    me = re.search(r"Signed in as (\S+)", out).group(1)
    out = yield c.py(f"Signed in as {me}. " + T_REPOS.format(n=len(names)), _find_repos(names))
    ids = _repo_ids(out, names)
    mrs = _tab(out, "Merge requests")
    out = yield c.py(
        f"Let me look at {names[0]}'s merge request list and the first merge request.",
        f'''l = view("{mrs}")
print(l)
print(view(re.search(r"\\[({mrs}/\\d+)\\]", l).group(1)))''')
    first = re.search(r"\[(" + re.escape(mrs) + r"/\d+)\] !\d+ · opened", out).group(1)
    if "Reviewers : " not in out or "Pipeline: " not in out or "{sha:" not in out:
        raise RuntimeError("merge request page not as expected")
    out = yield c.py(
        "Merge request page has status, head commit (short), pipeline, approvals, reviewers; the approve call is cut "
        "off. Let me look at the page's HTML for the sha and the approve call.",
        f'''p = recall("fetch", BASE + "{first}")
print("\\n".join(x.strip() for x in p.splitlines() if "sha" in x or "approve" in x))''')
    if not re.search(r'id="approve-btn" data-sha="\w{40}"', out) or "'Revoke approval'" not in out \
            or "(rev?'unapprove':'approve'),rev?{}:{sha:b.dataset.sha}" not in out:
        raise RuntimeError("approve button or script not as expected")
    out = yield c.py(
        "Full sha is data-sha of the approve button. The button reads Revoke approval when already approved (it would "
        f"unapprove). Approve posts sha. Let me check every open merge request of the {len(names)} repos: reviewer "
        f"{me}, not draft, pipeline passed, button still Approve.",
        f'''todo, n, drafts = [], 0, 0
for name, pid in json.load(open("repos.json")).items():
    l = pages("{mrs.replace("/" + ids[names[0]] + "/", "/%s/")}" % pid)
    for link in re.findall(r"\\[(\\S+/merge_requests/\\d+)\\] !\\d+ · opened", l):
        n += 1
        v = view(link)
        st = re.search(r"Status: (.*?) wants to merge", v).group(1)
        rev = re.search(r"Reviewers : (.*)", v).group(1).split(", ")
        pipe = re.search(r"Pipeline: (.*)", v).group(1)
        if "draft" in st.lower():
            drafts += 1
        if "{me}" not in rev or "draft" in st.lower() or " passed " not in pipe or "Revoke approval" in v.splitlines():
            continue
        sha = re.search(r'id="approve-btn" data-sha="(\\w+)"', recall("fetch", BASE + link)).group(1)
        todo.append([name, link, sha])
        print(name, "!" + link.split("/")[-1], "|", st.split(" [")[0], "|", pipe.split("] ")[-1])
json.dump(todo, open("todo.json", "w"))
print(n, "open merge requests,", drafts, "drafts,", len(todo), "to approve")''')
    n = int(re.search(r"(\d+) to approve$", out, re.M).group(1))
    if n == 0:
        raise RuntimeError("nothing to approve")
    if card:
        act = f'replay("{card.id}", {_path_args(card, "int(pid)", "int(iid)")}, sha=sha)'
        ids_line, how = '    pid, iid = re.findall(r"\\d+", link)\n', f"with card {card.id}"
    else:
        act, ids_line, how = 'api("/api" + link + "/approve", sha=sha)', "", "with the approve call (POST, sha)"
    out = yield c.py(
        f"Now approve the {n} merge requests {how} and verify.",
        f'''for name, link, sha in json.load(open("todo.json")):
{ids_line}    {act}
    b = re.search(r'id="approve-btn"[^>]*>([^<]*)<', recall("fetch", BASE + link)).group(1)
    print(name, "!" + link.split("/")[-1], "|", b)
    if b != "Revoke approval":
        raise RuntimeError(link + " not approved: " + b)''')
    done = _check_writes(out, n, "approve")
    per = {}
    for x in done:
        per.setdefault(x.split()[0], []).append(x.split()[1])
    yield c.done(f"All {n} approved, button reads Revoke approval. Done.",
                 f"Approved {n} merge requests: " + "; ".join(f"{k} {', '.join(v)}" for k, v in per.items()) + ".")


@expert("forge.v3.codeowner_reviewers")
def codeowner_reviewers(c):
    repo = c.p["repo"]
    cards = parse_cards((yield c.lookup("set merge request reviewers")))
    card = find_card(cards, "POST", "/reviewers")
    out = yield c.first(_notes(cards, (card, "sets a merge request's reviewers")) + " " + T_HELPER.format(page="projects"),
                        'print(view("/"))')
    if not re.search(r"\[/projects/\d+\] \| ", out):
        raise RuntimeError("no project list on the start page")
    out = yield c.py(T_REPO.format(name=repo), _find_repo(repo))
    tree, mrs = _tab(out, "Repository"), _tab(out, "Merge requests")
    out = yield c.py(
        "Let me look at the repository and the CODEOWNERS file.",
        f'''t = view("{tree}")
print(t)
print(view(re.search(r"CODEOWNERS \\[(\\S+)\\]", t).group(1)))''')
    body = out.split("CODEOWNERS #", 1)[1]
    rules = [x.split() for x in body.splitlines()[1:] if x.split() and x.split()[0][0] in "*/"]
    if not rules or "last matching pattern takes precedence" not in body.splitlines()[0]:
        raise RuntimeError("CODEOWNERS not as expected")
    if any(not (p == "*" or re.fullmatch(r"/\S+/", p) or re.fullmatch(r"\*\.\w+", p)) or not who
           or any(not w.startswith("@") for w in who) for p, *who in rules):
        raise RuntimeError(f"unknown CODEOWNERS pattern: {rules}")
    owners = "[" + ",\n          ".join(json.dumps([p, [w[1:] for w in who]]) for p, *who in rules) + "]"
    out = yield c.py(
        f"CODEOWNERS: {len(rules)} patterns (*, /dir/, *.ext), the last matching pattern takes precedence. Let me look "
        "at the merge request list and the first merge request.",
        f'''l = view("{mrs}")
print(l)
print(view(re.search(r"\\[({mrs}/\\d+)\\]", l).group(1)))''')
    first = re.search(r"\[(" + re.escape(mrs) + r"/\d+)\] !\d+ · opened", out).group(1)
    if "Reviewers : " not in out or "\nChanges\n" not in out or "lock_version:Number(lv.value)" not in out:
        raise RuntimeError("merge request page not as expected")
    out = yield c.py(
        "Merge request page has status with the author, reviewers, changed files; the reviewers call sends "
        "reviewer_usernames and lock_version, which the page text does not show. Let me look at the page's HTML for "
        "lock_version.",
        f'''p = recall("fetch", BASE + "{first}")
print("\\n".join(x.strip() for x in p.splitlines() if "lock" in x or "names" in x))''')
    if not re.search(r'<input type="hidden" id="lock-version" value="\d+">', out):
        raise RuntimeError("lock-version input not as expected")
    out = yield c.py(
        "lock_version is the hidden lock-version input; reviewer_usernames is the list of names. Let me check every "
        "open merge request: not draft, Reviewers None, owners of its changed files without the author.",
        f'''owners = {owners}
todo, n, drafts = [], 0, 0
for link in re.findall(r"\\[(\\S+/merge_requests/\\d+)\\] !\\d+ · opened", pages("{mrs}")):
    n += 1
    v = view(link)
    st = re.search(r"Status: (.*?) \\[\\S+ wants to merge", v).group(1)
    if "draft" in st.lower():
        drafts += 1
    if "draft" in st.lower() or re.search(r"Reviewers : (.*)", v).group(1) != "None":
        continue
    who = set()
    for f in re.search(r"\\nChanges\\n(.*?)Threads\\n", v, re.S).group(1).split():
        hit = []
        for pat, names in owners:
            if pat == "*" or (pat[0] == "/" and f.startswith(pat[1:])) or (pat[0] == "*" and f.endswith(pat[1:])):
                hit = names
        who |= set(hit)
    who = sorted(who - {{st.split(" · ")[-1]}})
    if not who:
        print("!" + link.split("/")[-1], "|", st, "| no owners left")
        continue
    lv = re.search(r'id="lock-version" value="(\\d+)"', recall("fetch", BASE + link)).group(1)
    todo.append([link, who, int(lv)])
    print("!" + link.split("/")[-1], "|", st, "|", ", ".join(who), "| lock", lv)
json.dump(todo, open("todo.json", "w"))
print(n, "open merge requests,", drafts, "drafts,", len(todo), "need reviewers")''')
    n = int(re.search(r"(\d+) need reviewers$", out, re.M).group(1))
    if n == 0:
        raise RuntimeError("no merge request needs reviewers")
    if card:
        act = f'replay("{card.id}", {_path_args(card, "int(pid)", "int(iid)")}, reviewer_usernames=who, lock_version=lv)'
        ids_line, how = '    pid, iid = re.findall(r"\\d+", link)\n', f"with card {card.id}"
    else:
        act = 'api("/api" + link + "/reviewers", reviewer_usernames=who, lock_version=lv)'
        ids_line, how = "", "with the reviewers call (POST, reviewer_usernames, lock_version)"
    out = yield c.py(
        f"Now set the reviewers of the {n} merge requests {how} and verify.",
        f'''for link, who, lv in json.load(open("todo.json")):
{ids_line}    {act}
    got = re.search(r"Reviewers : (.*)", view(link)).group(1)
    print("!" + link.split("/")[-1], "|", got)
    if got != ", ".join(who):
        raise RuntimeError(link + " reviewers: " + got)''')
    done = _check_writes(out, n, "reviewers")
    yield c.done(f"All {n} set, reviewers read back as sent. Done.",
                 f"Requested reviews from the code owners on {n} merge requests of {repo}: "
                 + ", ".join(x.split(" | ")[0] for x in done) + ".")


@expert("forge.v3.log_timesheet")
def log_timesheet(c):
    from datetime import datetime
    home = c.p["home"]
    day = lambda s: datetime.strptime(s, "%B %d, %Y").strftime("%Y-%m-%d")
    lo, hi = day(c.p["first_text"]), day(c.p["last_text"])
    cards = parse_cards((yield c.lookup("log time on an issue")))
    card = find_card(cards, "POST", "/timelogs")
    out = yield c.first(_notes(cards, (card, "logs time on an issue")) + " " + T_HELPER.format(page="projects"),
                        'print(view("/", tag="body"))')
    me = re.search(r"Signed in as (\S+)", out).group(1)
    out = yield c.py(f"Signed in as {me}. " + T_REPO.format(name=home), _find_repo(home))
    wiki, issues = _tab(out, "Wiki"), _tab(out, "Issues")
    out = yield c.py(
        "Let me look at the wiki index and the start of the issues list.",
        f'''print(view("{wiki}"))
print(view("{issues}")[:1500])''')
    sheets = [(day(m.group(1)), m.group(2)) for m in re.finditer(r"Timesheet: week of (\w+ \d+, \d+) \[(\S+)\]", out)]
    sheets = sorted(x for x in sheets if lo <= x[0] <= hi)
    if not sheets or "{q=}" not in out or "[?state=all]" not in out:
        raise RuntimeError("timesheet pages or issue search not found")
    urls = json.dumps([u for _, u in sheets])
    out = yield c.py(
        f"{len(sheets)} timesheet pages for these weeks. Issues list has state and a title search. Read the timesheet "
        "pages.",
        f'''for u in {urls}:
    print(view(u).split("access_tokens]\\n")[1])''')
    entries = re.findall(r'^- \w+ (\w+ \d+): (.+?) on "(.+?)" \((\S+?)\)(.*)$', out, re.M)
    if len(entries) != len([x for x in out.splitlines() if x.startswith("- ")]) or not entries:
        raise RuntimeError("timesheet lines not as expected")
    skip = [e for e in entries if e[4]]
    if any("non-billable" not in e[4] for e in skip):
        raise RuntimeError(f"unknown timesheet mark: {skip}")
    repos = sorted({e[3] for e in entries if not e[4]})
    first = next(e for e in entries if not e[4])
    out = yield c.py(
        f"{len(entries)} entries (day, duration, issue title, repo), {len(skip)} marked non-billable. Let me find the "
        f"{len(repos)} repositories, search the first entry's issue and look at its page.",
        f'''names = {json.dumps(repos)}
ids = {{c[0].split(" [")[0]: re.search(r"/projects/(\\d+)", c[0]).group(1) for c in rows(pages("/"), 5) if c[0].split(" [")[0] in names}}
json.dump(ids, open("repos.json", "w"))
print(json.dumps(ids))
l = view("/projects/%s/issues?" % ids["{first[3]}"] + urlencode({{"state": "all", "q": "{first[2]}"}}))
hits = [x for x in l.splitlines() if "/issues/" in x and "] #" in x]
print("\\n".join(hits))
print(view(re.search(r"\\[(\\S+)\\]", [x for x in hits if x.startswith("{first[2]} [")][0]).group(1)).split("access_tokens]\\n")[1])''')
    _repo_ids(out, repos)
    if "/timelogs {duration:" not in out or "Time tracking · Spent:" not in out:
        raise RuntimeError("issue page not as expected")
    year = sheets[0][0][:4]
    billable = [e for e in entries if not e[4]]
    if not re.search(r"^\d{4}-\d\d-\d\d \| .*\(@[\w.]+\) \| \d", out, re.M):
        if "Time tracking · Spent: 0m" not in out:
            raise RuntimeError("no time entry and no 0m total on the first issue page")
        out = yield c.py(
            "Issue page has Time tracking with the total spent (0m here) and the timelogs call. Let me look at an "
            "entry's issue that has time logged.",
            f'''ids = json.load(open("repos.json"))
for title, repo in {json.dumps([[e[2], e[3]] for e in billable])}:
    l = view("/projects/%s/issues?" % ids[repo] + urlencode({{"state": "all", "q": title}}))
    link, = [re.search(r"\\[(\\S+)\\]", x).group(1) for x in l.splitlines() if x.startswith(title + " [/")]
    v = view(link)
    if "Time tracking · Spent: 0m" not in v:
        print(link)
        print(v[v.index("Time tracking"):v.index("FORM")])
        break''')
        if not re.search(r"^\d{4}-\d\d-\d\d \| .*\(@[\w.]+\) \| \d", out, re.M):
            raise RuntimeError("no issue with a time entry found")
    out = yield c.py(
        "Time entries are rows of date, person, duration, summary; the timelogs call takes duration, spent_on, summary. "
        f"Let me match every billable entry to its issue and check for a log of {me} with the same date and duration.",
        f'''from datetime import datetime
ids = json.load(open("repos.json"))
todo, n = [], 0
for u in {urls}:
    for d, dur, title, repo, mark in re.findall(r'- \\w+ (\\w+ \\d+): (.+?) on "(.+?)" \\((\\S+?)\\)(.*)', view(u)):
        n += 1
        if "non-billable" in mark:
            continue
        day = datetime.strptime(d + " {year}", "%b %d %Y").strftime("%Y-%m-%d")
        l = view("/projects/%s/issues?" % ids[repo] + urlencode({{"state": "all", "q": title}}))
        link, = [re.search(r"\\[(\\S+)\\]", x).group(1) for x in l.splitlines() if x.startswith(title + " [/")]
        logs = [x.split(" | ") for x in view(link).splitlines() if x.startswith(day + " | ") and "(@{me})" in x]
        if any(x[2].rstrip(" |") == dur for x in logs):
            print(day, dur, repo, "#" + link.split("/")[-1], "already logged")
            continue
        todo.append([repo, link, day, dur])
        print(day, dur, repo, "#" + link.split("/")[-1])
json.dump(todo, open("todo.json", "w"))
print(n, "entries,", len(todo), "to log")''')
    n = int(re.search(r"(\d+) to log$", out, re.M).group(1))
    if n == 0:
        raise RuntimeError("nothing to log")
    if card:
        act = f'replay("{card.id}", {_path_args(card, "int(pid)", "int(num)")}, duration=dur, spent_on=day)'
        ids_line, how = '    pid, num = re.findall(r"\\d+", link)\n', f"with card {card.id}"
    else:
        act = 'api("/api" + link + "/timelogs", duration=dur, spent_on=day, summary="")'
        ids_line, how = "", "with the timelogs call (POST, duration, spent_on, summary)"
    out = yield c.py(
        f"Now log the {n} entries {how} and verify.",
        f'''for repo, link, day, dur in json.load(open("todo.json")):
{ids_line}    {act}
    logs = [x for x in view(link).splitlines() if x.startswith(day + " | ") and "(@{me})" in x and x.split(" | ")[2].rstrip(" |") == dur]
    print(repo, "#" + link.split("/")[-1], day, dur, "|", len(logs), "log")
    if len(logs) != 1:
        raise RuntimeError(link + " " + day + " " + dur + ": %d logs" % len(logs))''')
    _check_writes(out, n, "time log")
    yield c.done(f"All {n} logged, each read back once on its issue. Done.",
                 f"Logged {n} timesheet entries for the weeks of {c.p['first_text']} through {c.p['last_text']} on their "
                 "issues; skipped the non-billable and already logged ones.")


@expert("forge.v3.offboard")
def offboard(c):
    gone = re.findall(r"\(@([\w.]+)\)", c.p["names"])
    week = c.p["week_text"]
    cards = [x for x in parse_cards((yield c.lookup("reassign issues, remove project member"))) if x.method == "POST"]
    bulk = next((x for x in cards if x.path.endswith("/bulk_update")), None)
    rm = next((x for x in cards if x.path.endswith("/remove") and "unassign_issues" not in x.params), None) \
        or next((x for x in cards if x.path.endswith("/remove")), None)
    out = yield c.first(_notes(cards, (bulk, "edits issues in bulk"), (rm, "removes a member")) + " "
                        + T_HELPER.format(page="projects"), 'print(view("/", tag="body"))')
    me = re.search(r"Signed in as (\S+)", out).group(1)
    users = re.search(r"Users \[(\S+)\]", out).group(1)
    out = yield c.py(
        f"Signed in as {me}. Let me find the {len(gone)} leavers and myself in the users list and look at their profiles.",
        f'''us = pages("{users}").splitlines()
for n in {json.dumps(gone + [me])}:
    x, = [x for x in us if x.split(" ")[0] == n]
    print(x)
    print(view(re.search(r"\\[(\\S+)\\]", x).group(1)))''')
    prof, who = {}, None
    for x in out.splitlines():
        m = re.match(r"([\w.]+) \[/users/\d+\] ", x)
        if m:
            who = m.group(1)
            prof[who] = {}
        m = re.match(r"(\S+) \[(/projects/\d+)\] \((\w+)\)$", x)
        if m and who:
            prof[who][m.group(1)] = (m.group(2), m.group(3))
    if sorted(prof) != sorted(gone + [me]):
        raise RuntimeError(f"profiles not found: {sorted(prof)}")
    mine = {r: u for r, (u, role) in prof[me].items() if role in ("Owner", "Maintainer")}
    repos = {r: mine[r] for r in mine if any(r in prof[g] for g in gone)}
    if not repos:
        raise RuntimeError("no repo with a leaver")
    first = next(iter(repos))
    out = yield c.py(
        f"Owner or Maintainer of {len(mine)} repos; the leavers are members of {len(repos)} of them. Let me look at "
        f"{first}'s page, its wiki index and the On-call rota page.",
        f'''p = view("{repos[first]}")
print(p)
w = view(re.search(r"Wiki \\[(\\S+)\\]", p).group(1))
print(w)
print(view(re.search(r"On-call rota \\[(\\S+)\\]", w).group(1)))''')
    members, issues = _tab(out, "Members"), _tab(out, "Issues")
    rota = re.search(r"On-call rota \[(\S+)\]", out).group(1)
    if f"Week of {week}: @" not in out or "next week's on-call person covers" not in out:
        raise RuntimeError("rota page not as expected")
    out = yield c.py(
        "Rota: one person per week; if they are away or have left, the next week's on-call person covers. Let me look at the "
        "members page and the issues list with its bulk edit form.",
        f'''print(view("{members}"))
l = view("{issues}")
print(l[:1500])
print(l[-1100:])''')
    if "FORM " + issues + "/bulk_update" not in out or "{issue_numbers=}" not in out or "Assignee {assignee=} No change" not in out \
            or not re.search(r"Remove \[\S+/remove\]", out) or "{per_page=} 20 / 50 / 100" not in out:
        raise RuntimeError("members page or bulk form not as expected")
    sub = lambda u: u.replace(repos[first] + "/", "%s/")
    out = yield c.py(
        "Members page has a Remove link per member; issues list filters by state, assignee, per page; the bulk form "
        "takes issue_numbers and assignee. Let me get each repo's on-call person for the week (profile checked for "
        "away), the leavers' open issues there, and look at one remove page.",
        f'''gone = {json.dumps(gone)}
us = pages("{users}").splitlines()
status = {{}}
todo = []
for name, p in {json.dumps(repos)}.items():
    weeks = re.findall(r"Week of (\\w+ \\d+, \\d+): @(\\S+)", view("{sub(rota)}" % p))
    k = [w for w, _ in weeks].index("{week}")
    while True:
        w = weeks[k][1]
        if w not in gone and w not in status:
            x, = [x for x in us if x.split(" ")[0] == w]
            status[w] = [y for y in view(re.search(r"\\[(\\S+)\\]", x).group(1)).splitlines() if "away" in y.lower()]
        if w not in gone and not status[w]:
            break
        k += 1
    for c in rows(view("{sub(members)}" % p), 6):
        u = c[0].split(" [")[0]
        if u in gone:
            l = pages("{sub(issues)}" % p + "?state=open&per_page=100&assignee=" + u)
            nums = re.findall(r"\\] #(\\d+) · open", l)
            todo.append([name, p, u, weeks[k][1], nums, re.search(r"Remove \\[(\\S+)\\]", c[5]).group(1)])
            print(name, u, c[2], "| on call", weeks[k][1], "| issues", ",".join(nums) or "-")
json.dump(todo, open("todo.json", "w"))
print("away:", {{w: s for w, s in status.items() if s}} or "nobody on call is away")
print(len(todo), "memberships to remove,", sum(len(t[4]) for t in todo), "issues to reassign")
print(view(todo[0][5]).split("access_tokens]\\n")[1])''')
    m = re.search(r"^(\d+) memberships to remove, (\d+) issues to reassign$", out, re.M)
    n, n_iss = int(m.group(1)), int(m.group(2))
    if n == 0 or not re.search(r"FORM \S+/remove\n", out):
        raise RuntimeError("nothing to remove or no remove form")
    oncall = set(re.findall(r"\| on call (\S+) \| issues \d", out))
    opts = re.search(r"assignee\([^)]*?one of ([^,)]*)", bulk.text) if bulk else None
    note = ""
    if bulk and (not opts or oncall <= set(opts.group(1).split("|"))):
        names = re.findall(r"\{(\w+)\}", bulk.path)
        act_b = (f'replay("{bulk.id}", {names[0]}=int(p.split("/")[-1]), ' + "".join(f'{x}="issues", ' for x in names[1:])
                 + 'issue_numbers=",".join(nums), assignee=who)')
        used = [bulk.id]
    else:
        act_b = 'post(p + "/issues/bulk_update", issue_numbers=",".join(nums), assignee=who)'
        used = []
        if bulk:
            note = f"Card {bulk.id} only takes its recorded assignees: use the bulk form for the reassignments. "
    if rm:
        act_r = f'replay("{rm.id}", {_path_args(rm, "int(pid)", "int(uid)")})'
        ids_line = '    pid, uid = re.findall(r"\\d+", link)\n'
        used.append(rm.id)
    else:
        act_r, ids_line = "post(link)", ""
    forms = (["the bulk form (issue_numbers, assignee)"] if "post(p" in act_b else []) + ([] if rm else ["the remove form"])
    how = " and ".join(([("cards " if len(used) > 1 else "card ") + ", ".join(used)] if used else []) + forms)
    out = yield c.py(
        f"{note}Now reassign the {n_iss} issues and remove the {n} memberships with {how} and verify.",
        f'''for name, p, u, who, nums, link in json.load(open("todo.json")):
{ids_line}    if nums:
        {act_b}
    {act_r}
    left = re.findall(r"\\] #(\\d+) · open", view(p + "/issues?state=open&per_page=100&assignee=" + u))
    mine = re.findall(r"\\] #(\\d+) · open", pages(p + "/issues?state=open&per_page=100&assignee=" + who))
    still = [c for c in rows(view(link.rsplit("/", 2)[0]), 6) if c[0].split(" [")[0] == u]
    got = "%d left, %d of %d with %s, %s" % (len(left), len(set(nums) & set(mine)), len(nums), who, "member" if still else "gone")
    print(name, u, "|", got)
    if left or set(nums) - set(mine) or still:
        raise RuntimeError(name + " " + u + ": " + got)''')
    _check_writes(out, n, "offboard")
    yield c.done(f"All {n} removed, their {n_iss} issues with the on-call person. Done.",
                 f"Handed the leavers' {n_iss} open issues to each repo's on-call person for the week of {week} and "
                 f"removed them from the {len(repos)} repos I maintain ({n} memberships).")


@expert("forge.v3.pa_balance_assign")
def pa_balance_assign(c):
    repo = c.p["repo"]
    cards = parse_cards((yield c.lookup("assign an issue")))
    card = find_card(cards, "POST", "/assignee")
    out = yield c.first(_notes(cards, (card, "assigns an issue")) + " " + T_HELPER.format(page="projects"), 'print(view("/"))')
    if not re.search(r"\[/projects/\d+\] \| ", out):
        raise RuntimeError("no project list on the start page")
    out = yield c.py(T_REPO.format(name=repo), _find_repo(repo))
    members, issues, settings = _tab(out, "Members"), _tab(out, "Issues"), _tab(out, "Settings")
    out = yield c.py(
        "Let me look at the members page, the settings page and the start of the issues list.",
        f'''print(view("{members}"))
print(view("{settings}")[:700])
print(view("{issues}")[:2200])''')
    if "User | Name | Role | Last activity | Access expires" not in out or "{per_page=} 20 / 50 / 100" not in out \
            or not re.search(r"\[\?state=open&assignee=[\w.]+\]", out):
        raise RuntimeError("members page or issues list not as expected")
    blocked = "Blocked" in out
    today = re.search(r"Today is (\d{4}-\d\d-\d\d)", out).group(1)
    out = yield c.py(
        f"Members page has role{', the Blocked badge' if blocked else ''} and access expires; settings page says today is {today}. Issue rows link the "
        "assignee; per page goes up to 100. Let me list the open issues that have no assignee link.",
        f'''l = pages("{issues}?state=open&per_page=100").splitlines()
free = [x for x in l if re.search(r"\\] #\\d+ · open", x) and "assignee=" not in x]
for x in free:
    print(re.sub(r" \\[\\S+\\]", "", x)[:110])
print(len(free), "open issues without assignee")''')
    conf = "· confidential" in out
    out = yield c.py(
        ("Confidential issues are marked confidential after the state. " if conf else "No unassigned issue is marked confidential. ")
        + "Let me count the open issues per Developer, deal out the unassigned ones by running load and look at the "
        "first one's page.",
        f'''load, skip = {{}}, 0
for c in rows(view("{members}"), 6):
    if c[2] == "Developer":
        if "blocked" in c[0].lower() or (c[4] != "Never" and c[4] <= "{today}"):
            skip += 1
            print("skip", c[0].split(" [")[0], c[0].split("]")[1].strip(), c[4])
        else:
            load[c[0].split(" [")[0]] = 0
free = []
for x in pages("{issues}?state=open&per_page=100").splitlines():
    m = re.search(r"\\[{issues}/(\\d+)\\] #\\d+ · open", x)
    if not m:
        continue
    a = re.search(r"\\[\\?state=open&assignee=([^\\]&]+)\\]", x)
    if a:
        if a.group(1) in load:
            load[a.group(1)] += 1
    elif "confidential" in x.lower():
        print("confidential, stays unassigned:", "#" + m.group(1))
    else:
        free.append(int(m.group(1)))
print(skip, "Developers skipped; open issues per Developer:", load)
plan = []
for n in sorted(free):
    u = min(sorted(load), key=lambda u: load[u])
    load[u] += 1
    plan.append([n, u])
    print("#%d" % n, u)
json.dump(plan, open("todo.json", "w"))
print(len(plan), "issues to assign")
print(view("{issues}/%d" % plan[0][0]).split("access_tokens]\\n")[1])''')
    n = int(re.search(r"^(\d+) issues to assign$", out, re.M).group(1))
    if n == 0:
        raise RuntimeError("nothing to assign")
    if not re.search(r"JS api /api" + re.escape(issues) + r"/\d+/assignee \{assignee_username:v\}", out) \
            or "\nAssignee: None\n" not in out:
        raise RuntimeError("issue page not as expected")
    devs = re.search(r"open issues per Developer: (\{.*\})$", out, re.M).group(1)
    pid = issues.split("/")[2]
    if card:
        names = re.findall(r"\{(\w+)\}", card.path)
        act = f'replay("{card.id}", {names[0]}={pid}, {names[1]}=n, assignee_username=u)'
        how = f"with card {card.id}"
    else:
        act = f'api("/api{issues}/%d/assignee" % n, assignee_username=u)'
        how = "with the assignee call (POST, assignee_username)"
    out = yield c.py(
        f"{devs.count(':')} Developers get issues. Now assign the {n} issues {how} and verify.",
        f'''for n, u in json.load(open("todo.json")):
    {act}
    got = re.search(r"Assignee: (\\S+)", view("{issues}/%d" % n)).group(1)
    print("#%d" % n, u, "|", got)
    if got != u:
        raise RuntimeError("#%d assignee: %s" % (n, got))''')
    done = _check_writes(out, n, "assign")
    per = {}
    for x in done:
        per[x.split()[1]] = per.get(x.split()[1], 0) + 1
    yield c.done(f"All {n} assigned, assignee read back on each issue. Done.",
                 f"Assigned the {n} unassigned open issues of {repo} by running load: "
                 + ", ".join(f"{u} {k}" for u, k in sorted(per.items())) + ".")
