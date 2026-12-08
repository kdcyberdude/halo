from datetime import date, timedelta
from random import Random

from ..base import FIRST, LAST, PASSWORD, WORDS, unique

SCHEMA = """
CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT, name TEXT, status_message TEXT DEFAULT '');
CREATE TABLE projects(id INTEGER PRIMARY KEY, name TEXT UNIQUE, owner_id INTEGER, description TEXT, visibility TEXT);
CREATE TABLE members(project_id INTEGER, user_id INTEGER, role TEXT, PRIMARY KEY(project_id, user_id));
CREATE TABLE milestones(id INTEGER PRIMARY KEY, project_id INTEGER, title TEXT, due_date TEXT, description TEXT DEFAULT '');
CREATE TABLE issues(id INTEGER PRIMARY KEY, project_id INTEGER, number INTEGER, title TEXT, body TEXT, state TEXT,
  author_id INTEGER, assignee_id INTEGER, milestone_id INTEGER, created TEXT);
CREATE TABLE issue_comments(id INTEGER PRIMARY KEY, issue_id INTEGER, author_id INTEGER, body TEXT, created TEXT);
CREATE TABLE follows(follower_id INTEGER, followee_id INTEGER, PRIMARY KEY(follower_id, followee_id));
CREATE TABLE labels(id INTEGER PRIMARY KEY, project_id INTEGER, name TEXT);
CREATE TABLE issue_labels(issue_id INTEGER, label_id INTEGER, PRIMARY KEY(issue_id, label_id));
"""
LABELS = ["bug", "feature", "docs", "security", "ux", "performance", "tech-debt", "needs-triage"]
ROLES = ["Guest", "Reporter", "Developer", "Maintainer"]
SUFFIX = "api web cli sdk docs infra bot core ui sync".split()
VERBS = "Fix Add Improve Refactor Document Remove Update Investigate Support Speed up".split(" ")
THINGS = ["login redirect loop", "CSV export", "rate limiting", "dark mode toggle", "flaky integration test",
          "pagination on search", "memory leak in worker", "Docker build cache", "webhook retries", "timezone handling",
          "error messages for invalid input", "README install steps", "dependency upgrades", "caching layer",
          "audit log export", "SSO callback", "config validation", "retry backoff", "metrics endpoint", "i18n strings"]


def build(seed: int) -> dict:
    r = Random(f"forge:{seed}")
    names = unique(r, lambda: (r.choice(FIRST), r.choice(LAST)), 26)
    users = [{"id": i + 1, "username": f"{f}.{l}".lower(), "password": PASSWORD, "name": f"{f} {l}", "status_message": ""}
             for i, (f, l) in enumerate(names)]
    pnames = unique(r, lambda: f"{r.choice(WORDS)}-{r.choice(SUFFIX)}", 10)
    projects, members, milestones, issues, comments = [], [], [], [], []
    for pid, pn in enumerate(pnames, 1):
        owner = 1 if pid % 3 == 1 else r.randint(2, len(users))
        projects.append({"id": pid, "name": pn, "owner_id": owner, "visibility": r.choice(["private", "internal", "public"]),
                         "description": f"{pn.split('-')[0].title()} {pn.split('-')[1]} service."})
        team = {1: "Maintainer", owner: "Owner"}
        for uid in r.sample(range(2, len(users) + 1), r.randint(3, 6)):
            team.setdefault(uid, r.choice(ROLES))
        members += [{"project_id": pid, "user_id": u, "role": role} for u, role in team.items()]
        mids = []
        for k, t in enumerate(r.sample(["v1.0", "v1.1", "v2.0", "Q1 cleanup", "Beta", "GA launch", "Sprint 12"], r.randint(1, 3))):
            mid = len(milestones) + 1
            mids.append(mid)
            milestones.append({"id": mid, "project_id": pid, "title": t,
                               "due_date": str(date(2026, 12, 15) + timedelta(days=r.randint(0, 200)))})
        titles = unique(r, lambda: f"{r.choice(VERBS)} {r.choice(THINGS)}", r.randint(8, 22))
        for n, t in enumerate(titles, 1):
            iid = len(issues) + 1
            issues.append({"id": iid, "project_id": pid, "number": n, "title": t, "body": f"{t}. Steps and context to follow.",
                           "state": "open" if r.random() < 0.6 else "closed", "author_id": r.choice(list(team)),
                           "assignee_id": r.choice(list(team)) if r.random() < 0.6 else None,
                           "milestone_id": r.choice(mids) if r.random() < 0.5 else None,
                           "created": str(date(2026, 1, 1) + timedelta(days=r.randint(0, 320)))})
            if r.random() < 0.3:
                comments.append({"issue_id": iid, "author_id": r.choice(list(team)), "body": "I can take a look at this.",
                                 "created": issues[-1]["created"]})
    follows = [{"follower_id": 1, "followee_id": u} for u in r.sample(range(2, len(users) + 1), 5)]
    return {"users": users, "projects": projects, "members": members, "milestones": milestones, "issues": issues,
            "issue_comments": comments, "follows": follows}


def extend(seed: int, d: dict) -> dict:
    """v1 data: v0 rows unchanged plus 34 users and 4 large labeled projects (70-110 issues each, skewed assignees)."""
    r = Random(f"forge:{seed}:v1")
    d = {k: list(v) for k, v in d.items()}
    d["labels"], d["issue_labels"] = [], []
    names = unique(r, lambda: (r.choice(FIRST), r.choice(LAST)), 34, {tuple(u["name"].split()) for u in d["users"]})
    u0 = len(d["users"])
    d["users"] += [{"id": u0 + i + 1, "username": f"{f}.{l}".lower(), "password": PASSWORD, "name": f"{f} {l}", "status_message": ""}
                   for i, (f, l) in enumerate(names)]
    pnames = unique(r, lambda: f"{r.choice(WORDS)}-{r.choice(SUFFIX)}", 4, {p["name"] for p in d["projects"]})
    for pn in pnames:
        pid = len(d["projects"]) + 1
        owner = r.randint(2, len(d["users"]))
        d["projects"].append({"id": pid, "name": pn, "owner_id": owner, "visibility": r.choice(["private", "internal", "public"]),
                              "description": f"{pn.split('-')[0].title()} {pn.split('-')[1]} service."})
        team = {1: "Maintainer", owner: "Owner"}
        for uid in r.sample(range(2, len(d["users"]) + 1), r.randint(8, 11)):
            team.setdefault(uid, r.choice(ROLES))
        d["members"] += [{"project_id": pid, "user_id": u, "role": role} for u, role in team.items()]
        workers = r.sample([u for u in team if u != 1], len(team) - 1)
        weights = [12, 8, 6, 5, 4, 3, 2, 2, 1, 1, 1, 1][: len(workers)]
        mids = []
        for t in r.sample(["v2.1", "v3.0", "Q2 hardening", "Beta 2", "GA launch", "Sprint 40", "Perf push"], 3):
            mids.append(len(d["milestones"]) + 1)
            d["milestones"].append({"id": mids[-1], "project_id": pid, "title": t,
                                    "due_date": str(date(2027, 1, 15) + timedelta(days=r.randint(0, 200)))})
        lids = []
        for ln in r.sample(LABELS, 6):
            lids.append(len(d["labels"]) + 1)
            d["labels"].append({"id": lids[-1], "project_id": pid, "name": ln})
        titles = unique(r, lambda: f"{r.choice(VERBS)} {r.choice(THINGS)}", r.randint(70, 110))
        for n, t in enumerate(titles, 1):
            iid = len(d["issues"]) + 1
            d["issues"].append({"id": iid, "project_id": pid, "number": n, "title": t, "body": f"{t}. Steps and context to follow.",
                                "state": "open" if r.random() < 0.6 else "closed", "author_id": r.choice(list(team)),
                                "assignee_id": r.choices(workers, weights)[0] if r.random() < 0.6 else None,
                                "milestone_id": r.choice(mids) if r.random() < 0.8 else None,
                                "created": str(date(2026, 1, 1) + timedelta(days=r.randint(0, 320)))})
            d["issue_labels"] += [{"issue_id": iid, "label_id": lid} for lid in r.sample(lids, r.choice([0, 1, 1, 1, 2, 2]))]
    return d


# ------------------------------------------------------------------------------------------ RecallBench v2
SCHEMA_V2 = """
CREATE TABLE site_meta(version INTEGER);
ALTER TABLE projects ADD COLUMN stars INTEGER DEFAULT 0;
CREATE TABLE stars(user_id INTEGER, project_id INTEGER, PRIMARY KEY(user_id, project_id));
"""


def extend_v2(seed: int, d: dict) -> dict:
    """v2 data on top of v1: 20 look-alike users (ada.kim -> ada.kim2 / adakim / ada.kimura-style), 30 more projects,
    star counts on every project (distinct values) and ~6 projects you already starred."""
    r = Random(f"forge:{seed}:v2")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 2}]
    taken = {u["username"] for u in d["users"]}
    for u in r.sample(d["users"][1:], 20):
        first, last = u["name"].split()
        for un in (f"{first}.{last}{r.randint(2, 9)}".lower(), f"{first}{last}".lower(), f"{first}.{last}s".lower(),
                   f"{first[0]}{last}".lower()):
            if un not in taken:
                taken.add(un)
                d["users"].append({"id": len(d["users"]) + 1, "username": un, "password": PASSWORD,
                                   "name": f"{first} {last}", "status_message": ""})
                break
    pnames = unique(r, lambda: f"{r.choice(WORDS)}-{r.choice(SUFFIX)}", 30, {p["name"] for p in d["projects"]})
    for pn in pnames:
        pid = len(d["projects"]) + 1
        owner = r.randint(2, len(d["users"]))
        d["projects"].append({"id": pid, "name": pn, "owner_id": owner, "visibility": r.choice(["private", "internal", "public"]),
                              "description": f"{pn.split('-')[0].title()} {pn.split('-')[1]} service."})
        team = {owner: "Owner"}
        for uid in r.sample(range(2, len(d["users"]) + 1), r.randint(2, 5)):
            team.setdefault(uid, r.choice(ROLES))
        d["members"] += [{"project_id": pid, "user_id": u, "role": role} for u, role in team.items()]
        for n, t in enumerate(unique(r, lambda: f"{r.choice(VERBS)} {r.choice(THINGS)}", r.randint(1, 6)), 1):
            d["issues"].append({"id": len(d["issues"]) + 1, "project_id": pid, "number": n, "title": t,
                                "body": f"{t}. Steps and context to follow.", "state": "open" if r.random() < 0.6 else "closed",
                                "author_id": r.choice(list(team)), "assignee_id": None, "milestone_id": None,
                                "created": str(date(2026, 1, 1) + timedelta(days=r.randint(0, 320)))})
    counts = r.sample(range(0, 900), len(d["projects"]))
    for p, n in zip(d["projects"], counts):
        p["stars"] = n
    mine = r.sample([p["id"] for p in d["projects"]], 6)
    d["stars"] = [{"user_id": 1, "project_id": pid} for pid in mine]
    return d


# ------------------------------------------------------------------------------------------ RecallBench v3 (hard pool)
# Only v3 DBs (server.site_data(version=3)) get these rows; v2 data and pages are unchanged. The site's "today" is
# V3_TODAY. wiki_pages.meta holds the machine-readable form of a policy page's prose for task generation (no page or
# endpoint shows it).
SCHEMA_V3 = """
ALTER TABLE users ADD COLUMN external INTEGER DEFAULT 0;
ALTER TABLE users ADD COLUMN state TEXT DEFAULT 'active';
ALTER TABLE issues ADD COLUMN lock_version INTEGER DEFAULT 0;
ALTER TABLE issues ADD COLUMN confidential INTEGER DEFAULT 0;
ALTER TABLE milestones ADD COLUMN state TEXT DEFAULT 'active';
ALTER TABLE members ADD COLUMN last_activity TEXT;
ALTER TABLE members ADD COLUMN expires_at TEXT;
CREATE TABLE issue_links(source_id INTEGER, target_id INTEGER, kind TEXT, PRIMARY KEY(source_id, target_id));
CREATE TABLE timelogs(id INTEGER PRIMARY KEY, issue_id INTEGER, user_id INTEGER, seconds INTEGER, spent_on TEXT, summary TEXT DEFAULT '');
CREATE TABLE wiki_pages(id INTEGER PRIMARY KEY, project_id INTEGER, slug TEXT, title TEXT, body TEXT, meta TEXT DEFAULT '');
CREATE TABLE repo_files(project_id INTEGER, path TEXT, body TEXT, PRIMARY KEY(project_id, path));
CREATE TABLE branches(project_id INTEGER, name TEXT, sha TEXT, last_commit TEXT, merged INTEGER DEFAULT 0,
  protected INTEGER DEFAULT 0, PRIMARY KEY(project_id, name));
CREATE TABLE merge_requests(id INTEGER PRIMARY KEY, project_id INTEGER, iid INTEGER, title TEXT, author_id INTEGER,
  source_branch TEXT, target_branch TEXT, state TEXT, draft INTEGER DEFAULT 0, head_sha TEXT, has_conflicts INTEGER DEFAULT 0,
  lock_version INTEGER DEFAULT 0, created TEXT, merged_at TEXT, merged_by INTEGER);
CREATE TABLE mr_files(mr_id INTEGER, path TEXT, PRIMARY KEY(mr_id, path));
CREATE TABLE mr_reviewers(mr_id INTEGER, user_id INTEGER, PRIMARY KEY(mr_id, user_id));
CREATE TABLE mr_approvals(mr_id INTEGER, user_id INTEGER, sha TEXT, PRIMARY KEY(mr_id, user_id));
CREATE TABLE mr_threads(id INTEGER PRIMARY KEY, mr_id INTEGER, author_id INTEGER, body TEXT, resolved INTEGER DEFAULT 0);
CREATE TABLE pipelines(id INTEGER PRIMARY KEY, project_id INTEGER, ref TEXT, sha TEXT, status TEXT, created TEXT, user_id INTEGER);
CREATE TABLE jobs(id INTEGER PRIMARY KEY, pipeline_id INTEGER, name TEXT, stage TEXT, status TEXT, allow_failure INTEGER DEFAULT 0,
  retried_from INTEGER);
CREATE TABLE events(id INTEGER PRIMARY KEY, project_id INTEGER, user_id INTEGER, action TEXT, target_type TEXT,
  target_iid INTEGER, created TEXT);
CREATE TABLE access_tokens(id INTEGER PRIMARY KEY, project_id INTEGER, name TEXT, scopes TEXT, created TEXT, last_used TEXT,
  expires TEXT, revoked INTEGER DEFAULT 0);
"""
V3_TODAY = "2026-12-01"
PRIORITIES = ["priority::high", "priority::medium", "priority::low"]
WORKFLOW = ["workflow::in-progress", "workflow::blocked", "workflow::done"]
FILES = ["docs/install.md", "docs/api.md", "docs/changelog.md", "src/auth/login.py", "src/auth/tokens.py", "src/api/routes.py",
         "src/api/schemas.py", "src/core/cache.py", "src/core/config.py", "src/db/schema.sql", "db/migrations/0042_add_index.sql",
         "db/migrations/0043_backfill.sql", "ci/build.yml", "ci/deploy.yml", "README.md", "tests/test_api.py", "tests/test_auth.py"]
OWNER_PATTERNS = ["/docs/", "/src/", "/src/auth/", "*.sql", "/ci/", "/tests/"]
FILES_MORE = ["docs/deploy.md", "docs/faq.md", "src/auth/session.py", "src/auth/oauth.py", "src/api/users.py", "src/api/billing.py",
              "src/core/queue.py", "src/core/logging.py", "src/db/models.py", "src/db/queries.sql", "db/migrations/0044_users_email.sql",
              "db/migrations/0045_drop_legacy.sql", "db/seeds/demo.sql", "ci/test.yml", "ci/lint.yml", "tests/test_core.py",
              "tests/test_db.py", "Makefile", "pyproject.toml"]  # the v3 scale-up's extra merge requests also touch these
POLICY_PATHS = ["src/auth/", "db/", "ci/"]
JOBS = [("build", "compile"), ("test", "unit-tests"), ("test", "integration"), ("test", "lint"), ("deploy", "docs-build")]
TOKEN_NAMES = ["ci-deploy", "ci-release", "renovate-bot", "grafana-read", "backup-sync", "docs-publisher", "sentry-hook",
               "registry-pull", "metrics-export", "migration-runner", "ci-cache", "audit-export", "chatops"]
WRITE_SCOPES = ("api", "write_repository")
SCOPE_SETS = [["api"], ["read_api"], ["read_repository"], ["write_repository"], ["read_api", "read_repository"],
              ["api", "read_registry"], ["read_registry"], ["write_repository", "read_repository"]]
TOKEN_POLICY = """Project access tokens: review policy

We review the access tokens of our repositories every quarter. The person doing the review picks a cutoff date and applies these rules, in order, to every active token:

1. Tokens whose name starts with "ci-" are rotated by the CI system. Never revoke them by hand, even when rule 3 would apply.
2. Expired tokens no longer work. Leave them alone; they disappear on their own.
3. Revoke every token with write access (the api or the write_repository scope) that has not been used since the cutoff date. A token that has never been used counts as unused if it was created before the cutoff date.
4. Tokens with read-only scopes stay until they expire.

Revoked tokens cannot be restored: the owner has to create a new one."""


def _d(x: date) -> str:
    return str(x)


def _sha(r) -> str:
    return "".join(r.choice("0123456789abcdef") for _ in range(40))


def _slug(t: str) -> str:
    return "-".join(t.lower().replace(":", "").split())[:40]


def extend_v3(seed: int, d: dict) -> dict:
    """v3 data on top of v2: scoped labels, linked issues, time logs, wiki policy pages, CODEOWNERS, branches, merge
    requests (reviewers, approvals by commit, threads), pipelines and jobs, an activity feed, project access tokens, and
    member activity / expiry / external and blocked accounts. The four large v1 repos (ids 11-14) get the code-review and
    CI data; every repo you belong to (ids 1-14) gets an on-call rota and an access policy; the repos you own get tokens."""
    import json
    r = Random(f"forge:{seed}:v3")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 3}]
    for k in ("issue_links", "timelogs", "wiki_pages", "repo_files", "branches", "merge_requests", "mr_files", "mr_reviewers",
              "mr_approvals", "mr_threads", "pipelines", "jobs", "events", "access_tokens"):
        d[k] = []
    users = {u["id"]: u for u in d["users"]}
    for u in d["users"]:
        u["external"], u["state"] = 0, "active"
    for i in d["issues"]:
        i["lock_version"], i["confidential"] = r.randint(0, 5), int(r.random() < 0.08)
    for m in d["milestones"]:
        m["state"] = "active"
    mine = [p["id"] for p in d["projects"] if p["id"] <= 14]  # repos you are a member of (Maintainer or Owner)
    big = [p["id"] for p in d["projects"] if 11 <= p["id"] <= 14]
    pname = {p["id"]: p["name"] for p in d["projects"]}

    def team(pid):
        return {m["user_id"]: m["role"] for m in d["members"] if m["project_id"] == pid}

    # look-alike members: in each big repo, one member's same-name twin account joins as a Reporter (logs time, closes issues)
    by_name = {}
    for u in d["users"]:
        by_name.setdefault(u["name"], []).append(u["id"])
    for pid in big:
        tm = team(pid)
        twins = [(u, v) for u in sorted(tm) if u != 1 for v in by_name[users[u]["name"]] if v != u and v not in tm]
        if twins:
            d["members"].append({"project_id": pid, "user_id": r.choice(twins)[1], "role": "Reporter"})
    # member activity, external and blocked accounts (each repo you belong to has 1+ external and 1+ stale Guest/Reporter)
    for m in d["members"]:
        m["last_activity"] = _d(date(2026, 2, 1) + timedelta(days=r.randint(0, 300)))
        m["expires_at"] = _d(date(2027, 1, 1) + timedelta(days=r.randint(0, 300))) if r.random() < 0.15 else None
    for pid in mine:
        ms = [m for m in d["members"] if m["project_id"] == pid and m["role"] not in ("Owner", "Maintainer") and m["user_id"] != 1]
        if len(ms) < 2:
            continue
        r.shuffle(ms)
        users[ms[0]["user_id"]]["external"] = 1
        low = [m for m in ms[1:] if m["role"] in ("Guest", "Reporter")] or ms[1:2]
        low[0]["role"] = low[0]["role"] if low[0]["role"] in ("Guest", "Reporter") else "Guest"
        low[0]["last_activity"] = _d(date(2026, 2, 1) + timedelta(days=r.randint(0, 90)))
        if r.random() < 0.6 and len(ms) > 2:
            users[ms[-1]["user_id"]]["external"] = 1
    for u in r.sample([u for u in d["users"] if u["id"] > 1], 4):
        u["state"] = "blocked"
    ext = [u for u in d["users"] if u["id"] > 1 and r.random() < 0.06]
    for u in ext:
        u["external"] = 1

    labels = {}
    for lab in d["labels"]:
        labels.setdefault(lab["project_id"], {})[lab["name"]] = lab["id"]

    def add_label(pid, name):
        if name not in labels.setdefault(pid, {}):
            lid = len(d["labels"]) + 1
            d["labels"].append({"id": lid, "project_id": pid, "name": name})
            labels[pid][name] = lid
        return labels[pid][name]
    issues_of = {}
    for i in d["issues"]:
        issues_of.setdefault(i["project_id"], []).append(i)
    has = {}
    for il in d["issue_labels"]:
        has.setdefault(il["issue_id"], set()).add(il["label_id"])

    def label_issue(i, name):
        lid = add_label(i["project_id"], name)
        if lid not in has.setdefault(i["id"], set()):
            has[i["id"]].add(lid)
            d["issue_labels"].append({"issue_id": i["id"], "label_id": lid})

    wiki = d["wiki_pages"]

    def page(pid, slug, title, body, meta=None):
        wiki.append({"id": len(wiki) + 1, "project_id": pid, "slug": slug, "title": title, "body": body,
                     "meta": json.dumps(meta) if meta is not None else ""})

    for pid in big:
        iss, tm = issues_of[pid], team(pid)
        for name in PRIORITIES + WORKFLOW:
            add_label(pid, name)
        opn = [i for i in iss if i["state"] == "open"]
        for i in iss:
            if r.random() < 0.4:
                label_issue(i, r.choice(PRIORITIES))
            if i["state"] == "open":
                x = r.random()
                if x < 0.12:
                    label_issue(i, "workflow::done")
                elif x < 0.24:
                    label_issue(i, "workflow::blocked")
                elif x < 0.42:
                    label_issue(i, "workflow::in-progress")
        done = [i for i in opn if labels[pid]["workflow::done"] in has.get(i["id"], ())]
        for i in r.sample([i for i in opn if i not in done and labels[pid]["workflow::blocked"] not in has.get(i["id"], ())],
                          max(0, 8 - len(done))):
            label_issue(i, "workflow::done")
            done.append(i)
        _links(r, d, iss, done)
        _triage_page(r, page, pid, pname[pid], iss, has, labels[pid], d["milestones"])
        _merge_page(r, page, pid)
        # a closed milestone among the active ones (milestone rollover: the next *active* milestone)
        ms = sorted((m for m in d["milestones"] if m["project_id"] == pid), key=lambda m: m["due_date"])
        mid = len(d["milestones"]) + 1
        due = date.fromisoformat(ms[0]["due_date"]) + timedelta(days=r.randint(3, 20))
        d["milestones"].append({"id": mid, "project_id": pid, "title": f"Sprint {r.randint(41, 48)}", "due_date": _d(due),
                                "description": "", "state": "closed"})
        for i in r.sample([i for i in iss if i["state"] == "closed"], 3):
            i["milestone_id"] = mid
        _code_review(r, d, pid, tm, users)
        _timelogs(r, d, iss, team(pid))
        _events(r, d, pid, iss, team(pid))
    for pid in mine:
        _rota_page(r, page, pid, team(pid), {u['id']: u['username'] for u in d['users']})
        _access_page(r, page, pid)
    _timesheets(r, d, page, mine, pname)
    _tokens(r, d)
    _scale_v3(seed, d, page, mine, pname, users, big, team)
    for i in d["issues"]:  # issues carry their v3 columns explicitly (others take the column default)
        i.setdefault("lock_version", 0)
    return d


def _scale_v3(seed, d, page, mine, pname, users, big, team):
    """v3 scale-up (Dec 6; ops/audit/tasks/v3-scale-forge.md). Its own random stream, so every row made above keeps its
    values, apart from these renumberings:
    (1) each big repo gets about twice as many more merge requests (_code_review extra: 35-50 open ones per repo in all,
    with their branches, pipelines, jobs, reviewers, approvals and threads); merge request numbers (iid) and ids are then
    renumbered by creation date, pipeline, job and event ids follow creation order again, and the new merge requests'
    opened / merged / closed events join the activity feed;
    (2) four more weekly timesheets of yours (the October weeks) on your home repo's wiki, like the November ones."""
    rs = Random(f"forge:{seed}:v3:scale")
    n_mr = len(d["merge_requests"])
    for pid in big:
        _code_review(rs, d, pid, team(pid), users, extra=True)
    # merge requests: iid by creation date per repo, ids in (repo, iid) order
    remap_iid, remap_id = {}, {}
    rows = sorted(d["merge_requests"], key=lambda m: (m["project_id"], m["created"], m["id"]))
    k = {}
    for m in rows:
        k[m["project_id"]] = k.get(m["project_id"], 0) + 1
        remap_iid[(m["project_id"], m["iid"])] = k[m["project_id"]]
        remap_id[m["id"]] = len(remap_id) + 1
    new_ids = {m["id"] for m in rows if m["id"] > n_mr}
    for m in rows:
        m["iid"], m["id"] = remap_iid[(m["project_id"], m["iid"])], remap_id[m["id"]]
    d["merge_requests"] = rows
    new_ids = {remap_id[i] for i in new_ids}
    for t in ("mr_files", "mr_reviewers", "mr_approvals", "mr_threads"):
        for x in d[t]:
            x["mr_id"] = remap_id[x["mr_id"]]
    d["mr_files"].sort(key=lambda x: (x["mr_id"], x["path"]))
    for t in ("mr_reviewers", "mr_approvals"):
        d[t].sort(key=lambda x: x["mr_id"])  # stable: each merge request's rows keep their order
    d["mr_threads"].sort(key=lambda x: (x["mr_id"], x["id"]))
    for n, x in enumerate(d["mr_threads"], 1):
        x["id"] = n
    # activity feed: the new merge requests' events, then every repo's feed in date order with ids in that order
    ev = [dict(e) for e in d["events"]]
    for e in ev:
        if e["target_type"] == "merge_request":
            e["target_iid"] = remap_iid[(e["project_id"], e["target_iid"])]
    for m in (m for m in d["merge_requests"] if m["id"] in new_ids):
        members = sorted(team(m["project_id"]))
        c = date.fromisoformat(m["created"])
        add = [(c, m["author_id"], "opened")]
        if m["state"] == "merged":
            add.append((date.fromisoformat(m["merged_at"]), m["merged_by"], "merged"))
        elif m["state"] == "closed":
            add.append((c + timedelta(days=rs.randint(1, 20)), rs.choice(members), "closed"))
        ev += [{"id": None, "project_id": m["project_id"], "user_id": u, "action": a, "target_type": "merge_request",
                "target_iid": m["iid"], "created": _d(day)} for day, u, a in add if day <= date(2026, 11, 30)]
    order = {pid: k for k, pid in enumerate(big)}
    ev.sort(key=lambda e: (order[e["project_id"]], e["created"], e["action"] != "opened"))
    for n, e in enumerate(ev, 1):
        e["id"] = n
    d["events"] = ev
    # pipelines in creation order per repo (ties: branch name, then the order they were made in), jobs follow them
    pls = sorted(d["pipelines"], key=lambda p: (order[p["project_id"]], p["created"], p["ref"], p["id"]))
    remap_pl = {p["id"]: n for n, p in enumerate(pls, 1)}
    for p in pls:
        p["id"] = remap_pl[p["id"]]
    d["pipelines"] = pls
    for j in d["jobs"]:
        j["pipeline_id"] = remap_pl[j["pipeline_id"]]
    d["jobs"].sort(key=lambda j: (j["pipeline_id"], j["id"]))
    for n, j in enumerate(d["jobs"], 1):
        j["id"] = n
    # (2) the October timesheets
    _timesheets(rs, d, page, mine, pname, first=date(2026, 10, 5))


def _links(r, d, iss, done):
    """Blocking links for the "close the done issues" chores: a done issue blocked by another done one, by an open
    not-done one, a two-step chain ending at an open not-done one, blocked by a closed one, and a mere "relates to"."""
    opn_other = [i for i in iss if i["state"] == "open" and i not in done]
    closed = [i for i in iss if i["state"] == "closed"]
    dn = r.sample(done, len(done))
    links = d["issue_links"]

    def blocks(a, b, kind="blocks"):
        links.append({"source_id": a["id"], "target_id": b["id"], "kind": kind})
    blocks(dn[1], dn[0])                    # dn0 blocked by dn1 (both close)
    blocks(r.choice(opn_other), dn[2])      # dn2 stays
    blocks(dn[4], dn[3])                    # dn3 <- dn4 <- open: both stay
    blocks(r.choice(opn_other), dn[4])
    blocks(r.choice(closed), dn[5])         # blocked by a closed issue: closes
    blocks(dn[6], r.choice(opn_other), "relates_to")  # related, not blocking
    for _ in range(r.randint(1, 3)):        # a done issue blocking something else does not matter
        blocks(r.choice(dn[5:]), r.choice(opn_other))
    if len(dn) > 8 and r.random() < 0.5:
        blocks(dn[8], dn[7])
    seen = set()
    d["issue_links"][:] = [x for x in links if (x["source_id"], x["target_id"]) not in seen and not seen.add((x["source_id"], x["target_id"]))]
    for _ in range(r.randint(6, 12)):       # noise among the other issues
        a, b = r.sample(iss, 2)
        if (a["id"], b["id"]) not in seen and (b["id"], a["id"]) not in seen:
            seen.add((a["id"], b["id"]))
            links.append({"source_id": a["id"], "target_id": b["id"], "kind": r.choice(["blocks", "relates_to"])})


def _triage_page(r, page, pid, name, iss, has, labs, milestones):
    present = [x for x in ("security", "bug", "performance", "ux", "feature", "docs", "tech-debt", "needs-triage") if x in labs]
    first = next((x for x in ("security", "performance") if x in present), present[0])
    second = next((x for x in ("bug", "ux", "tech-debt") if x in present and x != first), next(x for x in present if x != first))
    rest = [x for x in present if x not in (first, second)]
    low = r.sample(rest, min(len(rest), r.choice([1, 2])))
    ms = sorted((m for m in milestones if m["project_id"] == pid), key=lambda m: m["due_date"])
    planned = r.choice(ms)
    cut = _d(date(2026, 4, 1) + timedelta(days=r.randint(0, 120)))
    meta = {"first": first, "second": second, "cut": cut, "milestone": planned["title"], "low": low}
    low_txt = " or ".join(f"`{x}`" for x in low)
    body = f"""Triage policy for {name}

Every open issue should carry exactly one priority label (priority::high, priority::medium or priority::low). The triage rotation applies these rules.

Issues that already have a priority label keep it, even if the rules below would give another one. Confidential issues are triaged by the security team: leave them alone. Issues with no labels at all wait for the weekly triage call, so do not give them a priority either.

For every other open issue, the first rule that matches decides:
1. An issue labeled `{first}` is priority::high.
2. A `{second}` issue opened before {cut} is priority::high too: it has waited long enough.
3. An issue in the {planned["title"]} milestone is priority::medium.
4. Any other `{second}` issue is priority::medium.
5. An issue labeled {low_txt} is priority::low.
6. Anything else is priority::medium.
"""
    page(pid, "triage-policy", "Triage policy", body, meta)


def _merge_page(r, page, pid):
    n, path = r.choice([1, 2]), r.choice(POLICY_PATHS)
    body = f"""Merging into main

Anyone with Maintainer access merges. A merge request into main may be merged when all of these hold:
- it is not a draft;
- its latest pipeline passed;
- it has at least {"one approval" if n == 1 else "two approvals"} of its latest commit. Pushing new commits resets earlier approvals: an approval of an older commit does not count;
- every discussion thread on it is resolved;
- if it changes any file under /{path} (that folder at the root of the repository; paths are shown from the root), one of those approvals comes from a Maintainer (or the Owner) of the repo.

Merge requests into a release branch are backports: the release manager merges those, never us.

Merge in order of merge request number, oldest first. Merging one can put a later one into conflict; a merge request with conflicts waits for its author to rebase it.
"""
    page(pid, "merge-policy", "Merge policy", body, {"approvals": n, "path": path})


def _rota_page(r, page, pid, tm, un):
    pool = sorted(u for u, ro in tm.items() if u != 1 and ro in ("Developer", "Maintainer", "Owner")) or sorted(u for u in tm if u != 1)
    weeks = [date(2026, 11, 2) + timedelta(weeks=k) for k in range(9)]
    rota = [r.choice(pool) for _ in weeks]
    for k in range(1, len(rota)):
        if rota[k] == rota[k - 1] and len(pool) > 1:
            rota[k] = r.choice([u for u in pool if u != rota[k - 1]])
    body = ("On-call rota\n\nThe on-call person picks up incoming issues and anything handed over from people who leave. If the "
            "person on call for a week is away or has left the company, the next week's on-call person covers for them.\n\n"
            + "\n".join(f"Week of {w.strftime('%B')} {w.day}, {w.year}: @{un[u]}" for w, u in zip(weeks, rota)))
    page(pid, "on-call-rota", "On-call rota", body, {"weeks": [_d(w) for w in weeks], "rota": rota})


def _access_page(r, page, pid):
    meta = {"ext": r.choice(["2026-12-31", "2027-01-31", "2027-02-28", "2027-03-31"]),
            "stale": _d(date(2026, 4, 1) + timedelta(days=r.randint(0, 120))), "unassign": r.random() < 0.5}
    e = date.fromisoformat(meta["ext"])
    st = date.fromisoformat(meta["stale"])
    body = f"""Access policy

We review who can access this repo every quarter. The reviewer goes through the Members page and applies these rules:

- Maintainers and the Owner are reviewed by the admins, not here: never change them.
- Blocked accounts lose their access: remove them.
- Guests and Reporters with no activity since {st.strftime('%B')} {st.day}, {st.year} lose their access: remove them.
- Every other member who is an external user keeps access only until {e.strftime('%B')} {e.day}, {e.year}: make their access expire on that date, unless it already expires earlier.
""" + ("- When you remove someone, also unassign them from the issues they are assigned to here.\n" if meta["unassign"] else
       "- When you remove someone, leave their issue assignments as they are: the team lead reassigns them.\n")
    page(pid, "access-policy", "Access policy", body, meta)


def _code_review(r, d, pid, tm, users, extra=False):
    """Merge requests with engineered profiles (eligible under the merge policy, and near misses that fail exactly one
    rule), branches, CODEOWNERS and pipelines with jobs for one big repo.
    extra (v3 scale-up, _scale_v3): about twice as many more merge requests with their branches, pipelines, reviewers and
    approvals on a repo that already has its code-review data (no CODEOWNERS, protected branches, other branches or main
    pipelines); the first call's draws are unchanged."""
    import json
    meta = json.loads(next(w["meta"] for w in d["wiki_pages"] if w["project_id"] == pid and w["slug"] == "merge-policy"))
    n_appr, path = meta["approvals"], meta["path"]
    others = sorted(u for u in tm if u != 1)
    maint = sorted(u for u, ro in tm.items() if ro in ("Maintainer", "Owner"))
    non_maint = sorted(u for u, ro in tm.items() if ro not in ("Maintainer", "Owner"))
    if extra:
        release = next(b["name"] for b in d["branches"] if b["project_id"] == pid and b["protected"]
                       and b["name"].startswith("release/") and b["name"] != "release/1.9")
    else:
        release = f"release/{r.choice(['2.4', '2.5', '3.0'])}"
    if not extra:
        # CODEOWNERS: "*" first, then the specific patterns in a random order (the last matching pattern wins)
        owners_pool = sorted(u for u, ro in tm.items() if u != 1 and ro in ("Developer", "Maintainer", "Owner")) or others
        pats = r.sample(OWNER_PATTERNS, len(OWNER_PATTERNS))
        lines = [("*", r.sample(owners_pool, 1))] + [(p, r.sample(owners_pool, min(len(owners_pool), r.choice([1, 1, 2])))) for p in pats]
        un = {u["id"]: u["username"] for u in d["users"]}
        body = "# Code owners. The last matching pattern takes precedence.\n" + "\n".join(
            f"{p:<14}" + " ".join("@" + un[u] for u in us) for p, us in lines)
        d["repo_files"] += [{"project_id": pid, "path": "CODEOWNERS", "body": body},
                            {"project_id": pid, "path": "README.md", "body": f"# {pid}\n\nSee the wiki for our policies."}]
    near_miss = ["draft", "pipe", "appr", "thread", "path", "target", "conflict"]
    if extra:
        profiles = ["E"] * r.randint(7, 10) + near_miss * 2 + ["R"] * r.randint(3, 6)
    else:
        profiles = ["E"] * r.randint(3, 5) + near_miss + ["R"] * r.randint(1, 3)
    r.shuffle(profiles)
    if extra:
        states = profiles + ["merged"] * r.randint(8, 12) + ["closed"] * r.randint(4, 6)
    else:
        states = profiles + ["merged"] * r.randint(4, 6) + ["closed"] * r.randint(2, 3)
    r.shuffle(states)
    mrs, mr_rows = [], d["merge_requests"]
    names = set()
    if extra:
        names |= {b["name"] for b in d["branches"] if b["project_id"] == pid}
        names |= {m["source_branch"] for m in mr_rows if m["project_id"] == pid}
    pool = FILES + FILES_MORE if extra else FILES
    k0 = max([m["iid"] for m in mr_rows if m["project_id"] == pid], default=0) if extra else 0
    mine0 = len(mr_rows)
    base = date(2026, 6, 1)
    for k, prof in enumerate(states, 1):
        title = f"{r.choice(VERBS)} {r.choice(THINGS)}"
        while True:
            br = f"{r.choice(['feature', 'fix', 'chore'])}/{_slug(title)}-{r.randint(10, 99)}"
            if br not in names:
                names.add(br)
                break
        author = r.choice(others)
        created = base + timedelta(days=int(k * 160 / len(states)) + r.randint(0, 3))
        opened = prof not in ("merged", "closed")
        files = r.sample([f for f in pool if not f.startswith(path)], r.randint(1, 3))
        if prof == "path" or (prof in ("E", "R") and r.random() < 0.3):
            files.append(r.choice([f for f in pool if f.startswith(path)]))
        mr = {"id": len(mr_rows) + 1, "project_id": pid, "iid": k0 + k, "title": ("Draft: " if prof == "draft" else "") + title,
              "author_id": author, "source_branch": br, "target_branch": release if prof == "target" else "main",
              "state": "opened" if opened else prof, "draft": int(prof == "draft"), "head_sha": _sha(r),
              "has_conflicts": int(prof == "conflict"), "lock_version": r.randint(0, 4), "created": _d(created),
              "merged_at": _d(created + timedelta(days=r.randint(1, 9))) if prof == "merged" else None,
              "merged_by": r.choice(maint) if prof == "merged" else None}
        mr_rows.append(mr)
        mrs.append((mr, prof, files))
        d["mr_files"] += [{"mr_id": mr["id"], "path": f} for f in sorted(set(files))]
    # two eligible MRs share a file: merging the older one puts the newer one into conflict
    el = [x for x in mrs if x[1] == "E"]
    if len(el) >= 2:
        a, b = r.sample(el, 2)
        f = r.choice([x for x in a[2] if not x.startswith(path)] or a[2])
        if f not in b[2]:
            b[2].append(f)
            d["mr_files"].append({"mr_id": b[0]["id"], "path": f})
    near = [x for x in mrs if x[1] in ("thread", "appr")]
    if el and near:  # an eligible MR shares a file with a near miss too (that one only gets a conflict marker)
        a, b = r.choice(el), r.choice(near)
        f = r.choice(a[2])
        if f not in b[2]:
            b[2].append(f)
            d["mr_files"].append({"mr_id": b[0]["id"], "path": f})
    for mr, prof, files in mrs:
        if mr["state"] != "opened":
            continue
        cand = [u for u in tm if u != mr["author_id"]]
        touches = any(f.startswith(path) for f in files)
        if prof in ("E", "draft", "pipe", "thread", "target", "conflict") or (prof == "R" and r.random() < 0.5):
            appr = r.sample(cand, min(len(cand), n_appr + r.choice([0, 0, 1])))
            if touches and not set(appr) & set(maint):
                appr[0] = r.choice([u for u in maint if u != mr["author_id"]] or maint)
            current = appr
            stale = r.sample([u for u in cand if u not in appr], r.choice([0, 1])) if prof != "R" else []
        elif prof == "appr":
            current = r.sample([u for u in cand if u in maint or not touches], n_appr - 1) if n_appr > 1 else []
            stale = r.sample([u for u in cand if u not in current], 1 + r.choice([0, 1]))
        elif prof == "path":
            current = r.sample([u for u in cand if u in non_maint], min(n_appr, len([u for u in cand if u in non_maint])))
            stale = r.sample([u for u in cand if u in maint and u not in current], min(1, len([u for u in cand if u in maint and u not in current])))
        else:
            current, stale = r.sample(cand, r.choice([0, 1])), []
        for u in dict.fromkeys(current):
            d["mr_approvals"].append({"mr_id": mr["id"], "user_id": u, "sha": mr["head_sha"]})
        for u in stale:
            if u not in current:
                d["mr_approvals"].append({"mr_id": mr["id"], "user_id": u, "sha": _sha(r)})
        # reviewers: none on ~40%; else 1-3, drawn from approvers and others, you on about half of them
        if r.random() < 0.4:
            revs = []
        else:
            revs = r.sample(cand, min(len(cand), r.randint(1, 3)))
            if 1 in cand and 1 not in revs and r.random() < 0.6:
                revs.append(1)
        d["mr_reviewers"] += [{"mr_id": mr["id"], "user_id": u} for u in dict.fromkeys(revs)]
        n_thr = r.randint(0, 2) + (prof == "thread")
        for t in range(n_thr):
            d["mr_threads"].append({"id": len(d["mr_threads"]) + 1, "mr_id": mr["id"], "author_id": r.choice(list(tm)),
                                    "body": r.choice(["Can we add a test for this?", "Nit: naming.", "Is this behind a flag?",
                                                      "This changes the public API, please document it.", "Looks good overall."]),
                                    "resolved": int(not (prof == "thread" and t == 0) and (prof != "R" or r.random() < 0.6))})
    # my approvals: on some MRs where I review, an approval of the head commit or of an older one
    for row in [x for x in d["mr_reviewers"] if x["user_id"] == 1]:
        mr = next(m for m in mr_rows if m["id"] == row["mr_id"])
        if mr["project_id"] == pid and mr["id"] > mine0 and not any(a["mr_id"] == mr["id"] and a["user_id"] == 1
                                                                   for a in d["mr_approvals"]):
            x = r.random()
            if x < 0.3:
                d["mr_approvals"].append({"mr_id": mr["id"], "user_id": 1, "sha": mr["head_sha"]})
            elif x < 0.6:
                d["mr_approvals"].append({"mr_id": mr["id"], "user_id": 1, "sha": _sha(r)})
    # branches: main and the release branches are protected; MR branches; 25-50 other branches
    br = d["branches"]
    if not extra:
        br.append({"project_id": pid, "name": "main", "sha": _sha(r), "last_commit": "2026-11-28", "merged": 0, "protected": 1})
        br.append({"project_id": pid, "name": release, "sha": _sha(r), "last_commit": "2026-11-20", "merged": 0, "protected": 1})
        br.append({"project_id": pid, "name": "release/1.9", "sha": _sha(r),
                   "last_commit": _d(date(2026, 3, 1) + timedelta(days=r.randint(0, 40))), "merged": 1, "protected": 1})
    for mr, prof, files in mrs:
        c = date.fromisoformat(mr["created"])
        if mr["state"] == "opened":
            if prof == "target":  # a backport: its branch is long merged into main, the MR into the release branch is open
                br.append({"project_id": pid, "name": mr["source_branch"], "sha": mr["head_sha"],
                           "last_commit": _d(date(2026, 3, 1) + timedelta(days=r.randint(0, 60))), "merged": 1, "protected": 0})
            else:
                br.append({"project_id": pid, "name": mr["source_branch"], "sha": mr["head_sha"],
                           "last_commit": _d(c + timedelta(days=r.randint(0, 30))), "merged": 0, "protected": 0})
        elif r.random() < (0.7 if mr["state"] == "merged" else 0.5):
            br.append({"project_id": pid, "name": mr["source_branch"], "sha": mr["head_sha"], "last_commit": _d(c),
                       "merged": int(mr["state"] == "merged"), "protected": 0})
    for _ in range(0 if extra else r.randint(25, 50)):
        t = f"{r.choice(['feature', 'fix', 'chore', 'spike'])}/{_slug(r.choice(THINGS))}-{r.randint(100, 999)}"
        if t in names:
            continue
        names.add(t)
        br.append({"project_id": pid, "name": t, "sha": _sha(r), "last_commit": _d(date(2026, 2, 1) + timedelta(days=r.randint(0, 300))),
                   "merged": int(r.random() < 0.55), "protected": 0})
    # pipelines: per MR branch (the latest at the MR's head), other branches, and many on main
    if extra:
        allowed = {j["name"] for j in d["jobs"] if j["allow_failure"]
                   and j["pipeline_id"] in {pl["id"] for pl in d["pipelines"] if pl["project_id"] == pid}}
    else:
        allowed = set(r.sample(["lint", "docs-build", "integration"], r.choice([1, 2])))
    plist = []
    for mr, prof, files in mrs:
        c = date.fromisoformat(mr["created"])
        k = r.randint(1, 4)
        for j in range(k):
            last = j == k - 1
            if last and mr["state"] == "opened":
                st = ("failed" if r.random() < 0.7 else "running") if prof == "pipe" else \
                     ("passed" if prof != "R" else r.choice(["passed", "failed", "failed"]))
            else:
                st = r.choice(["passed", "failed", "failed", "canceled"])
            day = c + timedelta(days=j * 2 + (3 if last else 0))
            plist.append((day, mr["source_branch"], mr["head_sha"] if last else _sha(r), st, mr["author_id"]))
    for b in [] if extra else [x for x in br if x["project_id"] == pid and x["name"] not in {m[0]["source_branch"] for m in mrs}
                               and not x["protected"]]:
        for _ in range(r.randint(0, 2)):
            plist.append((date.fromisoformat(b["last_commit"]) - timedelta(days=r.randint(0, 5)), b["name"], _sha(r),
                          r.choice(["passed", "failed", "canceled"]), r.choice(others)))
    for _ in range(0 if extra else r.randint(60, 120)):
        plist.append((date(2026, 5, 1) + timedelta(days=r.randint(0, 210)), "main", _sha(r),
                      r.choice(["passed"] * 6 + ["failed", "canceled"]), r.choice(others)))
    plist.sort(key=lambda x: (x[0], x[1]))
    for day, ref, sha, st, uid in plist:
        pl = {"id": len(d["pipelines"]) + 1, "project_id": pid, "ref": ref, "sha": sha, "status": st, "created": _d(day), "user_id": uid}
        d["pipelines"].append(pl)
        _jobs(r, d, pl, allowed)


def _jobs(r, d, pl, allowed):
    st = pl["status"]
    jobs = []
    if st == "passed":
        jobs = [(stg, n, "failed" if n in allowed and r.random() < 0.3 else "success") for stg, n in JOBS]
    elif st == "failed":
        bad = r.sample([n for _, n in JOBS if n not in allowed], r.choice([1, 1, 2]))
        stop = min(i for i, (_, n) in enumerate(JOBS) if n in bad)
        stop_stage = JOBS[stop][0]
        order = ["build", "test", "deploy"]
        for stg, n in JOBS:
            if order.index(stg) > order.index(stop_stage):
                jobs.append((stg, n, "skipped"))
            elif n in bad:
                jobs.append((stg, n, "failed"))
            else:
                jobs.append((stg, n, "failed" if n in allowed and r.random() < 0.5 else "success"))
    elif st == "running":
        jobs = [(stg, n, "success" if stg == "build" else "running" if stg == "test" else "created") for stg, n in JOBS]
    else:
        jobs = [(stg, n, "success" if stg == "build" else "canceled") for stg, n in JOBS]
    for stg, n, s in jobs:
        d["jobs"].append({"id": len(d["jobs"]) + 1, "pipeline_id": pl["id"], "name": n, "stage": stg, "status": s,
                          "allow_failure": int(n in allowed), "retried_from": None})


def _timelogs(r, d, iss, tm):
    members = sorted(tm)
    for i in r.sample(iss, min(len(iss), 45)):
        for _ in range(r.randint(1, 5)):
            u = i["assignee_id"] if i["assignee_id"] and r.random() < 0.5 else r.choice(members)
            secs = r.choice([900, 1800, 2700, 3600, 5400, 7200, 10800, 14400])
            if r.random() < 0.07:
                secs = -r.choice([900, 1800, 3600])
            d["timelogs"].append({"id": len(d["timelogs"]) + 1, "issue_id": i["id"], "user_id": u, "seconds": secs,
                                  "spent_on": _d(date(2026, 7, 1) + timedelta(days=r.randint(0, 152))),
                                  "summary": r.choice(["", "", "investigation", "review", "pairing", "fix", "correction"])})


def _events(r, d, pid, iss, tm):
    """The repo's activity feed: issue opened / closed / reopened, merge request opened / merged / closed, pushes."""
    members = sorted(tm)
    weights = [r.choice([1, 2, 3, 5, 8]) for _ in members]
    ev = []
    for i in iss:
        c = date.fromisoformat(i["created"])
        ev.append((c, i["author_id"], "opened", "issue", i["number"]))
        t = c
        for _ in range(r.choice([0, 0, 1, 1])):  # closed and reopened before its current state
            t = t + timedelta(days=r.randint(1, 25))
            ev.append((t, r.choices(members, weights)[0], "closed", "issue", i["number"]))
            t = t + timedelta(days=r.randint(0, 6))
            ev.append((t, r.choices(members, weights)[0], "reopened", "issue", i["number"]))
        if i["state"] == "closed":
            t = t + timedelta(days=r.randint(1, 40))
            ev.append((t, r.choices(members, weights)[0], "closed", "issue", i["number"]))
    for mr in (m for m in d["merge_requests"] if m["project_id"] == pid):
        c = date.fromisoformat(mr["created"])
        ev.append((c, mr["author_id"], "opened", "merge_request", mr["iid"]))
        if mr["state"] == "merged":
            ev.append((date.fromisoformat(mr["merged_at"]), mr["merged_by"], "merged", "merge_request", mr["iid"]))
        elif mr["state"] == "closed":
            ev.append((c + timedelta(days=r.randint(1, 20)), r.choices(members, weights)[0], "closed", "merge_request", mr["iid"]))
    for _ in range(r.randint(60, 120)):
        ev.append((date(2026, 1, 5) + timedelta(days=r.randint(0, 325)), r.choice(members), "pushed", "branch", None))
    ev = [e for e in ev if e[0] <= date(2026, 11, 30)]
    ev.sort(key=lambda e: (e[0], e[2] != "opened"))
    for day, u, action, tt, iid in ev:
        d["events"].append({"id": len(d["events"]) + 1, "project_id": pid, "user_id": u, "action": action, "target_type": tt,
                            "target_iid": iid, "created": _d(day)})


def _timesheets(r, d, page, mine, pname, first=date(2026, 11, 2)):
    """Four weekly timesheets of yours (from the week of `first`) on the wiki of your first repo: entries by issue title
    and repo; some are non-billable, some already logged (a time log of yours with that date and duration exists)."""
    by_title = {}
    ok = [i for i in d["issues"] if i["project_id"] in mine and i["title"].split()[0] not in ("Speed", "up")]
    for i in ok:
        by_title.setdefault(i["title"], []).append(i)
    dup = sorted(t for t, xs in by_title.items() if len(xs) > 1)
    cands = ok
    home = min(p["id"] for p in d["projects"] if p["owner_id"] == 1)
    for w in range(4):
        start = first + timedelta(weeks=w)
        entries = []
        picks = [r.choice(by_title[t]) for t in r.sample(dup, min(len(dup), 2))]
        picks += r.sample([i for i in cands if i not in picks], r.randint(5, 7))
        special = r.sample(range(2, len(picks)), r.randint(2, 3))  # 1-2 already logged, 1 non-billable (never a twin title)
        for k, i in enumerate(picks):
            day = start + timedelta(days=r.randint(0, 4))
            secs = r.choice([900, 1800, 2700, 3600, 5400, 7200, 9000, 10800])
            kind = "log"
            if k == special[0]:
                kind = "nonbillable"
            elif k in special:
                kind = "logged"
                d["timelogs"].append({"id": len(d["timelogs"]) + 1, "issue_id": i["id"], "user_id": 1, "seconds": secs,
                                      "spent_on": _d(day), "summary": ""})
            entries.append({"issue_id": i["id"], "title": i["title"], "repo": pname[i["project_id"]], "day": _d(day),
                            "seconds": secs, "kind": kind})
        entries.sort(key=lambda e: e["day"])
        lines = []
        for e in entries:
            day = date.fromisoformat(e["day"])
            h, m = divmod(e["seconds"] // 60, 60)
            dur = " ".join(x for x in (f"{h}h" if h else "", f"{m}m" if m else "") if x)
            lines.append(f"- {day.strftime('%a %b')} {day.day}: {dur} on \"{e['title']}\" ({e['repo']})"
                         + (" (internal, non-billable: do not log)" if e["kind"] == "nonbillable" else ""))
        body = (f"My timesheet for the week of {start.strftime('%B')} {start.day}, {start.year}\n\n" + "\n".join(lines))
        page(home, f"timesheet-{_d(start)}", f"Timesheet: week of {start.strftime('%B')} {start.day}, {start.year}", body,
             {"start": _d(start), "entries": entries})


def _tokens(r, d):
    rows = d["access_tokens"]
    for p in d["projects"]:
        if p["owner_id"] != 1:
            continue
        for nm in r.sample(TOKEN_NAMES, r.randint(4, 7)):
            created = date(2025, 6, 1) + timedelta(days=r.randint(0, 480))
            used = None if r.random() < 0.2 else created + timedelta(days=r.randint(0, (date(2026, 11, 30) - created).days))
            expires = created + timedelta(days=r.choice([180, 365, 365, 540, 730]))
            rows.append({"id": len(rows) + 1, "project_id": p["id"], "name": nm, "scopes": ",".join(r.choice(SCOPE_SETS)),
                         "created": _d(created), "last_used": _d(used) if used else None, "expires": _d(expires), "revoked": 0})
