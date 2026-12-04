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
