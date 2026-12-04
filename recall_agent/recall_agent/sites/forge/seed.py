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
"""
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
