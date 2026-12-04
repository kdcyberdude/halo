from datetime import datetime, timedelta
from random import Random

from ..base import LAST, PASSWORD, WORDS, unique

SCHEMA = """
CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT, bio TEXT DEFAULT '');
CREATE TABLE forums(id INTEGER PRIMARY KEY, name TEXT UNIQUE, description TEXT);
CREATE TABLE subscriptions(user_id INTEGER, forum_id INTEGER, PRIMARY KEY(user_id, forum_id));
CREATE TABLE posts(id INTEGER PRIMARY KEY, forum_id INTEGER, author_id INTEGER, title TEXT, body TEXT, score INTEGER, created TEXT);
CREATE TABLE comments(id INTEGER PRIMARY KEY, post_id INTEGER, parent_id INTEGER, author_id INTEGER, body TEXT, created TEXT);
CREATE TABLE votes(user_id INTEGER, post_id INTEGER, value INTEGER, PRIMARY KEY(user_id, post_id));
"""
TOPICS = ("gardening retrocomputing cooking cycling photography boardgames homelab running woodworking astronomy "
          "aquariums baking climbing birding knitting chess").split()
OPENERS = ["Thoughts on", "Beginner question about", "Show and tell:", "Unpopular opinion about", "Help with",
           "Finally finished my", "Looking for advice on", "A short guide to", "What changed my mind about", "Budget"]
THINGS = ["setups", "first project", "weekend routine", "favorite tools", "winter plans", "storage ideas",
          "mistakes to avoid", "upgrade path", "starter kit", "local meetups", "long-term results", "cheap wins"]
COMMENTS = ["Great write-up, thanks!", "I had the same problem last year.", "Have you tried asking in the weekly thread?",
            "This is the way.", "Strong disagree, but interesting take.", "Saving this for later."]


def build(seed: int) -> dict:
    r = Random(f"forum:{seed}")
    unames = unique(r, lambda: f"{r.choice(WORDS)}_{r.choice(LAST).lower()}{r.randint(1, 99)}", 30)
    users = [{"id": i + 1, "username": u, "password": PASSWORD, "bio": r.choice(["", "Just here to learn.", "Lurker."])}
             for i, u in enumerate(unames)]
    forums = [{"id": i + 1, "name": t, "description": f"Everything about {t}."} for i, t in enumerate(r.sample(TOPICS, 8))]
    posts, comments, votes = [], [], []
    t0 = datetime(2026, 11, 1)
    for f in forums:
        titles = unique(r, lambda: f"{r.choice(OPENERS)} {f['name']} {r.choice(THINGS)}", 15)
        for title, score in zip(titles, r.sample(range(-5, 400), 15)):
            pid = len(posts) + 1
            posts.append({"id": pid, "forum_id": f["id"], "author_id": 1 if pid % 13 == 0 else r.randint(2, len(users)),
                          "title": title, "body": f"{title}. Curious what everyone here thinks.", "score": score,
                          "created": str(t0 + timedelta(minutes=r.randint(0, 40000)))})
            top = []
            for _ in range(r.randint(0, 5)):
                cid = len(comments) + 1
                parent = r.choice(top) if top and r.random() < 0.3 else None
                comments.append({"id": cid, "post_id": pid, "parent_id": parent, "author_id": r.randint(2, len(users)),
                                 "body": r.choice(COMMENTS), "created": posts[-1]["created"]})
                if parent is None:
                    top.append(cid)
    for p in r.sample(posts, 20):
        votes.append({"user_id": 1, "post_id": p["id"], "value": r.choice([1, 1, -1])})
    subs = [{"user_id": 1, "forum_id": f["id"]} for f in r.sample(forums, 3)]
    return {"users": users, "forums": forums, "posts": posts, "comments": comments, "votes": votes, "subscriptions": subs}


def extend(seed: int, d: dict) -> dict:
    """v1 data: v0 rows unchanged plus 40 users (8 prolific posters, each with a home forum) and 4 busy forums of
    45-60 posts; prolific users also post in the old forums; about a quarter of the new posts have no comments."""
    r = Random(f"forum:{seed}:v1")
    d = {k: list(v) for k, v in d.items()}
    unames = unique(r, lambda: f"{r.choice(WORDS)}_{r.choice(LAST).lower()}{r.randint(1, 99)}", 40, {u["username"] for u in d["users"]})
    u0 = len(d["users"])
    d["users"] += [{"id": u0 + i + 1, "username": u, "password": PASSWORD, "bio": r.choice(["", "Posting daily.", "Mod alumni."])}
                   for i, u in enumerate(unames)]
    heavy = r.sample(range(u0 + 1, u0 + 41), 8)
    old = [f["id"] for f in d["forums"]]
    new = [{"id": len(old) + i + 1, "name": t, "description": f"Everything about {t}."}
           for i, t in enumerate(r.sample([t for t in TOPICS if t not in {f["name"] for f in d["forums"]}], 4))]
    d["forums"] += new
    home = {f["id"]: heavy[2 * i: 2 * i + 2] for i, f in enumerate(new)}
    t0 = datetime(2026, 11, 1)

    def post(fid, author, title, score):
        pid = len(d["posts"]) + 1
        d["posts"].append({"id": pid, "forum_id": fid, "author_id": author, "title": title,
                           "body": f"{title}. Curious what everyone here thinks.", "score": score,
                           "created": str(t0 + timedelta(minutes=r.randint(0, 40000)))})
        for _ in range(0 if r.random() < 0.25 else r.randint(1, 4)):
            d["comments"].append({"id": len(d["comments"]) + 1, "post_id": pid, "parent_id": None,
                                  "author_id": r.randint(2, len(d["users"])), "body": r.choice(COMMENTS), "created": d["posts"][-1]["created"]})
        if r.random() < 0.2:
            d["votes"].append({"user_id": 1, "post_id": pid, "value": r.choice([1, 1, -1])})

    taken = {p["title"] for p in d["posts"]}
    for f in new:
        n = r.randint(45, 60)
        titles = unique(r, lambda: f"{r.choice(OPENERS)} {f['name']} {r.choice(THINGS)}", n, taken)
        taken |= set(titles)
        scores = r.sample(range(-10, 400), n)
        for title, score in zip(titles, scores):
            x = r.random()
            author = r.choice(home[f["id"]]) if x < 0.3 or score == max(scores) else (
                1 if x < 0.38 else r.choice(heavy) if x < 0.45 else r.randint(2, u0 + 40))
            post(f["id"], author, title, score)
    for u in heavy:
        for fid in r.sample(old, r.randint(2, 4)):
            fname = next(f["name"] for f in d["forums"] if f["id"] == fid)
            title = unique(r, lambda: f"{r.choice(OPENERS)} {fname} {r.choice(THINGS)}", 1, taken)[0]
            taken.add(title)
            post(fid, u, title, r.randint(0, 120))
    return d


# ------------------------------------------------------------------------------------------ RecallBench v2
SCHEMA_V2 = "CREATE TABLE site_meta(version INTEGER);"


def extend_v2(seed: int, d: dict) -> dict:
    """v2 data on top of v1: a look-alike twin for each prolific poster (amber_park12 -> amber_park121 / amber_parks12)
    who posts 3-6 times in the same forums, plus more of your own posts in the busy forums."""
    r = Random(f"forum:{seed}:v2")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 2}]
    n_posts = {}
    for p in d["posts"]:
        n_posts[p["author_id"]] = n_posts.get(p["author_id"], 0) + 1
    heavy = sorted((u for u in n_posts if u != 1 and n_posts[u] >= 6), key=lambda u: (-n_posts[u], u))[:12]
    taken = {u["username"] for u in d["users"]}
    titles = {p["title"] for p in d["posts"]}
    t0 = datetime(2026, 11, 1)
    fname = {f["id"]: f["name"] for f in d["forums"]}

    def post(fid, author):
        title = unique(r, lambda: f"{r.choice(OPENERS)} {fname[fid]} {r.choice(THINGS)}", 1, titles)[0]
        titles.add(title)
        d["posts"].append({"id": len(d["posts"]) + 1, "forum_id": fid, "author_id": author, "title": title,
                           "body": f"{title}. Curious what everyone here thinks.", "score": r.randint(-10, 300),
                           "created": str(t0 + timedelta(minutes=r.randint(0, 40000)))})
    for u in heavy:
        base = next(x["username"] for x in d["users"] if x["id"] == u)
        stem, digits = base.rstrip("0123456789"), base[len(base.rstrip("0123456789")):]
        for twin in (f"{base}{r.randint(1, 9)}", f"{stem}s{digits}", f"{stem}_{digits}"):
            if twin not in taken:
                taken.add(twin)
                tid = len(d["users"]) + 1
                d["users"].append({"id": tid, "username": twin, "password": PASSWORD, "bio": ""})
                forums = sorted({p["forum_id"] for p in d["posts"] if p["author_id"] == u})
                for _ in range(r.randint(3, 6)):
                    post(r.choice(forums), tid)
                break
    busy = sorted(f for f in fname if sum(p["forum_id"] == f for p in d["posts"]) >= 40)
    for fid in busy:
        for _ in range(r.randint(2, 5)):
            post(fid, 1)
    return d
