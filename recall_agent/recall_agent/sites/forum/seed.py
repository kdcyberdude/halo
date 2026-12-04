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
