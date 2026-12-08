import re
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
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


# ------------------------------------------------------------------------------------- RecallBench v3 (hard pool)
# Moderation: you (user 1) moderate six forums, each with numbered rules, removal reasons, post flairs, user flairs, a
# report queue, a moderation log, bans, modmail and a wiki with revision history (policy pages: flair guide, strike
# policy, ban appeals, contributor requirements, best-of list). Posts gain flair/status/lock/pin columns, users a join
# date, comments a status. The site's clock is frozen at SITE_NOW (new rows are stamped with it).
SITE_NOW = "2026-11-30 12:00:00"
SCHEMA_V3 = """
ALTER TABLE users ADD COLUMN joined TEXT DEFAULT '';
ALTER TABLE posts ADD COLUMN flair_id INTEGER;
ALTER TABLE posts ADD COLUMN status TEXT DEFAULT 'live';
ALTER TABLE posts ADD COLUMN removal_reason_id INTEGER;
ALTER TABLE posts ADD COLUMN locked INTEGER DEFAULT 0;
ALTER TABLE posts ADD COLUMN pinned INTEGER DEFAULT 0;
ALTER TABLE comments ADD COLUMN status TEXT DEFAULT 'live';
CREATE TABLE moderators(forum_id INTEGER, user_id INTEGER, added TEXT, PRIMARY KEY(forum_id, user_id));
CREATE TABLE rules(id INTEGER PRIMARY KEY, forum_id INTEGER, num INTEGER, kind TEXT, n INTEGER, title TEXT, body TEXT);
CREATE TABLE removal_reasons(id INTEGER PRIMARY KEY, forum_id INTEGER, title TEXT, message TEXT);
CREATE TABLE flairs(id INTEGER PRIMARY KEY, forum_id INTEGER, name TEXT);
CREATE TABLE user_flairs(forum_id INTEGER, user_id INTEGER, text TEXT, PRIMARY KEY(forum_id, user_id));
CREATE TABLE reports(id INTEGER PRIMARY KEY, post_id INTEGER, reporter_id INTEGER, reason TEXT, created TEXT, resolved INTEGER DEFAULT 0);
CREATE TABLE modlog(id INTEGER PRIMARY KEY, forum_id INTEGER, mod_id INTEGER, action TEXT, post_id INTEGER, comment_id INTEGER,
                    target_id INTEGER, details TEXT, created TEXT);
CREATE TABLE bans(forum_id INTEGER, user_id INTEGER, days INTEGER, reason TEXT, note TEXT, created TEXT, PRIMARY KEY(forum_id, user_id));
CREATE TABLE wiki_contributors(forum_id INTEGER, user_id INTEGER, added TEXT, PRIMARY KEY(forum_id, user_id));
CREATE TABLE wiki_pages(id INTEGER PRIMARY KEY, forum_id INTEGER, slug TEXT, title TEXT, rev INTEGER, body TEXT);
CREATE TABLE wiki_revisions(id INTEGER PRIMARY KEY, page_id INTEGER, rev INTEGER, author_id INTEGER, body TEXT, comment TEXT, created TEXT);
CREATE TABLE modmail(id INTEGER PRIMARY KEY, forum_id INTEGER, user_id INTEGER, subject TEXT, created TEXT, archived INTEGER DEFAULT 0);
CREATE TABLE modmail_messages(id INTEGER PRIMARY KEY, conv_id INTEGER, author_id INTEGER, body TEXT, created TEXT);
"""
V3_TABLES = ("moderators", "rules", "removal_reasons", "flairs", "user_flairs", "reports", "modlog", "bans",
             "wiki_contributors", "wiki_pages", "wiki_revisions", "modmail", "modmail_messages")
V3_FLAIRS = ["Question", "Showcase", "Guide", "Discussion", "Solved", "Mod post"]
QUESTION_OPENERS = ("Help with", "Beginner question about", "Looking for advice on")
SHOWCASE_OPENERS = ("Show and tell:", "Finally finished my")
GUIDE_OPENERS = ("A short guide to",)
RULE_KINDS = ("offtopic", "sales", "title", "newlinks", "repost", "selfpromo")
RULE_TEXT = {
    "offtopic": ("Stay on topic", "Every post must be about {forum}. A post whose title is about another hobby (for example "
                 "{ex}) is removed, even if its text also mentions {forum}."),
    "sales": ("No buying or selling", "Posts that offer something for sale or trade are removed. Exception: members who "
              "have the \"Trusted trader\" user flair in f/{forum} may post sales."),
    "title": ("Descriptive titles", "Titles must have at least {n} words (anything separated by spaces counts as a word)."),
    "newlinks": ("No links from new accounts", "An account that is less than {n} days old on the day it posts may not put "
                 "a link (http://... or https://...) in the post."),
    "repost": ("No reposts", "A post with the same title (ignoring upper and lower case) as an earlier post in f/{forum} "
               "from the {n} days before it is a repost and is removed. The earlier post stays."),
    "selfpromo": ("Self-promotion only as Showcase", "A post that links to the author's own blog, shop or channel (a link "
                  "that contains their username) needs the Showcase flair; without it the post is removed."),
}
RULES_FOOTER = ("When a post breaks more than one rule, remove it under the lowest-numbered rule it breaks. Reports are "
                "suggestions from members: check the post against the rules yourself.")
SALE_RE = re.compile(r"\b(Selling my|WTS:|For trade:)")
LINK_RE = re.compile(r"https?://\S+")
DENY_APPEAL = "Your appeal was reviewed and the ban stays in place."
REGULAR_AGE = 60  # v3 flair guide: the "Regular" user flair needs an account this many days old


def regular_k(fid: int) -> int:
    """v3 flair guide: posts (not removed) a member needs in forum fid for the "Regular" user flair."""
    return 4 + fid % 3


DECLINE_WIKI = "Thanks for offering! You don't meet the wiki contributor requirements yet."
SPAM = "Spam"
STRIKE_REASON = "Repeated rule violations"


def ts(x: datetime) -> str:
    return x.strftime("%Y-%m-%d %H:%M:%S")


@lru_cache(maxsize=None)
def dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def rule_ctx(d: dict) -> dict:
    """What the rule checks need, computed once over the v3 rows."""
    by_forum, by_title = {}, {}
    for p in d["posts"]:
        by_forum.setdefault(p["forum_id"], []).append(p)
        by_title.setdefault((p["forum_id"], p["title"].casefold()), []).append(p)
    return {"fname": {f["id"]: f["name"] for f in d["forums"]}, "users": {u["id"]: u for u in d["users"]},
            "uflair": {(x["forum_id"], x["user_id"]): x["text"] for x in d["user_flairs"]},
            "flair": {x["id"]: x["name"] for x in d["flairs"]}, "by_forum": by_forum, "by_title": by_title}


def breaks(kind: str, n: int, p: dict, ctx: dict) -> bool:
    """Whether post p breaks a rule of this kind (n: its number parameter), as the rule's text states it."""
    forum, title = ctx["fname"][p["forum_id"]], p["title"]
    if kind == "offtopic":
        return any(re.search(rf"\b{t}\b", title, re.I) for t in TOPICS if t != forum)
    if kind == "sales":
        return bool(SALE_RE.search(p["body"] or "")) and ctx["uflair"].get((p["forum_id"], p["author_id"])) != "Trusted trader"
    if kind == "title":
        return len(title.split()) < n
    if kind == "newlinks":
        joined = ctx["users"][p["author_id"]].get("joined") or "2000-01-01 00:00:00"
        return bool(LINK_RE.search(p["body"] or "")) and (dt(p["created"]).date() - dt(joined).date()).days < n
    if kind == "repost":
        t = dt(p["created"])
        same = ctx["by_title"].get((p["forum_id"], title.casefold()), []) if "by_title" in ctx else ctx["by_forum"][p["forum_id"]]
        return any(q["id"] != p["id"] and q["title"].casefold() == title.casefold() and dt(q["created"]) < t
                   and t - dt(q["created"]) <= timedelta(days=n) for q in same)
    if kind == "selfpromo":
        name = ctx["users"][p["author_id"]]["username"].casefold()
        return any(name in m.group().casefold() for m in LINK_RE.finditer(p["body"] or "")) and \
            ctx["flair"].get(p["flair_id"]) != "Showcase"
    raise ValueError(kind)


def first_broken(p: dict, rules: list[dict], ctx: dict) -> dict | None:
    """The lowest-numbered rule of the post's forum that it breaks (None: it breaks none)."""
    return next((x for x in sorted(rules, key=lambda x: x["num"]) if breaks(x["kind"], x["n"], p, ctx)), None)


def guide_flair(p: dict, mods: set, comments: list[dict]) -> str:
    """The flair the forum's flair guide gives a post (comments: the post's comments)."""
    if p["author_id"] in mods:
        return "Mod post"
    t = p["title"].casefold()  # a person matches the guide's title openers regardless of case
    if t.startswith(tuple(o.casefold() for o in QUESTION_OPENERS)):
        solved = any(c["author_id"] == p["author_id"] and "solved" in c["body"].casefold() for c in comments)
        return "Solved" if solved else "Question"
    if t.startswith(tuple(o.casefold() for o in SHOWCASE_OPENERS)):
        return "Showcase"
    if t.startswith(tuple(o.casefold() for o in GUIDE_OPENERS)):
        return "Guide"
    return "Discussion"


_ADJ = ["Weekend", "Beginner", "Messy", "Cozy", "Lazy", "Sunday", "Midnight", "Holiday", "Quick", "Rainy"]
_NOUN = ["help", "question", "advice", "rant", "haul", "update", "fail", "win", "progress", "problem", "idea", "mistake",
         "plans", "photos", "setup", "struggles", "goals", "corner"]
TWO_WORDS = [f"{{f}} {n}" for n in _NOUN] + [f"{a} {{f}}" for a in _ADJ]
THREE_WORDS = [f"{a} {{f}} {n}" for a in _ADJ for n in _NOUN]
FOUR_WORDS = [f"My {a.lower()} {{f}} {n}" for a in _ADJ for n in _NOUN]
SOLVED_COMMENTS = ["Solved, thanks everyone!", "Update: solved it, the fix was in the comments.", "Solved - thank you all."]
NOT_SOLVED = ["Solved it for me too, thanks!", "Is this solved yet?", "Same problem here, not solved."]
WIKI_PAGES = [("faq", "Frequently asked questions"), ("gear", "Gear recommendations"), ("glossary", "Glossary"),
              ("events", "Meetups and events"), ("beginners", "Beginner's guide"), ("history", "Forum history")]
WIKI_LINES = ["Start small and keep notes on what works.", "Ask in the weekly questions thread before posting.",
              "Search the forum first: most questions have been answered.", "Be kind to beginners.",
              "Share photos of your progress, not just the result.", "Check the gear list before buying anything.",
              "Local meetups are announced in the events page.", "Old threads are archived after a month.",
              "Cheap tools are fine to start with.", "Write down your mistakes so others can learn.",
              "Seasonal tips are collected every spring.", "The glossary explains the common abbreviations."]
VANDAL_EDITS = ["lol this wiki is useless", "Buy cheap followers at https://followers.example/deal",
                "THIS PAGE IS WRONG ASK ME INSTEAD", "deleted because nobody reads it", "test test test"]
REPORT_REASONS = ["Spam", "Breaks the rules", "Off-topic", "Low effort", "This is a repost", "Selling stuff",
                  "Self-promotion", "I just don't like it"]


def extend_v3(seed: int, d: dict) -> dict:
    """v3 data on top of v2 (see SCHEMA_V3). Per moderated forum: rules over six rule kinds with designed posts that break
    each one and near misses that do not; a moderation history (removals by each moderator, some wrong, some reversed;
    repeat offenders inside and outside the strike window; bans, active and expired); an open report queue; modmail
    (ban appeals and other questions); wiki pages with revisions and vandalism; weekly threads and pinned posts."""
    r = Random(f"forum:{seed}:v3")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    d["site_meta"] = [{"version": 3}]
    for k in V3_TABLES:
        d[k] = []
    now = dt(SITE_NOW)
    fname = {f["id"]: f["name"] for f in d["forums"]}
    names = {u["username"] for u in d["users"]}
    for u in d["users"]:
        u["joined"] = ts(datetime(2022, 1, 1, 9) + timedelta(days=r.randint(0, 1380), minutes=r.randint(0, 600)))
    for p in d["posts"]:
        p.update(flair_id=None, status="live", removal_reason_id=None, locked=0, pinned=0)
    for c in d["comments"]:
        c["status"] = "live"

    def new_user(joined: datetime) -> int:
        name = unique(r, lambda: f"{r.choice(WORDS)}_{r.choice(LAST).lower()}{r.randint(1, 99)}", 1, names)[0]
        names.add(name)
        d["users"].append({"id": len(d["users"]) + 1, "username": name, "password": PASSWORD, "bio": "", "joined": ts(joined)})
        return len(d["users"])
    d["users"].append({"id": len(d["users"]) + 1, "username": "AutoModerator", "password": PASSWORD,
                       "bio": "I am a bot that helps the moderators.", "joined": "2020-01-01 00:00:00"})
    bot = len(d["users"])
    names.add("AutoModerator")
    n_posts = Counter(p["author_id"] for p in d["posts"])
    regular = [u["id"] for u in d["users"] if u["id"] not in (1, bot)]
    busy = sorted(f for f in fname if sum(p["forum_id"] == f for p in d["posts"]) >= 40)
    modded = sorted(busy + r.sample([f for f in fname if f not in busy], 2))
    titles = {(p["forum_id"], p["title"].casefold()) for p in d["posts"]}

    def log(fid, mod, action, when, post=None, comment=None, target=None, details=""):
        d["modlog"].append({"id": len(d["modlog"]) + 1, "forum_id": fid, "mod_id": mod, "action": action, "post_id": post,
                            "comment_id": comment, "target_id": target, "details": details, "created": ts(when)})

    def comment(pid, author, body, when, parent=None, status="live"):
        d["comments"].append({"id": len(d["comments"]) + 1, "post_id": pid, "parent_id": parent, "author_id": author,
                              "body": body, "created": ts(when), "status": status})
        return len(d["comments"])

    def add_post(fid, author, title, body, when, score=None, n_comments=None):
        d["posts"].append({"id": len(d["posts"]) + 1, "forum_id": fid, "author_id": author, "title": title, "body": body,
                           "score": r.randint(-4, 90) if score is None else score, "created": ts(when), "flair_id": None,
                           "status": "live", "removal_reason_id": None, "locked": 0, "pinned": 0})
        titles.add((fid, title.casefold()))
        pid = len(d["posts"])
        for k in range(r.randint(0, 3) if n_comments is None else n_comments):
            comment(pid, r.choice(regular), r.choice(COMMENTS), when + timedelta(minutes=17 + 41 * k))
        return d["posts"][-1]

    def fresh(fid, make):
        for _ in range(200):
            t = make()
            if (fid, t.casefold()) not in titles:
                return t
        raise RuntimeError("no fresh title")

    def on_title(fid):
        f = fname[fid]
        return fresh(fid, lambda: f"{r.choice(OPENERS)} {'' if r.random() < 0.4 else r.choice(_ADJ).lower() + ' '}{f} {r.choice(THINGS)}")

    def when(lo: datetime, hi: datetime) -> datetime:
        return lo + timedelta(minutes=r.randint(0, max(0, int((hi - lo).total_seconds() // 60))))

    day = lambda k, h=0: datetime(2026, 11, k, h)  # noqa: E731
    ctx_flair = {}  # (fid, user) -> user flair text
    vandals = {}  # fid -> the user who vandalised its wiki

    for fid in modded:
        f = fname[fid]
        pool = [u for u in regular if u not in {bot}]
        r.shuffle(pool)
        take = lambda k: [pool.pop() for _ in range(k)]  # noqa: E731
        mods = [1, bot] + take(3)
        ma, mb, mc = mods[2:]
        for m in mods:
            d["moderators"].append({"forum_id": fid, "user_id": m, "added": ts(datetime(2025, 1, 1) + timedelta(days=r.randint(0, 300)))})
        kinds = r.sample(RULE_KINDS, 5)
        rules = []
        for num, kind in enumerate(kinds, 1):
            n = {"title": r.choice([3, 4]), "newlinks": r.choice([7, 10, 14]), "repost": r.choice([7, 14])}.get(kind, 0)
            title, body = RULE_TEXT[kind]
            ex = " or ".join(r.sample([t for t in TOPICS if t != f], 2))
            rules.append({"id": len(d["rules"]) + 1, "forum_id": fid, "num": num, "kind": kind, "n": n, "title": title,
                          "body": body.format(forum=f, n=n, ex=ex)})
            d["rules"].append(rules[-1])
        reasons = [(f"Rule {x['num']}: {x['title']}", f"Your post was removed: it breaks rule {x['num']} ({x['title']}).")
                   for x in rules] + [(SPAM, "Removed as spam."), ("Other", "Removed by the moderators.")]
        r.shuffle(reasons)
        rid = {}
        for title, msg in reasons:
            d["removal_reasons"].append({"id": len(d["removal_reasons"]) + 1, "forum_id": fid, "title": title, "message": msg})
            rid[title] = len(d["removal_reasons"])
        rule_reason = {x["kind"]: rid[f"Rule {x['num']}: {x['title']}"] for x in rules}
        rule_label = {x["kind"]: f"Rule {x['num']}: {x['title']}" for x in rules}
        fl = V3_FLAIRS[:]
        r.shuffle(fl)
        flair_id = {}
        for name in fl:
            d["flairs"].append({"id": len(d["flairs"]) + 1, "forum_id": fid, "name": name})
            flair_id[name] = len(d["flairs"])

        # user flairs: traders (may sell), Regulars (some no longer active here), custom texts
        traders = take(2)
        posters = Counter(p["author_id"] for p in d["posts"] if p["forum_id"] == fid and p["author_id"] not in mods)
        active = [u for u, k in posters.most_common() if u in pool]
        for u in traders:
            ctx_flair[(fid, u)] = "Trusted trader"
        for u in active[:2] + r.sample(active[4:] or active, min(2, len(active[4:] or active))):
            ctx_flair.setdefault((fid, u), "Regular")
        for u, text in zip(r.sample(active[:6], min(2, len(active[:6]))), [f"{f.capitalize()} enthusiast", "Here since 2019"]):
            if (fid, u) not in ctx_flair:
                ctx_flair[(fid, u)] = text
        for (g, u), text in ctx_flair.items():
            if g == fid:
                d["user_flairs"].append({"forum_id": fid, "user_id": u, "text": text})

        # designed posts: one maker per rule kind for a breaking post and a near miss
        def link_other():
            return f"Photos and notes here: https://imgbox.example/{r.randint(10000, 99999)}"

        def link_own(u):
            name = d["users"][u - 1]["username"]
            return r.choice([f"Full write-up on my blog: https://{name}.blog.example/{f}-{r.randint(1, 99)}",
                             f"New video on my channel: https://tube.example/@{name}",
                             f"My shop is open again: https://shop.example/{name}"])

        def sale():
            return r.choice([f"Selling my spare {r.choice(THINGS)} - ${r.randint(15, 300)} shipped. DM me if interested.",
                             f"WTS: my old {f} {r.choice(THINGS)}, ${r.randint(15, 300)} or best offer.",
                             f"For trade: {r.choice(THINGS)} for anything {f}-related."])

        n_of = {x["kind"]: x["n"] for x in rules}

        def make(kind, author, at, bad=True, orig=None):
            """A post at `at` by `author` that breaks rule `kind` (bad) or nearly does; returns the post."""
            normal = lambda t: f"{t}. Curious what everyone here thinks."  # noqa: E731
            if kind == "offtopic":
                if bad:
                    other = r.choice([t for t in TOPICS if t != f])
                    t = fresh(fid, lambda: f"{r.choice(OPENERS)} {other} {r.choice(THINGS)}")
                    return add_post(fid, author, t, normal(t), at)
                other = r.choice([t for t in TOPICS if t != f])
                t = on_title(fid)
                return add_post(fid, author, t, f"{t}. I also do some {other}, but this one is purely about {f}.", at)
            if kind == "sales":
                t = on_title(fid)
                return add_post(fid, author if bad else r.choice(traders), t, sale(), at)
            if kind == "title":
                n = n_of["title"]
                pool_t = (TWO_WORDS if n == 3 or r.random() < 0.5 else THREE_WORDS) if bad else \
                    (THREE_WORDS if n == 3 else FOUR_WORDS)
                t = fresh(fid, lambda: r.choice(pool_t).format(f=f).capitalize())
                return add_post(fid, author, t, f"{t}. Curious what everyone here thinks about this.", at)
            if kind == "newlinks":
                n = n_of["newlinks"]
                age = r.randint(0, n - 3) if bad else r.randint(n + 2, n + 12)
                joined = datetime.combine(at.date() - timedelta(days=age), datetime.min.time()) + timedelta(hours=r.randint(0, 20))
                u = new_user(min(joined, at - timedelta(hours=2)))
                t = on_title(fid)
                return add_post(fid, u, t, f"{t}. {link_other()}", at)
            if kind == "repost":
                t = orig["title"] if r.random() < 0.5 else orig["title"].lower()
                return add_post(fid, author, t, f"{t}. Curious what everyone here thinks.", at)
            if kind == "selfpromo":
                t = on_title(fid)
                p = add_post(fid, author, t, f"{t}. {link_own(author)}", at)
                p["flair_id"] = None if bad and r.random() < 0.5 else flair_id["Discussion" if bad else "Showcase"]
                return p
            raise ValueError(kind)

        def repost_of(lo_days, hi_days, latest):
            """An original live post here and a time lo..hi days after it (before `latest`)."""
            for _ in range(200):
                q = r.choice([p for p in d["posts"] if p["forum_id"] == fid and p["status"] == "live" and p["author_id"] != bot
                              and not p["title"].startswith("Weekly")])
                at = dt(q["created"]) + timedelta(days=r.uniform(lo_days, hi_days))
                if at < latest and sum(x["title"].casefold() == q["title"].casefold() for x in d["posts"] if x["forum_id"] == fid) == 1:
                    return q, at
            raise RuntimeError("no repost original")

        def make_at(kind, author, at, bad=True):
            if kind == "repost":
                n = n_of["repost"]
                q, at = repost_of(0.5, n - 1.5, now - timedelta(hours=6)) if bad else repost_of(n + 1.5, n + 6, now - timedelta(hours=6))
                return make(kind, author, at, bad, q)
            return make(kind, author, at, bad)

        def remove(p, mod, at, kind=None, reason=None):
            label = reason or rule_label[kind]
            p.update(status="removed", removal_reason_id=rid[label])
            log(fid, mod, "remove post", at, post=p["id"], target=p["author_id"], details=label)

        def approve(p, mod, at):
            p.update(status="approved", removal_reason_id=None)
            log(fid, mod, "approve post", at, post=p["id"], target=p["author_id"])

        removers = [1, bot, ma, mb, mc]
        simple = [k for k in kinds if k in ("offtopic", "sales", "title", "selfpromo")]

        # repeat offenders and the strike window (the strike policy page gives its length)
        window = r.choice([14, 21])
        start = now - timedelta(days=window)
        o1, o2, o3, o4, o5, o6 = take(6)
        inside = lambda: when(start + timedelta(days=1), now - timedelta(days=1, hours=8))  # noqa: E731
        before = lambda: when(day(2), start - timedelta(days=1, hours=12))  # noqa: E731
        plan = {o1: (r.randint(5, 6), r.randint(0, 1)), o2: (r.randint(3, 4), 1), o3: (3, 0), o4: (2, 2), o5: (4, 0),
                o6: (r.randint(3, 4), 0)}
        last = {}
        for u, (k_in, k_out) in plan.items():
            times = sorted([inside() for _ in range(k_in)] + [before() for _ in range(k_out)])
            for i, at in enumerate(times):
                kind = r.choice([k for k in simple if k != "sales"])
                if u == o3 and i == len(times) - 1:  # o3's last removal was wrong and was reversed: 2 strikes left
                    p = make(kind, u, at - timedelta(hours=r.randint(1, 9)), bad=False)
                    remove(p, r.choice([ma, mb]), at, reason=rule_label[kind])
                    approve(p, mc, at + timedelta(hours=r.randint(2, 20)))
                else:
                    p = make(kind, u, at - timedelta(hours=r.randint(1, 9)))
                    remove(p, r.choice(removers), at, kind=kind)
                last[u] = at
        bans_now = []

        def ban(u, mod, at, days, reason, note=""):
            log(fid, mod, "ban user", at, target=u, details=f"{'permanent' if not days else f'{days} days'}: {reason}")
            d["bans"] = [b for b in d["bans"] if (b["forum_id"], b["user_id"]) != (fid, u)]
            d["bans"].append({"forum_id": fid, "user_id": u, "days": days, "reason": reason, "note": note, "created": ts(at)})

        ban(o5, ma, last[o5] + timedelta(hours=3), 30, STRIKE_REASON, "4 strikes")
        ban(o6, mb, day(2, 14), 3, rule_label[simple[0]])
        e1 = take(1)[0]
        ban(e1, mc, day(3, 10), 7, SPAM)

        # wrong removals by moderator ma (the audit target), reversed and other moderators' wrong removals
        audit_days = sorted(r.sample(range(4, 28), 6))
        near_kinds = [k for k in kinds if k != "newlinks"]
        for i, k_day in enumerate(audit_days):
            at = day(k_day, r.randint(8, 20))
            kind = r.choice(near_kinds)
            author = r.choice(pool)
            if i in (0, 2, 4):  # breaks nothing: wrongly removed by ma
                p = make_at(kind, author, at - timedelta(hours=r.randint(1, 6)), bad=False)
                remove(p, ma, max(at, dt(p["created"]) + timedelta(hours=1)), reason=rule_label[kind])
            elif i == 1:  # breaks a rule, but ma cited another one
                p = make_at(kind, author, at - timedelta(hours=r.randint(1, 6)))
                other = r.choice([k for k in kinds if k != kind])
                remove(p, ma, max(at, dt(p["created"]) + timedelta(hours=1)), reason=rule_label[other])
            elif i == 3:  # wrongly removed by ma, already reinstated by mb
                p = make_at(kind, author, at - timedelta(hours=r.randint(1, 6)), bad=False)
                t = max(at, dt(p["created"]) + timedelta(hours=1))
                remove(p, ma, t, reason=rule_label[kind])
                approve(p, mb, t + timedelta(hours=5))
            else:  # wrongly removed by mb
                p = make_at(kind, author, at - timedelta(hours=r.randint(1, 6)), bad=False)
                remove(p, mb, max(at, dt(p["created"]) + timedelta(hours=1)), reason=rule_label[kind])
        for _ in range(4):  # correct removals by ma
            kind = r.choice(simple)
            at = when(day(3), day(28))
            p = make(kind, r.choice(pool), at - timedelta(hours=2))
            remove(p, ma, at, kind=kind)

        # live posts that break a rule or nearly do: some reported (the queue), some not
        queue = []
        for i in range(15):  # 10 breaking (6 reported) and 5 near misses (3 reported), each rule kind 3 times
            p = make_at(kinds[i % 5], r.choice(pool), when(day(6), now - timedelta(hours=8)), bad=i < 10)
            if i < 6 or 10 <= i < 13:
                queue.append(p)
        if "repost" in kinds:  # more live reposts (and a near miss) for the repost clean-up
            for bad in (True, True, False):
                make_at("repost", r.choice(pool), now, bad=bad)
        for p in r.sample([p for p in d["posts"] if p["forum_id"] == fid and p["status"] == "live" and p["id"] not in
                           {q["id"] for q in queue} and p["author_id"] not in mods], 3):
            queue.append(p)
        for p in queue:
            for k in range(r.randint(1, 3)):
                d["reports"].append({"id": len(d["reports"]) + 1, "post_id": p["id"], "reporter_id": r.choice(regular),
                                     "reason": r.choice(REPORT_REASONS + [x["title"] for x in rules]),
                                     "created": ts(dt(p["created"]) + timedelta(hours=1 + k)), "resolved": 0})
        for x in d["modlog"]:
            if x["forum_id"] == fid and x["action"] == "remove post" and r.random() < 0.5:
                d["reports"].append({"id": len(d["reports"]) + 1, "post_id": x["post_id"], "reporter_id": r.choice(regular),
                                     "reason": r.choice(REPORT_REASONS), "created": x["created"], "resolved": 1})

        # bans that are in force now: appeals in modmail, and their comments here (and elsewhere)
        a1, a2, a3 = take(3)
        ban(a3, mb, day(4, 9), 3, SPAM)  # an earlier ban, expired: a3's current ban is a second one
        for u, reason in ((a1, rule_label[r.choice(kinds)]), (a2, SPAM), (a3, rule_label[r.choice(kinds)])):
            at = when(day(14), day(27))
            rude = ["This is wrong.", "Nobody asked.", "Check my profile for better ones.", "lol", "Worst advice in this forum."]
            here = [p for p in d["posts"] if p["forum_id"] == fid and p["status"] != "removed"]
            for p in r.sample([p for p in here if dt(p["created"]) < at - timedelta(hours=3)], r.randint(1, 3)):  # the week before
                comment(p["id"], u, r.choice(rude), when(max(dt(p["created"]), at - timedelta(days=6)), at - timedelta(hours=1)))
            old = [p for p in here if dt(p["created"]) < at - timedelta(days=9)]
            if old:  # and an older one
                p = r.choice(old)
                comment(p["id"], u, r.choice(rude), when(dt(p["created"]), at - timedelta(days=8)))
            ban(u, r.choice([ma, mb, mc]), at, r.choice([0, 30]), reason)
        for u in (o5, a1):  # their comments in another forum stay
            other = [p for p in d["posts"] if p["forum_id"] != fid]
            comment(r.choice(other)["id"], u, "Same question here.", day(20, 9))
        for u in (o6, e1, o5):  # expired bans: their comments here stay; o5 (in force) has one too
            p = r.choice([p for p in d["posts"] if p["forum_id"] == fid and p["status"] != "removed" and p["created"] < "2026-11-25"])
            comment(p["id"], u, r.choice(["Fair point.", "Thanks, that helped.", "I disagree."]),
                    when(dt(p["created"]), dt(p["created"]) + timedelta(days=2)))
        removed_c = next(c for c in reversed(d["comments"]) if c["author_id"] == a2)
        removed_c["status"] = "removed"
        log(fid, mc, "remove comment", dt(removed_c["created"]) + timedelta(hours=2), post=removed_c["post_id"],
            comment=removed_c["id"], target=a2)
        convs = [(a1, "Ban appeal", "I think my ban was a mistake. Could you lift it?"),
                 (a2, "Appeal", "Please unban me, I won't do it again."),
                 (a3, "Ban appeal - please read", "I was banned unfairly, please reconsider."),
                 (o5, "Why am I banned?", "I'd like to appeal this ban, I read the rules now.")]
        convs = r.sample(convs, r.randint(3, 4))
        convs += [(r.choice(pool), "Question about the rules", "Is it ok to post a link to a museum page?"),
                  (r.choice(pool), "Can I post my event?", "We're running a meetup next month. Can I announce it?")]
        r.shuffle(convs)
        for u, subject, body in convs + [(e1, "Ban appeal", "Please lift my ban.")]:
            at = when(day(20), day(29))
            d["modmail"].append({"id": len(d["modmail"]) + 1, "forum_id": fid, "user_id": u, "subject": subject,
                                 "created": ts(at), "archived": int(u == e1)})
            d["modmail_messages"].append({"id": len(d["modmail_messages"]) + 1, "conv_id": len(d["modmail"]), "author_id": u,
                                          "body": body, "created": ts(at)})
            if u == e1:
                d["modmail_messages"].append({"id": len(d["modmail_messages"]) + 1, "conv_id": len(d["modmail"]),
                                              "author_id": mc, "body": "Your ban has expired, you can post again.",
                                              "created": ts(at + timedelta(hours=3))})

        # weekly threads by AutoModerator (+ look-alikes by members), announcements and pins
        weekly = []
        for k in (1, 8, 15, 22, 29):
            weekly.append(add_post(fid, bot, f"Weekly Questions thread - November {k}", "Ask anything here. New thread every Sunday.",
                                   day(k, 8), score=r.randint(3, 30), n_comments=r.randint(2, 5)))
        for k in (4, 11, 18, 25):
            weekly.append(add_post(fid, bot, f"Weekly Marketplace - November {k}", "Buy, sell and trade in the comments only.",
                                   day(k, 8), score=r.randint(3, 30), n_comments=r.randint(1, 4)))
        for p in weekly:
            p["locked"] = int(p["created"] < "2026-11-20" and r.random() < 0.5)
        add_post(fid, r.choice(pool), "Weekly Questions thread - November 29", "Is this where we ask questions?", day(29, 15))
        add_post(fid, r.choice(pool), "Weekly Marketplace - November 28", "Selling nothing, just asking where to sell.", day(28, 16))
        rules_post = add_post(fid, ma, f"Announcement: rules update for f/{f}", "We have updated the rules. Please read them.",
                              day(2, 10), score=r.randint(20, 80))
        rules_post["pinned"] = 1
        r.choice([w for w in weekly if w["title"].startswith("Weekly Questions") and w["created"] < "2026-11-25"])["pinned"] = 2

        # wiki contributor requests thread (handled ones have a moderator reply)
        req = add_post(fid, bot, "Wiki contributor requests", "Want to help with the wiki? Ask here; the requirements are on "
                       "the contributing page of the wiki.", day(1, 9), score=12, n_comments=0)
        contributors = take(4)
        for u in contributors:
            d["wiki_contributors"].append({"forum_id": fid, "user_id": u, "added": ts(day(1, 12) + timedelta(days=r.randint(0, 10)))})
        for u, reply in ((contributors[0], "Added you, welcome aboard!"), (take(1)[0], DECLINE_WIKI)):
            at = when(day(2), day(8))
            c = comment(req["id"], u, "I'd like to help with the wiki, please add me.", at)
            comment(req["id"], r.choice([ma, mb]), reply, at + timedelta(hours=4), parent=c)
        req_age, req_posts = r.choice([30, 60]), r.choice([3, 5])
        positive = Counter(p["author_id"] for p in d["posts"] if p["score"] > 0)
        pool.sort(key=lambda u: positive[u])
        asks = [pool.pop(), pool.pop(), pool.pop(0)]  # old accounts: the two with most positive posts, the one with fewest
        for _ in range(2):  # old accounts with too few posts that have a positive score
            u = new_user(datetime(2023, 3, 1) + timedelta(days=r.randint(0, 600)))
            for k in range(r.randint(2, req_posts + 1)):
                add_post(fid, u, on_title(fid), "Curious what everyone here thinks.", when(day(2), day(20)),
                         score=r.randint(1, 40) if k < req_posts - 1 else r.randint(-8, 0), n_comments=r.randint(0, 2))
            asks.append(u)
        r.shuffle(pool)
        ask_at = [when(day(9), day(29)) for _ in asks]
        for u, at in zip(asks, ask_at):
            comment(req["id"], u, r.choice(["I'd like to help with the wiki, please add me.", "Could I get wiki access?",
                                            "Happy to help keep the wiki up to date, can I be added?"]), at)
        banned_ask = a1 if r.random() < 0.5 else a2  # banned here (asked after the ban)
        at = dt(next(b["created"] for b in d["bans"] if (b["forum_id"], b["user_id"]) == (fid, banned_ask))) + timedelta(hours=6)
        comment(req["id"], banned_ask, "Could I get wiki access?", min(at, now - timedelta(hours=2)))
        for young in (True, False):  # new accounts asking: one too young, one old enough
            at = when(day(16), day(29))
            joined = at - timedelta(days=r.randint(3, req_age - 3) if young else r.randint(req_age + 2, req_age + 9))
            u = new_user(joined)
            for k in range(req_posts + 1):
                add_post(fid, u, on_title(fid), "Curious what everyone here thinks.", joined + timedelta(hours=5 + 7 * k),
                         score=r.randint(5, 50), n_comments=0)
            comment(req["id"], u, "Could I get wiki access?", at)

        # the wiki: policy pages (moderators only) and content pages edited by contributors, two vandals and a twin
        def page(slug, title, revs):
            d["wiki_pages"].append({"id": len(d["wiki_pages"]) + 1, "forum_id": fid, "slug": slug, "title": title,
                                    "rev": len(revs), "body": revs[-1][1]})
            pid = len(d["wiki_pages"])
            for i, (author, body, note, at) in enumerate(revs, 1):
                d["wiki_revisions"].append({"id": len(d["wiki_revisions"]) + 1, "page_id": pid, "rev": i, "author_id": author,
                                            "body": body, "comment": note, "created": ts(at)})
            return pid
        guide = (f"# Flair guide for f/{f}\nEvery post gets exactly one flair, chosen by how its title starts (case does not matter):\n"
                 f"- Question: titles starting with \"Help with\", \"Beginner question about\" or \"Looking for advice on\"\n"
                 f"- Showcase: titles starting with \"Show and tell:\" or \"Finally finished my\"\n"
                 f"- Guide: titles starting with \"A short guide to\"\n- Discussion: every other post\nExceptions, which win "
                 f"over the list above:\n- Posts by a moderator of f/{f} get Mod post.\n- A Question whose author has written a "
                 f"comment on it containing the word \"solved\" gets Solved instead.\n"
                 f"# User flair \"Regular\"\nA member gets the \"Regular\" user flair when they have at least "
                 f"{regular_k(fid)} posts in f/{f} that are not removed, their account is at least {REGULAR_AGE} days old, "
                 f"and they have never been banned from f/{f} (earlier bans show in the moderation log). Moderators do not "
                 f"get it. Members who no longer qualify lose it. A member who has a different user flair keeps it.")
        strikes = (f"# Strike policy for f/{f}\nEvery post of a member that the moderators removed counts as one strike, "
                   f"unless the post was reinstated (approved) later. Only strikes from the last {window} days count.\n"
                   f"- 3 or 4 strikes: ban for 7 days\n- 5 or more strikes: ban for 30 days\nMembers who are banned right "
                   f"now are left alone. Use the ban reason \"{STRIKE_REASON}\" and the note \"<number> strikes\", for "
                   f"example \"3 strikes\". A member who was banned from f/{f} before (earlier bans show in the moderation "
                   f"log) gets the next longer length instead: 30 days instead of 7, permanent instead of 30.")
        appeals = (f"# Ban appeals\nBan appeals arrive in modmail. Lift the ban only when it is the member's first ban in "
                   f"f/{f} and the ban reason is not \"{SPAM}\", then archive the conversation. Otherwise reply with "
                   f"exactly:\n\"{DENY_APPEAL}\"\nand archive the conversation. Earlier bans show in the moderation log. "
                   f"Conversations that are not ban appeals stay in the inbox.")
        contributing = (f"# Contributing to the wiki\nModerators and approved wiki contributors can edit this wiki. To "
                        f"become a contributor, ask in the [contributor requests thread](/posts/{req['id']}). A request is "
                        f"approved when the account was at least {req_age} days old on the day of the request, has at "
                        f"least {req_posts} posts on the site with a score above zero (removed posts count too), and is not banned "
                        f"from f/{f}. "
                        f"Approved: add them as a wiki contributor. Not approved: reply to their request with:\n"
                        f"\"{DECLINE_WIKI}\"")
        for slug, title, body in (("flair-guide", "Flair guide", guide), ("strikes", "Strike policy", strikes),
                                  ("appeals", "Ban appeals", appeals), ("contributing", "Contributing", contributing)):
            page(slug, title, [(ma, body.replace("Only strikes", "Strikes").replace(f" from the last {window} days count", " count"), "first draft", day(1, 10)),
                               (mb, body, "policy update", day(1, 16))] if slug == "strikes" else
                 [(r.choice([ma, mb, mc]), body, "policy", day(1, 10 + len(d["wiki_pages"]) % 5))])
        top = sorted((p for p in d["posts"] if p["forum_id"] == fid and p["status"] != "removed" and not p["pinned"]),
                     key=lambda p: (-p["score"], p["id"]))
        rules_post["score"] = top[0]["score"] + r.randint(3, 30)  # an announcement and removed posts among the top scores
        gone = r.sample([p for p in d["posts"] if p["forum_id"] == fid and p["status"] == "removed"], 2)
        for p, k in zip(gone, (r.randint(0, 2), r.randint(3, 6))):
            p["score"] = top[k]["score"] + 1
        listed = [top[1]] + [p for p in d["posts"] if p["forum_id"] == fid and p["status"] == "removed"][:1]
        uname = {u["id"]: u["username"] for u in d["users"]}
        best = (f"# Best of f/{f}\nEvery month the moderators list the top posts of the month by score, highest first. "
                f"Removed posts and announcements (pinned posts) are not listed.\n## November 2026\n" +
                "\n".join(f"- [{p['title']}](/posts/{p['id']}) by u/{uname[p['author_id']]}" for p in listed))
        page("best-of", "Best of", [(mc, best.split("\n## ")[0] + "\n## November 2026", "new month", day(1, 9)),
                                    (mc, best, "early picks", day(18, 21))])
        v, v2u = contributors[1], contributors[2]
        twin = next((u["id"] for u in d["users"] if u["id"] != v and u["id"] not in mods and _near1(u["username"], uname[v])), None)
        if twin and twin not in contributors:
            d["wiki_contributors"].append({"forum_id": fid, "user_id": twin, "added": ts(day(3, 12))})
        index_lines = [f"- [{t}](/f/{f}/wiki/{s})" for s, t in WIKI_PAGES]
        page("index", "Wiki index", [(ma, f"# f/{f} wiki\n" + "\n".join(index_lines) + f"\n- [Flair guide](/f/{f}/wiki/flair-guide)"
                                      f"\n- [Strike policy](/f/{f}/wiki/strikes)\n- [Ban appeals](/f/{f}/wiki/appeals)\n"
                                      f"- [Best of](/f/{f}/wiki/best-of)\n- [Contributing](/f/{f}/wiki/contributing)", "index", day(1, 9))])
        shapes = ["v", "vv", "vx", "vxv", "x", "w"]
        r.shuffle(shapes)
        editors = [ma, mb, mc] + [c for c in contributors if c not in (v, v2u)] + ([twin] if twin else [])
        for (slug, title), shape in zip(WIKI_PAGES, shapes):
            lines = r.sample(WIKI_LINES, 4)
            revs, at = [], day(2, 9) + timedelta(hours=r.randint(0, 40))
            for k in range(r.randint(2, 3)):
                lines = lines[:] + [r.choice(WIKI_LINES)] if k else lines
                body = f"# {title}\n" + "\n".join(f"- {x}" for x in lines)
                revs.append((r.choice(editors), body, r.choice(["typo", "more tips", "update", "cleanup"]), at))
                at += timedelta(days=r.randint(1, 4), hours=r.randint(0, 9))
            good = revs[-1][1]
            for ch in shape:
                if ch == "v":
                    junk = r.choice(VANDAL_EDITS)
                    body = junk if r.random() < 0.4 else revs[-1][1] + f"\n{junk}"
                    revs.append((v, body, r.choice(["fix", "update", ""]), at))
                elif ch == "x":
                    revs.append((twin or r.choice(editors) if shape == "x" else r.choice(editors), good + f"\n- {r.choice(WIKI_LINES)}",
                                 "restore and extend", at))
                    good = revs[-1][1]
                else:
                    revs.append((v2u, r.choice(VANDAL_EDITS), "", at))
                at += timedelta(days=r.randint(1, 3), hours=r.randint(0, 9))
            page(slug, title, revs)
        vandals[fid] = v

    # each forum's vandal also vandalised the next moderated forum's wiki (a page whose current version is theirs)
    for i, fid in enumerate(modded):
        v, g = vandals[fid], modded[(i + 1) % len(modded)]
        pg = next(p for p in d["wiki_pages"] if p["forum_id"] == g and p["slug"] == "history")
        revs = [x for x in d["wiki_revisions"] if x["page_id"] == pg["id"]]
        at = max(dt(x["created"]) for x in revs) + timedelta(days=1)
        d["wiki_revisions"].append({"id": len(d["wiki_revisions"]) + 1, "page_id": pg["id"], "rev": len(revs) + 1,
                                    "author_id": v, "body": VANDAL_EDITS[0], "comment": "", "created": ts(min(at, now - timedelta(hours=3)))})
        pg.update(rev=len(revs) + 1, body=VANDAL_EDITS[0])
        if (g, v) not in {(x["forum_id"], x["user_id"]) for x in d["wiki_contributors"]}:
            d["wiki_contributors"].append({"forum_id": g, "user_id": v, "added": ts(day(2, 8))})

    # post flairs by the guide (older posts mostly flaired, recent ones mostly not), Solved comments, AutoMod flairs
    mods_of = {}
    for m in d["moderators"]:
        mods_of.setdefault(m["forum_id"], set()).add(m["user_id"])
    fl_id = {(x["forum_id"], x["name"]): x["id"] for x in d["flairs"]}
    for p in d["posts"]:
        if p["forum_id"] in modded and p["title"].startswith(QUESTION_OPENERS) and r.random() < 0.45:
            u = p["author_id"] if r.random() < 0.7 else r.choice(regular)
            comment(p["id"], u, r.choice(SOLVED_COMMENTS if u == p["author_id"] else NOT_SOLVED),
                    dt(p["created"]) + timedelta(hours=r.randint(2, 30)))
    by_post = {}
    for c in d["comments"]:
        by_post.setdefault(c["post_id"], []).append(c)
    for p in d["posts"]:
        fid = p["forum_id"]
        if fid not in modded or (p["flair_id"] is not None and p["author_id"] != bot):
            continue
        if p["flair_id"] is None and "imgbox" not in p["body"] and LINK_RE.search(p["body"] or "") and \
                d["users"][p["author_id"] - 1]["username"].casefold() in p["body"].casefold():
            continue  # self-promotion: its flair was set when the post was made
        g = guide_flair(p, mods_of[fid], by_post.get(p["id"], []))
        recent = p["created"] >= "2026-11-17"
        x = r.random()
        if p["author_id"] == bot:
            p["flair_id"] = fl_id[(fid, "Mod post")]
        elif x < (0.3 if recent else 0.85):
            p["flair_id"] = fl_id[(fid, g if r.random() < 0.9 else r.choice([n for n in V3_FLAIRS if n != g]))]
    return _scale_v3(seed, d)


def _near1(a: str, b: str) -> bool:
    """One edit apart (insert, delete, substitute), case-insensitive, and not equal."""
    a, b = a.casefold(), b.casefold()
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = next((k for k in range(len(a)) if a[k] != b[k]), len(a))
    return a[i + (len(a) == len(b)):] == b[i + 1:]


# ------------------------------------------------------------------------- v3 scale-up (Dec 6: H2, about 3x items)
# Appended after the v3 rows above with its own random stream, so every earlier v3 row keeps its id and values (one
# exception: the pinned rules announcement's score is raised to stay the forum's top score). New members are created for
# every designed role; "casual" members write the filler posts and never reach a forum's "Regular" post count.
MONTH = {8: "August", 9: "September", 10: "October", 11: "November"}
BODIES = ["Curious what everyone here thinks.", "Any tips welcome.", "Would love to hear how others do it.",
          "Posting this in case it helps someone.", "Long-time lurker, first post."]
APPEAL_MAIL = [("Ban appeal", "I think my ban was a mistake. Could you lift it?"),
               ("Appeal", "Please unban me, I won't do it again."),
               ("Ban appeal - please read", "I was banned unfairly, please reconsider."),
               ("Why am I banned?", "I'd like to know what I did wrong. I read the rules now."),
               ("Unban request", "Could you unban me? I misunderstood the rules."),
               ("Please lift my ban", "I promise to follow the rules from now on."),
               ("Appeal of my ban", "I would like to appeal. The post was a misunderstanding.")]
OTHER_MAIL = [("Question about flair", "How do I get a user flair next to my name?"),
              ("Meetup announcement", "Can I post about our local meetup next month?"),
              ("Typo on the rules page", "One of the rules has a small typo, just so you know."),
              ("Wiki suggestion", "The gear page could use a section on second-hand tools.")]
SHORT_TITLES = TWO_WORDS + [f"{a} {n}" for a in _ADJ for n in _NOUN] + [f"{{f}} {n}?" for n in _NOUN]
RUDE = ["This is wrong.", "Nobody asked.", "Check my profile for better ones.", "lol", "Worst advice in this forum.",
        "Did you even read the post?", "Terrible take.", "Whatever."]
REQUEST_TEXTS = ["I'd like to help with the wiki, please add me.", "Could I get wiki access?",
                 "Happy to help keep the wiki up to date, can I be added?", "I'd love to write a page for the wiki."]


def _scale_v3(seed: int, d: dict) -> dict:
    """Scale the v3 moderation desk up about 3x per moderated forum (new rows only, ids after every earlier row):
    weekly threads back to August (more to lock), "Regular" candidates and look-alikes, wiki contributor requests,
    wrong and right removals by each moderator, strike offenders and their traps, ban appeals, banned members' comments,
    reported posts, unreported rule breakers and near misses, reposts, unflaired recent posts, best-of contenders."""
    r = Random(f"forum:{seed}:v3scale")
    now = dt(SITE_NOW)
    fname = {f["id"]: f["name"] for f in d["forums"]}
    names = {u["username"] for u in d["users"]}
    bot = next(u["id"] for u in d["users"] if u["username"] == "AutoModerator")
    modded = sorted(m["forum_id"] for m in d["moderators"] if m["user_id"] == 1)
    mods = {f: [m["user_id"] for m in d["moderators"] if m["forum_id"] == f] for f in modded}  # [you, bot, ma, mb, mc]
    others = [f for f in fname if f not in modded]
    ctx = rule_ctx(d)
    rules = {f: sorted((x for x in d["rules"] if x["forum_id"] == f), key=lambda x: x["num"]) for f in modded}
    rid = {(x["forum_id"], x["title"]): x["id"] for x in d["removal_reasons"]}
    fl_id = {(x["forum_id"], x["name"]): x["id"] for x in d["flairs"]}
    titles = {(p["forum_id"], p["title"].casefold()) for p in d["posts"]}
    n_posts = Counter((p["forum_id"], p["author_id"]) for p in d["posts"])
    n_removed = Counter((p["forum_id"], p["author_id"]) for p in d["posts"] if p["status"] == "removed")
    by_post = {}
    for c in d["comments"]:
        by_post.setdefault(c["post_id"], []).append(c)
    avoid = {f: {b["user_id"] for b in d["bans"] if b["forum_id"] == f} |
             {e["target_id"] for e in d["modlog"] if e["forum_id"] == f and e["action"] == "ban user"} for f in fname}
    all_mods = {m["user_id"] for m in d["moderators"]}
    talkers = [u["id"] for u in d["users"] if u["id"] not in all_mods and u["id"] != 1]  # commenters
    reserved: set = set()  # designed members: never filler authors or random commenters
    casual = {f: [] for f in fname}
    used_orig: set = set()
    day = lambda k, h=0, m=11: datetime(2026, m, k, h)  # noqa: E731

    def when(lo: datetime, hi: datetime) -> datetime:
        return lo + timedelta(minutes=r.randint(0, max(0, int((hi - lo).total_seconds() // 60))))

    def new_user(joined: datetime, role: bool = True) -> int:
        name = unique(r, lambda: f"{r.choice(WORDS)}_{r.choice(LAST).lower()}{r.randint(1, 99)}", 1, names)[0]
        names.add(name)
        u = {"id": len(d["users"]) + 1, "username": name, "password": PASSWORD, "bio": "", "joined": ts(joined)}
        d["users"].append(u)
        ctx["users"][u["id"]] = u
        (reserved.add(u["id"]) if role else talkers.append(u["id"]))
        return u["id"]

    def filler(fid: int, clean_record: bool = False) -> int:
        """A casual member of the forum who stays below its "Regular" post count (k - 1 posts at most)."""
        k = regular_k(fid) if fid in modded else 9
        ok = [u for u in casual[fid] if n_posts[(fid, u)] <= k - 3 and not (clean_record and n_removed[(fid, u)])]
        if ok and r.random() < 0.7:
            return r.choice(ok)
        u = new_user(datetime(2022, 6, 1) + timedelta(days=r.randint(0, 1200), hours=r.randint(0, 20)), role=False)
        casual[fid].append(u)
        return u

    def talker(fid: int) -> int:
        while True:
            u = r.choice(talkers)
            if u not in avoid[fid] and u not in reserved:
                return u

    def log(fid, mod, action, at, post=None, comment=None, target=None, details=""):
        d["modlog"].append({"id": len(d["modlog"]) + 1, "forum_id": fid, "mod_id": mod, "action": action, "post_id": post,
                            "comment_id": comment, "target_id": target, "details": details, "created": ts(at)})

    def comment(pid, author, body, at, parent=None, status="live"):
        c = {"id": len(d["comments"]) + 1, "post_id": pid, "parent_id": parent, "author_id": author, "body": body,
             "created": ts(at), "status": status}
        d["comments"].append(c)
        by_post.setdefault(pid, []).append(c)
        return c

    def set_flair(p):
        fid = p["forum_id"]
        if fid not in modded or r.random() >= 0.92:
            return
        g = guide_flair(p, set(mods[fid]), by_post.get(p["id"], []))
        p["flair_id"] = fl_id[(fid, g if r.random() < 0.9 else r.choice([n for n in V3_FLAIRS if n != g]))]

    def add_post(fid, author, title, body, at, score=None, n_comments=None, flair=True):
        p = {"id": len(d["posts"]) + 1, "forum_id": fid, "author_id": author, "title": title, "body": body,
             "score": r.randint(-4, 90) if score is None else score, "created": ts(at), "flair_id": None,
             "status": "live", "removal_reason_id": None, "locked": 0, "pinned": 0}
        d["posts"].append(p)
        ctx["by_forum"].setdefault(fid, []).append(p)
        ctx["by_title"].setdefault((fid, title.casefold()), []).append(p)
        titles.add((fid, title.casefold()))
        n_posts[(fid, author)] += 1
        for i in range(r.randint(0, 2) if n_comments is None else n_comments):
            t = at + timedelta(minutes=17 + r.randint(0, 900) + 41 * i)
            if t < now - timedelta(minutes=10):
                comment(p["id"], talker(fid), r.choice(COMMENTS), t)
        if flair:
            set_flair(p)
        return p

    def fresh(fid, make):
        for _ in range(400):
            t = make()
            if (fid, t.casefold()) not in titles:
                return t
        raise RuntimeError("no fresh title")

    def clean_title(fid, opener=None):
        f = fname[fid]
        return fresh(fid, lambda: next(t for t in iter(lambda: f"{opener or r.choice(OPENERS)} "
                                                                f"{'' if r.random() < 0.4 else r.choice(_ADJ).lower() + ' '}{f} {r.choice(THINGS)}", None)
                                       if len(t.split()) >= 4))

    def label(fid, kind):
        x = next(x for x in rules[fid] if x["kind"] == kind)
        return f"Rule {x['num']}: {x['title']}"

    def repost_of(fid, n, bad, lo, hi):
        cands = [p for p in ctx["by_forum"][fid] if p["status"] == "live" and not p["pinned"] and p["author_id"] != bot
                 and not p["title"].startswith("Weekly") and p["id"] not in used_orig
                 and len(ctx["by_title"][(fid, p["title"].casefold())]) == 1]
        r.shuffle(cands)
        for q in cands[:120]:
            at = dt(q["created"]) + timedelta(days=r.uniform(0.5, n - 1.5) if bad else r.uniform(n + 1.5, n + 6))
            if lo <= at <= hi and first_broken(q, rules[fid], ctx) is None:
                return q, at
        return None

    def make(fid, kind, at, bad, author=None, lo=None, hi=None, **kw):
        """A post that breaks rule `kind` (bad) or is a near miss / an ordinary post (kind "clean") that breaks nothing."""
        f = fname[fid]
        n = {x["kind"]: x["n"] for x in rules.get(fid, [])}
        a = author or filler(fid)
        for _ in range(60):
            fl, at2, q = None, at, None
            if kind == "offtopic":
                other = r.choice([t for t in TOPICS if t != f])
                if bad:
                    t = fresh(fid, lambda: f"{r.choice(OPENERS)} {other} {r.choice(THINGS)}")
                    body = f"{t}. Curious what everyone here thinks."
                else:
                    t = clean_title(fid)
                    body = f"{t}. I also do some {other}, but this one is purely about {f}."
            elif kind == "sales":
                t = clean_title(fid)
                body = r.choice([f"Selling my spare {r.choice(THINGS)} - ${r.randint(15, 300)} shipped. DM me if interested.",
                                 f"WTS: my old {f} {r.choice(THINGS)}, ${r.randint(15, 300)} or best offer.",
                                 f"For trade: {r.choice(THINGS)} for anything {f}-related."])
                if not bad:
                    a = r.choice([u for (g, u), x in ctx["uflair"].items() if g == fid and x == "Trusted trader"])
            elif kind == "title":
                pool_t = (SHORT_TITLES if n["title"] == 3 or r.random() < 0.5 else THREE_WORDS) if bad else \
                    (THREE_WORDS if n["title"] == 3 else FOUR_WORDS)
                t = fresh(fid, lambda: r.choice(pool_t).format(f=f).capitalize())
                body = f"{t}. Curious what everyone here thinks about this."
            elif kind == "newlinks":
                age = r.randint(0, n["newlinks"] - 3) if bad else r.randint(n["newlinks"] + 2, n["newlinks"] + 12)
                joined = datetime.combine(at.date() - timedelta(days=age), datetime.min.time()) + timedelta(hours=r.randint(0, 20))
                a = new_user(min(joined, at - timedelta(hours=2)))
                t = clean_title(fid)
                body = f"{t}. Photos and notes here: https://imgbox.example/{r.randint(10000, 99999)}"
            elif kind == "repost":
                got = repost_of(fid, n["repost"], bad, lo or day(2), hi or now - timedelta(hours=6))
                if not got:
                    continue
                q, at2 = got
                t = q["title"] if r.random() < 0.5 else q["title"].lower()
                body = f"{t}. Curious what everyone here thinks."
            elif kind == "selfpromo":
                t = clean_title(fid)
                name = ctx["users"][a]["username"]
                body = f"{t}. " + r.choice([f"Full write-up on my blog: https://{name}.blog.example/{f}-{r.randint(1, 99)}",
                                            f"New video on my channel: https://tube.example/@{name}",
                                            f"My shop is open again: https://shop.example/{name}"])
                fl = (None if r.random() < 0.5 else "Discussion") if bad else "Showcase"
            else:  # clean
                t = clean_title(fid, kw.get("opener"))
                t = t.lower() if kw.get("lower") else t
                body = f"{t}. {r.choice(BODIES)}"
            tmp = {"id": -1, "forum_id": fid, "author_id": a, "title": t, "body": body, "created": ts(at2), "score": 1,
                   "flair_id": fl_id[(fid, fl)] if fl else None, "status": "live"}
            fb = first_broken(tmp, rules.get(fid, []), ctx)
            if (bad and breaks(kind, n.get(kind, 0), tmp, ctx)) or (not bad and fb is None):
                p = add_post(fid, a, t, body, at2, score=kw.get("score"), n_comments=kw.get("n_comments"),
                             flair=kw.get("flair", True) and kind != "selfpromo")
                if fl:
                    p["flair_id"] = fl_id[(fid, fl)]
                if q:
                    used_orig.add(q["id"])
                return p
        raise RuntimeError(f"no {kind} post in f/{f}")

    def remove(fid, p, mod, at, why=None):
        why = why or "Rule {num}: {title}".format(**first_broken(p, rules[fid], ctx))
        p.update(status="removed", removal_reason_id=rid[(fid, why)])
        n_removed[(fid, p["author_id"])] += 1
        log(fid, mod, "remove post", at, post=p["id"], target=p["author_id"], details=why)
        if r.random() < 0.5:
            d["reports"].append({"id": len(d["reports"]) + 1, "post_id": p["id"], "reporter_id": talker(fid),
                                 "reason": r.choice(REPORT_REASONS), "created": ts(at - timedelta(minutes=30)), "resolved": 1})

    def approve(fid, p, mod, at):
        p.update(status="approved", removal_reason_id=None)
        log(fid, mod, "approve post", at, post=p["id"], target=p["author_id"])

    def ban(fid, u, mod, at, days, reason, note=""):
        log(fid, mod, "ban user", at, target=u, details=f"{'permanent' if not days else f'{days} days'}: {reason}")
        d["bans"] = [b for b in d["bans"] if (b["forum_id"], b["user_id"]) != (fid, u)]
        d["bans"].append({"forum_id": fid, "user_id": u, "days": days, "reason": reason, "note": note, "created": ts(at)})
        avoid[fid].add(u)

    def lift(fid, u, mod, at):
        log(fid, mod, "lift ban", at, target=u)
        d["bans"] = [b for b in d["bans"] if (b["forum_id"], b["user_id"]) != (fid, u)]

    def uflair(fid, u, text):
        d["user_flairs"].append({"forum_id": fid, "user_id": u, "text": text})
        ctx["uflair"][(fid, u)] = text

    def old_member() -> int:
        return new_user(datetime(2022, 3, 1) + timedelta(days=r.randint(0, 1100), hours=r.randint(0, 20)))

    def open_post(fid, before):
        """A live, unlocked post of the forum created at least 2 hours before `before` (to comment on)."""
        ps = [p for p in ctx["by_forum"][fid] if p["status"] != "removed" and not p["locked"]
              and dt(p["created"]) < before - timedelta(hours=2)]
        return r.choice(ps)

    for fid in modded:
        f = fname[fid]
        you, _, ma, mb, mc = mods[fid]
        kinds = [x["kind"] for x in rules[fid]]
        simple = [k for k in kinds if k in ("offtopic", "sales", "title", "selfpromo")]
        near_kinds = [k for k in kinds if k not in ("newlinks", "sales")]
        k_reg = regular_k(fid)
        wiki = {pg["slug"]: pg for pg in d["wiki_pages"] if pg["forum_id"] == fid}

        # 1. weekly threads back to August (AutoModerator, some locked) and two more member look-alikes
        weekly = [("Weekly Questions thread", "Ask anything here. New thread every Sunday.", m, k)
                  for m, k in ((8, 2), (8, 9), (8, 16), (8, 23), (8, 30), (9, 6), (9, 13), (9, 20), (9, 27), (10, 4),
                               (10, 11), (10, 18), (10, 25))] + \
                 [("Weekly Marketplace", "Buy, sell and trade in the comments only.", m, k)
                  for m, k in ((8, 5), (8, 12), (8, 19), (8, 26), (9, 2), (9, 9), (9, 16), (9, 23), (9, 30), (10, 7),
                               (10, 14), (10, 21), (10, 28))]
        for head, body, m, k in weekly:
            p = add_post(fid, bot, f"{head} - {MONTH[m]} {k}", body, datetime(2026, m, k, 8), score=r.randint(3, 30),
                         n_comments=r.randint(0, 2), flair=False)
            p["flair_id"], p["locked"] = fl_id[(fid, "Mod post")], int(r.random() < 0.35)
        add_post(fid, filler(fid), "Weekly Questions thread - October 16", "Is this the weekly thread? Couldn't find it.",
                 datetime(2026, 10, 16, 19), n_comments=1)
        add_post(fid, filler(fid), "Weekly Marketplace - September 26", "Where do we post things for sale now?",
                 datetime(2026, 9, 26, 13), n_comments=1)

        # 2. "Regular" candidates: qualifying members, already-Regular, removed posts, young accounts, earlier bans,
        #    custom flairs, one post short
        def member(age, n_live, n_rm=0, text=None, history=None):
            u = new_user(now - timedelta(days=age, hours=r.randint(0, 20)))
            lo = max(dt(ctx["users"][u]["joined"]) + timedelta(days=1), datetime(2026, 9, 1))
            for _ in range(n_live):
                make(fid, "clean", when(lo, now - timedelta(hours=5)), False, author=u)
            for _ in range(n_rm):
                p = make(fid, r.choice(simple), when(max(lo, day(2)), now - timedelta(days=1)), True, author=u)
                remove(fid, p, r.choice([ma, mb, mc]), dt(p["created"]) + timedelta(hours=r.randint(1, 9)))
            if history:
                at = when(max(lo, datetime(2026, 9, 2)), datetime(2026, 10, 20))
                ban(fid, u, mb, at, 3 if history == "expired" else 7, label(fid, r.choice(kinds)))
                if history == "lifted":
                    lift(fid, u, mc, at + timedelta(days=1, hours=r.randint(0, 8)))
            if text:
                uflair(fid, u, text)
            return u
        old = lambda: r.randint(90, 1300)  # noqa: E731
        for _ in range(10):
            member(old(), r.randint(k_reg, k_reg + 3))
        for _ in range(2):
            member(old(), k_reg + 1, text="Regular")
        for i in range(3):
            n_rm = r.randint(1, 2)
            member(old(), k_reg - n_rm, n_rm, text="Regular" if i == 0 else None)
        for i in range(3):
            member(r.randint(15, 50), k_reg + 1, text="Regular" if i == 0 else None)
        member(old(), k_reg + 1, history="expired")
        member(old(), k_reg + 1, history="lifted", text="Regular")
        member(old(), k_reg + 2, text="Here since 2020")
        member(old(), k_reg + 1, text=f"{f.capitalize()} nerd")
        for _ in range(2):
            member(old(), k_reg - 1, text="Regular")

        # 3. wiki contributor requests (14 open, 2 handled), checked against the contributing page
        req = next(p for p in ctx["by_forum"][fid] if p["title"] == "Wiki contributor requests")
        body = wiki["contributing"]["body"]
        req_age, req_pos = int(body.split("at least ")[1].split(" days")[0]), int(body.split("has at least ")[1].split(" posts")[0])

        def requester(role):
            at = when(day(9), day(29, 18))
            if role == "young":
                joined = at - timedelta(days=r.randint(req_age - 12, req_age - 2), hours=r.randint(0, 12))
            else:
                joined = at - timedelta(days=r.randint(req_age + 20, req_age + 600))
            u = new_user(joined)
            n_pos = {"few": req_pos - 1, "eligible": req_pos + r.randint(0, 3)}.get(role, req_pos + 1)
            n_rm = 1 if role == "removed" else 0
            n_neg = r.randint(2, 4) if role == "few" else r.randint(0, 2)
            lo = joined + timedelta(days=1)
            for i in range(n_pos + n_neg - n_rm):
                g = fid if i < 1 else r.choice(others)
                make(g, "clean", when(lo, at - timedelta(hours=3)), False, author=u,
                     score=r.randint(1, 60) if i < n_pos - n_rm else r.randint(-8, 0))
            if n_rm:
                p = make(fid, r.choice(simple), when(lo, at - timedelta(days=1)), True, author=u, score=r.randint(2, 40))
                remove(fid, p, r.choice([ma, mb, mc]), dt(p["created"]) + timedelta(hours=r.randint(1, 9)))
            if role == "expired":
                ban(fid, u, mc, when(max(lo, datetime(2026, 9, 2)), at - timedelta(days=10)), 3, label(fid, r.choice(kinds)))
            if role == "banned":
                ban(fid, u, r.choice([ma, mb]), at - timedelta(days=r.randint(1, 4), hours=r.randint(1, 9)), r.choice([0, 30]),
                    label(fid, r.choice(kinds)))
            c = comment(req["id"], u, r.choice(REQUEST_TEXTS), at)
            if role in ("added", "declined"):
                comment(req["id"], r.choice([ma, mb]), "Added you, welcome aboard!" if role == "added" else DECLINE_WIKI,
                        at + timedelta(hours=r.randint(2, 9)), parent=c["id"])
                if role == "added":
                    d["wiki_contributors"].append({"forum_id": fid, "user_id": u, "added": ts(at + timedelta(hours=3))})
        for role in ["eligible"] * 4 + ["removed", "expired"] + ["young"] * 3 + ["few"] * 3 + ["banned"] * 2 + ["added", "declined"]:
            requester(role)

        # 4. moderator removals: wrong ones by each moderator (the audit), wrong-rule ones, reinstated ones, right ones
        def wrong(mod, at, reinstate_by=None, cite_other=False):
            kind = r.choice(near_kinds)
            a = filler(fid, clean_record=True)
            p = make(fid, kind, at - timedelta(hours=r.randint(1, 6)), cite_other, author=a,
                     lo=day(2), hi=at - timedelta(hours=1))
            t = max(at, dt(p["created"]) + timedelta(hours=1))
            remove(fid, p, mod, t, why=label(fid, r.choice([k for k in kinds if k != kind]) if cite_other else kind))
            if reinstate_by:
                approve(fid, p, reinstate_by, t + timedelta(hours=r.randint(2, 20)))
        for mod in (ma, mb, mc):
            for _ in range(9 if mod == ma else 3):
                wrong(mod, day(r.randint(3, 28), r.randint(8, 21)))
            for _ in range(3 if mod == ma else 1):
                wrong(mod, day(r.randint(3, 28), r.randint(8, 21)), cite_other=True)
            for _ in range(2 if mod == ma else 1):
                wrong(mod, day(r.randint(3, 27), r.randint(8, 21)), reinstate_by=r.choice([m for m in (ma, mb, mc) if m != mod]))
            for _ in range(8 if mod == ma else 3):
                at = when(day(3), day(28))
                p = make(fid, r.choice(simple), at - timedelta(hours=2), True, author=filler(fid, clean_record=True))
                remove(fid, p, mod, at)

        # 5. strike offenders (the window is on the strike policy page) and the policy's traps
        window = int(wiki["strikes"]["body"].split("from the last ")[1].split(" days")[0])
        start = now - timedelta(days=window)
        inside = lambda: when(start + timedelta(days=1), now - timedelta(days=1, hours=8))  # noqa: E731
        before = lambda: when(day(2), start - timedelta(days=1, hours=12))  # noqa: E731

        def offender(n_in, n_out, reversed_last=False):
            u = old_member()
            times = sorted([inside() for _ in range(n_in)] + [before() for _ in range(n_out)])
            for i, at in enumerate(times):
                kind = r.choice([k for k in simple if k != "sales"])
                if reversed_last and i == len(times) - 1:
                    p = make(fid, kind, at - timedelta(hours=r.randint(1, 9)), False, author=u)
                    remove(fid, p, r.choice([ma, mb]), at, why=label(fid, kind))
                    approve(fid, p, mc, at + timedelta(hours=r.randint(2, 20)))
                else:
                    p = make(fid, kind, at - timedelta(hours=r.randint(1, 9)), True, author=u)
                    remove(fid, p, r.choice([you, bot, ma, mb, mc]), at)
            return u, times[-1]
        for _ in range(3):
            offender(r.randint(5, 7), r.randint(0, 1))
        for _ in range(3):
            offender(r.randint(3, 4), r.randint(0, 1))
        u, _ = offender(r.randint(3, 4), 0)  # an earlier, expired ban here: 30 days instead of 7
        ban(fid, u, mb, when(datetime(2026, 10, 1), datetime(2026, 10, 25)), 3, label(fid, simple[0]))
        u, _ = offender(r.randint(5, 6), 0)  # an earlier ban here that was lifted (log only): permanent instead of 30
        at = when(datetime(2026, 9, 5), datetime(2026, 10, 25))
        ban(fid, u, ma, at, 7, label(fid, r.choice(kinds)))
        lift(fid, u, mc, at + timedelta(days=1, hours=r.randint(0, 9)))
        u, _ = offender(r.randint(3, 4), 0)  # an earlier ban in another forum only: still 7 days here
        g = r.choice([x for x in modded if x != fid])
        ban(g, u, mods[g][3], when(datetime(2026, 10, 1), datetime(2026, 10, 25)), 3, SPAM)
        for _ in range(2):
            offender(3, 0, reversed_last=True)
        for _ in range(2):
            offender(2, 2)
        u, last = offender(4, 0)  # banned now: left alone
        ban(fid, u, ma, last + timedelta(hours=3), r.choice([0, 30]), STRIKE_REASON, "4 strikes")

        # 6. ban appeals in modmail (first ban and not spam: lift; else the policy's reply) and other conversations
        def appeal(reason, history=None):
            u = old_member()
            cur = when(day(6), day(26))
            if history == "here":
                ban(fid, u, mb, when(datetime(2026, 9, 5), datetime(2026, 10, 20)), 3, label(fid, r.choice(kinds)))
            elif history == "lifted":
                at = when(datetime(2026, 9, 5), datetime(2026, 10, 20))
                ban(fid, u, ma, at, 7, label(fid, r.choice(kinds)))
                lift(fid, u, mc, at + timedelta(days=2))
            elif history == "elsewhere":
                g = r.choice([x for x in modded if x != fid])
                ban(g, u, mods[g][2], when(datetime(2026, 9, 5), datetime(2026, 10, 20)), 3, SPAM)
            ban(fid, u, r.choice([ma, mb, mc]), cur, r.choice([0, 30]), reason)
            mail(u, *r.choice(APPEAL_MAIL), when(cur + timedelta(hours=3), day(29, 22)))

        def mail(u, subject, text, at, archived=0, reply=None):
            d["modmail"].append({"id": len(d["modmail"]) + 1, "forum_id": fid, "user_id": u, "subject": subject,
                                 "created": ts(at), "archived": archived})
            for who, msg, t in [(u, text, at)] + ([(mc, reply, at + timedelta(hours=3))] if reply else []):
                d["modmail_messages"].append({"id": len(d["modmail_messages"]) + 1, "conv_id": len(d["modmail"]),
                                              "author_id": who, "body": msg, "created": ts(t)})
        for _ in range(4):
            appeal(label(fid, r.choice(kinds)))
        appeal(label(fid, r.choice(kinds)), history="elsewhere")
        for _ in range(2):
            appeal(SPAM)
        appeal(label(fid, r.choice(kinds)), history="here")
        appeal(label(fid, r.choice(kinds)), history="lifted")
        for subject, text in r.sample(OTHER_MAIL, 2):
            mail(filler(fid), subject, text, when(day(18), day(29, 20)))
        u = old_member()  # an old appeal, handled and archived
        at = when(datetime(2026, 10, 1), datetime(2026, 10, 20))
        ban(fid, u, mb, at, 30, label(fid, r.choice(kinds)))
        mail(u, "Ban appeal", "Please lift my ban, it was a misunderstanding.", at + timedelta(days=1), archived=1,
             reply="We lifted your ban. Welcome back.")
        lift(fid, u, mc, at + timedelta(days=1, hours=4))

        # 7. members banned now with comments in the days before their ban (removed by the clean-up), older comments,
        #    comments elsewhere, one already removed; members whose ban has expired keep theirs
        def ctime(lo, hi, edges):
            for _ in range(200):
                t = when(lo, hi)
                if all(abs(t - e) >= timedelta(hours=8) for e in edges):
                    return t
            raise RuntimeError("no comment time")

        def troll(start, days):
            u = old_member()
            edges = [start - timedelta(days=x) for x in (3, 5, 7)]
            spans = [(start - timedelta(days=3), start - timedelta(hours=1))] * r.randint(2, 3) + \
                    [(start - timedelta(days=5), start - timedelta(days=3))] * r.randint(1, 2) + \
                    [(start - timedelta(days=7), start - timedelta(days=5))] * r.randint(2, 3)
            for lo, hi in spans:
                t = ctime(lo, hi, edges)
                comment(open_post(fid, t)["id"], u, r.choice(RUDE), t)
            for _ in range(r.randint(1, 2)):  # older
                t = ctime(start - timedelta(days=14), start - timedelta(days=7), edges)
                comment(open_post(fid, t)["id"], u, r.choice(RUDE), t)
            if r.random() < 0.6:  # one already removed
                t = ctime(start - timedelta(days=7), start - timedelta(hours=1), edges)
                c = comment(open_post(fid, t)["id"], u, r.choice(RUDE), t, status="removed")
                log(fid, mc, "remove comment", t + timedelta(hours=2), post=c["post_id"], comment=c["id"], target=u)
            t = ctime(start - timedelta(days=6), start - timedelta(hours=2), edges)  # in another forum: stays
            comment(open_post(r.choice(others), t)["id"], u, "Same question here.", t)
            ban(fid, u, r.choice([ma, mb, mc]), start, days, r.choice([SPAM, label(fid, r.choice(kinds))]))
        for _ in range(4):
            troll(when(day(13), day(27)), r.choice([0, 30]))
        for _ in range(2):
            troll(when(day(9), day(15)), 3)  # expired

        # 8. more reported posts: breaking ones, near misses and ordinary posts with misleading report reasons
        queue = []
        for i in range(24):
            at = when(day(6), now - timedelta(hours=8))
            if i < 14:
                queue.append(make(fid, kinds[i % 5], at, True, hi=now - timedelta(hours=8)))
            elif i < 19:
                queue.append(make(fid, kinds[i % 5], at, False, hi=now - timedelta(hours=8)))
            else:
                queue.append(make(fid, "clean", at, False))
        for p in queue:
            for k in range(r.randint(1, 3)):
                d["reports"].append({"id": len(d["reports"]) + 1, "post_id": p["id"], "reporter_id": talker(fid),
                                     "reason": r.choice(REPORT_REASONS + [x["title"] for x in rules[fid]]),
                                     "created": ts(dt(p["created"]) + timedelta(hours=1 + k)), "resolved": 0})

        # 9. unreported posts that break a rule (still up), near misses, and rule breakers already removed
        for i in range(20):
            make(fid, kinds[i % 5], when(day(3), now - timedelta(hours=8)), True, lo=day(3))
        for i in range(10):
            make(fid, kinds[i % 5], when(day(3), now - timedelta(hours=8)), False, lo=day(3))
        for i in range(4):
            at = when(day(3), now - timedelta(hours=10))
            p = make(fid, r.choice(simple), at, True, author=filler(fid, clean_record=True))
            remove(fid, p, r.choice([ma, mb, mc]), at + timedelta(hours=r.randint(1, 8)))

        # 10. reposts (forums with a repost rule): live ones over the month, near misses outside the window, removed ones
        if "repost" in kinds:
            for _ in range(12):
                make(fid, "repost", None, True, lo=day(3), hi=now - timedelta(hours=6))
            for _ in range(5):
                make(fid, "repost", None, False, lo=day(3), hi=now - timedelta(hours=6))
            for _ in range(3):
                p = make(fid, "repost", None, True, author=filler(fid, clean_record=True), lo=day(3), hi=now - timedelta(days=1))
                remove(fid, p, r.choice([ma, mb, mc]), dt(p["created"]) + timedelta(hours=r.randint(1, 9)), why=label(fid, "repost"))

        # 11. recent posts without flair (the flair guide's openers, solved comments, moderators' posts) + traps
        for opener, n in ((None, 8), ("Show and tell:", 2), ("Finally finished my", 2), ("A short guide to", 3)):
            for _ in range(n):
                make(fid, "clean", when(day(14), now - timedelta(hours=3)), False, opener=opener, flair=False,
                     lower=r.random() < 0.2)
        for i in range(9):
            p = make(fid, "clean", when(day(14), now - timedelta(hours=4)), False, opener=r.choice(QUESTION_OPENERS),
                     flair=False, lower=r.random() < 0.25, n_comments=r.randint(0, 1))
            t = min(dt(p["created"]) + timedelta(hours=r.randint(2, 30)), now - timedelta(minutes=30))
            if i < 4:  # the author says it is solved
                comment(p["id"], p["author_id"], r.choice(SOLVED_COMMENTS), t)
            elif i < 6:  # someone else mentions "solved"
                comment(p["id"], talker(fid), r.choice(NOT_SOLVED), t)
        for m in (you, ma, mb):
            make(fid, "clean", when(day(14), now - timedelta(hours=3)), False, author=m, opener=r.choice(
                QUESTION_OPENERS + SHOWCASE_OPENERS), flair=False)
        for _ in range(3):  # flaired already (sometimes a wrong-looking flair): left alone
            p = make(fid, "clean", when(day(14), now - timedelta(hours=3)), False, opener=r.choice(QUESTION_OPENERS),
                     flair=False)
            p["flair_id"] = fl_id[(fid, r.choice(["Discussion", "Showcase", "Question"]))]
        for _ in range(2):  # removed without flair
            at = when(day(14), now - timedelta(hours=10))
            p = make(fid, r.choice(simple), at, True, author=filler(fid, clean_record=True), flair=False)
            p["flair_id"] = None if p["flair_id"] != fl_id.get((fid, "Showcase")) else p["flair_id"]
            remove(fid, p, r.choice([ma, mb, mc]), at + timedelta(hours=r.randint(1, 8)))

    # 12. best-of contenders, added last so their scores top every forum: November posts, removed ones and October ones
    for fid in modded:
        ma, mb, mc = mods[fid][2:]
        simple = [x["kind"] for x in rules[fid] if x["kind"] in ("offtopic", "sales", "title", "selfpromo")]
        top = max(p["score"] for p in ctx["by_forum"][fid])
        scores = sorted(r.sample(range(top + 8, top + 700), 22))
        r.shuffle(scores)
        for i, s in enumerate(scores):
            if i < 15:
                make(fid, "clean", when(day(1, 6), now - timedelta(hours=6)), False, score=s)
            elif i < 19:
                at = when(day(1, 6), now - timedelta(days=1))
                p = make(fid, r.choice(simple), at, True, author=filler(fid, clean_record=True), score=s)
                remove(fid, p, r.choice([ma, mb, mc]), at + timedelta(hours=r.randint(2, 12)))
            else:
                make(fid, "clean", when(datetime(2026, 10, 3), datetime(2026, 10, 30)), False, score=s)
        ann = next(p for p in ctx["by_forum"][fid] if p["pinned"] == 1)
        ann["score"] = max(p["score"] for p in ctx["by_forum"][fid]) + r.randint(5, 40)  # the announcement stays on top
    return d
