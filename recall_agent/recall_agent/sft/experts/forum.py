"""Experts for the forum train templates."""
from __future__ import annotations

import re

from ..core import T_HELPER, card_note, expert, find_card, parse_cards  # noqa: F401

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]


def _need(pattern: str, text: str, what: str, flags=0):
    m = re.search(pattern, text, flags)
    if not m:
        raise RuntimeError(f"{what} not found in the tool result")
    return m


def _home(c, card, does: str):
    """Turns 1-2 of every forum trace: the helper + the home page (link patterns), then the forum's page."""
    out = yield c.first(card_note(card, does) + " " + T_HELPER.format(page="home"), 'print(view("/", tag="body")[:700])')
    for pat in (r"\[/f/\w+\]", r"\[/u/\w+\]", r"\[/posts/\d+\]", r"\(current: new\)"):
        _need(pat, out, f"link pattern {pat}")
    return out


@expert("forum.v3.banned_comments")
def banned_comments(c):
    forum, days = c.p["forum"], c.p["days"]
    cards = parse_cards((yield c.lookup("remove a comment")))
    rm = find_card(cards, "POST", "/api/mod/comments/")
    out = yield from _home(c, rm, "removes a comment")
    newest = _need(r"\[(/posts/\d+)\]", out, "newest post").group(1)
    out = yield c.py(f"Let me look at the f/{forum} page.", f'print(view("/f/{forum}")[:600])')
    mod = _need(r"Mod tools \[(\S+)\]", out, "Mod tools link").group(1)
    out = yield c.py("Read mod tools page and the top of the newest post.",
                     f'print(view("{mod}"))\nprint(view("{newest}")[:200])')
    bans = _need(r"Banned users \[(\S+)\]", out, "Banned users link").group(1)
    now = _need(r" · (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", out, "newest post time").group(1)
    out = yield c.py(f"Newest post on the site is from {now}. Let me read the ban list and look at one banned member's profile.",
                     f'b = view("{bans}")\nprint(b[:1500])\nprint(view(re.search(r"\\[(/u/\\w+)\\]", b).group(1))[:300])')
    _need(r"Member \| Reason \| Note \| Banned on \| Expires", out, "ban list header")
    comments = _need(r"Comments \[(/u/(\w+)/comments)\]", out, "Comments link")
    link = comments.group(1).replace(comments.group(2), "%s")
    out = yield c.py(
        "Ban list has member, reason, note, banned on, expires; the profile links to the member's comments.\n"
        "Let me save all comment pages of the banned members and look at one, at the lines marked removed, and at the "
        "post page of one comment.",
        f'''names = re.findall(r"^(\\w+) \\[/u/\\w+\\] \\| ", view("{bans}"), re.M)
c = {{n: pages("{link}" % n) for n in names}}
json.dump(c, open("comments.json", "w"))
v = c[names[0]]
print(v[:700])
print([x[:60] for n in names for x in c[n].splitlines() if "removed" in x][:3])
p = view(re.search(r"\\[(/posts/\\d+)#", v).group(1))
print(p[:1100])
print(p[-450:])''')
    _need(r"\[/posts/\d+#comment-\d+\] in f/\w+ \[/f/\w+\] · \d{4}-\d\d-\d\d \d\d:\d\d:\d\d", out, "comment line")
    marked = bool(re.search(r"\['\[removed\] “", out))
    api = _need(r"JS api (/api/mod/comments/)\d+(/remove) \{\}", out, "comment remove api")
    skip = ' or x.startswith("[removed]")' if marked else ""
    out = yield c.py(
        "Comment lines have the text, the post link with the comment id, the forum and the time"
        + ("; removed ones start with [removed]. " if marked else "; none is marked removed. ")
        + "The post page has a remove API per comment id.\n"
        f"Let me take the bans not expired by {now} and keep the comments in f/{forum} from the {days} days before each ban.",
        f'''from datetime import datetime, timedelta
c = json.load(open("comments.json"))
todo, expired = [], 0
row = r"^(\\w+) \\[/u/\\w+\\] \\| .*? \\| (\\d{{4}}-\\d\\d-\\d\\d \\d\\d:\\d\\d:\\d\\d) \\| (.*?) \\| "
for name, ban, exp in re.findall(row, view("{bans}"), re.M):
    if exp[:4].isdigit() and exp <= "{now}":
        expired += 1
        continue
    ban = datetime.fromisoformat(ban)
    for x in c[name].splitlines():
        m = re.search(r"\\[/posts/(\\d+)#comment-(\\d+)\\] in f/(\\w+) .* · (\\S+ \\S+)$", x)
        if not m or m.group(3) != "{forum}"{skip}:
            continue
        t = datetime.fromisoformat(m.group(4))
        if ban - timedelta(days={days}) <= t < ban:
            todo.append([name, m.group(2)])
            print(m.group(2), name, t, "| banned", ban)
json.dump(todo, open("todo.json", "w"))
print(expired, "expired bans skipped")
print(len(todo), "comments to remove")''')
    n = int(_need(r"(\d+) comments to remove", out, "count").group(1))
    _need(r"\d+ expired bans skipped", out, "expired count")
    if not n:
        yield c.done("No comments match. Done.", f"No comment in f/{forum} falls in the {days} days before a current ban.")
        return
    act = f'replay("{rm.id}", {rm.params[0]}=int(cid))' if rm else f'api("{api.group(1)}%s{api.group(2)}" % cid)'
    how = f"with card {rm.id}" if rm else "with the comment remove API"
    test = 'tag != "[removed]"' if marked else "not tag"
    out = yield c.py(
        f"Now remove the {n} comment{'s' if n != 1 else ''} {how} and verify.",
        f'''for name, cid in json.load(open("todo.json")):
    {act}
    x = next(x for x in pages("{link}" % name).splitlines() if "#comment-%s]" % cid in x)
    tag = x.split("“")[0].strip()
    print(cid, name, "|", tag)
    if {test}:
        raise RuntimeError(cid + " is not marked removed")''')
    done = [x for x in out.splitlines() if " | " in x]
    tags = {x.rsplit(" | ", 1)[1].strip() for x in done}
    if len(done) != n or len(tags) != 1 or "RuntimeError" in out:
        raise RuntimeError(f"remove read-back failed: {tags} ({len(done)} of {n})")
    members = len({x.split()[1] for x in done})
    yield c.done(f"All {n} removed, marked {tags.pop()}. Done.",
                 f"Removed {n} comment{'s' if n != 1 else ''} that {members} member{'s' if members != 1 else ''} banned from "
                 f"f/{forum} wrote in f/{forum} during the {days} days before their ban started.")


def _date(text: str, year: str) -> str:
    """'November 22' or 'November 22, 2026' -> '2026-11-22' (the year from a page when the task gives none)."""
    m = re.match(r"(\w+) (\d+)(?:, (\d{4}))?$", text)
    return f"{m.group(3) or year}-{MONTHS.index(m.group(1)) + 1:02d}-{int(m.group(2)):02d}"


@expert("forum.v3.flair_backlog")
def flair_backlog(c):
    forum, since = c.p["forum"], c.p["since"]
    cards = parse_cards((yield c.lookup("set a post's flair")))
    fl = find_card(cards, "POST", "/flair")
    yield from _home(c, fl, "sets a post's flair")
    out = yield c.py(f"Let me look at the f/{forum} page.", f'print(view("/f/{forum}"))')
    wiki = _need(r"Wiki \[(\S+)\]", out, "Wiki link").group(1)
    mods = re.findall(r"(\w+) \[/u/", _need(r"Moderators: (.*?) · Mod tools", out, "moderators").group(1))
    nxt = _need(r"Next \[(\S+)\]", out, "Next link").group(1)
    first = next((pid for head, pid, tags in re.findall(r"^-?\d+ (.*) \[/posts/(\d+)\](.*)$", out, re.M)
                  if not head.startswith("[") and not tags), None)
    if not first or not mods or "page=2" not in nxt:
        raise RuntimeError("forum page: no post without flair, no moderators or no pager")
    out = yield c.py("Let me read the wiki index and its flair guide page.",
                     f'w = view("{wiki}")\nprint(w)\nprint(view(re.search(r"\\[(\\S*flair\\S*)\\]", w).group(1)))')
    _need(r"case does not matter", out, "flair guide: case rule")
    starts = [(name, re.findall(r'"([^"]+)"', rest))
              for name, rest in re.findall(r"^- ([\w ]+): titles starting with (.*)$", out, re.M)]
    other = _need(r"^- ([\w ]+): every other post", out, "flair guide: default flair", re.M).group(1)
    _need(r"Exceptions, which win over the list above", out, "flair guide: exceptions")
    modf = _need(r"Posts by a moderator of f/\w+ get ([\w ]+)\.", out, "flair guide: moderator flair").group(1)
    q, word, solved = _need(r'A (\w+) whose author has written a comment on it containing the word "(\w+)" gets (\w+) instead',
                            out, "flair guide: solved flair").groups()
    if not starts or q not in dict(starts):
        raise RuntimeError("flair guide: no title rules")
    guide = "; ".join(f"{name}: " + ", ".join(f'"{s}"' for s in ss) for name, ss in starts)
    out = yield c.py(
        f"Flair guide, by how the title starts (case does not matter): {guide}; {other}: every other post.\n"
        f'Exceptions win: posts by a moderator get {modf}; a {q} whose author commented "{word}" gets {solved}.\n'
        "Let me look at one post page without flair.", f'print(view("/posts/{first}"))')
    year = _need(r"by \w+ \[/u/\w+\].* · (\d{4})-\d\d-\d\d \d\d:\d\d:\d\d", out, "post time").group(1)
    cut = _date(since, year)
    api = _need(r"JS api (/api/mod/posts/)\d+(/flair) \{(flair_id):document\.getElementById\('([\w-]+)'\)\.value", out, "flair api")
    _need(r"Moderation · status: \w+", out, "post status")
    _need(r"^\d+ comments$", out, "comments heading", re.M)
    out = yield c.py(
        "Post page has the author, the time, the status and the comments (author, time, text); the flair API takes "
        f"{api.group(3)}, the value of the {api.group(4)} option.\nLet me read the flair ids from the page HTML and "
        f"collect the posts without flair since {since} with their pages.",
        f'''from collections import Counter
h = recall("fetch", BASE + "/posts/{first}")
s = h.split('id="{api.group(4)}"')[1].split("</select>")[0]
ids = {{n: int(v) for v, n in re.findall(r'<option value="(\\d+)"[^>]*>([^<]*)', s)}}
print(ids)
posts, path = [], "/f/{forum}"
while path:
    v = view(path)
    m = re.search(r"Next \\[([^\\]]+)\\]", v)
    path = m.group(1) if m else None
    for head, pid in re.findall(r"^-?\\d+ (.*) \\[/posts/(\\d+)\\]", v, re.M):
        if any("[%s]" % f in head for f in ids):
            continue
        p = view("/posts/" + pid)
        author, when = re.search(r"by (\\w+) \\[/u/\\w+\\].* · (\\S+ \\S+)$", p, re.M).groups()
        if when < "{cut}":
            continue
        cs = re.findall(r"^(\\w+) .*?\\d{{4}}-\\d\\d-\\d\\d \\d\\d:\\d\\d:\\d\\d.*? : (.*)", p.split(" comments\\n", 1)[1], re.M)
        posts.append({{"id": pid, "title": re.sub(r"^(\\[[^\\]]+\\] )+", "", head), "author": author, "when": when,
                      "status": re.search(r"status: (\\w+)", p).group(1), "comments": cs}})
json.dump(posts, open("posts.json", "w"))
print(len(posts), "posts without flair since {cut}", Counter(p["status"] for p in posts))''')
    ids = dict((name, int(v)) for name, v in re.findall(r"'([\w ]+)': (\d+)", _need(r"^\{(.*)\}$", out, "flair ids", re.M).group(1)))
    names = [n for n, _ in starts] + [other, modf, solved]
    if any(n not in ids for n in names):
        raise RuntimeError(f"flair ids {ids} do not cover the guide's flairs {names}")
    total = int(_need(r"^(\d+) posts without flair since", out, "count", re.M).group(1))
    stat = dict((k, int(v)) for k, v in re.findall(r"'(\w+)': (\d+)", _need(r"Counter\(\{(.*)\}\)", out, "statuses").group(1)))
    if set(stat) - {"live", "approved", "removed"}:
        raise RuntimeError(f"unknown post status in {stat}")
    gone = "removed" in stat
    lits = ", ".join(f'("{name}", ({", ".join(repr(s.lower()) for s in ss)}{"," if len(ss) == 1 else ""}))' for name, ss in starts)
    out = yield c.py(
        f"{total} posts without flair since {since}: " + ", ".join(f"{v} {k}" for k, v in stat.items())
        + (" (removed ones are not up). " if gone else ". ") + "Let me apply the flair guide"
        + (" to the posts still up." if gone else "."),
        f'''mods = {mods!r}
ids = {ids!r}
starts = [{lits}]
todo = []
for p in json.load(open("posts.json")):
'''.replace("'", '"') + ('''    if p["status"] == "removed":
        continue
''' if gone else "") + f'''    t = p["title"].lower()
    flair = next((f for f, s in starts if t.startswith(s)), "{other}")
    if p["author"] in mods:
        flair = "{modf}"
    elif flair == "{q}" and any(a == p["author"] and re.search(r"\\b{word}\\b", b.lower()) for a, b in p["comments"]):
        flair = "{solved}"
    todo.append([p["id"], flair, ids[flair]])
    print(p["id"], p["when"][:10], p["author"], "|", p["title"][:45], "|", flair)
json.dump(todo, open("todo.json", "w"))
print(len(todo), "posts to flair")''')
    n = int(_need(r"(\d+) posts to flair", out, "count").group(1))
    if n != total - stat.get("removed", 0):
        raise RuntimeError(f"{n} posts to flair, expected {total} - {stat.get('removed', 0)}")
    if not n:
        yield c.done("No posts match. Done.", f"No post in f/{forum} since {since} is up without a flair.")
        return
    if fl:
        if api.group(3) not in fl.params:
            raise RuntimeError(f"card {fl.id} has no {api.group(3)} parameter: {fl.params}")
        pk = next(x for x in fl.params if x != api.group(3))
        act = f'replay("{fl.id}", {pk}=int(pid), {api.group(3)}=fid)'
    else:
        act = f'api("{api.group(1)}%s{api.group(2)}" % pid, {api.group(3)}=fid)'
    how = f"with card {fl.id}" if fl else "with the flair API"
    out = yield c.py(
        f"Now flair the {n} post{'s' if n != 1 else ''} {how} and verify.",
        f'''for pid, flair, fid in json.load(open("todo.json")):
    {act}
    m = re.match(r"\\[(.+?)\\] ", view("/posts/" + pid))
    print(pid, "|", m.group(1) if m else None)
    if not m or m.group(1) != flair:
        raise RuntimeError(pid + " does not show " + flair)''')
    done = [x for x in out.splitlines() if " | " in x]
    if len(done) != n or "RuntimeError" in out or "| None" in out:
        raise RuntimeError(f"flair read-back failed ({len(done)} of {n})")
    yield c.done(f"All {n} flaired, each page shows its flair. Done.",
                 f"Set the flair of {n} post{'s' if n != 1 else ''} in f/{forum} submitted on or after {since} that were "
                 "still up and had no flair, following the flair guide.")


@expert("forum.v3.pa_lock_quiet")
def pa_lock_quiet(c):
    forum, k, cut_text = c.p["forum"], int(c.p["k"]), c.p["cut_text"]
    cut = _date(cut_text, "")
    cards = parse_cards((yield c.lookup("lock a post")))
    lock = find_card(cards, "POST", "/lock")
    yield from _home(c, lock, "locks a post")
    out = yield c.py(
        f"Let me get all pages of the f/{forum} listing, save them, and count the tags.",
        f'''from collections import Counter
v = pages("/f/{forum}")
open("list.txt", "w").write(v)
print(v[:1200])
print(Counter(re.findall(r"\\[([^\\]/]+)\\]", v)))''')
    seen = _need(r"Counter\(\{(.*)\}\)", out, "tags").group(1)
    tags = [t for t in ("announcement", "removed", "locked") if f"'{t}':" in seen]
    if "announcement" not in tags or "removed" not in tags:
        raise RuntimeError(f"listing tags: {seen}")
    look = re.findall(r"\[/posts/(\d+)\].*\nin f/\w+ \[/f/\w+\] by \w+ \[/u/\w+\] · (\d+) comments", out)
    if not look:
        raise RuntimeError("no listing lines in the first page")
    first = max(look, key=lambda x: min(int(x[1]), 2))[0]
    out = yield c.py("Let me look at one post page with comments.", f'print(view("/posts/{first}"))')
    api = _need(r"JS api (/api/mod/posts/)\d+(/lock) \{(locked):this\.textContent==='Lock'\}", out, "lock api")
    _need(r"'Unlock':'Lock'\}\)\">Lock$", out, "lock button", re.M)
    _need(r"^\d+ comments$", out, "comments heading", re.M)
    skip = " or ".join(f'"[{t}]" in head + tags' for t in tags)
    out = yield c.py(
        "Listing lines have the tags " + ", ".join(f"[{t}]" for t in tags) + ", the author and the comment count; the "
        "post page has each comment's author and time, and a Lock button (lock API, locked true).\n"
        f"Let me check every post with at least {k} comments that has none of these tags.",
        f'''todo = []
line = r"^-?\\d+ (.*) \\[/posts/(\\d+)\\](.*)\\nin f/\\w+ \\[/f/\\w+\\] by (\\w+) \\[/u/\\w+\\] · (\\d+) comments"
for head, pid, tags, by, n in re.findall(line, open("list.txt").read(), re.M):
    if int(n) < {k} or {skip}:
        continue
    p = view("/posts/" + pid)
    cs = re.findall(r"^(\\w+) .*?(\\d{{4}}-\\d\\d-\\d\\d) \\d\\d:\\d\\d:\\d\\d", p.split(" comments\\n", 1)[1], re.M)
    if len(cs) != int(n):
        print("?", pid, len(cs), n)
    others = [d for a, d in cs if a != by]
    if len(others) >= {k} and max(others) < "{cut}":
        todo.append(pid)
        print(pid, by, "|", len(others), "by others, last", max(others))
json.dump(todo, open("todo.json", "w"))
print(len(todo), "posts to lock")''')
    if re.search(r"^\? ", out, re.M):
        raise RuntimeError("comment lines do not match the comment count on some post")
    n = int(_need(r"(\d+) posts to lock", out, "count").group(1))
    if not n:
        yield c.done("No posts match. Done.", f"No post in f/{forum} has gone quiet by these rules.")
        return
    if lock:
        pk = next(x for x in lock.params if x != api.group(3))
        act = f'replay("{lock.id}", {pk}=int(pid)' + (f", {api.group(3)}=True)" if api.group(3) in lock.params else ")")
    else:
        act = f'api("{api.group(1)}%s{api.group(2)}" % pid, {api.group(3)}=True)'
    how = f"with card {lock.id}" if lock else "with the lock API"
    out = yield c.py(
        f"Now lock the {n} post{'s' if n != 1 else ''} {how} and verify.",
        f'''for pid in json.load(open("todo.json")):
    {act}
    b = re.search(r"'Lock'\\}}\\)\\">(\\w+)", view("/posts/" + pid)).group(1)
    print(pid, "|", b)
    if b != "Unlock":
        raise RuntimeError(pid + " still has the Lock button")''')
    done = [x for x in out.splitlines() if " | " in x]
    if len(done) != n or "RuntimeError" in out or any(not x.endswith("| Unlock") for x in done):
        raise RuntimeError(f"lock read-back failed ({len(done)} of {n})")
    yield c.done(f"All {n} locked, button now Unlock. Done.",
                 f"Locked {n} post{'s' if n != 1 else ''} in f/{forum} that {'are' if n != 1 else 'is'} still up, not pinned "
                 f"and not locked, with at least {k} comments from people other than the author and none of those on or "
                 f"after {cut_text}.")


# The rule kinds of a forum's rules page: (pattern on the rule's text, note for the thought, check for the script).
# @n: the rule's number, @v: the value the pattern captures, @forum: the forum's name, @loose: see the expert.
_RULES = [
    (r'Posts that offer something for sale or trade are removed\. Exception: members who have the "(.+?)" user flair',
     'no sale or trade offers, except by "@v" user flair',
     'if body.startswith(sale) and "@v" not in p["uflair"]:\n        b.append(@n)'),
    (r"Every post must be about (\w+)\. A post whose title is about another hobby",
     "title about @v, not another hobby",
     'if [h for h in hobbies if re.search(r"\\b%s\\b" % h, t.lower())]@loose:\n        b.append(@n)'),
    (r"links to the author's own blog, shop or channel \(a link that contains their username\) needs the (\w+) flair",
     "a link containing the author's username needs the @v flair",
     'if any(p["author"].lower() in x.lower() for x in links) and flair != "@v":\n        b.append(@n)'),
    (r"An account that is less than (\d+) days old on the day it posts may not put a link \(http://\.\.\. or https://\.\.\.\)",
     "no link from an account < @v days old on the day it posts",
     'if links:\n        joined = re.search(r"Joined (\\S+)", view("/u/" + p["author"])).group(1)\n'
     '        if (when.date() - datetime.fromisoformat(joined).date()).days < @v:\n            b.append(@n)'),
    (r"A post with the same title \(ignoring upper and lower case\) as an earlier post in f/\w+ from the (\d+) days before it",
     "no same title (any case) as an earlier post here from the @v days before it",
     'for title, pid, forum in re.findall(item, pages("/search?" + urlencode({"q": t})), re.M):\n'
     '        if forum == "@forum" and title.lower() == t.lower() and pid != p["id"]:\n'
     '            w = re.search(r"by \\w+ \\[/u/\\w+\\].* · (\\S+ \\S+)$", view("/posts/" + pid), re.M).group(1)\n'
     '            if timedelta(0) < when - datetime.fromisoformat(w) <= timedelta(days=@v):\n'
     '                b.append(@n)\n                break'),
    (r"Titles must have at least (\d+) words \(anything separated by spaces counts as a word\)",
     "title of at least @v words",
     'if len(t.split()) < @v:\n        b.append(@n)'),
]
_SALE = r"(?i)\b(selling|for sale|for trade|wts|wtt|wtb)\b"


@expert("forum.v3.reinstate_removals")
def reinstate_removals(c):
    forum, mod, since = c.p["forum"], c.p["mod"], c.p["since"]
    cards = parse_cards((yield c.lookup("approve a removed post")))
    ap = find_card(cards, "POST", "/approve")
    out = yield from _home(c, ap, "approves a post")
    forums_url = _need(r"Forums \[(\S+)\]", out, "Forums link").group(1)
    out = yield c.py(f"Let me look at the f/{forum} page.", f'print(view("/f/{forum}")[:600])')
    rules_url = _need(r"Rules \[(\S+)\]", out, "Rules link").group(1)
    tools = _need(r"Mod tools \[(\S+)\]", out, "Mod tools link").group(1)
    out = yield c.py("Read rules, mod tools and forums pages.",
                     f'print(view("{rules_url}"))\nprint(view("{tools}"))\nprint(view("{forums_url}"))')
    log = _need(r"Moderation log \[(\S+)\]", out, "Moderation log link").group(1)
    names = re.findall(r"^f/(\w+) \[/f/\w+\] \| ", out, re.M)
    if forum not in names or len(names) < 2:
        raise RuntimeError(f"forums list: {names}")
    lines = out.split(f"Rules of f/{forum}\n", 1)[1].splitlines()
    notes, checks, kinds, hobbies = [], [], [], []
    while len(lines) >= 2 and not lines[0].startswith("When a post breaks"):
        title, text = lines[0], lines[1]
        hit = [(i, m) for i, (pat, _, _) in enumerate(_RULES) for m in [re.search(pat, text)] if m]
        if len(hit) != 1:
            raise RuntimeError(f"unknown rule: {title}: {text}")
        i, m = hit[0]
        if i == 1:
            ex = _need(r"\(for example (\w+) or (\w+)\)", text, "example hobbies").groups()
            hobbies = [h for h in names if h != forum] + [h for h in ex if h not in names]
        notes.append(f"{len(notes) + 1}. " + _RULES[i][1].replace("@v", m.group(1)))
        kinds.append((i, m.group(1)))
        lines = lines[2:]
    if not notes or not lines:
        raise RuntimeError("no rules found on the rules page")
    half = (len(notes) + 1) // 2
    out = yield c.py(
        "Rules: " + "; ".join(notes[:half]) + ";\n" + "; ".join(notes[half:]) + ".\n"
        "Let me read the moderation log and look at one post from it and its author's profile.",
        f'v = view("{log}")\nprint(v[:1500])\np = view(re.search(r"\\[(/posts/\\d+)", v).group(1))\nprint(p)\n'
        'print(view(re.search(r"\\[(/u/\\w+)\\]", p).group(1))[:150])')
    _need(r"\{mod=\} Action \{action=\} .*remove post / ", out, "log filter")
    year = _need(r"^(\d{4})-\d\d-\d\d \d\d:\d\d:\d\d \| \w+ \| [\w ]+ \| ", out, "log row", re.M).group(1)
    cut = _date(since, year)
    _need(r"^\S+ \S+ \| \w+ \| remove post \| \w+ \[/u/\w+\] \| .* \[/posts/\d+\] \| ", out, "remove post row", re.M)
    api = _need(r"JS api (/api/mod/posts/)\d+(/approve) \{\}", out, "approve api")
    _need(r"\nin f/\w+ \[/f/\w+\] by \w+ \[/u/\w+\].* · \d{4}-\d\d-\d\d \d\d:\d\d:\d\d\n", out, "post author line")
    _need(r"▼ Downvote\n.*\nModeration · status: \w+", out, "post body and status")
    _need(r"Joined \d{4}-\d\d-\d\d", out, "profile join date")
    out = yield c.py(
        "Log has filters mod, action, user; rows have time, moderator, action, member, post, details. Post page has the "
        "title, author, time, text and the moderation status; the profile has the join date.\n"
        f"Let me get the posts u/{mod} removed since {since} and print each one's status, author, title and text.",
        f'''ids = []
for when, pid in re.findall(r"^(\\S+) \\S+ \\| \\w+ \\| remove post \\| .*?\\[/posts/(\\d+)\\]", pages("{log}?mod={mod}&action=remove+post"), re.M):
    if when >= "{cut}" and pid not in ids:
        ids.append(pid)
posts = []
for pid in ids:
    p = view("/posts/" + pid)
    head = p.split("\\nin f/")[0]
    author, uflair, when = re.search(r"by (\\w+) \\[/u/\\w+\\](.*) · (\\S+ \\S+)$", p, re.M).groups()
    status = re.search(r"status: (\\w+)", p).group(1)
    body = p.split("▼ Downvote\\n")[1].split("\\nModeration ·")[0]
    posts.append({{"id": pid, "head": head, "author": author, "uflair": uflair, "when": when, "status": status, "body": body}})
    print(pid, "|", status, "|", author + uflair, "|", head, "|", body.replace(head.split("] ")[-1] + ". ", ""))
json.dump(posts, open("posts.json", "w"))
print(len(posts), "posts removed by u/{mod} since {cut}")''')
    total = int(_need(r"^(\d+) posts removed by u/", out, "count", re.M).group(1))
    rows_ = [x.split(" | ") for x in out.splitlines() if re.match(r"\d+ \| \w+ \| ", x)]
    if len(rows_) != total or any(len(x) < 5 for x in rows_):
        raise RuntimeError(f"{len(rows_)} post lines for {total} posts")
    stat = {}
    for x in rows_:
        stat[x[1]] = stat.get(x[1], 0) + 1
    if "removed" not in stat or set(stat) - {"removed", "approved", "live"}:
        raise RuntimeError(f"post statuses: {stat}")
    marks = []
    for x in rows_:
        body = " | ".join(x[4:])
        if re.search(_SALE, body):
            m = re.match(r"[^:]{1,12}:", body)
            marks.append(m.group() if m else " ".join(body.split()[:2]))
    marks = sorted(set(marks))
    flaired = any(re.match(r"\[[^\]]+\] ", x[3]) for x in rows_)
    ks = [i for i, _ in kinds]
    stray = [x[3] for x in rows_ if forum not in x[3].lower()
             and not any(re.search(rf"\b{h}\b", x[3].lower()) for h in hobbies)] if 1 in ks else []
    facts = f"{total} removals since {since}: " + ", ".join(
        f"{v} {'still removed' if k == 'removed' else k + ' again' if k == 'approved' else k}" for k, v in stat.items()) + ". "
    if 0 in ks:
        facts += ("Sale-like texts among them start with " + ", ".join(f'"{m}"' for m in marks)
                  + ("; a user flair shows after the author. " if any(" [" in x[2] for x in rows_) else ". ")
                  if marks else "No sale-like texts among them. ")
    if 2 in ks and not flaired:
        raise RuntimeError("no flaired post among the removals: the title line's flair format is not shown")
    if flaired:
        facts += "A post flair shows in brackets before the title. "
    if stray:
        eg = re.sub(r"^\[[^\]]+\] ", "", stray[0])
        facts += (f"{len(stray)} title{'s' if len(stray) != 1 else ''} name{'s' if len(stray) == 1 else ''} neither "
                  f'{forum} nor another forum (e.g. "{eg}"): not about {forum}. ')
    pre = ["from datetime import datetime, timedelta"]
    if 0 in ks and marks:
        pre.append("sale = (" + ", ".join(f'"{m}"' for m in marks) + ("," if len(marks) == 1 else "") + ")")
    if 1 in ks:
        pre.append("hobbies = [" + ", ".join(f'"{h}"' for h in hobbies) + "]")
    if 4 in ks:
        pre.append('item = r"^-?\\d+ (?:\\[[^\\]]*\\] )*(.*) \\[/posts/(\\d+)\\].*\\nin f/(\\w+) "')
    used = []
    for n, (i, v) in enumerate(kinds, 1):
        if i == 0 and not marks:
            continue
        chk = _RULES[i][2].replace("@loose", f' or "{forum}" not in t.lower()' if stray else "")
        used.append(chk.replace("@n", str(n)).replace("@v", v).replace("@forum", forum))
    skip = ('    if p["status"] != "removed":\n        print(p["id"], "skip", p["status"])\n        continue\n'
            if len(stat) > 1 else "")
    out = yield c.py(
        facts.strip() + "\nLet me check each post that is still removed against the rules.",
        "\n".join(pre) + '\ntodo = []\nfor p in json.load(open("posts.json")):\n' + skip
        + '    flair, t = re.match(r"(?:\\[([^\\]]+)\\] )?(.*)", p["head"]).groups()\n'
        '    body, when = p["body"], datetime.fromisoformat(p["when"])\n'
        '    links = re.findall(r"https?://\\S+", body)\n    b = []\n'
        + "".join("    " + chk + "\n" for chk in used)
        + '    print(p["id"], "breaks", b if b else "none")\n    if not b:\n        todo.append(p["id"])\n'
        'json.dump(todo, open("todo.json", "w"))\nprint(len(todo), "posts to approve")')
    n = int(_need(r"(\d+) posts to approve", out, "count").group(1))
    judged = len(re.findall(r"^\d+ breaks ", out, re.M)) + len(re.findall(r"^\d+ skip ", out, re.M))
    if judged != total or len(re.findall(r"^\d+ breaks none$", out, re.M)) != n:
        raise RuntimeError(f"{judged} verdicts for {total} posts")
    if not n:
        yield c.done("No posts match. Done.", f"Every post u/{mod} removed in f/{forum} since {since} breaks a rule.")
        return
    act = f'replay("{ap.id}", {ap.params[0]}=int(pid))' if ap else f'api("{api.group(1)}%s{api.group(2)}" % pid)'
    how = f"with card {ap.id}" if ap else "with the approve API"
    test = 'st != "approved"' if "approved" in stat else 'st == "removed"'
    out = yield c.py(
        f"Now approve the {n} post{'s' if n != 1 else ''} {how} and verify.",
        f"""for pid in json.load(open("todo.json")):
    {act}
    st = re.search(r"status: (\\w+)", view("/posts/" + pid)).group(1)
    print(pid, "|", st)
    if {test}:
        raise RuntimeError(pid + " is " + st)""")
    done = [x for x in out.splitlines() if " | " in x]
    sts = {x.rsplit(" | ", 1)[1].strip() for x in done}
    if len(done) != n or len(sts) != 1 or "removed" in sts or "RuntimeError" in out:
        raise RuntimeError(f"approve read-back failed: {sts} ({len(done)} of {n})")
    ids = ", ".join(x.split()[0] for x in done)
    yield c.done(f"All {n} approved, status {sts.pop()}. Done.",
                 f"Reinstated {n} post{'s' if n != 1 else ''} u/{mod} removed in f/{forum} on or after {since} that "
                 f"break{'s' if n == 1 else ''} none of the forum's rules: {ids}. The others stay removed.")
