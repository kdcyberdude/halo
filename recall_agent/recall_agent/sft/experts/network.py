"""Experts for the network train templates."""
from __future__ import annotations

import json
import re

from ..core import T_HELPER, card_note, expert, link, parse_cards

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]


def _iso(text: str) -> str:
    """'November 15, 2026' -> '2026-11-15' (the task text's date as the pages write dates)."""
    m, d, y = re.match(r"(\w+) (\d+), (\d+)", text).groups()
    return f"{y}-{MONTHS.index(m) + 1:02d}-{int(d):02d}"


def _notes(*pairs) -> str:
    """The card sentences of the cards found; 'No cards.' if none was."""
    return " ".join(card_note(card, does) for card, does in pairs if card) or "No cards."


def _card(cards, path_re: str, method: str = "POST"):
    """The card whose request is `method` on a path of this shape ({name} parts written as {})."""
    pat = re.escape(path_re).replace(r"\{\}", r"\{\w+\}")
    return next((x for x in cards if x.method == method and re.fullmatch(pat, x.path)), None)


def _names(card) -> list[str]:
    """The path parameter names of a card, in path order."""
    return re.findall(r"\{(\w+)\}", card.path)


def _lines(out: str) -> list[str]:
    return [x for x in out.splitlines() if x.strip()]


@expert("network.v3.endorse_requests")
def endorse_requests(c):
    since = _iso(c.p["since_text"])
    a, b = yield c.lookups((c.site, "endorse a requested skill"), (c.site, "decline an endorsement request"))
    cards = parse_cards(a) + parse_cards(b)
    endorse, decline = _card(cards, "/endorsements/{}/endorse"), _card(cards, "/endorsements/{}/decline")
    if bool(endorse) != bool(decline):
        raise RuntimeError("only one of the two cards was found")
    out = yield c.first(_notes((endorse, "endorses a requested skill"), (decline, "declines an endorsement request")) + " "
                        + T_HELPER.format(page="home"), 'print(view("/", tag="body"))')
    me = re.search(r"My profile \[(\S+)\]", out).group(1)
    net = re.search(r"My Network \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at my profile and My Network.", f'print(view("{me}"))\nprint(view("{net}")[:300])')
    reqs = re.search(r"Endorsement requests \[(\S+)\]", out).group(1)
    out = yield c.py("Profile has Experience (title, company, from, to) and Skills. Let me look at the endorsement requests "
                     "and one requester's profile.",
                     f'v = view("{reqs}")\nprint(v[:600])\nprint(v[-60:])\n'
                     'print(view(re.search(r"\\[(/people/\\d+)\\]", v).group(1))[:500])')
    form = re.search(r"FORM (/endorsements/)\d+/endorse", out).group(1)
    if not re.search(r"\| pending \|\nFORM " + form + r"\d+/endorse .*\nFORM " + form + r"\d+/decline", out):
        raise RuntimeError("endorsement request rows are not as expected")
    out = yield c.py(
        "Requests list has from, skill, received, status and the endorse and decline forms; requester profile has the "
        f"same Experience table.\nLet me get all pending requests received on or after {since}, fetch each requester's "
        "profile and compare skills and Experience.",
        f'''me = view("{me}")
skills = re.findall(r"(.+) · \\d+ endorsements", me)
mine = [x for x in rows(me.replace("present", "9999-12-31"), 4) if x[1] != "Company"]
exp, todo = {{}}, []
for who, skill, day, rid in re.findall(r"\\[(/people/\\d+)\\] \\| (.+) \\| (\\S+) \\| pending \\|\\nFORM {form}(\\d+)/", pages("{reqs}")):
    if day < "{since}":
        continue
    if who not in exp:
        exp[who] = [x for x in rows(view(who).replace("present", "9999-12-31"), 4) if x[1] != "Company"]
    cos = sorted({{x[1] for x in mine for y in exp[who] if x[1] == y[1] and x[2] <= y[3] and y[2] <= x[3]}})
    act = "endorse" if skill in skills and cos else "decline"
    todo.append([rid, who, skill, day, act])
    print(rid, who, skill, "|", "mine" if skill in skills else "not mine", "|", ", ".join(cos) or "no overlap", "|", act)
json.dump(todo, open("todo.json", "w"))
print(len(todo), "requests:", sum(t[4] == "endorse" for t in todo), "to endorse,", sum(t[4] == "decline" for t in todo), "to decline")''')
    n, ne, nd = map(int, re.search(r"(\d+) requests: (\d+) to endorse, (\d+) to decline", out).groups())
    if endorse:
        a, b = _names(endorse)[0], _names(decline)[0]
        act = (f'replay("{endorse.id}" if act == "endorse" else "{decline.id}", {a}=int(rid))' if a == b else
               f'replay("{endorse.id}", {a}=int(rid)) if act == "endorse" else replay("{decline.id}", {b}=int(rid))')
        how = f"with cards {endorse.id} and {decline.id}"
    else:
        act = f'post("{form}%s/%s" % (rid, act))'
        how = "with the endorse and decline forms"
    out = yield c.py(
        f"Now endorse the {ne} and decline the {nd} requests {how} and verify.",
        f'''todo = json.load(open("todo.json"))
for rid, who, skill, day, act in todo:
    {act}
now = {{(x[0].split("[")[-1][:-1], x[1], x[2]): x[3].strip(" |") for x in rows(pages("{reqs}"), 4)}}
for rid, who, skill, day, act in todo:
    print(rid, act, "|", now[who, skill, day])
    if now[who, skill, day] == "pending":
        raise RuntimeError(rid + " is still pending")''')
    done = [x.split(" | ") for x in _lines(out) if " | " in x]
    se, sd = ({x[1] for x in done if x[0].split()[1] == k} for k in ("endorse", "decline"))
    if len(done) != n or len(se) > 1 or len(sd) > 1 or se & sd:
        raise RuntimeError(f"endorsement read-back failed: {se} {sd} ({len(done)} of {n})")
    yield c.done(f"All {n} answered: {ne} {''.join(se) or 'endorsed'}, {nd} {''.join(sd) or 'declined'}. Done.",
                 f"Answered the {n} pending endorsement requests received on or after {since}: endorsed {ne}, declined {nd}.")


@expert("network.v3.withdraw_invites")
def withdraw_invites(c):
    before, viewed = _iso(c.p["before_text"]), _iso(c.p["viewed_text"])
    cards = parse_cards((yield c.lookup("withdraw a connection invitation")))
    card = _card(cards, "/network/sent/{}/withdraw")
    out = yield c.first(card_note(card, "withdraws a connection invitation") + " " + T_HELPER.format(page="home"),
                        'print(view("/", tag="body"))')
    net = re.search(r"My Network \[(\S+)\]", out).group(1)
    cos = re.search(r"Companies \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at My Network and the companies list.", f'print(view("{net}")[:300])\nprint(view("{cos}")[:500])')
    sent = re.search(r"Sent invitations \[(\S+)\]", out).group(1)
    views = re.search(r"Who viewed your profile \[(\S+)\]", out).group(1)
    col = ("Companies list marks the ones I follow with Following in the last column. Let me print those rows"
           if "| Following" in out else
           "Companies list has an unnamed last column. Let me print the rows that have a value there")
    out = yield c.py(f"{col} and look at the sent invitations and the profile views.",
                     f'print("\\n".join(x for x in pages("{cos}").splitlines() if "{cos}/" in x and not x.endswith("|")))\n'
                     f'v = view("{sent}")\nprint(v[:500])\nprint(v[-60:])\nprint(view("{views}")[:400])')
    follows = re.findall(r"^(.+) \[" + cos + r"/\d+\] \| .* \| Following$", out, re.M)
    form = re.search(r"FORM (/network/sent/)\d+/withdraw", out).group(1)
    if not follows or not re.search(r"\[/people/\d+\] \| .+ at .+ \| \d{4}-\d\d-\d\d \|\nFORM " + form + r"\d+/withdraw", out):
        raise RuntimeError("followed companies or sent invitation rows are not as expected")
    out = yield c.py(
        f"{len(follows)} companies marked Following. Sent list has to, headline (role at company), sent date and the "
        "withdraw form, with a Next link; views list has viewer and viewed date.\n"
        f"Let me get the viewers since {viewed} and all invitations sent before {before}, and apply the two exceptions.",
        f"""follows = {json.dumps(follows)}
viewers = {{p for p, d in re.findall(r"\\[(/people/\\d+)\\] \\| .+ \\| (\\d\\S+)$", pages("{views}"), re.M) if d >= "{viewed}"}}
out, kept = [], []
for name, who, head, day, rid in re.findall(r"(.+) \\[(/people/\\d+)\\] \\| (.+) \\| (\\S+) \\|\\nFORM {form}(\\d+)/withdraw", pages("{sent}")):
    if day >= "{before}":
        continue
    co = head.split(" at ")[-1]
    if who in viewers or co in follows:
        kept.append("viewed" if who in viewers else "follow")
        continue
    out.append(rid)
    print(rid, day, name, "|", co)
json.dump(out, open("out.json", "w"))
print(len(out), "invitations to withdraw;", len(kept), "kept:", kept.count("viewed"), "viewed,", kept.count("follow"), "follow")""")
    n = int(re.search(r"(\d+) invitations to withdraw", out).group(1))
    act = f'replay("{card.id}", {_names(card)[0]}=int(rid))' if card else f'post("{form}%s/withdraw" % rid)'
    how = f"with card {card.id}" if card else "with the withdraw form"
    out = yield c.py(
        f"Now withdraw the {n} invitations {how} and verify.",
        f"""out = json.load(open("out.json"))
for rid in out:
    {act}
left = re.findall(r"{form}(\\d+)/withdraw", pages("{sent}"))
for rid in out:
    print(rid, "|", "still in Sent" if rid in left else "not in Sent")
    if rid in left:
        raise RuntimeError(rid + " is still pending")""")
    done = [x for x in _lines(out) if x.endswith("| not in Sent")]
    if len(done) != n or len(_lines(out)) != n:
        raise RuntimeError(f"withdraw read-back failed ({len(done)} of {n})")
    yield c.done(f"All {n} withdrawn, not in Sent. Done.",
                 f"Withdrew {n} pending invitations sent before {before}; kept the ones to people who viewed my profile "
                 f"since {viewed} or who work at a company I follow.")


@expert("network.v3.group_requests")
def group_requests(c):
    a, b = yield c.lookups((c.site, "approve a group membership request"), (c.site, "decline a group membership request"))
    cards = parse_cards(a) + parse_cards(b)
    approve, decline = _card(cards, "/groups/{}/requests/{}/approve"), _card(cards, "/groups/{}/requests/{}/decline")
    if bool(approve) != bool(decline):
        raise RuntimeError("only one of the two cards was found")
    out = yield c.first(_notes((approve, "approves a membership request"), (decline, "declines a membership request")) + " "
                        + T_HELPER.format(page="home"), 'print(view("/", tag="body"))')
    groups = re.search(r"Groups \[(\S+)\]", out).group(1)
    cos = re.search(r"Companies \[(\S+)\]", out).group(1)
    net = re.search(r"My Network \[(\S+)\]", out).group(1)
    out = yield c.py("Let me look at the groups page.", f'print(view("{groups}"))')
    group = re.search(re.escape(c.p["group"]) + r" \[(\S+)\]", out).group(1)
    out = yield c.py("Read the group page.", f'print(view("{group}"))')
    reqs = re.search(r"Membership requests \[(\S+)\]", out).group(1)
    members = re.search(r"Members \[(\S+)\]", out).group(1)
    inds = re.search(r"company in the (.+) industry", out).group(1).split(" or ")
    r3 = re.search(r"\n(.+)s, (.+)s and (.+)s are admitted only if they are a (1st-degree connection) of yours", out)
    roles, conn = list(r3.groups()[:3]), r3.group(4)
    if not re.search(r"membership question unanswered are declined.\nPeople banned from the group are declined.", out):
        raise RuntimeError("group rules are not as expected")
    out = yield c.py(
        f"Rules:\n1. Admit people who work at a company in the {' or '.join(inds)} industry; {roles[0]}s, {roles[1]}s and "
        f"{roles[2]}s only if a {conn} of mine. 2. Decline unanswered membership question; decline people banned from "
        "the group.\nLet me look at the requests list, the members list, the companies list and the end of My Network.",
        f'print(view("{reqs}")[:600])\nprint(view("{members}")[:400])\nprint(view("{cos}")[:500])\nprint(view("{net}")[-250:])')
    form = re.search(r"FORM (" + reqs + r"/)\d+/approve", out).group(1)
    if not re.search(r"\[(/people/\d+)\] \| .+ at .+ \| .+ \| \d{4}-\d\d-\d\d \|\nFORM " + form + r"\d+/approve .*\nFORM "
                     + form + r"\d+/decline", out):
        raise RuntimeError("request rows are not as expected")
    first = re.findall(r"\[(/people/\d+)\] .+ · connected on", out)[-1]
    if not re.search(r"\[" + members + r"/\d+\] \| .+ \| \w+ \| \w+\n", out) or not re.search(r"\[" + cos + r"/\d+\] \| \w+ \| \d+ \|", out):
        raise RuntimeError("members or companies rows are not as expected")
    out = yield c.py(
        "Requests list has person, headline (role at company), answer, requested date and the approve and decline forms; "
        "members list has name, role, status; companies list has industry; My Network lists my connections.\n"
        "Let me look at one connection's profile, the distinct answers and the distinct member statuses.",
        f'''print(view("{first}")[:300])
print(sorted(set(re.findall(r"\\| ([^|]+) \\| \\d{{4}}-\\d\\d-\\d\\d \\|$", pages("{reqs}"), re.M))))
print(sorted(set(x[3] for x in rows(pages("{members}"), 4))))''')
    blank = re.search(r"'(\([^']*\))'", out).group(1)
    if "'banned'" not in out:
        raise RuntimeError("no banned member status in the members list")
    if conn + " · connected on" not in out:
        raise RuntimeError("the connection's profile does not show the connection")
    out = yield c.py(
        f"A connection's profile shows {conn}; unanswered is {blank}; member status is active or banned.\n"
        "Let me read all pending requests, the banned members by name and the companies' industries, check the profile "
        f"of the {roles[0]}s, {roles[1]}s and {roles[2]}s for the connection, and decide.",
        f'''ind = dict(re.findall(r"^(.+) \\[{cos}/\\d+\\] \\| ([^|]+) \\|", pages("{cos}"), re.M))
banned = re.findall(r"^(.+) \\[{members}/\\d+\\] \\| .+ \\| banned$", pages("{members}"), re.M)
todo = []
for name, uid, role, co, ans, rid in re.findall(r"(.+) \\[/people/(\\d+)\\] \\| ([^|]+?) at ([^|]+) \\| ([^|]+) \\| \\S+ \\|\\nFORM {form}(\\d+)/approve", pages("{reqs}")):
    why = ""
    if name in banned:
        why = "banned"
    elif ans == "{blank}":
        why = "no answer"
    elif ind[co] not in {json.dumps(inds)}:
        why = ind[co]
    elif any(x in role for x in {json.dumps(roles)}) and "{conn}" not in view("/people/" + uid):
        why = "not a connection"
    todo.append([rid, name, "decline" if why else "approve"])
    print(rid, name, "|", role, "at", co, "|", why or "approve")
json.dump(todo, open("todo.json", "w"))
print(len(todo), "requests:", sum(t[2] == "approve" for t in todo), "to approve,", sum(t[2] == "decline" for t in todo), "to decline")''')
    n, na, nd = map(int, re.search(r"(\d+) requests: (\d+) to approve, (\d+) to decline", out).groups())
    if approve:
        (ga, ra), (gd, rd) = _names(approve), _names(decline)
        gid = int(re.search(r"/(\d+)/", form).group(1))
        act = (f'replay("{approve.id}" if act == "approve" else "{decline.id}", {ga}={gid}, {ra}=int(rid))'
               if (ga, ra) == (gd, rd) else
               f'replay("{approve.id}", {ga}={gid}, {ra}=int(rid)) if act == "approve" else '
               f'replay("{decline.id}", {gd}={gid}, {rd}=int(rid))')
        how = f"with cards {approve.id} and {decline.id}"
    else:
        act = f'post("{form}%s/%s" % (rid, act))'
        how = "with the approve and decline forms"
    out = yield c.py(
        f"Now approve the {na} and decline the {nd} requests {how} and verify.",
        f'''todo = json.load(open("todo.json"))
for rid, name, act in todo:
    {act}
left = re.findall(r"{form}(\\d+)/approve", pages("{reqs}"))
member = dict(re.findall(r"^(.+) \\[{members}/\\d+\\] \\| .+ \\| (\\w+)$", pages("{members}"), re.M))
for rid, name, act in todo:
    print(rid, act, "|", "still pending" if rid in left else "not pending", "| member:", member.get(name, "no"))
    if rid in left or (member.get(name) == "active") != (act == "approve"):
        raise RuntimeError(rid + " was not handled as planned")''')
    done = _lines(out)
    bad = [x for x in done if "| not pending |" not in x or x.endswith("member: active") != (x.split()[1] == "approve")]
    if bad or len(done) != n:
        raise RuntimeError(f"group request read-back failed: {bad[:3]} ({len(done)} of {n})")
    yield c.done(f"All {n} answered: {na} approved, member active; {nd} declined, not pending. Done.",
                 f"Answered the {n} pending membership requests of {c.p['group']}: approved {na}, declined {nd}.")


@expert("network.v3.pc_nopoach_hires", browser_first=True)
def pc_nopoach_hires(c):
    lo, hi = (f"2026-{MONTHS.index(c.p[k]) + 1:02d}" for k in ("m1", "m2"))
    yield c.lookup("list hires and the no-poach list")
    home = (yield c.browse("Let me open the home page.", "/"))[-1]
    hiring = link(home, "Hiring")
    page = (yield c.browse("Read the hiring page.", hiring))[-1]
    hires = link(page, "Hires")
    nopoach = link(page, "No-poach list")
    out = yield c.first("Let me read the no-poach list and look at the hires table.",
                     f'print(view("{nopoach}"))\nv = view("{hires}")\nprint(v[:500])\nprint(v[-60:])')
    banned = re.findall(r"^(.+) \[/companies/\d+\]$", out, re.M)
    first = re.search(r"\[(" + hiring + r"/applications/\d+)\] \| .+ \| \w+ \| \d{4}-\d\d-\d\d \|", out).group(1)
    npages = re.search(r"Page 1 of (\d+)", out).group(1)
    if not banned:
        raise RuntimeError("no-poach list is empty")
    out = yield c.py(
        f"No-poach list: {', '.join(banned)}. Hires list has hire (link to the application), posting, level, start date, "
        f"end date, source; {npages} pages. Let me look at one hire's application page and LinkUp profile.",
        f'a = view("{first}")\nprint(a[:300])\nprint(view(re.search(r"\\[(/people/\\d+)\\]", a).group(1))[:400])')
    if not re.search(r"Experience\nTitle \| Company \| From \| To\n", out) or not re.search(r"^.+ \[/people/\d+\]$", out, re.M):
        raise RuntimeError("application or profile page is not as expected")
    out = yield c.py(
        "Application page links the hire's profile; profile has Experience (title, company, from, to). "
        f"Let me get all hires with a start date from {lo} through {hi}, fetch each one's profile and check Experience "
        "against the no-poach list, counting each person once.",
        f"""nopoach = {json.dumps(banned)}
seen, hit, n = {{}}, [], 0
for app, day in re.findall(r"\\[({hiring}/applications/\\d+)\\] \\| .+? \\| \\w+ \\| (\\d{{4}}-\\d\\d-\\d\\d)", pages("{hires}")):
    if not "{lo}" <= day[:7] <= "{hi}":
        continue
    n += 1
    who = re.search(r"(.+) \\[(/people/\\d+)\\]", view(app)).groups()
    if who[1] in seen:
        continue
    seen[who[1]] = sorted({{x[1] for x in rows(view(who[1]), 4) if x[1] in nopoach}})
    if seen[who[1]]:
        hit.append(who[1])
        print(who[1], who[0], "|", day, "|", ", ".join(seen[who[1]]))
print(n, "hires in the window,", len(seen), "people,", len(hit), "worked at a no-poach company")""")
    n = int(re.search(r"(\d+) worked at a no-poach company", out).group(1))
    if len(_lines(out)) != n + 1:
        raise RuntimeError("count line does not match the lines printed")
    yield c.reply("Use the verified count.", str(n))


@expert("network.v3.pc_former_colleagues", browser_first=True)
def pc_former_colleagues(c):
    who = "otw" if "open to work" in c.p["who"] else "new" if "connections" in c.p["who"] else ""
    yield c.lookup("list people and their profiles")
    home = (yield c.browse("Let me open the home page.", "/"))[-1]
    me = link(home, "My profile")
    people = link(home, "People")
    net = link(home, "My Network")
    look = f'print(view("{me}")[:500])\nv = view("{people}")\nprint(v[:300])\nprint(v[-60:])'
    if who == "new":
        out = yield c.first("Let me look at my profile, the people list and the end of My Network.",
                         look + f'\nprint(view("{net}")[-250:])')
        first = re.findall(r"\[(/people/\d+)\] .+ · connected on", out)[-1]
    else:
        out = yield c.first("Let me look at my profile and the people list.", look)
        first = re.search(r"\[(/people/\d+)\] .+ at .+ · ", out).group(1)
    mine = [x for x in re.findall(r"^.+ \| (.+) \| (\d{4}-\d\d-\d\d) \| (\d{4}-\d\d-\d\d)$", out, re.M) if x[0] in c.p["scope"]]
    npages, total = re.search(r"Page 1 of (\d+) \((\d+) results\)", out).groups()
    if not mine or any(x[0] not in c.p["scope"] for x in mine):
        raise RuntimeError("my previous employers are not on my profile")
    dates = "; ".join(f"{co} {a} to {b}" for co, a, b in mine)
    out = yield c.py(f"My dates: {dates}. People list has {total} people on {npages} pages. Let me look at one "
                     + ("connection's profile." if who == "new" else "profile."), f'print(view("{first}")[:400])')
    if not re.search(r"Experience\nTitle \| Company \| From \| To\n.+ \| .+ \| \d{4}-\d\d-\d\d \| (present|\d{4}-\d\d-\d\d)\n", out):
        raise RuntimeError("profile page is not as expected")
    if who == "new":
        conn = re.search(r"Open to work: \w+\n(1st-degree connection) · ", out).group(1)
        has, cond, what = f"the connection state ({conn}) and Experience", f' and "{conn}" not in v', " who are not connections"
    elif who == "otw":
        otw = re.search(r"(Open to work: )(Yes|No)\n", out).group(1)
        has, cond, what = "Open to work (Yes or No) and Experience", f' and "{otw}Yes" in v', " who are open to work"
    else:
        has, cond, what = "Experience (title, company, from, to)", "", ""
    out = yield c.py(
        f"Profile has {has}. Let me fetch every profile and count the people{what} with a stint at the same company "
        "that overlaps my dates, each person once.",
        f"""mine = {json.dumps({co: [a, b] for co, a, b in mine})}
people = re.findall(r"^(.+) \\[(/people/\\d+)\\]", pages("{people}"), re.M)
hit = []
for name, who in people:
    v = view(who).replace("present", "9999-12-31")
    cos = sorted({{x[1] for x in rows(v, 4) if x[1] in mine and x[2] <= mine[x[1]][1] and mine[x[1]][0] <= x[3]}})
    if cos{cond}:
        hit.append(who)
        print(who, name, "|", ", ".join(cos))
print(len(people), "profiles,", len(hit), "colleagues")""")
    seen, n = map(int, re.search(r"(\d+) profiles, (\d+) colleagues", out).groups())
    if len(_lines(out)) != n + 1 or seen != int(total):
        raise RuntimeError(f"count line does not match: {seen} of {total} profiles, {len(_lines(out)) - 1} lines for {n}")
    yield c.reply("Use the verified count.", str(n))
