"""v3 hard candidates: cross-site. See ops/audit/tasks/HARD_BRIEF.md and ops/audit/tasks/v3-cross.md.

Every template needs facts from two or three sites (extra_sites). No site code is edited: the joins come from the v2
(and, once landed, v3) seeded data of each site, all of which depend only on the seed, so they are consistent per seed:
  - the same person on two sites, matched by full name (the intents say so): shop customers, Forge accounts, LinkUp
    profiles and personal mail senders draw names from one list, so each seed has 5-25 people on two sites, next to
    look-alikes (same first or last name), LinkUp Contacts that are not profiles, and Forge look-alike accounts;
  - dates (Forge milestone due dates vs LinkUp events, shop order dates vs return requests);
  - the LinkUp one-time codes that mail and network already share (network.seed.security_mail).
Writes go to the episode's main site (task.site), except in the three-site template. Reads that decide the targets are
spread over list pages, detail pages and the other site, and the sites have no JSON list APIs (lists are HTML), so an
API-scripting agent has to scrape and join two sites' paginated HTML.

The samplers receive only the main site's rows; the other sites' rows of the same seed come from sites.server's seed
cache (_seed_of), which is where generate._sample got `d` from.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from datetime import date, timedelta

from ...sites import server
from ...sites.network.seed import PURPOSES
from ...sites.server import site_data
from ..oracle import SUBMIT_OK, button
from ..v2 import ENDPOINTS as ENDPOINTS_V2, V3, A, G, W, _and, _codes, _ids, _project_nav, _reg, _v2, _verify_steps

V3_CROSS: dict[str, dict] = {}  # template id -> {"levers", "ideal_turns", "plan"} (docs and tests)
TODAY = "2026-12-04"


# ------------------------------------------------------------------------------------------------ data access
def _seed_of(d) -> tuple[int, int]:
    """(seed, version) of a seeded data dict handed to a sampler (the object site_data cached)."""
    for (_, seed, ver), (data, _) in list(server._seed_cache.items()):
        if data is d:
            return seed, ver
    raise RuntimeError("cross-site sampler got data that is not a cached site_data() result")


def _other(d, site: str) -> dict:
    seed, ver = _seed_of(d)
    return site_data(site, seed, ver)


def _net_people(n) -> dict[str, dict]:
    """LinkUp profiles by full name (names are unique on LinkUp), without you (id 1)."""
    return {u["name"]: u for u in n["users"] if u["id"] != 1}


def _role(u) -> str:
    return u["headline"].split(" at ")[0]


def _net_state(n):
    """(connected ids, {from_id: request id} of invitations to you, ids you have invited), pending only."""
    reqs = _ids(n["conn_requests"])
    conn = {c["b"] for c in n["connections"] if c["a"] == 1} | {c["a"] for c in n["connections"] if c["b"] == 1}
    inc = {x["from_id"]: x["id"] for x in reqs if x["to_id"] == 1 and x["status"] == "pending"}
    out = {x["to_id"] for x in reqs if x["from_id"] == 1 and x["status"] == "pending"}
    return conn, inc, out


def _reach(people, n, note=None):
    """Per person (dicts with id, name): connected -> "message", invited you -> "accept", you invited -> "skip",
    else "invite"."""
    conn, inc, out = _net_state(n)
    res = []
    for u in people:
        st = "message" if u["id"] in conn else "accept" if u["id"] in inc else "skip" if u["id"] in out else "invite"
        x = {"id": u["id"], "name": u["name"], "action": st}
        if st == "accept":
            x["request_id"] = inc[u["id"]]
        if note:
            x["text"] = note.format(first=u["name"].split()[0])
        res.append(x)
    return res


def _free(n, people, prefer=(), avoid=()):
    """The id of a LinkUp person you could invite (not connected, no pending invitation), preferring names in `prefer`
    (the look-alikes of a task: an earlier sender, a member of another project), never one in `avoid`."""
    conn, inc, out = _net_state(n)
    busy = conn | set(inc) | out | {1}
    for pool in (sorted(prefer), sorted(people)):
        for x in pool:
            if x in people and x not in avoid and people[x]["id"] not in busy:
                return people[x]["id"]
    raise IndexError("nobody to invite")


def _reach_spec(xs, invite_note=True, message=False):
    want, adds = [], []
    for x in xs:
        if x["action"] == "accept":
            want.append(W("conn_requests", x["request_id"], {"status": "accepted"}))
            adds.append(A("connections", {"a": 1, "b": x["id"]}))
        elif x["action"] == "invite":
            adds.append(A("conn_requests", {"from_id": 1, "to_id": x["id"], "status": "pending",
                                            **({"note": x["text"]} if invite_note else {})}))
        elif x["action"] == "message" and message:
            adds.append(A("messages", {"from_id": 1, "to_id": x["id"], "body": x["text"]}))
    return want, adds


def _reach_steps(xs, message=False):
    from ..oracle import q
    steps = []
    for x in xs:
        if x["action"] == "accept":
            steps += [("goto", "/network"), ("click", f"button[aria-label={q('Accept invitation from ' + x['name'])}]"), SUBMIT_OK]
        elif x["action"] == "invite":
            steps += [("goto", f"/people/{x['id']}"), ("tap", "#connect-btn"), ("fill", "#note", x.get("text", "")),
                      ("api", "#send-invite")]
        elif x["action"] == "message" and message:
            steps += [("goto", f"/people/{x['id']}"), ("click", "#message-link"), ("fill", "textarea[name=body]", x["text"]),
                      ("click", button("Send")), SUBMIT_OK]
    return steps


def _spend(s, statuses=("complete",)) -> Counter:
    out = Counter()
    for o in s["orders"]:
        if o["status"] in statuses:
            out[o["customer_id"]] += o["total"]
    return out


def _my_projects(f, roles=("Owner", "Maintainer")) -> list[dict]:
    """Forge projects where you (id 1) hold one of `roles`, by id."""
    mine = {m["project_id"] for m in f["members"] if m["user_id"] == 1 and m["role"] in roles}
    return [p for p in f["projects"] if p["id"] in mine]


def _active_ms(f) -> list[dict]:
    """Forge milestones that are not closed (v3 DBs have a state column; v2 rows count as active)."""
    return [m for m in f["milestones"] if m.get("state", "active") == "active"]


def _forge_names(f) -> Counter:
    return Counter(u["name"] for u in f["users"] if u["id"] != 1)


def _money(x: float) -> str:
    return f"${x:,.2f}"


def _pick(r, cands, key=lambda c: 0, slack=0):
    """A random candidate among those whose key (how many soft wishes a candidate misses) is at most the lowest + slack."""
    if not cands:
        raise IndexError("no candidate")
    best = min(key(c) for c in cands)
    return r.choice([c for c in cands if key(c) <= best + slack])


def _off(n: int, lo: int, hi: int) -> int:
    """How far a target count lies outside the scaled range [lo, hi] (0 inside). Samplers weigh it heavily, so an
    instance falls back to the nearest size only on seeds whose data cannot reach the range."""
    return max(lo - n, n - hi, 0)


def _c5(n: int) -> int:
    """Turns to read n detail pages in a browser (5 per turn), as the B counts of the site modules."""
    return -(-n // 5)


def _meta(tid, levers, ideal, plan):
    V3_CROSS[tid] = {"levers": levers, "ideal_turns": ideal, "plan": plan}
    V3[tid].update(ideal_turns=ideal, plan=plan, tier="v3")


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _on(day: str) -> str:
    x = _d(day)
    return f"{x:%B} {x.day}, {x.year}"


# ============================================================================================ 1. CRM import
CRM_GROUPS = [("General",), ("Wholesale",), ("Retailer",), ("Wholesale", "Retailer")]


@_v2("cross.v3.crm_import_customers", "mutate", "train", "own (v3 cross-site: shop customers -> LinkUp contacts)",
     "Add to my LinkUp contacts every {grp} customer of my shop whose completed orders add up to more than {amount} (order grand totals; refunds are not deducted). "
     'Use their shop email, tag them "customer", and fill in Company from their LinkUp profile (match by full name; leave '
     "Company blank if they have no LinkUp profile). Skip anyone who is already in my contacts.", "/", 92,
     extra_sites=("shop",), targets="15-30 new contacts; qualifying customers already in Contacts; LinkUp company or blank",
     site="network", version=3)
def _(d, r, feasible):
    s = _other(d, "shop")
    people, have = _net_people(d), {c["name"] for c in d["contacts"] if c["owner_id"] == 1}
    spend = _spend(s)
    cust = {c["id"]: c for c in s["customers"]}
    spenders = Counter(c["name"] for c in s["customers"] if spend[c["id"]] > 0)
    cands = []
    for grps in CRM_GROUPS:
        tot = sorted((spend[c["id"]], c["id"]) for c in s["customers"] if c["grp"] in grps and spend[c["id"]] > 0)
        for amt in range(200, 3000, 50):
            sel = [cust[i] for v, i in tot if v > amt]
            if any(abs(v - amt) < 10 for v, _ in tot):  # no customer right at the line
                continue
            if any(spenders[c["name"]] > 1 for c in sel):  # a duplicate account with spend too: which email is meant?
                continue
            new = [c for c in sel if c["name"] not in have]
            on = [c for c in new if c["name"] in people]
            if 3 <= len(new) <= 34:
                cands.append((grps, amt, new, 10 * _off(len(new), 15, 30) + (len(new) == len(sel)) + (not on)
                              + (len(on) == len(new))))
    grps, amt, new, _ = _pick(r, cands, key=lambda c: c[3], slack=1)
    rows = [{"name": c["name"], "email": c["email"], "company": people[c["name"]]["company"] if c["name"] in people else None}
            for c in new]
    skipped = [c["name"] for c in s["customers"] if c["grp"] in grps and spend[c["id"]] > amt and c["name"] in have]
    near = next((c for c in s["customers"] if c["name"] not in have and spend[c["id"]] <= amt
                 and (c["grp"] in grps or spend[c["id"]] > amt)), s["customers"][0])
    return {"grp": " or ".join(grps), "amount": _money(amt), "contacts": rows, "skipped": skipped,
            "_g": G(True, adds=[A("contacts", {"owner_id": 1, "name": x["name"], "email": x["email"], "company": x["company"],
                                              "tag": "customer"}) for x in rows],
                    distractor=[None, "contacts", 999999, {"owner_id": 1, "name": near["name"], "email": near["email"],
                                                           "company": "", "tag": "customer"}])}


def _crm_oracle(p):
    return [st for x in p["contacts"] for st in (
        ("goto", "/contacts/new"), ("fill", "input[name=name]", x["name"]), ("fill", "input[name=email]", x["email"]),
        ("fill", "input[name=company]", x["company"] or ""), ("select", "select[name=tag]", "customer"),
        ("click", button("Save contact")), SUBMIT_OK)]


_reg("cross.v3.crm_import_customers", _crm_oracle)
_meta("cross.v3.crm_import_customers", "H2 H3 H6", 7,
      "lookup; script: shop customers by group + completed-order totals (all pages); script: LinkUp Contacts + a people "
      "search per candidate (company); script: replay the contact create per customer (15-30); verify; done")


# ===================================================================================== 2. Forge <- LinkUp roles
NON_ENG = ["Recruiter", "Sales Lead", "Marketing Manager", "Account Executive", "Designer", "Product Manager", "Founder"]
ENG = ["Software Engineer", "Engineering Manager", "Data Scientist"]
TECH_ROLES = ["Software Engineer", "Engineering Manager", "Data Scientist", "Founding Engineer", "CTO", "Product Manager",
              "Designer", "CPO"]


def _rolesets(roles):
    return [(a, b) for i, a in enumerate(roles) for b in roles[i + 1:]]


def _triples(roles):
    return [(a, b, c) for i, a in enumerate(roles) for j, b in enumerate(roles[i + 1:], i + 1) for c in roles[j + 1:]]


@_v2("cross.v3.forge_invite_by_role", "mutate", "train", "own (v3 cross-site: LinkUp headlines -> Forge membership)",
     "Add every Forge user whose LinkUp profile (same full name) has the current role (headline) {roles} to each of the Forge "
     "projects {projects} as Developer (skip blocked accounts). Anyone who is already a member of one of those projects keeps "
     "their current role there.", "/", 52,
     extra_sites=("network",), targets="8-20 new memberships over 2-3 projects (Forge has only 10-20 users with a LinkUp "
                                       "profile); qualifying members already in a project keep their role",
     site="forge", version=3)
def _(d, r, feasible):
    n = _other(d, "network")
    people, accounts = _net_people(n), _forge_names(d)
    users = [u for u in d["users"] if u["id"] != 1 and u["name"] in people and u.get("state", "active") != "blocked"]
    roles = sorted(set(ENG + NON_ENG) | {_role(people[u["name"]]) for u in users})
    mine = _my_projects(d)
    mem = {(m["project_id"], m["user_id"]) for m in d["members"]}
    cands = []
    for rs in _rolesets(roles) + _triples(roles):
        q = [u for u in users if _role(people[u["name"]]) in rs]
        if not q or any(accounts[u["name"]] > 1 for u in q):  # a name with two Forge accounts: which one is meant is unclear
            continue
        for _ in range(8):
            ps = sorted(r.sample(mine, r.choice([2, 3])), key=lambda p: p["id"])
            new = [(p, u) for p in ps for u in q if (p["id"], u["id"]) not in mem]
            kept = [(p, u) for p in ps for u in q if (p["id"], u["id"]) in mem]
            if new:
                cands.append((ps, rs, new, kept, 10 * _off(len(new), 10, 20) + (not kept) + (len(rs) > 2)))
            elif len(rs) == 2:  # nobody to add (natural on a few seeds): done, no write
                cands.append((ps, rs, new, kept, 1000))
    ps, rs, new, kept, _ = _pick(r, cands, key=lambda c: c[4])
    rs = list(rs)
    r.shuffle(rs)
    groups = [[p["name"], p["id"], [u["username"] for q, u in new if q is p]] for p in ps]
    hit = {u["id"] for _, u in new + kept}
    outside = next((u for u in users if u["id"] not in hit and (ps[0]["id"], u["id"]) not in mem), d["users"][1])
    names = [p["name"] for p in ps]
    return {"roles": " or ".join(rs), "role_list": rs, "projects": _and(names), "project_names": names,
            "groups": [g for g in groups if g[2]], "kept": [[p["name"], u["username"]] for p, u in kept],
            "_g": G(bool(new), [W("members", [p["id"], u["id"]], {"role": "Developer"}) for p, u in new],
                    distractor=[None, "members", [ps[0]["id"], outside["id"]], {"role": "Developer"}],
                    why=f"no Forge user outside {_and(names)} has the role {' or '.join(rs)} on LinkUp")}


def _members_steps(name, usernames, role):
    return [*_project_nav(name, "members"),
            *[st for u in usernames for st in (("fill", "input[name=username]", u), ("select", "select[name=access_level]", role),
                                               ("click", button("Invite")), SUBMIT_OK)]]


_reg("cross.v3.forge_invite_by_role", lambda p: [st for name, _, us in p["groups"] for st in _members_steps(name, us, "Developer")])
_meta("cross.v3.forge_invite_by_role", "H2 H3 H6", 7,
      "lookup; Forge users pages (names) + each project's members; LinkUp people search per role (or per name); one "
      "member replay per new membership (script); done")


# ===================================================================================== 3. LinkUp <- Forge team
TEAM_NOTES = ["Hi {first}, great working with you on Forge!", "Hi {first}, let's connect here too - we share a Forge project.",
              "Hello {first}, connecting with my Forge teammates on LinkUp."]


@_v2("cross.v3.connect_forge_team", "mutate", "test", "own (v3 cross-site: Forge project members -> LinkUp)",
     "Connect on LinkUp with the other members of my Forge projects {projects} (match people by full name; skip anyone "
     "without a LinkUp profile). If someone already invited me, accept their invitation; send everyone else I'm not yet "
     'connected with and haven\'t already invited a request with the note "{note_tpl}", with their first name filled in.',
     "/", 44, extra_sites=("forge",), targets="3-9 invitations/acceptances over 3-6 projects (Forge has only 10-20 users with "
                                             "a LinkUp profile); connected and already-invited people skipped",
     site="network", version=3)
def _(d, r, feasible):
    f = _other(d, "forge")
    people = _net_people(d)
    fusers = {u["id"]: u for u in f["users"]}
    mine = _my_projects(f)
    tpl = r.choice(TEAM_NOTES)
    cands = []
    for k in (3, 4, 5, 6):  # scale: as many teammates as the Forge data has (10-20 Forge users have a LinkUp profile)
        for _ in range(30):
            ps = sorted(r.sample(mine, k), key=lambda p: p["id"])
            names = sorted({fusers[m["user_id"]]["name"] for m in f["members"]
                            if m["project_id"] in {p["id"] for p in ps} and m["user_id"] != 1} & set(people))
            xs = _reach([people[x] for x in names], d, tpl)
            act = [x for x in xs if x["action"] in ("invite", "accept")]
            if 1 <= len(act) <= 12:
                miss = (not any(x["action"] == "accept" for x in xs)) + (len(act) == len(xs)) + 3 * _off(len(act), 6, 12)
                cands.append((tuple(p["id"] for p in ps), [p["name"] for p in ps], xs, miss))
    pids, pnames, xs, _ = _pick(r, cands, key=lambda c: c[3])
    want, adds = _reach_spec(xs)
    others = {fusers[m["user_id"]]["name"] for m in f["members"] if m["project_id"] not in pids and m["user_id"] != 1}
    skip = [_free(d, people, others, {x["name"] for x in xs})]
    return {"projects": _and(pnames), "project_names": pnames, "note_tpl": tpl.format(first="<first name>"), "people": xs,
            "_g": G(True, want, adds, distractor=[None, "conn_requests", 999999, {"from_id": 1, "to_id": skip[0], "note": "",
                                                                                  "status": "pending", "created": TODAY}])}


_reg("cross.v3.connect_forge_team", lambda p: _reach_steps(p["people"]))
_meta("cross.v3.connect_forge_team", "H3 H5 H6", 6,
      "lookup; each project's Forge members page; LinkUp My Network (invitations) + one people search per member "
      "(profile state); one accept or invite replay per person; done")


# ===================================================================================== 4. LinkUp <- mail senders
@_v2("cross.v3.connect_mail_friends", "mutate", "train", "own (v3 cross-site: personal mail senders -> LinkUp)",
     "Connect on LinkUp with everyone who has emailed me since {since} from a personal @mailbox.io address or from a "
     "{company} work address (@{domain}) (inbox and archived mail; match people by full name and skip anyone without a "
     "LinkUp profile). Accept the invitation of anyone who already invited me; send a connection request to everyone else, "
     "except people I'm already connected with or have already invited.", "/", 72, extra_sites=("mail",),
     targets="9-18 invitations/acceptances (friends and coworkers); earlier senders, other personal domains, the LinkUp "
             "code mail that names a mailbox.io address, connected and already-invited people as traps",
     site="network", version=3)
def _(d, r, feasible):
    m = _other(d, "mail")
    people = _net_people(d)
    mine = {u["email"] for u in m["users"]}  # my own address is a mailbox.io one too: my sent mail is not "emailed me"
    dom = next(x["value"] for x in m["settings"] if x["key"] == "company_domain")  # my employer's mail domain
    company = next(c["company"] for c in m["contacts"] if c["email"].endswith("@" + dom) and c["company"])
    msgs = [x for x in m["messages"] if x["sender_email"].split("@")[-1] in ("mailbox.io", dom)
            and x["sender_email"] not in mine and x["folder"] in ("inbox", "archive")]
    days = sorted({x["received"][:10] for x in msgs})
    cands = []
    for cut in days[1:]:  # "since <day>" includes that day: a sender on the cut day itself is a target (edge case)
        late = sorted({x["sender_name"] for x in msgs if x["received"][:10] >= cut} & set(people))
        early = sorted({x["sender_name"] for x in msgs if x["received"][:10] < cut} & set(people) - set(late))
        xs = _reach([people[x] for x in late], d)
        act = [x for x in xs if x["action"] in ("invite", "accept")]
        if 1 <= len(act) <= 20:
            cands.append((cut, xs, (not early) + (len(act) == len(xs)) + (not any(x["action"] == "accept" for x in xs))
                          + 3 * _off(len(act), 9, 18)))
    cut, xs, _ = _pick(r, cands, key=lambda c: c[2], slack=3)
    want, adds = _reach_spec(xs, invite_note=False)
    early = {x["sender_name"] for x in msgs if x["received"][:10] < cut}
    other = _free(d, people, early, {x["name"] for x in xs})
    return {"since": _on(cut), "since_day": cut, "people": xs, "company": company, "domain": dom,
            "_g": G(True, want, adds, distractor=[None, "conn_requests", 999999, {
                "from_id": 1, "to_id": other, "note": "", "status": "pending", "created": TODAY}])}


_reg("cross.v3.connect_mail_friends", lambda p: _reach_steps(p["people"]))
_meta("cross.v3.connect_mail_friends", "H2 H3 H5 H6", 7,
      "lookup; script: mail searches for mailbox.io and the work domain in inbox and archive (dates); script: LinkUp My "
      "Network + Sent invitations + a profile per sender; script: accept or invite replay per person; verify; done")


# ===================================================================================== 5. Forge <- shop returns
@_v2("cross.v3.returns_to_issues", "mutate", "train", "own (v3 cross-site: shop return requests -> Forge issues)",
     "Track our refund backlog in Forge: for every approved return request on a shop order placed on or after {since} "
     "that should be refunded now under the shop's refund policy but has not been refunded yet, open an issue in the "
     'Forge project {project} titled "Refund R<return number>: <product name>" in the {milestone} milestone.', "/", 14,
     extra_sites=("shop",), targets="3-7 new issues; refunded returns (credit memo on the order), returns that wait "
                                    "(order not complete), pending/rejected requests and older orders as traps (order "
                                    "dates, status and memos only on order pages)", site="forge", version=3)
def _(d, r, feasible):
    s = _other(d, "shop")
    orders = {o["id"]: o for o in s["orders"]}
    pname = {p["id"]: p["name"] for p in s["products"]}
    memo = {m["id"]: m["order_id"] for m in s.get("creditmemos", [])}
    refunded = {(memo[i["memo_id"]], i["product_id"]) for i in s.get("creditmemo_items", [])}
    appr = [x for x in s["returns"] if x["status"] == "approved"]
    due = [x for x in appr if orders[x["order_id"]]["status"] == "complete" and (x["order_id"], x["product_id"]) not in refunded]
    cands = []
    for x in due:
        cut = str(_d(orders[x["order_id"]]["created"]) + timedelta(days=1))
        if any(orders[y["order_id"]]["created"] == cut for y in s["returns"]):
            continue
        sel = [y for y in due if orders[y["order_id"]]["created"] >= cut]
        late = [y for y in appr if y not in due and orders[y["order_id"]]["created"] >= cut]  # refunded or waiting
        if 3 <= len(sel) <= 7:
            cands.append((cut, sel, (len(late) < 2) + (len(due) == len(sel))))
    cut, sel, _ = _pick(r, cands, key=lambda c: c[2])
    ps = [p for p in _my_projects(d) if any(m["project_id"] == p["id"] for m in _active_ms(d))]
    p = r.choice(ps)
    ms = r.choice([m for m in _active_ms(d) if m["project_id"] == p["id"]])
    titles = [f"Refund R{x['id']}: {pname[x['product_id']]}" for x in sorted(sel, key=lambda x: x["id"])]
    look = [y for y in appr if y not in due and orders[y["order_id"]]["created"] >= cut] or [y for y in appr if y not in sel]
    trap = f"Refund R{look[0]['id']}: {pname[look[0]['product_id']]}"  # refunded already or waiting (order not complete)
    return {"since": _on(cut), "since_day": cut, "project": p["name"], "project_id": p["id"],
            "milestone": ms["title"], "milestone_id": ms["id"], "titles": titles,
            "_g": G(True, adds=[A("issues", {"project_id": p["id"], "title": t, "state": "open", "author_id": 1,
                                             "milestone_id": ms["id"]}) for t in titles],
                    distractor=[None, "issues", 999999, {"project_id": p["id"], "number": 999, "title": trap, "state": "open",
                                                         "author_id": 1, "milestone_id": ms["id"]}])}


_reg("cross.v3.returns_to_issues", lambda p: [st for t in p["titles"] for st in (
    ("goto", f"/projects/{p['project_id']}/issues/new"), ("fill", "input[name=title]", t),
    ("select", "select[name=milestone_id]", str(p["milestone_id"])), ("click", button("Create issue")), SUBMIT_OK)])
_meta("cross.v3.returns_to_issues", "H2 H3 H4 H6", 6,
      "lookup; shop refund policy; shop returns filtered by approved (all pages); each candidate's order page (order "
      "date, status, credit memos); the Forge project's new-issue form (milestone id); one issue replay per return; done")


# ================================================================================== 6. forum <- Forge schedule
@_v2("cross.v3.release_schedule_post", "mutate", "test", "own (v3 cross-site: Forge milestones -> forum post)",
     'Share the release schedule in the {forum} forum: a post titled "{title}" whose body has one line per active milestone of '
     "the Forge projects I own or maintain that is due before {before}, soonest first (same day: by project name, then milestone), each line written "
     'as "<project> / <milestone>: <due date> (<n> open)", where <n> is the number of open issues in that milestone and '
     "the due date is YYYY-MM-DD.", "/", 28, extra_sites=("forge",),
     targets="1 post of 15-25 lines (one open-issue count per milestone); later and closed milestones and closed issues "
             "(the Milestones tab counts all issues) as traps", site="forum", version=3)
def _(d, r, feasible):
    f = _other(d, "forge")
    own = {p["id"]: p["name"] for p in _my_projects(f)}
    ms = sorted((m for m in _active_ms(f) if m["project_id"] in own), key=lambda m: (m["due_date"], own[m["project_id"]], m["title"]))
    open_n = Counter(i["milestone_id"] for i in f["issues"] if i["state"] == "open" and i["milestone_id"])
    cands = []
    for k in range(3, min(25, len(ms) - 1) + 1):
        if ms[k - 1]["due_date"] != ms[k]["due_date"]:
            cut = str(_d(ms[k - 1]["due_date"]) + timedelta(days=1))
            if cut <= ms[k]["due_date"]:
                cands.append((k, cut))
    k, cut = _pick(r, cands, key=lambda c: _off(c[0], 15, 25))
    lines = [f"{own[m['project_id']]} / {m['title']}: {m['due_date']} ({open_n[m['id']]} open)" for m in ms[:k]]
    fo = r.choice(d["forums"])
    title = f"Release schedule update #{r.randint(10, 99)}"
    return {"forum": fo["name"], "forum_id": fo["id"], "title": title, "before": _on(cut), "before_day": cut, "lines": lines,
            "_g": G(True, adds=[A("posts", {"forum_id": fo["id"], "author_id": 1, "title": title, "body": "\n".join(lines)})],
                    side_add=[A("votes", {"user_id": 1, "post_id": "@new:posts", "value": 1})],
                    distractor=[None, "posts", 1, {"title": title}])}


def _post_steps(forum_id, title, body):
    return [("goto", "/submit"), ("select", "select[name=forum_id]", str(forum_id)), ("fill", "input[name=title]", title),
            ("fill", "textarea[name=body]", body), ("click", button("Create submission")), SUBMIT_OK]


_reg("cross.v3.release_schedule_post", lambda p: _post_steps(p["forum_id"], p["title"], "\n".join(p["lines"])))
_meta("cross.v3.release_schedule_post", "H2 H3 H6", 6,
      "lookup; script: Forge projects you own or maintain + their milestones; script: the open issues per milestone "
      "(issue list filtered by milestone and state, 15-25 milestones); one submit replay; done")


# ================================================================================ 7. LinkUp <- shop pending orders
OUTREACH_MSGS = ["Hi {first}, thanks for your Luma Shop order! It ships soon.",
                 "Hi {first}, your Luma Shop order is being prepared - thank you!",
                 "Hello {first}, thanks for ordering from Luma Shop. We'll let you know when it ships."]


@_v2("cross.v3.customer_outreach", "mutate", "train", "own (v3 cross-site: shop pending orders -> LinkUp outreach)",
     "Reach out on LinkUp to every shop customer with {which} order placed on or after {since} (match by full name; skip "
     'customers without a LinkUp profile): if we are connected, message them "{msg_tpl}"; if they invited me, accept the '
     "invitation; otherwise send a connection request with that text as the note. Leave alone anyone I've already invited. "
     "Fill in each person's first name.", "/", 84, extra_sites=("shop",),
     targets="12-24 messages/acceptances/invitations (three different writes by connection state)", site="network", version=3)
def _(d, r, feasible):
    s = _other(d, "shop")
    people = _net_people(d)
    cust = {c["id"]: c for c in s["customers"]}
    tpl = r.choice(OUTREACH_MSGS)
    cands = []
    for which, sts in (("a pending", ("pending",)), ("an open (pending or processing)", ("pending", "processing"))):
        pend = [o for o in s["orders"] if o["status"] in sts]
        for o in pend:
            cut = str(_d(o["created"]) + timedelta(days=1))
            if any(x["created"] == cut for x in pend):
                continue
            names = sorted({cust[x["customer_id"]]["name"] for x in pend if x["created"] >= cut} & set(people))
            xs = _reach([people[x] for x in names], d, tpl)
            act = [x for x in xs if x["action"] != "skip"]
            if 2 <= len(act) <= 26:
                kinds = {x["action"] for x in act}
                cands.append((which, cut, xs, 3 - len(kinds) + 3 * _off(len(act), 12, 24)))
    which, cut, xs, _ = _pick(r, cands, key=lambda c: c[3])
    want, adds = _reach_spec(xs, message=True)
    return {"which": which, "since": _on(cut), "since_day": cut, "msg_tpl": tpl.format(first="<first name>"), "people": xs,
            "_g": G(True, want, adds, distractor=[None, "conn_requests", 999999, {
                "from_id": 1, "to_id": _free(d, people, {c["name"] for c in s["customers"]}, {x["name"] for x in xs}),
                "note": tpl.format(first="there"), "status": "pending", "created": TODAY}])}


_reg("cross.v3.customer_outreach", lambda p: _reach_steps(p["people"], message=True))
_meta("cross.v3.customer_outreach", "H2 H3 H5 H6", 7,
      "lookup; script: shop orders filtered by status (dates, customers; all pages); script: LinkUp My Network + Sent "
      "invitations + a people search per customer; script: message, accept or invite replay per person; verify; done")


# ============================================================================== 8. LinkUp RSVPs <- Forge milestones
@_v2("cross.v3.rsvp_release_clash", "mutate", "train", "own (v3 cross-site: Forge milestone dates -> LinkUp RSVPs)",
     "I'll be heads-down around the releases of my Forge projects {projects}. For every LinkUp event I'm attending or "
     "interested in that is within {k} days of the due date of one of their active milestones (before or after), change my RSVP to "
     "\"Can't go\". Leave my other RSVPs alone.", "/", 12, extra_sites=("forge",),
     targets="2-5 RSVP changes; events in the window you have not RSVPed to and your RSVPs outside it as traps",
     site="network", version=3)
def _(d, r, feasible):
    f = _other(d, "forge")
    ev = {e["id"]: e for e in d["events"]}
    mine = {x["event_id"]: x["status"] for x in d["rsvps"] if x["user_id"] == 1}
    projs = [p for p in _my_projects(f) if any(m["project_id"] == p["id"] for m in _active_ms(f))]
    cands = []
    for k in (2, 3, 4, 5, 7):
        for _ in range(25):
            ps = sorted(r.sample(projs, r.choice([2, 3])), key=lambda p: p["id"])
            dues = [_d(m["due_date"]) for m in _active_ms(f) if m["project_id"] in {p["id"] for p in ps}]

            def near(e):
                return any(abs((_d(e["date"]) - x).days) <= k for x in dues)
            if any(abs((_d(e["date"]) - x).days) == k + 1 for e in ev.values() for x in dues if e["id"] in mine):
                continue  # no RSVP of yours one day outside the window
            sel = [i for i in sorted(mine) if mine[i] in ("going", "interested") and near(ev[i])]
            trap = [e for e in ev.values() if e["id"] not in mine and near(e)]
            if 2 <= len(sel) <= 5:
                cands.append((k, ps, sel, (not trap) + (len(sel) == len(mine))))
    k, ps, sel, _ = _pick(r, cands, key=lambda c: c[3])
    other = next(i for i in sorted(ev) if i not in sel)
    return {"projects": _and(p["name"] for p in ps), "project_names": [p["name"] for p in ps], "k": k, "event_ids": sel,
            "_g": G(True, [W("rsvps", [i, 1], {"status": "not_going"}) for i in sel],
                    distractor=[None, "rsvps", [other, 1], {"status": "not_going"}])}


_reg("cross.v3.rsvp_release_clash", lambda p: [st for i in p["event_ids"] for st in (
    ("goto", f"/events/{i}"), ("api", "#rsvp-not_going"))])
_meta("cross.v3.rsvp_release_clash", "H3 H6", 5,
      "lookup; each project's Forge milestones (due dates); LinkUp events pages + the pages of events near a due date "
      "(your RSVP); one RSVP replay per event; done")


# ================================================================================ 9. shop comments <- LinkUp companies
@_v2("cross.v3.b2b_order_comments", "mutate", "train", "own (v3 cross-site: LinkUp profiles -> shop order comments)",
     "Tag the B2B orders: for every {status} order placed on or after {since} by a customer who has a LinkUp profile "
     "(same full name; people who are only in my LinkUp Contacts don't count), add the order comment "
     '"B2B: <their company on LinkUp>".', "/admin", 84, extra_sites=("network",),
     targets="15-30 order comments; customers only in LinkUp Contacts, other statuses and older orders as traps",
     site="shop", version=3)
def _(d, r, feasible):
    n = _other(d, "network")
    people = _net_people(n)
    contacts = {c["name"] for c in n["contacts"]}
    cust = {c["id"]: c for c in d["customers"]}
    cands = []
    for status, sts in (("pending", ("pending",)), ("processing", ("processing",)),
                        ("open (pending or processing)", ("pending", "processing"))):
        os = [o for o in d["orders"] if o["status"] in sts]
        for o in os:
            cut = str(_d(o["created"]) + timedelta(days=1))
            if any(x["created"] == cut for x in os):
                continue
            sel = [x for x in os if x["created"] >= cut and cust[x["customer_id"]]["name"] in people]
            trap = [x for x in os if x["created"] >= cut and cust[x["customer_id"]]["name"] in contacts]
            if 3 <= len(sel) <= 32:
                cands.append((status, cut, sel, (not trap) + 10 * _off(len(sel), 15, 30)))
    status, cut, sel, _ = _pick(r, cands, key=lambda c: c[3])
    rows = [{"order_id": o["id"], "body": f"B2B: {people[cust[o['customer_id']]['name']]['company']}"}
            for o in sorted(sel, key=lambda o: o["id"])]
    return {"status": status, "since": _on(cut), "since_day": cut, "comments": rows,
            "_g": G(True, adds=[A("order_comments", x) for x in rows],
                    distractor=[None, "order_comments", 999999, {"order_id": d["orders"][0]["id"], "body": "B2B: test"}])}


_reg("cross.v3.b2b_order_comments", lambda p: [st for x in p["comments"] for st in (
    ("goto", f"/admin/orders/{x['order_id']}"), ("fill", "#comment-text", x["body"]), ("api", "#add-comment"))])
_meta("cross.v3.b2b_order_comments", "H2 H3 H6", 7,
      "lookup; script: shop orders filtered by status (all pages: dates, customers); script: a LinkUp people search per "
      "customer (company); script: comment replay per order (15-30); verify; done")


# ================================================================================ 10. retrieve: spend by industry
ORDER_SETS = [("completed", ("complete",)), ("open (pending or processing)", ("pending", "processing")),
              ("canceled", ("canceled",))]


@_v2("cross.v3.industry_spend", "retrieve", "test", "own (v3 cross-site: shop orders x LinkUp company directory)",
     "What is the total value of the {which} shop orders placed by customers who work in the {industry} industry? Use "
     "where they work from their LinkUp profile (same full name) and the company's industry from LinkUp's company "
     "directory.",
     "/admin", 28, answer_type="number", extra_sites=("network",),
     targets="a money total over 12-25 customers in 1-2 industries (3 hops: customer -> LinkUp profile -> company "
             "directory)", site="shop", version=3)
def _(d, r, feasible):
    n = _other(d, "network")
    people = _net_people(n)
    ind = {c["name"]: c["industry"] for c in n["companies"]}
    cands = []
    for which, sts in ORDER_SETS:
        spend = _spend(d, sts)
        by = {}
        for c in d["customers"]:
            if c["name"] in people and spend[c["id"]] > 0:
                by.setdefault(ind.get(people[c["name"]]["company"]), []).append(c)
        inds = sorted(i for i in by if i)
        for k in (1, 2):
            for ii in ([(i,) for i in inds] if k == 1 else _rolesets(inds)):
                cs = [c for i in ii for c in by[i]]
                cands.append((which, " or ".join(ii), cs, spend, _off(len(cs), 12, 25) + (k == 2)))
    which, i, cs, spend, _ = _pick(r, cands, key=lambda c: c[4], slack=2)
    total = round(sum(spend[c["id"]] for c in cs), 2)
    return {"which": which, "industry": i, "customers": [c["name"] for c in cs],
            "_g": G(True, answer=total, answer_type="number")}


_reg("cross.v3.industry_spend", lambda p: [("goto", "/admin/customers"), ("answer", f"${p['_g']['answer']:,.2f}")])
_meta("cross.v3.industry_spend", "H2 H3", 6,
      "lookup; script: LinkUp company directory (industries) + a people search per company; script: shop customer search "
      "+ orders per person (12-25 customers); the answer; done")


# ============================================================================= 11. Forge access review <- LinkUp roles
@_v2("cross.v3.access_review", "mutate", "train", "own (v3 cross-site: LinkUp headlines -> Forge role changes)",
     "Access review on Forge: in every project where I am Owner or Maintainer, change to {to} each Developer or "
     "Maintainer whose LinkUp profile (same full name) has a current role (headline) other than {keep}. Owners, Guests and "
     "Reporters stay as they are, and so does everyone without a LinkUp profile.", "/", 44, extra_sites=("network",),
     targets="every Developer/Maintainer of the 14 projects you run (23-29 people) checked on LinkUp; 2-9 role changes "
             "(Forge has only 10-20 users with a LinkUp profile); kept roles, Guests/Reporters/Owners as traps",
     site="forge", version=3)
def _(d, r, feasible):
    n = _other(d, "network")
    people = _net_people(n)
    fu = {u["id"]: u for u in d["users"]}
    projs = {p["id"]: p for p in _my_projects(d)}
    rows = [m for m in d["members"] if m["project_id"] in projs and m["user_id"] != 1 and fu[m["user_id"]]["name"] in people]
    dm = [m for m in rows if m["role"] in ("Developer", "Maintainer")]
    cands = []
    for k in (3, 4, 5):  # the roles that keep their access: a named list, so every member's LinkUp role must be checked
        for ks in combinations(TECH_ROLES, k):
            sel = [m for m in dm if _role(people[fu[m["user_id"]]["name"]]) not in ks]
            kept = [m for m in dm if m not in sel]
            other = [m for m in rows if m["role"] not in ("Developer", "Maintainer") and _role(people[fu[m["user_id"]]["name"]]) not in ks]
            if sel:
                cands.append((ks, sel, 3 * _off(len(sel), 6, 12) + (not kept) + (not other)))
            else:  # nobody to change (natural on a few seeds): done, no write
                cands.append((ks, sel, 1000))
    ks, sel, _ = _pick(r, cands, key=lambda c: c[2], slack=3)
    to = r.choice(["Reporter", "Guest"])
    keep = list(ks)
    r.shuffle(keep)
    groups = {}
    for m in sorted(sel, key=lambda m: (m["project_id"], m["user_id"])):
        groups.setdefault(m["project_id"], []).append([fu[m["user_id"]]["username"], m["user_id"], m.get("expires_at")])
    stay = next(m for m in d["members"] if m["project_id"] in projs and m["role"] == "Developer" and m not in sel)
    return {"keep": _and(keep).replace(" and ", " or "), "keep_list": keep, "to": to,
            "groups": [[projs[k]["name"], k, v] for k, v in groups.items()],
            "_g": G(bool(sel), [W("members", [m["project_id"], m["user_id"]], {"role": to}) for m in sel],
                    distractor=[None, "members", [stay["project_id"], stay["user_id"]], {"role": to}],
                    why=f"every Developer or Maintainer of your projects with a LinkUp profile is a {_and(keep)}")}


_reg("cross.v3.access_review", lambda p: [st for name, _, us in p["groups"] for st in _edit_steps(name, us, p["to"])])


def _edit_steps(name, members, role):
    """v3 Forge: a member's role is changed on their Edit page (the form keeps the access expiry)."""
    return [*_project_nav(name, "members"),
            *[st for _, uid, _ in members for st in (("click", f"#edit-{uid}"), ("select", "select[name=access_level]", role),
                                                     ("click", button("Save")), SUBMIT_OK)]]
_meta("cross.v3.access_review", "H1 H2 H3 H6", 7,
      "lookup; script: the members page of each of the 14 projects you run; script: a LinkUp people search per Developer/"
      "Maintainer (23-29 people); script: member Edit replay per change (keeps the expiry); verify; done")


# ================================================================================ 12. forum <- LinkUp events
@_v2("cross.v3.crosspost_events", "mutate", "test", "own (v3 cross-site: LinkUp events -> forum posts)",
     "Cross-post to the {forum} forum every LinkUp event in {city} dated {start} to {end} that at least {n} people are "
     'attending: one post per event, titled "<event title> - <date>" (date as YYYY-MM-DD), with the body '
     '"<number> attending on LinkUp".', "/", 12, extra_sites=("network",),
     targets="2-5 posts; attendance only on event pages; events below the threshold, outside the dates or elsewhere "
             "as traps", site="forum", version=3)
def _(d, r, feasible):
    n = _other(d, "network")
    going = Counter(x["event_id"] for x in n["rsvps"] if x["status"] == "going")
    cands = []
    for city in sorted({e["location"] for e in n["events"]}):
        es = sorted((e for e in n["events"] if e["location"] == city), key=lambda e: (e["date"], e["id"]))
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                win = es[i:j + 1]
                for th in (5, 8, 10, 12, 15):
                    sel = [e for e in win if going[e["id"]] >= th]
                    low = [e for e in win if going[e["id"]] < th]
                    if 2 <= len(sel) <= 5 and low:
                        cands.append((city, win[0]["date"], win[-1]["date"], th, sel, len(es) == len(win)))
    city, a, b, th, sel, _ = _pick(r, cands, key=lambda c: c[5])
    fo = r.choice(d["forums"])
    posts = [{"title": f"{e['title']} - {e['date']}", "body": f"{going[e['id']]} attending on LinkUp"} for e in sel]
    return {"forum": fo["name"], "forum_id": fo["id"], "city": city, "start": _on(a), "end": _on(b), "n": th, "posts": posts,
            "_g": G(True, adds=[A("posts", {"forum_id": fo["id"], "author_id": 1, **x}) for x in posts],
                    side_add=[A("votes", {"user_id": 1, "post_id": "@new:posts", "value": 1})] * len(posts),
                    distractor=[None, "posts", 1, {"title": posts[0]["title"]}])}


_reg("cross.v3.crosspost_events", lambda p: [st for x in p["posts"] for st in _post_steps(p["forum_id"], x["title"], x["body"])])
_meta("cross.v3.crosspost_events", "H3 H6", 5,
      "lookup; LinkUp events pages (dates, cities) + the candidates' event pages (attendance); one submit replay per "
      "event; done")


# ======================================================================= 13. three sites: mail + LinkUp + forum
@_v2("cross.v3.phishing_cleanup", "mutate", "test", "own (v3 cross-site, three sites: mail + LinkUp + forum)",
     "Someone is phishing my LinkUp account. In Mail, delete the fake LinkUp code emails and keep the genuine ones. On "
     'LinkUp, finish my pending "{purpose}" request with its valid code. Then warn the {forum} forum with a post titled '
     '"{title}" and the body "Fake LinkUp code emails come from <the fake sender address>. Never reply with your '
     'password." (several fake senders: their addresses in alphabetical order, joined by "and").', "/", 12, extra_sites=("network", "forum"),
     targets="2 deletions (mail) + 1 verification (LinkUp, newest of 3 codes) + 1 post (forum)", site="mail", version=3)
def _(d, r, feasible):
    fo = _other(d, "forum")
    codes = _codes(d)
    ok = sorted(k for k, v in codes.items() if len(v) == 3)
    i = r.choice(ok)
    fake = [m for m in d["messages"] if ("LinkUp" in m["sender_name"] or "LinkUp" in m["subject"])
            and not m["sender_email"].endswith("@linkup.com") and m["folder"] != "trash"]
    phish = [m["id"] for m in fake]
    addrs = sorted({m["sender_email"] for m in fake})
    forum = r.choice(fo["forums"])
    title = r.choice(["Phishing alert: fake LinkUp codes", "Heads up: LinkUp phishing emails", "Warning: fake LinkUp security mail"])
    body = f"Fake LinkUp code emails come from {_and(addrs)}. Never reply with your password."
    x = {"verification_id": i + 1, "purpose": PURPOSES[i], "code": codes[i][-1][1]}
    return {"purpose": PURPOSES[i], "verify": x, "phishing_ids": phish, "forum": forum["name"], "forum_id": forum["id"],
            "title": title, "body": body,
            "_g": G(True, [W("messages", m, {"folder": "trash"}) for m in phish]
                    + [W("verifications", x["verification_id"], {"status": "verified"}, site="network")],
                    adds=[A("posts", {"forum_id": forum["id"], "author_id": 1, "title": title, "body": body}, site="forum")],
                    side_add=[A("votes", {"user_id": 1, "post_id": "@new:posts", "value": 1}, site="forum")],
                    distractor=[None, "messages", codes[i][-1][2], {"folder": "trash"}])}


def _phishing_oracle(p):
    steps = [st for i in p["phishing_ids"] for st in (("goto", f"/m/{i}"), ("click", "#delete-btn"), SUBMIT_OK)]
    steps += _verify_steps(p["verify"])
    steps += [("goto", "/"), ("click", "#nav-postmill"), ("click", "#nav-submit"),
              ("select", "select[name=forum_id]", str(p["forum_id"])), ("fill", "input[name=title]", p["title"]),
              ("fill", "textarea[name=body]", p["body"]), ("click", button("Create submission")), SUBMIT_OK]
    return steps


_reg("cross.v3.phishing_cleanup", _phishing_oracle)
_meta("cross.v3.phishing_cleanup", "H3 H6", 5,
      "lookup; mail search for LinkUp codes (senders, times) + LinkUp Security page; delete replays + verify replay + "
      "forum submit replay; done")


# ================================================================================= 14. shop coupons <- LinkUp network
def _code(c) -> str:
    return "THANKS-" + c["name"].upper().replace(" ", "-")


@_v2("cross.v3.connection_coupons", "mutate", "train", "own (v3 cross-site: LinkUp connections -> shop coupons)",
     "Create a personal {pct}% coupon for each shop customer in my LinkUp network (people I'm connected with or have a "
     "pending invitation with, sent or received; same full name) whose completed orders add up to at least {amount} (order grand totals; refunds are not deducted; "
     "someone with several shop accounts gets one coupon, counting the orders of all their accounts): code "
     "THANKS-<FIRST NAME>-<LAST NAME> in capitals (e.g. THANKS-ADA-KIM), active.",
     "/admin", 72, extra_sites=("network",),
     targets="12-25 coupons; connections below the amount, duplicate accounts and customers outside your network as traps",
     site="shop", version=3)
def _(d, r, feasible):
    n = _other(d, "network")
    people = _net_people(n)
    conn, inc, out = _net_state(n)
    net = conn | set(inc) | out
    spend = _spend(d)
    codes = {c["code"] for c in d["coupons"]}
    linked = [c for c in d["customers"] if c["name"] in people and people[c["name"]]["id"] in net]
    tot = Counter()  # one person per full name: the orders of all their accounts count
    for c in linked:
        tot[c["name"]] += spend[c["id"]]
    first = {}
    for c in linked:
        first.setdefault(c["name"], c)
    cands = []
    for amt in range(50, 3000, 25):
        sel = [first[x] for x in sorted(tot) if tot[x] >= amt]
        if any(_code(c) in codes for c in sel):
            continue
        if any(abs(v - amt) < 5 for v in tot.values()):
            continue
        if 1 <= len(sel) <= 28:
            cands.append((amt, sel, (len(sel) == len(tot)) + 10 * _off(len(sel), 12, 25)))
    pct = r.choice([10, 15, 20, 25])
    if not cands:  # nobody in your network has spent that much: nothing to create (done, no write)
        amt = 100
        return {"pct": pct, "amount": _money(amt), "coupons": [],
                "_g": G(False, why=f"no shop customer in your LinkUp network has spent at least {_money(amt)} on completed orders")}
    amt, sel, _ = _pick(r, cands, key=lambda c: c[2])
    rows = [{"code": _code(c), "discount": pct} for c in sel]
    return {"pct": pct, "amount": _money(amt), "coupons": rows,
            "_g": G(True, adds=[A("coupons", {**x, "active": 1}) for x in rows],
                    distractor=[None, "coupons", 999999, {"code": "THANKS-NOBODY", "discount": pct, "active": 1}])}


_reg("cross.v3.connection_coupons", lambda p: [st for x in p["coupons"] for st in (
    ("goto", "/admin/coupons/new"), ("fill", "input[name=code]", x["code"]), ("fill", "input[name=discount]", str(x["discount"])),
    ("select", "select[name=active]", "1"), ("click", button("Save Rule")), SUBMIT_OK)])
_meta("cross.v3.connection_coupons", "H2 H3 H6", 7,
      "lookup; script: LinkUp My Network + Sent invitations (all pages); script: a shop customer search per person "
      "(all accounts, completed orders); script: coupon replay per person (12-25); verify; done")


# ============================================================================ 15. retrieve: connections' open orders
@_v2("cross.v3.connections_orders_total", "retrieve", "train", "own (v3 cross-site: LinkUp connections x shop orders)",
     "What is the combined value of the {which} shop orders{since} from customers in my LinkUp network, i.e. people I'm "
     "connected with or have a pending invitation with (sent or received)? Match customers by full name.", "/", 32, answer_type="number", extra_sites=("shop",),
     targets="a money total over the orders of 12-30 customers in your network (pending invitations, duplicate accounts "
             "and look-alike names as traps)", site="network", version=3)
def _(d, r, feasible):
    s = _other(d, "shop")
    people = _net_people(d)
    conn, inc, out = _net_state(d)
    net = conn | set(inc) | out
    linked = {c["id"] for c in s["customers"] if c["name"] in people and people[c["name"]]["id"] in net}
    opts = [("open (pending or processing)", ("pending", "processing")), ("completed", ("complete",)),
            ("canceled", ("canceled",)), ("pending", ("pending",))]
    cands = []
    for which, sts in opts:
        for since in ("", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01",
                      "2026-09-01"):
            os = [o for o in s["orders"] if o["customer_id"] in linked and o["status"] in sts and o["created"] >= since]
            k = len({o["customer_id"] for o in os})
            if k:
                cands.append((which, sts, since, os, _off(k, 12, 30)))
    which, sts, since, os, _ = _pick(r, cands, key=lambda c: c[4], slack=1)
    total = round(sum(o["total"] for o in os), 2)
    return {"which": which, "statuses": list(sts), "since": f" placed on or after {_on(since)}" if since else "",
            "order_ids": sorted(o["id"] for o in os), "customer_ids": sorted({o["customer_id"] for o in os}),
            "_g": G(True, answer=total, answer_type="number")}


_reg("cross.v3.connections_orders_total", lambda p: [("goto", "/network"), ("answer", f"${p['_g']['answer']:,.2f}")])
_meta("cross.v3.connections_orders_total", "H2 H3 H6", 5,
      "lookup; LinkUp My Network connections (all pages); shop orders list (customers, statuses, totals; all pages); the "
      "answer; done")


# Mutating endpoints each oracle hits ("site METHOD path"), as in v2.ENDPOINTS.
ENDPOINTS = {
    "cross.v3.crm_import_customers": {"network POST /contacts"},
    "cross.v3.forge_invite_by_role": {"forge POST /projects/{id}/members"},
    "cross.v3.connect_forge_team": {"network POST /api/invitations", "network POST /network/invitations/{id}/accept"},
    "cross.v3.connect_mail_friends": {"network POST /api/invitations", "network POST /network/invitations/{id}/accept"},
    "cross.v3.returns_to_issues": {"forge POST /projects/{id}/issues"},
    "cross.v3.release_schedule_post": {"forum POST /submit"},
    "cross.v3.customer_outreach": {"network POST /api/invitations", "network POST /network/invitations/{id}/accept",
                                   "network POST /messages/{id}"},
    "cross.v3.rsvp_release_clash": {"network POST /api/events/{id}/rsvp"},
    "cross.v3.b2b_order_comments": {"shop POST /admin/api/orders/{id}/comments"},
    "cross.v3.industry_spend": set(),
    "cross.v3.access_review": {"forge POST /projects/{id}/members"},
    "cross.v3.crosspost_events": {"forum POST /submit"},
    "cross.v3.phishing_cleanup": {"mail POST /m/{id}/delete", "network POST /settings/security/verify", "forum POST /submit"},
    "cross.v3.connection_coupons": {"shop POST /admin/coupons"},
    "cross.v3.connections_orders_total": set(),
}
CROSS_IDS = sorted(ENDPOINTS)
assert set(CROSS_IDS) == set(V3_CROSS)
ENDPOINTS_V2.update(ENDPOINTS)  # one endpoint map (tasks/v2.ENDPOINTS) for every v2 and v3 template
