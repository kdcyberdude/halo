"""forge: hard-set rows (version 4; see sites/hard.py).

Three projects get a "Sprint N retro: action items" issue whose body points at a photo of the retro whiteboard: 5-8
sticky notes, each with an action (text), the first name of its owner (a project member; first names are unique in
the project) and a colour that the board's legend maps to a label (bug / tech-debt / docs / ci; the mapping differs
per project and seed). Notes struck out are done. The notes exist only in the photo."""
from __future__ import annotations

import json
from collections import Counter
from random import Random

from ..hard import SCHEMA_MEDIA, Media, add_media_route, next_id

SCHEMA = SCHEMA_MEDIA + "ALTER TABLE issues ADD COLUMN image TEXT;\n"
LABELS = ("bug", "tech-debt", "docs", "ci")
COLORS = ("pink", "yellow", "green", "blue")
ACTIONS = ["Fix flaky login test on Safari", "Cache node modules in CI", "Remove legacy CSV exporter", "Retry policy for webhook sender",
           "Document the release checklist", "Upgrade lint rules", "Split the monolith test job", "Add alerts for queue backlog",
           "Write onboarding guide for new devs", "Fix timezone bug in reports", "Pin base image versions", "Delete unused feature flags",
           "Speed up the docker build", "Handle empty cart on checkout", "Add API examples to README", "Rotate staging secrets",
           "Fix memory leak in image worker", "Run migrations in a separate step", "Explain retry settings in docs",
           "Drop support for Python 3.9", "Nightly job for dependency audit", "Fix double submit on signup form",
           "Archive old sprint boards", "Add runbook for on-call handover"]


def retro_projects(d: dict) -> list[dict]:
    """Projects whose members include 7+ people with a first name unique in the project (the retro candidates)."""
    users = {u["id"]: u for u in d["users"]}
    out = []
    for p in sorted(d["projects"], key=lambda p: p["id"]):
        mem = [users[m["user_id"]] for m in d["members"] if m["project_id"] == p["id"]]
        firsts = [u["name"].split()[0] for u in mem]
        uniq = [u for u in mem if firsts.count(u["name"].split()[0]) == 1 and u.get("state", "active") == "active"]
        if len(uniq) >= 7:
            out.append(p)
    return out


def extend(seed: int, d: dict) -> dict:
    r = Random(f"hard:forge:{seed}")
    v3, d = d, {k: [dict(x) for x in v] for k, v in d.items()}
    media = Media("forge", seed)
    users = {u["id"]: u for u in d["users"]}
    for i in d["issues"]:
        i["image"] = None
    sample = d["issues"][0]
    for k, p in enumerate(r.sample(retro_projects(d), min(3, len(retro_projects(d))))):
        mem = [users[m["user_id"]] for m in d["members"] if m["project_id"] == p["id"]]
        firsts = [u["name"].split()[0] for u in mem]
        owners = [u for u in mem if firsts.count(u["name"].split()[0]) == 1 and u.get("state", "active") == "active"]
        have = {x["name"] for x in d["labels"] if x["project_id"] == p["id"]}
        for name in LABELS:
            if name not in have:
                d["labels"].append({"id": next_id(d["labels"]), "project_id": p["id"], "name": name})
        titles = {i["title"] for i in d["issues"] if i["project_id"] == p["id"]}
        n = r.randint(5, 8)
        texts = r.sample([a for a in ACTIONS if a not in titles], n)
        done = set(r.sample(range(n), r.randint(1, 2)))
        legend = list(zip(r.sample(COLORS, 4), LABELS))
        notes = [{"text": t, "owner": r.choice(owners)["name"].split()[0], "color": r.choice(COLORS), "done": j in done}
                 for j, t in enumerate(texts)]
        sprint = r.randint(11, 40)
        num = max((i["number"] for i in d["issues"] if i["project_id"] == p["id"]), default=0) + 1
        row = {kk: None for kk in sample}
        row.update(id=next_id(d["issues"]), project_id=p["id"], number=num, title=f"Sprint {sprint} retro: action items",
                   body="Photo of the board from today's retro is below. The open notes need to become issues.",
                   state="open", author_id=r.choice(owners)["id"], assignee_id=None, milestone_id=None,
                   created=f"2026-12-0{1 + k}", lock_version=0, confidential=0,
                   image=media.add("whiteboard", {"title": f"Sprint {sprint} retro: actions", "legend": legend, "notes": notes}))
        d["issues"].append(row)
    _ask_rows(seed, v3, d)
    _crash_rows(seed, d, media)
    d["hard_media"] = media.rows
    return d


# ---------------------------------------------------------------------------------------------------- batch 2
# Ask the owners (cross.hard.ask_owners): five open issues labelled status-check in one project; their status exists only
# in the scripted replies of the assignees (mail site, sites/mail/hard.py: auto_replies), one of whom handed an issue
# over and one of whom is out of office and names a deputy.
ASK_TITLES = ["Migrate session store to Redis", "Paginate the audit log API", "Fix CSV export encoding", "Add SSO login for admins",
              "Rate-limit the public search endpoint", "Drop the legacy v1 webhooks", "Compress uploaded images",
              "Retry failed payout jobs", "Show build time in the footer", "Translate the settings page"]
ASK_DOMAIN = "teamforge.dev"


def ask_plan(seed: int, d: dict, avoid: set) -> dict:
    """The status-check plan from the forge v3 rows d (one source for forge and mail). avoid: names taken in Mail
    Contacts (no look-alike contacts)."""
    r = Random(f"hard2:ask:{seed}")
    users = {u["id"]: u for u in d["users"]}
    names = Counter(u["name"] for u in d["users"])
    cands = []
    for p in sorted(d["projects"], key=lambda p: p["id"]):
        ppl = [users[m["user_id"]] for m in d["members"] if m["project_id"] == p["id"]]
        ppl = [u for u in ppl if u.get("state", "active") == "active" and u["id"] != 1 and u["name"] not in avoid
               and names[u["name"]] == 1]  # people are named in mail by full name: no look-alike anywhere
        if len(ppl) >= 6:
            cands.append((p, ppl))
    p, ppl = r.choice(cands)
    a0, a1, a2, a3, dlg, dep = r.sample(ppl, 6)
    titles = r.sample([t for t in ASK_TITLES if t not in {i["title"] for i in d["issues"] if i["project_id"] == p["id"]}], 5)
    late = [r.choice(("done", "wip")) for _ in range(3)]
    issues = [{"title": titles[0], "owner": a0, "status": "done"}, {"title": titles[1], "owner": a0, "status": "wip"},
              {"title": titles[2], "owner": a1, "status": late[0], "handover": dlg},
              {"title": titles[3], "owner": a2, "status": late[1], "deputy": dep},
              {"title": titles[4], "owner": a3, "status": late[2]}]
    order = list(range(5))
    r.shuffle(order)
    return {"project": p, "issues": [issues[k] for k in order], "people": [a0, a1, a2, a3, dlg, dep]}


def ask_avoid(seed: int) -> set:
    """Names already in v4 Mail Contacts before the status-check people are added (v3 contacts and the stale look-alikes
    of LinkUp leads, sites/mail/hard.py)."""
    from ..hard import raw_v3
    from ..mail.hard import meeting_leads
    return {c["name"] for c in raw_v3("mail", seed)["contacts"]} | {c["name"] for c in meeting_leads(raw_v3("network", seed))}


def email_of(u: dict) -> str:
    first, last = u["name"].lower().split()[0], u["name"].lower().split()[-1]
    return f"{first}.{last}@{ASK_DOMAIN}"


def _ask_rows(seed: int, v3: dict, d: dict) -> None:
    from ..hard import raw_v3
    plan = ask_plan(seed, v3, ask_avoid(seed))
    pid = plan["project"]["id"]
    lab = next((x for x in d["labels"] if x["project_id"] == pid and x["name"] == "status-check"), None)
    if lab is None:
        lab = {"id": next_id(d["labels"]), "project_id": pid, "name": "status-check"}
        d["labels"].append(lab)
    sample = d["issues"][0]
    num = max(i["number"] for i in d["issues"] if i["project_id"] == pid)
    for k, x in enumerate(plan["issues"]):
        num += 1
        row = {kk: None for kk in sample}
        row.update(id=next_id(d["issues"]), project_id=pid, number=num, title=x["title"],
                   body=f"{x['title']}. Owner to post updates here.", state="open", author_id=1, assignee_id=x["owner"]["id"],
                   milestone_id=None, created=f"2026-11-{10 + 2 * k}", lock_version=0, confidential=0, image=None)
        d["issues"].append(row)
        d["issue_labels"].append({"issue_id": row["id"], "label_id": lab["id"]})


def ask_issues(d: dict, seed: int, with_plan: bool = False):
    """The status-check issues of the seed's v4 forge rows d with their plan entries (samplers and tests)."""
    from ..hard import raw_v3
    plan = ask_plan(seed, raw_v3("forge", seed), ask_avoid(seed))
    by_title = {i["title"]: i for i in d["issues"] if i["project_id"] == plan["project"]["id"]}
    items = [{**x, "issue": by_title[x["title"]]} for x in plan["issues"]]
    return (plan, items) if with_plan else items


# Crash screenshots (forge.hard.crash_triage): nine "crashes when ..." reports in one project; the error code, version
# and build are only in each report's screenshot.
CRASH_TITLES = ["App crashes when exporting to PDF", "Crash on startup after update", "Closing a tab crashes the app",
                "Crash while syncing large folders", "App quits when I paste an image", "Crash when switching workspaces",
                "Crashes on the print preview", "Quit unexpectedly during autosave", "Crash after resizing the window",
                "Crash when opening shared links", "App closes when dragging files in", "Crash on sign-out"]
CODES = ["E-4172", "E-4127", "E-4712", "E-2093", "E-3301", "E-5518", "E-1746"]


def _crash_rows(seed: int, d: dict, media) -> None:
    r = Random(f"hard2:crash:{seed}")
    taken = {i["project_id"] for i in d["issues"] if i.get("image")} | {x["project_id"] for x in d["labels"] if x["name"] == "status-check"}
    users = {u["id"]: u for u in d["users"]}
    active = lambda p: [m for m in d["members"] if m["project_id"] == p["id"] and users[m["user_id"]].get("state", "active") == "active"
                        and m["user_id"] != 1]
    p = r.choice([p for p in sorted(d["projects"], key=lambda p: p["id"]) if p["id"] not in taken and len(active(p)) >= 4])
    mem = [users[m["user_id"]] for m in d["members"] if m["project_id"] == p["id"] and users[m["user_id"]].get("state", "active") == "active"]
    for name in ("regression",):
        if name not in {x["name"] for x in d["labels"] if x["project_id"] == p["id"]}:
            d["labels"].append({"id": next_id(d["labels"]), "project_id": p["id"], "name": name})
    target = r.choice(CODES[:3])
    n_t = r.randint(3, 4)
    codes = [target] * n_t + [c for c in CODES[:3] if c != target] + r.sample(CODES[3:], 9 - n_t - 2)
    r.shuffle(codes)
    titles = r.sample(CRASH_TITLES, 9)
    sample = d["issues"][0]
    num = max(i["number"] for i in d["issues"] if i["project_id"] == p["id"])
    for k, (code, title) in enumerate(zip(codes, titles)):
        num += 1
        ver = r.choice(["5.2.4", "5.3.0", "5.3.1", "5.4.0"])
        spec = {"wallpaper": list(r.choice([(40, 70, 110), (60, 90, 70), (90, 60, 90), (50, 50, 60)])), "window": "Willow Desktop",
                "headline": "Willow Desktop quit unexpectedly", "detail": "We're sorry. Your changes up to the last autosave are kept.",
                "code": code, "version": ver, "build": str(r.randint(8000, 9999)),
                "os": r.choice(["macOS 15.2 (arm64)", "Windows 11 23H2 (x64)", "Ubuntu 24.04 (x64)"])}
        row = {kk: None for kk in sample}
        row.update(id=next_id(d["issues"]), project_id=p["id"], number=num, title=title,
                   body=r.choice(["Happened twice today. Screenshot of the error below.", "Lost some work. Screenshot attached.",
                                  "Not sure what triggers it, screenshot below.", "Same as yesterday. Screenshot attached."]),
                   state="open", author_id=r.choice(mem)["id"], assignee_id=None, milestone_id=None,
                   created=f"2026-11-{12 + k}", lock_version=0, confidential=0, image=media.add("screenshot", spec))
        d["issues"].append(row)


def crash_reports(d: dict) -> list[dict]:
    """The crash reports (issues with a screenshot) and their specs (samplers and tests; never served)."""
    by = {m["token"]: (m["kind"], json.loads(m["spec"])) for m in d["hard_media"]}
    out = []
    for i in d["issues"]:
        if i.get("image"):
            kind, spec = by[i["image"].split("/")[-1].split(".")[0]]
            if kind == "screenshot":
                out.append({**i, "shot": spec})
    return out


def retro(d: dict) -> list[dict]:
    """The retro issues with their whiteboard specs (samplers and tests; never served)."""
    by = {m["token"]: (m["kind"], json.loads(m["spec"])) for m in d["hard_media"]}
    return [{**i, "board": by[i["image"].split("/")[-1].split(".")[0]][1]} for i in d["issues"] if i.get("image")
            and by[i["image"].split("/")[-1].split(".")[0]][0] == "whiteboard"]


def register(s) -> None:
    s.hard = True
    add_media_route(s)
