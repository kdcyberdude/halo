"""v3 hard candidates: mail (GoMail, Gmail-like). See ops/audit/tasks/HARD_BRIEF.md and ops/audit/tasks/v3-mail.md.

Sixteen templates on the v3 mail data (sites/mail/seed.extend_v3): filters (create with the two-step preview, fix a
too-broad one with its version), retention cleanup by attachment size per an IT memo, label hygiene (merge duplicate
labels before deleting them), reply-all in threads, rescheduling scheduled sends (draft revisions), unsubscribing from
stale newsletters (two-step unsubscribe link), phishing per a security guide (report + block, spoofed senders only
reported), a contact group from an RSVP thread, the vacation responder from the latest itinerary, ride spend net of
refunds (retrieve), forwarding invoices per an expense policy, bills snoozed by due date, starring unanswered mail,
purging newsletter issues with exceptions, and scheduled birthday emails.

Scaled Dec 6 (ops/audit/tasks/v3-scale-mail.md): the pool templates act on ~3x the items (seed._scale_v3 rows), so a
UI-only run cannot finish them; one item by hand, then a replayed or scripted loop, is the intended route.

Registration: `_v2(..., version=3)` puts the templates in v2.V3 (the v3 registry); MAIL_V3 lists the mail ones.
Grading is v2.grade_v2 (DB diff against the task version's template DB), which grade.grade() routes version >= 2 to;
`grade_v3` is an alias kept for the tests.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from ...sites.mail.seed import (BILLERS, BRANDS, LABEL_FAMILIES, MONTH_NAMES, RSVP_MAYBE, RSVP_NO, RSVP_YES, TODAY,
                                VENDORS_ALL)
from .. import v2
from ..oracle import SUBMIT_OK
from ..templates import TEMPLATES
from ..v2 import ENDPOINTS, IDEAL_TURNS, V3, A, G, S, W, _and, _reg, _v2

PER = 25  # v3 list page size (sites/mail/app.py V3_PER)
NOW = datetime(2026, 12, 4, 12, 0)
MAIL_V3: dict[str, dict] = {}  # template id -> {"source", "targets", "ideal_turns", "plan", "reads"} (docs and tests)
_CACHE: dict[int, tuple] = {}


def _reg3(tid, ideal, plan, endpoints, reads):
    """Record a template registered by _v2 (in v2.V3) with its ideal warm plan, endpoints and the number of batched read
    rounds a browser-only run needs (B = reads + writes + done; budget_turns >= 2B); MAIL_V3 lists the mail ones."""
    V3[tid].update(ideal_turns=ideal, plan=plan, tier="v3")
    MAIL_V3[tid] = {**V3[tid], "reads": reads}
    IDEAL_TURNS[tid] = (ideal, plan)
    ENDPOINTS[tid] = set(endpoints)


# ------------------------------------------------------------------------------------------------ data index
def _ix(d):
    """Lookups over one seed's v3 rows (memoized on the cached data dict)."""
    hit = _CACHE.get(id(d))
    if hit and hit[0] is d:
        return hit[1]
    x = type("Ix", (), {})()
    x.msgs = {m["id"]: m for m in d["messages"]}
    x.me = d["users"][0]["email"]
    x.dom = next(s["value"] for s in d["settings"] if s["key"] == "company_domain")
    x.label_name = {lb["id"]: lb["name"] for lb in d["ulabels"]}
    x.label_id = {lb["name"]: lb["id"] for lb in d["ulabels"]}
    x.ml = defaultdict(set)
    for row in d["msg_labels"]:
        x.ml[row["message_id"]].add(row["label_id"])
    x.atts = defaultdict(list)
    for a in d["attachments"]:
        x.atts[a["message_id"]].append(a)
    x.threads = defaultdict(list)
    for m in sorted(d["messages"], key=lambda m: (m["received"], m["id"])):
        x.threads[m["thread_id"]].append(m)
    x.forwarded = {dr["forward_of"] for dr in d["drafts"] if dr["status"] == "sent" and dr["forward_of"]}
    x.names = {c["email"]: c["name"] for c in d["contacts"]}
    for m in d["messages"]:
        x.names.setdefault(m["sender_email"], m["sender_name"])
    _CACHE[id(d)] = (d, x)
    return x


def _desc(ms):
    """Message ids in list order (newest first, as the site's ORDER BY received DESC, id DESC)."""
    return [m["id"] for m in sorted(ms, key=lambda m: (m["received"], m["id"]), reverse=True)]


def _live(m):
    return m["folder"] not in ("trash", "spam")


def _day(s: str) -> str:
    d = date.fromisoformat(s[:10])
    return f"{MONTH_NAMES[d.month - 1]} {d.day}"


def _addrs(text) -> list[str]:
    return sorted({a.strip().lower() for a in re.split(r"[,;]", text or "") if a.strip()})


def _q(url, **kw):
    return f"{url}?{urlencode(kw)}"


def _page_url(url, page):
    return url if page == 1 else f"{url}{'&' if '?' in url else '?'}page={page}"


def _bulk_steps(url, order, targets, button, leaves=True, pre=(), box="#sel-{}"):
    """Oracle steps for a list with checkboxes: on each page that holds targets, tick them and press `button`.
    leaves: the acted-on rows drop out of this view (the page is then re-read), else the run moves to the next page."""
    order, todo, steps, page = list(order), set(targets), [], 1
    while todo:
        rows = order[(page - 1) * PER: page * PER]
        if not rows:
            raise RuntimeError(f"targets {sorted(todo)[:5]} not in the view {url}")
        hit = [i for i in rows if i in todo]
        if hit:
            steps += [("goto", _page_url(url, page)), *[("tap", box.format(i)) for i in hit], *pre, ("click", button), SUBMIT_OK]
            todo -= set(hit)
            if leaves:
                order = [i for i in order if i not in hit]
                continue
        page += 1
    return steps


def _ymd(s):
    return s.replace("-", "/")


grade_v3 = v2.grade_v2  # grade.grade() routes version >= 2 to grade_v2, which diffs against the task version's template DB


SRC = "GoMail v3 hard pool (own wording, Gmail feature)"


# =============================================================================================== 1 filter_create
KEYWORDS = {"statement": "Statements", "receipt": "Receipts", "shipped": "Shipping", "delivery": "Deliveries",
            "coupon": "Coupons", "arrivals": "New arrivals", "autopay": "Autopay", "check-in": "Check-in",
            "itinerary": "Itineraries", "alert": "Alerts", "confirmation": "Confirmations", "off": "Sales",
            "sign-in": "Sign-ins", "review": "Reviews"}
ACTIONS = {"skip_inbox": "skip the inbox (archive them)", "mark_read": "mark them as read", "star": "star them"}


def _broken(d):
    """Seeded filters whose from: is a brand stem that also catches the brand's look-alike: [(filter, brand row)]."""
    out = []
    for f in d["filters"]:
        for b in BRANDS:
            if f["from_q"] and b[0].lower().startswith(f["from_q"]) and b[3].split(".")[0].startswith(f["from_q"]):
                out.append((f, b))
    return out


def _is_phish(m):
    return "or it will be suspended:" in m["body"]


@_v2("mail.v3.filter_create", "mutate", "train", SRC,
     'Create a filter for emails from {brand} ({domain}) whose subject mentions "{kw}": {action} and label them '
     '"{label}" (a new label). Apply it to the matching emails I already have too.', "/", 10, version=3,
     targets="1 filter + label; retro-applied to 3-20 emails; look-alike brand and phishing look-alike domains present")
def _(d, r, feasible):
    x = _ix(d)
    skip = {b[0] for _, b in _broken(d)}
    cands = []
    for b, dom, twin, tdom, _ in BRANDS:
        if b in skip:
            continue
        mine = [m for m in d["messages"] if m["sender_email"].lower().endswith("@" + dom)]
        for kw in KEYWORDS:
            hit = [m for m in mine if kw in m["subject"].lower()]
            if len(hit) < 3 or any(_is_phish(m) for m in hit):
                continue
            trap = [m for m in d["messages"] if kw in m["subject"].lower() and m not in hit
                    and (b.lower()[:4] in m["sender_email"].lower() or b.lower()[:4] in m["sender_name"].lower())]
            cands.append((len(trap) > 0, b, dom, kw, hit, trap))
    pool = [c for c in cands if c[0]] or cands
    _, b, dom, kw, hit, trap = r.choice(pool)
    act = r.choice(sorted(ACTIONS))
    label = f"{b}/{KEYWORDS[kw]}"
    new = "@new:ulabels"
    want, adds = [], [A("ulabels", {"name": label}),
                      A("filters", {"matched": ",".join(str(m["id"]) for m in sorted(hit, key=lambda m: m["id"])),
                                    "label_id": new, **{k: int(k == act) for k in ACTIONS}})]
    for m in hit:
        if m["folder"] not in ("inbox", "archive"):
            continue
        adds.append(A("msg_labels", {"message_id": m["id"], "label_id": new}))
        if act == "skip_inbox" and m["folder"] == "inbox":
            want.append(W("messages", m["id"], {"folder": "archive"}))
        if act == "mark_read" and not m["is_read"]:
            want.append(W("messages", m["id"], {"is_read": 1}))
        if act == "star" and not m["starred"]:
            want.append(W("messages", m["id"], {"starred": 1}))
    new_lid = max(x.label_name) + 1  # the id the new label gets: the look-alike labeled with it is the distractor
    dis = [None, "msg_labels", [trap[0]["id"], new_lid], {}] if trap else [None, "messages", hit[0]["id"], {"folder": "trash"}]
    return {"brand": b, "domain": dom, "kw": kw, "label": label, "act": act, "action": ACTIONS[act],
            "matched": [m["id"] for m in hit], "traps": [m["id"] for m in trap],
            "_g": G(True, want, adds, distractor=dis)}


_reg("mail.v3.filter_create", lambda p: [
    ("goto", "/"), ("click", 'a[href="/settings/filters"]'), ("click", "#new-filter"), ("fill", "#f-from", "@" + p["domain"]),
    ("fill", "#f-subject", p["kw"]), ("click", "#filter-search"), ("fill", "#a-new-label", p["label"]),
    ("tap", {"skip_inbox": "#a-skip", "mark_read": "#a-read", "star": "#a-star"}[p["act"]]), ("tap", "#a-apply"),
    ("click", "#save-filter"), SUBMIT_OK])
_reg3("mail.v3.filter_create", 4, "lookup; the filter criteria preview (replayed GET with new criteria, token read); "
      "the filter POST with the token; done", {"mail POST /settings/filters"}, reads=3)


# ================================================================================================= 2 filter_fix
@_v2("mail.v3.filter_fix", "mutate", "test", SRC,
     'My "{label}" filter is also catching {twin} emails. Fix the filter so it only matches mail from {brand} '
     '({domain}) and keeps doing what it does, and take the "{label}" label off every {twin} email it caught{restore}.',
     "/", 24, version=3,
     targets="1 filter edit (version field) + 3-10 label removals (some in Trash, outside the label view) + 0-8 moves")
def _(d, r, feasible):
    x = _ix(d)
    f, (b, dom, twin, tdom, _) = r.choice(_broken(d))
    lid = f["label_id"]
    label = x.label_name[lid]
    tw = [m for m in d["messages"] if m["sender_email"].lower().endswith("@" + tdom) and lid in x.ml[m["id"]]]
    restore = r.random() < 0.6
    own = sorted((m for m in d["messages"] if m["sender_email"].lower().endswith("@" + dom)), key=lambda m: m["id"])
    want = [W("filters", f["id"], {"matched": ",".join(str(m["id"]) for m in own), "label_id": lid, "skip_inbox": 1,
                                   "mark_read": 0, "star": 0})]
    want += [W("msg_labels", [m["id"], lid], None) for m in tw]
    moved = [m for m in tw if restore and m["folder"] == "archive"]
    want += [W("messages", m["id"], {"folder": "inbox"}) for m in moved]
    dis = next(m for m in own if m["folder"] == "archive" and lid in x.ml[m["id"]])
    in_view = [m for m in d["messages"] if lid in x.ml[m["id"]] and _live(m)]
    return {"label": label, "label_id": lid, "brand": b, "domain": dom, "twin": twin, "tdomain": tdom, "filter_id": f["id"],
            "restore": ", and move the archived ones back to the inbox" if restore else " (leave them archived)",
            "twin_ids": [m["id"] for m in tw], "moved": [m["id"] for m in moved],
            "_view": _desc(in_view), "_trash": _desc(m for m in tw if m["folder"] == "trash"),
            "_arch": _desc(m for m in d["messages"] if m["sender_email"].lower().endswith("@" + tdom) and m["folder"] == "archive"),
            "_g": G(True, want, side=[S("filters", f["id"])], distractor=[None, "messages", dis["id"], {"folder": "inbox"}])}


def _filter_fix_oracle(p):
    lid, tw = str(p["label_id"]), set(p["twin_ids"])
    steps = [("goto", "/settings/filters"), ("click", f'a[href="/settings/filters/new?id={p["filter_id"]}"]'),
             ("fill", "#f-from", "@" + p["domain"]), ("click", "#filter-search"), ("click", "#save-filter"), SUBMIT_OK]
    steps += _bulk_steps(_q("/", label=p["label"]), p["_view"], [i for i in p["_view"] if i in tw], "#bulk-unlabel-btn",
                         pre=[("select", "#bulk-label", lid)])
    if p["_trash"]:
        steps += _bulk_steps(_q("/", q=f'label:"{p["label"]}" in:trash'), p["_trash"], p["_trash"], "#bulk-unlabel-btn",
                             pre=[("select", "#bulk-label", lid)])
    if p["moved"]:
        steps += _bulk_steps(_q("/", q=f"from:@{p['tdomain']} in:archive"), p["_arch"], p["moved"], "#bulk-inbox")
    return steps


_reg("mail.v3.filter_fix", _filter_fix_oracle)
_reg3("mail.v3.filter_fix", 6, "lookup; the filter's edit form (version) + the label view + a Trash search; the filter "
      "preview (token); the filter update + bulk unlabel (view, Trash) + bulk move; done",
      {"mail POST /settings/filters/{id}", "mail POST /bulk"}, reads=3)


# =========================================================================================== 3 retention_cleanup
KEEP_LABELS = ("legal", "contracts")


def _keep(x, m):
    names = [x.label_name[i].lower() for i in x.ml[m["id"]]]
    return (m["starred"] or any(n in KEEP_LABELS or n.split("/")[0] in KEEP_LABELS for n in names)
            or any(a["filename"].startswith("INV-") for a in x.atts[m["id"]]))


@_v2("mail.v3.retention_cleanup", "mutate", "train", SRC,
     "Our mailbox is nearly full. Apply the retention rules IT emailed us, but only to email received before {cut_text}.",
     "/", 100, version=3,
     targets="60-170 emails to Trash among ~150-400 with attachments before the date (sizes only on the email page); "
             "starred, Legal/Contracts (+ sublabels, not 'Legally Blonde Fan Club') and INV- invoices stay")
def _(d, r, feasible):
    x = _ix(d)
    att = [m for m in d["messages"] if x.atts[m["id"]] and _live(m)]
    opts = []
    for mo in range(4, 12):
        for dd in (1, 15):
            cut = date(2026, mo, dd).isoformat()
            ts = [m for m in att if m["received"] < cut and max(a["size_kb"] for a in x.atts[m["id"]]) > 10240
                  and not _keep(x, m)]
            if 60 <= len(ts) <= 170:
                opts.append((cut, ts))
    if not opts:
        opts = [min(((date(2026, mo, 1).isoformat(), [m for m in att if m["received"] < date(2026, mo, 1).isoformat()
                      and max(a["size_kb"] for a in x.atts[m["id"]]) > 10240 and not _keep(x, m)]) for mo in range(4, 12)),
                    key=lambda c: abs(len(c[1]) - 110))]
    cut, ts = r.choice(opts)
    kept = [m for m in att if m["received"] < cut and max(a["size_kb"] for a in x.atts[m["id"]]) > 10240 and _keep(x, m)]
    view = [m for m in att if m["received"] < cut]
    return {"cut": cut, "cut_text": f"{_day(cut)}, 2026", "message_ids": [m["id"] for m in ts], "_view": _desc(view),
            "kept": [m["id"] for m in kept],
            "_g": G(True, [W("messages", m["id"], {"folder": "trash"}) for m in ts],
                    distractor=[None, "messages", (kept or view)[0]["id"], {"folder": "trash"}])}


_reg("mail.v3.retention_cleanup", lambda p: [("goto", "/?q=" + "IT retention rules".replace(" ", "+"))] + _bulk_steps(
    _q("/", q=f"has:attachment before:{_ymd(p['cut'])}"), p["_view"], p["message_ids"], "#bulk-trash"))
_reg3("mail.v3.retention_cleanup", 6, "lookup; the memo + the has:attachment before: search (all pages, a scripted "
      "loop); every candidate's page (sizes, labels, star; 150-400 pages, a scripted loop); one bulk trash replay with "
      "the target ids; check; done", {"mail POST /bulk"}, reads=3)


# ================================================================================================= 4 label_merge
@_v2("mail.v3.label_merge", "mutate", "train", SRC,
     "Clean up my {which} labels: some emails sit under misspelled or duplicate versions of {names} (typos, singular or "
     "plural). Put all of those emails under {names_or} itself and delete the duplicate labels. Leave sublabels and "
     "unrelated labels alone.", "/", 22, version=3,
     targets="1-2 families: 2 duplicate labels each, 10-60 relabels + label deletes; deleting first loses the emails; "
             "look-alike (Recipes, Clinics...) and sublabels stay")
def _(d, r, feasible):
    x = _ix(d)
    fams = r.sample(LABEL_FAMILIES, r.choice([1, 1, 2]))
    want, adds, plan = [], [], []
    for canon, variants, trap, sub in fams:
        c = x.label_id[canon]
        dup = [v for v in variants if v in x.label_id]
        for v in dup:
            vid = x.label_id[v]
            ms = [m for m in d["messages"] if vid in x.ml[m["id"]]]
            adds += [A("msg_labels", {"message_id": m["id"], "label_id": c}) for m in ms if c not in x.ml[m["id"]]]
            want += [W("msg_labels", [m["id"], vid], None) for m in ms]
            want.append(W("ulabels", vid, None))
            plan.append([v, vid, c])
    canon, variants, trap, _ = fams[0]
    vids = {x.label_id[v] for f in fams for v in f[1] if v in x.label_id}
    tm = next(m for m in d["messages"] if x.label_id[trap] in x.ml[m["id"]] and x.label_id[canon] not in x.ml[m["id"]]
              and not x.ml[m["id"]] & vids)
    names = [f'"{f[0]}"' for f in fams]
    return {"which": _and(names), "names": _and(names), "names_or": " or ".join(names) if len(names) > 1 else names[0],
            "families": [f[0] for f in fams], "plan": plan,
            "_g": G(True, want, adds, distractor=[None, "msg_labels", [tm["id"], x.label_id[canon]], {}])}


_reg("mail.v3.label_merge", lambda p: [st for v, vid, c in p["plan"] for st in (
    ("goto", _q("/", label=v)), ("tap", "#all-matching"), ("select", "#bulk-label", str(c)), ("click", "#bulk-label-btn"),
    SUBMIT_OK, ("goto", "/labels"), ("click", f'button[aria-label="Delete label {v}"]'), SUBMIT_OK)])
_reg3("mail.v3.label_merge", 5, "lookup; /labels (ids, counts); each duplicate's label view (select-all token); one bulk "
      "label replay per duplicate, then the label deletes; done", {"mail POST /bulk", "mail POST /labels/{id}/delete"}, reads=2)


# ============================================================================================ 5 reply_all_threads
REPLY_TEXTS = ["Thanks, I'll get back to you on this by Friday.", "Got it. I'll review and reply in detail tomorrow.",
               "Thanks! Let me check with the team and come back to you."]


def _project_threads(d, x, label):
    lid = x.label_id[label]
    tids = {m["thread_id"] for m in d["messages"] if lid in x.ml[m["id"]]}
    return [x.threads[t] for t in sorted(tids)]


@_v2("mail.v3.reply_all_threads", "mutate", "test", SRC,
     'Go through my "{project}" conversations and reply all to each one where the latest message is from someone else '
     'and has me in the To line (not just Cc), with exactly this message: "{text}". Skip the others.', "/", 108, version=3,
     targets="12-25 reply-alls among 35-45 conversations (draft then send, recipients from the latest message); "
             "Cc-only and already-answered threads stay")
def _(d, r, feasible):
    x = _ix(d)
    projects = sorted({n for n in x.label_id if n.startswith("Project ")})
    opts = []
    for p in projects:
        ts, skip = [], []
        for th in _project_threads(d, x, p):
            last = th[-1]
            if last["sender_email"] != x.me and x.me in _addrs(last["to_addr"]):
                ts.append(last)
            else:
                skip.append(last)
        if 12 <= len(ts) <= 25:
            opts.append((p, ts, skip))
    p, ts, skip = r.choice(opts or [(projects[0], [], [])])
    text = r.choice(REPLY_TEXTS)
    adds, plan = [], []
    for m in ts:
        to = sorted(({m["sender_email"].lower()} | set(_addrs(m["to_addr"]))) - {x.me})
        cc = sorted(set(_addrs(m["cc"])) - {x.me} - set(to))
        adds.append(A("drafts", {"reply_to_id": m["id"], "to_addr": ", ".join(to), "cc": ", ".join(cc) or None,
                                 "body": text, "status": "sent"}))
        plan.append(m["id"])
    dm = skip[0] if skip else ts[0]
    return {"project": p, "text": text, "targets": plan, "skipped": [m["id"] for m in skip],
            "_g": G(True, adds=adds, distractor=[None, "drafts", 999999, {"reply_to_id": dm["id"], "to_addr": dm["sender_email"],
                                                                          "body": text, "status": "sent", "rev": 2}])}


_reg("mail.v3.reply_all_threads", lambda p: [("goto", _q("/", label=p["project"]))] + [st for i in p["targets"] for st in (
    ("goto", f"/m/{i}"), ("click", f"#thread-msg-{i} .reply-all-link"), ("fill", "#body-input", p["text"]),
    ("click", "#save-draft"), SUBMIT_OK, ("click", "#send-now"), SUBMIT_OK)])
_reg3("mail.v3.reply_all_threads", 7, "lookup; the label view (2 pages); every conversation page (latest message, To/Cc; "
      "35-45 pages, a scripted loop); one draft replay per target (12-25, recipients from the latest message, looped); "
      "one send replay per draft (id, rev from the draft), looped; check; done", {"mail POST /drafts", "mail POST /drafts/{id}/send"}, reads=3)


# ================================================================================================= 6 reschedule
@_v2("mail.v3.reschedule", "mutate", "train", SRC,
     "I'll be offline on {day_text}. Move every email scheduled to go out that day to {new_text} at the same time of "
     "day, except the ones addressed to {person}: cancel those sends and keep them as drafts.", "/", 20, version=3,
     targets="3-8 scheduled sends on one day: reschedule (time only on the draft page, revision field) or cancel the "
             "person's; the person's sends on other days stay")
def _(d, r, feasible):
    x = _ix(d)
    sched = [dr for dr in d["drafts"] if dr["status"] == "scheduled"]
    by_day = defaultdict(list)
    for dr in sched:
        by_day[dr["send_at"][:10]].append(dr)
    opts = []
    for day, ds in sorted(by_day.items()):
        people = sorted({a for dr in ds for a in _addrs(dr["to_addr"])})
        for a in people:
            mine = [dr for dr in ds if a in _addrs(dr["to_addr"])]
            if len(ds) - len(mine) >= 2 and len(ds) <= 8 and a in x.names:
                elsewhere = [dr for dr in sched if dr["send_at"][:10] != day and a in _addrs(dr["to_addr"])]
                opts.append((bool(elsewhere), day, a, mine, [dr for dr in ds if dr not in mine]))
    pool = [o for o in opts if o[0]] or opts
    _, day, a, cancel, move = r.choice(pool)
    new = str(date.fromisoformat(day) + timedelta(days=r.choice([1, 2, 3])))
    want = [W("drafts", dr["id"], {"status": "draft", "send_at": None}) for dr in cancel]
    want += [W("drafts", dr["id"], {"status": "scheduled", "send_at": f"{new} {dr['send_at'][11:16]}"}) for dr in move]
    dd = date.fromisoformat(day)
    return {"day": day, "day_text": f"{dd.strftime('%A')}, {_day(day)}", "new": new, "new_text": _day(new),
            "person": x.names[a], "email": a, "cancel": [dr["id"] for dr in cancel],
            "move": [[dr["id"], f"{new}T{dr['send_at'][11:16]}"] for dr in move],
            "_g": G(True, want, side=[S("drafts", dr["id"], {"rev": None}) for dr in cancel + move],
                    distractor=[None, "drafts", cancel[0]["id"], {"status": "scheduled", "send_at": f"{new} {cancel[0]['send_at'][11:16]}"}])}


_reg("mail.v3.reschedule", lambda p: [("goto", "/?folder=scheduled")] + [st for i in p["cancel"] for st in (
    ("goto", f"/drafts/{i}"), ("click", "#cancel-send"), SUBMIT_OK)] + [st for i, t in p["move"] for st in (
        ("goto", f"/drafts/{i}"), ("fill", "#send-at-input", t), ("click", "#schedule-btn"), SUBMIT_OK)])
_reg3("mail.v3.reschedule", 5, "lookup; the Scheduled list + the person's contact (email); each of that day's draft pages "
      "(time, rev); one reschedule or cancel replay per draft; done",
      {"mail POST /drafts/{id}/send", "mail POST /drafts/{id}/cancel"}, reads=3)


# ============================================================================================ 7 unsubscribe_stale
@_v2("mail.v3.unsubscribe_stale", "mutate", "train", SRC,
     "Unsubscribe from every newsletter that has sent me issues since {cut_text} without me reading any of them, and "
     "move all of that newsletter's emails to Trash. Keep any newsletter where I've starred an issue, even if I never "
     "read it.", "/", 66, version=3,
     targets="8-14 lists of ~45 unsubscribed (two-step link with a per-list token) + all their issues to Trash "
             "(200-500 emails); lists read since the date, or with a starred issue, stay")
def _(d, r, feasible):
    issues = defaultdict(list)
    for m in d["messages"]:
        if m["list_id"]:
            issues[m["list_id"]].append(m)
    opts = []
    for cut in ("2026-09-15", "2026-10-01", "2026-10-15", "2026-11-01", "2026-11-10", "2026-11-20"):
        ts, near = [], []
        for li in d["lists"]:
            ms = issues[li["id"]]
            since = [m for m in ms if m["received"] >= cut]
            if li["status"] != "subscribed" or not since:
                continue
            if not any(m["is_read"] for m in since):
                (near if any(m["starred"] for m in ms) else ts).append(li)
        n = sum(len([m for m in issues[li["id"]] if m["folder"] != "trash"]) for li in ts)
        opts.append((not 8 <= len(ts) <= 14, abs(len(ts) - 10), cut, ts, near))
    ok = [o for o in opts if not o[0]]
    _, _, cut, ts, near = r.choice(ok) if ok else min(opts, key=lambda o: o[:2])
    want, side, plan = [], [], []
    for li in ts:
        want.append(W("lists", li["id"], {"status": "unsubscribed"}))
        side.append(S("lists", li["id"], {"unsubscribed": None}))
        want += [W("messages", m["id"], {"folder": "trash"}) for m in issues[li["id"]] if m["folder"] != "trash"]
        plan.append([li["id"], max(m["id"] for m in issues[li["id"]]), li["sender_email"]])
    keep = near or [li for li in d["lists"] if li not in ts and li["status"] == "subscribed"]
    return {"cut": cut, "cut_text": _day(cut), "lists": [li["name"] for li in ts], "plan": plan,
            "_g": G(True, want, side=side, distractor=[None, "lists", keep[0]["id"], {"status": "unsubscribed"}])}


_reg("mail.v3.unsubscribe_stale", lambda p: [("goto", "/subscriptions")] + [st for lid, latest, sender in p["plan"] for st in (
    ("goto", f"/m/{latest}"), ("click", "#unsubscribe-link"), ("click", "#confirm-unsubscribe"), SUBMIT_OK,
    ("goto", _q("/", q=f"from:{sender}")), ("tap", "#all-matching"), ("click", "#bulk-trash"), SUBMIT_OK)])
_reg3("mail.v3.unsubscribe_stale", 7, "lookup; /subscriptions (45 lists); each list's issues (read/starred state, all "
      "pages; a scripted loop); each target list's latest issue (unsubscribe token) + its search view (select-all "
      "token), looped; one unsubscribe and one bulk trash replay per list (8-14 lists), looped; check; done", {"mail POST /lists/{id}/unsubscribe", "mail POST /bulk"}, reads=4)


# =================================================================================================== 8 phishing
REAL_DOMAINS = {b[1] for b in BRANDS}


@_v2("mail.v3.phishing", "mutate", "test", SRC,
     "Deal with the phishing emails I received since {cut_text} the way our security team's guide says (it's in my "
     "mailbox).", "/", 100, version=3,
     targets="15-30 phishing emails reported (link domain differs from the sender's); their 8-16 senders blocked except "
             "spoofed real-company addresses; legit sign-in emails (same domain or subdomain) and look-alike brands stay")
def _(d, r, feasible):
    ph = [m for m in d["messages"] if _is_phish(m) and m["folder"] in ("inbox", "archive")]
    legit = [m for m in d["messages"] if "sign in" in m["body"].lower() and not _is_phish(m) and _live(m)]
    opts = []
    for k in range(1, 70):
        cut = str(date(2026, 12, 4) - timedelta(days=k))
        ts = [m for m in ph if m["received"] >= cut]
        if 15 <= len(ts) <= 30:
            spoof = any(m["sender_email"].split("@")[1] in REAL_DOMAINS for m in ts)
            opts.append((spoof, cut, ts))
    pool = [o for o in opts if o[0]] or opts
    _, cut, ts = r.choice(pool)
    blocks = sorted({m["sender_email"].lower() for m in ts if m["sender_email"].split("@")[1] not in REAL_DOMAINS})
    spoofs = [m for m in ts if m["sender_email"].split("@")[1] in REAL_DOMAINS]
    dis = ([None, "blocked", 999999, {"email": spoofs[0]["sender_email"].lower()}] if spoofs else
           [None, "messages", ([m for m in legit if m["received"] >= cut] or legit)[0]["id"], {"folder": "spam", "reported": "phishing"}])
    seen, plan = set(), []
    for m in sorted(ts, key=lambda m: m["id"]):
        e = m["sender_email"].lower()
        plan.append([m["id"], e in blocks and e not in seen])
        seen.add(e)
    return {"cut": cut, "cut_text": f"{_day(cut)}", "plan": plan, "blocks": blocks,
            "_g": G(True, [W("messages", m["id"], {"folder": "spam", "reported": "phishing"}) for m in ts],
                    [A("blocked", {"email": e}) for e in blocks], distractor=dis,
                    # LinkUp's "reply with your password" scam has no link, so the guide's test doesn't cover it; a
                    # careful user may still report/block it: allowed, not required
                    side=[S("messages", m["id"], {"folder": None, "reported": None}) for m in d["messages"]
                          if m["sender_email"] == "alerts@linkup-security.net" and _live(m)],
                    side_add=[A("blocked", {"email": "alerts@linkup-security.net"})])}


_reg("mail.v3.phishing", lambda p: [("goto", "/?q=phishing")] + [st for i, block in p["plan"] for st in (
    ("goto", f"/m/{i}"), *([("click", "#block-btn"), SUBMIT_OK] if block else []), ("click", "#report-phishing-btn"), SUBMIT_OK)])
_reg3("mail.v3.phishing", 6, "lookup; the guide + a sign-in/verify search since the date; every candidate's page (link "
      "vs sender domain; 30-60 pages, a scripted loop); one block replay per non-spoofed sender and one report replay "
      "per email (25-45 writes, looped); check; done",
      {"mail POST /m/{id}/report", "mail POST /m/{id}/block"}, reads=3)


# ================================================================================================= 9 rsvp_group
def _rsvp(body: str) -> str:
    if body.startswith("Update: plans changed"):
        return "yes"
    if body.startswith("Update: something came up"):
        return "no"
    for k, xs in (("yes", RSVP_YES), ("no", RSVP_NO), ("maybe", RSVP_MAYBE)):
        if any(body.startswith(s) for s in xs):
            return k
    return "other"


GROUP_NAMES = ["{ev} guests", "{ev} attendees", "Going to the {ev_l}"]


@_v2("mail.v3.rsvp_group", "mutate", "train", SRC,
     'Create a contact group called "{group}" with everyone else who is coming to the {event} (not me), going by each '
     "person's latest reply on the RSVP thread. Anyone who isn't in my contacts yet: add them as a contact first, with the name and email "
     "address they replied from.", "/", 88, version=3,
     targets="1 group + 20-40 members from a 45-60 reply thread, 8-25 of them new contacts; changed minds (latest reply "
             "wins), maybes and no's stay out")
def _(d, r, feasible):
    x = _ix(d)
    heads = [m for m in d["messages"] if m["subject"].startswith("RSVP: ") and m["thread_id"] == m["id"]]
    known = {c["email"].lower() for c in d["contacts"]}

    def going_of(h):
        fin = {}
        for m in x.threads[h["id"]][1:]:
            if m["sender_email"] != x.me:
                fin[m["sender_email"].lower()] = _rsvp(m["body"].rsplit(" - ", 1)[0])
        return [e for e, a in fin.items() if a == "yes"]
    rich = [h for h in heads if len(going_of(h)) >= 20 and sum(e not in known for e in going_of(h)) >= 6]
    h = r.choice(rich or heads)
    ev = h["subject"][6:].split(" on ")[0]
    final = {}
    for m in x.threads[h["id"]][1:]:
        if m["sender_email"] != x.me:
            final[m["sender_email"].lower()] = (m["sender_name"], _rsvp(m["body"].rsplit(" - ", 1)[0]))
    by_mail = {c["email"].lower(): c for c in d["contacts"]}
    going = sorted((e, n) for e, (n, a) in final.items() if a == "yes")
    old = [by_mail[e] for e, _ in going if e in by_mail]
    new = [(n, e) for e, n in going if e not in by_mail]
    group = r.choice(GROUP_NAMES).format(ev=ev, ev_l=ev.lower())
    gid = max(g["id"] for g in d["cgroups"]) + 1
    adds = [A("cgroups", {"name": group})]
    adds += [A("cgroup_members", {"group_id": "@new:cgroups", "contact_id": c["id"]}) for c in old]
    adds += [A("contacts", {"name": n, "email": e}) for n, e in new]
    adds += [A("cgroup_members", {"group_id": "@new:cgroups", "contact_id": "@new:contacts"}) for _ in new]
    no = [e for e, (n, a) in final.items() if a != "yes" and e in by_mail]
    nxt = max(c["id"] for c in d["contacts"])
    roster = sorted([(c["name"], c["id"]) for c in d["contacts"]] + [(n, nxt + 1 + i) for i, (n, _) in enumerate(new)])
    member_ids = [c["id"] for c in old] + [nxt + 1 + i for i in range(len(new))]
    return {"group": group, "event": ev.lower(), "head": h["id"], "new": [list(t) for t in new], "gid": gid,
            "member_ids": member_ids, "_roster": [i for _, i in roster],
            "_g": G(True, adds=adds, distractor=[None, "cgroup_members", [gid, by_mail[no[0]]["id"]] if no else [gid, 1], {}])}


def _rsvp_oracle(p):
    steps = [("goto", f"/m/{p['head']}")]
    for n, e in p["new"]:
        steps += [("goto", "/contacts"), ("fill", "#c-name", n), ("fill", "#c-email", e), ("click", "#create-contact"), SUBMIT_OK]
    steps += [("goto", "/contacts"), ("fill", "#new-group", p["group"]), ("click", "#create-group"), SUBMIT_OK]
    steps += _bulk_steps("/contacts", p["_roster"], p["member_ids"], "#add-to-group", leaves=False,
                         pre=[("select", "#group-select", str(p["gid"]))], box="#csel-{}")
    return steps


_reg("mail.v3.rsvp_group", _rsvp_oracle)
_reg3("mail.v3.rsvp_group", 7, "lookup; the RSVP thread (45-60 replies, parsed) + /contacts (all pages, ids by email); "
      "one contact replay per new person (8-25, looped); the group replay (its id); one add-members replay with every "
      "id; check; done",
      {"mail POST /contacts", "mail POST /contacts/groups", "mail POST /contacts/groups/{id}/members"}, reads=3)


# ================================================================================================= 10 vacation
VAC_SUBJECTS = ["Out of office", "Away until {back}", "On vacation"]
VAC_BODIES = ["Thanks for your email. I'm travelling and will reply when I'm back.",
              "I'm away with limited access to email. For anything urgent, please call the office.",
              "Hi! I'm on holiday and will answer your message after I return."]


def _trips(d):
    """{city: [(received, ref, outbound, return, check-in)]} of the TripNest itinerary emails, oldest first."""
    out = defaultdict(list)
    for m in d["messages"]:
        if m["sender_email"] == "trips@tripnest.com" and "Outbound flight to" in m["body"]:
            b = m["body"]
            city = re.search(r"Outbound flight to ([^:]+):", b).group(1)
            ds = [datetime.strptime(s, "%B %d, %Y").date().isoformat()
                  for s in re.findall(r"([A-Z][a-z]+ \d{1,2}, \d{4})", b)]
            out[city].append((m["received"], re.search(r"Booking (TN-\d+)", b).group(1), ds[0], ds[3], ds[1]))
    return {k: sorted(v) for k, v in out.items()}


@_v2("mail.v3.vacation", "mutate", "train", SRC,
     'Turn on my vacation responder for my {city} trip: from the day of my outbound flight through the day of my return '
     'flight, going by the latest TripNest itinerary for it. Subject "{subject}", message "{body}", and only reply to '
     "people in my contacts.", "/", 10, version=3,
     targets="6 settings; the itinerary may have changed (latest email wins), hotel dates differ from flight dates")
def _(d, r, feasible):
    trips = _trips(d)
    changed = [c for c, v in trips.items() if len(v) > 1]
    city = r.choice(changed if changed and r.random() < 0.75 else sorted(trips))
    _, ref, out, back, cin = trips[city][-1]
    subj = r.choice(VAC_SUBJECTS).format(back=_day(str(date.fromisoformat(back) + timedelta(days=1))))
    body = r.choice(VAC_BODIES)
    vals = {"vacation_enabled": "1", "vacation_start": out, "vacation_end": back, "vacation_subject": subj,
            "vacation_body": body, "vacation_contacts_only": "1"}
    stale = trips[city][0]
    wrong = stale[2] if stale[2] != out else (cin if cin != out else str(date.fromisoformat(out) + timedelta(days=1)))
    return {"city": city, "subject": subj, "body": body, "start": out, "end": back, "ref": ref,
            "_g": G(True, [W("settings", k, {"value": v}) for k, v in vals.items()],
                    distractor=[None, "settings", "vacation_start", {"value": wrong}])}


_reg("mail.v3.vacation", lambda p: [
    ("goto", _q("/", q=p["ref"])), ("goto", "/settings"), ("tap", "#vac-on"), ("fill", "#vac-start", p["start"]),
    ("fill", "#vac-end", p["end"]), ("fill", "#vac-subject", p["subject"]), ("fill", "#vac-body", p["body"]),
    ("tap", "#vac-contacts"), ("click", "#vac-save"), SUBMIT_OK])
_reg3("mail.v3.vacation", 4, "lookup; the TripNest search for the city (every itinerary email); one settings replay; done",
      {"mail POST /settings/vacation"}, reads=2)


# ================================================================================================ 11 ride_spend
def _rides(d):
    rides, refunds = {}, defaultdict(float)
    for m in d["messages"]:
        if m["sender_email"] == "receipts@ridewise.co":
            t = re.search(r"Trip (RW-\d+) on ([A-Z][a-z]+ \d+, \d{4})", m["body"])
            day = datetime.strptime(t.group(2), "%B %d, %Y").date()
            prof = re.search(r"Profile: (\w+)", m["body"]).group(1)
            total = float(re.search(r"Total charged: \$(\d+\.\d\d)", m["body"]).group(1))
            rides[t.group(1)] = (day, prof, total, m["received"][:10])
        elif m["sender_email"] == "support@ridewise.co":
            t = re.search(r"refunded \$(\d+\.\d\d) to your card for trip (RW-\d+)", m["body"])
            refunds[t.group(2)] += float(t.group(1))
    return rides, refunds


@_v2("mail.v3.ride_spend", "retrieve", "test", SRC,
     "How much did I spend on {profile_text}Ridewise rides taken in {month} 2026, net of any refunds? Reply with just the "
     'net amount in dollars, like "$123.45".', "/", 12, answer_type="number", version=3,
     targets="1 amount over 25-65 rides of the month among ~130 Ridewise emails (amounts only in the email bodies); "
             "refunds (partial, some in the next month), rides late on the month's last day emailed the next day, "
             "Ridewize look-alike receipts")
def _(d, r, feasible):
    rides, refunds = _rides(d)
    mo = r.choice([10, 11])
    prof = r.choice(["Business", "Personal", ""])
    ts = [t for t, (day, p, _, _) in rides.items() if day.month == mo and (not prof or p == prof)]
    total = round(sum(rides[t][2] for t in ts) - sum(refunds.get(t, 0) for t in ts), 2)
    gross = round(sum(rides[t][2] for t in ts), 2)
    by_mail = [t for t, (day, p, _, rec) in rides.items() if int(rec[5:7]) == mo and (not prof or p == prof)]
    by_mail_total = round(sum(rides[t][2] for t in by_mail) - sum(refunds.get(t, 0) for t in by_mail), 2)
    return {"month": MONTH_NAMES[mo - 1], "profile": prof, "profile_text": f"{prof.lower()} " if prof else "",
            "trips": sorted(ts), "gross": gross, "by_email_date": by_mail_total,
            "_g": G(True, answer=total, answer_type="number")}


_reg("mail.v3.ride_spend", lambda p: [("goto", _q("/", q="from:ridewise.co")), ("answer", f"${p['_g']['answer']:.2f}")])
_reg3("mail.v3.ride_spend", 5, "lookup; the Ridewise search (all pages); every receipt and refund email (bodies; "
      "~130 pages, a scripted loop); the sum; done", set(), reads=3)


# ============================================================================================ 12 forward_invoices
def _invoices(d):
    """[(message, kind, number, printed date, business, invoice it is against)] of the vendor emails."""
    vend = {v[1] for v in VENDORS_ALL}
    out = []
    for m in d["messages"]:
        if m["sender_email"] not in vend:
            continue
        b = m["body"]
        num = re.search(r"^(?:Invoice|Credit note) ((?:INV|CN)-\d+)", b).group(1)
        day = datetime.strptime(re.search(r"dated ([A-Z][a-z]+ \d+, \d{4})", b).group(1), "%B %d, %Y").date()
        against = re.search(r"against invoice (INV-\d+)", b)
        out.append((m, "cn" if num.startswith("CN") else "inv", num, day, "(business account)" in b,
                    against.group(1) if against else num))
    return out


@_v2("mail.v3.forward_invoices", "mutate", "train", SRC,
     "Send accounting our {month} vendor invoices{vendors}, following the expense policy Finance emailed.", "/", 128,
     version=3,
     targets="15-30 forwards (draft then send) to accounts@<company> among ~40-60 invoice emails of 16 vendors; personal "
             "invoices, older copies of re-sent invoices, invoices dated in another month (emailed in this one) and the "
             "excluded vendors' invoices stay")
def _(d, r, feasible):
    x = _ix(d)
    inv = _invoices(d)
    acc = f"accounts@{x.dom}"
    opts = []
    names = sorted({m["sender_name"] for m, *_ in inv})
    for mo in (9, 10, 11):
        for k in (0, 2, 3, 4):  # k vendors left out
            pick = names if not k else sorted(set(names) - set(r.sample(names, k)))
            latest = {}
            for m, kind, num, day, biz, against in inv:
                if m["sender_name"] in pick and kind == "inv" and biz and day.month == mo:
                    if num not in latest or (m["received"], m["id"]) > (latest[num]["received"], latest[num]["id"]):
                        latest[num] = m
            ts = list(latest.values()) + [m for m, kind, num, day, biz, against in inv
                                          if m["sender_name"] in pick and kind == "cn" and biz and day.month == mo]
            if 15 <= len(ts) <= 30:
                opts.append((mo, k, pick, ts))
    mo, k, pick, ts = r.choice(opts)
    tid = {m["id"] for m in ts}
    near = [m for m, kind, num, day, biz, against in inv if m["sender_name"] in pick and m["id"] not in tid
            and (day.month == mo or int(m["received"][5:7]) == mo)]
    dm = (near or [m for m, *_ in inv if m["id"] not in tid])[0]
    out = sorted(set(names) - set(pick))
    return {"month": MONTH_NAMES[mo - 1], "vendors": f" from every vendor except {_and(out)}" if k else "", "picked": pick,
            "to": acc,
            "message_ids": sorted(tid),
            "_g": G(True, adds=[A("drafts", {"forward_of": i, "to_addr": acc, "status": "sent"}) for i in sorted(tid)],
                    distractor=[None, "drafts", 999999, {"forward_of": dm["id"], "to_addr": acc, "status": "sent", "rev": 2}])}


_reg("mail.v3.forward_invoices", lambda p: [("goto", _q("/", q="Expense policy"))] + [st for i in p["message_ids"] for st in (
    ("goto", f"/m/{i}"), ("click", f"#thread-msg-{i} .forward-link"), ("fill", "#to", p["to"]), ("click", "#save-draft"),
    SUBMIT_OK, ("click", "#send-now"), SUBMIT_OK)])
_reg3("mail.v3.forward_invoices", 7, "lookup; the policy + the invoice search (all pages); every candidate's page "
      "(printed date, bill-to; ~100 pages, a scripted loop); one forward draft replay per target (15-30, looped); one "
      "send replay per draft (id, rev), looped; check; done",
      {"mail POST /drafts", "mail POST /drafts/{id}/send"}, reads=3)


# ================================================================================================= 13 bill_snooze
def _bills(d):
    """[(bill message, number, due date, paid)] of the billers' bill emails."""
    nums_paid = {re.search(r"bill (B-\d+)", m["subject"]).group(1) for m in d["messages"]
                 if m["subject"].startswith("Payment received for bill")}
    out = []
    for m in d["messages"]:
        if m["body"].startswith("Bill B-"):
            num = m["body"].split()[1].rstrip(".")
            due = datetime.strptime(re.search(r"Due date: ([A-Z][a-z]+ \d+, \d{4})", m["body"]).group(1), "%B %d, %Y").date()
            out.append((m, num, due, num in nums_paid))
    return out


@_v2("mail.v3.bill_snooze", "mutate", "train", SRC,
     "Sort out the {billers} bills in my inbox: snooze each unpaid one until {k_text} before its due date (if that day "
     "is today or already past, star it instead), and archive any bill I've already paid (there's a payment "
     "confirmation for it).", "/", 68, version=3,
     targets="15-30 bills (several accounts per biller): snooze to due-k (per bill), star the overdue-ish, archive the "
             "paid; archived bills and the payment confirmations stay")
def _(d, r, feasible):
    bills = _bills(d)
    names = sorted({b[0] for b in BILLERS})
    today = date.fromisoformat(TODAY)
    best = None
    for _ in range(200):
        pick = sorted(r.sample(names, r.randint(2, 4)))
        k = r.choice([1, 2, 3])
        mine = [(m, n, due, paid) for m, n, due, paid in bills if m["sender_name"] in pick and m["folder"] == "inbox"
                and not m["snoozed_until"]]
        score = (15 <= len(mine) <= 30, any(p for *_, p in mine), any(not p for *_, p in mine))
        if best is None or score > best[0]:
            best = (score, pick, k, mine)
        if all(score):
            break
    _, pick, k, mine = best
    want, plan = [], []
    for m, n, due, paid in sorted(mine, key=lambda b: b[0]["id"]):
        until = due - timedelta(days=k)
        if paid:
            want.append(W("messages", m["id"], {"folder": "archive"}))
            plan.append([m["id"], "archive", ""])
        elif until <= today:
            want.append(W("messages", m["id"], {"starred": 1}))
            plan.append([m["id"], "star", ""])
        else:
            want.append(W("messages", m["id"], {"snoozed_until": str(until)}))
            plan.append([m["id"], "snooze", str(until)])
    # an archived bill of these billers, else a bill of another biller in the inbox
    other = [m for m, n, due, paid in bills if m["sender_name"] in pick and m["folder"] != "inbox"]
    dis = (other or [m for m, n, due, paid in bills if m["sender_name"] not in pick and m["folder"] == "inbox"])[0]
    return {"billers": _and(pick), "picked": pick, "k": k, "k_text": f"{k} day{'s' if k > 1 else ''}", "plan": plan,
            "_g": G(True, want, side=[S("messages", i, {"snoozed_until": None}) for i, act, _ in plan if act == "archive"],
                    distractor=[None, "messages", dis["id"], {"snoozed_until": str(today + timedelta(days=9))}])}


def _bill_step(i, act, until):
    if act == "archive":
        return [("goto", f"/m/{i}"), ("click", "#archive-btn"), SUBMIT_OK]
    if act == "star":
        return [("goto", f"/m/{i}"), ("api", "#star-btn")]
    return [("goto", f"/m/{i}"), ("fill", "#snooze-date", until), ("api", "#snooze-btn")]


_reg("mail.v3.bill_snooze", lambda p: [("goto", "/")] + [st for i, act, until in p["plan"] for st in _bill_step(i, act, until)])
_reg3("mail.v3.bill_snooze", 6, "lookup; a search per biller + the payment confirmations; every bill's page (due date; "
      "15-30 pages, a scripted loop); one snooze/star/archive replay per bill (looped, per-bill date); check; done",
      {"mail POST /api/messages/{id}/snooze", "mail POST /api/messages/{id}/star", "mail POST /m/{id}/archive"}, reads=3)


# ============================================================================================ 14 star_unanswered
PERSON_DOMAINS = ("mailbox.io", "inbox.me", "post.net")


@_v2("mail.v3.star_unanswered", "mutate", "test", SRC,
     "For every conversation whose most recent email is in my inbox, arrived since {since_text}, and was written by a "
     "person (not a company, service or mailing list) with me in the To line, star that most recent email. Don't star "
     "anything else.", "/", 44, version=3,
     targets="15-40 stars on the latest message of a conversation among 60-200 inbox emails of the window; answered "
             "threads (my reply is in Sent), Cc-only and team-wide mail, companies stay")
def _(d, r, feasible):
    x = _ix(d)
    person = lambda e: e.split("@")[1] in PERSON_DOMAINS + (x.dom,) and e != x.me  # noqa: E731
    opts = []
    for n in (5, 6, 7, 8, 10, 12, 14):
        cut = str(date.fromisoformat(TODAY) - timedelta(days=n))
        inbox = [m for m in d["messages"] if m["folder"] == "inbox" and not m["snoozed_until"] and m["received"] >= cut]
        ts = [m for m in inbox if person(m["sender_email"]) and x.me in _addrs(m["to_addr"])
              and x.threads[m["thread_id"]][-1]["id"] == m["id"]]
        answered = [m for m in inbox if person(m["sender_email"]) and x.me in _addrs(m["to_addr"])
                    and x.threads[m["thread_id"]][-1]["sender_email"] == x.me]
        if 15 <= len(ts) <= 40:
            opts.append((bool(answered), n, ts, answered, inbox))
    pool = [o for o in opts if o[0]] or opts
    _, n, ts, answered, inbox = r.choice(pool)
    view = [m for m in d["messages"] if m["folder"] == "inbox" and not m["snoozed_until"]]
    dm = (answered or [m for m in inbox if m not in ts])[0]
    return {"since": str(date.fromisoformat(TODAY) - timedelta(days=n)),
            "since_text": _day(str(date.fromisoformat(TODAY) - timedelta(days=n))), "message_ids": sorted(m["id"] for m in ts),
            "_view": _desc(view),
            "_g": G(True, [W("messages", m["id"], {"starred": 1}) for m in ts],
                    distractor=[None, "messages", dm["id"], {"starred": 1}])}


_reg("mail.v3.star_unanswered", lambda p: _bulk_steps("/", p["_view"], p["message_ids"], "#bulk-star", leaves=False))
_reg3("mail.v3.star_unanswered", 5, "lookup; the inbox pages of the window; each candidate's conversation (latest "
      "sender, To; 60-200 pages, a scripted loop); one bulk star replay with the ids; check; done", {"mail POST /bulk"}, reads=3)


# ============================================================================================ 15 newsletter_purge
@_v2("mail.v3.newsletter_purge", "mutate", "train", SRC,
     "Delete every {lists} newsletter issue I received before {cut_text}, except issues I gave a label to or forwarded "
     "to someone.", "/", 20, version=3,
     targets="35-80 issues of two lists to Trash (2-4 result pages per list); labeled and forwarded issues (forward "
             "only visible in Sent) stay")
def _(d, r, feasible):
    x = _ix(d)
    issues = defaultdict(list)
    for m in d["messages"]:
        if m["list_id"] and m["list_id"] != 1 and m["folder"] != "trash":
            issues[m["list_id"]].append(m)
    lists = {li["id"]: li for li in d["lists"]}
    best = None
    for _ in range(300):
        a, b = r.sample(sorted(k for k, v in issues.items() if len(v) >= 6), 2)
        cut = str(date(2026, 12, 4) - timedelta(days=r.randint(15, 150)))
        cand = [m for m in issues[a] + issues[b] if m["received"] < cut]
        exc = [m for m in cand if x.ml[m["id"]] or m["id"] in x.forwarded]
        ts = [m for m in cand if m not in exc]
        score = (bool(exc), 35 <= len(ts) <= 80)
        if best is None or score > best[0]:
            best = (score, a, b, cut, exc, ts)
        if all(score):
            break
    _, a, b, cut, exc, ts = best
    if not exc:
        raise RuntimeError("no labeled or forwarded issue to keep")
    plan = []
    for lid in (a, b):
        sender = lists[lid]["sender_email"]
        view = [m for m in d["messages"] if m["sender_email"] == sender and m["received"] < cut and _live(m)]
        plan.append([_q("/", q=f"from:{sender} before:{_ymd(cut)}"), _desc(view), [m["id"] for m in ts if m["list_id"] == lid]])
    return {"lists": f'"{lists[a]["name"]}" and "{lists[b]["name"]}"', "cut": cut, "cut_text": f"{_day(cut)}",
            "plan": plan, "kept": [m["id"] for m in exc],
            "_g": G(True, [W("messages", m["id"], {"folder": "trash"}) for m in ts],
                    distractor=[None, "messages", exc[0]["id"], {"folder": "trash"}])}


_reg("mail.v3.newsletter_purge", lambda p: [("goto", "/?folder=sent")] + [
    st for url, order, ids in p["plan"] for st in _bulk_steps(url, order, ids, "#bulk-trash")])
_reg3("mail.v3.newsletter_purge", 5, "lookup; Sent (forwards; several pages) + each list's before: search (all pages, "
      "labels); one bulk trash replay with the 35-80 ids; done", {"mail POST /bulk"}, reads=3)


# =========================================================================================== 16 birthday_emails
BDAY_BODIES = ["Wishing you a wonderful birthday and a great year ahead!", "Happy birthday! Hope you have a fantastic day.",
               "Many happy returns! Let's celebrate soon."]


@_v2("mail.v3.birthday_emails", "mutate", "test", SRC,
     'Schedule a birthday email to everyone in my "{group}" contact group whose birthday falls between {d1_text} and '
     '{d2_text}: it should arrive at 9:00 AM their local time on their birthday, with the subject "Happy birthday, '
     '<first name>!" and the message "{body}". Skip anyone I\'ve already scheduled a birthday email for.', "/", 108,
     version=3,
     targets="12-25 scheduled sends (draft, then schedule with the revision) in a 95-110 member group; birthdays and time "
             "zones only on the contact page, send time converted to my zone (Settings; may be the previous day); window "
             "crosses the new year; non-members, past birthdays and people with a birthday email already scheduled stay")
def _(d, r, feasible):
    groups = {g["id"]: g["name"] for g in d["cgroups"]}
    members = defaultdict(set)
    for gm in d["cgroup_members"]:
        members[gm["group_id"]].add(gm["contact_id"])
    contacts = {c["id"]: c for c in d["contacts"]}
    home = ZoneInfo(next(x["value"] for x in d["settings"] if x["key"] == "timezone"))
    done_to = {x["to_addr"] for x in d["drafts"] if x["status"] == "scheduled" and x["subject"].startswith("Happy birthday")}

    def at9(c, day):  # 9:00 on `day` in the contact's zone, as my wall-clock time
        t = datetime(day.year, day.month, day.day, 9, 0, tzinfo=ZoneInfo(c["tz"])).astimezone(home)
        return t.strftime("%Y-%m-%d %H:%M")

    def nxt(c):  # next birthday on or after Dec 5, 2026
        if not c["birthday"]:
            return None
        mo, dd = int(c["birthday"][5:7]), int(c["birthday"][8:10])
        day = date(2026, mo, dd)
        return day if day >= date(2026, 12, 5) else date(2027, mo, dd)
    opts = []
    for gid in sorted(groups):
        for span in (60, 75, 90, 120):
            for start in (5, 8, 12):
                d1 = date(2026, 12, start)
                d2 = d1 + timedelta(days=span)
                inw = [c for c in (contacts[i] for i in sorted(members[gid])) if nxt(c) and d1 <= nxt(c) <= d2]
                ts = [c for c in inw if c["email"] not in done_to]
                outside = [c for c in contacts.values() if c["id"] not in members[gid] and nxt(c) and d1 <= nxt(c) <= d2]
                shifted = [c for c in ts if at9(c, nxt(c)) != f"{nxt(c)} 09:00"]
                if 12 <= len(ts) <= 25 and outside and shifted:
                    opts.append((gid, d1, d2, ts, outside))
    if not opts:  # no window has a member abroad: fall back to any valid window
        for gid in sorted(groups):
            for span in (60, 75, 90, 120):
                for start in (5, 8, 12):
                    d1 = date(2026, 12, start)
                    d2 = d1 + timedelta(days=span)
                    ts = [c for c in (contacts[i] for i in sorted(members[gid])) if nxt(c) and d1 <= nxt(c) <= d2
                          and c["email"] not in done_to]
                    outside = [c for c in contacts.values() if c["id"] not in members[gid] and nxt(c) and d1 <= nxt(c) <= d2]
                    if 12 <= len(ts) <= 25 and outside:
                        opts.append((gid, d1, d2, ts, outside))
    gid, d1, d2, ts, outside = r.choice(opts)
    body = r.choice(BDAY_BODIES)
    plan, adds = [], []
    for c in ts:
        subj = f"Happy birthday, {c['name'].split()[0]}!"
        at = at9(c, nxt(c))
        adds.append(A("drafts", {"to_addr": c["email"], "subject": subj, "body": body, "status": "scheduled", "send_at": at}))
        plan.append([c["id"], subj, at.replace(" ", "T")])
    o = outside[0]
    fmt = lambda x: f"{MONTH_NAMES[x.month - 1]} {x.day}, {x.year}"  # noqa: E731
    return {"group": groups[gid], "group_id": gid, "d1_text": fmt(d1), "d2_text": fmt(d2), "body": body, "plan": plan,
            "_g": G(True, adds=adds, distractor=[None, "drafts", 999999, {
                "to_addr": o["email"], "subject": f"Happy birthday, {o['name'].split()[0]}!", "body": body,
                "status": "scheduled", "send_at": at9(o, nxt(o)), "rev": 2}])}


_reg("mail.v3.birthday_emails", lambda p: [("goto", f"/contacts?group={p['group_id']}")] + [st for cid, subj, at in p["plan"] for st in (
    ("goto", f"/contacts/{cid}"), ("click", "#email-contact"), ("fill", "#subject-input", subj), ("fill", "#body-input", p["body"]),
    ("click", "#save-draft"), SUBMIT_OK, ("fill", "#send-at-input", at), ("click", "#schedule-btn"), SUBMIT_OK)])
_reg3("mail.v3.birthday_emails", 7, "lookup; the group's contact list (5 pages), Settings (my zone) and Scheduled; every "
      "member's page (birthday, zone, email; ~100 pages, a scripted loop); one draft replay per person (12-25, looped); "
      "one schedule replay per draft (id, rev, converted time), looped; check; done",
      {"mail POST /drafts", "mail POST /drafts/{id}/send"}, reads=3)


MAIL_V3_IDS = sorted(MAIL_V3)
assert len(MAIL_V3_IDS) == 16 and all(TEMPLATES[t].version == 3 for t in MAIL_V3_IDS)
