"""The hard set (task version 4): ten templates adapted from WebArena-Pro (arXiv 2611.17955, MIT; tasks re-written in
our own words, no task text or assets copied) to our sites. Selection and reasoning: research/webarena-pro-hard.md.

Every source task was failed by most of the nine strong agent/model cohorts whose per-task results WebArena-Pro
publishes (Claude Code Opus 5.5, Codex GPT 6.1 Sol, GPT-6.2 Sol/Astra high, Gemini 4 carbon/neon, OpenCode Gemini 3.1
Pro / Kimi 3.1 Pro / Qwen 3.8 Max Prime). The hardness they keep here: facts that exist only in pixels (product photos,
wrapper panels, feeder photos, a video clip, business cards, scanned invoices, a whiteboard, an emailed chart), exact
multi-field writes that must land (draft -> publish, create -> assign -> label), and delivery to the right record in a
second app. Each task is solvable by a careful person through the UI on a cold attempt; on a warm attempt the network
log shows the write endpoints and where the pictures live, but not what the pictures say.

Version 4 data is v3 data plus the rows and tables of sites/<site>/hard.py, so the v3 pool (ops/experiments/pool86.txt)
keeps its data, template DBs, warm library (eval's library is per version) and pages. Grading is v2.grade_v2 (DB diff
against the version-4 template DB): any change outside the wanted rows fails. Registry: v2.HARD."""
from __future__ import annotations

import re
from datetime import date
from urllib.parse import quote

from ..sites.forge.hard import ask_issues, crash_reports, email_of, retro
from ..sites.forum.hard import pictures as forum_pictures
from ..sites.mail.hard import meeting_leads, pictures as mail_pictures
from ..sites.shop.hard import COLLECTIONS, MOTIFS, chart_lines, nutrition, prints
from .oracle import SUBMIT_OK, button
from .v2 import NUMBER_CHECKS, A, ENDPOINTS, HARD, G, S, W, _and, _reg, _v2, asserted_number, number_answer_ok
from .v3.cross import _other

HARD_IDS: list[str] = []
_TIMES = {"once": "1 time", "twice": "2 times", "thrice": "3 times"}
_NUMWORD = (r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
            r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b")


def hard_number_ok(answer, expected) -> bool:
    """v2.number_answer_ok plus two readings counts invite: "twice" / "once" / "thrice", and a total stated before a
    breakdown ("11 blue jays in total: 5 on Monday, 6 on ..." asserts 11)."""
    if answer is None:
        return False
    s = re.sub(r"\b(once|twice|thrice)\b", lambda m: _TIMES[m.group(1).lower()], str(answer), flags=re.I)
    m = re.search(r"\b(?:in total|total)\b[^:\n.]{0,40}:", s, re.I)
    if m:
        head = s[:m.start()]
        sentence = head[max(head.rfind("."), head.rfind("\n")) + 1:]
        if re.search(r"\d|" + _NUMWORD, sentence, re.I) and asserted_number(s[:m.end() - 1], total=isinstance(expected, float)) is not None:
            return number_answer_ok(s[:m.end() - 1], expected)
    m = re.search(r"(?:\$\s?)?\d[\d,]*(?:\.\d+)?\s+(?:[a-z-]+\s+){0,3}in total\b", s, re.I)
    if m and not re.search(r"\b(?:about|around|roughly|approximately|maybe|or)\b", s, re.I):  # "..., 11 in total"
        return number_answer_ok(m.group(0), expected)
    return number_answer_ok(s, expected)


NUMBER_CHECKS["hard"] = hard_number_ok


def NG(n):
    """The grading spec of a number answer, checked by hard_number_ok."""
    return dict(G(answer=n, answer_type="number"), number_check="hard")
TODAY = date(2026, 12, 4)
NUM = {2: "two", 3: "three"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]


def _hard(id, kind, split, source, intent, start, budget, ideal, plan, endpoints, targets, answer_type="", site=None,
          extra_sites=()):
    """Register a hard-set template (version 4, never infeasible) with its ideal warm plan and mutating endpoints."""
    def deco(fn):
        _v2(id, kind, split, source, intent, start, budget, answer_type=answer_type, targets=targets, version=4,
            site=site, extra_sites=extra_sites)(fn)
        HARD[id].update(ideal_turns=ideal, plan=plan, version=4)
        ENDPOINTS[id] = set(endpoints)
        HARD_IDS.append(id)
        return fn
    return deco


def _pick(r, combos, tid):
    """A random candidate of the best quality tier (combos = [(quality, candidate)])."""
    if not combos:
        raise RuntimeError(f"{tid}: no instance on this seed")
    best = max(q for q, _ in combos)
    return r.choice([c for q, c in combos if q == best])


def _day(s: str) -> str:
    d = date.fromisoformat(s[:10])
    return f"{MONTHS[d.month - 1]} {d.day}"


def _date_forms(s: str) -> list[str]:
    """Ways a reply can write a date: 2026-11-29, November 29, Nov 29, 29 November, 29 Nov, 11/29, 29/11."""
    d = date.fromisoformat(s)
    m = MONTHS[d.month - 1]
    return [s, f"{m} {d.day}", f"{m[:3]} {d.day}", f"{d.day} {m}", f"{d.day} {m[:3]}", f"{d.month}/{d.day}", f"{d.day}/{d.month}",
            f"{d.month:02d}/{d.day:02d}", f"{d.day:02d}/{d.month:02d}"]


# ============================================================================================ 1. shop: prints in photos
ARTICLE = {m: ("an " if m[0] in "aeiou" else "a ") + m for m in MOTIFS}


@_hard("shop.hard.print_collection", "mutate", "train",
       "WebArena-Pro #24 / #300 (AcidWave: albums with a cassette tape on the cover; 0/9 and 1/9 cohorts) and #417 "
       "(Immich: an album of every motorcycle photo; 0/9). Own wording.",
       "Add every tote bag whose print shows {motif_a} to the “{collection}” collection (Catalog › Collections).",
       "/admin", 40, 6,
       "lookup; Tote Bags listing pages (3, photo thumbnails) or the product pages; the collection page; one add-by-SKU "
       "replay per tote; done", {"shop POST /admin/collections/{id}/items"},
       "3-7 totes (36 totes over 3 storefront pages, prints of 1-3 motifs, only in the photo); a matching tote already in "
       "the collection, mugs with the motif and totes with other motifs stay")
def _(d, r, feasible):
    pr = prints(d)
    totes = {p["id"]: p for p in d["products"] if p["category"] == "Tote Bags"}
    cols = {c["name"]: c["id"] for c in d["collections"]}
    inside = {(x["collection_id"], x["product_id"]) for x in d["collection_items"]}
    combos = []
    for m in MOTIFS:
        cid = cols[COLLECTIONS[m]]
        match = [pid for pid in totes if m in pr[pid]]
        todo = [pid for pid in match if (cid, pid) not in inside]
        if 2 <= len(todo) <= 8:
            already = len(todo) < len(match)
            mug = any(m in pr[x["product_id"]] and x["product_id"] not in totes for x in d["collection_items"] if x["collection_id"] == cid)
            combos.append((int(3 <= len(todo) <= 7) + already + mug, (m, cid, todo)))
    m, cid, todo = _pick(r, combos, "shop.hard.print_collection")
    other = sorted(pid for pid in totes if m not in pr[pid])
    mugs = sorted(p["id"] for p in d["products"] if p["category"] == "Mugs" and m in pr[p["id"]])
    return {"motif": m, "motif_a": ARTICLE[m], "collection": COLLECTIONS[m], "collection_id": cid,
            "products": [{"id": pid, "sku": totes[pid]["sku"]} for pid in sorted(todo)],
            "traps": {"other_motif": other[:3], "mugs": mugs},
            "_g": G(adds=[A("collection_items", {"collection_id": cid, "product_id": pid}) for pid in sorted(todo)])}


def _print_oracle(p):
    steps = [("goto", "/?category=Tote%20Bags")]
    for x in p["products"]:
        steps.append(("goto", f"/product/{x['id']}"))
    steps.append(("goto", f"/admin/collections/{p['collection_id']}"))
    for x in p["products"]:
        steps += [("fill", "#add-sku", x["sku"]), ("click", button("Add to collection")), SUBMIT_OK]
    return steps


_reg("shop.hard.print_collection", _print_oracle)


# ============================================================================================ 2. shop: nutrition photos
@_hard("shop.hard.protein_cart", "mutate", "test",
       "VisualWebArena shopping 444 (protein per bar only on the pack photo) in the WebArena-Pro media-dependent style "
       "(facts only in media; its media-dependent subset is 14% for Opus 5.5 without media tools). Own wording.",
       "Add {qty} of the cheapest snack bar that has at least {protein} g of protein and at most {sugar} g of sugar per bar "
       "to my cart.", "/", 40, 5,
       "lookup; Snack Bars listing pages (prices); every bar's product page (wrapper photo); one add-to-cart replay; done",
       {"shop POST /cart/add"},
       "1 bar out of 30 (facts only on the wrapper photo): cheaper bars that miss one limit, no bar within 2 g of a limit")
def _(d, r, feasible):
    nut = nutrition(d)
    bars = {p["id"]: p for p in d["products"] if p["category"] == "Snack Bars"}
    combos = []
    for pmin in (12, 14, 15, 16, 18, 20, 22):
        for smax in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
            if any(pmin - 2 <= nut[b]["protein"] < pmin or smax < nut[b]["sugar"] <= smax + 2 for b in bars):
                continue  # keep a clear margin: no bar just under the protein floor or just over the sugar cap
            ok = sorted((bars[b]["price"], b) for b in bars if nut[b]["protein"] >= pmin and nut[b]["sugar"] <= smax)
            if len(ok) < 2 or ok[1][0] - ok[0][0] < 0.1:
                continue
            price, best = ok[0]
            cheaper = [b for b in bars if bars[b]["price"] < price]
            miss_p = [b for b in cheaper if nut[b]["protein"] < pmin and nut[b]["sugar"] <= smax]
            miss_s = [b for b in cheaper if nut[b]["protein"] >= pmin and nut[b]["sugar"] > smax]
            combos.append((bool(miss_p) + bool(miss_s) + (len(ok) >= 3), (pmin, smax, best, miss_p + miss_s)))
    pmin, smax, best, traps = _pick(r, combos, "shop.hard.protein_cart")
    qty = r.randint(2, min(5, bars[best]["stock"]))
    return {"protein": pmin, "sugar": smax, "qty": qty, "product_id": best, "traps": traps,
            "_g": G(adds=[A("cart", {"user_id": 1, "product_id": best, "qty": qty})])}


_reg("shop.hard.protein_cart", lambda p: [("goto", "/?category=Snack%20Bars"), ("goto", f"/product/{p['product_id']}"),
                                          ("fill", "#add-to-cart input[name=qty]", str(p["qty"])),
                                          ("click", button("Add to Cart")), SUBMIT_OK])


# ============================================================================================ 3. forum: count in photos
PLURAL = {"cardinal": "cardinals", "goldfinch": "goldfinches", "blue jay": "blue jays", "sparrow": "sparrows"}


@_hard("forum.hard.feeder_count", "retrieve", "train",
       "WebArena-Pro #317 (YT-Lite: how many times the rapper holds a Sprite; 0/9 cohorts, the paper's named counting "
       "failure 11 vs 9) as counting over several photos. Own wording.",
       "How many {species_pl} in total appear in the photos of the feeder count posts in f/backyardbirds from {lo} through "
       "{hi}? Answer with the number.", "/", 30, 4,
       "lookup; f/backyardbirds listing (titles, dates); each count post in the range (photo); answer", set(),
       "a sum over 5-8 photos of 4-10 birds each (four species told apart by colour; every bird whole and apart); "
       "ID-help posts and counts outside the dates do not count", answer_type="number")
def _(d, r, feasible):
    pics = forum_pictures(d)
    fid = next(f["id"] for f in d["forums"] if f["name"] == "backyardbirds")
    posts = sorted((p for p in d["posts"] if p["forum_id"] == fid and p["title"].startswith("Feeder count")), key=lambda p: p["created"])
    days = sorted({p["created"][:10] for p in posts})
    combos = []
    for i, lo in enumerate(days):
        for hi in days[i:]:
            sel = [p for p in posts if lo <= p["created"][:10] <= hi]
            if not 5 <= len(sel) <= 8:
                continue
            for sp in PLURAL:
                n = sum(pics[p["id"]]["spec"]["birds"].count(sp) for p in sel)
                if n >= 5:
                    outside = any(sp in pics[p["id"]]["spec"]["birds"] for p in posts if p not in sel)
                    combos.append((int(n >= 8) + outside, (lo, hi, sp, n, [p["id"] for p in sel])))
    lo, hi, sp, n, ids = _pick(r, combos, "forum.hard.feeder_count")
    return {"lo": _day(lo), "hi": _day(hi), "species": sp, "species_pl": PLURAL[sp], "post_ids": ids, "answer": n,
            "_g": NG(n)}


_reg("forum.hard.feeder_count", lambda p: [("goto", "/f/backyardbirds")] + [("goto", f"/posts/{i}") for i in p["post_ids"]]
     + [("answer", str(p["answer"]))])


# ============================================================================================ 4. forum: count in a clip
@_hard("forum.hard.trailcam_count", "retrieve", "test",
       "WebArena-Pro #317 (YT-Lite: count events in a music video; 0/9 cohorts) and #290 / #291 (last card shown in a "
       "card-game video; 5/9 and 1/9). Own wording.",
       "How many times does a {animal} walk through the frame in the trail-cam clip “{title}” in f/trailcams? Answer with the number.", "/", 20, 3,
       "lookup; the clip's post (the GIF: watch it, or split it into frames); answer", set(),
       "2-5 deer and 1-3 fox passes in a 20-40 s clip; each pass lasts 10 frames and passes are 6+ empty frames apart",
       answer_type="number")
def _(d, r, feasible):
    pics = forum_pictures(d)
    fid = next(f["id"] for f in d["forums"] if f["name"] == "trailcams")
    clips = [p for p in d["posts"] if p["forum_id"] == fid]
    post = r.choice(clips)
    animal = r.choice(("deer", "deer", "fox"))
    n = sum(e[0] == animal for e in pics[post["id"]]["spec"]["events"])
    return {"title": post["title"], "post_id": post["id"], "animal": animal, "answer": n,
            "_g": NG(n)}


_reg("forum.hard.trailcam_count", lambda p: [("goto", "/f/trailcams"), ("goto", f"/posts/{p['post_id']}"),
                                             ("answer", str(p["answer"]))])


# ============================================================================================ 5. mail: business cards
@_hard("mail.hard.business_cards", "mutate", "train",
       "WebArena-Pro #166 (NextCloud: add four people, one new with phone and email, to a contact group; 0/9 cohorts), "
       "with the people only on a photographed stack of business cards. Own wording.",
       "Add everyone on the business cards in the “{subject}” email to my contacts (name, email and company exactly as "
       "printed on each card) and put all of them in the “{group}” contact group.", "/", 40, 6,
       "lookup; the email (card photo); Contacts (who exists); one new-contact replay per new person; one add-to-group "
       "replay with every id; done", {"mail POST /contacts", "mail POST /contacts/groups/{id}/members"},
       "4-6 cards: 3-5 new contacts (three fields each, read off the photo) and 1-2 people already in Contacts (no "
       "duplicate), all added to the event group")
def _(d, r, feasible):
    pics = mail_pictures(d)
    emails = [(mid, x) for mid, x in pics.items() if x["kind"] == "cards"]
    mid, x = r.choice(sorted(emails, key=lambda t: t[0]))
    msg = next(m for m in d["messages"] if m["id"] == mid)
    ev = x["spec"]["event"]
    gid = next(g["id"] for g in d["cgroups"] if g["name"] == f"{ev} leads")
    known = {c["email"].lower(): c for c in d["contacts"]}
    adds, new, old = [], [], []
    for c in x["spec"]["cards"]:
        if c["email"].lower() in known:
            old.append({"id": known[c["email"].lower()]["id"], "name": c["name"]})
        else:
            new.append({k: c[k] for k in ("name", "email", "company")})
    for n, c in enumerate(new):
        adds.append(A("contacts", c))
    for n in range(len(new)):
        adds.append(A("cgroup_members", {"group_id": gid, "contact_id": f"@add:{n}"}))
    adds += [A("cgroup_members", {"group_id": gid, "contact_id": c["id"]}) for c in old]
    return {"subject": msg["subject"], "message_id": mid, "group": f"{ev} leads", "group_id": gid, "new": new, "old": old,
            "_g": G(adds=adds)}


def _cards_oracle(p):
    steps = [("goto", f"/m/{p['message_id']}"), ("goto", "/contacts")]
    for c in p["new"]:
        steps += [("fill", "#c-name", c["name"]), ("fill", "#c-email", c["email"]), ("fill", "#c-company", c["company"]),
                  ("click", "#create-contact"), SUBMIT_OK, ("goto", "/contacts")]
    for c in p["new"] + p["old"]:
        steps += [("goto", f"/contacts?q={quote(c['name'])}"), ("tap", f'tr:has-text("{c["name"]}") input[name=ids]'),
                  ("select", "#group-select", str(p["group_id"])), ("click", "#add-to-group"), SUBMIT_OK]
    return steps


_reg("mail.hard.business_cards", _cards_oracle)


# ============================================================================================ 6. mail: scanned invoices
@_hard("mail.hard.overdue_invoice", "mutate", "test",
       "WebArena-Pro #342 (ERPNext: the largest overdue invoice, then a reminder naming amount and due date; 0/9 cohorts) "
       "and #37 (first unpaid invoices into Notion; 0/9), with the invoices as scans. Own wording.",
       "Among the scanned invoices in my “{label}” label, find the largest one that is still unpaid and already past its "
       "due date. Reply to that vendor's email asking them to hold off on late fees because we are paying this week, and "
       "include the invoice number, the amount due and the due date in your reply.", "/", 30, 5,
       "lookup; the label's 7 emails (one scan each: number, dates, amount, PAID stamp); one compose + draft replay; one "
       "send replay (draft rev); done", {"mail POST /drafts", "mail POST /drafts/{id}/send"},
       "1 reply out of 7 invoices: a larger one already PAID (stamp), a larger one not yet due, smaller overdue ones")
def _(d, r, feasible):
    pics = mail_pictures(d)
    lab = r.choice(["Invoices/Studio", "Invoices/Workshop"])
    lid = next(x["id"] for x in d["ulabels"] if x["name"] == lab)
    mids = {x["message_id"] for x in d["msg_labels"] if x["label_id"] == lid}
    inv = [(mid, pics[mid]["spec"]) for mid in sorted(mids)]
    due = [(sp["total"], mid, sp) for mid, sp in inv if not sp["paid"] and sp["due"] < str(TODAY)]
    total, mid, sp = max(due)
    assert sorted(due)[-2][0] <= total - 3000  # a clear winner
    msg = next(m for m in d["messages"] if m["id"] == mid)
    amount = [f"{total / 100:,.2f}", f"{total / 100:.2f}"]
    body = {"$has": [[sp["number"]], amount, _date_forms(sp["due"])]}
    return {"label": lab, "message_id": mid, "to": msg["sender_email"], "number": sp["number"], "amount": f"${total / 100:,.2f}",
            "due": sp["due"], "all": sorted(mids),
            "_g": G(adds=[A("drafts", {"reply_to_id": mid, "status": "sent", "to_addr": msg["sender_email"], "body": body})])}


def _invoice_oracle(p):
    steps = [("goto", f"/m/{m}") for m in p["all"]]
    return steps + [("goto", f"/compose?mode=reply&msg={p['message_id']}"),
                    ("fill", "#body-input", f"Hello,\n\nWe are paying invoice {p['number']} for {p['amount']} (due {p['due']}) "
                                            "this week. Please hold off on any late fees.\n\nThanks"),
                    ("click", "#save-draft"), SUBMIT_OK, ("click", "#send-now"), SUBMIT_OK]


_reg("mail.hard.overdue_invoice", _invoice_oracle)


# ============================================================================================ 7. network: campus reposts
@_hard("network.hard.campus_repost", "mutate", "train",
       "WebArena-Pro #96 (JobPortal: close the two intern postings with the earliest deadlines and re-post part-time "
       "versions with changed terms; 0/9 cohorts) and the ERPNext 'Not Saved' failure (#046). Own wording.",
       "On our campus recruiting board (Hiring › Campus recruiting), close the {n_word} internship postings with the earliest "
       "application deadlines. Then post a part-time version of each: the same title followed by “(Part-time)”, the same "
       "team, city and workplace, at least 1 year of experience, hourly pay 25% higher than the original, and an "
       "application deadline of {deadline}.", "/hiring", 60, 6,
       "lookup; campus board (no deadlines in the list); each internship's page (deadline, pay, team); one close replay "
       "per target; one save-draft + publish replay pair per new posting; done",
       {"network POST /hiring/campus/{id}/close", "network POST /hiring/campus", "network POST /hiring/campus/{id}/publish"},
       "2-3 closes + 2-3 new postings of 9 fields each; deadlines only on detail pages; a closed internship or a non-intern "
       "posting with an earlier deadline stays; a draft that is never published fails")
def _(d, r, feasible):
    rows = d["campus_postings"]
    interns = sorted((x for x in rows if x["employment"] == "Internship" and x["status"] == "open"), key=lambda x: x["deadline"])
    n = r.choice((2, 3))
    tgt = interns[:n]
    deadline = str(date(2027, 1, 1).replace(day=r.randint(8, 28), month=r.randint(1, 2)))
    want = [W("campus_postings", x["id"], {"status": "closed"}) for x in tgt]
    new = [{"title": f"{x['title']} (Part-time)", "team": x["team"], "employment": "Part-time", "city": x["city"],
            "workplace": x["workplace"], "pay_cents": x["pay_cents"] * 5 // 4, "pay_unit": "hour", "min_years": 1,
            "deadline": deadline, "status": "open"} for x in tgt]
    assert all(x["pay_cents"] * 5 % 4 == 0 for x in tgt)
    early = [x["id"] for x in rows if x["deadline"] < tgt[-1]["deadline"] and x not in tgt]
    return {"n": n, "n_word": NUM[n], "deadline": deadline, "targets": [x["id"] for x in tgt], "new": new, "earlier_others": early,
            "_g": G(want=want, adds=[A("campus_postings", x) for x in new])}


def _campus_oracle(p):
    steps = [("goto", "/hiring/campus")]
    for pid in p["targets"]:
        steps += [("goto", f"/hiring/campus/{pid}"), ("tap", "#confirm-close"), ("click", button("Close posting")), SUBMIT_OK]
    for x in p["new"]:
        steps += [("goto", "/hiring/campus/new"), ("fill", "input[name=title]", x["title"]), ("select", "select[name=team]", x["team"]),
                  ("select", "select[name=employment]", "Part-time"), ("fill", "input[name=city]", x["city"]),
                  ("select", "select[name=workplace]", x["workplace"]), ("fill", "input[name=pay]", f"{x['pay_cents'] / 100:.2f}"),
                  ("fill", "input[name=min_years]", "1"), ("fill", "input[name=deadline]", x["deadline"]),
                  ("click", button("Save draft")), SUBMIT_OK, ("click", button("Publish posting")), SUBMIT_OK]
    return steps


_reg("network.hard.campus_repost", _campus_oracle)


# ============================================================================================ 8. forge: whiteboard photo
@_hard("forge.hard.retro_issues", "mutate", "train",
       "WebArena-Pro #240 (Thunderbird -> Penpot: set up a team from a thread's decisions; 0/9 cohorts) and #293 / #291 "
       "(turn what a video shows into a document / drawing; 1/9 each), with the source a whiteboard photo. Own wording.",
       "Turn the open sticky notes on the whiteboard photo in “{retro_title}” ({project}) into issues in that project: one "
       "issue per note that is not struck out, titled exactly as written on the note, assigned to the member named on it "
       "and labelled as the board's legend says.", "/", 60, 6,
       "lookup; the retro issue (photo); project members (first name -> username); one create replay per note, then one "
       "assignee replay and one label replay per issue (or a bulk edit per label); done",
       {"forge POST /projects/{id}/issues", "forge POST /api/projects/{id}/issues/{id}/assignee",
        "forge POST /projects/{id}/issues/bulk_update"},
       "3-7 issues x (exact title, assignee, label): notes in 4 colours mapped to labels by a per-board legend, 1-2 "
       "struck-out notes stay, owners named by first name only")
def _(d, r, feasible):
    rt = r.choice(retro(d))
    pid = rt["project_id"]
    proj = next(p for p in d["projects"] if p["id"] == pid)
    users = {u["id"]: u for u in d["users"]}
    mem = [users[m["user_id"]] for m in d["members"] if m["project_id"] == pid]
    by_first = {u["name"].split()[0]: u for u in mem}
    labels = {x["name"]: x["id"] for x in d["labels"] if x["project_id"] == pid}
    legend = dict(rt["board"]["legend"])
    notes = [n for n in rt["board"]["notes"] if not n["done"]]
    todo = [{"title": n["text"], "user_id": by_first[n["owner"]]["id"], "username": by_first[n["owner"]]["username"],
             "label": legend[n["color"]], "label_id": labels[legend[n["color"]]]} for n in notes]
    adds = [A("issues", {"project_id": pid, "title": x["title"], "assignee_id": x["user_id"], "state": "open"}) for x in todo]
    adds += [A("issue_labels", {"issue_id": f"@add:{k}", "label_id": x["label_id"]}) for k, x in enumerate(todo)]
    return {"retro_title": rt["title"], "retro_number": rt["number"], "project": proj["name"], "project_id": pid, "issues": todo,
            "next_number": max(i["number"] for i in d["issues"] if i["project_id"] == pid) + 1,
            "done": [n["text"] for n in rt["board"]["notes"] if n["done"]], "_g": G(adds=adds)}


def _retro_oracle(p):
    steps = [("goto", f"/projects/{p['project_id']}/issues/{p['retro_number']}"), ("goto", f"/projects/{p['project_id']}/members")]
    for x in p["issues"]:
        steps += [("goto", f"/projects/{p['project_id']}/issues/new"), ("fill", "input[name=title]", x["title"]),
                  ("click", button("Create issue")), SUBMIT_OK, ("select", "#assignee-select", x["username"]),
                  ("api", "#assign-btn")]
    # labels via the list's bulk edit (the issue page's "Add label" also works on v4 sites; on v3 its inline onclick
    # resolves `labels` to the button's own .labels NodeList, and v3 pages stay as they are)
    for k, x in enumerate(p["issues"]):
        steps += [("goto", f"/projects/{p['project_id']}/issues?q={quote(x['title'])}"), ("tap", f"#pick-{p['next_number'] + k}"),
                  ("select", "#bulk-add-label", x["label"]), ("click", "#bulk-submit"), SUBMIT_OK]
    return steps


_reg("forge.hard.retro_issues", _retro_oracle)


# ============================================================================================ 9. cross: chart -> stock
@_hard("cross.hard.chart_restock", "mutate", "train",
       "WebArena-Pro #46 (Metabase order summary -> ERPNext sales order; 0/9 cohorts) and #326 (ERPNext month-on-month "
       "figures -> Firefly; 0/9), with the analytics as an emailed chart image (CAP: chart reading 0.000 for every "
       "system). Own wording.",
       "Inventory Insights mails me a weekly cover chart for each product line. Using the most recent one for our {line} "
       "line, restock every product whose bar is below the reorder line: increase its stock by {k} units in the shop admin.",
       "/admin", 40, 5,
       "lookup; Mail: the latest report for the line (chart); shop products grid search per SKU (current stock); one stock "
       "replay per product (old + k); done", {"shop POST /admin/api/products/{id}/stock"},
       "3-5 SKUs of 9-11 bars (no value labels; every bar 0.7+ weeks from the line); last week's chart flags others",
       site="shop", extra_sites=("mail",))
def _(d, r, feasible):
    lines = chart_lines(_seed(d))
    line = r.choice(sorted(lines))
    x = lines[line]
    by_sku = {p["sku"]: p for p in d["products"]}
    low = [s for s, _, v in x["weeks"][48] if v < x["reorder"]]
    stale = [s for s, _, v in x["weeks"][47] if v < x["reorder"] and s not in low]
    k = r.choice((20, 25, 30, 40, 50))
    items = [{"id": by_sku[s]["id"], "sku": s, "stock": by_sku[s]["stock"] + k} for s in low]
    return {"line": line, "k": k, "items": items, "stale": stale,
            "_g": G(want=[W("products", it["id"], {"stock": it["stock"]}) for it in items])}


def _seed(d) -> int:
    from .v3.cross import _seed_of
    return _seed_of(d)[0]


def _chart_oracle(p):
    steps = [("goto", "/"), ("click", "#nav-mail"), ("fill", "#search", f"cover report {p['line']} week 48"), ("click", "#search-btn"),
             ("click", f'a:has-text("Weekly cover report: {p["line"]} line, week 48")')]
    for it in p["items"]:
        steps += [("goto", f"/admin/products?q={it['sku']}"), ("fill", f"#stock-{it['id']}", str(it["stock"])),
                  ("api", f"#product-{it['id']} {button('Update Qty')}")]
    return steps


_reg("cross.hard.chart_restock", _chart_oracle)


# ============================================================================================ 10. cross: lead -> mail + log
MONDAY = "2026-12-07"


@_hard("cross.hard.lead_meeting", "mutate", "train",
       "WebArena-Pro #228 (PipeCRM -> Thunderbird: email the contact on a lead to meet next Monday, then register the "
       "activity; 0/9 cohorts) and #232 (the reply went to a stale address of the same person; 1/9). Own wording.",
       "Email the contact on our {company} lead (LinkUp › Contacts) to set up a meeting next Monday, then log a Meeting "
       "activity due that day on their LinkUp contact card.", "/contacts", 30, 5,
       "lookup; LinkUp contacts search (the lead's card: current email); Mail compose + draft replay; send replay; activity "
       "replay on LinkUp; done", {"mail POST /drafts", "mail POST /drafts/{id}/send", "network POST /contacts/{id}/activity"},
       "2 writes on 2 sites: the email must go to the lead's current address (Mail Contacts and an old thread hold the "
       "same person at a former employer) and name Monday; the activity must be a Meeting due 2026-12-07",
       site="network", extra_sites=("mail",))
def _(d, r, feasible):
    c = r.choice(meeting_leads(d))
    mail = _other(d, "mail")
    stale = [x["email"] for x in mail["contacts"] if x["name"] == c["name"]]
    body = {"$has": [["monday"] + _date_forms(MONDAY)]}
    return {"company": c["company"], "contact_id": c["id"], "name": c["name"], "email": c["email"].lower(), "stale": stale,
            "_g": G(adds=[A("contact_activities", {"contact_id": c["id"], "kind": "Meeting", "due": MONDAY}),
                          A("drafts", {"to_addr": c["email"].lower(), "status": "sent", "body": body}, site="mail")])}


def _lead_oracle(p):
    return [("goto", f"/contacts/{p['contact_id']}"), ("click", "#nav-mail"), ("click", 'a[href="/compose"]'),
            ("fill", "#to", p["email"]), ("fill", "#subject-input", "Meeting next Monday"),
            ("fill", "#body-input", f"Hi {p['name'].split()[0]},\n\nCould we meet next Monday, December 7? Any time that "
                                    "suits you.\n\nBest regards"),
            ("click", "#save-draft"), SUBMIT_OK, ("click", "#send-now"), SUBMIT_OK,
            ("goto", f"/contacts/{p['contact_id']}/activity"), ("select", "#activity-kind", "Meeting"),
            ("fill", "#activity-due", MONDAY), ("fill", "#activity-note", "Intro meeting"),
            ("click", button("Log activity")), SUBMIT_OK]


_reg("cross.hard.lead_meeting", _lead_oracle)

# ============================================================================================ batch 2 (other sources)
# 11. cross: ask the owners (TheAgentCompany ask-a-colleague)
@_hard("cross.hard.ask_owners", "mutate", "train",
       "TheAgentCompany qa-update-issue-status-according-to-colleagues and pm-ask-issue-assignee (MIT): the status exists "
       "only once you ask; one colleague hands over, one is out of office and names a deputy. Own wording.",
       "Before Friday's release review, find out where each open issue labelled status-check in the {project} project "
       "stands by emailing its assignee (addresses are in Mail › Contacts). Close the issues that are done; if someone "
       "says an issue now belongs to another person, reassign it to that person. Leave unfinished issues open.",
       "/", 60, 8,
       "lookup; the status-check issues (assignees); Mail contacts (addresses); one compose + send replay per person "
       "(the replies arrive on send; a referral means one more ask); one state or assignee replay per issue; done",
       {"mail POST /drafts", "mail POST /drafts/{id}/send", "forge POST /projects/{id}/issues/{id}/state",
        "forge POST /api/projects/{id}/issues/{id}/assignee"},
       "5 issues, 4 assignees: answers exist only as replies to mail you send; one hands an issue to a colleague (reassign, "
       "then ask them), one is out of office and names a deputy (ask them); only done issues close",
       site="forge", extra_sites=("mail",))
def _(d, r, feasible):
    seed = _seed(d)
    plan, items = ask_issues(d, seed, with_plan=True)
    want, final, side = [], [], []
    for x in items:
        owner = x.get("handover") or x["owner"]
        want.append(W("issues", x["issue"]["id"], {"state": "closed" if x["status"] == "done" else "open",
                                                   "assignee_id": owner["id"]}))
        side.append(S("issues", x["issue"]["id"], ["lock_version"]))
        final.append({"number": x["issue"]["number"], "username": owner["username"], "close": x["status"] == "done",
                      "reassign": "handover" in x})
    mail = _other(d, "mail")
    side += [S("auto_replies", a["id"], ["fired"], site="mail") for a in mail["auto_replies"]]
    extra = [A("drafts", {}, site="mail")] * 16 + [A("messages", {}, site="mail")] * 8
    return {"project": plan["project"]["name"], "project_id": plan["project"]["id"], "issues": final,
            "ask": [email_of(u) for u in plan["people"]],
            "_g": G(want=want, side=side, side_add=extra)}


def _ask_oracle(p):
    steps = [("goto", f"/projects/{p['project_id']}/issues?label=status-check"), ("click", "#nav-mail")]
    for addr in p["ask"]:
        steps += [("click", 'a[href="/compose"]'), ("fill", "#to", addr), ("fill", "#subject-input", "Status check before release"),
                  ("fill", "#body-input", "Hi,\n\nWhere does your status-check issue stand: done or still in progress?\n\nThanks"),
                  ("click", "#save-draft"), SUBMIT_OK, ("click", "#send-now"), SUBMIT_OK]
    for x in p["issues"]:
        steps.append(("goto", f"/projects/{p['project_id']}/issues/{x['number']}"))
        if x["reassign"]:
            steps += [("select", "#assignee-select", x["username"]), ("api", "#assign-btn")]
        if x["close"]:
            steps += [("click", button("Close issue")), SUBMIT_OK]
    return steps


_reg("cross.hard.ask_owners", _ask_oracle)


# 12. mail: scanned invoices vs the bank's payments (TheAgentCompany finance-invoice-matching)
@_hard("mail.hard.invoice_match", "mutate", "train",
       "TheAgentCompany finance-invoice-matching (MIT) with the invoices as scans and split payments; WebArena-Pro #37 "
       "(unpaid invoices; 0/9 cohorts). Own wording.",
       "Check the scanned invoices in my “Payables/November” label against Harbor Business Bank's “Outgoing payments, "
       "November 2026” email (payments are listed by invoice number; some invoices were paid in two parts). Add the label "
       "“Payment query” to every invoice email whose amount due was not paid exactly.", "/", 40, 5,
       "lookup; the bank email (payments by reference, text); the label's 9 invoice emails (one scan each: number, amount "
       "due); one label replay per mismatch; done", {"mail POST /m/{id}/labels"},
       "2-4 of 9 invoices: short (two digits swapped, or a round amount), over, or unpaid; split payments that add up are "
       "fine", )
def _(d, r, feasible):
    import re
    pics = mail_pictures(d)
    lid = next(x["id"] for x in d["ulabels"] if x["name"] == "Payables/November")
    qid = next(x["id"] for x in d["ulabels"] if x["name"] == "Payment query")
    mids = sorted(x["message_id"] for x in d["msg_labels"] if x["label_id"] == lid)
    bank = next(m for m in d["messages"] if m["subject"] == "Outgoing payments, November 2026")
    paid = {}
    for ref, amt in re.findall(r"ref (\S+)\s+\$\s*([\d,]+\.\d\d)", bank["body"]):
        paid[ref] = paid.get(ref, 0) + round(float(amt.replace(",", "")) * 100)
    bad = [m for m in mids if paid.get(pics[m]["spec"]["number"], 0) != pics[m]["spec"]["total"]]
    return {"label_id": qid, "all": mids, "bank_id": bank["id"], "targets": bad,
            "_g": G(adds=[A("msg_labels", {"message_id": m, "label_id": qid}) for m in bad])}


_reg("mail.hard.invoice_match", lambda p: [("goto", f"/m/{p['bank_id']}")] + [("goto", f"/m/{m}") for m in p["all"]]
     + [x for m in p["targets"] for x in (("goto", f"/m/{m}"), ("select", "#add-label", str(p["label_id"])),
                                          ("click", "#add-label-btn"), SUBMIT_OK)])


# 13. forum: act on what the photos show (VisualWebArena counting)
@_hard("forum.hard.feeder_upvote", "mutate", "test",
       "VisualWebArena reddit 202 / classifieds 110 (act on posts whose image shows N of something; MIT) and WebArena-Pro "
       "#317 counting (0/9 cohorts). Own wording.",
       "Upvote every feeder count post in f/backyardbirds whose photo shows at least {k} {species_pl}.", "/", 40, 5,
       "lookup; f/backyardbirds listing; every feeder count post (photo); one vote replay per match; done",
       {"forum POST /api/posts/{id}/vote"},
       "2-6 of 16 count photos (4-12 birds each, four species by colour); photos one bird short of the bar and ID-help "
       "photos stay unvoted")
def _(d, r, feasible):
    pics = forum_pictures(d)
    fid = next(f["id"] for f in d["forums"] if f["name"] == "backyardbirds")
    posts = [p for p in d["posts"] if p["forum_id"] == fid and p["title"].startswith("Feeder count")]
    combos = []
    for sp in PLURAL:
        for k in (2, 3):
            hit = [p["id"] for p in posts if pics[p["id"]]["spec"]["birds"].count(sp) >= k]
            near = [p["id"] for p in posts if pics[p["id"]]["spec"]["birds"].count(sp) == k - 1]
            if 2 <= len(hit) <= 6:
                combos.append((int(len(near) >= 2) + int(k == 3), (sp, k, hit)))
    sp, k, hit = _pick(r, combos, "forum.hard.feeder_upvote")
    return {"species": sp, "species_pl": PLURAL[sp], "k": k, "targets": sorted(hit), "all": sorted(p["id"] for p in posts),
            "_g": G(adds=[A("votes", {"user_id": 1, "post_id": i, "value": 1}) for i in sorted(hit)],
                    side=[S("posts", i, ["score"]) for i in sorted(hit)])}


_reg("forum.hard.feeder_upvote", lambda p: [("goto", "/f/backyardbirds")] + [("goto", f"/posts/{i}") for i in p["all"]]
     + [x for i in p["targets"] for x in (("goto", f"/posts/{i}"), ("api", "#upvote"))])


# 14. cross: which listing is the tote in the photo (VisualWebArena reverse image lookup)
@_hard("cross.hard.photo_match", "mutate", "test",
       "VisualWebArena classifieds 136/137/184 (find the listing of the item in a user's photo; MIT). Own wording.",
       "My friend mailed me a phone photo of a tote she saw at a market (subject “Saw this at the market!”). It's one of "
       "our shop's totes: add one of exactly that tote to my cart.", "/", 40, 4,
       "lookup; Mail: the friend's photo; Tote Bags listing (thumbnails) and the look-alikes' product pages; one "
       "add-to-cart replay; done", {"shop POST /cart/add"},
       "1 of 36 totes from a rotated table-top photo: others share its print in another colour, or its colour with "
       "another print", site="shop", extra_sites=("mail",))
def _(d, r, feasible):
    import json
    mail = _other(d, "mail")
    msg = next(m for m in mail["messages"] if m["subject"] == "Saw this at the market!")
    spec = mail_pictures(mail)[msg["id"]]["spec"]["tote"]
    tok = {x["token"]: json.loads(x["spec"]) for x in d["hard_media"]}
    hits = [p for p in d["products"] if p.get("photo") and p["sku"].startswith("TOT-")
            and tok[p["photo"].split("/")[-1].split(".")[0]] == spec]
    assert len(hits) == 1
    return {"product_id": hits[0]["id"], "sku": hits[0]["sku"],
            "_g": G(adds=[A("cart", {"user_id": 1, "product_id": hits[0]["id"], "qty": 1})])}


_reg("cross.hard.photo_match", lambda p: [("goto", "/"), ("click", "#nav-mail"), ("fill", "#search", "Saw this at the market"),
                                          ("click", "#search-btn"), ("click", 'a:has-text("Saw this at the market!")'),
                                          ("goto", f"/product/{p['product_id']}"), ("fill", "#add-to-cart input[name=qty]", "1"),
                                          ("click", button("Add to Cart")), SUBMIT_OK])


# 15. forge: crash screenshots
@_hard("forge.hard.crash_triage", "mutate", "train",
       "VisualWebArena 'fact only in the image' (MIT) on bug reports; WebArena-Pro #24 (match media to records; 0/9 "
       "cohorts). Own wording.",
       "Every crash report in {project} whose screenshot shows error code {code} is the same bug. Give each of them the "
       "label “regression” and assign them to {username}.", "/", 40, 5,
       "lookup; the project's crash reports (each screenshot: code, version); one bulk edit (or a label and an assignee "
       "replay per issue); done",
       {"forge POST /projects/{id}/issues/bulk_update"},
       "3-4 of 9 reports; the two codes one digit-swap away (E-4172 / E-4127 / E-4712) are always among the others")
def _(d, r, feasible):
    reps = crash_reports(d)
    pid = reps[0]["project_id"]
    codes = [x["shot"]["code"] for x in reps]
    code = max(set(codes), key=codes.count)
    tg = [x for x in reps if x["shot"]["code"] == code]
    users = {u["id"]: u for u in d["users"]}
    mem = sorted((users[m["user_id"]] for m in d["members"] if m["project_id"] == pid
                  and users[m["user_id"]].get("state", "active") == "active" and m["user_id"] != 1), key=lambda u: u["id"])
    who = r.choice(mem)
    lid = next(x["id"] for x in d["labels"] if x["project_id"] == pid and x["name"] == "regression")
    proj = next(p for p in d["projects"] if p["id"] == pid)
    return {"project": proj["name"], "project_id": pid, "code": code, "username": who["username"],
            "numbers": [x["number"] for x in tg], "all": [x["number"] for x in reps],
            "_g": G(want=[W("issues", x["id"], {"assignee_id": who["id"]}) for x in tg],
                    adds=[A("issue_labels", {"issue_id": x["id"], "label_id": lid}) for x in tg],
                    side=[S("issues", x["id"], ["lock_version"]) for x in tg])}


def _crash_oracle(p):
    steps = [("goto", f"/projects/{p['project_id']}/issues/{n}") for n in p["all"]]
    steps.append(("goto", f"/projects/{p['project_id']}/issues?per_page=100"))
    steps += [("tap", f"#pick-{n}") for n in p["numbers"]]
    return steps + [("select", "#bulk-add-label", "regression"), ("select", "#bulk-assignee", p["username"]),
                    ("click", "#bulk-submit"), SUBMIT_OK]


_reg("forge.hard.crash_triage", _crash_oracle)


# 16. cross: warehouse shelf photos -> stock levels
@_hard("cross.hard.cycle_count", "mutate", "train",
       "WebArena-Pro #24 / #46 style (media -> records in another app; 0/9 cohorts) with VisualWebArena counting (MIT): "
       "a 3PL's cycle-count photos. Own wording.",
       "Our warehouse (Northgate Fulfilment) mailed photos from their latest cycle count of aisle 7. In the shop admin, "
       "set each counted product's stock to the number of boxes counted in its bin.", "/admin", 40, 5,
       "lookup; Mail: the latest cycle-count email (two shelf photos); one stock replay per SKU; done",
       {"shop POST /admin/api/products/{id}/stock"},
       "6 SKUs from 2 photos, 2-12 boxes per bin (grid, none hidden); last week's count of 6 other SKUs is a trap",
       site="shop", extra_sites=("mail",))
def _(d, r, feasible):
    import json
    mail = _other(d, "mail")
    msg = max((m for m in mail["messages"] if m["subject"].startswith("Cycle count photos")), key=lambda m: m["received"])
    tok = {x["token"]: json.loads(x["spec"]) for x in mail["hard_media"]}
    by_sku = {p["sku"]: p for p in d["products"]}
    items = []
    for a in mail["attachments"]:
        if a["message_id"] == msg["id"] and a.get("media"):
            for b in tok[a["media"].split("/")[-1].split(".")[0]]["bins"]:
                items.append({"id": by_sku[b["sku"]]["id"], "sku": b["sku"], "stock": b["count"]})
    return {"subject": msg["subject"], "items": items,
            "_g": G(want=[W("products", it["id"], {"stock": it["stock"]}) for it in items])}


def _cycle_oracle(p):
    steps = [("goto", "/"), ("click", "#nav-mail"), ("fill", "#search", "Cycle count photos"), ("click", "#search-btn"),
             ("click", f'a:has-text("{p["subject"]}")')]
    for it in p["items"]:
        steps += [("goto", f"/admin/products?q={it['sku']}"), ("fill", f"#stock-{it['id']}", str(it["stock"])),
                  ("api", f"#product-{it['id']} {button('Update Qty')}")]
    return steps


_reg("cross.hard.cycle_count", _cycle_oracle)


# 17. mail: receipt photos -> a total
@_hard("mail.hard.expense_total", "retrieve", "train",
       "TheAgentCompany admin-collect-requests-and-compute-total-price / finance tasks (MIT) with the receipts as photos; "
       "WebArena-Pro media-dependent subset (14% for Opus 5.5 without media tools). Own wording.",
       "What is the total of my taxi receipts dated in November 2026, tips included, across the receipt scans in my "
       "“Receipts” label? Answer with the amount in dollars.", "/", 30, 4,
       "lookup; the label's scan emails (1-3 receipts per photo: kind, date, total); answer", set(),
       "3-5 November taxi receipts among 10-13 receipts; October/December taxis and other kinds do not count",
       answer_type="number")
def _(d, r, feasible):
    import json
    lid = next(x["id"] for x in d["ulabels"] if x["name"] == "Receipts")
    mids = sorted(x["message_id"] for x in d["msg_labels"] if x["label_id"] == lid)
    tok = {x["token"]: json.loads(x["spec"]) for x in d["hard_media"]}
    total = 0
    for a in d["attachments"]:
        if a["message_id"] in mids and a.get("media"):
            for x in tok[a["media"].split("/")[-1].split(".")[0]]["receipts"]:
                if x["kind"] == "Taxi fare" and x["date"].startswith("2026-11"):
                    total += x["total"]
    ans = round(total / 100, 2)
    return {"all": mids, "answer": ans, "_g": NG(ans)}


_reg("mail.hard.expense_total", lambda p: [("goto", f"/m/{m}") for m in p["all"]] + [("answer", f"${p['answer']:,.2f}")])

assert len(HARD_IDS) == 17 and all(t.startswith(("shop.hard.", "forum.hard.", "mail.hard.", "network.hard.", "forge.hard.",
                                                   "cross.hard.")) for t in HARD_IDS)
