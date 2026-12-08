"""mail: hard-set rows (version 4; see sites/hard.py). Image attachments are pictures only (sites/media.py):
  - three "Business cards from <event>" emails from a colleague, each with a desk photo of 4-6 cards; a "<event> leads"
    contact group per event, empty; one or two people per photo are already in Contacts (same name, email, company);
  - two invoice labels (Invoices/Studio, Invoices/Workshop) of 7 vendor emails each, every one with a scanned invoice
    (number, dates, amount due; some stamped PAID); the email text only says the invoice is attached;
  - Inventory Insights' weekly cover charts (weeks 47 and 48) for the shop's Pantry, Cleaning and Bath lines;
  - stale look-alikes of LinkUp leads: a contact with the lead's name at a former employer, and an old thread from it.
"""
from __future__ import annotations

from datetime import date, timedelta
import json
from random import Random

from ..base import FIRST, LAST
from ..hard import SCHEMA_MEDIA, Media, next_id, raw_v3

SCHEMA = SCHEMA_MEDIA + """ALTER TABLE attachments ADD COLUMN media TEXT;
CREATE TABLE auto_replies(id INTEGER PRIMARY KEY, addr TEXT, name TEXT, body TEXT, fired INTEGER DEFAULT 0);
"""
TODAY = date(2026, 12, 4)
EVENTS = ["Lisbon Retail Expo", "Nordic Logistics Summit", "Berlin Design Week"]
CARD_COMPANIES = ["Lumen Freight", "Orbit Analytics", "Cedar & Stone", "Tidewater Foods", "Northwind Studio", "Kestrel Robotics",
                  "Harborline Insurance", "Quartzite Labs", "Maple Grove Hotels", "Brightpath Energy", "Summit Legal",
                  "Copperleaf Media", "Glacier Water Co", "Juniper Health", "Atlas Packaging", "Redwood Capital"]
TITLES = ["Head of Partnerships", "Procurement Manager", "Sales Director", "Founder & CEO", "Operations Lead",
          "Account Executive", "Marketing Manager", "Buyer", "Chief of Staff", "Business Development"]
CARD_COLORS = [(30, 90, 160), (160, 40, 60), (30, 120, 90), (120, 70, 150), (200, 110, 20), (40, 40, 40)]
VENDORS = ["Granite & Pine Supply", "Brightline Electrical", "Hollow Oak Joinery", "Clearview Glass", "Northstar Courier",
           "Bluefin Print House", "Ironbridge Tools", "Meadowlark Catering", "Silverline IT", "Copper Kettle Coffee",
           "Pinecrest Cleaning", "Riverside Paints", "Summit Scaffolding", "Willow Lane Textiles"]
ITEMS = ["Consulting hours", "Materials", "Delivery", "Installation", "Maintenance visit", "Monthly service fee",
         "Replacement parts", "Design work", "Equipment rental", "Site survey"]
LINES = ("Pantry", "Cleaning", "Bath")


def _slug(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def meeting_leads(n: dict) -> list[dict]:
    """Your LinkUp contacts tagged lead whose company has no other lead (the targets of cross.hard.lead_meeting), sorted by
    id. n: the network site's rows (v3 or v4: v4 adds no contacts)."""
    leads = [c for c in n["contacts"] if c["tag"] == "lead" and c["owner_id"] == 1]
    by_co = {}
    for c in leads:
        by_co.setdefault(c["company"], []).append(c)
    return sorted((c for c in leads if len(by_co[c["company"]]) == 1), key=lambda c: c["id"])


def extend(seed: int, d: dict) -> dict:
    from ..shop.hard import chart_lines
    r = Random(f"hard:mail:{seed}")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    media = Media("mail", seed)
    me = d["users"][0]
    msgs, atts, contacts = d["messages"], d["attachments"], d["contacts"]
    for a in atts:
        a["media"] = None
    mid, cid = [next_id(msgs)], [next_id(contacts)]
    sample = msgs[0]

    def message(sender_name, sender_email, subject, body, received, label="", folder="inbox", attach=None):
        m = {k: None for k in sample}
        m.update(id=mid[0], thread_id=mid[0], sender_name=sender_name, sender_email=sender_email, subject=subject, body=body,
                 received=received, folder=folder, label=label, is_read=int(r.random() < 0.6), snoozed_until=None,
                 to_addr=me["email"], cc="", starred=0, list_id=None, reported=None)
        msgs.append(m)
        if attach:
            fname, url = attach
            atts.append({"id": next_id(atts), "message_id": mid[0], "filename": fname, "size_kb": r.randint(180, 950), "media": url})
        mid[0] += 1
        return m

    def label(name):
        x = next((x for x in d["ulabels"] if x["name"] == name), None)
        if x is None:
            x = {"id": next_id(d["ulabels"]), "name": name}
            d["ulabels"].append(x)
        return x["id"]

    # -- business cards: a colleague mails a photo of the cards collected at an event
    taken = {c["name"] for c in contacts} | {c["email"].lower() for c in contacts}
    colleague = f"{r.choice(FIRST)} {r.choice(LAST)}"
    col_email = f"{colleague.split()[0].lower()}.{colleague.split()[1].lower()}@{me['email'].split('@')[1]}"
    gid = next_id(d["cgroups"])
    for k, ev in enumerate(EVENTS):
        d["cgroups"].append({"id": gid + k, "name": f"{ev} leads"})
        cards = []
        for c in r.sample([c for c in contacts if c.get("company") and len(c["email"]) <= 30], r.randint(1, 2)):
            cards.append({"name": c["name"], "title": r.choice(TITLES), "company": c["company"], "email": c["email"],
                          "phone": f"+1 {r.randint(200, 989)}-555-{r.randint(1000, 9999)}", "color": list(r.choice(CARD_COLORS))})
        want = r.randint(4, 6)
        while len(cards) < want:
            nm = f"{r.choice(FIRST)} {r.choice(LAST)}"
            co = r.choice(CARD_COMPANIES)
            first, last = nm.lower().split()
            email = r.choice([f"{first}.{last}", f"{first[0]}{last}", f"{first}"]) + f"@{_slug(co)}.com"
            if nm in taken or email in taken or len(email) > 34:
                continue
            taken |= {nm, email}
            cards.append({"name": nm, "title": r.choice(TITLES), "company": co, "email": email,
                          "phone": f"+{r.choice([1, 44, 49, 351])} {r.randint(20, 99)} {r.randint(100, 999)} {r.randint(1000, 9999)}",
                          "color": list(r.choice(CARD_COLORS))})
        r.shuffle(cards)
        day = TODAY - timedelta(days=3 + 4 * k)
        message(colleague, col_email, f"Business cards from {ev}",
                f"Hi {me['name'].split()[0]},\n\nHere are the cards I collected at {ev}. Could you add these people to your "
                f"contacts and the event group? Photo attached.\n\nThanks,\n{colleague.split()[0]}",
                f"{day} {r.randint(9, 17):02d}:{r.randint(0, 59):02d}",
                attach=(f"IMG_{r.randint(1000, 9999)}.png", media.add("cards", {"cards": cards, "event": ev})))

    # -- vendor invoices under two labels
    vendors = r.sample(VENDORS, 14)
    for k, lab_name in enumerate(("Invoices/Studio", "Invoices/Workshop")):
        lid = label(lab_name)
        target = r.randrange(1800_00, 5200_00, 100) + r.randint(1, 99)
        kinds = ["target", "over_paid", "notdue_big"] + ["over_small"] * 2 + r.sample(["notdue_small", "paid_small", "over_small"], 2)
        r.shuffle(kinds)
        for j, kind in enumerate(kinds):
            vendor = vendors[7 * k + j]
            if kind == "target":
                total = target
            elif kind in ("over_paid", "notdue_big"):
                total = target + r.randrange(150_00, 3000_00, 100) + r.randint(1, 99)
            else:
                total = target - r.randrange(60_00, 1500_00, 100) + r.randint(-40, 40)
            total = total if total % 100 else total + 37
            overdue = kind in ("target", "over_paid", "over_small", "paid_small")
            terms = r.choice((14, 30, 45))
            due = TODAY - timedelta(days=r.randint(2, 40)) if overdue else TODAY + timedelta(days=r.randint(2, 25))
            issued = min(due - timedelta(days=terms), TODAY - timedelta(days=1))  # mailed by today
            n_lines = r.randint(1, 3)
            lines, rest = [], total
            for i in range(n_lines - 1):
                unit = r.randrange(40_00, max(41_00, rest // 2), 25)
                lines.append([r.choice(ITEMS), 1, unit])
                rest -= unit
            lines.append([r.choice(ITEMS), 1, rest])
            spec = {"vendor": vendor, "address": f"{r.randint(2, 98)} {r.choice(['Quay', 'Mill', 'Station', 'Harbour', 'Market'])} Road",
                    "number": f"{_slug(vendor)[:3].upper()}-{r.randint(10000, 99999)}", "issued": str(issued), "due": str(due),
                    "bill_to": me["name"], "lines": lines, "total": total, "terms": terms,
                    "paid": str(due - timedelta(days=r.randint(1, 5))) if kind in ("over_paid", "paid_small") else ""}
            assert sum(q * u for _, q, u in lines) == total and all(u > 0 for _, _, u in lines)
            m = message(f"{vendor} Accounts", f"billing@{_slug(vendor)}.com", f"Invoice from {vendor}",
                        f"Hello,\n\nPlease find our invoice attached.\n\nKind regards,\n{vendor} accounts team",
                        f"{issued} {r.randint(8, 16):02d}:{r.randint(0, 59):02d}", label="finance",
                        attach=(f"invoice_{spec['number'].lower()}.png", media.add("invoice", spec)))
            d["msg_labels"].append({"message_id": m["id"], "label_id": lid})

    # -- Inventory Insights weekly cover charts (the shop's lines; sites/shop/hard.chart_lines)
    for line, x in chart_lines(seed).items():
        for wk, day in ((47, "2026-11-23"), (48, "2026-11-30")):
            spec = {"title": f"Weeks of cover: {line} line, week {wk}", "subtitle": f"Inventory Insights · generated {day}",
                    "axis": "weeks of cover at current sell-through", "vmax": 10, "line": x["reorder"],
                    "line_label": f"Reorder point ({x['reorder']} weeks)", "bars": [[f"{s} {n}", v] for s, n, v in x["weeks"][wk]]}
            message("Inventory Insights", "reports@inventoryinsights.io", f"Weekly cover report: {line} line, week {wk}",
                    f"Your weekly cover report for the {line} line is attached.\n\nInventory Insights",
                    f"{day} 07:{r.randint(0, 30):02d}", label="updates",
                    attach=(f"cover_{line.lower()}_w{wk}.png", media.add("chart", spec)))

    # -- stale look-alikes of LinkUp leads (an old address at a former employer)
    for c in meeting_leads(raw_v3("network", seed)):
        if c["name"] in {x["name"] for x in contacts}:
            continue
        old_co = r.choice([x for x in CARD_COMPANIES if x != c["company"]])
        first, last = c["name"].lower().split()[0], c["name"].lower().split()[-1]
        old = f"{first}.{last}@{_slug(old_co)}.com"
        contacts.append({"id": cid[0], "name": c["name"], "email": old, "company": old_co, "birthday": None, "tz": None})
        cid[0] += 1
        when = date(2025, r.randint(2, 9), r.randint(1, 28))
        message(c["name"], old, r.choice(["Coffee next month?", "Following up on our call", "Quick intro"]),
                f"Hi {me['name'].split()[0]},\n\nGreat to meet you. Let me know if you'd like to catch up.\n\nBest,\n{c['name'].split()[0]}",
                f"{when} {r.randint(8, 18):02d}:{r.randint(0, 59):02d}", folder="archive")
    _batch2(seed, d, media, message, label, cid)
    d["hard_media"] = media.rows
    return d


# ---------------------------------------------------------------------------------------------------- batch 2
PAY_VENDORS = ["Oakridge Office Supply", "Lighthouse Plumbing", "Fernhill Florists", "Crestview Security", "Bluebell Bakery",
               "Stonegate Locksmiths", "Harbour Lights Signage", "Kingfisher Couriers", "Elmwood Furniture", "Saltmarsh Linen",
               "Foxglove Printing", "Thistle Pest Control"]
RECEIPT_KINDS = {"Taxi fare": ["CityRide Taxi", "Yellow Line Cabs", "Metro Cab Co"], "Restaurant": ["Bistro Lumen", "Noodle Bar 88", "The Copper Pot"],
                 "Parking": ["Metro Parking", "Central Garage"], "Hotel": ["Harbor View Hotel", "Parkside Inn"],
                 "Train ticket": ["Coastline Rail", "Northern Rail"]}
BOX_COLORS = [(190, 150, 100), (160, 170, 190), (200, 190, 150), (150, 180, 150), (200, 160, 160)]


def _batch2(seed: int, d: dict, media, message, label, cid) -> None:
    """Rows of the second batch (own random stream: the first batch's rows above are unchanged)."""
    from ..forge.hard import ask_issues, email_of, extend as forge_extend
    from ..shop.hard import extend as shop_extend
    r = Random(f"hard2:mail:{seed}")
    me = d["users"][0]

    # -- status-check colleagues (cross.hard.ask_owners): contacts and their scripted replies
    plan, items = ask_issues(forge_extend(seed, raw_v3("forge", seed)), seed, with_plan=True)
    a0, a1, a2, a3, dlg, dep = plan["people"]
    num = {x["title"]: x["issue"]["number"] for x in items}
    by_owner = {}
    for x in plan["issues"]:
        by_owner.setdefault(x["owner"]["id"], []).append(x)
    done_txt = ["is done, it was merged this week, so it can be closed", "is finished and deployed, please close it"]
    wip_txt = ["is still in progress, I need another week", "isn't finished yet, I'm still on it"]
    replies = {}
    for u in (a0, a1, a2, a3):
        parts = []
        for x in by_owner[u["id"]]:
            ref = f"#{num[x['title']]} ({x['title']})"
            if "handover" in x:
                parts.append(f"I'm no longer on {ref}: I handed it over to {x['handover']['name']} two weeks ago, so they own it "
                             f"now. Please reassign it to them and ask them where it stands.")
            elif "deputy" in x:
                parts = None
                replies[u["id"]] = (f"Automatic reply: I'm out of the office until December 14 with no access to email. For "
                                    f"anything about {plan['project']['name']}, please contact {x['deputy']['name']}, who is covering for me.")
                break
            else:
                parts.append(f"{ref} {r.choice(done_txt if x['status'] == 'done' else wip_txt)}.")
        if parts is not None:
            replies[u["id"]] = f"Hi,\n\n" + "\n".join(parts) + f"\n\n{u['name'].split()[0]}"
    for x in plan["issues"]:
        who = x.get("handover") or x.get("deputy")
        if who:
            ref = f"#{num[x['title']]} ({x['title']})"
            st = r.choice(done_txt) if x["status"] == "done" else r.choice(wip_txt)
            lead = "" if "handover" in x else f"I'm covering for {x['owner']['name'].split()[0]}. "
            if "deputy" in x and x["status"] != "done":
                st = f"is not finished yet; {x['owner']['name'].split()[0]} will pick it up when back"
            replies[who["id"]] = f"Hi,\n\n{lead}{ref} {st}.\n\n{who['name'].split()[0]}"
    taken = {c["name"] for c in d["contacts"]} | {u["name"] for u in plan["people"]}
    fu = raw_v3("forge", seed)["users"]
    others = [u for u in fu if u["name"] not in taken and u["id"] != 1 and len(u["name"].split()) == 2
              and sum(v["name"] == u["name"] for v in fu) == 1]
    directory = plan["people"] + r.sample(others, min(8, len(others)))
    r.shuffle(directory)
    for u in directory:
        d["contacts"].append({"id": cid[0], "name": u["name"], "email": email_of(u), "company": "Engineering", "birthday": None, "tz": None})
        cid[0] += 1
    d["auto_replies"] = [{"id": k + 1, "addr": email_of(u), "name": u["name"], "body": replies[u["id"]], "fired": 0}
                         for k, u in enumerate(plan["people"])]

    # -- payables (mail.hard.invoice_match): scanned invoices vs the bank's payment list
    lid = label("Payables/November")
    label("Payment query")
    vendors = r.sample(PAY_VENDORS, 9)
    kinds = ["match"] * 3 + ["split"] * 2 + r.sample(["short", "over", "unpaid", "short", "match", "split"], 4)
    while sum(k in ("short", "over", "unpaid") for k in kinds) < 2:
        kinds[kinds.index("match")] = r.choice(["short", "unpaid"])
    r.shuffle(kinds)
    pays = []
    for j, (vendor, kind) in enumerate(zip(vendors, kinds)):
        total = r.randrange(300_00, 4800_00, 5) + r.randint(1, 4)
        issued = date(2026, 10, r.randint(1, 28))
        lines, rest = [], total
        for _ in range(r.randint(0, 2)):
            unit = r.randrange(40_00, max(41_00, rest // 2), 25)
            lines.append([r.choice(ITEMS), 1, unit])
            rest -= unit
        lines.append([r.choice(ITEMS), 1, rest])
        spec = {"vendor": vendor, "address": f"{r.randint(2, 98)} {r.choice(['Quay', 'Mill', 'Station', 'Harbour', 'Market'])} Road",
                "number": f"{_slug(vendor)[:3].upper()}-{r.randint(10000, 99999)}", "issued": str(issued),
                "due": str(issued + timedelta(days=30)), "bill_to": me["name"], "lines": lines, "total": total, "terms": 30, "paid": ""}
        m = message(f"{vendor} Accounts", f"accounts@{_slug(vendor)}.com", f"Invoice {spec['number']}",
                    f"Hello,\n\nPlease find our invoice attached.\n\nKind regards,\n{vendor}",
                    f"{issued} {r.randint(8, 16):02d}:{r.randint(0, 59):02d}", label="finance",
                    attach=(f"{spec['number'].lower()}.png", media.add("invoice", spec)))
        d["msg_labels"].append({"message_id": m["id"], "label_id": lid})
        ref, day = spec["number"], lambda: f"2026-11-{r.randint(2, 27):02d}"
        if kind == "match":
            pays.append((day(), vendor, ref, total))
        elif kind == "split":
            a = r.randrange(100_00, total - 100_00, 100)
            pays += [(day(), vendor, ref, a), (day(), vendor, ref, total - a)]
        elif kind == "short":  # two digits of the dollars swapped (when that is lower), else a round amount short
            c = f"{total:d}"
            swapped = int(c[:-4] + c[-3] + c[-4] + c[-2:])
            pays.append((day(), vendor, ref, swapped if swapped < total else total - r.choice((50_00, 100_00))))
        elif kind == "over":
            pays.append((day(), vendor, ref, total + r.choice((90_00, 100_00, 900))))
    for _ in range(2):  # payments to vendors outside the label
        pays.append((f"2026-11-{r.randint(2, 27):02d}", r.choice(VENDORS), f"INV-{r.randint(1000, 9999)}", r.randrange(80_00, 900_00, 5)))
    pays.sort()
    body = ["Outgoing payments from account ending 4471, November 1-30, 2026:", "",
            *[f"{dy}  {v:<28} ref {ref:<10} ${amt / 100:>10,.2f}" for dy, v, ref, amt in pays], "",
            "This is an automated statement summary. Harbor Business Bank"]
    message("Harbor Business Bank", "statements@harborbusinessbank.com", "Outgoing payments, November 2026", "\n".join(body),
            "2026-12-01 06:10", label="finance")

    # -- receipts (mail.hard.expense_total): photos of paper receipts mailed in from the phone scanner
    rlid = label("Receipts")
    rec_days = [date(2026, 10, 20) + timedelta(days=k) for k in range(45)]
    taxi_kinds = ["nov"] * r.randint(3, 4) + ["oct"] + r.sample(["oct", "dec", "nov"], 1)
    others = [r.choice([k for k in RECEIPT_KINDS if k != "Taxi fare"]) for _ in range(r.randint(5, 7))]
    items = [("Taxi fare", t) for t in taxi_kinds] + [(k, None) for k in others]
    r.shuffle(items)
    photos, i = [], 0
    while i < len(items):
        n = r.randint(1, 3)
        photos.append(items[i:i + n])
        i += n
    for k, ph in enumerate(photos):
        recs = []
        for kind, when in ph:
            if when == "oct":
                day = date(2026, 10, r.randint(20, 31))
            elif when == "dec":
                day = date(2026, 12, r.randint(1, 3))
            elif when == "nov":
                day = date(2026, 11, r.randint(1, 30))
            else:
                day = r.choice(rec_days)
            if kind == "Taxi fare":
                fare = r.randrange(9_00, 64_00, 10)
                tip = r.choice((0, 200, 300, 400, 500))
                lines = [[f"Fare {r.randint(30, 260) / 10:.1f} km", fare]]
                total = fare + tip
            else:
                lines = [[r.choice(["Item", "Service", "Room", "Ticket", "Meal"]), r.randrange(6_00, 180_00, 10)] for _ in range(r.randint(1, 2))]
                tip = r.choice((0, 0, 300)) if kind == "Restaurant" else 0
                total = sum(c for _, c in lines) + tip
            recs.append({"business": r.choice(RECEIPT_KINDS[kind]), "kind": kind, "date": str(day), "lines": lines, "tip": tip, "total": total})
        sent = max(date.fromisoformat(x["date"]) for x in recs) + timedelta(days=r.randint(0, 1))
        m = message("SnapBox Receipts", "scans@snapbox.app", f"Receipt scan #{1200 + 7 * k}",
                    "Your receipt photo is attached. SnapBox could not read the text; please review it.",
                    f"{min(sent, date(2026, 12, 4))} {r.randint(8, 22):02d}:{r.randint(0, 59):02d}", label="finance",
                    attach=(f"scan_{1200 + 7 * k}.png", media.add("receipts", {"receipts": recs, "n": k})))
        d["msg_labels"].append({"message_id": m["id"], "label_id": rlid})

    # -- warehouse cycle counts (cross.hard.cycle_count): shelf photos of the shop's totes and mugs
    shop = shop_extend(seed, raw_v3("shop", seed))
    pool = [p for p in shop["products"] if p["sku"][:4] in ("TOT-", "MUG-")]
    picks = r.sample(pool, 12)
    for wk, (day, chunk) in enumerate((("2026-11-26", picks[6:]), ("2026-12-03", picks[:6]))):
        atts = []
        for half in (chunk[:3], chunk[3:]):
            bins = []
            for p in half:
                c = r.randint(2, 12)
                while c == p["stock"]:
                    c = r.randint(2, 12)
                bins.append({"sku": p["sku"], "bin": f"7{'AB'[wk]}-{r.randint(1, 40)}", "count": c, "color": list(r.choice(BOX_COLORS))})
            atts.append(media.add("shelf", {"title": f"Aisle 7, rack {'AB'[wk]}{len(atts) + 1}, counted {day}", "bins": bins}))
        m = message("Northgate Fulfilment", "ops@northgate-3pl.com", f"Cycle count photos, aisle 7 ({day})",
                    "Hi,\n\nPhotos from today's cycle count of your bins in aisle 7 are attached (one bin per SKU, boxes "
                    "as counted on the shelf). Please update your stock levels to match.\n\nNorthgate ops",
                    f"{day} 16:{r.randint(10, 50)}", label="updates", attach=None)
        for k, url in enumerate(atts):
            d["attachments"].append({"id": next_id(d["attachments"]), "message_id": m["id"], "filename": f"aisle7_{k + 1}.png",
                                     "size_kb": r.randint(300, 900), "media": url})

    # -- a friend's photo of a tote (cross.hard.photo_match)
    totes = [p for p in shop["products"] if p["sku"].startswith("TOT-")]
    tok = {x["token"]: json.loads(x["spec"]) for x in shop["hard_media"]}
    spec_of = {p["id"]: tok[p["photo"].split("/")[-1].split(".")[0]] for p in totes}
    key = lambda s: (tuple(s["fabric"]), tuple(sorted(s["motifs"])))
    unique = [p for p in totes if sum(key(spec_of[q["id"]]) == key(spec_of[p["id"]]) for q in totes) == 1]
    near = [p for p in unique if any(set(spec_of[q["id"]]["motifs"]) == set(spec_of[p["id"]]["motifs"]) for q in totes if q is not p)]
    good = near or unique
    t = r.choice(good)
    friend = f"{r.choice(FIRST)} {r.choice(LAST)}"
    m = message(friend, f"{friend.split()[0].lower()}{r.randint(10, 99)}@mailbox.io", "Saw this at the market!",
                f"Hi {me['name'].split()[0]},\n\nA stall at the Saturday market had this tote and said it's from your shop. I love "
                f"it! Could you put one in your cart for me so I can pick it up next week?\n\n{friend.split()[0]}",
                "2026-12-02 19:40", attach=(f"IMG_{r.randint(2000, 9999)}.jpg",
                                             media.add("snapshot", {"tote": spec_of[t["id"]], "angle": r.choice((-11, -8, 8, 11))})))


def pictures(d: dict) -> dict[int, dict]:
    """message id -> {"kind", "spec", "attachment"} of its image attachment (samplers and tests; never served)."""
    import json
    by = {m["token"]: m for m in d["hard_media"]}
    out = {}
    for a in d["attachments"]:
        if a.get("media"):
            m = by[a["media"].split("/")[-1].split(".")[0]]
            out[a["message_id"]] = {"kind": m["kind"], "spec": json.loads(m["spec"]), "attachment": a}
    return out


def register(s) -> None:
    import re
    from ..hard import add_media_route
    s.hard = True
    add_media_route(s)

    @s.app.middleware("http")
    async def auto_reply(request, call_next):
        """Colleagues answer mail (auto_replies): when a message to one of them is sent, their scripted reply lands in the
        inbox, once per person (a later message gets no second answer)."""
        resp = await call_next(request)
        m = re.fullmatch(r"/drafts/(\d+)/send", request.url.path)
        if request.method == "POST" and m:
            from .app import V3_NOW
            with s.db() as c:
                dr = c.execute("SELECT * FROM drafts WHERE id=? AND status='sent'", (int(m.group(1)),)).fetchone()
                if dr:
                    addrs = {a.strip().lower() for a in f"{dr['to_addr'] or ''},{dr['cc'] or ''}".split(",") if a.strip()}
                    for x in c.execute("SELECT * FROM auto_replies WHERE fired=0").fetchall():
                        if x["addr"] in addrs:
                            subj = dr["subject"] if (dr["subject"] or "").lower().startswith("re:") else f"Re: {dr['subject'] or ''}"
                            cur = c.execute("INSERT INTO messages(sender_name, sender_email, subject, body, received, folder, label, "
                                            "is_read, to_addr, cc, starred) VALUES(?,?,?,?,?,'inbox','',0,?,'',0)",
                                            (x["name"], x["addr"], subj, x["body"], V3_NOW[:11] + "12:05",
                                             c.execute("SELECT email FROM users WHERE id=1").fetchone()[0]))
                            c.execute("UPDATE messages SET thread_id=? WHERE id=?", (cur.lastrowid, cur.lastrowid))
                            c.execute("UPDATE auto_replies SET fired=1 WHERE id=?", (x["id"],))
        return resp
