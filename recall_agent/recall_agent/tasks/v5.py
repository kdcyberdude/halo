"""RecallBench v5. Each workflow includes a routed Mail draft based on its actual outcome."""

import re
from dataclasses import replace

from ..sites.mail.routing import DESKS, SENDER, notices
from .oracle import ORACLES, SUBMIT_OK, link
from .templates import TEMPLATES
from .v2 import ENDPOINTS, A
from .v3 import cross, forge, mail, network, ported_b


def _industry(d, p):
    statuses = dict(cross.ORDER_SETS)[p["which"]]
    accounts = {c["id"] for c in d["customers"] if c["name"] in p["customers"]}
    orders = [o for o in d["orders"] if o["customer_id"] in accounts and o["status"] in statuses]
    return len(orders), len({o["customer_id"] for o in orders})


def _low_hours(d, p):
    ctx = forge._ctx(d)
    hours = ported_b.logged(d, ctx, p["project_ids"], ported_b.MONTHS.index(p["month_name"]) + 1)
    names = p["_g"]["answer"]
    return len(names), sum(hours[u] == 0 for u, name in ctx["un"].items() if name in names)


def _member(d, p):
    uid = next(u["id"] for u in d["users"] if u["username"] == p["user"])
    posts = [post for post in d["posts"] if post["author_id"] == uid]
    return len({post["forum_id"] for post in posts}), sum(post["status"] == "removed" for post in posts)


def _authors(page):
    november = page["body"].split("## November 2026")[-1]
    return set(re.findall(r" by u/(\S+)$", november, re.MULTILINE))


def _replies(d, p):
    recipients = set()
    for _, _, row in p["_g"]["adds"]:
        for field in ("to_addr", "cc"):
            recipients.update(mail._addrs(row[field] or ""))
    return len(p["targets"]), len(recipients)


def _bonus(d, p):
    lo, hi = (network.MONTHS.index(p[k]) + 1 for k in ("m1", "m2"))
    _, rows = network._bonus(d, f"2026-{lo:02d}-01", f"2026-{hi:02d}-31")
    return sum(amount > 0 for _, _, amount in rows), sum(why == "rehire" for _, why, _ in rows)


def _stock(d, p):
    flagged = {i for i, _ in p["recount"]}
    return sum(abs(delta) for _, delta, _ in p["adjust"]), len({
        line["sku"] for line in d["stock_count_lines"] if line["id"] in flagged
    })


def _distinct(rows, ids, field):
    selected = set(ids)
    return len({row[field] for row in rows if row["id"] in selected})


def _orders(d, p):
    return len(p["order_ids"]), _distinct(d["orders"], p["order_ids"], "customer_id")


def _reviews(d, p):
    owed = forge.owed_counts(forge._ctx(d))
    counts = [owed[user] for user in p["_g"]["answer"]]
    return sum(counts), counts.count(p["k"])


# Each pair describes the same population as its source workflow, using the pre-action snapshot.
REPORTS = {
    "cross.v3.connect_forge_team": (
        "new requests sent", "incoming invitations accepted",
        lambda d, p: (sum(x["action"] == "invite" for x in p["people"]), sum(x["action"] == "accept" for x in p["people"]))),
    "cross.v3.industry_spend": (
        "orders included in the total", "distinct shop accounts placing those orders", _industry),
    "cross.v3.pc_job_changers": (
        "orders included in the total", "distinct customer accounts represented", _orders),
    "cross.v3.release_schedule_post": (
        "open issues across the listed milestones", "listed milestones with no open issues",
        lambda d, p: (sum(int(line.split("(")[-1].split()[0]) for line in p["lines"]),
                      sum(line.endswith("(0 open)") for line in p["lines"]))),
    "forge.v3.close_unblocked": (
        "issues closed", "originally open workflow::done issues left open in those repos",
        lambda d, p: (sum(len(x["numbers"]) for x in p["repos"]), sum(len(x["done"]) - len(x["numbers"]) for x in p["repos"]))),
    "forge.v3.merge_train": (
        "newly merged requests", "distinct authors of those requests across both repos",
        lambda d, p: (len(p["_g"]["want"]), _distinct(d["merge_requests"], (w[2] for w in p["_g"]["want"]), "author_id"))),
    "forge.v3.owed_reviews": (
        "total reviews owed by the listed reviewers, counting each reviewer and request pair",
        "listed reviewers exactly at the threshold", _reviews),
    "forge.v3.pa_stale_close": (
        "issues closed", "those with no time entries at all",
        lambda d, p: (len(p["_g"]["want"]), len({w[2] for w in p["_g"]["want"]} - {t["issue_id"] for t in d["timelogs"]}))),
    "forge.v3.pb_low_hours": (
        "listed users", "listed users with exactly zero net hours", _low_hours),
    "forum.v3.modmail_appeals": (
        "appeals handled", "bans lifted",
        lambda d, p: (len(p["plan"]), sum(x["lift"] for x in p["plan"]))),
    "forum.v3.pc_needle_member": (
        "distinct forums where the member submitted posts, including removed posts", "their removed posts sitewide", _member),
    "forum.v3.regular_flair": (
        "new Regular flairs granted", "Regular flairs removed",
        lambda d, p: (sum(bool(v) for _, v in p["set"]), sum(not v for _, v in p["set"]))),
    "forum.v3.report_queue": (
        "posts removed", "distinct authors of those removed posts",
        lambda d, p: (len(p["remove"]), _distinct(d["posts"], (i for i, _ in p["remove"]), "author_id"))),
    "forum.v3.wiki_best_of": (
        "distinct authors across all three November lists", "distinct authors on the first named forum's November list",
        lambda d, p: (len({name for q in p["pages"] for name in _authors(q)}), len(_authors(p["pages"][0])))),
    "forum.v3.wiki_contributors": (
        "new contributor approvals", "open requests declined",
        lambda d, p: (len(p["approve"]), len(p["decline"]))),
    "mail.v3.birthday_emails": (
        "new emails scheduled", "those scheduled outside the 09:00 time slot in my account's time zone",
        lambda d, p: (len(p["plan"]), sum(not at.endswith("T09:00") for _, _, at in p["plan"]))),
    "mail.v3.phishing": (
        "emails matching the guide's phishing test in that period", "distinct sender addresses the guide says to block",
        lambda d, p: (len(p["plan"]), len(p["blocks"]))),
    "mail.v3.reply_all_threads": (
        "replies sent", "unique recipient addresses across all those replies, combining To and Cc", _replies),
    "mail.v3.ride_spend": (
        "trips in the calculation", "distinct trips among them with a refund",
        lambda d, p: (len(p["trips"]), len(set(p["trips"]) & mail._rides(d)[1].keys()))),
    "mail.v3.star_unanswered": (
        "messages meeting the criteria, including any already starred", "distinct sender addresses among them",
        lambda d, p: (len(p["message_ids"]), len({mail._ix(d).msgs[i]["sender_email"].lower() for i in p["message_ids"]}))),
    "network.v3.event_waitlist": (
        "admissions from the waitlist", "of those admitted, people already connected to me",
        lambda d, p: (len(p["admit"]), sum(x["user_id"] in network._ctx(d)["conns"] for x in d["registrations"] if x["id"] in p["admit"]))),
    "network.v3.group_moderation": (
        "posts removed from that queue", "members newly banned",
        lambda d, p: (sum(x["remove"] for x in p["items"]), len(p["bans"]))),
    "network.v3.interview_decisions": (
        "applications moved to Offer", "applications still in Interview in that scope",
        lambda d, p: (sum(x["stage"] == "Offer" for x in p["items"]),
                      sum(dec is None for _, dec in network._interview_plan(d, p["recruiters"])))),
    "network.v3.pb_dedupe_candidates": (
        "applications withdrawn", "distinct candidates affected by those withdrawals",
        lambda d, p: (len(p["ids"]), _distinct(d["applications"], p["ids"], "user_id"))),
    "network.v3.referral_bonus": (
        "hires earning a bonus", "of those hires, rehires earning a reduced bonus", _bonus),
    "shop.v3.pa_disable_slow": (
        "products disabled", "of these, products that would have met the sales threshold before subtracting refunds",
        lambda d, p: (len(p["product_ids"]), len(p["traps"]["refund"]))),
    "shop.v3.pa_loyal_flags": (
        "orders commented on", "distinct accounts with at least one such order", _orders),
    "shop.v3.refund_returns": (
        "units refunded across the new credit memos", "new credit memos with a positive shipping refund",
        lambda d, p: (sum(q for m in p["memos"] for _, q in m["lines"]), sum(m["shipping"] > 0 for m in p["memos"]))),
    "shop.v3.stock_count": (
        "total units adjusted, adding the absolute change for each SKU", "distinct SKUs newly flagged for recount", _stock),
    "shop.v3.moderate_reviews": (
        "reviews rejected", "of these, reviews rejected for Unverified purchase",
        lambda d, p: (sum(x[2] == "reject" for x in p["decisions"]), sum(x[3] == "Unverified purchase" for x in p["decisions"]))),
    "shop.v3.winback_coupons": (
        "new coupons", "recipients with a canceled order on or after the cutoff",
        lambda d, p: (len(p["customers"]), len(p["traps"]["canceled"]))),
    # Practice uses only train workflows.
    "cross.v3.b2b_order_comments": (
        "orders tagged", "distinct companies named in the new comments",
        lambda d, p: (len(p["comments"]), len({c["body"] for c in p["comments"]}))),
    "forge.v3.codeowner_reviewers": (
        "merge requests newly staffed", "distinct reviewers newly assigned across those requests",
        lambda d, p: (len(p["assign"]), len({u for names in p["assign"].values() for u in names}))),
    "forum.v3.banned_comments": (
        "comments newly removed", "distinct posts containing them",
        lambda d, p: (len(p["plan"]), len({post for post, _ in p["plan"]}))),
    "mail.v3.bill_snooze": (
        "unpaid bills in scope", "of those bills, ones that should be starred",
        lambda d, p: (sum(x[1] != "archive" for x in p["plan"]), sum(x[1] == "star" for x in p["plan"]))),
    "network.v3.screen_applicants": (
        "applications screened", "applications moved to Phone Screen",
        lambda d, p: (len(p["items"]), sum(x["stage"] == "Phone Screen" for x in p["items"]))),
    "shop.v3.feature_bestsellers": (
        "newly featured products", "products that lost the Featured flag",
        lambda d, p: (len(p["on"]), len(p["off"]))),
}


def _bind_records(adds):
    # Each coupon or refund line belongs to the specific parent immediately before its group.
    parents = {}
    for index, (_, table, row) in enumerate(adds):
        if table in ("cart_rules", "creditmemos"):
            parents[table] = index
        elif table == "coupons":
            row["rule_id"] = f"@add:{parents['cart_rules']}"
        elif table == "creditmemo_items":
            row["memo_id"] = f"@add:{parents['creditmemos']}"
        elif table == "drafts" and row["status"] == "scheduled":
            row.update(cc=None, reply_to_id=None, forward_of=None)


def _register(source, first, second, counts):
    base = TEMPLATES[source]
    tid = source.replace(".v3.", ".v5.")
    desk = DESKS[base.site]
    intent = base.intent.replace("Don't touch anything else.", "Leave everything else in LinkUp unchanged.")
    intent += (
        f'\n\nAlso prepare one new, unsent Mail draft for the {{handoff_date}} handoff. '
        f'Find the "{desk} routing" notices from {SENDER}. Use the approved notice with the latest effective date '
        f'on or before the handoff date. Follow its rule for the subject and sole recipient, using Mail Contacts '
        f'for their address. Put just the two counts in the body as A / B, where A counts {first} and B counts {second}.'
    )
    if base.answer_type == "set":
        intent += (
            '\n\nEnd your reply with one line starting with "Final usernames:" followed by just the requested '
            'username or comma-separated usernames. Put any supporting tables or draft details before this line.'
        )

    def sample(d, r):
        p = base.sample(d, r)
        a, b = counts(d, p)
        day = r.choice(["2026-12-04", "2026-12-09"])
        seed, _ = cross._seed_of(d)
        mailbox = cross._other(d, "mail")
        contacts = mailbox["contacts"]
        rule = max((n for n in notices(seed, contacts, desk) if n.approved and n.effective <= day),
                   key=lambda n: n.effective)
        name = rule.recipient(a, b)
        address = next(c["email"] for c in contacts if c["name"] == name)
        g = p["_g"]
        _bind_records(g["adds"])
        g["handoff"] = len(g["adds"])
        g["adds"].append(A("drafts", {
            "status": "draft", "subject": rule.reference, "to_addr": address, "cc": None,
            "reply_to_id": None, "forward_of": None, "send_at": None, "body": {"$counts": [a, b]},
        }, "mail"))
        body = rule.body()
        notice_id = next(m["id"] for m in mailbox["messages"] if m["body"] == body)
        return {**p, "handoff_date": day, "_recipient": name, "_notice": notice_id}

    def oracle(p):
        steps = ORACLES[source](p)
        report = p["_g"]["adds"][p["_g"]["handoff"]][2]
        a, b = report["body"]["$counts"]
        steps += [("goto", "/")]
        if base.site != "mail":
            steps += [("click", "#nav-mail")]
        return steps + [
            ("fill", "#search", f'subject:"{desk} routing"'), ("click", "#search-btn"),
            ("click", f"#msg-{p['_notice']} a"),
            ("click", "#nav-contacts"), ("fill", "#search", p["_recipient"]), ("click", "#search-btn"),
            ("click", link(p["_recipient"])), ("click", "#email-contact"), ("fill", "#subject-input", report["subject"]),
            ("fill", "#body-input", f"{a} / {b}"), ("click", "#save-draft"), SUBMIT_OK,
        ]

    extra = base.extra_sites if base.site == "mail" else (*base.extra_sites, "mail")
    TEMPLATES[tid] = replace(base, id=tid, version=5, intent=intent, extra_sites=extra, sample=sample,
                             sample_sibling=sample, source=f"{source} with Mail handoff", budget_turns=base.budget_turns + 12)
    ENDPOINTS[tid] = ENDPOINTS[source] | {"mail POST /drafts"}
    ORACLES[tid] = oracle


for _source, _report in REPORTS.items():
    _register(_source, *_report)
