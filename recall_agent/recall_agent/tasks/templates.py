"""TaskTemplate registry: v0 has 10 templates per site, split train/test by template (fixed here, stratified by site).
The v1 templates (version=1: bulk, chained, adaptation and aggregation tasks on larger data) live in v1.py."""
from __future__ import annotations

from dataclasses import dataclass, field
from random import Random
from typing import Callable

from ..sites.base import FIRST, LAST, WORDS


@dataclass
class Task:
    task_id: str            # f"{template_id}:{seed}:{i}"
    template_id: str
    site: str               # "shop" | "forge" | "forum" | "network"
    split: str              # "train" | "test"
    intent: str             # natural-language instruction shown to the agent
    params: dict            # slot values
    start_path: str         # relative to the site base URL
    kind: str               # "mutate" | "retrieve"
    sibling_params: dict = field(default_factory=dict)  # another instance of the same template (warm-mode recording)
    version: int = 0        # benchmark version of the template (0: single-action tasks, 1: harder RecallBench v1, 2: v2)
    budget_turns: int = 30  # recommended max agent turns (model calls) for this task

    @property
    def seed(self) -> int:
        return int(self.task_id.split(":")[1])


@dataclass(frozen=True)
class TaskTemplate:
    id: str
    site: str
    kind: str               # "mutate" | "retrieve"
    split: str              # "train" | "test"
    intent: str             # str.format template over params
    start_path: str
    sample: Callable[[dict, Random], dict]  # (seeded site data, rng) -> params
    answer_type: str = ""   # retrieve only: "number" | "text" | "phone"
    version: int = 0
    budget_turns: int = 30
    sibling_intent: str = ""  # intent for the sibling instance when it is a different (related) action; "" = intent
    sample_sibling: Callable[[dict, Random], dict] | None = None  # sampler for such a sibling; None = sample
    source: str = ""        # v2: provenance, e.g. "WebArena-Verified intent_template_id=25" or "REAL gomail-21"
    extra_sites: tuple = ()  # v2 cross-site tasks: other sites started in the same episode (linked from the top nav)


TEMPLATES: dict[str, TaskTemplate] = {}


def _t(id, kind, split, intent, start_path, answer_type=""):
    def deco(fn):
        TEMPLATES[id] = TaskTemplate(id, id.split(".")[0], kind, split, intent, start_path, fn, answer_type)
        return fn
    return deco


def _by(rows, key, val):
    return next(x for x in rows if x[key] == val)


def _phrase(r, options):
    return f"{r.choice(options)} ({r.choice(WORDS)}-{r.randint(10, 99)})"


# ---------------------------------------------------------------------------------------- shop
@_t("shop.admin.cancel_order", "mutate", "train", "Cancel order #{order_id} in the shop admin.", "/admin")
def _(d, r):
    return {"order_id": r.choice([o for o in d["orders"] if o["status"] in ("pending", "processing")])["id"]}


@_t("shop.admin.update_price", "mutate", "train", 'Change the price of the product "{name}" to ${price}.', "/admin")
def _(d, r):
    p = r.choice(d["products"])
    price = round(p["price"] * r.choice([0.6, 0.75, 0.85, 1.1, 1.25, 1.4]), 2)
    return {"product_id": p["id"], "sku": p["sku"], "name": p["name"], "price": f"{price:.2f}"}


@_t("shop.admin.update_stock", "mutate", "test", "Set the quantity in stock for SKU {sku} to {qty}.", "/admin")
def _(d, r):
    p = r.choice(d["products"])
    return {"product_id": p["id"], "sku": p["sku"], "qty": r.choice([q for q in range(0, 501, 5) if q != p["stock"]])}


@_t("shop.admin.order_comment", "mutate", "train", 'Add the comment "{comment}" to order #{order_id}.', "/admin")
def _(d, r):
    return {"order_id": r.choice(d["orders"])["id"], "comment": _phrase(r, [
        "Customer requested gift wrapping", "Refund approved by support", "Address confirmed by phone",
        "Expedite shipping", "Replacement item promised", "Hold until payment clears"])}


@_t("shop.admin.create_coupon", "mutate", "train", "Create a new coupon with code {code} that gives {discount}% off.", "/admin")
def _(d, r):  # seeded coupon codes end in 5-30, so 31-99 never collides
    return {"code": f"{r.choice(WORDS).upper()}{r.randint(31, 99)}", "discount": r.choice([5, 10, 12, 15, 20, 25, 30, 40, 50])}


@_t("shop.admin.customer_email", "retrieve", "train", "What is the email address of the customer {name}?", "/admin", "text")
def _(d, r):
    c = r.choice(d["customers"])
    return {"customer_id": c["id"], "name": c["name"]}


@_t("shop.store.add_to_cart", "mutate", "train", 'Add {qty} of "{name}" to my shopping cart.', "/")
def _(d, r):
    p = r.choice([p for p in d["products"] if p["enabled"] and p["stock"] >= 5])
    return {"product_id": p["id"], "name": p["name"], "qty": r.randint(2, 5)}


@_t("shop.store.write_review", "mutate", "test", 'Write a {rating}-star review for "{name}" that says "{text}".', "/")
def _(d, r):
    p = r.choice([p for p in d["products"] if p["enabled"]])
    return {"product_id": p["id"], "name": p["name"], "rating": r.randint(1, 5), "text": _phrase(r, [
        "Exactly as described", "Arrived quickly and works well", "Quality could be better", "Love the color",
        "Would not buy again", "Great gift idea"])}


@_t("shop.admin.order_total", "retrieve", "train",
    "What is the grand total of order #{order_id}? Answer with just the amount.", "/admin", "number")
def _(d, r):
    return {"order_id": r.choice(d["orders"])["id"]}


@_t("shop.admin.customer_order_count", "retrieve", "test",
    "How many orders has the customer {name} placed in total?", "/admin", "number")
def _(d, r):
    cid = r.choice(sorted({o["customer_id"] for o in d["orders"]}))
    return {"customer_id": cid, "name": _by(d["customers"], "id", cid)["name"]}


# --------------------------------------------------------------------------------------- forge
def _proj(d, r):
    p = r.choice(d["projects"])
    return p, {"project_id": p["id"], "project": p["name"]}


def _issue(d, r, cond=lambda i: True):
    i = r.choice([i for i in d["issues"] if cond(i)])
    p = _by(d["projects"], "id", i["project_id"])
    return i, {"project_id": p["id"], "project": p["name"], "number": i["number"], "title": i["title"]}


@_t("forge.issue.create", "mutate", "train", 'In the {project} project, open a new issue titled "{title}".', "/")
def _(d, r):
    p, out = _proj(d, r)
    taken = {i["title"] for i in d["issues"] if i["project_id"] == p["id"]}
    while True:
        t = f"{r.choice(['Fix', 'Add', 'Improve', 'Clarify'])} {r.choice(WORDS)} {r.choice(['import', 'sync', 'search', 'export', 'alerts', 'onboarding'])}"
        if t not in taken:
            return {**out, "title": t}


@_t("forge.issue.close", "mutate", "train", 'Close issue #{number} ("{title}") in the {project} project.', "/")
def _(d, r):
    return _issue(d, r, lambda i: i["state"] == "open")[1]


@_t("forge.issue.assign", "mutate", "test", "Assign issue #{number} in the {project} project to {username}.", "/")
def _(d, r):
    i, out = _issue(d, r)
    team = [m["user_id"] for m in d["members"] if m["project_id"] == i["project_id"] and m["user_id"] != i["assignee_id"]]
    return {**out, "username": _by(d["users"], "id", r.choice(team))["username"]}


@_t("forge.milestone.create", "mutate", "train",
    'Create a milestone called "{title}" in the {project} project with due date {due_date}.', "/")
def _(d, r):
    _, out = _proj(d, r)
    return {**out, "title": f"{r.choice(['Release', 'Sprint', 'Hardening', 'Launch'])} {r.randint(13, 99)}",
            "due_date": f"2027-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"}


@_t("forge.member.add", "mutate", "test", "Add {username} to the {project} project as a {role}.", "/")
def _(d, r):
    p, out = _proj(d, r)
    members = {m["user_id"] for m in d["members"] if m["project_id"] == p["id"]}
    u = r.choice([u for u in d["users"] if u["id"] not in members])
    return {**out, "username": u["username"], "role": r.choice(["Guest", "Reporter", "Developer", "Maintainer"])}


@_t("forge.user.follow", "mutate", "train", "Follow the user {username} on Forge.", "/")
def _(d, r):
    followed = {f["followee_id"] for f in d["follows"]} | {1}
    u = r.choice([u for u in d["users"] if u["id"] not in followed])
    return {"user_id": u["id"], "username": u["username"]}


@_t("forge.user.set_status", "mutate", "train", 'Set your Forge status message to "{message}".', "/")
def _(d, r):
    return {"message": _phrase(r, ["Out of office until Monday", "Reviewing PRs today", "On call this week",
                                   "Heads down on the release", "Back from vacation"])}


@_t("forge.issue.count_open", "retrieve", "train", "How many open issues does the {project} project have?", "/", "number")
def _(d, r):
    return _proj(d, r)[1]


@_t("forge.issue.assignee", "retrieve", "test",
    "Who is assigned to issue #{number} in the {project} project? Reply with their username.", "/", "text")
def _(d, r):
    return _issue(d, r, lambda i: i["assignee_id"] is not None)[1]


@_t("forge.milestone.due", "retrieve", "train",
    'What is the due date of the "{title}" milestone in the {project} project? Answer as YYYY-MM-DD.', "/", "text")
def _(d, r):
    m = r.choice(d["milestones"])
    p = _by(d["projects"], "id", m["project_id"])
    return {"project_id": p["id"], "project": p["name"], "title": m["title"]}


# --------------------------------------------------------------------------------------- forum
def _post(d, r, cond=lambda p: True):
    p = r.choice([p for p in d["posts"] if cond(p)])
    return p, {"post_id": p["id"], "title": p["title"], "forum": _by(d["forums"], "id", p["forum_id"])["name"]}


@_t("forum.post.create", "mutate", "train", 'Create a post in f/{forum} titled "{title}" with the body "{body}".', "/")
def _(d, r):
    f = r.choice(d["forums"])
    return {"forum_id": f["id"], "forum": f["name"],
            "title": f"{r.choice(['Anyone else into', 'My take on', 'Question about', 'Notes from'])} {r.choice(WORDS)} {f['name']}",
            "body": _phrase(r, ["Would love some feedback", "Here is what worked for me", "Long time lurker, first post"])}


@_t("forum.post.upvote", "mutate", "train", 'Upvote the post "{title}" in f/{forum}.', "/")
def _(d, r):
    voted = {v["post_id"] for v in d["votes"]}
    return _post(d, r, lambda p: p["id"] not in voted)[1]


@_t("forum.post.comment", "mutate", "train", 'Comment "{text}" on the post "{title}" in f/{forum}.', "/")
def _(d, r):
    return {**_post(d, r)[1], "text": _phrase(r, ["Thanks for sharing", "Totally agree with this", "Bookmarked",
                                                  "Could you post an update later?", "This helped me a lot"])}


@_t("forum.comment.reply", "mutate", "test", 'Reply "{text}" to the comment by {author} on the post "{title}".', "/")
def _(d, r):
    tops = [c for c in d["comments"] if c["parent_id"] is None]
    key = [(c["post_id"], c["author_id"]) for c in tops]
    c = r.choice([c for c in tops if key.count((c["post_id"], c["author_id"])) == 1])
    _, out = _post(d, r, lambda p: p["id"] == c["post_id"])
    return {**out, "comment_id": c["id"], "author": _by(d["users"], "id", c["author_id"])["username"],
            "text": _phrase(r, ["Good point", "Same here", "Thanks, that worked", "I disagree, respectfully"])}


@_t("forum.forum.subscribe", "mutate", "test", "Subscribe to the f/{forum} forum.", "/")
def _(d, r):
    subbed = {s["forum_id"] for s in d["subscriptions"]}
    f = r.choice([f for f in d["forums"] if f["id"] not in subbed])
    return {"forum_id": f["id"], "forum": f["name"]}


@_t("forum.user.bio", "mutate", "train", 'Change your profile bio to "{bio}".', "/")
def _(d, r):
    return {"bio": _phrase(r, ["Weekend tinkerer", "Coffee first, questions later", "Learning something new every day",
                               "Mostly here for the guides"])}


@_t("forum.post.edit", "mutate", "train", 'Edit your post "{title}" so its body reads "{body}".', "/")
def _(d, r):
    return {**_post(d, r, lambda p: p["author_id"] == 1)[1],
            "body": _phrase(r, ["Update: solved it", "Edit: added photos", "Edit: fixed a typo", "Update: thanks all"])}


@_t("forum.post.score", "retrieve", "train", 'What is the current score of the post "{title}" in f/{forum}?', "/", "number")
def _(d, r):
    return _post(d, r)[1]


@_t("forum.forum.top_post", "retrieve", "test", "What is the title of the highest-scoring post in f/{forum}?", "/", "text")
def _(d, r):
    f = r.choice(d["forums"])
    return {"forum_id": f["id"], "forum": f["name"]}


@_t("forum.user.post_count", "retrieve", "train", "How many posts has u/{username} submitted?", "/", "number")
def _(d, r):
    p, _ = _post(d, r)
    return {"username": _by(d["users"], "id", p["author_id"])["username"], "post_id": p["id"], "title": p["title"]}


# ------------------------------------------------------------------------------------- network
def _person(d, r, cond):
    u = r.choice([u for u in d["users"] if u["id"] != 1 and cond(u)])
    return {"person_id": u["id"], "name": u["name"]}


def _connected(d):
    return {c["b"] for c in d["connections"] if c["a"] == 1}


@_t("network.connect.send", "mutate", "train", 'Send a connection request to {name} with the note "{note}".', "/")
def _(d, r):
    busy = _connected(d) | {q["from_id"] for q in d["conn_requests"]} | {q["to_id"] for q in d["conn_requests"]}
    return {**_person(d, r, lambda u: u["id"] not in busy),
            "note": _phrase(r, ["Great meeting you at the summit", "Would love to swap notes on hiring",
                                "Fellow alum here, let's connect"])}


@_t("network.connect.accept", "mutate", "test", "Accept the pending connection request from {name}.", "/")
def _(d, r):
    q = r.choice([q for q in d["conn_requests"] if q["to_id"] == 1])
    return {"person_id": q["from_id"], "name": _by(d["users"], "id", q["from_id"])["name"]}


@_t("network.message.send", "mutate", "train", 'Send a message to {name} saying "{text}".', "/")
def _(d, r):
    conn = _connected(d)
    return {**_person(d, r, lambda u: u["id"] in conn),
            "text": _phrase(r, ["Are you free for a call this week?", "Thanks for the referral", "Congrats on the new role"])}


@_t("network.contact.create", "mutate", "train", "Add a new contact: {name}, email {email}, company {company}.", "/")
def _(d, r):
    taken = {c["name"] for c in d["contacts"]} | {u["name"] for u in d["users"]}
    while (name := f"{r.choice(FIRST)} {r.choice(LAST)}") in taken:
        pass
    co = f"{r.choice(WORDS).title()} {r.choice(['Group', 'Partners', 'Works'])}"
    return {"name": name, "email": f"{name.split()[0].lower()}@{co.split()[0].lower()}.io", "company": co}


@_t("network.contact.update_email", "mutate", "test", "Change the email of the contact {name} to {email}.", "/")
def _(d, r):
    i = r.randrange(len(d["contacts"]))
    c = d["contacts"][i]
    return {"contact_id": i + 1, "name": c["name"], "email": f"{c['name'].split()[0].lower()}.{r.choice(WORDS)}@example.org"}


@_t("network.event.rsvp", "mutate", "train", 'RSVP that you are going to the event "{title}".', "/")
def _(d, r):
    mine = {x["event_id"] for x in d["rsvps"] if x["user_id"] == 1}
    e = r.choice([e for e in d["events"] if e["id"] not in mine])
    return {"event_id": e["id"], "title": e["title"]}


@_t("network.profile.headline", "mutate", "train", 'Change your profile headline to "{headline}".', "/")
def _(d, r):
    return {"headline": f"{r.choice(['Senior', 'Lead', 'Principal', 'Staff'])} {r.choice(['Data Scientist', 'Designer', 'Engineer', 'PM'])} at {r.choice(WORDS).title()} {r.choice(['Labs', 'AI', 'Health'])}"}


@_t("network.contact.phone", "retrieve", "train", "What is the phone number of your contact {name}?", "/", "phone")
def _(d, r):
    i = r.randrange(len(d["contacts"]))
    return {"contact_id": i + 1, "name": d["contacts"][i]["name"]}


@_t("network.person.company", "retrieve", "train", "Which company does {name} work at?", "/", "text")
def _(d, r):
    return _person(d, r, lambda u: True)


@_t("network.event.attendees", "retrieve", "test", 'How many people are attending the event "{title}"?', "/", "number")
def _(d, r):
    e = r.choice(d["events"])
    return {"event_id": e["id"], "title": e["title"]}
