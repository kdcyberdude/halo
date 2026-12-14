"""Deterministic graders: mutate tasks check DB state; retrieve tasks compare the answer to the DB truth."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .templates import TEMPLATES, Task


@dataclass
class GradeResult:
    success: bool
    detail: str
    components: dict[str, bool] | None = None


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().strip(" .\"'“”").casefold()


def _same(a, b) -> bool:
    return a is not None and norm(a) == norm(b)


def _numbers(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))]


def answer_matches(answer, expected, answer_type: str) -> bool:
    if answer is None or not str(answer).strip():
        return False
    if answer_type == "number":
        return any(abs(x - float(expected)) < 0.005 for x in _numbers(answer))
    if answer_type == "phone":
        return re.sub(r"\D", "", str(expected)).endswith(re.sub(r"\D", "", str(answer))[-10:]) and \
            len(re.sub(r"\D", "", str(answer))) >= 10
    a, e = norm(answer), norm(expected)
    return a == e or re.search(rf"(?<![\w.-]){re.escape(e)}(?![\w-])", a) is not None


def _row(c, sql, args=()):
    return c.execute(sql, args).fetchone()


# Each check returns (success, detail). Mutate checks: (conn, params). Retrieve "truth": (conn, params) -> expected.
def _shop_checks():
    def cancel(c, p):
        st = _row(c, "SELECT status FROM orders WHERE id=?", (p["order_id"],))[0]
        return st == "canceled", f"order status={st}"

    def price(c, p):
        v = _row(c, "SELECT price FROM products WHERE id=?", (p["product_id"],))[0]
        return abs(v - float(p["price"])) < 0.005, f"price={v}"

    def stock(c, p):
        v = _row(c, "SELECT stock FROM products WHERE id=?", (p["product_id"],))[0]
        return v == p["qty"], f"stock={v}"

    def comment(c, p):
        rows = [r[0] for r in c.execute("SELECT body FROM order_comments WHERE order_id=?", (p["order_id"],))]
        return any(_same(b, p["comment"]) for b in rows), f"{len(rows)} comments"

    def coupon(c, p):
        r = _row(c, "SELECT discount, active FROM coupons WHERE upper(code)=?", (p["code"].upper(),))
        return bool(r and r[0] == p["discount"] and r[1] == 1), f"coupon={tuple(r) if r else None}"

    def cart(c, p):
        r = _row(c, "SELECT qty FROM cart WHERE user_id=1 AND product_id=?", (p["product_id"],))
        return bool(r and r[0] == p["qty"]), f"cart qty={r[0] if r else 0}"

    def review(c, p):
        rows = c.execute("SELECT rating, body FROM reviews WHERE user_id=1 AND product_id=?", (p["product_id"],)).fetchall()
        return any(r[0] == p["rating"] and _same(r[1], p["text"]) for r in rows), f"{len(rows)} reviews by you"

    return {
        "shop.admin.cancel_order": cancel, "shop.admin.update_price": price, "shop.admin.update_stock": stock,
        "shop.admin.order_comment": comment, "shop.admin.create_coupon": coupon, "shop.store.add_to_cart": cart, "shop.store.write_review": review,
        "shop.admin.customer_email": lambda c, p: _row(c, "SELECT email FROM customers WHERE id=?", (p["customer_id"],))[0],
        "shop.admin.order_total": lambda c, p: f"{_row(c, 'SELECT total FROM orders WHERE id=?', (p['order_id'],))[0]:.2f}",
        "shop.admin.customer_order_count": lambda c, p: _row(c, "SELECT COUNT(*) FROM orders WHERE customer_id=?",
                                                             (p["customer_id"],))[0],
    }


def _forge_checks():
    def issue(c, p):
        return _row(c, "SELECT i.*, a.username AS assignee FROM issues i LEFT JOIN users a ON a.id=i.assignee_id "
                       "WHERE project_id=? AND number=?", (p["project_id"], p["number"]))

    def create(c, p):
        rows = c.execute("SELECT title, state FROM issues WHERE project_id=?", (p["project_id"],)).fetchall()
        return any(_same(t, p["title"]) and s == "open" for t, s in rows), f"{len(rows)} issues in project"

    def close(c, p):
        st = issue(c, p)["state"]
        return st == "closed", f"state={st}"

    def assign(c, p):
        a = issue(c, p)["assignee"]
        return a == p["username"], f"assignee={a}"

    def milestone(c, p):
        rows = c.execute("SELECT title, due_date FROM milestones WHERE project_id=?", (p["project_id"],)).fetchall()
        return any(_same(t, p["title"]) and d == p["due_date"] for t, d in rows), f"{len(rows)} milestones"

    def member(c, p):
        r = _row(c, "SELECT m.role FROM members m JOIN users u ON u.id=m.user_id WHERE m.project_id=? AND u.username=?",
                 (p["project_id"], p["username"]))
        return bool(r and r[0] == p["role"]), f"role={r[0] if r else None}"

    def follow(c, p):
        r = _row(c, "SELECT 1 FROM follows WHERE follower_id=1 AND followee_id=?", (p["user_id"],))
        return bool(r), f"following={bool(r)}"

    def status(c, p):
        v = _row(c, "SELECT status_message FROM users WHERE id=1")[0]
        return _same(v, p["message"]), f"status={v!r}"

    return {
        "forge.issue.create": create, "forge.issue.close": close, "forge.issue.assign": assign,
        "forge.milestone.create": milestone, "forge.member.add": member, "forge.user.follow": follow,
        "forge.user.set_status": status,
        "forge.issue.count_open": lambda c, p: _row(c, "SELECT COUNT(*) FROM issues WHERE project_id=? AND state='open'",
                                                    (p["project_id"],))[0],
        "forge.issue.assignee": lambda c, p: issue(c, p)["assignee"],
        "forge.milestone.due": lambda c, p: _row(c, "SELECT due_date FROM milestones WHERE project_id=? AND title=?",
                                                 (p["project_id"], p["title"]))[0],
    }


def _forum_checks():
    def create(c, p):
        rows = c.execute("SELECT title, body FROM posts WHERE forum_id=? AND author_id=1", (p["forum_id"],)).fetchall()
        return any(_same(t, p["title"]) and _same(b, p["body"]) for t, b in rows), f"{len(rows)} of your posts in forum"

    def upvote(c, p):
        r = _row(c, "SELECT value FROM votes WHERE user_id=1 AND post_id=?", (p["post_id"],))
        return bool(r and r[0] == 1), f"vote={r[0] if r else None}"

    def comment(c, p, parent=None):
        rows = c.execute("SELECT body, parent_id FROM comments WHERE post_id=? AND author_id=1", (p["post_id"],)).fetchall()
        return any(_same(b, p["text"]) and pid == parent for b, pid in rows), f"{len(rows)} of your comments on post"

    def subscribe(c, p):
        r = _row(c, "SELECT 1 FROM subscriptions WHERE user_id=1 AND forum_id=?", (p["forum_id"],))
        return bool(r), f"subscribed={bool(r)}"

    def bio(c, p):
        v = _row(c, "SELECT bio FROM users WHERE id=1")[0]
        return _same(v, p["bio"]), f"bio={v!r}"

    def edit(c, p):
        v = _row(c, "SELECT body FROM posts WHERE id=?", (p["post_id"],))[0]
        return _same(v, p["body"]), f"body={v!r}"

    return {
        "forum.post.create": create, "forum.post.upvote": upvote, "forum.post.comment": comment,
        "forum.comment.reply": lambda c, p: comment(c, p, p["comment_id"]), "forum.forum.subscribe": subscribe,
        "forum.user.bio": bio, "forum.post.edit": edit,
        "forum.post.score": lambda c, p: _row(c, "SELECT score FROM posts WHERE id=?", (p["post_id"],))[0],
        "forum.forum.top_post": lambda c, p: _row(c, "SELECT title FROM posts WHERE forum_id=? ORDER BY score DESC LIMIT 1",
                                                  (p["forum_id"],))[0],
        "forum.user.post_count": lambda c, p: _row(c, "SELECT COUNT(*) FROM posts p JOIN users u ON u.id=p.author_id "
                                                      "WHERE u.username=?", (p["username"],))[0],
    }


def _network_checks():
    def send(c, p):
        r = _row(c, "SELECT note FROM conn_requests WHERE from_id=1 AND to_id=? AND status='pending'", (p["person_id"],))
        return bool(r and _same(r[0], p["note"])), f"request={r[0] if r else None!r}"

    def accept(c, p):
        r = _row(c, "SELECT 1 FROM connections WHERE (a=1 AND b=?) OR (a=? AND b=1)", (p["person_id"], p["person_id"]))
        return bool(r), f"connected={bool(r)}"

    def message(c, p):
        rows = [r[0] for r in c.execute("SELECT body FROM messages WHERE from_id=1 AND to_id=?", (p["person_id"],))]
        return any(_same(b, p["text"]) for b in rows), f"{len(rows)} messages sent"

    def create(c, p):
        r = _row(c, "SELECT email, company FROM contacts WHERE owner_id=1 AND name=?", (p["name"],))
        return bool(r and _same(r[0], p["email"]) and _same(r[1], p["company"])), f"contact={tuple(r) if r else None}"

    def email(c, p):
        v = _row(c, "SELECT email FROM contacts WHERE id=?", (p["contact_id"],))[0]
        return _same(v, p["email"]), f"email={v!r}"

    def rsvp(c, p):
        r = _row(c, "SELECT status FROM rsvps WHERE event_id=? AND user_id=1", (p["event_id"],))
        return bool(r and r[0] == "going"), f"rsvp={r[0] if r else None}"

    def headline(c, p):
        v = _row(c, "SELECT headline FROM users WHERE id=1")[0]
        return _same(v, p["headline"]), f"headline={v!r}"

    return {
        "network.connect.send": send, "network.connect.accept": accept, "network.message.send": message,
        "network.contact.create": create, "network.contact.update_email": email, "network.event.rsvp": rsvp,
        "network.profile.headline": headline,
        "network.contact.phone": lambda c, p: _row(c, "SELECT phone FROM contacts WHERE id=?", (p["contact_id"],))[0],
        "network.person.company": lambda c, p: _row(c, "SELECT company FROM users WHERE id=?", (p["person_id"],))[0],
        "network.event.attendees": lambda c, p: _row(c, "SELECT COUNT(*) FROM rsvps WHERE event_id=? AND status='going'",
                                                     (p["event_id"],))[0],
    }


CHECKS = {**_shop_checks(), **_forge_checks(), **_forum_checks(), **_network_checks()}
CHECKS_V1: dict = {}  # filled by v1.py: (conn, params, seeded rows) -> (success, detail) | expected answer


def _db_path(task: Task, site_handles) -> str:
    h = getattr(site_handles, "handles", site_handles)  # Episode, {site: SiteHandle}, or a SiteHandle
    if isinstance(h, dict):
        h = h[task.site]
    return h.db_path


def grade(task: Task, site_handles, agent_answer: str | None = None, finished: bool | None = None) -> GradeResult:
    """finished: the episode ended with done (v2 infeasible instances need it; None: read as "an answer was given")."""
    t = TEMPLATES[task.template_id]
    if t.version >= 2:  # v2 and v3: DB state diff of every site in the episode against its seeded template (tasks/v2.py)
        from .v2 import grade_v2
        return grade_v2(task, site_handles, agent_answer, finished)
    c = sqlite3.connect(_db_path(task, site_handles))
    c.row_factory = sqlite3.Row
    try:
        if t.id in CHECKS_V1:
            from ..sites.server import site_data
            check = lambda c, p: CHECKS_V1[t.id](c, p, site_data(t.site, task.seed, t.version))  # noqa: E731
        else:
            check = CHECKS[t.id]
        if t.kind == "retrieve":
            expected = check(c, task.params)
            ok = answer_matches(agent_answer, expected, t.answer_type)
            return GradeResult(ok, f"expected={expected!r} answer={agent_answer!r}")
        ok, detail = check(c, task.params)
        return GradeResult(bool(ok), detail)
    finally:
        c.close()
