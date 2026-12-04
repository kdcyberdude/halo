"""Scripted UI runs: for each template, the clicks and form fills a human would do to complete the task.

`run(task, page)` works with both Playwright APIs: for a sync `Page` it runs and returns the answer
(str for retrieve tasks, else None); for an async `Page` it returns a coroutine to await.
"""
from __future__ import annotations

import inspect
import json
from collections import Counter

from .templates import Task

TIMEOUT_MS = 10_000


def q(text) -> str:
    return json.dumps(str(text), ensure_ascii=False)


def link(text) -> str:
    return f"a:text-is({q(text)})"


def button(text) -> str:
    return f"button:text-is({q(text)})"


SEARCH_BTN = "#search-form button"


def search(q) -> list:
    return [("fill", "#search", str(q)), ("click", SEARCH_BTN)]


# Steps: ("goto", path) | ("click", sel) navigates | ("tap", sel) no navigation | ("fill", sel, text)
# | ("select", sel, value) | ("api", sel) click that fires a fetch, waits for the success flash
# | ("ok",) expect the success flash after a form POST | ("seek", sel) click "Next" until sel exists | ("read", sel)
# | ("select_label", sel, label) | ("agg", sel, "sum"|"count"|"mode", contains="") read sel on this and every next page
# v2 ops: ("answer", text) set the answer | ("fill_read", sel, regex) fill sel with regex group 1 of the last "read"
# | ("collect", sel, exclude) answer = ", ".join of sel's texts on this and every next page, minus `exclude` values
# chore-tier ops: ("agg_add", sel, how, contains="") like "agg", added to the number already in the answer
# | ("top", sel, n) remember the first n texts of sel over this and the next pages | ("common",) answer = the values
#   that every remembered "top" list holds, sorted and joined by ", "
SUBMIT_OK = ("ok",)
_VALUES_JS = "els => els.map(e => ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.tagName) ? e.value : e.innerText)"


def _extract(text, regex: str) -> str:
    import re
    m = re.search(regex, text or "")
    if not m:
        raise OracleError(f"{regex!r} not found in {text!r}")
    return m.group(1)


def _collect(vals: list[str], exclude=()) -> str:
    out = []
    for v in (v.strip() for v in vals):
        if v and v not in exclude and v not in out:
            out.append(v)
    return ", ".join(out)


def _agg(vals: list[str], how: str, contains: str = "") -> str:
    vals = [v.strip() for v in vals if contains in v]
    if how == "count":
        return str(len(vals))
    if how == "mode":
        return Counter(vals).most_common(1)[0][0]
    total = sum(float(v.replace("$", "").replace(",", "")) for v in vals)
    return str(int(total)) if total == int(total) else f"{total:.2f}"


def _add(a: str | None, b: str) -> str:
    total = float(a or 0) + float(b)
    return str(int(total)) if total == int(total) else f"{total:.2f}"


def _common(lists: list[list[str]]) -> str:
    return ", ".join(sorted(set.intersection(*(set(x) for x in lists)))) if lists else ""


# ---------------------------------------------------------------------------------------- shop
def _shop_order(p):
    return [("goto", "/admin"), ("click", link("Sales › Orders")), *search(p["order_id"]), ("click", link(f"#{p['order_id']}"))]


def _shop_product_row(p):
    return [("goto", "/admin"), ("click", link("Catalog › Products")), *search(p["sku"])]


def _shop_customer(p):
    return [("goto", "/admin"), ("click", link("Customers › All Customers")), *search(p["name"]), ("click", link(p["name"]))]


def _store_product(p):
    return [("goto", "/"), *search(p["name"]), ("click", link(p["name"]))]


SHOP = {
    "shop.admin.cancel_order": lambda p: [*_shop_order(p), ("click", button("Cancel Order")), SUBMIT_OK],
    "shop.admin.update_price": lambda p: [*_shop_product_row(p), ("click", f"#product-{p['product_id']} {link('Edit')}"),
                                          ("fill", "input[name=price]", p["price"]), ("click", button("Save Product")), SUBMIT_OK],
    "shop.admin.update_stock": lambda p: [*_shop_product_row(p), ("fill", f"#stock-{p['product_id']}", str(p["qty"])),
                                          ("api", f"#product-{p['product_id']} {button('Update Qty')}")],
    "shop.admin.order_comment": lambda p: [*_shop_order(p), ("fill", "#comment-text", p["comment"]), ("api", "#add-comment")],
    "shop.admin.create_coupon": lambda p: [("goto", "/admin"), ("click", link("Marketing › Coupons")), ("click", "#add-coupon"),
                                           ("fill", "input[name=code]", p["code"]), ("fill", "input[name=discount]", str(p["discount"])),
                                           ("click", button("Save Rule")), SUBMIT_OK],
    "shop.store.add_to_cart": lambda p: [*_store_product(p), ("fill", "input[name=qty]", str(p["qty"])),
                                         ("click", button("Add to Cart")), SUBMIT_OK],
    "shop.store.write_review": lambda p: [*_store_product(p), ("click", link("Write a review")),
                                          ("select", "select[name=rating]", str(p["rating"])),
                                          ("fill", "textarea[name=body]", p["text"]), ("click", button("Submit Review")), SUBMIT_OK],
    "shop.admin.order_total": lambda p: [*_shop_order(p), ("read", "#grand-total")],
    "shop.admin.customer_order_count": lambda p: [*_shop_customer(p), ("read", "#order-count")],
    "shop.admin.customer_email": lambda p: [*_shop_customer(p), ("read", "#customer-email")],
}


# --------------------------------------------------------------------------------------- forge
def _project(p, tab=None):
    steps = [("goto", "/"), *search(p["project"]), ("click", link(p["project"]))]
    return steps + ([("click", f"#tab-{tab}")] if tab else [])


def _forge_issue(p):
    return [*_project(p, "issues"), ("click", link("All")), *search(p["title"]), ("click", link(p["title"]))]


FORGE = {
    "forge.issue.create": lambda p: [*_project(p, "issues"), ("click", "#new-issue"), ("fill", "input[name=title]", p["title"]),
                                     ("click", button("Create issue")), SUBMIT_OK],
    "forge.issue.close": lambda p: [*_forge_issue(p), ("click", button("Close issue")), SUBMIT_OK],
    "forge.issue.assign": lambda p: [*_forge_issue(p), ("select", "#assignee-select", p["username"]), ("api", "#assign-btn")],
    "forge.milestone.create": lambda p: [*_project(p, "milestones"), ("click", "#new-milestone"),
                                         ("fill", "input[name=title]", p["title"]), ("fill", "input[name=due_date]", p["due_date"]),
                                         ("click", button("Create milestone")), SUBMIT_OK],
    "forge.member.add": lambda p: [*_project(p, "members"), ("fill", "input[name=username]", p["username"]),
                                   ("select", "select[name=access_level]", p["role"]), ("click", button("Invite")), SUBMIT_OK],
    "forge.user.follow": lambda p: [("goto", "/"), ("click", "#nav-users"), *search(p["username"]),
                                    ("click", link(p["username"])), ("api", "#follow-btn")],
    "forge.user.set_status": lambda p: [("goto", "/"), ("click", "#nav-set-status"), ("fill", "input[name=message]", p["message"]),
                                        ("click", button("Set status")), SUBMIT_OK],
    "forge.issue.count_open": lambda p: [*_project(p, "issues"), ("read", "#open-count")],
    "forge.issue.assignee": lambda p: [*_forge_issue(p), ("read", "#assignee")],
    "forge.milestone.due": lambda p: [*_project(p, "milestones"),
                                      ("read", f"tr:has(td:text-is({q(p['title'])})) td:nth-child(2)")],
}


# --------------------------------------------------------------------------------------- forum
def _forum_post(p):
    return [("goto", "/"), *search(p["title"]), ("click", link(p["title"]))]


FORUM = {
    "forum.post.create": lambda p: [("goto", "/"), ("click", "#nav-submit"), ("select", "select[name=forum_id]", str(p["forum_id"])),
                                    ("fill", "input[name=title]", p["title"]), ("fill", "textarea[name=body]", p["body"]),
                                    ("click", button("Create submission")), SUBMIT_OK],
    "forum.post.upvote": lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")),
                                    *search(p["title"]), ("click", link(p["title"])), ("api", "#upvote")],
    "forum.post.comment": lambda p: [*_forum_post(p), ("fill", "#comment-form textarea", p["text"]),
                                     ("click", button("Post comment")), SUBMIT_OK],
    "forum.comment.reply": lambda p: [*_forum_post(p), ("click", f"#comment-{p['comment_id']} {link('Reply')}"),
                                      ("fill", "textarea[name=body]", p["text"]), ("click", button("Post reply")), SUBMIT_OK],
    "forum.forum.subscribe": lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")),
                                        ("api", "#subscribe-btn")],
    "forum.user.bio": lambda p: [("goto", "/"), ("click", "#nav-settings"), ("fill", "textarea[name=bio]", p["bio"]),
                                 ("click", button("Save profile")), SUBMIT_OK],
    "forum.post.edit": lambda p: [*_forum_post(p), ("click", "#edit-link"), ("fill", "textarea[name=body]", p["body"]),
                                  ("click", button("Save changes")), SUBMIT_OK],
    "forum.post.score": lambda p: [*_forum_post(p), ("read", "#score")],
    "forum.forum.top_post": lambda p: [("goto", "/"), ("click", "#nav-forums"), ("click", link(f"f/{p['forum']}")),
                                       ("click", link("Top")), ("read", "ol.posts > li:first-child > a")],
    "forum.user.post_count": lambda p: [*_forum_post(p), ("click", f"main p.muted {link(p['username'])}"), ("read", "#post-count")],
}


# ------------------------------------------------------------------------------------- network
def _person(p):
    return [("goto", "/"), ("click", "#nav-people"), *search(p["name"]), ("click", link(p["name"]))]


def _contact(p):
    return [("goto", "/"), ("click", "#nav-contacts"), *search(p["name"]), ("click", link(p["name"]))]


def _event(p):
    return [("goto", "/"), ("click", "#nav-events"), ("seek", link(p["title"])), ("click", link(p["title"]))]


NETWORK = {
    "network.connect.send": lambda p: [*_person(p), ("tap", "#connect-btn"), ("fill", "#note", p["note"]), ("api", "#send-invite")],
    "network.connect.accept": lambda p: [("goto", "/"), ("click", "#nav-my-network"),
                                         ("click", f"button[aria-label={q('Accept invitation from ' + p['name'])}]"), SUBMIT_OK],
    "network.message.send": lambda p: [*_person(p), ("click", "#message-link"), ("fill", "textarea[name=body]", p["text"]),
                                       ("click", button("Send")), SUBMIT_OK],
    "network.contact.create": lambda p: [("goto", "/"), ("click", "#nav-contacts"), ("click", "#new-contact"),
                                         ("fill", "input[name=name]", p["name"]), ("fill", "input[name=email]", p["email"]),
                                         ("fill", "input[name=company]", p["company"]), ("click", button("Save contact")), SUBMIT_OK],
    "network.contact.update_email": lambda p: [*_contact(p), ("fill", "#email", p["email"]), ("api", "#save-email")],
    "network.event.rsvp": lambda p: [*_event(p), ("api", "#rsvp-going")],
    "network.profile.headline": lambda p: [("goto", "/"), ("click", "#nav-profile"), ("fill", "input[name=headline]", p["headline"]),
                                           ("click", button("Save")), SUBMIT_OK],
    "network.contact.phone": lambda p: [*_contact(p), ("read", "#phone")],
    "network.person.company": lambda p: [*_person(p), ("read", "#company")],
    "network.event.attendees": lambda p: [*_event(p), ("read", "#going-count")],
}

ORACLES = {**SHOP, **FORGE, **FORUM, **NETWORK}


def steps_for(task: Task, params: dict | None = None) -> list[tuple]:
    return ORACLES[task.template_id](params if params is not None else task.params)


def _base(task: Task, base_url: str | None, page) -> str:
    if base_url:
        return base_url.rstrip("/")
    if page.url.startswith("http"):
        return "/".join(page.url.split("/")[:3])
    from ..sites.server import handles
    return handles()[task.site].base_url


def run(task: Task, page, base_url: str | None = None, params: dict | None = None):
    """Drive `page` (already holding the login cookies) through the task's UI flow.

    base_url defaults to the origin of page.url if the page is already on the site, else to the site started by
    sites.server.start_sites(); pass the Episode's handle.base_url to be explicit.
    params defaults to task.params (pass task.sibling_params, or use generate.sibling(task), for the sibling run).
    """
    steps, base = steps_for(task, params), _base(task, base_url, page)
    if inspect.iscoroutinefunction(page.goto):
        return _run_async(page, base, steps)
    return _run_sync(page, base, steps)


class OracleError(RuntimeError):
    pass


def _check_flash(cls: str, step) -> None:
    if "ok" not in (cls or "").split():
        raise OracleError(f"step {step} did not succeed (flash class={cls!r})")


def _run_sync(page, base, steps):
    answer, tops = None, []
    for st in steps:
        op, *a = st
        if op == "goto":
            page.goto(base + a[0])
        elif op == "click":
            with page.expect_navigation(timeout=TIMEOUT_MS):
                page.click(a[0], timeout=TIMEOUT_MS)
        elif op == "tap":
            page.click(a[0], timeout=TIMEOUT_MS)
        elif op == "fill":
            page.fill(a[0], a[1], timeout=TIMEOUT_MS)
        elif op == "select":
            page.select_option(a[0], a[1], timeout=TIMEOUT_MS)
        elif op == "api":
            page.click(a[0], timeout=TIMEOUT_MS)
            page.wait_for_selector("#flash.ok, #flash.err", timeout=TIMEOUT_MS)
            _check_flash(page.get_attribute("#flash", "class"), st)
        elif op == "ok":
            _check_flash(page.get_attribute("#flash", "class"), st)
        elif op == "seek":
            while page.query_selector(a[0]) is None:
                if page.query_selector("a[rel=next]") is None:
                    raise OracleError(f"{a[0]} not found on any page")
                with page.expect_navigation(timeout=TIMEOUT_MS):
                    page.click("a[rel=next]")
        elif op == "read":
            answer = page.inner_text(a[0], timeout=TIMEOUT_MS).strip()
        elif op == "select_label":
            page.select_option(a[0], label=a[1], timeout=TIMEOUT_MS)
        elif op in ("agg", "collect"):
            vals = []
            while True:
                vals += page.eval_on_selector_all(a[0], _VALUES_JS)
                if page.query_selector("a[rel=next]") is None:
                    break
                with page.expect_navigation(timeout=TIMEOUT_MS):
                    page.click("a[rel=next]")
            answer = _agg(vals, *a[1:]) if op == "agg" else _collect(vals, *a[1:])
        elif op == "answer":
            answer = a[0]
        elif op == "fill_read":
            page.fill(a[0], _extract(answer, a[1]), timeout=TIMEOUT_MS)
        elif op in ("agg_add", "top"):
            vals = []
            while True:
                vals += page.eval_on_selector_all(a[0], _VALUES_JS)
                if page.query_selector("a[rel=next]") is None or (op == "top" and len(vals) >= a[1]):
                    break
                with page.expect_navigation(timeout=TIMEOUT_MS):
                    page.click("a[rel=next]")
            if op == "top":
                tops.append([v.strip() for v in vals[: a[1]]])
            else:
                answer = _add(answer, _agg(vals, *a[1:]))
        elif op == "common":
            answer = _common(tops)
        else:
            raise ValueError(op)
    return answer


async def _run_async(page, base, steps):
    answer, tops = None, []
    for st in steps:
        op, *a = st
        if op == "goto":
            await page.goto(base + a[0])
        elif op == "click":
            async with page.expect_navigation(timeout=TIMEOUT_MS):
                await page.click(a[0], timeout=TIMEOUT_MS)
        elif op == "tap":
            await page.click(a[0], timeout=TIMEOUT_MS)
        elif op == "fill":
            await page.fill(a[0], a[1], timeout=TIMEOUT_MS)
        elif op == "select":
            await page.select_option(a[0], a[1], timeout=TIMEOUT_MS)
        elif op == "api":
            await page.click(a[0], timeout=TIMEOUT_MS)
            await page.wait_for_selector("#flash.ok, #flash.err", timeout=TIMEOUT_MS)
            _check_flash(await page.get_attribute("#flash", "class"), st)
        elif op == "ok":
            _check_flash(await page.get_attribute("#flash", "class"), st)
        elif op == "seek":
            while await page.query_selector(a[0]) is None:
                if await page.query_selector("a[rel=next]") is None:
                    raise OracleError(f"{a[0]} not found on any page")
                async with page.expect_navigation(timeout=TIMEOUT_MS):
                    await page.click("a[rel=next]")
        elif op == "read":
            answer = (await page.inner_text(a[0], timeout=TIMEOUT_MS)).strip()
        elif op == "select_label":
            await page.select_option(a[0], label=a[1], timeout=TIMEOUT_MS)
        elif op in ("agg", "collect"):
            vals = []
            while True:
                vals += await page.eval_on_selector_all(a[0], _VALUES_JS)
                if await page.query_selector("a[rel=next]") is None:
                    break
                async with page.expect_navigation(timeout=TIMEOUT_MS):
                    await page.click("a[rel=next]")
            answer = _agg(vals, *a[1:]) if op == "agg" else _collect(vals, *a[1:])
        elif op == "answer":
            answer = a[0]
        elif op == "fill_read":
            await page.fill(a[0], _extract(answer, a[1]), timeout=TIMEOUT_MS)
        elif op in ("agg_add", "top"):
            vals = []
            while True:
                vals += await page.eval_on_selector_all(a[0], _VALUES_JS)
                if await page.query_selector("a[rel=next]") is None or (op == "top" and len(vals) >= a[1]):
                    break
                async with page.expect_navigation(timeout=TIMEOUT_MS):
                    await page.click("a[rel=next]")
            if op == "top":
                tops.append([v.strip() for v in vals[: a[1]]])
            else:
                answer = _add(answer, _agg(vals, *a[1:]))
        elif op == "common":
            answer = _common(tops)
        else:
            raise ValueError(op)
    return answer
