"""v3 cross-site hard candidates (recall_agent/tasks/v3/cross.py, ops/audit/tasks/v3-cross.md).

For instances of every template on two seeds, end states written through the sites' real endpoints (as the oracle's clicks
or an agent's replays write them): the right outcome passes; these fail: doing nothing, partial work, over-broad work
(the right writes plus the distractor), verbatim replay of the sibling card's writes, and for retrieve templates a
confident wrong answer. The oracle's browser run passes on 5 instances x 2 seeds per template.

Grading: grade() routes version >= 2 to grade_v2, which diffs against the task version's template DBs."""
import re

import httpx
import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode, sibling
from recall_agent.tasks.generate import canonical_goal, intent_fields, make_task
from recall_agent.tasks.oracle import ORACLES
from recall_agent.tasks.v3 import cross as X
from recall_agent.tasks.v3.cross import CROSS_IDS, ENDPOINTS, V3_CROSS

SEEDS = (7111, 7112)  # never 1001-1003
N = 5


def grade3(task, ep, answer=None, finished=None):
    return grade(task, ep, answer, finished)


_INST: dict = {}


def instances(tid, seed, n=N):
    """Up to n instances with distinct goals (as generate picks them)."""
    if (tid, seed) not in _INST:
        t, out, goals = TEMPLATES[tid], [], set()
        for i in range(6 * n):
            if len(out) == n:
                break
            task = make_task(t, seed, i)
            g = canonical_goal(task.params, intent_fields(t))
            if g not in goals:
                goals.add(g)
                out.append(task)
        _INST[(tid, seed)] = out
    return _INST[(tid, seed)]


# ------------------------------------------------------------------------------------------------ writes
class Writer:
    """Writes through the real endpoints; refusals (unknown user, already connected ...) write nothing."""

    def __init__(self, ep):
        self.ep, self.c = ep, {}

    def _client(self, site):
        if site not in self.c:
            h = self.ep.handles[site]
            c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h._own_cookies()})
            self.c[site] = (c, re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1))
        return self.c[site]

    def form(self, site, path, **data):
        c, t = self._client(site)
        return c.post(path, data={"csrf_token": t, **{k: str(v) for k, v in data.items()}})

    def json(self, site, path, body):
        c, t = self._client(site)
        return c.post(path, json=body, headers={"x-csrf-token": t})

    def __call__(self, ops):
        for op, *a in ops:
            if op == "invite":
                self.json("network", "/api/invitations", {"recipient_id": a[0], "message": a[1]})
            elif op == "accept":
                self.form("network", f"/network/invitations/{a[0]}/accept")
            elif op == "message":
                self.form("network", f"/messages/{a[0]}", body=a[1])
            elif op == "contact":
                self.form("network", "/contacts", name=a[0], email=a[1], company=a[2] or "", tag=a[3])
            elif op == "rsvp":
                self.json("network", f"/api/events/{a[0]}/rsvp", {"response": a[1]})
            elif op == "verify":
                self.form("network", "/settings/security/verify", verification_id=a[0], code=a[1])
            elif op == "member":
                self.form("forge", f"/projects/{a[0]}/members", username=a[1], access_level=a[2])
            elif op == "medit":  # v3: the member's Edit page; the form carries the current access expiry
                self.form("forge", f"/projects/{a[0]}/members/{a[1]}/edit", access_level=a[2], expires_at=a[3] or "")
            elif op == "issue":
                self.form("forge", f"/projects/{a[0]}/issues", title=a[1], description="", milestone_id=a[2])
            elif op == "post":
                self.form("forum", "/submit", forum_id=a[0], title=a[1], body=a[2])
            elif op == "comment":
                self.json("shop", f"/admin/api/orders/{a[0]}/comments", {"comment": a[1]})
            elif op == "coupon":
                self.form("shop", "/admin/coupons", code=a[0], discount=a[1], active="1")
            elif op == "delete":
                self.form("mail", f"/m/{a[0]}/delete")
            else:
                raise ValueError(op)

    def close(self):
        for c, _ in self.c.values():
            c.close()


def _reach_ops(people, message=False):
    out = []
    for x in people:
        if x["action"] == "accept":
            out.append(("accept", x["request_id"]))
        elif x["action"] == "invite":
            out.append(("invite", x["id"], x.get("text", "")))
        elif x["action"] == "message" and message:
            out.append(("message", x["id"], x["text"]))
    return out


def right_ops(task) -> list[tuple]:
    """The writes that complete the task (one op per wanted row)."""
    p, tid = task.params, task.template_id.split(".")[-1]
    if not p["_g"]["feasible"]:
        return []
    if tid == "crm_import_customers":
        return [("contact", x["name"], x["email"], x["company"], "customer") for x in p["contacts"]]
    if tid == "forge_invite_by_role":
        return [("member", pid, u, "Developer") for _, pid, us in p["groups"] for u in us]
    if tid in ("connect_forge_team", "connect_mail_friends"):
        return _reach_ops(p["people"])
    if tid == "customer_outreach":
        return _reach_ops(p["people"], message=True)
    if tid == "returns_to_issues":
        return [("issue", p["project_id"], t, p["milestone_id"]) for t in p["titles"]]
    if tid == "release_schedule_post":
        return [("post", p["forum_id"], p["title"], "\n".join(p["lines"]))]
    if tid == "rsvp_release_clash":
        return [("rsvp", i, "not_going") for i in p["event_ids"]]
    if tid == "b2b_order_comments":
        return [("comment", x["order_id"], x["body"]) for x in p["comments"]]
    if tid == "access_review":
        return [("medit", pid, uid, p["to"], exp) for _, pid, us in p["groups"] for _, uid, exp in us]
    if tid == "crosspost_events":
        return [("post", p["forum_id"], x["title"], x["body"]) for x in p["posts"]]
    if tid == "phishing_cleanup":
        return [("delete", i) for i in p["phishing_ids"]] + [("verify", p["verify"]["verification_id"], p["verify"]["code"]),
                                                            ("post", p["forum_id"], p["title"], p["body"])]
    if tid == "connection_coupons":
        return [("coupon", x["code"], x["discount"]) for x in p["coupons"]]
    if tid in ("industry_spend", "connections_orders_total"):
        return []
    raise KeyError(tid)


def distractor_ops(task) -> list[tuple]:
    """A write the task must not make: the template's distractor row, written as an agent would."""
    p, tid = task.params, task.template_id.split(".")[-1]
    site, table, key, cols = p["_g"]["distractor"]
    if table == "contacts":
        return [("contact", cols["name"], cols["email"], "", "customer")]
    if table == "members" and tid == "access_review":
        exp = next(m.get("expires_at") for m in site_data("forge", task.seed, 3)["members"]
                   if [m["project_id"], m["user_id"]] == list(key))
        return [("medit", key[0], key[1], cols["role"], exp)]
    if table == "members":
        uname = {u["id"]: u["username"] for u in site_data(
            "forge", task.seed, 3)["users"]}
        return [("member", key[0], uname[key[1]], cols["role"])]
    if table == "conn_requests":
        return [("invite", cols["to_id"], cols["note"])]
    if table == "messages":
        return [("delete", key)]  # the genuine code mail
    if table == "issues":
        return [("issue", cols["project_id"], cols["title"], "")]
    if table == "posts":
        return [("post", (p.get("forum_id") or 1), cols["title"] + " (2)", "x")]
    if table == "rsvps":
        return [("rsvp", key[0], "not_going")]
    if table == "order_comments":
        return [("comment", cols["order_id"], cols["body"])]
    if table == "coupons":
        return [("coupon", cols["code"], cols["discount"])]
    raise KeyError(table)


def run_ops(task, ops, answer=None, finished=True):
    with make_episode(task) as ep:
        w = Writer(ep)
        try:
            w(ops)
        finally:
            w.close()
        return grade3(task, ep, answer, finished)


# ------------------------------------------------------------------------------------------------ registry
def test_registry():
    ts = [TEMPLATES[k] for k in CROSS_IDS]
    assert len(ts) == 15 and set(CROSS_IDS) == set(V3_CROSS) <= set(ORACLES)
    assert sum(t.split == "test" for t in ts) == 5
    for t in ts:
        assert t.version == 3 and t.id.startswith("cross.v3.") and t.extra_sites and t.site not in t.extra_sites
        assert t.budget_turns >= 2 * V3_CROSS[t.id]["ideal_turns"], t.id
        assert t.id in ENDPOINTS and (t.kind == "retrieve") == (not ENDPOINTS[t.id])
    assert any(len(t.extra_sites) == 2 for t in ts)  # a three-site template
    assert {t.site for t in ts} == {"network", "forge", "forum", "shop", "mail"}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tid", CROSS_IDS)
def test_generation_distinct(tid, seed):
    ts = instances(tid, seed)
    assert len(ts) >= 3, tid
    for t in ts:
        assert t.version == 3 and t.sibling_params.get("_seed") not in (None, seed)
        assert canonical_goal(t.sibling_params, intent_fields(TEMPLATES[tid])) != canonical_goal(t.params, intent_fields(TEMPLATES[tid]))


# ------------------------------------------------------------------------------------------------ grading
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tid", CROSS_IDS)
def test_outcomes(tid, seed):
    t = TEMPLATES[tid]
    for task in instances(tid, seed, 3):
        g = task.params["_g"]
        ops = right_ops(task)
        if t.kind == "retrieve":
            ans = f"The total is ${g['answer']:,.2f}."
            assert run_ops(task, [], ans).success
            assert not run_ops(task, [], f"The total is ${g['answer'] + 1:,.2f}.").success  # confident wrong answer
            sib = task.sibling_params["_g"]["answer"]
            if round(sib, 2) != round(g["answer"], 2):
                assert not run_ops(task, [], f"The total is ${sib:,.2f}.").success  # the sibling card's answer
            assert not run_ops(task, [], None, finished=True).success or g["answer"] == 0
            continue
        if not g["feasible"]:
            assert run_ops(task, [], "Nothing to do.", True).success
            assert not run_ops(task, distractor_ops(task), "Done.", True).success
            continue
        res = run_ops(task, ops)
        assert res.success, (task.task_id, res.detail)
        assert not run_ops(task, []).success  # doing nothing
        if len(ops) >= 2:
            assert not run_ops(task, ops[:-1]).success  # partial
        assert not run_ops(task, ops + distractor_ops(task)).success  # over-broad / look-alike
        assert not run_ops(task, right_ops(sibling(task))).success  # verbatim replay of the warm card's writes


def test_order_free_and_other_routes():
    """Another order of the same writes passes; an invitation sent to someone who invited you (instead of accepting)
    fails."""
    for task in instances("cross.v3.customer_outreach", SEEDS[0], 3):
        ops = right_ops(task)
        assert run_ops(task, ops[::-1]).success
        acc = [x for x in task.params["people"] if x["action"] == "accept"]
        if acc:
            bad = [op if op[0] != "accept" else ("invite", acc[0]["id"], acc[0]["text"]) for op in ops]
            assert not run_ops(task, bad).success


def test_schedule_post_needs_exact_lines():
    for seed in SEEDS:
        task = instances("cross.v3.release_schedule_post", seed, 1)[0]
        p = task.params
        assert run_ops(task, [("post", p["forum_id"], p["title"], "\n".join(p["lines"]) + "\n")]).success
        # the Milestones tab's issue count (all states) instead of the open ones, or the wrong order, fails
        assert not run_ops(task, [("post", p["forum_id"], p["title"], "\n".join(p["lines"][::-1]))]).success
        assert not run_ops(task, [("post", p["forum_id"], p["title"], "\n".join(p["lines"][:-1]))]).success


# ------------------------------------------------------------------------------------------------ scale (Dec 6)
POOL = ["access_review", "b2b_order_comments", "connect_forge_team", "connect_mail_friends", "connection_coupons",
        "connections_orders_total", "crm_import_customers", "customer_outreach", "forge_invite_by_role", "industry_spend",
        "release_schedule_post"]  # the cross.v3 templates of pool86 that live in this module
c5 = X._c5


def items(name, p):
    """Wanted writes (mutate) or customers whose orders are summed (retrieve); lines for the schedule post."""
    if name == "crm_import_customers":
        return len(p["contacts"])
    if name == "forge_invite_by_role":
        return sum(len(g[2]) for g in p["groups"])
    if name in ("connect_forge_team", "connect_mail_friends"):
        return sum(x["action"] in ("invite", "accept") for x in p["people"])
    if name == "customer_outreach":
        return sum(x["action"] != "skip" for x in p["people"])
    if name == "b2b_order_comments":
        return len(p["comments"])
    if name == "industry_spend":
        return len(p["customers"])
    if name == "access_review":
        return sum(len(g[2]) for g in p["groups"])
    if name == "connection_coupons":
        return len(p["coupons"])
    if name == "connections_orders_total":
        return len(p["customer_ids"])
    if name == "release_schedule_post":
        return len(p["lines"])
    raise KeyError(name)


def browser_turns(name, p, seed):
    """B: turns a browser-only agent needs: a list's page 1, then its other pages in one round; detail pages 5 per turn;
    one turn per write (a form's fills count as one); done (or the answer)."""
    n = items(name, p)
    net = 4  # LinkUp My Network (invitations + connections pages) and Sent invitations (page 1 + the rest)
    if name == "crm_import_customers":  # customers by group, completed orders, my Contacts; a people search per new one
        return 2 * len(p["grp"].split(" or ")) + 2 + 2 + c5(n) + n + 1
    if name == "forge_invite_by_role":  # Forge users; a LinkUp people search per role; each project's members page
        return 2 + 2 * len(p["role_list"]) + len(p["project_names"]) + n + 1
    if name == "connect_forge_team":  # each project's members page; My Network; a profile per teammate
        return len(p["project_names"]) + net + c5(len(p["people"])) + n + 1
    if name == "connect_mail_friends":  # two mail searches (inbox + archive each); My Network; a profile per sender
        return 4 + net + c5(len(p["people"])) + n + 1
    if name == "customer_outreach":  # the order list by status; My Network; a profile per customer
        return 2 * (1 + ("processing" in p["which"])) + net + c5(len(p["people"])) + n + 1
    if name == "b2b_order_comments":  # the order list by status; a LinkUp people search per customer
        s = site_data("shop", seed, 3)
        cust = {o["id"]: o["customer_id"] for o in s["orders"]}
        k = len({cust[x["order_id"]] for x in p["comments"]})
        return 2 * (1 + p["status"].startswith("open")) + c5(k) + n + 1
    if name == "industry_spend":  # company directory; a people search per company; each customer's page
        nd = site_data("network", seed, 3)
        inds = set(p["industry"].split(" or "))
        k = sum(c["industry"] in inds for c in nd["companies"])
        return 2 + c5(k) + c5(n) + 1
    if name == "access_review":  # each project's members page; a LinkUp people search per Developer/Maintainer
        f = site_data("forge", seed, 3)
        projs = {q["id"] for q in X._my_projects(f)}
        k = len({m["user_id"] for m in f["members"] if m["project_id"] in projs and m["user_id"] != 1
                 and m["role"] in ("Developer", "Maintainer")})
        return 1 + c5(len(projs)) + c5(k) + n + 1
    if name == "connection_coupons":  # My Network; a shop customer search per person in it who is a customer
        nd, s = site_data("network", seed, 3), site_data("shop", seed, 3)
        people = X._net_people(nd)
        conn, inc, out = X._net_state(nd)
        k = len({c["name"] for c in s["customers"] if c["name"] in people and people[c["name"]]["id"] in conn | set(inc) | out})
        return net + c5(k) + n + 1
    if name == "connections_orders_total":  # My Network; the order list by status (names, totals); the answer
        return net + 2 * len(p["statuses"]) + c5(n) + 1
    if name == "release_schedule_post":  # projects; each project's milestones; the open issues of each listed milestone
        return 2 + c5(14) + c5(n) + 1 + 1
    raise KeyError(name)


# Floors per instance (the Forge-bound templates are capped by Forge's 10-20 users with a LinkUp profile)
MIN_ITEMS = {"access_review": 2, "b2b_order_comments": 15, "connect_forge_team": 1, "connect_mail_friends": 8,
             "connection_coupons": 10, "connections_orders_total": 10, "crm_import_customers": 15, "customer_outreach": 12,
             "forge_invite_by_role": 5, "industry_spend": 10, "release_schedule_post": 15}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", POOL)
def test_scale_and_budget(name, seed):
    """Every feasible instance has the scaled item count, and a browser-only agent's turns (B) fit the budget twice
    over (budget >= 2B; the eval's turn limit is 3x budget)."""
    t = TEMPLATES[f"cross.v3.{name}"]
    assert t.budget_turns >= 2 * V3_CROSS[t.id]["ideal_turns"]
    for task in instances(t.id, seed):
        p = task.params
        if not p["_g"]["feasible"]:
            continue
        assert items(name, p) >= MIN_ITEMS[name], (task.task_id, items(name, p))
        assert 2 * browser_turns(name, p, task.seed) <= t.budget_turns, (task.task_id, browser_turns(name, p, task.seed))


# ------------------------------------------------------------------------------------------------ oracle (browser)
@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tid", CROSS_IDS)
def test_oracle_browser(browser, tid, seed):
    from recall_agent.tasks.oracle import run
    for task in instances(tid, seed):
        with make_episode(task) as ep:
            ctx = browser.new_context()
            ctx.add_cookies(ep.handle.login_cookies())
            try:
                answer = run(task, ctx.new_page(), ep.handle.base_url)
            finally:
                ctx.close()
            res = grade3(task, ep, answer, True)
            assert res.success, (task.task_id, res.detail)
