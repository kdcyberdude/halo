"""RecallBench v2 chore tier without a browser: registry and provenance, budgets (par = ideal warm turns + 1),
instance variety, target counts, and the grader on each chore template: a no-op scores 0, a complete set of writes
passes, a partial one fails, and each template's characteristic near-miss (wrong per-item value, wrong target,
look-alike answer) fails."""
import sqlite3
from collections import Counter

import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, generate, grade, make_episode
from recall_agent.tasks.generate import canonical_goal, generate_with_shortfalls
from recall_agent.tasks.v2 import CHORE_TEMPLATES, ENDPOINTS, V2
from test_tasks_v2 import apply, first, touch_distractor

SEEDS = (1, 2, 3, 7, 11)
MUTATE = [k for k in CHORE_TEMPLATES if TEMPLATES[k].kind == "mutate"]
TRAIN = {"network.chore.role_outreach", "shop.chore.cancel_low_stock", "shop.wca10160.total_completed",
         "forge.chore.staff_by_workload", "forum.wca30190.upvote_above_avg", "forum.wca30120.top_in_both"}
TEST = {"network.chore.cofounders", "mail.chore.otp_batch", "shop.chore.process_returns", "forge.chore.assign_to_author"}


def solve(ep, task, skip=()):
    """Write the wanted end state straight into the episode DBs (what a perfect agent leaves behind), except the
    spec entries whose index is in `skip`. Returns the number of entries."""
    g = task.params["_g"]
    entries = [("want", x) for x in g["want"]] + [("add", x) for x in g["adds"]]
    for n, (kind, x) in enumerate(entries):
        if n in skip:
            continue
        if kind == "want":
            site, table, key, cols = x
            apply(ep.handles[site or task.site].db_path, table, key, cols)
        else:
            site, table, match = x
            cols = {k: (v["$any"][0] if isinstance(v, dict) else v) for k, v in match.items()}
            apply(ep.handles[site or task.site].db_path, table, 900000 + n, cols)
    return len(entries)


def set_cols(ep, task, table, where, cols, site=None):
    c = sqlite3.connect(ep.handles[site or task.site].db_path)
    c.execute(f"UPDATE {table} SET {', '.join(f'{k}=?' for k in cols)} WHERE {' AND '.join(f'{k}=?' for k in where)}",
              [*cols.values(), *where.values()])
    c.commit()
    c.close()


def test_chore_registry_split_sources_and_budgets():
    ts = [TEMPLATES[k] for k in CHORE_TEMPLATES]
    assert {t.id for t in ts if t.split == "train"} == TRAIN and {t.id for t in ts if t.split == "test"} == TEST
    assert all(t.version == 2 and V2[t.id]["tier"] == "chore" for t in ts)
    real = sorted(t.source.split(" (")[0] for t in ts if not t.source.startswith("WebChoreArena-style"))
    assert real == ["WebChoreArena reddit task 30120", "WebChoreArena reddit task 30190", "WebChoreArena shopping_admin task 10160"]
    assert sum("(own wording)" in t.source for t in ts) == 7 and len({t.source for t in ts}) == 10
    assert Counter(t.site for t in ts) == {"shop": 3, "forge": 2, "forum": 2, "network": 2, "mail": 1}
    assert [t.id for t in ts if t.extra_sites] == ["mail.chore.otp_batch"]
    assert sorted(t.id for t in ts if t.kind == "retrieve") == ["forum.wca30120.top_in_both", "shop.wca10160.total_completed"]
    for t in ts:  # eval's par is the ideal warm plan plus one turn, within the budget
        assert V2[t.id]["ideal_turns"] + 1 <= t.budget_turns and V2[t.id]["plan"].startswith("lookup"), t.id
    # two different mutating endpoints in one task
    assert {k for k in CHORE_TEMPLATES if len(ENDPOINTS[k]) == 2} == {
        "shop.chore.cancel_low_stock", "shop.chore.process_returns", "mail.chore.otp_batch"}
    # chore train templates add no endpoint to the train set, so the older test templates stay as new as they were
    old_train = set().union(*(ENDPOINTS[k] for k in V2 if k not in CHORE_TEMPLATES and TEMPLATES[k].split == "train"))
    assert set().union(*(ENDPOINTS[k] for k in TRAIN)) <= old_train
    train_eps = set().union(*(ENDPOINTS[k] for k in V2 if TEMPLATES[k].split == "train"))
    assert {k for k in TEST if ENDPOINTS[k] - train_eps} == TEST - {"network.chore.cofounders"}  # that one: a new page section


def test_chore_generated_with_the_other_v2_templates():
    for split, n in (("train", 27), ("test", 13), ("all", 40)):
        tasks = generate(split, 5, 2, version=2)
        assert len({t.template_id for t in tasks}) == n and len(tasks) == 2 * n
        assert {t.template_id for t in tasks} >= {k for k in CHORE_TEMPLATES if split in (TEMPLATES[k].split, "all")}
    assert not [t for t in generate("all", 5) if t.template_id in CHORE_TEMPLATES]  # the default set stays v0 + v1


def test_chore_instances_vary_and_sizes():
    sizes, infeasible = {k: [] for k in CHORE_TEMPLATES}, Counter()
    for seed in SEEDS:
        by = {}
        tasks, short = generate_with_shortfalls("all", seed, 6, version=2)
        for t in tasks:
            if t.template_id in sizes:
                by.setdefault(t.template_id, []).append(t)
        for k, ts in by.items():  # six distinct instances per seed, or the shortfall is reported
            assert len({canonical_goal(t.params) for t in ts}) == len({t.intent for t in ts}) == len(ts) == 6 - short.get(k, 0), (k, seed)
            assert short.get(k, 0) <= 1, (k, seed)
            for t in ts:
                g = t.params["_g"]
                infeasible[k] += not g["feasible"]
                if g["feasible"]:
                    sizes[k].append(len(g["want"]) + len(g["adds"]) if t.kind == "mutate" else
                                    len(g["answer"]) if isinstance(g["answer"], list) else 1)
    assert set(infeasible) - {k for k in CHORE_TEMPLATES if infeasible[k] == 0} == {k for k in CHORE_TEMPLATES if V2[k]["infeasible"]}
    assert {k for k in CHORE_TEMPLATES if V2[k]["infeasible"]} == {
        "network.chore.cofounders", "shop.chore.process_returns", "forge.chore.assign_to_author", "forum.wca30190.upvote_above_avg"}
    bounds = {"network.chore.role_outreach": (6, 14), "network.chore.cofounders": (6, 18), "mail.chore.otp_batch": (6, 10),  # tier 2 (eval default): 3-5 verified + deleted
              "shop.chore.cancel_low_stock": (8, 24), "shop.chore.process_returns": (7, 10),
              "forge.chore.staff_by_workload": (6, 11), "forge.chore.assign_to_author": (4, 11),  # tier 3 (default): 4-11
              "forum.wca30190.upvote_above_avg": (4, 15), "forum.wca30120.top_in_both": (1, 6),
              "shop.wca10160.total_completed": (1, 1)}
    for k, (lo, hi) in bounds.items():
        assert sizes[k] and lo <= min(sizes[k]) and max(sizes[k]) <= hi, (k, min(sizes[k]), max(sizes[k]))


def test_chore_data_only_adds():
    """The chore data is new tables plus new LinkUp people that the older templates' samplers cannot pick up:
    their headline roles are new, and no role+city pair has more than two of them."""
    for seed in (1, 4):
        net, shop = site_data("network", seed, 2), site_data("shop", seed, 2)
        old = {"Product Manager", "Data Scientist", "Software Engineer", "Recruiter", "Designer", "Sales Lead", "Founder",
               "Marketing Manager", "Account Executive", "Engineering Manager"}
        new = [u for u in net["users"] if u["headline"].split(" at ")[0] not in old]
        assert 120 <= len(new) <= 220 and min(u["id"] for u in new) == 331
        assert max(Counter((u["headline"].split(" at ")[0], u["city"]) for u in new).values()) <= 2
        assert max(Counter(u["company"] for u in new).values()) <= 5
        users = {u["id"]: u for u in net["users"]}
        cos = {c["id"]: c["name"] for c in net["companies"]}
        for x in net["company_leaders"]:  # leaders work at the company that lists them
            assert users[x["user_id"]]["company"] == cos[x["company_id"]]
            assert x["title"].startswith("Co-founder") == (users[x["user_id"]]["headline"].split(" at ")[0] in ("Founder", "CEO", "CTO", "CPO"))
        assert "company_leaders" not in site_data("network", seed, 1) and "returns" not in site_data("shop", seed, 1)
        orders = {o["id"]: o for o in shop["orders"]}
        assert 45 <= len(shop["returns"]) <= 80
        for x in shop["returns"]:
            assert orders[x["order_id"]]["created"] < x["requested"] <= "2026-12-03"
            assert any(i["order_id"] == x["order_id"] and i["product_id"] == x["product_id"] for i in shop["order_items"])


@pytest.mark.parametrize("tid", MUTATE)
def test_chore_complete_passes_partial_and_noop_fail(tid):
    for seed in SEEDS:
        task = first(tid, seed, True)
        # an entry that is not already in the wanted state at the start (a target post may already be upvoted)
        todo = next(n for n, w in enumerate(task.params["_g"]["want"] or [None])
                    if w is None or w[1] != "votes" or w[2][1] in task.params["needs"])
        with make_episode(task) as ep:  # do nothing: fails, with no credit beyond targets that needed no change
            res = grade(task, ep.handles, None)
            assert not res.success and ("partial=0.00" in res.detail or tid == "forum.wca30190.upvote_above_avg"), res.detail
        with make_episode(task) as ep:  # everything but one entry
            n = solve(ep, task, skip={todo})
            res = grade(task, ep.handles, None)
            assert not res.success and f"done={n - 1}/{n}" in res.detail and "collateral=[]" in res.detail, res.detail
        with make_episode(task) as ep:  # only that one entry
            solve(ep, task, skip=set(range(100)) - {todo})
            assert not grade(task, ep.handles, None).success
        with make_episode(task) as ep:
            solve(ep, task)
            res = grade(task, ep.handles, None)
            assert res.success, f"{task.intent} -> {res.detail}"
            touch_distractor(ep, task)
            res = grade(task, ep.handles, None)
            assert not res.success and "collateral=[]" not in res.detail, res.detail


def test_chore_notes_must_name_the_right_person_and_company():
    for tid in ("network.chore.role_outreach", "network.chore.cofounders"):
        task = first(tid, 2, True)
        people = task.params["people"]
        assert len({x["company"] for x in people}) >= 2 and all(x["name"].split()[0] in x["note"] and x["company"] in x["note"] for x in people)
        with make_episode(task) as ep:
            solve(ep, task)
            a, b = people[0], next(x for x in people if x["company"] != people[0]["company"])
            set_cols(ep, task, "conn_requests", {"from_id": 1, "to_id": a["id"]}, {"note": a["note"].replace(a["company"], b["company"])})
            assert not grade(task, ep.handles, None).success  # the other company's name in the note
        with make_episode(task) as ep:
            solve(ep, task)
            set_cols(ep, task, "conn_requests", {"from_id": 1, "to_id": a["id"]}, {"note": ""})
            assert not grade(task, ep.handles, None).success  # no note
    # co-founders only: an invitation to a listed non-founder executive is collateral
    task = first("network.chore.cofounders", 2, True)
    net = site_data("network", 2, 2)
    execs = [x["user_id"] for x in net["company_leaders"] if x["company_id"] in task.params["company_ids"]
             and not x["title"].startswith("Co-founder")]
    assert execs
    with make_episode(task) as ep:
        solve(ep, task)
        apply(ep.handle.db_path, "conn_requests", 999998, {"from_id": 1, "to_id": execs[0], "note": "", "status": "pending", "created": "2026-12-04"})
        assert not grade(task, ep.handles, None).success


def test_chore_otp_needs_the_right_codes_and_emails():
    task = first("mail.chore.otp_batch", 3, True)
    items = task.params["items"]
    assert 3 <= len(items) <= 4 and len({x["code"] for x in items}) == len(items)
    mail = {m["id"]: m for m in site_data("mail", 3, 2)["messages"]}
    ver = {v["id"]: v for v in site_data("network", 3, 2)["verifications"]}
    for x in items:  # each request has its own code, in its own (newest) email
        assert x["code"] in mail[x["message_id"]]["subject"] and ver[x["verification_id"]]["code"] == x["code"]
        assert x["purpose"] in mail[x["message_id"]]["body"] and mail[x["message_id"]]["received"] == ver[x["verification_id"]]["requested"]
    with make_episode(task) as ep:
        assert set(ep.handles) == {"mail", "network"}
        for x in items:  # verified on LinkUp but the emails were left in the inbox
            apply(ep.handles["network"].db_path, "verifications", x["verification_id"], {"status": "verified"})
        res = grade(task, ep.handles, None)
        assert not res.success and f"done={len(items)}/{2 * len(items)}" in res.detail
        solve(ep, task)
        assert grade(task, ep.handles, None).success
        other = next(v for v in ver if v not in {x["verification_id"] for x in items})
        apply(ep.handles["network"].db_path, "verifications", other, {"status": "verified"})  # a request that was not asked for
        assert not grade(task, ep.handles, None).success


def test_chore_shop_rules():
    task = first("shop.chore.cancel_low_stock", 1, True)
    shop = site_data("shop", 1, 2)
    stock = {p["name"]: p["stock"] for p in shop["products"]}
    status = {o["id"]: o["status"] for o in shop["orders"]}
    for x in task.params["orders"]:
        assert status[x["order_id"]] == task.params["status"] and all(stock[n] < task.params["k"] for n in x["products"])
    with make_episode(task) as ep:  # canceled, but the comment names a product that is not the low-stock one
        solve(ep, task)
        oid = task.params["orders"][0]["order_id"]
        set_cols(ep, task, "order_comments", {"order_id": oid}, {"body": "Canceled: Some Other Product is low on stock"})
        assert not grade(task, ep.handles, None).success
    task = first("shop.chore.process_returns", 1, True)
    kinds = Counter(x["approve"] for x in task.params["items"])
    assert kinds[True] >= 1 and kinds[False] >= 1
    with make_episode(task) as ep:  # approving everything, the shortcut, fails
        for x in task.params["items"]:
            apply(ep.handle.db_path, "returns", x["return_id"], {"status": "approved"})
        res = grade(task, ep.handles, None)
        assert not res.success and f"done={kinds[True]}/" in res.detail
    with make_episode(task) as ep:  # rejected without the note
        solve(ep, task)
        rid = next(x["return_id"] for x in task.params["items"] if not x["approve"])
        set_cols(ep, task, "returns", {"id": rid}, {"note": ""})
        assert not grade(task, ep.handles, None).success


def test_chore_forge_rules():
    task = first("forge.chore.staff_by_workload", 1, True)
    people = task.params["people"]
    assert {x["role"] for x in people} == {task.params["hi"], task.params["lo"]}
    assert all((x["open"] >= task.params["k"]) == (x["role"] == task.params["hi"]) for x in people)
    with make_episode(task) as ep:  # everyone added, all with the same role
        for x in people:
            apply(ep.handle.db_path, "members", [task.params["dst_id"], x["user_id"]], {"role": task.params["lo"]})
        res = grade(task, ep.handles, None)
        assert not res.success and "collateral=[]" in res.detail
    task = first("forge.chore.assign_to_author", 1, True)
    forge = site_data("forge", 1, 2)
    wants = task.params["_g"]["want"]
    authors = {i["id"]: i["author_id"] for i in forge["issues"]}
    assert all(cols == {"assignee_id": authors[key]} for _, _, key, cols in wants) and len({authors[w[2]] for w in wants}) >= 2
    with make_episode(task) as ep:  # all assigned to one person
        for _, table, key, cols in wants:
            apply(ep.handle.db_path, table, key, {"assignee_id": authors[wants[0][2]]})
        assert not grade(task, ep.handles, None).success


def test_chore_retrieve_answers(monkeypatch):
    from recall_agent.tasks import v2
    monkeypatch.setitem(v2.SHOP_TIER_OVERRIDE, "shop.wca10160.total_completed", 1)  # all-time totals: tier 1
    task = first("shop.wca10160.total_completed", 1, True)
    total = task.params["_g"]["answer"]
    shop = site_data("shop", 1, 2)
    per = [sum(o["total"] for o in shop["orders"] if o["customer_id"] == c and o["status"] == "complete") for c in task.params["customer_ids"]]
    assert abs(sum(per) - total) < 0.005 and min(per) > 0
    everything = sum(o["total"] for o in shop["orders"] if o["customer_id"] in task.params["customer_ids"])
    with make_episode(task) as ep:
        assert grade(task, ep.handles, f"{total:.2f}").success and grade(task, ep.handles, f"The total is ${total:,.2f}.").success
        for wrong in (per[0], per[1], everything, total + 0.01, total - 1):  # one customer only, all statuses, off by a cent
            assert not grade(task, ep.handles, f"{wrong:.2f}").success, wrong
        assert not grade(task, ep.handles, None).success and not grade(task, ep.handles, "I could not find them.").success
    task = first("forum.wca30120.top_in_both", 1, True)
    want = task.params["_g"]["answer"]
    users = [u["username"] for u in site_data("forum", 1, 2)["users"]]
    with make_episode(task) as ep:
        assert grade(task, ep.handles, ", ".join(want)).success and grade(task, ep.handles, " and ".join(want)).success
        if len(want) > 1:  # the intent asks for alphabetical order
            assert not grade(task, ep.handles, ", ".join(reversed(want))).success
        extra = next(u for u in users if u not in want)
        assert not grade(task, ep.handles, ", ".join(want + [extra])).success
        assert not grade(task, ep.handles, ", ".join(want[1:]) or "nobody").success
        assert not grade(task, ep.handles, ", ".join([want[0] + "1"] + want[1:])).success  # a look-alike username
