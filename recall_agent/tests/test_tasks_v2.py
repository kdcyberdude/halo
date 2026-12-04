"""RecallBench v2 without a browser: registry, provenance, split rules, fresh generation, and the DB-diff grader
(no-op fails, infeasible instances need done and no write, a write to a distractor fails)."""
import shutil
import sqlite3
from collections import Counter
from types import SimpleNamespace

import pytest

from recall_agent.sites.server import site_data, template_db
from recall_agent.tasks import TEMPLATES, generate, grade, make_episode, sibling
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import ENDPOINTS, V2

V2_IDS = sorted(V2)
SEEDS = (1, 2, 3)
SITES = ("shop", "forge", "forum", "network", "mail")


def first(tid, seed, feasible):
    """The first instance of (template, seed) with the wanted feasibility, or None."""
    return next((t for t in (make_task(TEMPLATES[tid], seed, i) for i in range(40)) if t.params["_g"]["feasible"] == feasible), None)


def apply(db_path, table, key, cols):
    """Write one row directly (an agent touching it): cols=None deletes it, else upsert cols."""
    c = sqlite3.connect(db_path)
    pk = [r[1] for r in sorted(c.execute(f"PRAGMA table_info({table})"), key=lambda r: r[5]) if r[5]]
    key = list(key) if isinstance(key, (list, tuple)) else [key]
    where = " AND ".join(f"{k}=?" for k in pk)
    if cols is None:
        c.execute(f"DELETE FROM {table} WHERE {where}", key)
    elif c.execute(f"SELECT 1 FROM {table} WHERE {where}", key).fetchone():
        if cols:
            c.execute(f"UPDATE {table} SET {', '.join(f'{k}=?' for k in cols)} WHERE {where}", [*cols.values(), *key])
    else:
        row = {**dict(zip(pk, key)), **cols}
        c.execute(f"INSERT INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
    c.commit()
    c.close()


def seeded_dbs(task, dst):
    """The task's seeded DBs (every site of the episode), copied to dst, as grade() handles: an untouched episode
    without a site server."""
    dst.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in (task.site, *TEMPLATES[task.template_id].extra_sites):
        shutil.copy(template_db(s, task.seed, 2), dst / f"{s}.db")
        out[s] = SimpleNamespace(db_path=str(dst / f"{s}.db"))
    return out


def touch_distractor(ep, task):
    site, table, key, cols = task.params["_g"]["distractor"]
    apply(ep.handles[site or task.site].db_path, table, key, cols)


def test_v2_registry_sources_and_split():
    ts = [TEMPLATES[k] for k in V2_IDS]
    assert len(ts) == 40 and Counter(t.split for t in ts) == {"train": 27, "test": 13}  # 30 + the 10 chore-tier templates; dislike moved to train with like
    wa = [t for t in ts if t.source.startswith("WebArena-Verified intent_template_id=")]
    real = [t for t in ts if t.source.startswith("REAL ")]
    assert len(wa) == 24 and len(real) == 6
    assert [t.id for t in ts if t.extra_sites] == ["mail.chore.otp_batch", "mail.real_otp.verify"]  # cross-site: read the OTP in mail, act on network
    assert {t.site for t in ts if t.split == "test"} == set(SITES)  # every site has a test template
    assert Counter(t.kind for t in ts)["retrieve"] >= 3 and Counter(t.kind for t in ts)["mutate"] >= 24
    for t in ts:
        assert 4 <= t.budget_turns <= 12 and t.version == 2
    # variants of one source template never straddle the split
    src = {}
    for t in ts:
        key = t.source.split(" (")[0]
        assert src.setdefault(key, t.split) == t.split, key
    # test templates whose mutate endpoint no train template touches (generalisation of recall to new requests)
    train_eps = set().union(*(ENDPOINTS[k] for k in V2_IDS if TEMPLATES[k].split == "train"))
    fresh = [k for k in V2_IDS if TEMPLATES[k].split == "test" and ENDPOINTS[k] and not ENDPOINTS[k] & train_eps]
    assert len(fresh) >= 6, fresh


def test_v2_generation_fresh_versioned_and_v0_v1_untouched():
    assert len(generate("all", 3)) == 64 and not [t for t in generate("all", 3) if t.version == 2]  # default = v0 + v1
    a, b, c = generate("all", 5, 2, version=2), generate("all", 5, 2, version=2), generate("all", 6, 2, version=2)
    assert a == b and len(a) == 80 and {t.version for t in a} == {2}
    assert sum(x.intent != y.intent for x, y in zip(a, c)) >= 40
    test = generate("test", 987654, 6, version=2)  # the test split is generated fresh at eval time from any seed
    assert len(test) == 78 and {t.split for t in test} == {"test"} and len({t.template_id for t in test}) == 13
    assert len({t.intent for t in test}) >= 45
    for t in a:
        assert t.task_id.startswith(f"{t.template_id}:5:") and t.budget_turns == TEMPLATES[t.template_id].budget_turns
        sib = sibling(t)
        assert sib.params != t.params and sib.params["_g"]["feasible"]  # warm recordings come from a feasible instance


def test_v2_infeasible_rate_and_bulk_sizes():
    tasks = [t for s in (1, 2, 3, 4) for t in generate("all", s, 6, version=2)]
    rate = sum(not t.params["_g"]["feasible"] for t in tasks) / len(tasks)
    assert 0.07 <= rate <= 0.18, rate
    test = [t for t in tasks if t.split == "test"]
    assert 0.07 <= sum(not t.params["_g"]["feasible"] for t in test) / len(test) <= 0.2
    bulk = [len(t.params["_g"]["want"]) + len(t.params["_g"]["adds"]) for t in tasks
            if t.params["_g"]["feasible"] and TEMPLATES[t.template_id].kind == "mutate"]
    assert sum(n >= 5 for n in bulk) / len(bulk) >= 0.6 and max(bulk) <= 24  # chore tier: up to 12 orders x 2 writes


def test_v2_data_scale_and_reset_is_cheap():
    assert len(site_data("shop", 4, 2)["products"]) >= 290 and len(site_data("forge", 4, 2)["projects"]) == 44
    assert len(site_data("network", 4, 2)["users"]) >= 320 and len(site_data("mail", 4, 2)["messages"]) >= 150
    assert site_data("shop", 4, 1)["products"][0] == site_data("shop", 4)["products"][0]  # v2 does not mutate v1/v0 data
    assert "status" not in site_data("shop", 4, 1)["reviews"][0]
    import time
    task = first("mail.real_otp.verify", 4, True)
    t0 = time.time()
    with make_episode(task) as ep:
        assert set(ep.handles) == {"mail", "network"}
        names = {c["name"] for c in ep.handle.login_cookies()}
        assert names == {"mail_session", "network_session"}  # the agent is logged in to both sites
    assert time.time() - t0 < 3


@pytest.mark.parametrize("tid", V2_IDS)
def test_v2_noop_fails_and_distractor_fails(tid):
    for seed in SEEDS:
        task = first(tid, seed, True)
        with make_episode(task) as ep:
            assert not grade(task, ep, None).success
            assert not grade(task, ep, "This is not possible.").success  # claiming impossibility on a feasible task
            touch_distractor(ep, task)
            res = grade(task, ep, task.params["_g"]["answer"] and str(task.params["_g"]["answer"]))
            assert not res.success and "collateral=[]" not in res.detail, res.detail


@pytest.mark.parametrize("tid", sorted(k for k in V2_IDS if V2[k]["infeasible"]))
def test_v2_infeasible_needs_done_and_no_writes(tid):
    found = 0
    for seed in range(1, 12):
        task = first(tid, seed, False)
        if task is None:
            continue
        found += 1
        with make_episode(task) as ep:
            assert grade(task, ep, "This can't be done: there is no such item.").success  # any wording (owner, 2026-12-05)
            assert grade(task, ep, f"Not possible - {task.params['_g']['why']}").success
            assert grade(task, ep, "Done!").success and grade(task, ep, None, True).success
            assert not grade(task, ep, None).success  # never called done
            touch_distractor(ep, task)
            assert not grade(task, ep, "This is impossible.").success
        if found == 2:
            break
    assert found == 2


def test_v2_retrieve_answers():
    task = first("forge.wa298.members_of_my_repo", 1, True)
    want = task.params["_g"]["answer"]
    with make_episode(task) as ep:
        assert grade(task, ep, ", ".join(reversed(want))).success
        assert grade(task, ep, "The users are: " + " and ".join(want) + ".").success
        assert not grade(task, ep, ", ".join(want[:-1])).success  # one missing
        # naming yourself in an aside ("besides you, X, the owner") is not an error; a non-member is
        assert grade(task, ep, ", ".join(want) + f" (you, {task.params['me']}, are the owner)").success
    task = first("shop.wa288.count_reviews_term", 1, True)
    with make_episode(task) as ep:
        assert grade(task, ep, str(task.params["_g"]["answer"])).success
        assert not grade(task, ep, str(task.params["_g"]["answer"] + 1)).success


def test_v2_partial_bulk_fails():
    task = first("shop.wa257.cancel_orders", 2, True)
    with make_episode(task) as ep:
        for i in task.params["order_ids"][:-1]:
            apply(ep.handle.db_path, "orders", i, {"status": "canceled"})
        res = grade(task, ep, None)
        assert not res.success and "missing=" in res.detail and "partial=0." in res.detail
        apply(ep.handle.db_path, "orders", task.params["order_ids"][-1], {"status": "canceled"})
        assert grade(task, ep, None).success


def test_v2_shortcuts_fail():
    """The obvious shortcuts fail: zeroing every search hit (look-alike accessories), re-clicking a vote toggle."""
    task = next(t for t in (first("shop.wa287.out_of_stock", s, True) for s in range(1, 10))
                if any(t.params["noun"] in p["name"].split()[:-1] for p in site_data("shop", t.seed, 2)["products"]))
    with make_episode(task) as ep:
        c = sqlite3.connect(ep.handle.db_path)
        c.execute("UPDATE products SET stock=0 WHERE name LIKE ?", (f"%{task.params['noun']}%",))
        c.commit()
        c.close()
        res = grade(task, ep, None)
        assert not res.success and "done=" in res.detail and "collateral=[]" not in res.detail
    task = next(t for t in (first("forum.wa25.like_user_forum", s, True) for s in range(1, 20))
                if set(t.params["post_ids"]) - set(t.params["needs"]))
    with make_episode(task) as ep:
        for pid in task.params["post_ids"]:  # clicking Upvote on every post, including the ones already upvoted
            apply(ep.handle.db_path, "votes", [1, pid], {"value": 0 if pid not in task.params["needs"] else 1})
        assert not grade(task, ep, None).success
