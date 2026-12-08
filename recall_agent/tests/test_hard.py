"""The hard set (task version 4, tasks/hard.py): registry and isolation from the v3 pool, generation, that hard pages
exist only on v4 DBs, the browser oracle (passes, only declared endpoints), and that a near miss after the oracle run
fails the grader. The full oracle sweep over seeds 20000-20009 is the slow test at the end (never seeds 1001-1003)."""
import re
import sqlite3
from pathlib import Path

import httpx
import pytest

from recall_agent.sites.hard import is_hard
from recall_agent.sites.server import site_data, start_site, template_db
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import BENCH_REV, generate, make_task
from recall_agent.tasks.hard import HARD_IDS
from recall_agent.tasks.v2 import ENDPOINTS, HARD, V2, V3

SEEDS = (20000, 20001)
POOL86 = Path(__file__).resolve().parents[2] / "ops" / "experiments" / "pool86.txt"
POOL_HARD = Path(__file__).resolve().parents[2] / "ops" / "experiments" / "pool_hard.txt"


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


def sql(db, q, args=()):
    c = sqlite3.connect(db)
    try:
        out = c.execute(q, args).fetchall()
        c.commit()
        return out
    finally:
        c.close()


# ------------------------------------------------------------------------------------------- registry, isolation
def test_registry_and_isolation():
    assert len(HARD_IDS) == len(set(HARD_IDS)) == 17 and set(HARD_IDS) == set(HARD)
    assert all(TEMPLATES[t].version == 4 and t in ENDPOINTS for t in HARD_IDS)
    assert not set(HARD_IDS) & (set(V2) | set(V3))
    pool86 = POOL86.read_text().split()
    assert len(pool86) == 86 and not set(pool86) & set(HARD_IDS) and all(t in V3 for t in pool86)
    pool = POOL_HARD.read_text().split()  # candidates still in play (Astra solved chart_restock, lead_meeting and
    assert len(pool) == len(set(pool)) == 14 and set(pool) <= set(HARD_IDS)  # campus_repost cold: dropped)
    assert BENCH_REV[3] == "v3.1" and BENCH_REV[4] == "hard-dev"
    assert {TEMPLATES[t].split for t in HARD_IDS} == {"train", "test"}
    assert not {t.template_id for t in generate("all", 20000, 1, version=3)} & set(HARD_IDS)


@pytest.mark.parametrize("tid", HARD_IDS)
def test_generation(tid):
    for seed in SEEDS:
        t = make_task(TEMPLATES[tid], seed, 0)
        assert t.version == 4 and t.intent and "{" not in t.intent and t.params["_g"]["feasible"]


def test_hard_pages_only_on_v4():
    for site in ("shop", "forum", "mail", "forge", "network"):
        assert not is_hard(template_db(site, 20000, 3)) and is_hard(template_db(site, 20000, 4))
    paths = {"shop": ["/admin/collections"], "network": ["/hiring/campus"], "forge": [], "forum": [], "mail": []}
    for site, extra in paths.items():
        for ver, code in ((3, 404), (4, 200)):
            h = start_site(site, 20000, version=ver)
            try:
                ck = {c["name"]: c["value"] for c in h.login_cookies()}
                tok = (sql(h.db_path, "SELECT token FROM hard_media LIMIT 1") if ver == 4 else []) or [("0" * 20,)]
                want = code if site != "network" else 404  # LinkUp's hard rows have no pictures
                assert httpx.get(f"{h.base_url}/media/{tok[0][0]}.png", cookies=ck).status_code == want
                for p in extra:
                    assert httpx.get(h.base_url + p, cookies=ck).status_code == code
            finally:
                h.stop()


def test_media_is_deterministic_and_specs_unserved():
    from recall_agent.sites.media import render
    for site in ("shop", "forum", "mail", "forge"):
        rows = site_data(site, 20001, 4)["hard_media"]
        assert len({r["token"] for r in rows}) == len(rows)
        for r in rows[:: max(1, len(rows) // 6)]:
            a, mime = render(r["kind"], r["spec"])
            assert a[:4] in (b"\x89PNG", b"GIF8") and mime.startswith("image/")
    h = start_site("mail", 20001, version=4)
    try:
        ck = {c["name"]: c["value"] for c in h.login_cookies()}
        mid = sql(h.db_path, "SELECT message_id FROM attachments WHERE media LIKE '/media/%' LIMIT 1")[0][0]
        page = httpx.get(f"{h.base_url}/m/{mid}", cookies=ck).text
        assert "/media/" in page and '"spec"' not in page
    finally:
        h.stop()


# ------------------------------------------------------------------------------------------- oracle, then a near miss
def _near_miss(tid, task, ep):
    """One wrong write after a correct run (the kind of slip the task invites)."""
    p, db = task.params, ep.handle.db_path
    mail = ep.handles.get("mail")
    if tid == "shop.hard.print_collection":
        other = sql(db, "SELECT id FROM products WHERE sku LIKE 'TOT-%' AND id NOT IN (SELECT product_id FROM "
                        "collection_items WHERE collection_id=?) LIMIT 1", (p["collection_id"],))[0][0]
        sql(db, "INSERT INTO collection_items VALUES(?,?,'2026-12-04')", (p["collection_id"], other))
    elif tid == "shop.hard.protein_cart":
        sql(db, "UPDATE cart SET qty=qty+1 WHERE product_id=?", (p["product_id"],))
    elif tid == "mail.hard.business_cards":
        sql(db, "DELETE FROM cgroup_members WHERE rowid IN (SELECT rowid FROM cgroup_members WHERE group_id=? LIMIT 1)",
            (p["group_id"],))
    elif tid == "mail.hard.overdue_invoice":
        sql(db, "UPDATE drafts SET body=replace(body, ?, 'the invoice')", (p["number"],))
    elif tid == "network.hard.campus_repost":
        sql(db, "UPDATE campus_postings SET status='draft' WHERE title LIKE '%(Part-time)'")
    elif tid == "forge.hard.retro_issues":
        x = p["issues"][0]
        other = sql(db, "SELECT id FROM labels WHERE project_id=? AND id<>? AND name IN ('bug','tech-debt','docs','ci') LIMIT 1",
                    (p["project_id"], x["label_id"]))[0][0]
        sql(db, "UPDATE issue_labels SET label_id=? WHERE label_id=? AND issue_id=(SELECT id FROM issues WHERE project_id=? "
                "AND title=?)", (other, x["label_id"], p["project_id"], x["title"]))
    elif tid in ("cross.hard.chart_restock", "cross.hard.cycle_count"):
        sql(db, "UPDATE products SET stock=stock+1 WHERE id=?", (p["items"][0]["id"],))
    elif tid == "cross.hard.lead_meeting":
        sql(mail.db_path, "UPDATE drafts SET to_addr=?", (p["stale"][0] if p["stale"] else "someone@else.com",))
    elif tid == "cross.hard.ask_owners":
        x = next(x for x in p["issues"] if not x["close"])
        sql(db, "UPDATE issues SET state='closed' WHERE project_id=? AND number=?", (p["project_id"], x["number"]))
    elif tid == "mail.hard.invoice_match":
        other = next(m for m in p["all"] if m not in p["targets"])
        sql(db, "INSERT INTO msg_labels VALUES(?,?)", (other, p["label_id"]))
    elif tid == "forum.hard.feeder_upvote":
        other = next(i for i in p["all"] if i not in p["targets"])
        sql(db, "INSERT INTO votes VALUES(1,?,1)", (other,))
    elif tid == "cross.hard.photo_match":
        other = sql(db, "SELECT id FROM products WHERE sku LIKE 'TOT-%' AND id<>? LIMIT 1", (p["product_id"],))[0][0]
        sql(db, "UPDATE cart SET product_id=? WHERE product_id=?", (other, p["product_id"]))
    elif tid == "forge.hard.crash_triage":
        sql(db, "DELETE FROM issue_labels WHERE issue_id=(SELECT id FROM issues WHERE project_id=? AND number=?)",
            (p["project_id"], p["numbers"][0]))
    else:
        raise AssertionError(tid)


def _wrong_answer(p):
    a = p["answer"]
    return [f"${a + 1:,.2f}", f"${a - 0.5:,.2f}"] if isinstance(a, float) else [str(a + 1), str(a - 1)]


def _run(browser, tid, seed):
    from test_sites_v2 import _oracle
    task = make_task(TEMPLATES[tid], seed, 0)
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        res = grade(task, ep.handles, answer)
        assert res.success, f"{task.task_id}: {task.intent} -> {res.detail}"
        assert hits == ENDPOINTS[tid], hits
        if TEMPLATES[tid].kind == "retrieve":
            for wrong in _wrong_answer(task.params):
                assert not grade(task, ep.handles, wrong).success, wrong
        else:
            _near_miss(tid, task, ep)
            assert not grade(task, ep.handles, answer).success, tid


@pytest.mark.parametrize("tid", HARD_IDS)
def test_oracle_then_near_miss(browser, tid):
    _run(browser, tid, SEEDS[0])


def test_nothing_done_fails():
    for tid in HARD_IDS:
        task = make_task(TEMPLATES[tid], SEEDS[1], 0)
        with make_episode(task) as ep:
            assert not grade(task, ep.handles, "Done.").success, tid


def test_ask_owners_replies_only_after_asking():
    """A colleague's answer exists only after you mail them, and arrives once."""
    task = make_task(TEMPLATES["cross.hard.ask_owners"], SEEDS[0], 0)
    with make_episode(task) as ep:
        m = ep.handles["mail"]
        ck = {c["name"]: c["value"] for c in m.login_cookies()}
        before = sql(m.db_path, "SELECT COUNT(*) FROM messages")[0][0]
        addr = task.params["ask"][0]
        with httpx.Client(base_url=m.base_url, cookies=ck, follow_redirects=True) as c:
            csrf = re.search(r'name="csrf_token" value="([^"]+)"', c.get("/compose").text).group(1)
            for k in range(2):
                r = c.post("/drafts", data={"csrf_token": csrf, "to": addr, "subject": "Status?", "body": "Where are we?"})
                did = int(re.search(r"/drafts/(\d+)", str(r.url)).group(1))
                c.post(f"/drafts/{did}/send", data={"csrf_token": csrf, "rev": "1"})
        rows = sql(m.db_path, "SELECT sender_email FROM messages WHERE id > (SELECT MAX(id) FROM messages) - 5")
        assert sql(m.db_path, "SELECT COUNT(*) FROM messages")[0][0] == before + 1 and (addr,) in rows


@pytest.mark.slow
@pytest.mark.parametrize("tid", HARD_IDS)
def test_oracle_sweep_20000_20009(browser, tid):
    from test_sites_v2 import _oracle
    for seed in range(20000, 20010):
        task = make_task(TEMPLATES[tid], seed, 0)
        with make_episode(task) as ep:
            answer, hits = _oracle(browser, ep, task)
            assert grade(task, ep.handles, answer).success and hits == ENDPOINTS[tid], (seed, hits)
