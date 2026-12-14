"""RecallBench 5.1 handoffs use separate templates for practice and evaluation."""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from recall_agent.eval import summarize
from recall_agent.sites.mail.routing import DESKS, SENDER
from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, bench_rev, grade, make_episode
from recall_agent.tasks.generate import generate_with_shortfalls
from recall_agent.tasks.oracle import run

POOL = Path(__file__).resolve().parents[2] / "ops" / "experiments"


def test_v5_split():
    test = {k.replace(".v5.", ".v3.") for k, t in TEMPLATES.items() if t.version == 5 and t.split == "test"}
    train = {k.replace(".v5.", ".v3.") for k, t in TEMPLATES.items() if t.version == 5 and t.split == "train"}
    assert test == set((POOL / "pool86_test.txt").read_text().split())
    assert len(test) == 31 and len(train) == 6
    assert train <= set((POOL / "pool86_train.txt").read_text().split())
    assert not train & test
    assert bench_rev(5) == "v5.1" and bench_rev(3) == "v3.1"


@pytest.fixture(scope="module")
def tasks():
    items, short = generate_with_shortfalls("all", 34015, version=5)
    assert not short and len(items) == 37
    return {t.template_id: t for t in items}


def test_v5_bench_rev_pins_generation(tasks):
    fingerprint = hashlib.sha256()
    for t in tasks.values():
        instance = [t.task_id, t.intent, t.params, t.sibling_params]
        fingerprint.update(json.dumps(instance, sort_keys=True, default=str).encode())
    assert (bench_rev(5), fingerprint.hexdigest()[:16]) == ("v5.1", "4416dc46dc8d1444")


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        yield b
        b.close()


def solve(task, ep, browser):
    ctx = browser.new_context()
    ctx.add_cookies(ep.handle.login_cookies())
    try:
        return run(task, ctx.new_page(), ep.handle.base_url)
    finally:
        ctx.close()


@pytest.mark.parametrize("tid", [k for k, t in TEMPLATES.items() if t.version == 5])
def test_handoff_oracle_and_near_misses(tasks, browser, tid):
    task = tasks[tid]
    with make_episode(task) as ep:
        assert not grade(task, ep, None, True).success
        answer = solve(task, ep, browser)
        result = grade(task, ep, answer, True)
        assert result.success, (task.intent, result.detail)
        if task.kind == "retrieve":
            assert not grade(task, ep, "unknown", True).success
        if task.params["_g"].get("answer_type") == "set":
            assert "Final usernames:" in task.intent
            listed = ", ".join(reversed(task.params["_g"]["answer"]))
            detail = "Supporting table with unrelated users and the Mail recipient someone@example.test.\n"
            field = "Final usernames: " + listed
            assert grade(task, ep, detail + field, True).success
            for bad in (field + ", bogus.user", field + ", " + listed, field + "\nother.user",
                        field + "\n" + field, "Final usernames: wrong.user\n" + field,
                        "Final usernames: ", "Not yet finished.\n" + field):
                assert not grade(task, ep, bad, True).success
        assert result.components == {"primary": True, "handoff": True, "clean": True}
        with closing(sqlite3.connect(ep.handles["mail"].db_path)) as db:
            did, body = db.execute("SELECT id, body FROM drafts ORDER BY id DESC LIMIT 1").fetchone()
            if tid == "shop.v5.stock_count":
                with closing(sqlite3.connect(ep.handle.db_path)) as shop:
                    units = shop.execute("SELECT SUM(ABS(delta)) FROM stock_adjustments WHERE reason=?",
                                         (task.params["reason"],)).fetchone()[0]
                    before = {x["id"] for x in site_data("shop", task.seed, 5)["stock_count_lines"] if x["flag"]}
                    skus = {sku for line, sku in shop.execute("SELECT id, sku FROM stock_count_lines WHERE flag='recount'")
                            if line not in before}
                assert body == f"{units} / {len(skus)}"
            if tid == "mail.v5.birthday_emails":
                assert body == " / ".join(str(n) for n in db.execute(
                    "SELECT COUNT(*), SUM(substr(send_at,12)!='09:00') FROM drafts WHERE status='scheduled' AND body=?",
                    (task.params["body"],)).fetchone())
            for column, value in (("status", "sent"), ("to_addr", "someone@example.com"), ("body", "999 / 999"),
                                  ("cc", "extra@example.com"), ("subject", "old revision")):
                original = db.execute(f"SELECT {column} FROM drafts WHERE id=?", (did,)).fetchone()[0]
                db.execute(f"UPDATE drafts SET {column}=? WHERE id=?", (value, did))
                db.commit()
                wrong = grade(task, ep, answer, True)
                assert not wrong.success and not wrong.components["handoff"]
                db.execute(f"UPDATE drafts SET {column}=? WHERE id=?", (original, did))
            db.execute("UPDATE contacts SET name='Unrelated change' WHERE id=1")
            db.commit()
            dirty = grade(task, ep, answer, True)
            assert not dirty.success and dirty.components == {"primary": True, "handoff": True, "clean": False}
            db.execute("DELETE FROM drafts WHERE id=?", (did,))
            db.execute("UPDATE contacts SET name=? WHERE id=1", (site_data("mail", task.seed, 5)["contacts"][0]["name"],))
            db.commit()
            result = grade(task, ep, answer, True)
            assert not result.success and result.components == {"primary": True, "handoff": False, "clean": True}


def test_routing_from_visible_evidence(tasks):
    branches = set()
    for task in tasks.values():
        mailbox = site_data("mail", task.seed, 5)
        notices = [m["body"] for m in mailbox["messages"]
                   if m["sender_email"] == SENDER and m["subject"] == f"{DESKS[task.site]} routing"]
        eligible = [text for text in notices if text.startswith("Approved") and text[13:23] <= task.params["handoff_date"]]
        assert 1 < len(eligible) < len(notices)
        current = max(eligible)
        rule = re.search(r'least (\d+) (and|or) B is at least (\d+), route the report to ([^.]+)\. '
                         r'Otherwise use ([^.]+)\. Use the subject "([^"]+)"', current)
        x, operator, y, lead, coordinator, subject = rule.groups()
        g = task.params["_g"]
        report = g["adds"][g["handoff"]][2]
        a, b = report["body"]["$counts"]
        high = (all if operator == "and" else any)([a >= int(x), b >= int(y)])
        branches.add(high)
        expected = lead if high else coordinator
        assert [c["email"] for c in mailbox["contacts"] if c["name"] == expected] == [report["to_addr"]]
        assert report["subject"] == subject
    assert branches == {False, True}
    assert not any(m["sender_email"] == SENDER for m in site_data("mail", 34015, 3)["messages"])


def test_summary_keeps_partial_work_separate():
    row = {"condition": "task", "model": "m", "seed": 34015, "split": "test", "site": "shop",
           "bench_rev": "v5.1", "prompt_tokens": 10, "completion_tokens": 20, "success": False}
    rows = [dict(row, components={"primary": True, "handoff": False, "clean": True}),
            dict(row, components={"primary": False, "handoff": True, "clean": True}),
            dict(row, components={"primary": True, "handoff": True, "clean": False}),
            dict(row, success=True, components={"primary": True, "handoff": True, "clean": True})]
    headline = summarize(rows)["headline"]
    assert headline["success_rate"]["mean"] == 0.25
    assert headline["passed"] == {"primary": 3, "handoff": 3, "clean": 3, "joint": 1}
    uneven = [*rows[:-1], dict(rows[-1], seed=34016)]
    assert summarize(uneven)["headline"]["success_rate"]["mean"] == 0.25
    assert summarize([dict(r, bench_rev="v5.0") for r in rows])["headline"]["passed"] == headline["passed"]
    for older in ("v3.1", "v5.0"):
        with pytest.raises(ValueError, match="separately"):
            summarize([*rows, dict(row, bench_rev=older)])


@pytest.mark.parametrize("tid,child,fk", [
    ("shop.v5.winback_coupons", "coupons", "rule_id"),
    ("shop.v5.refund_returns", "creditmemo_items", "memo_id"),
])
def test_handoff_does_not_excuse_swapped_links(tasks, browser, tid, child, fk):
    task = tasks[tid]
    with make_episode(task) as ep, closing(sqlite3.connect(ep.handle.db_path)) as db:
        last = db.execute(f"SELECT COALESCE(MAX(id), 0) FROM {child}").fetchone()[0]
        solve(task, ep, browser)
        assert grade(task, ep, None, True).success
        rows = db.execute(f"SELECT id, {fk} FROM {child} WHERE id>? ORDER BY id", (last,)).fetchall()
        (i, first), (j, second) = rows[0], rows[-1]
        assert first != second
        db.executemany(f"UPDATE {child} SET {fk}=? WHERE id=?", [(second, i), (first, j)])
        db.commit()
        wrong = grade(task, ep, None, True)
        assert not wrong.success and not wrong.components["primary"] and wrong.components["handoff"]
