"""RecallBench v2 chore tier in the browser: the oracle UI run of every chore template passes the grader on further
seeds and hits only the declared mutating endpoints; the async oracle (what eval.py records warm cards from) solves
the cross-site and the two retrieve chores; and the chore-tier pages (reports, return requests, company leadership)
behave like the other pages: CSRF on every write, nothing of them in v0/v1 databases, cheap episode setup."""
import asyncio
import html
import re
import threading
import time

import httpx
import pytest
from playwright.sync_api import sync_playwright

from recall_agent.sites.server import site_data, start_site
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.oracle import run
from recall_agent.tasks.v2 import CHORE_TEMPLATES, ENDPOINTS
from test_sites_v2 import _client, _oracle
from test_tasks_v2 import first, touch_distractor

SEEDS = (7, 11, 900)  # seeds 1-3 run in test_sites_v2.py, which covers every v2 template
CASES = [(tid, seed) for tid in CHORE_TEMPLATES for seed in SEEDS]


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.mark.parametrize("tid,seed", CASES, ids=[f"{t}-s{s}" for t, s in CASES])
def test_chore_oracle_succeeds_then_distractor_fails(browser, tid, seed):
    task = first(tid, seed, True)
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        res = grade(task, ep.handles, answer)
        assert res.success, f"{task.intent} -> {res.detail}"
        assert hits == ENDPOINTS[tid], hits
        touch_distractor(ep, task)
        res = grade(task, ep.handles, answer)
        assert not res.success and "collateral=[]" not in res.detail, res.detail


@pytest.mark.parametrize("tid", ["mail.chore.otp_batch", "shop.wca10160.total_completed", "forum.wca30120.top_in_both"])
def test_chore_async_oracle(tid):
    """eval.py drives the oracle with an async page (warm recordings): the cross-site chore and the oracle steps
    that only the chore tier uses (agg_add, top, common) work there too."""
    from playwright.async_api import async_playwright

    task = first(tid, 2, True)
    out = []

    async def go(ep):
        async with async_playwright() as p:
            b = await p.chromium.launch(headless=True)
            ctx = await b.new_context()
            await ctx.add_cookies(ep.handle.login_cookies())
            out.append(await run(task, await ctx.new_page(), ep.handle.base_url))
            await b.close()

    with make_episode(task) as ep:
        th = threading.Thread(target=lambda: asyncio.run(go(ep)))  # own thread: the sync fixture owns a loop here
        th.start()
        th.join(90)
        assert len(out) == 1
        assert grade(task, ep.handles, out[0]).success, out


def test_chore_episode_setup_is_cheap():
    for tid in CHORE_TEMPLATES:
        task = first(tid, 7, True)
        make_episode(task).close()  # builds and caches the seed's template DBs
        t0 = time.time()
        with make_episode(task) as ep:
            assert set(ep.handles) == {task.site, *TEMPLATES[tid].extra_sites}
        assert time.time() - t0 < (3 if TEMPLATES[tid].extra_sites else 1.5), tid


def _first_return(c, status="pending"):
    return re.search(r'href="/admin/returns/(\d+)"', c.get(f"/admin/returns?status={status}").text).group(1)


def test_chore_returns_need_csrf_and_are_processed_once():
    h = start_site("shop", 7, version=2)
    try:
        c, token = _client(h)
        rid, rid2 = re.findall(r'href="/admin/returns/(\d+)"', c.get("/admin/returns?status=pending").text)[:2]
        for url, form in ((f"/admin/returns/{rid}/approve", {}), (f"/admin/returns/{rid2}/reject", {"note": "Too late"})):
            assert c.post(url, data=form).status_code == 403
            assert c.post(url, data={**form, "csrf_token": token}).status_code == 303
        page = c.get(f"/admin/returns/{rid}").text
        assert 'id="status">approved<' in page and "approve-btn" not in page  # no buttons once it is processed
        assert "Too late" in c.get(f"/admin/returns/{rid2}").text
        r = c.post(f"/admin/returns/{rid}/reject", data={"note": "x", "csrf_token": token}, follow_redirects=True)
        assert "was already approved" in r.text and 'id="status">approved<' in r.text
        assert c.get("/admin/returns/999999").status_code == 404
    finally:
        h.stop()


def test_chore_shop_reports_and_return_list():
    d = site_data("shop", 7, 2)
    h = start_site("shop", 7, version=2)
    try:
        c, _ = _client(h)
        admin = c.get("/admin").text
        assert all(x in admin for x in ("Sales › Returns", "Reports › Low Stock", "Reports › Ordered Products"))
        low = sorted(p["sku"] for p in d["products"] if p["stock"] < 6)
        page = c.get("/admin/reports/low-stock?below=6").text
        assert sorted(re.findall(r"<tr><td>([A-Z]{2}-\d{4})</td>", page)) == low[:20] or len(low) > 20
        assert f"({len(low)} results)" in page and "fewer than <b>6</b> units" in page
        lines = [i for i in d["order_items"] if next(o for o in d["orders"] if o["id"] == i["order_id"])["status"] == "pending"]
        page = c.get("/admin/reports/ordered?status=pending").text
        assert f"({len(lines)} results)" in page and 'rel="next"' in page and page.count("<td>pending</td>") == 20
        sku = next(p["sku"] for p in d["products"] if p["id"] == lines[0]["product_id"])
        hits = sum(i["product_id"] == lines[0]["product_id"] for i in lines)
        assert f"({hits} results)" in c.get(f"/admin/reports/ordered?status=pending&q={sku}").text
        pending = [x for x in d["returns"] if x["status"] == "pending"]
        page = c.get("/admin/returns?status=pending").text
        assert f"({len(pending)} results)" in page and page.count('<tr id="return-') == 15
        reason = pending[0]["reason"]
        page = c.get("/admin/returns", params={"status": "pending", "reason": reason}).text
        assert set(re.findall(r'<tr id="return-(\d+)"', page)) == {str(x["id"]) for x in pending if x["reason"] == reason}
        assert "No return requests found." in c.get("/admin/returns", params={"status": "pending", "reason": "Ordered by mistake"}).text
        for path in ("/admin/reports/low-stock?below=8", "/admin/reports/ordered?status=pending", "/admin/returns?status=pending"):
            main = re.search(r"<main.*?</main>", c.get(path).text, re.S).group(0)  # one snapshot / replay excerpt holds the page
            assert len(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", main))) < 2400, path
    finally:
        h.stop()


def test_chore_company_leadership():
    d = site_data("network", 7, 2)
    h = start_site("network", 7, version=2)
    try:
        c, _ = _client(h)
        names = {u["id"]: u["name"] for u in d["users"]}
        co = next(x["company_id"] for x in d["company_leaders"] if x["title"] == "Co-founder & CEO")
        page = c.get(f"/companies/{co}").text
        for x in (x for x in d["company_leaders"] if x["company_id"] == co):
            assert f'<a href="/people/{x["user_id"]}">{names[x["user_id"]]}</a> · <span class="title">{html.escape(x["title"])}</span>' in page
        bare = next(c_["id"] for c_ in d["companies"] if c_["id"] not in {x["company_id"] for x in d["company_leaders"]})
        assert "No leadership listed." in c.get(f"/companies/{bare}").text
    finally:
        h.stop()


def test_chore_pages_only_in_v2_dbs():
    for version in (0, 1):
        h = start_site("shop", 7, version=version)
        try:
            c, _ = _client(h)
            admin = c.get("/admin").text
            assert "Returns" not in admin and "Reports" not in admin
            for path in ("/admin/returns", "/admin/returns/7001", "/admin/reports/low-stock", "/admin/reports/ordered"):
                assert c.get(path).status_code == 404, path
        finally:
            h.stop()
        h = start_site("network", 7, version=version)
        try:
            c, _ = _client(h)
            assert c.get("/companies/1").status_code == 404
        finally:
            h.stop()
