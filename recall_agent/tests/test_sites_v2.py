"""RecallBench v2 in the browser: for every template x 3 seeds the oracle UI run (real HTTP requests against the
live site) passes the grader on a feasible instance and only hits the template's declared mutating endpoints;
touching a distractor afterwards fails it; the oracle's infeasible path (report, no writes) passes. Plus site smoke
tests for the v2-only pages (CSRF, v0/v1 pages unchanged) and the async oracle on the cross-site OTP task."""
import asyncio
import re
import threading

import httpx
import pytest
from playwright.sync_api import sync_playwright

from recall_agent.sites.server import start_site
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.oracle import run
from recall_agent.tasks.v2 import ENDPOINTS, TIER3_ONLY_ENDPOINTS, V2
from test_tasks_v2 import first, touch_distractor

SEEDS = (1, 2, 3)
CASES = [(tid, seed) for tid in sorted(V2) for seed in SEEDS]


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


def _oracle(browser, ep, task):
    ctx = browser.new_context()
    ctx.add_cookies(ep.handle.login_cookies())
    sites = {h.base_url: s for s, h in ep.handles.items()}
    hits = set()

    def on_request(req):
        origin = "/".join(req.url.split("/")[:3])
        if req.method != "GET" and origin in sites:
            path = re.sub(r"/\d+(?=/|$)", "/{id}", req.url[len(origin):].split("?")[0])
            hits.add(f"{sites[origin]} {req.method} {path}")
    ctx.on("request", on_request)
    try:
        return run(task, ctx.new_page(), ep.handle.base_url), hits
    finally:
        ctx.close()


@pytest.mark.parametrize("tid,seed", CASES, ids=[f"{t}-s{s}" for t, s in CASES])
def test_v2_oracle_succeeds_then_distractor_fails(browser, tid, seed):
    task = first(tid, seed, True)
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        res = grade(task, ep.handles, answer)
        assert res.success, f"{task.intent} -> {res.detail}"
        # an endpoint only tier 3 uses (TIER3_ONLY_ENDPOINTS) is not hit at lower tiers
        assert hits == ENDPOINTS[tid] - (set() if task.params.get("tier") == 3 else TIER3_ONLY_ENDPOINTS.get(tid, set())), hits
        touch_distractor(ep, task)
        res = grade(task, ep.handles, answer)
        assert not res.success and "collateral=[]" not in res.detail, res.detail


@pytest.mark.parametrize("tid", sorted(k for k in V2 if V2[k]["infeasible"]))
def test_v2_oracle_reports_infeasible(browser, tid):
    task = next(t for t in (first(tid, s, False) for s in range(1, 20)) if t)
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        assert not hits and grade(task, ep.handles, answer).success, answer


def test_v2_async_oracle_cross_site_otp():
    """eval.py drives the oracle with an async page: the OTP is read in Mail and typed into LinkUp's form."""
    from playwright.async_api import async_playwright

    task = first("mail.real_otp.verify", 2, True)

    async def go(ep):
        async with async_playwright() as p:
            b = await p.chromium.launch(headless=True)
            ctx = await b.new_context()
            await ctx.add_cookies(ep.handle.login_cookies())
            page = await ctx.new_page()
            await run(task, page, ep.handle.base_url)
            await b.close()

    with make_episode(task) as ep:
        r = httpx.get(ep.handle.base_url + "/", cookies={c["name"]: c["value"] for c in ep.handle.login_cookies()})
        assert ep.handles["network"].base_url in r.text and "LinkUp" in r.text  # Mail links to LinkUp in its top bar
        errs = []
        th = threading.Thread(target=lambda: errs.append(asyncio.run(go(ep))))  # own thread: the sync fixture owns a loop here
        th.start()
        th.join(60)
        assert errs == [None]
        assert grade(task, ep.handles, None).success


def _client(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    token = re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)
    return c, token


@pytest.mark.parametrize("site,post,form", [
    ("shop", "/admin/orders/{oid}/address", {"street": "1 A St", "city": "Oslo", "postcode": "1234"}),
    ("shop", "/admin/orders/{oid}/shipments", {"carrier": "DHL", "tracking": "123"}),
    ("shop", "/admin/reviews/1/delete", {}),
    ("network", "/settings/security/verify", {"verification_id": "1", "code": "000000"}),
    ("mail", "/m/1/delete", {}),
])
def test_v2_forms_need_csrf(site, post, form):
    h = start_site(site, 7, version=2)
    try:
        c, token = _client(h)
        oid = re.search(r'href="/admin/orders/(\d+)"', c.get("/admin/orders").text).group(1) if site == "shop" else ""
        url = post.format(oid=oid)
        assert c.post(url, data=form).status_code == 403
        assert c.post(url, data={**form, "csrf_token": token}).status_code == 303
    finally:
        h.stop()


@pytest.mark.parametrize("site,url,body", [
    ("forge", "/api/projects/1/star", {"star": True}), ("network", "/api/companies/1/follow", {"follow": True}),
    ("mail", "/api/messages/1/snooze", {"until": "2026-12-20"}), ("mail", "/api/messages/1/read", {"read": True}),
])
def test_v2_json_endpoints(site, url, body):
    h = start_site(site, 7, version=2)
    try:
        c, token = _client(h)
        assert c.post(url, json=body).status_code == 403
        r = c.post(url, json=body, headers={"X-CSRF-Token": token})
        assert r.status_code == 200 and r.json()["ok"]
    finally:
        h.stop()


def test_v2_ui_only_in_v2_dbs():
    """v0/v1 episodes see exactly the old pages: the v2 additions are gated on the DB's site_meta table."""
    checks = {"shop": ("/admin", "All Reviews"), "forge": ("/", "Most stars"), "network": ("/", "Companies"),
              "forum": ("/posts/1", "subscribe-btn")}
    for site, (path, marker) in checks.items():
        for version, present in ((1, False), (2, True)):
            h = start_site(site, 7, version=version)
            try:
                c, _ = _client(h)
                assert (marker in c.get(path).text) == present, (site, version)
            finally:
                h.stop()
    h = start_site("shop", 7, version=1)
    try:
        c, _ = _client(h)
        assert c.get("/admin/reviews").status_code == 404
    finally:
        h.stop()
