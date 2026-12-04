"""Sites server, CSRF/session behaviour, task generation and the template split."""
import asyncio
import re
import time
from collections import Counter

import httpx
import pytest

from recall_agent.sites import server
from recall_agent.tasks import TEMPLATES, generate, grade, make_episode, sibling
from recall_agent.tasks.oracle import run


@pytest.fixture(scope="module")
def sites():
    t0 = time.time()
    urls = server.start_sites(seed=3, port_base=0)
    elapsed = time.time() - t0
    yield urls, elapsed
    server.stop()


def _client(h):
    ck = h.login_cookies()[0]
    return httpx.Client(base_url=h.base_url, cookies={ck["name"]: ck["value"]})


def _csrf(html):
    return re.search(r'name="csrf-token" content="([0-9a-f]+)"', html).group(1)


def test_start_sites_fast_and_serving(sites):
    urls, elapsed = sites
    assert set(urls) == set(server.SITES) and elapsed < 3.0, elapsed
    for site, h in server.handles().items():
        assert httpx.get(urls[site] + "/", follow_redirects=False).status_code == 303  # not logged in -> /login
        with _client(h) as c:
            r = c.get("/")
            assert r.status_code == 200 and 'name="csrf-token"' in r.text


def test_password_login_flow(sites):
    h = server.handles()["forum"]
    with httpx.Client(base_url=h.base_url) as c:
        token = _csrf(c.get("/login").text)
        r = c.post("/login", data={"csrf_token": token, "username": "nobody", "password": "x"})
        assert r.headers["location"] == "/login"
        user = server.site_data("forum", 3)["users"][0]["username"]
        r = c.post("/login", data={"csrf_token": token, "username": user, "password": "password", "next": "/forums"})
        assert r.status_code == 303 and r.headers["location"] == "/forums"
        assert c.get("/forums").status_code == 200


def test_csrf_enforced(sites):
    h = server.handles()["network"]
    with _client(h) as c:
        token = _csrf(c.get("/").text)
        assert c.post("/settings/profile", data={"headline": "x"}).status_code == 403
        assert c.post("/settings/profile", data={"headline": "x", "csrf_token": "bad"}).status_code == 403
        assert c.post("/api/events/1/rsvp", json={"response": "going"}).status_code == 403
        r = c.post("/api/events/1/rsvp", json={"response": "going"}, headers={"X-CSRF-Token": token})
        assert r.status_code == 200 and r.json()["ok"]
        r = c.post("/settings/profile", data={"headline": "New headline", "csrf_token": token})
        assert r.status_code == 303


def test_template_registry_and_split():
    v0 = [t for t in TEMPLATES.values() if t.version == 0]
    assert len(v0) == 40
    by_site = Counter(t.site for t in v0)
    assert set(by_site.values()) == {10}
    for site in by_site:
        ts = [t for t in v0 if t.site == site]
        assert Counter(t.kind for t in ts) == {"mutate": 7, "retrieve": 3}
        assert Counter(t.split for t in ts) == {"train": 7, "test": 3}
        assert {t.kind for t in ts if t.split == "test"} == {"mutate", "retrieve"}
        assert all(t.answer_type for t in ts if t.kind == "retrieve")


def test_generate_deterministic_and_fresh():
    a, b, c = generate("all", 5, 2, version=0), generate("all", 5, 2, version=0), generate("all", 6, 2, version=0)
    assert a == b and len(a) == 80
    assert [t.params for t in a] != [t.params for t in c]
    assert sum(x.intent != y.intent for x, y in zip(a, c)) > 60
    assert server.site_data("shop", 5)["products"][0]["name"] != server.site_data("shop", 6)["products"][0]["name"] or \
        server.site_data("shop", 5)["orders"][0]["id"] != server.site_data("shop", 6)["orders"][0]["id"]
    assert {t.split for t in generate("test", 5)} == {"test"} and len(generate("train", 5, version=0)) == 28
    for t in a:
        assert t.sibling_params and t.sibling_params != t.params
        assert t.task_id.startswith(t.template_id + ":5:")


def test_sibling_oracle_async_api():
    """The oracle also drives an async Playwright page; the sibling instance grades on its own params."""
    from playwright.async_api import async_playwright

    task = generate("train", 4, version=0)[0]
    sib = sibling(task)
    assert sib.params == task.sibling_params and sib.intent != task.intent

    async def go(ep):
        async with async_playwright() as p:
            b = await p.chromium.launch(headless=True)
            ctx = await b.new_context()
            await ctx.add_cookies(ep.handle.login_cookies())
            page = await ctx.new_page()
            await page.goto(ep.start_url)
            ans = await run(sib, page)  # base URL taken from page.url
            await b.close()
            return ans

    with make_episode(sib) as ep:
        ans = asyncio.run(go(ep))
        assert grade(sib, ep, ans).success
        assert not grade(task, ep, ans).success or TEMPLATES[task.template_id].kind == "retrieve"
