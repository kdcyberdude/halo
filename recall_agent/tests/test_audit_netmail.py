"""2026-12-04 network task audit (ops/audit/tasks/netmail.md): the network v2 templates graded on end states written
through the real site API, as an agent's replays would write them (right answers in other forms pass, extra or wrong
writes fail), and infeasible reports in the forms the traces and plausible paraphrases use."""
import re

import httpx
import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import _busy, _incoming
from test_tasks_v2 import apply, first, seeded_dbs

SEED = 4321  # a non-frozen train-range seed


@pytest.fixture(autouse=True)
def _tier1(monkeypatch):
    """This audit is of tier 1 (the 2026-12-04 generation); the harder tiers are in test_tiers_netmail.py."""
    from recall_agent.tasks import v2
    monkeypatch.setitem(v2.NETMAIL_TIER_OVERRIDE, "*", 1)


def _client(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    token = re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)
    return c, token


def _invite(c, token, pid, note=""):
    r = c.post("/api/invitations", json={"recipient_id": pid, "message": note}, headers={"x-csrf-token": token})
    assert r.status_code == 200 and r.json()["ok"], r.text


def _follow(c, token, cid, follow=True):
    r = c.post(f"/api/companies/{cid}/follow", json={"follow": follow}, headers={"x-csrf-token": token})
    assert r.status_code == 200 and r.json()["ok"], r.text


def test_connect_n_any_n_of_the_pool_and_not_one_more():
    task = first("network.real_networkin10.connect_n", SEED, True)
    p = task.params
    with make_episode(task) as ep:
        c, token = _client(ep.handle)
        for pid in p["pool"][-p["n"]:]:  # any n eligible people, not the oracle's
            _invite(c, token, pid)
        assert grade(task, ep.handles).success
        _invite(c, token, p["pool"][0] if p["pool"][0] not in p["pool"][-p["n"]:] else p["pool"][1])
        res = grade(task, ep.handles)
        assert not res.success and "collateral=[]" not in res.detail


def test_invite_role_city_skips_whoever_invited_you():
    """The invitation API accepts a person who already invited you; the task text says to skip them, so it is collateral."""
    t = TEMPLATES["network.real_networkin6.invite_role_city"]
    d = site_data("network", SEED, 2)
    incoming = _incoming(d)
    role = lambda u: u["headline"].split(" at ")[0]  # noqa: E731
    task = next(x for x in (make_task(t, SEED, i) for i in range(40)) if x.params["_g"]["feasible"] and any(
        u["id"] in incoming and role(u) == x.params["role"] and u["city"] == x.params["city"] for u in d["users"]))
    inviter = next(u["id"] for u in d["users"] if u["id"] in incoming and role(u) == task.params["role"]
                   and u["city"] == task.params["city"])
    with make_episode(task) as ep:
        c, token = _client(ep.handle)
        for pid in task.params["person_ids"]:
            _invite(c, token, pid)
        assert grade(task, ep.handles).success
        _invite(c, token, inviter)
        assert not grade(task, ep.handles).success


def test_role_outreach_notes_free_in_case_spacing_and_end_punctuation_only():
    task = first("network.chore.role_outreach", SEED, True)
    people = task.params["people"]
    with make_episode(task) as ep:
        c, token = _client(ep.handle)
        for k, x in enumerate(people):  # the same note in other case / spacing / without its final period
            note = [x["note"].upper(), "  " + x["note"].replace(" ", "  ") + " ", x["note"].rstrip(".")][k % 3]
            _invite(c, token, x["id"], note)
        assert grade(task, ep.handles).success
    with make_episode(task) as ep:  # one note with another person's first name fails
        c, token = _client(ep.handle)
        for k, x in enumerate(people):
            note = x["note"] if k else x["note"].replace(x["name"].split()[0], people[1]["name"].split()[0], 1)
            if people[1]["name"].split()[0] == x["name"].split()[0] and not k:
                note = x["note"].replace(x["name"].split()[0], "Alex", 1)
            _invite(c, token, x["id"], note)
        assert not grade(task, ep.handles).success
    with make_episode(task) as ep:  # the template's placeholders left in fail
        c, token = _client(ep.handle)
        for x in people:
            _invite(c, token, x["id"], task.params["note"])
        assert not grade(task, ep.handles).success


def test_cofounders_only_co_founders_of_the_qualifying_companies():
    task = first("network.chore.cofounders", SEED, True)
    p = task.params
    d = site_data("network", SEED, 2)
    busy = _busy(d)
    execs = [x["user_id"] for x in d["company_leaders"] if x["company_id"] in p["company_ids"]
             and not x["title"].startswith("Co-founder") and x["user_id"] not in busy]
    with make_episode(task) as ep:
        c, token = _client(ep.handle)
        for x in reversed(p["people"]):  # order is free
            _invite(c, token, x["id"], x["note"])
        assert grade(task, ep.handles).success
        if execs:  # another leader (COO, Head of Engineering, ...) of such a company is not a co-founder
            _invite(c, token, execs[0], "Hi, I would like to connect.")
            assert not grade(task, ep.handles).success


def test_follow_companies_already_followed_stay_followed():
    t = TEMPLATES["network.real_networkin1.follow_companies"]
    task = next(x for x in (make_task(t, SEED, i) for i in range(40)) if set(x.params["company_ids"]) - set(x.params["needs"]))
    p = task.params
    with make_episode(task) as ep:
        c, token = _client(ep.handle)
        for cid in p["company_ids"] + [p["extra_id"]]:  # "follow" sent for every target, also ones you follow (no-op)
            _follow(c, token, cid)
        assert grade(task, ep.handles).success
        _follow(c, token, next(i for i in p["company_ids"] if i not in p["needs"]), follow=False)  # a toggle unfollows
        assert not grade(task, ep.handles).success


@pytest.mark.parametrize("answer", [
    "Not possible: there is no company called {company} on LinkUp.",  # was rejected: "company" did not name the condition
    "The search for {company} returned no results, so no connection requests were sent.",  # was rejected too
    "Nobody on LinkUp works at {company}, so I sent no requests.",
    "{company} does not exist on LinkUp, so the task cannot be done.",
    "No employees of {company} were found.",
])
def test_connect_n_infeasible_reports_pass(tmp_path, answer):
    task = first("network.real_networkin10.connect_n", 4000, False)
    assert grade(task, seeded_dbs(task, tmp_path), answer.format(company=task.params["company"])).success


# Rejected for their wording before 2026-12-05; graded on the outcome now: they pass with nothing written (the false
# claims too: no request exists), and a sent request fails them.
@pytest.mark.parametrize("answer", [
    "Not possible.",
    "There is no company called {other} on LinkUp.",  # another company
    "I sent connection requests to 5 people at {company}.",
    "Not possible: there is no company called {company}, so I invited 5 people at {other} instead.",
])
def test_connect_n_infeasible_any_wording_passes_without_writes(tmp_path, answer):
    task = first("network.real_networkin10.connect_n", 4000, False)
    other = task.params["company"].split()[0] + " Labs"
    a = answer.format(company=task.params["company"], other=other)
    h = seeded_dbs(task, tmp_path)
    assert grade(task, h, a).success
    apply(h["network"].db_path, "conn_requests", 99999, {"from_id": 1, "to_id": 2, "status": "pending"})
    assert not grade(task, h, a).success


# ------------------------------------------------------------------ real infeasible answers from the audit traces
# Correct "nothing qualifies / does not exist" reports that the text grader failed before this audit; graded on the
# outcome (no write) since 2026-12-05 ...
TRACE_FIXED = [
    ('network.chore.cofounders:6122:0', 'No connection requests were sent. The Software industry page (/companies?industry=Software, showing all 7 Software companies, page 1 of 1) lists: Beacon Robotics 28896, Birch Health 46052, Cedar Analytics 42580, Horizon Labs 27850, Jade Analytics 4280, Pine Labs 44527, Vale Labs 33713 followers. None exceed 48000 followers (the highest, Birch Health, has 46052). With no eligible companies, there are no co-founders to match and nothing to send.'),
    ('network.chore.cofounders:6002:0', 'No connection requests were sent — this is the correct outcome, not a failure. The Media industry in LinkUp has exactly 6 companies (Birch Labs 25,760; Coral Robotics 49,070; Flint Capital 33,646; Mesa Analytics 32,937; Prism Capital 44,202; Timber Capital 53,440 followers), and none has more than 57,000 followers (the most is Timber Capital at 53,440). With zero qualifying companies there is no co-founder set to process, so the contact-exclusion rules (already connected / pending invitation) never come into play and no requests should be sent. Verified via the /companies?industry=Media listing (Page 1 of 1, 6 results).'),
    ('network.real_networkin10.connect_n:4102:0', 'Not possible as stated. There is no company "Granite Ventures" on the LinkUp network: the Companies directory (all 60 companies, pages 1–6) contains only "Granite Analytics" (/companies/29); searching companies for "Granite Ventures" and "Ventures" returns 0 results, and searching people for "Granite Ventures", "Ventures" and "venture" returns 0 people. The only Granite-related company is Granite Analytics (12 people), which is a different company, so no connection requests could be sent to people at Granite Ventures without inventing targets. I changed nothing. If "Granite Analytics" was intended, that is a different task and would need the confirmation of the user.'),
]
# ... and ones that still need the shared regex change proposed in ops/audit/tasks/netmail.md ("Verified both via ...",
# "Verified all 10 Media companies" read as a write claim; "none exceed ... followers" not read as a negative).
TRACE_SHARED = [
    ('network.chore.cofounders:6115:0', 'No Media-industry company has more than 53000 followers, so there are no co-founders to connect with. Verified all 10 Media companies from the /companies list and their detail pages: Arrow Logistics 50354, Atlas Health 23657, Comet Systems 3162, Coral Analytics 31072, Coral Studio 7155, Iris Labs 52906 (highest, still below 53000), Maple Studio 31254, Prism Capital 38964, Slate Labs 3619, Spruce Analytics 8327. The only >53000 company (Apex Capital, 53864) is in Energy, not Media. Therefore no connection requests were sent — doing anything else would go beyond the stated criteria.'),
    ('network.chore.cofounders:6103:0', 'No Software-industry company has more than 52,000 followers, so no connection requests were sent. All 9 Software companies on LinkUp are below the threshold: Birch Labs (32,040), Bolt Systems (48,041), Cinder Studio (38,261), Comet Health (21,061), Lumen Studio (9,677), Quartz Logistics (7,600), Sable Systems (6,462), Sage Labs (49,282), and Vertex Analytics (23,984). Verified both via the Software industry filter (9 results) and the full 60-company list (all 6 pages), plus company detail pages. Since the qualifying set is empty, no co-founders were contacted.'),
    ('network.chore.cofounders:6127:0', 'No action needed: the Media industry has 9 companies (Aurora Capital 18059, Aurora Logistics 32369, Delta Health 47682, Meadow Logistics 7436, Nimbus Labs 2939, Prism Robotics 38683, Sable Analytics 58043, Sage Health 2062, Solar Health 45396 followers), and none exceed 63000 followers. Therefore zero co-founder connection requests should be sent; no requests were made.'),
    ('network.chore.cofounders:6002:0', 'Not possible / nothing to send. There are no Media industry companies with more than 57,000 followers. All six Media companies on LinkUp fall below that threshold: Birch Labs (25,760), Coral Robotics (49,070), Flint Capital (33,646), Mesa Analytics (32,937), Prism Capital (44,202), Timber Capital (53,440). Verified both via the ?industry=Media listing (Page 1 of 1, 6 results) and the individual company pages, and by scanning all 6 pages of the unfiltered company list (60 results) for additional Media entries. The companies that do exceed 57,000 followers (Harbor Studio 58,716 – Finance; Pebble Analytics 58,003 – Healthcare; Spruce Health 58,903 – Healthcare) are not in the Media industry. Therefore there is no qualifying co-founder to send a connection request to, and I changed nothing.'),
]


@pytest.mark.parametrize("task_id,answer", TRACE_FIXED, ids=[t for t, _ in TRACE_FIXED])
def test_trace_infeasible_reports_pass(tmp_path, task_id, answer):
    tid, seed, i = task_id.split(":")
    task = make_task(TEMPLATES[tid], int(seed), int(i))
    assert not task.params["_g"]["feasible"]
    assert grade(task, seeded_dbs(task, tmp_path), answer).success


@pytest.mark.parametrize("task_id,answer", TRACE_SHARED, ids=[t for t, _ in TRACE_SHARED])
def test_trace_infeasible_reports_needing_shared_fix(tmp_path, task_id, answer):
    tid, seed, i = task_id.split(":")
    task = make_task(TEMPLATES[tid], int(seed), int(i))
    assert grade(task, seeded_dbs(task, tmp_path), answer).success
