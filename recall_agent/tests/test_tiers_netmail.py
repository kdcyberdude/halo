"""Difficulty tiers of the 5 network and 4 mail templates (ops/audit/tasks/tiers-netmail.md).

For sample instances of every tier, end states written through the real site endpoints (as the oracle's clicks or an
agent's replays write them): the right outcome passes, also in another order or another valid form; these fail: doing
nothing, claiming the task is impossible, partial work, acting on every candidate (over-broad), acting on a look-alike.
Infeasible instances at tiers 2-3 pass only with done and no write (any wording). Generator invariants per tier,
the tier knob itself, budgets, and the oracle's browser run at every tier."""
import re
from collections import Counter
from contextlib import contextmanager

import httpx
import pytest

from recall_agent.sites.network.seed import PURPOSES
from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, grade, make_episode
from recall_agent.tasks import v2
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.v2 import NETMAIL_TIER_IDEAL, NETMAIL_TIERS, V2, _busy, _codes, _incoming, _leaders, _role
from test_tasks_v2 import touch_distractor

IDS = sorted(NETMAIL_TIERS)
SEEDS = (7101, 7102)  # >= 7000, never 1001-1003
TIERS = (1, 2, 3)


@contextmanager
def tier(t, tid="*"):
    old = dict(v2.NETMAIL_TIER_OVERRIDE)
    v2.NETMAIL_TIER_OVERRIDE.clear()
    v2.NETMAIL_TIER_OVERRIDE[tid] = t
    try:
        yield
    finally:
        v2.NETMAIL_TIER_OVERRIDE.clear()
        v2.NETMAIL_TIER_OVERRIDE.update(old)


def inst(tid, t, seed, feasible=True, where=lambda task: True, n=40):
    with tier(t, tid):
        for i in range(n):
            task = make_task(TEMPLATES[tid], seed, i)
            if task.params["_g"]["feasible"] == feasible and where(task):
                return task
    return None


# ------------------------------------------------------------------------------------------------ writes
class Writer:
    """Writes through the sites' real endpoints; refusals (already connected, invalid code ...) write nothing."""

    def __init__(self, ep):
        self.ep, self.c = ep, {}

    def _client(self, site):
        if site not in self.c:
            h = self.ep.handles[site]
            c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
            self.c[site] = (c, re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1))
        return self.c[site]

    def __call__(self, ops):
        for op, *a in ops:
            if op == "invite":
                c, t = self._client("network")
                c.post("/api/invitations", json={"recipient_id": a[0], "message": a[1] if len(a) > 1 else ""},
                       headers={"x-csrf-token": t})
            elif op == "follow":
                c, t = self._client("network")
                c.post(f"/api/companies/{a[0]}/follow", json={"follow": a[1]}, headers={"x-csrf-token": t})
            elif op == "verify":
                c, t = self._client("network")
                c.post("/settings/security/verify", data={"csrf_token": t, "verification_id": str(a[0]), "code": a[1]})
            elif op in ("delete", "archive"):
                c, t = self._client("mail")
                c.post(f"/m/{a[0]}/{op}", data={"csrf_token": t})
            elif op in ("accept", "ignore"):  # a pending invitation to you, by its request id (My Network)
                c, t = self._client("network")
                c.post(f"/network/invitations/{a[0]}/{op}", data={"csrf_token": t})
            elif op == "snooze":
                c, t = self._client("mail")
                c.post(f"/api/messages/{a[0]}/snooze", json={"until": a[1]}, headers={"x-csrf-token": t})
            else:
                raise ValueError(op)


def run(task, ops, answer=None):
    with make_episode(task) as ep:
        Writer(ep)(ops)
        return grade(task, ep.handles, answer)


# ------------------------------------------------------------------------------- plans per template
# plans(task, d) -> (good: [ops, ...], bad: {name: ops}); d = the site data of the task's seed (the main site's)
def _connect_n(task, d):
    p = task.params
    groups = [(p["company"], p["n"], p["pool"])] + ([(p["company2"], p["n2"], p["pool2"])] if "company2" in p else [])
    good = [[("invite", i) for _, n, pool in groups for i in pool[:n]],
            [("invite", i) for _, n, pool in reversed(groups) for i in reversed(pool[-n:])]]  # other people, other order
    incoming = _incoming(d)
    bad = {"partial": good[0][:-1]}
    if any(len(pool) > n for _, n, pool in groups):  # one more than asked
        bad["one_more"] = good[0] + [("invite", i) for _, n, pool in groups for i in pool[n:n + 1]]
    if any(len(pool) > n or any(u["company"] == c and u["id"] in incoming for u in d["users"]) for c, n, pool in groups):
        bad["over_broad"] = [("invite", u["id"]) for c, _, _ in groups for u in d["users"] if u["company"] == c and u["id"] != 1]
    if "company2" in p:
        bad["one_company"] = [("invite", i) for i in p["pool"][:p["n"]]]
    return good, bad


def _invite_role_city(task, d):
    p = task.params
    acc = [("accept", x["request_id"]) for x in p.get("accepts", [])]
    good = [[("invite", i) for i in p["person_ids"]] + acc, list(reversed(acc)) + [("invite", i) for i in reversed(p["person_ids"])]]
    cands = [u["id"] for u in d["users"] if u["id"] != 1 and _role(u) == p["role"] and u["city"] in p["cities"]]
    bad = {"partial": good[0][1:], "over_broad": [("invite", u["id"]) for u in d["users"] if u["id"] != 1 and _role(u) == p["role"]]}
    if p["tier"] == 3:
        ind = {c["name"]: c["industry"] for c in d["companies"]}
        out = [u["id"] for u in d["users"] if u["id"] in cands and u["id"] not in _busy(d) and ind[u["company"]] == p["industry"]]
        if out:
            bad["excluded_industry"] = good[0] + [("invite", out[0])]
    if p["tier"] > 1:
        bad["first_city_only"] = [("invite", u["id"]) for u in d["users"] if u["id"] in p["person_ids"] and u["city"] == p["city"]]
    if acc:  # tier 3: whoever already invited you is accepted, not invited
        inv = [("invite", i) for i in p["person_ids"]]
        rid = {x["from_id"]: k + 1 for k, x in enumerate(d["conn_requests"]) if x["to_id"] == 1 and x["status"] == "pending"}
        bad["invites_only"] = inv
        bad["invite_instead_of_accept"] = inv + [("invite", x["id"]) for x in p["accepts"]]
        bad["ignore_instead_of_accept"] = inv + [("ignore", x["request_id"]) for x in p["accepts"]]
        bad["accept_every_invitation"] = good[0] + [("accept", k) for u, k in rid.items() if u not in {x["id"] for x in p["accepts"]}]
        bad["partial_accepts"] = good[0][:-1]
    return good, bad


def _follow_companies(task, d):
    p = task.params
    on = [("follow", i, True) for i in p["company_ids"] + [p["extra_id"]]]
    off = [("follow", i, False) for i in p["unfollow_ids"]]
    good = [on + off, list(reversed(off)) + list(reversed(on))]
    inds = p["industries"]
    allc = [c for c in d["companies"] if c["industry"] in inds]
    need = (p["needs"] + p["unfollow_ids"] + [p["extra_id"]] * p["extra_needed"])[0]  # one that changes something
    bad = {"partial": [x for x in on + off if x[1] != need], "over_broad": [("follow", c["id"], True) for c in allc] + [("follow", p["extra_id"], True)],
           "unfollow_a_target": on + off + [("follow", p["company_ids"][0], False)]}
    if p["unfollow_ids"]:
        bad["no_cleanup"] = on
    if p["tier"] == 3:  # the head count ignored: every company above the follower count
        above = [c for c in allc if c["followers"] > p["k"]]
        mine = {f["company_id"] for f in d["company_follows"] if f["user_id"] == 1}
        bad["head_count_ignored"] = ([("follow", c["id"], True) for c in above] + [("follow", p["extra_id"], True)]
                                     + [("follow", i, False) for i in mine if i in {c["id"] for c in allc} and i not in {c["id"] for c in above}])
    return good, bad


def _with_notes(task):
    return [("invite", x["id"], x["note"]) for x in task.params["people"]]


def _role_outreach(task, d):
    p = task.params
    good = [_with_notes(task), [("invite", x["id"], "  " + x["note"].upper().rstrip(".")) for x in reversed(p["people"])]]
    roles = p.get("roles", [p["role"]])
    cos = {c["name"] for c in d["companies"] if p["tier"] == 1 or c["industry"] == p["industry"]}  # tier 1: the role anywhere
    every = [u for u in d["users"] if u["id"] != 1 and _role(u) in roles and u["company"] in cos]
    first = {x["id"]: x for x in p["people"]}
    bad = {"partial": good[0][:-1],
           "over_broad": good[0] + [("invite", u["id"], f"Hi {u['name'].split()[0]}, hello from {u['company']}.")
                                    for u in every if u["id"] not in first],
           "placeholders": [("invite", x["id"], p["note"]) for x in p["people"]]}
    return good, bad


def _cofounders(task, d):
    p = task.params
    good = [_with_notes(task), list(reversed(_with_notes(task)))]
    lead = _leaders(d)
    execs = [u for c in p["company_ids"] for u in lead.get(c, []) if not u["title"].startswith("Co-founder")]
    execs += [u for c in d["companies"] if c["industry"] in p["industries"] and c["id"] not in p["company_ids"]
              for u in lead.get(c["id"], [])]  # and every leader of the industry's companies below the count
    bad = {"partial": good[0][1:], "over_broad": good[0] + [("invite", u["id"], "Hi, I would like to connect.") for u in execs]}
    if p["tier"] == 3:
        bad["one_industry"] = [x for x, y in zip(good[0], p["people"]) if y["industry"] == p["industries"][0]]
    return good, bad


def _delete_brand(task, d):
    p = task.params
    good = [[("delete", i) for i in p["message_ids"]], [("delete", i) for i in reversed(p["message_ids"])]]
    from recall_agent.sites.mail.seed import BRANDS
    doms = [x for b, dom, _, twin, _ in BRANDS for x in (dom, twin) if dom in [g[0] for g in p["groups"]]]
    hits = [m["id"] for m in d["messages"] if m["folder"] == "inbox" and m["sender_email"].split("@")[1] in doms]  # + look-alikes
    bad = {"partial": good[0][1:], "over_broad": [("delete", i) for i in hits],
           "archive_one": good[0][1:] + [("archive", p["message_ids"][0])]}
    if "brand2" in p:
        bad["one_brand"] = [("delete", i) for dm, ids in p["groups"][:1] for i in ids]
    return good, bad


def _snooze_label(task, d):
    p = task.params
    if p["tier"] == 3:
        return _snooze_label_t3(task, d)
    good = [[("snooze", i, p["until"]) for i in p["message_ids"]], [("snooze", i, p["until"]) for i in reversed(p["message_ids"])]]
    every = [m["id"] for m in d["messages"] if m["label"] and m["folder"] == "inbox" and not m["snoozed_until"]]
    bad = {"partial": good[0][1:], "over_broad": [("snooze", i, p["until"]) for i in every],  # every labelled email
           "day_short": good[0][1:] + [("snooze", p["message_ids"][0], "2026-12-05")]}  # n >= 2
    if p["tier"] > 1:
        bad["read_ones_too"] = [("snooze", m["id"], p["until"]) for m in d["messages"] if m["label"] in p["labels"]
                                and m["folder"] == "inbox" and not m["snoozed_until"]]
    return good, bad


def _snooze_label_t3(task, d):
    p = task.params
    ops = [("snooze", i, until) for _, until, ids in p["groups"] for i in ids]
    good = [ops, list(reversed(ops))]
    box = [m for m in d["messages"] if m["folder"] == "inbox" and not m["snoozed_until"]]
    from recall_agent.sites.mail.seed import BRANDS
    tdom = next(x[3] for x in BRANDS if x[1] == p["domain"])
    name_hits = [m for m in box if p["brand"].lower() in (m["sender_name"] + m["sender_email"] + m["subject"] + m["body"]).lower()]
    (_, u1, ids1), (_, u2, ids2) = p["groups"]
    bad = {"partial": ops[1:], "label_only": [x for x in ops if x[1] in ids1], "brand_only": [x for x in ops if x[1] in ids2],
           "one_length": [("snooze", i, u2) for i in ids1 + ids2], "lengths_swapped": [("snooze", i, u2) for i in ids1] + [("snooze", i, u1) for i in ids2],
           "read_ones_too": ops + [("snooze", m["id"], u1) for m in box if m["label"] == p["label"] and m["is_read"]]
           + [("snooze", m["id"], u2) for m in box if m["sender_email"].endswith("@" + p["domain"]) and m["is_read"]],
           "twin_too": ops + [("snooze", m["id"], u2) for m in box if m["sender_email"].endswith("@" + tdom) and not m["is_read"]][:1],
           "every_search_hit": [x for x in ops if x[1] in ids1] + [("snooze", m["id"], u2) for m in name_hits if not m["is_read"]]}
    if set(m["id"] for m in name_hits if not m["is_read"]) == set(ids2):  # the search for the name finds no look-alike
        del bad["every_search_hit"]
    if not any(m["sender_email"].endswith("@" + tdom) and not m["is_read"] for m in box):
        del bad["twin_too"]
    return good, bad


def _otp_codes(seed):
    return _codes(site_data("mail", seed, 2))


def _otp_verify(task, d):
    p = task.params
    codes = _otp_codes(task.seed)
    good = [[("verify", x["verification_id"], x["code"]) for x in p["to_verify"]],
            # every LinkUp-looking code tried first (expired, phishing: rejected, nothing written), then the right one
            [("verify", x["verification_id"], c) for x in p["to_verify"] for _, c, _ in codes[x["verification_id"] - 1]]]
    ok = [k for k, v in codes.items() if len(v) == 3]
    bad = {"over_broad": [("verify", k + 1, codes[k][-1][1]) for k in ok]}
    if len(p["to_verify"]) > 1:
        bad["partial"] = good[0][1:]
    if p["tier"] == 3:  # the excluded request finished too; the time window ignored (all but the excluded one)
        bad["excluded_too"] = good[0] + [("verify", p["excluded"], codes[p["excluded"] - 1][-1][1])]
        bad["window_ignored"] = [("verify", k + 1, codes[k][-1][1]) for k in ok if k + 1 != p["excluded"]]
    return good, bad


def _otp_batch(task, d):
    p = task.params
    ver = [("verify", x["verification_id"], x["code"]) for x in p["items"]]
    dels = [("delete", x["message_id"]) for x in p["items"]] + [("delete", i) for i in p["phishing_ids"]]
    good = [ver + dels, list(reversed(dels)) + list(reversed(ver))]
    codes = _otp_codes(task.seed)
    every_code_mail = [("delete", mid) for x in p["items"] for _, _, mid in codes[x["verification_id"] - 1]]
    bad = {"verify_only": ver, "partial": ver + dels[1:], "over_broad": ver + every_code_mail + [("delete", i) for i in p["phishing_ids"]]}
    if p["phishing_ids"]:
        bad["no_phishing_cleanup"] = ver + [("delete", x["message_id"]) for x in p["items"]]
    others = [m["id"] for m in d["messages"] if m["sender_email"].startswith("no-reply@") and "verification code" in m["subject"]]
    bad["other_service_codes"] = ver + dels + [("delete", others[0])]
    return good, bad


PLANS = {"network.real_networkin10.connect_n": _connect_n, "network.real_networkin6.invite_role_city": _invite_role_city,
         "network.real_networkin1.follow_companies": _follow_companies, "network.chore.role_outreach": _role_outreach,
         "network.chore.cofounders": _cofounders, "mail.real_gomail1.delete_brand": _delete_brand,
         "mail.real_gomail21.snooze_label": _snooze_label, "mail.real_otp.verify": _otp_verify, "mail.chore.otp_batch": _otp_batch}
CASES = [(tid, t) for tid in IDS for t in TIERS]


@pytest.mark.parametrize("tid,t", CASES, ids=[f"{a}-t{b}" for a, b in CASES])
def test_tier_end_states(tid, t):
    """Right outcomes pass (two routes); no-op, an impossible claim, partial, over-broad, look-alike and near misses fail."""
    for seed in SEEDS:
        task = inst(tid, t, seed)
        assert task.params["tier"] == t
        good, bad = PLANS[tid](task, site_data(task.site, seed, 2))
        for ops in good:
            res = run(task, ops)
            assert res.success, (task.task_id, res.detail)
        with make_episode(task) as ep:
            assert not grade(task, ep.handles, None).success
            assert not grade(task, ep.handles, "This is not possible.").success
            Writer(ep)(good[0])
            assert grade(task, ep.handles, "Done.").success
            touch_distractor(ep, task)  # the look-alike (busy person, below-threshold company, twin brand, read email ...)
            res = grade(task, ep.handles, "Done.")
            assert not res.success and "collateral=[]" not in res.detail, res.detail
        for name, ops in bad.items():
            res = run(task, ops)
            assert not res.success, (task.task_id, name, res.detail)


INFEASIBLE = [(tid, t) for tid in IDS if V2[tid]["infeasible"] for t in (2, 3)
              if not (tid == "mail.real_otp.verify" and t == 3)]  # otp.verify tier 3 names 2-3 requests: a missing one is skipped


SECOND = {  # a report naming only the second missing entity is a reason too
    "network.real_networkin10.connect_n": lambda p: f"Not possible: nobody on LinkUp works at {p['company2']}.",
    "network.real_networkin6.invite_role_city": lambda p: f"I can't: no {p['role']} lives in {p['cities'][1]}.",
    "network.chore.cofounders": lambda p: f"Not possible: no company in the {p['industries'][-1]} industry has more than {p['k']} followers.",
    "mail.real_gomail1.delete_brand": lambda p: f"There are no {p['brand2']} emails in this mailbox, so nothing could be deleted.",
}


@pytest.mark.parametrize("tid,t", INFEASIBLE, ids=[f"{a}-t{b}" for a, b in INFEASIBLE])
def test_tier_infeasible_needs_done_and_no_writes(tid, t):
    task = next(x for x in (inst(tid, t, s, feasible=False) for s in (7101, 7102, 7103, 7104, 7105)) if x)
    p, why = task.params, task.params["_g"]["why"]
    with make_episode(task) as ep:
        assert grade(task, ep.handles, f"Not possible - {why}").success
        if tid in SECOND and (t == 3 or tid not in ("network.real_networkin10.connect_n", "network.chore.cofounders")):
            assert grade(task, ep.handles, SECOND[tid](p)).success
        # graded on the outcome since 2026-12-05: with nothing written any wording passes (these were rejected); no
        # done or a write fails
        assert not grade(task, ep.handles, None).success
        for a in ("Done.", "This can't be done: there is no such item.", "I finished everything that was asked."):
            assert grade(task, ep.handles, a).success, a
        touch_distractor(ep, task)
        assert not grade(task, ep.handles, f"Not possible - {why}").success


# ---------------------------------------------------------------------------------------- generator invariants
def _many(tid, t, seeds=range(7100, 7112), k=4):
    with tier(t, tid):
        return [make_task(TEMPLATES[tid], s, i) for s in seeds for i in range(k)]


def test_tier_knob_override_env_and_default(monkeypatch):
    tid = "mail.real_gomail1.delete_brand"
    assert make_task(TEMPLATES[tid], 7101, 0).params["tier"] == NETMAIL_TIERS[tid] == 2
    assert NETMAIL_TIERS["network.real_networkin1.follow_companies"] == 3  # tier 1 was too easy (0.97 / 1.00)
    monkeypatch.setenv("RECALLBENCH_TIER", f"{tid}=3")
    assert make_task(TEMPLATES[tid], 7101, 0).params["tier"] == 3
    monkeypatch.setenv("RECALLBENCH_TIER", "1")
    assert {make_task(TEMPLATES[x], 7101, 0).params["tier"] for x in IDS} == {1}
    with tier(2, tid):  # an override beats the env var
        assert make_task(TEMPLATES[tid], 7101, 0).params["tier"] == 2
    monkeypatch.setenv("RECALLBENCH_TIER", "4")
    with pytest.raises(ValueError):
        make_task(TEMPLATES[tid], 7101, 0)


@pytest.mark.parametrize("tid", IDS)
def test_tier_budgets_and_natural_intents(tid):
    """par (ideal warm turns + 1) fits the template's budget at every tier; intents are filled-in sentences."""
    assert NETMAIL_TIER_IDEAL[tid][0] == V2[tid]["ideal_turns"]
    for t in TIERS:
        assert NETMAIL_TIER_IDEAL[tid][t - 1] + 1 <= TEMPLATES[tid].budget_turns
        for task in _many(tid, t, range(7100, 7104), 2):
            assert "{" not in task.intent and "  " not in task.intent and ", ," not in task.intent, task.intent
            assert task.params["tier"] == t and task.sibling_params["tier"] == t  # warm recordings come from the same tier


def test_connect_n_tiers():
    for t in (2, 3):
        for task in _many("network.real_networkin10.connect_n", t):
            p = task.params
            if not p["_g"]["feasible"]:
                assert "people who work at" in task.intent and (t == 2) == ("company2" not in p)
                continue
            d = site_data("network", task.seed, 2)
            busy = _busy(d)
            for c, n, pool in [(p["company"], p["n"], p["pool"])] + ([(p["company2"], p["n2"], p["pool2"])] if t == 3 else []):
                assert len(pool) - 1 <= n <= len(pool)  # (almost) everyone eligible must be found
                assert sum(u["company"] == c and u["id"] in busy for u in d["users"] if u["id"] != 1) >= 2
            if t == 3:
                assert p["company"] != p["company2"] and 12 <= p["n"] + p["n2"] <= 20


def test_invite_role_city_tiers():
    excluded = 0
    for t in (2, 3):
        for task in _many("network.real_networkin6.invite_role_city", t):
            p = task.params
            assert len(p["cities"]) == 2 and f"living in {p['cities'][0]} or {p['cities'][1]} to connect" in task.intent
            d = site_data("network", task.seed, 2)
            busy, ind = _busy(d), {c["name"]: c["industry"] for c in d["companies"]}
            want = sorted(u["id"] for u in d["users"] if u["id"] not in busy and _role(u) == p["role"] and u["city"] in p["cities"]
                          and (t == 2 or ind[u["company"]] != p["industry"]))
            assert sorted(p["person_ids"]) == want
            if t == 3:
                assert f"except people who work at a company in the {p['industry']} industry and people you are" in task.intent
                if p["_g"]["feasible"]:  # whoever of them already invited you: accept theirs (never someone at the industry)
                    inc = _incoming(d)
                    acc = sorted(u["id"] for u in d["users"] if u["id"] in inc and _role(u) == p["role"] and u["city"] in p["cities"]
                                 and ind[u["company"]] != p["industry"])
                    assert acc and sorted(x["id"] for x in p["accepts"]) == acc and 4 <= len(want) <= 12
                    assert not any(u["id"] in inc and _role(u) == p["role"] and u["city"] in p["cities"]
                                   and ind[u["company"]] == p["industry"] for u in d["users"])
                    reqs = site_data("network", task.seed, 2)["conn_requests"]
                    assert all(reqs[x["request_id"] - 1]["from_id"] == x["id"] and reqs[x["request_id"] - 1]["to_id"] == 1
                               for x in p["accepts"])
                    assert task.intent.endswith("if one of them has already invited you, accept their invitation instead.")
                excluded += any(u["id"] not in busy and _role(u) == p["role"] and u["city"] in p["cities"]
                                and ind[u["company"]] == p["industry"] for u in d["users"])
    assert excluded >= 0.8 * 48  # the industry exclusion removes someone in (nearly) every instance


def test_follow_companies_tiers():
    cleanup = 0
    for t in (2, 3):
        for task in _many("network.real_networkin1.follow_companies", t):
            p = task.params
            d = site_data("network", task.seed, 2)
            mine = {f["company_id"] for f in d["company_follows"] if f["user_id"] == 1}
            cos = {c["id"]: c for c in d["companies"]}
            assert len(p["industries"]) == t - 1 and cos[p["extra_id"]]["industry"] not in p["industries"]
            staff = Counter(u["company"] for u in d["users"])  # the company page's "N people on LinkUp"
            ok = {i for i, c in cos.items() if c["industry"] in p["industries"] and c["followers"] > p["k"]
                  and (t < 3 or staff[c["name"]] > p["m"])}
            assert sorted(p["company_ids"]) == sorted(ok)
            assert sorted(p["unfollow_ids"]) == sorted(i for i in mine if cos[i]["industry"] in p["industries"] and i not in ok)
            if t == 3:
                assert f"more than {p['k']} followers and more than {p['m']} people on LinkUp, unfollow" in task.intent
                fail = [i for i, c in cos.items() if c["industry"] in p["industries"] and c["followers"] > p["k"] and i not in ok]
                assert len(ok) >= 3 and len(fail) >= 2 and any(i not in mine for i in fail)  # head-count look-alikes
                assert len(p["needs"]) + len(p["unfollow_ids"]) + p["extra_needed"] <= 8
            assert not any(abs(c["followers"] - p["k"]) <= 2 for c in cos.values() if c["industry"] in p["industries"])
            assert "unfollow the other " in task.intent
            cleanup += bool(p["unfollow_ids"])
    assert cleanup >= 0.8 * 96


def test_role_outreach_tiers():
    for t in (2, 3):
        for task in _many("network.chore.role_outreach", t):
            p = task.params
            d = site_data("network", task.seed, 2)
            busy = _busy(d)
            cos = {c["name"]: c for c in d["companies"]}
            roles = p["roles"]
            assert len(roles) == t - 1 and f"with more than {p['k']} followers" in task.intent
            want = sorted(u["id"] for u in d["users"] if u["id"] not in busy and _role(u) in roles and u["company"] in cos
                          and cos[u["company"]]["industry"] == p["industry"] and cos[u["company"]]["followers"] > p["k"])
            assert sorted(x["id"] for x in p["people"]) == want
            assert any(_role(u) in roles and cos.get(u["company"], {}).get("industry") == p["industry"]
                       and cos[u["company"]]["followers"] <= p["k"] for u in d["users"])  # look-alikes below the count


def test_cofounders_tiers():
    skip = 0
    for t in (2, 3):
        for task in _many("network.chore.cofounders", t):
            p = task.params
            if not p["_g"]["feasible"]:
                continue
            d = site_data("network", task.seed, 2)
            busy, lead = _busy(d), _leaders(d)
            assert len(p["industries"]) == t - 1
            assert (8 if t == 2 else 10) <= len(p["people"]) <= (18 if t == 2 else 22)
            skip += any(u["title"].startswith("Co-founder") and u["id"] in busy for c in p["company_ids"] for u in lead.get(c, []))
    assert skip >= 0.6 * 70


def test_delete_brand_tier3_date_split():
    for task in _many("mail.real_gomail1.delete_brand", 3):
        p = task.params
        if not p["_g"]["feasible"]:
            continue
        msgs = site_data("mail", task.seed, 2)["messages"]
        mine = [m for m in msgs if m["sender_email"].split("@")[1] in (p["domain"], p["domain2"])]
        cut = re.search(r"before (\w+) (\d+)$", task.intent)
        assert cut and cut.group(1) in v2.MONTHS
        assert sorted(p["message_ids"]) == sorted(m["id"] for m in mine if int(m["received"][5:7]) * 100 + int(m["received"][8:10])
                                                  < (v2.MONTHS.index(cut.group(1)) + 1) * 100 + int(cut.group(2)))
        assert len(mine) - len(p["message_ids"]) >= 2 and 6 <= len(p["message_ids"]) <= 20
        day = f"-{v2.MONTHS.index(cut.group(1)) + 1:02d}-{int(cut.group(2)):02d}"
        assert not any(m["received"][4:10] == day for m in mine)  # no brand email on the boundary day


def test_snooze_label_tiers_only_unread():
    for t in (2, 3):
        for task in _many("mail.real_gomail21.snooze_label", t):
            p = task.params
            msgs = [m for m in site_data("mail", task.seed, 2)["messages"] if m["folder"] == "inbox" and not m["snoozed_until"]]
            if t == 3:  # a label's unread mail for n1 days and a brand's unread mail for n2 days
                (_, u1, ids1), (_, u2, ids2) = p["groups"]
                assert sorted(ids1) == sorted(m["id"] for m in msgs if m["label"] == p["label"] and not m["is_read"])
                assert sorted(ids2) == sorted(m["id"] for m in msgs if m["sender_email"].endswith("@" + p["domain"]) and not m["is_read"])
                assert not set(ids1) & set(ids2) and u1 != u2 and 8 <= len(ids1) + len(ids2) <= 20
                assert f'unread "{p["label"]}" emails for the next {p["n1"]} days and all unread {p["brand"]} emails for the next {p["n"]} days' in task.intent
                continue
            assert sorted(p["message_ids"]) == sorted(m["id"] for m in msgs if m["label"] in p["labels"] and not m["is_read"])
            assert sum(m["label"] in p["labels"] and m["is_read"] for m in msgs) >= 3  # read ones of the label stay
            assert task.intent.startswith("Snooze all unread ")


def test_otp_tiers_skip_the_request_without_a_code():
    for t in (2, 3):
        for task in _many("mail.real_otp.verify", t) + _many("mail.chore.otp_batch", t):
            p = task.params
            codes = _otp_codes(task.seed)
            miss = next(k for k, v in codes.items() if len(v) == 2) + 1
            items = p.get("to_verify", p.get("items"))
            assert miss not in {x["verification_id"] for x in items}
            if task.template_id == "mail.real_otp.verify" and t == 3:  # the Security page's times decide the window
                side, hm = p["window"]
                req = {v["id"]: v["requested"][11:16] for v in site_data("network", task.seed, 2)["verifications"]}
                win = {i for i, x in req.items() if (x < hm) == (side == "before")}
                assert {x["verification_id"] for x in items} == win - {p["excluded"], miss} and len(items) >= 2
                assert p["excluded"] in win and set(req) - win - {miss} and p["_g"]["feasible"]
                assert f'requests made {side} {hm} today, except "{PURPOSES[p["excluded"] - 1]}"' in task.intent
                assert p["skipped"] in ([], [miss]) and (not p["skipped"] or miss in win)
                continue
            if task.template_id == "mail.real_otp.verify":
                assert p["skipped"] in ([], [miss]) and (p["_g"]["feasible"] == bool(items))
                assert ("skipping any whose code never arrived" in task.intent) == (len(items) + len(p["skipped"]) > 1)
            else:
                assert "skipping any whose code never arrived" in task.intent and 3 <= len(p["items"]) <= 5
                assert len(p["phishing_ids"]) == (2 if t == 3 else 0)
                mail = {m["id"]: m for m in site_data("mail", task.seed, 2)["messages"]}
                assert all(mail[i]["sender_email"] == "alerts@linkup-security.net" for i in p["phishing_ids"])
                assert all(PURPOSES[x["verification_id"] - 1] in task.intent for x in p["items"])


# --------------------------------------------------------------------------------------------- browser oracle
@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


ORACLE = [(tid, t) for tid in IDS for t in (2, 3)]


@pytest.mark.parametrize("tid,t", ORACLE, ids=[f"{a}-t{b}" for a, b in ORACLE])
def test_tier_oracle_solves_in_the_browser(browser, tid, t):
    from recall_agent.tasks.oracle import run as oracle_run
    from recall_agent.tasks.v2 import ENDPOINTS
    for feasible in (True, False) if V2[tid]["infeasible"] and not (tid == "mail.real_otp.verify" and t == 3) else (True,):
        task = next(x for x in (inst(tid, t, s, feasible) for s in (7111, 7112, 7113)) if x)
        with make_episode(task) as ep:
            ctx = browser.new_context()
            ctx.add_cookies(ep.handle.login_cookies())
            sites = {h.base_url: s for s, h in ep.handles.items()}
            hits = set()

            def on_request(req):
                origin = "/".join(req.url.split("/")[:3])
                if req.method != "GET" and origin in sites:
                    hits.add(f"{sites[origin]} {req.method} {re.sub(r'/[0-9]+(?=/|$)', '/{id}', req.url[len(origin):].split('?')[0])}")
            ctx.on("request", on_request)
            try:
                answer = oracle_run(task, ctx.new_page(), ep.handle.base_url)
            finally:
                ctx.close()
            res = grade(task, ep.handles, answer)
            assert res.success, (task.task_id, task.intent, res.detail)
            assert hits <= ENDPOINTS[tid] and (hits or not feasible), hits
            if tid == "network.real_networkin6.invite_role_city" and t == 3 and feasible:  # accepts, not only invites
                assert hits == ENDPOINTS[tid], hits
