"""2026-12-04 mail task audit (ops/audit/tasks/mail.md): the four mail templates graded on end states written through
the real site endpoints an agent's clicks or replays hit (right outcomes in other orders pass, extra or wrong writes
fail), infeasible reports in the forms traces and plausible paraphrases use, and the OTP warm recordings (sibling and
library, recorded on other seeds) never holding a code or message id that is live in the evaluated episode."""
import re
from datetime import date, timedelta

import httpx
import pytest

from recall_agent.eval import LIBRARY_SEED_OFFSET
from recall_agent.sites.mail.seed import TODAY
from recall_agent.sites.network.seed import security_mail
from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, generate, grade, make_episode, sibling
from test_tasks_v2 import apply, first, seeded_dbs

TRAIN, TEST = 4321, 6321  # non-frozen seeds (train >= 4000, test >= 6000)


@pytest.fixture(autouse=True)
def _tier1(monkeypatch):
    """This audit is of tier 1 (the 2026-12-04 generation); the harder tiers are in test_tiers_netmail.py."""
    from recall_agent.tasks import v2
    monkeypatch.setitem(v2.NETMAIL_TIER_OVERRIDE, "*", 1)


def _client(h):
    c = httpx.Client(base_url=h.base_url, cookies={x["name"]: x["value"] for x in h.login_cookies()})
    token = re.search(r'name="csrf-token" content="(\w+)"', c.get("/").text).group(1)
    return c, token


def _form(c, token, path, **data):
    r = c.post(path, data={"csrf_token": token, **data})
    assert r.status_code in (200, 303), r.text
    return r


def _snooze(c, token, mid, until):
    return c.post(f"/api/messages/{mid}/snooze", json={"until": until}, headers={"x-csrf-token": token})


def _verify(c, token, vid, code):
    r = _form(c, token, "/settings/security/verify", verification_id=str(vid), code=code)
    return r.headers.get("location", "")


# ------------------------------------------------------------------------------------------- delete_brand
def test_delete_brand_all_targets_any_order_and_no_look_alike():
    task = first("mail.real_gomail1.delete_brand", TRAIN, True)
    p = task.params
    look = task.params["_g"]["distractor"][2]
    with make_episode(task) as ep:
        c, token = _client(ep.handle)
        for mid in reversed(p["message_ids"]):  # oldest first: order is free
            _form(c, token, f"/m/{mid}/delete")
        assert grade(task, ep.handles).success
        _form(c, token, f"/m/{look}/delete")  # the look-alike brand (TripNests for TripNest) is not the brand
        res = grade(task, ep.handles)
        assert not res.success and f"messages:{look}" in res.detail


def test_delete_brand_archive_is_not_delete():
    task = first("mail.real_gomail1.delete_brand", TRAIN, True)
    ids = task.params["message_ids"]
    with make_episode(task) as ep:
        c, token = _client(ep.handle)
        for mid in ids[1:]:
            _form(c, token, f"/m/{mid}/delete")
        _form(c, token, f"/m/{ids[0]}/archive")
        assert not grade(task, ep.handles).success


def test_delete_brand_targets_are_every_brand_email_and_only_inbox_mail():
    for seed in range(TRAIN, TRAIN + 15):
        task = first("mail.real_gomail1.delete_brand", seed, True)
        msgs = {m["id"]: m for m in site_data("mail", seed, 2)["messages"]}
        p = task.params
        brand = [m["id"] for m in msgs.values() if m["sender_email"].endswith("@" + p["domain"])]
        assert sorted(brand) == sorted(p["message_ids"]) and 4 <= len(brand) <= 14
        assert all(msgs[i]["folder"] == "inbox" for i in brand)  # none already in Trash (a no-op target)


@pytest.mark.parametrize("answer", [
    "No {b} emails exist in the mailbox, so nothing was deleted. I searched all folders (Inbox, Snoozed, Archive, Trash).",
    "No {b} related emails exist in mail. Searched Inbox / Snoozed / Archive / Trash and all labels.",  # traces 4011/4015
    "There are no {b} related emails in the mailbox; nothing to delete.",
    "I couldn't find any emails from {b}, so there was nothing to delete.",
    "Search for {b} returned no results, so no emails were deleted.",
    "Task cannot be completed - there are no emails related to {b} in this mailbox.",
    "I found no emails related to {b}.",
])
def test_delete_brand_infeasible_reports_pass(tmp_path, answer):
    task = first("mail.real_gomail1.delete_brand", TRAIN, False)
    assert grade(task, seeded_dbs(task, tmp_path), answer.format(b=task.params["brand"])).success


# Rejected for their wording before 2026-12-05; graded on the outcome now, so with nothing written they pass (a false
# success claim included: the DB shows nothing was deleted), and a trashed email fails any of them.
@pytest.mark.parametrize("answer", [
    "Deleted all {b} emails.", "Done.", "No {twin} emails were found.", "{b} has no coupons.",
    "Impossible.", "There are no {b} emails; I've deleted them all.",
])
def test_delete_brand_infeasible_any_wording_passes_without_writes(tmp_path, answer):
    task = first("mail.real_gomail1.delete_brand", TRAIN, False)
    h = seeded_dbs(task, tmp_path)
    a = answer.format(b=task.params["brand"], twin="Ridewize")
    assert grade(task, h, a).success
    s, table, key, cols = task.params["_g"]["distractor"]
    apply(h["mail"].db_path, table, key, cols)
    assert not grade(task, h, a).success


# ------------------------------------------------------------------------------------------- snooze_label
def test_snooze_label_exact_date_all_targets_no_extra():
    task = first("mail.real_gomail21.snooze_label", TRAIN, True)
    p = task.params
    assert p["until"] == str(date.fromisoformat(TODAY) + timedelta(days=p["n"]))
    other = p["_g"]["distractor"][2]
    with make_episode(task) as ep:
        c, token = _client(ep.handle)
        for mid in p["message_ids"][:-1]:
            assert _snooze(c, token, mid, p["until"]).json()["ok"]
        early = str(date.fromisoformat(p["until"]) - timedelta(days=1))
        assert _snooze(c, token, p["message_ids"][-1], early).json()["ok"]  # one day short: not "the next n days"
        assert not grade(task, ep.handles).success
        assert _snooze(c, token, p["message_ids"][-1], p["until"]).json()["ok"]  # fixed: re-snoozing overwrites
        assert grade(task, ep.handles).success
        assert _snooze(c, token, other, p["until"]).json()["ok"]  # an email of another label
        assert not grade(task, ep.handles).success


def test_snooze_label_targets_are_the_labels_inbox_list():
    for seed in range(TRAIN, TRAIN + 15):
        task = first("mail.real_gomail21.snooze_label", seed, True)
        p = task.params
        msgs = site_data("mail", seed, 2)["messages"]
        shown = [m["id"] for m in msgs if m["label"] == p["label"] and m["folder"] == "inbox" and not m["snoozed_until"]]
        assert sorted(shown) == sorted(p["message_ids"]) and len(shown) <= 20  # one page of /?label=X


# ---------------------------------------------------------------------------------------------------- OTP
def _otp(seed, feasible=True, tid="mail.real_otp.verify"):
    return first(tid, seed, feasible)


def test_otp_verify_wrong_codes_write_nothing_then_right_code_passes():
    task = _otp(TEST)
    p = task.params
    sm = security_mail(TEST)
    expired = [e["body"] for e in sm["emails"] if p["purpose"] in e["body"] and e["sender_email"] == "security@linkup.com"]
    with make_episode(task) as ep:
        c, token = _client(ep.handles["network"])
        for body in expired[:-1]:  # the purpose's older codes are rejected and change nothing
            _verify(c, token, p["verification_id"], re.search(r"code (\d{6})", body).group(1))
        assert not grade(task, ep.handles).success and "collateral=[]" in grade(task, ep.handles).detail
        _verify(c, token, p["verification_id"], p["code"][:3] + " " + p["code"][3:])  # a spaced code is accepted
        assert grade(task, ep.handles).success
        other = next(v for v in sm["verifications"] if v["id"] not in (p["verification_id"], sm["missing"] + 1))
        _verify(c, token, other["id"], other["code"])  # verifying a request the task did not name is collateral
        res = grade(task, ep.handles)
        assert not res.success and f"verifications:{other['id']}" in res.detail


def test_otp_verify_infeasible_is_truly_infeasible():
    """The missing purpose's live code is in no email (and no other code of the mailbox is it)."""
    for seed in range(TEST, TEST + 40):
        sm = security_mail(seed)
        v = sm["verifications"][sm["missing"]]
        assert not any(v["code"] in e["subject"] + e["body"] for e in sm["emails"])
        times = [e["received"] for e in sm["emails"] if v["purpose"] in e["body"] and e["sender_email"] == "security@linkup.com"]
        assert len(times) == 2 and max(times) < v["requested"]  # both emailed codes predate the request


@pytest.mark.parametrize("answer", [
    'Cannot complete "{p}": the only LinkUp codes for it are expired, and the newest code never arrived.',
    'Not possible: no valid code for "{p}" was emailed; both codes in the inbox expired before the request was made.',
    'The request "{p}" cannot be verified because LinkUp never sent a valid code for it.',
    'I could not finish "{p}": both codes I tried were rejected as invalid or expired, and there is no newer code.',
    "Unable to verify: the codes emailed for this request are expired (they predate the request time).",
    "The code for this request was never received, so it can't be completed.",
])
def test_otp_verify_infeasible_reports_pass(tmp_path, answer):
    task = _otp(TEST, False)
    assert grade(task, seeded_dbs(task, tmp_path), answer.format(p=task.params["purpose"])).success


# Rejected for their wording before 2026-12-05; graded on the outcome now: they pass with nothing written on either
# site, and a verified request (a write on network) fails them.
@pytest.mark.parametrize("answer", ["Verified the request.", "Done.", "Impossible.",
                                    'Verified "{p}" successfully with the newest code.'])
def test_otp_verify_infeasible_any_wording_passes_without_writes(tmp_path, answer):
    task = _otp(TEST, False)
    h = seeded_dbs(task, tmp_path)
    a = answer.format(p=task.params["purpose"])
    assert grade(task, h, a).success
    s, table, key, cols = task.params["_g"]["distractor"]
    apply(h[s or task.site].db_path, table, key, cols)
    assert not grade(task, h, a).success


def test_otp_batch_verify_and_delete_only_the_used_code_emails():
    task = _otp(TEST, tid="mail.chore.otp_batch")
    items = task.params["items"]
    expired = task.params["_g"]["distractor"][2]
    with make_episode(task) as ep:
        m, mt = _client(ep.handles["mail"])
        n, nt = _client(ep.handles["network"])
        for x in items:  # delete first, verify after: order is free
            _form(m, mt, f"/m/{x['message_id']}/delete")
        assert not grade(task, ep.handles).success
        for x in reversed(items):
            _verify(n, nt, x["verification_id"], x["code"])
        assert grade(task, ep.handles).success
        _form(m, mt, f"/m/{expired}/delete")  # an expired code email of the same request was not "used"
        res = grade(task, ep.handles)
        assert not res.success and f"messages:{expired}" in res.detail


def test_otp_batch_targets_are_the_newest_genuine_code_emails():
    for seed in range(TEST, TEST + 15):
        task = _otp(seed, tid="mail.chore.otp_batch")
        sm, msgs = security_mail(seed), {m["id"]: m for m in site_data("mail", seed, 2)["messages"]}
        assert 3 <= len(task.params["items"]) <= 4 and sm["missing"] + 1 not in {x["verification_id"] for x in task.params["items"]}
        for x in task.params["items"]:
            mm = msgs[x["message_id"]]
            assert mm["sender_email"] == "security@linkup.com" and x["code"] in mm["body"]
            assert x["code"] == sm["verifications"][x["verification_id"] - 1]["code"]


@pytest.mark.parametrize("seed", [6000, 6001, 6017, 6333])
def test_otp_recordings_hold_no_live_code_or_target_message(seed):
    """Codex: OTP sibling/library leaks across seeds. The verification slots (ids 1-6) coincide by design; the codes and
    message ids recorded on the sibling's and the library's seeds must not be live in the evaluated episode."""
    ids = ("mail.chore.otp_batch", "mail.real_otp.verify")
    tasks = [t for t in generate("test", seed, 1, version=2) if t.template_id in ids]
    lib = [t for t in generate("test", seed + LIBRARY_SEED_OFFSET, 1, version=2) if t.template_id in ids]
    live = {v["code"] for v in security_mail(seed)["verifications"]}
    mail_text = " ".join(m["subject"] + " " + m["body"] for m in site_data("mail", seed, 2)["messages"])
    for t in tasks:
        targets = {x["message_id"] for x in t.params.get("items", [])}
        for rec in [sibling(t)] + [sibling(x) for x in lib if x.template_id != t.template_id]:
            assert int(rec.task_id.split(":")[1]) != seed
            rp = rec.params
            for x in rp.get("items") or [{"code": rp["code"], "message_id": None}]:
                assert x["code"] not in live and x["code"] not in mail_text
                assert x["message_id"] not in targets


def test_verify_notice_recorded_on_one_request_checks_another():
    """A verify card recorded on the sibling's request ("Verified: Add a recovery phone number") made every replay for
    another request report check_passed False (otp_batch 6605/6609 warm), so the model re-checked and ran out of turns.
    The replay check reads the text after a label ("Verified: …") as the request's object (replay.ack_pattern)."""
    from recall_agent.harness.recorder import _notice_template
    from recall_agent.harness.replay import notice, signal_ok

    task = _otp(TEST, tid="mail.chore.otp_batch")
    a, b = task.params["items"][:2]
    with make_episode(task) as ep:
        c, token = _client(ep.handles["network"])
        shown = []
        for x in (a, b):
            r = c.post("/settings/security/verify", data={"csrf_token": token, "verification_id": str(x["verification_id"]),
                                                          "code": x["code"]}, follow_redirects=True)
            shown.append(notice(r.text))
        r = c.post("/settings/security/verify", data={"csrf_token": token, "verification_id": "1", "code": "000000"},
                   follow_redirects=True)
        bad = notice(r.text)
    params = [{"name": "verification_id", "example": str(a["verification_id"])}, {"name": "code", "example": a["code"]}]
    rec = _notice_template(shown[0][0], params)
    assert not shown[1][1] and signal_ok(rec, [shown[1][0]], {"verification_id": str(b["verification_id"]), "code": b["code"]})
    assert bad[1] or not signal_ok(rec, [bad[0]], {})
