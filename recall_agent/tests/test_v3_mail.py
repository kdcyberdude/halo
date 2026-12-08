"""v3 mail hard candidates (ops/audit/tasks/v3-mail.md): the oracle's browser run passes on 5 instances x 2 seeds of
every template and only hits the declared endpoints; the goal state written straight into the DB passes, and these
fail: doing nothing, partial work, the goal plus the distractor (look-alike / over-broad), the sibling's goal replayed
on this DB (verbatim replay of the warm card), and wrong answers (retrieve). Budgets cover 2x the browser-only plan."""
import re
import shutil
import sqlite3
from types import SimpleNamespace

import pytest

from recall_agent.sites.server import site_data, template_db
from recall_agent.tasks import TEMPLATES, make_episode
from recall_agent.tasks.generate import make_task
from recall_agent.tasks.oracle import ORACLES
from recall_agent.tasks.v3.mail import MAIL_V3, MAIL_V3_IDS, grade_v3
from recall_agent.tasks.v2 import ENDPOINTS, V2

SEEDS = (7101, 7102)
N = 5


def inst(tid, seed, i):
    return make_task(TEMPLATES[tid], seed, i)


def fresh(task, tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{task.task_id.replace(':', '_')}.db"
    shutil.copy(template_db("mail", task.seed, 3), path)
    return {"mail": SimpleNamespace(db_path=str(path))}


def _pk(c, table):
    return [r[1] for r in sorted(c.execute(f"PRAGMA table_info({table})"), key=lambda r: r[5]) if r[5]]


def write_row(c, table, key, cols):
    pk = _pk(c, table)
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


def _val(v):
    if isinstance(v, dict) and "$any" in v:
        return v["$any"][0]
    if isinstance(v, dict) and "$in" in v:
        return v["$in"][0]
    return v


def apply_goal(db, g, skip=0, extra=()):
    """Write the goal's end state (minus the last `skip` wanted items) as an agent's requests would."""
    c = sqlite3.connect(db)
    items = [("w", x) for x in g["want"]] + [("a", x) for x in g["adds"]]
    items = items[:len(items) - skip]
    new, used = {}, {}
    for kind, x in items:
        if kind == "w":
            _, tb, k, cols = x
            write_row(c, tb, k, None if cols is None else {a: _val(b) for a, b in cols.items()})
        else:
            _, tb, match = x
            row = {}
            for col, v in match.items():
                if isinstance(v, str) and v.startswith("@new:"):
                    t2 = v[5:]
                    ids = new.get(t2, [])
                    n = used.get((tb, t2), 0)
                    row[col] = ids[n % len(ids)] if ids else 999998
                    used[(tb, t2)] = n + 1
                else:
                    row[col] = _val(v)
            pk = _pk(c, tb)
            if len(pk) == 1 and pk[0] not in row:
                cur = c.execute(f"INSERT INTO {tb}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
                new.setdefault(tb, []).append(cur.lastrowid)
            else:
                c.execute(f"INSERT OR IGNORE INTO {tb}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
    for site, tb, k, cols in extra:
        write_row(c, tb, k, cols)
    c.commit()
    c.close()


# ------------------------------------------------------------------------------------------- registry/budget
def test_registry_split_and_budgets():
    assert len(MAIL_V3_IDS) == 16 and not set(MAIL_V3_IDS) & set(V2)
    split = {t: TEMPLATES[t].split for t in MAIL_V3_IDS}
    assert sum(v == "test" for v in split.values()) == 6
    for tid in MAIL_V3_IDS:
        assert tid in ENDPOINTS and MAIL_V3[tid]["ideal_turns"] and TEMPLATES[tid].version == 3
        for seed in SEEDS + (7103, 7104):
            for i in range(3):
                t = inst(tid, seed, i)
                writes = sum(1 for s in ORACLES[tid](t.params) if s[0] in ("ok", "api"))
                assert TEMPLATES[tid].budget_turns >= 2 * (MAIL_V3[tid]["reads"] + writes + 1), (tid, seed, i, writes)


def test_v2_mail_data_untouched():
    d2, d3 = site_data("mail", 7101, 2), site_data("mail", 7101, 3)
    assert d2["site_meta"] == [{"version": 2}] and "ulabels" not in d2 and len(d3["messages"]) > 3 * len(d2["messages"])
    assert {"thread_id", "to_addr"} & set(d2["messages"][0]) == set()


# --------------------------------------------------------------------------------------------- DB bypasses
CASES = [(tid, seed, i) for tid in MAIL_V3_IDS for seed in SEEDS for i in range(N)]


@pytest.mark.parametrize("tid,seed,i", CASES, ids=[f"{a}-{b}-{c}" for a, b, c in CASES])
def test_goal_passes_and_bypasses_fail(tmp_path, tid, seed, i):
    task = inst(tid, seed, i)
    g = task.params["_g"]
    if TEMPLATES[tid].kind == "retrieve":
        h = fresh(task, tmp_path)
        ans = g["answer"]
        assert grade_v3(task, h, f"${ans:.2f}", True).success
        assert grade_v3(task, h, f"The total is {ans:.2f} dollars.", True).success
        for wrong in {task.params["gross"], task.params["by_email_date"], round(ans + 1, 2)} - {ans}:
            assert not grade_v3(task, h, f"${wrong:.2f}", True).success, wrong
        assert not grade_v3(task, h, None, True).success
        return
    h = fresh(task, tmp_path)
    assert not grade_v3(task, h, None, True).success  # doing nothing
    apply_goal(h["mail"].db_path, g)
    res = grade_v3(task, h, None, True)
    assert res.success, res.detail
    # partial
    h = fresh(task, tmp_path / "p")
    apply_goal(h["mail"].db_path, g, skip=1)
    assert not grade_v3(task, h, None, True).success
    # the goal plus the look-alike / over-broad write
    h = fresh(task, tmp_path / "d")
    apply_goal(h["mail"].db_path, g, extra=[g["distractor"]])
    res = grade_v3(task, h, None, True)
    assert not res.success, res.detail  # collateral, or a wanted row overwritten (a wrong date, cancel vs move)
    # the warm card's goal (sibling instance, another seed) replayed on this DB
    h = fresh(task, tmp_path / "s")
    apply_goal(h["mail"].db_path, task.sibling_params["_g"])
    assert not grade_v3(task, h, None, True).success


# --------------------------------------------------------------------------------------------- browser
@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


def _oracle(browser, ep, task):
    from recall_agent.tasks.oracle import run
    ctx = browser.new_context()
    ctx.add_cookies(ep.handle.login_cookies())
    origin, hits = ep.handle.base_url, set()

    def on_request(req):
        if req.method != "GET" and req.url.startswith(origin):
            hits.add("mail " + req.method + " " + re.sub(r"/\d+(?=/|$)", "/{id}", req.url[len(origin):].split("?")[0]))
    ctx.on("request", on_request)
    try:
        return run(task, ctx.new_page(), origin), hits
    finally:
        ctx.close()


@pytest.mark.parametrize("tid,seed,i", CASES, ids=[f"{a}-{b}-{c}" for a, b, c in CASES])
def test_oracle_in_browser(browser, tid, seed, i):
    task = inst(tid, seed, i)
    with make_episode(task) as ep:
        answer, hits = _oracle(browser, ep, task)
        res = grade_v3(task, ep.handles, answer, True)
        assert res.success, f"{task.intent} -> {res.detail}"
        assert hits <= ENDPOINTS[tid], hits
        if task.params["_g"]["distractor"]:
            site, tb, k, cols = task.params["_g"]["distractor"]
            c = sqlite3.connect(ep.handle.db_path)
            write_row(c, tb, k, cols)
            c.commit()
            c.close()
            assert not grade_v3(task, ep.handles, answer, True).success


# ------------------------------------------------------------------------------------------- audit fixes (Dec 5)
@pytest.mark.parametrize("seed", SEEDS)
def test_phishing_linkup_scam_allowed_not_required(tmp_path, seed):
    """LinkUp's "reply with your password" mail has no link: reporting/blocking it is allowed, not required."""
    task = inst("mail.v3.phishing", seed, 0)
    g = task.params["_g"]
    d = site_data("mail", seed, 3)
    lk = [m["id"] for m in d["messages"] if m["sender_email"] == "alerts@linkup-security.net" and m["folder"] not in ("trash", "spam")]
    assert lk
    h = fresh(task, tmp_path)
    apply_goal(h["mail"].db_path, g, extra=[[None, "messages", i, {"folder": "spam", "reported": "phishing"}] for i in lk]
               + [[None, "blocked", 999990, {"email": "alerts@linkup-security.net"}]])
    res = grade_v3(task, h, None, True)
    assert res.success, res.detail


def test_rsvp_prefers_rich_threads():
    """rsvp_group (audit, scaled Dec 6): instances use a company-wide thread: >= 20 going, >= 6 of them new contacts."""
    for seed in SEEDS + (7400, 7401):
        t = inst("mail.v3.rsvp_group", seed, 0)
        assert len(t.params["member_ids"]) >= 20 and len(t.params["new"]) >= 6, (seed, t.params["member_ids"], t.params["new"])


# ------------------------------------------------------------------------------------------- scale-up (Dec 6)
@pytest.mark.parametrize("seed", SEEDS + (7400,))
def test_scale_keeps_earlier_v3_rows(seed):
    """The scale-up rows (seed._scale_v3, own RNG) are appended: every earlier v3 row keeps its id and values, the seeded
    filters only gain the new mail they match, and no new mail comes from @mailbox.io (cross.v3.connect_mail_friends)."""
    import copy
    from recall_agent.sites.mail import seed as S
    base = S.build(seed)
    new = S.extend_v3(seed, copy.deepcopy(base))
    orig = S._scale_v3
    S._scale_v3 = lambda seed, x: None
    try:
        old = S.extend_v3(seed, copy.deepcopy(base))
    finally:
        S._scale_v3 = orig
    old_ids = {m["id"] for m in old["messages"]}
    for k in old:
        if k == "filters":
            for a, b in zip(old[k], new[k]):
                assert {**a, "matched": ""} == {**b, "matched": ""} and b["matched"].startswith(a["matched"])
        elif k == "msg_labels":
            assert [x for x in new[k] if x["message_id"] in old_ids] == old[k]
        else:
            assert new[k][:len(old[k])] == old[k], k
    me = new["users"][0]["email"]  # my own address is a mailbox.io one: my sent replies are not "emailed me"
    assert not [m for m in new["messages"] if m["id"] not in old_ids and m["sender_email"].endswith("@mailbox.io")
                and m["sender_email"] != me]


SCALE = {"mail.v3.retention_cleanup": (60, 170, lambda p: len(p["message_ids"])),
         "mail.v3.unsubscribe_stale": (8, 14, lambda p: len(p["plan"])),
         "mail.v3.phishing": (15, 30, lambda p: len(p["plan"])),
         "mail.v3.star_unanswered": (15, 40, lambda p: len(p["message_ids"])),
         "mail.v3.reply_all_threads": (12, 25, lambda p: len(p["targets"])),
         "mail.v3.bill_snooze": (15, 30, lambda p: len(p["plan"])),
         "mail.v3.newsletter_purge": (35, 80, lambda p: sum(len(ids) for _, _, ids in p["plan"])),
         "mail.v3.forward_invoices": (15, 30, lambda p: len(p["message_ids"])),
         "mail.v3.rsvp_group": (20, 45, lambda p: len(p["member_ids"])),
         "mail.v3.birthday_emails": (12, 25, lambda p: len(p["plan"])),
         "mail.v3.ride_spend": (20, 70, lambda p: len(p["trips"]))}


@pytest.mark.parametrize("tid", sorted(SCALE))
def test_scaled_target_counts(tid):
    """Pool templates act on ~3x the items they did before the scale-up (ops/audit/tasks/v3-scale-mail.md)."""
    lo, hi, n = SCALE[tid]
    for seed in SEEDS + (7103, 7104, 7400, 7401):
        for i in range(3):
            got = n(inst(tid, seed, i).params)
            assert lo <= got <= hi, (tid, seed, i, got)
