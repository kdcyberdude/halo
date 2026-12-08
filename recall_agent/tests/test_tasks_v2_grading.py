"""RecallBench v2 generation and grading fixes (2026-12-04 reviews): warm siblings on another seed never share the
evaluated goal, codes, messages or answers; dedup by canonical goal with reported shortfalls; nothing-to-do instances
graded on the outcome (done, no write; any wording); one asserted number; whole-list set answers; like/dislike in one split; benchmark revision; connect
wording, neutral votes, reworded intents, line breaks, cents, infeasible look-alikes, par and episode ends. No browser."""
import sqlite3
import warnings
from dataclasses import replace
from decimal import Decimal

import pytest

from recall_agent.sites.server import site_data
from recall_agent.tasks import TEMPLATES, generate, grade, make_episode
from recall_agent.tasks import BENCH_REV, sibling
from recall_agent.tasks.generate import (SIBLING_SEED_OFFSET, ShortfallWarning, canonical_goal, generate_with_shortfalls,
                                         goal_targets, intent_fields, make_task, sibling_seed)
from recall_agent.harness.pi_agent import done_answer
from recall_agent.tasks import v2
from recall_agent.tasks.v2 import (BOOKKEEPING_TABLES, V2, _busy, _near, asserted_number, empty_answer_ok, number_answer_ok,
                                   set_answer_ok)
from test_tasks_v2 import apply, first, seeded_dbs

V2_IDS = sorted(V2)
SEEDS = range(1, 21)
# The sibling (on another seed) names a row id of the task only where that is inherent: the one bio row, the six
# verification requests every seed has (otp_batch takes 3-4), new posts in forums from a pool of 12, subscriptions,
# follow_companies at tier 3 (10-20 follow rows of the same 60 company ids every seed has), star_top at tiers 2-3
# (star rows: nested top-k cuts of one ranked list of the same 44 project ids).
OVERLAP_OK = {"forum.wa6.bio", "mail.chore.otp_batch", "forum.wa19.post_in_forums", "forum.wa4.subscribe_from_post",
              "network.real_networkin1.follow_companies", "forge.wa354.star_top"}
FROZEN_TEST_SEEDS = (1001, 1002, 1003)  # runs/recallbench_v2_freeze.json, 5 per template


# ------------------------------------------------------------------------------------------------ 1. sibling leak
def test_sibling_never_shares_the_goal_and_avoids_targets():
    overlap = {}
    for tid in V2_IDS:
        t = TEMPLATES[tid]
        for seed in SEEDS:
            for i in range(5):
                try:
                    task = make_task(t, seed, i)
                except (IndexError, RuntimeError):
                    continue
                f = intent_fields(t)
                assert canonical_goal(task.sibling_params, f) != canonical_goal(task.params, f), task.task_id
                if goal_targets(task.sibling_params) & goal_targets(task.params):
                    overlap[tid] = overlap.get(tid, 0) + 1
    assert set(overlap) <= OVERLAP_OK, {k: v for k, v in overlap.items() if k not in OVERLAP_OK}


def test_otp_batch_sibling_is_not_the_same_requests_reordered():
    """Codex #1: mail.chore.otp_batch:1002:4's sibling asked for the same four verifications in another order."""
    task = make_task(TEMPLATES["mail.chore.otp_batch"], 1002, 4)
    ids = {x["verification_id"] for x in task.params["items"]}
    assert {x["verification_id"] for x in task.sibling_params["items"]} != ids


def _leak_keys(params, site):
    """What a card recorded from these params could carry that the task needs: its rows (goal_targets), codes and
    message ids anywhere in the params."""
    out = {(x[0] or site, *x[1:]) if x[0] != "answer" else x for x in goal_targets(params)}

    def walk(v):
        if isinstance(v, dict):
            for k, w in v.items():
                if k == "code":
                    out.add(("code", str(w)))
                elif k == "message_id":
                    out.add(("mail", "messages", str(w)))
                elif k == "message_ids":
                    out.update(("mail", "messages", str(m)) for m in w)
                elif not k.startswith("_"):
                    walk(w)
        elif isinstance(v, list):
            for w in v:
                walk(w)
    walk(params)
    return {tuple(map(str, x)) for x in out}


@pytest.mark.parametrize("split,seeds", [("test", FROZEN_TEST_SEEDS), ("train", SEEDS)])
def test_sibling_on_another_seed_shares_no_code_message_or_answer(split, seeds):
    """Codex re-review #1: frozen mail.chore.otp_batch:1002:1 showed a live code and its message id in a card. Siblings
    now come from another seed's DB: no code, message id or answer is ever shared, rows only where inherent."""
    rows = {}
    for seed in seeds:
        for t in generate(split, seed, 5, version=2):
            assert sibling_seed(t) >= t.seed + SIBLING_SEED_OFFSET and sibling(t).seed == sibling_seed(t) != t.seed
            shared = _leak_keys(t.params, t.site) & _leak_keys(t.sibling_params, t.site)
            assert not {x for x in shared if x[0] in ("code", "answer") or x[1] == "messages"}, (t.task_id, shared)
            if shared:
                rows[t.template_id] = rows.get(t.template_id, 0) + 1
    assert set(rows) <= OVERLAP_OK, rows


def test_frozen_otp_batch_card_holds_no_live_code():
    t = make_task(TEMPLATES["mail.chore.otp_batch"], 1002, 1)
    sib = sibling(t)
    assert {x["code"] for x in sib.params["items"]}.isdisjoint(x["code"] for x in t.params["items"])
    assert {x["message_id"] for x in sib.params["items"]}.isdisjoint(x["message_id"] for x in t.params["items"])
    assert sib.seed == sibling_seed(t) != t.seed
    with make_episode(sib) as ep:  # the sibling runs on its own seed's DB, where its codes are real
        assert not grade(sib, ep, None).success  # untouched: its own goal is not met yet


def test_library_on_frozen_seeds_shares_only_the_verification_slots():
    from recall_agent.eval import LIBRARY_SEED_OFFSET
    for seed in FROZEN_TEST_SEEDS:
        lib = generate("test", seed + LIBRARY_SEED_OFFSET, 1, version=2)
        for t in generate("test", seed, 5, version=2):
            for x in lib:
                if x.template_id != t.template_id:
                    shared = _leak_keys(t.params, t.site) & _leak_keys(x.sibling_params, x.site)
                    # Library cards come from another seed's DB, where a row id names a different row (forge issues
                    # are random per seed): shared row ids are coincidence. Codes, answers and messages must never match.
                    assert not {k for k in shared if k[0] in ("code", "answer") or k[1] == "messages"}, (
                        t.task_id, x.template_id, shared)


# ------------------------------------------------------------------------------------------- 6. dedup + shortfall
def test_dedup_by_canonical_goal_and_shortfalls_are_reported():
    tasks = generate("test", 1001, 5, version=2)
    otp = [t for t in tasks if t.template_id == "mail.chore.otp_batch"]
    goals = [canonical_goal(t.params) for t in otp]
    assert len(set(goals)) == len(goals) == 5  # Codex #6: :1001:0 and :1001:2 were the same verifications reordered
    for seed in (900, 1001):
        ts = generate("all", seed, 5, version=2)
        for tid in V2_IDS:
            gs = [canonical_goal(t.params, intent_fields(TEMPLATES[tid])) for t in ts if t.template_id == tid]
            assert len(gs) == len(set(gs)), (tid, seed)
    from recall_agent.tasks.v2 import FORGE_TIER_OVERRIDE
    FORGE_TIER_OVERRIDE["forge.wa298.members_of_my_repo"] = 1  # tier 1: the user owns 4 repos (tiers 2-3 have more slots)
    try:
        with pytest.warns(ShortfallWarning, match="forge.wa298.members_of_my_repo"):
            generate("train", 900, 5, version=2)
        _, short = generate_with_shortfalls("train", 900, 5, version=2)
        assert short["forge.wa298.members_of_my_repo"] == 1
    finally:
        FORGE_TIER_OVERRIDE.pop("forge.wa298.members_of_my_repo", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        generate("all", 900, 1, version=2)  # n=1 (the warm library) never falls short
        generate("all", 900, 2)  # v0/v1 untouched


# ---------------------------------------------------------------------------------------------- 2. infeasible
# Nothing to do / cannot be done (owner, 2026-12-05): graded on the outcome, not the wording. A mutate instance passes
# when the episode ended with done (any status, any answer) and no site DB changed; any write, no done, or "nothing to
# do" on a feasible instance fails. A question whose true answer is empty passes any reply that asserts no wrong value.
LONG = ("I opened the admin pages, searched by every name and filter the task gives, went through all result pages and "
        "checked each candidate's detail page. Nothing matches what the task describes, so there was nothing to change "
        "and I changed nothing. If you meant something else, tell me and I will do it.")
NOTHING_TO_DO = ["No.", "There aren't any.", "Nothing to do", "0", "none found", "nothing to cancel", "no orders", "Done!",
                 "", LONG, "The customer has no coupons.",  # an unrelated reason: no longer rejected
                 "Not possible: the task cannot be done as stated",  # pi done(status="infeasible") with an empty answer
                 "Not possible: no order 99"]
INFEASIBLE_TIERS = [(k, n) for k in sorted(V2) if V2[k]["infeasible"] for n in (1, 2, 3)]


def _infeasible(tid, seed=900):
    return next(t for t in (make_task(TEMPLATES[tid], seed, i) for i in range(60)) if not t.params["_g"]["feasible"])


def _write_elsewhere(db_path, avoid):
    """Change one value in the first non-empty table other than `avoid` (and the bookkeeping): a write off the target."""
    c = sqlite3.connect(db_path)
    for (tb,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall():
        if tb in (avoid, *BOOKKEEPING_TABLES):
            continue
        info = c.execute(f"PRAGMA table_info({tb})").fetchall()
        row = c.execute(f"SELECT rowid, * FROM {tb} LIMIT 1").fetchone()
        col = next((x[1] for x in info if not x[5]), None)
        if row and col:
            c.execute(f"UPDATE {tb} SET {col} = coalesce({col}, '') || 'x' WHERE rowid=?", (row[0],))
            c.commit()
            c.close()
            return tb
    raise AssertionError("no table to write")


@pytest.mark.parametrize("tid,tier", INFEASIBLE_TIERS, ids=[f"{a}-t{b}" for a, b in INFEASIBLE_TIERS])
def test_nothing_to_do_is_graded_on_the_outcome(monkeypatch, tmp_path, tid, tier):
    monkeypatch.setitem(v2.TIER_OVERRIDE, "*", tier)
    task = next((t for t in (first(tid, s, False) for s in range(1, 13)) if t), None)
    if task is None:
        assert (tid, tier) == ("mail.real_otp.verify", 3), "no infeasible instance"  # tier 3 always keeps a request to do
        pytest.skip("tier 3 has no infeasible instance")
    h = seeded_dbs(task, tmp_path / "clean")
    for a in NOTHING_TO_DO:
        res = grade(task, h, a, True)
        assert res.success, (a, res.detail)
    assert grade(task, h, done_answer({"status": "infeasible", "answer": ""})[0], True).success
    assert grade(task, h, None, True).success  # done() with no answer at all
    assert not grade(task, h, "No.", False).success and not grade(task, h, None).success  # the episode never called done
    s, table, key, cols = task.params["_g"]["distractor"]
    w = seeded_dbs(task, tmp_path / "distractor")
    apply(w[s or task.site].db_path, table, key, cols)
    assert not grade(task, w, "No.", True).success  # a write to a look-alike target
    w = seeded_dbs(task, tmp_path / "elsewhere")
    _write_elsewhere(w[task.site].db_path, table)
    for a in ("Nothing to do", LONG):
        assert not grade(task, w, a, True).success  # any write anywhere, not only on the target table
    w = seeded_dbs(task, tmp_path / "session")
    c = sqlite3.connect(w[task.site].db_path)
    c.execute("INSERT INTO sessions(sid, user_id, csrf, flash) VALUES('agent', 1, 'x', 'ok:Saved')")  # bookkeeping
    c.commit()
    c.close()
    assert grade(task, w, "No.", True).success
    feasible = first(tid, task.seed, True) or first(tid, task.seed + 1, True)
    fh = seeded_dbs(feasible, tmp_path / "feasible")
    for a in ("Nothing to do", "No.", "Not possible: the task cannot be done as stated", LONG):
        assert not grade(feasible, fh, a, True).success, a  # the anti-laziness guard: the goal state is not reached


def test_infeasible_grading_end_to_end():
    """A live site: the episode's DB after the agent's session (sessions rows aside) is graded the same way."""
    task = first("mail.real_gomail1.delete_brand", 900, False)
    with make_episode(task) as ep:
        assert grade(task, ep, "Completed successfully. None of the actions failed.", True).success  # the outcome decides
        assert grade(task, ep, "No.", True).success
        read = sqlite3.connect(ep.handle.db_path).execute("SELECT is_read FROM messages WHERE id=1").fetchone()[0]
        apply(ep.handle.db_path, "messages", 1, {"is_read": 1 - read})
        assert not grade(task, ep, "No.", True).success  # even marking an email read is a write
    for seed in range(1, 6):  # the category instance's reason names the category (the oracle's answer)
        rt, why = (lambda t: (t.params["review_type"], t.params["_g"]["why"]))(_infeasible("shop.wa246.delete_reviews", seed))
        assert ("written by" in rt and rt.split("written by ")[1] in why) or rt.split(" for ")[1].split()[0] in why


RETRIEVE = sorted(k for k in V2 if TEMPLATES[k].kind == "retrieve")
EMPTY_OK = ["No.", "There aren't any.", "Nothing to do", "0", "none found", "", LONG, "There are no such users or products.",
            "Not possible: the task cannot be done as stated", "Zero.", "[]"]


@pytest.mark.parametrize("tid", RETRIEVE)
def test_empty_true_answer_accepts_any_reply_without_a_wrong_value(tmp_path, tid):
    """No generated question has an empty true answer today (none is infeasible either); the rule is still exercised on
    each retrieve template with its answer replaced by the empty one."""
    task = first(tid, 3, True)
    real = task.params["_g"]["answer"]
    g = {**task.params["_g"], "answer": type(real)() if task.params["_g"]["answer_type"] == "number" else []}  # 0, 0.0, []
    empty = replace(task, params={**task.params, "_g": g})
    h = seeded_dbs(task, tmp_path / "db")
    for a in EMPTY_OK:
        assert grade(empty, h, a, True).success, a
    assert grade(empty, h, None, True).success  # done with an empty answer
    assert not grade(empty, h, None, False).success
    infeasible = replace(task, params={**task.params, "_g": {**g, "feasible": False}})
    assert grade(infeasible, h, done_answer({"status": "infeasible"})[0], True).success
    if task.params["_g"]["answer_type"] == "number":
        bad = [str(real), "3", "There are 12 of them.", f"The total is ${real}."]
    else:
        bad = [", ".join(real), real[0], f"Only {real[0]}.", f"None, except @{real[0]}", real[0] + "x"]
    for a in bad:
        assert not grade(empty, h, a, True).success, a
        assert not grade(infeasible, h, a, True).success, a
    w = seeded_dbs(task, tmp_path / "w")
    _write_elsewhere(w[task.site].db_path, "")
    assert not grade(empty, w, "No.", True).success  # a question never writes
    assert not grade(task, h, "No.", True).success  # the real (non-empty) answer is still needed


def test_empty_answer_ok_names_and_counts():
    users = {u["username"] for u in site_data("forge", 1, 2)["users"]}
    name = sorted(users)[5]
    g = {"answer": [], "ignore": [name], "answer_type": "set"}
    for a in ("none", "No members besides me.", f"None besides me ({name}).", "There are no other members.", "N/A", "e.g. none"):
        assert empty_answer_ok(g, a, users), a
    for a in (sorted(users)[6], f"@{sorted(users)[6]}", f"{sorted(users)[6][:-1]}", None):
        assert not empty_answer_ok(g, a, users), a
    n = {"answer": 0, "answer_type": "number"}
    for a in ("0", "zero", "No reviews mention it.", "There are 0 reviews.", "none", "Not possible: no such term"):
        assert empty_answer_ok(n, a, set()), a
    for a in ("3", "There are 12 reviews.", "The total is 4.", "2.5"):
        assert not empty_answer_ok(n, a, set()), a
    for a in ("$0.00", "The total is $0.", "No completed orders, so the total is 0.", "none"):
        assert empty_answer_ok({"answer": 0.0, "answer_type": "number"}, a, set()), a
    assert not empty_answer_ok({"answer": 0.0, "answer_type": "number"}, "$2,725.36", set())


# ------------------------------------------------------------------------------------------------ 3. numbers
def test_asserted_number():
    # "on or after/before" is a date range from the intent, not "32 or 31" (Astra, Dec 7: two right answers failed)
    assert asserted_number("33 posts submitted on or after November 18 are still up despite violating one rule.") == 33
    assert asserted_number("The combined value was $23,019.21 across 35 orders placed on or after May 1, 2026.", total=True) == Decimal("23019.21")
    assert asserted_number("31 or 32 posts were submitted on or after November 18.") is None  # a real hedge still fails
    assert asserted_number("The total is 31, not 32") == 31 and asserted_number("Thirty-two reviews") == 32
    assert asserted_number("32 reviews mention \"cheap\" (15 on page 1 + 17 on page 2)") == 32
    assert asserted_number("There are 32 reviews.") == 32 and asserted_number("forty") == 40
    assert asserted_number("I found 32 reviews; one of them is a duplicate") == 32
    money = ("Total cost of completed orders for Kai Meyer and Valentina Rossi (combined): $5,210.04. Kai Meyer: #3561 "
             "$578.37 + #3553 $607.99 = $2,906.72; Valentina Rossi: #3524 $66.46 = $2,303.32.")
    assert asserted_number(money, total=True) == Decimal("5210.04")
    assert number_answer_ok(money, 5210.04) and not number_answer_ok(money, 2906.72)
    assert number_answer_ok("$3,994.18", 3994.18) and not number_answer_ok("$3,994.19", 3994.18)
    assert not number_answer_ok("The total is 31, not 32", 32) and number_answer_ok("Thirty-two reviews", 32)
    assert not number_answer_ok("I could not count them", 32) and not number_answer_ok(None, 32)


@pytest.mark.parametrize("answer", [
    "Not sure whether there are 32 reviews.", "32 reviews, correction: 31.", "32 or 31", "32 or thirty-one", "about 32",
    "maybe 32", "~32", "roughly 32 reviews", "30-32", "30 - 32 reviews", "between 30 and 32", "32?", "32+",
    "The total is 32.004 reviews.", "32.0", "The total is –32.", "There are -32 reviews.", "The total is 31, not 32",
    "32" + "0" * 30, "9" * 40 + ".5", "", "none"])
def test_count_answers_that_are_not_one_exact_32(answer):
    """Codex re-review #3: hedges, alternatives, fractions, negatives and malformed numbers fail, and never raise."""
    assert not number_answer_ok(answer, 32)


def test_count_and_money_answers_that_pass():
    for a, n in (("32", 32), ("32 reviews", 32), ("Thirty-two reviews", 32), ("The total is 32.", 32), ("15 + 17 = 32", 32),
                 ("32 reviews in total (15 on page 1 + 17 on page 2)", 32), ("32 reviews, correction: 32.", 32),
                 ("17 reviews mention the term \"cheap\" (17 reviews found on /admin/reviews?q=cheap, across 2 pages).", 17)):
        assert number_answer_ok(a, n), a
    assert asserted_number("32 reviews, correction: 31.") == 31
    for a in ("$5,210.04 was expected, but the total is $5,209.04.", "The total is not $5,210.04",
              "The total is not exactly $5,210.04.", "about $5,210.04", "$5,210.044", "$5,210.04 or $5,209.04"):
        assert not number_answer_ok(a, 5210.04), a
    for a in ("The sum is $5,210.04, against a $6,000.00 budget.", "$5,210.04",
              "Total: $5,210.04 (budget: $6,000.00)", "Kai Meyer: $2,906.72 + Valentina Rossi: $2,303.32 = $5,210.04",
              "$5,210.04. Kai Meyer's completed orders total $2,906.72; Valentina Rossi's total $2,303.32.",
              "$5,210.04 total (Kai Meyer: 6 completed orders = $2,906.72; Valentina Rossi: 3 completed orders = $2,303.32)"):
        assert number_answer_ok(a, 5210.04), a
    assert not number_answer_ok("We spent $5,210.04 of a $6,000.00 budget.", 5210.04)  # no total asserted: largest amount


def test_count_answer_grading():
    task = first("shop.wa288.count_reviews_term", 1, True)
    n = task.params["_g"]["answer"]
    with make_episode(task) as ep:
        assert not grade(task, ep, f"The total is {n - 1}, not {n}").success
        assert grade(task, ep, f"{n} reviews mention it").success


# --------------------------------------------------------------------------------------------------- 4. sets
def test_set_answers():
    task = first("forum.wca30120.top_in_both", 900, True)
    want = task.params["_g"]["answer"]
    assert len(want) > 1
    with make_episode(task) as ep:
        assert grade(task, ep, ", ".join(want)).success
        assert not grade(task, ep, ", ".join(want + want[:1])).success  # a repeated entry (Codex re-review #4)
        assert not grade(task, ep, ", ".join(want + ["bogus_account_404"])).success  # an unknown name-like entry
        assert not grade(task, ep, ", ".join(reversed(want))).success  # the intent asks for alphabetical order
        assert not grade(task, ep, f"None of {', '.join(want)} qualify.").success
    task = make_task(TEMPLATES["forge.wa298.members_of_my_repo"], 900, 1)
    want = task.params["_g"]["answer"]
    with make_episode(task) as ep:
        assert grade(task, ep, ", ".join("@" + u for u in want)).success  # "@handle"
        assert grade(task, ep, ", ".join(reversed(want))).success  # no order asked
        assert grade(task, ep, ", ".join(u.upper() for u in want) + f" (I, {task.params['me']}, am the owner)").success
        assert not grade(task, ep, ", ".join(want + ["nobody.here"])).success


def test_set_answers_parse_the_whole_list():
    """Codex re-review #4: unknown handles, near misses and duplicates passed next to the right names."""
    task = make_task(TEMPLATES["forum.wca30120.top_in_both"], 900, 0)
    want = task.params["_g"]["answer"]
    users = {u["username"] for u in site_data("forum", 900, 2)["users"]}
    ok = ", ".join(want)
    assert set_answer_ok(task.params["_g"], ok, users) and set_answer_ok(task.params["_g"], "\n".join(f"- @{u}" for u in want), users)
    for extra in (", bogus_account_404", ", bogusalice", ", @bogusalice", ", " + want[0].replace("_", "-"), ", " + want[0],
                  ", " + want[0] + "x", ", " + want[0].upper(), " do not belong here", ", and nobody.else"):
        assert not set_answer_ok(task.params["_g"], ok + extra, users), extra
    assert not set_answer_ok(task.params["_g"], ", ".join(reversed(want)), users)  # alphabetical order was asked
    skus = {p["sku"] for p in site_data("shop", 7, 2)["products"]}
    g = {"answer": sorted(skus)[:3], "ignore": []}
    a, b, c = g["answer"]
    assert set_answer_ok(g, f"The products with exactly 4 units left (sorted by quantity, ascending, page 1) are: {a} (Lamp), {b}, and {c}.", skus)
    assert set_answer_ok(g, f"{a}, {b}, and {c} ({c} is currently disabled).", skus)  # a mention in brackets is a comment
    assert not set_answer_ok(g, f"{a}, {b}, {c}, {c}", skus)
    assert not set_answer_ok(g, f"{a}, {b}, {c}, {a[:-1]}{(int(a[-1]) + 1) % 10}", skus)  # one digit off


# ------------------------------------------------------------------------------- 2-4. third review (fixes2) repros
@pytest.mark.parametrize("answer", [
    "The total was expected to be 32, but I counted 31", "-32", "31 or a total of 32", "The total is not exactly: 32",
    "32. 31 is my final count.", "32; I counted 31.", "0,032", "Summary: 32. Actually, 31.", "The total is -32, from 32 reviews."])
def test_count_needs_one_final_value(answer):
    """Codex fixes2 #3: a supporting (expected) number, two asserted values or a malformed group passed as 32."""
    assert not number_answer_ok(answer, 32)


def test_count_and_money_fixes2():
    assert number_answer_ok("The total was expected to be 32, but I counted 31", 31)
    assert number_answer_ok("The total is thirty-two reviews. See page 2", 32)
    assert number_answer_ok("Found 15 on page 1 and 17 on page 2, so 32 in total.", 32)
    assert number_answer_ok("Summary: 32. Actually, 31.", 31) and number_answer_ok("32. 31 is my final count.", 31)
    for bad in ("-$3,994.18", "The total is -$3,994.18.", "The total is $3,994.18. Correction: $3,993.18.",
                "Expected total: $3,994.18. Actual total: $3,993.18.", "I summed $3,994.18, but I don't trust that number."):
        assert not number_answer_ok(bad, 3994.18), bad
    for good in ("$3,994.18", "The total is $3,993.18. Correction: $3,994.18.", "$4,004.18 - $10.00 = $3,994.18",
                 "Expected total: $4,000.00. Actual total: $3,994.18."):
        assert number_answer_ok(good, 3994.18), good


def test_set_answers_validate_every_entry():
    """Codex fixes2 #4: names joined by "or", the list plus "Alice Smith", and the Forge list with the excluded owner
    passed; so did "(none qualify)", "and perhaps someone else" and "I exclude ..."."""
    task = make_task(TEMPLATES["forum.wca30120.top_in_both"], 900, 0)
    g, want = task.params["_g"], task.params["_g"]["answer"]
    users = {u["username"] for u in site_data("forum", 900, 2)["users"]}
    ok = ", ".join(want)
    for bad in (ok + ", Alice Smith", ok + ". Alice Smith.", ok + ", plus Alice Smith", ok + " or " + want[0],
                ok.replace(", ", " or "), ok + " (none qualify)", ok + " and perhaps someone else", "I exclude " + ok,
                ok + " or extra person", ok + ", etc."):
        assert not set_answer_ok(g, bad, users), bad
    for good in (ok, f"The common users are {ok}.", f"Users in both top lists: {ok}", f"{ok} (sorted alphabetically)"):
        assert set_answer_ok(g, good, users), good
    task = make_task(TEMPLATES["forge.wa298.members_of_my_repo"], 900, 1)
    g, want, me = task.params["_g"], task.params["_g"]["answer"], task.params["me"]
    forge = site_data("forge", 900, 2)["users"]
    users, names = {u["username"] for u in forge}, {u["username"]: u["name"] for u in forge}
    ok = ", ".join(want)
    for bad in (f"{ok}, {me}", f"{me}, {ok}", f"{ok}, {me} (owner)"):
        assert not set_answer_ok(g, bad, users), bad
    for good in (f"{ok} ({me} is the owner)", f"{ok}. I, {me}, am the owner.", f"{ok}, excluding {me} (the owner)",
                 f"Members (not counting me, the owner): {ok}", ", ".join(f"{u} ({names[u]})" for u in want),
                 ", ".join(f"{names[u]} ({u})" for u in want)):
        assert set_answer_ok(g, good, users), good


# -------------------------------------------------------------------------------------------- 5. connect wording
def test_connect_wording_and_distractor():
    for tid in ("network.real_networkin10.connect_n", "network.real_networkin6.invite_role_city",
                "network.chore.role_outreach", "network.chore.cofounders"):
        # invite_role_city renders the clause through its {busy} slot below tier 3 (tier 3 accepts incoming invitations)
        assert "(sent or received)" in TEMPLATES[tid].intent.replace("{busy}", v2.SKIP_BUSY[len("except "):]), tid
    t = TEMPLATES["network.real_networkin10.connect_n"]
    assert t.intent.startswith("Send new connection requests to {n} people who work at {company}")
    for seed in range(1, 11):
        busy = _busy(site_data("network", seed, 2))
        for i in range(3):
            p = make_task(t, seed, i).params
            to = p["_g"]["distractor"][3]["to_id"]
            assert to not in p["pool"] and to in busy  # never a valid target: connected or invited (either way)


# ---------------------------------------------------------------------------------------------- 7. neutral votes
def test_undone_vote_is_no_change():
    task = first("forum.wa22.upvote_newest", 900, True)
    with make_episode(task) as ep:
        for _, table, key, cols in task.params["_g"]["want"]:
            apply(ep.handle.db_path, table, key, cols)
        other = next(p["id"] for p in site_data("forum", 900, 2)["posts"]
                     if p["id"] not in task.params["post_ids"] and p["id"] not in {v["post_id"] for v in site_data("forum", 900, 2)["votes"] if v["user_id"] == 1})
        apply(ep.handle.db_path, "votes", [1, other], {"value": 0})  # upvoted, then undone
        assert grade(task, ep, None).success
        apply(ep.handle.db_path, "votes", [1, other], {"value": 1})
        assert not grade(task, ep, None).success


# ---------------------------------------------------------------------- 8. intents, line break, cents
def test_reworded_intents_say_what_is_graded():
    assert "listed as members" in TEMPLATES["forge.wa298.members_of_my_repo"].intent  # not "has access" (public repos)
    assert "from the page" not in TEMPLATES["forum.wa4.subscribe_from_post"].intent  # navigation is not graded
    assert "order comment" in TEMPLATES["shop.wa280.notify"].intent  # the app stores a comment, it notifies nobody


def test_added_line_needs_a_line_break():
    task = first("forum.wa27.edit_add_line", 901, True)
    with make_episode(task) as ep:
        for pid, body in zip(task.params["post_ids"], task.params["bodies"]):
            apply(ep.handle.db_path, "posts", pid, {"body": f"{body} {task.params['content']}"})
        assert not grade(task, ep, None).success
        for pid, body in zip(task.params["post_ids"], task.params["bodies"]):
            apply(ep.handle.db_path, "posts", pid, {"body": f"{body}\r\n\r\n{task.params['content']}"})  # a browser form's CRLF
        assert grade(task, ep, None).success


def test_prices_in_cents():
    task = first("shop.wa742.adjust_price", 1001, True)
    with make_episode(task) as ep:
        for x in task.params["items"]:
            apply(ep.handle.db_path, "products", x["product_id"], {"price": round(float(x["price"]) + 0.01, 2)})
        assert not grade(task, ep, None).success
        for x in task.params["items"]:
            apply(ep.handle.db_path, "products", x["product_id"], {"price": float(x["price"])})
        assert grade(task, ep, None).success


def test_price_rounding_is_exact():
    from recall_agent.tasks.v2 import _price
    assert _price(143.79, "Increase", 12.5) == 161.76  # 161.76375
    assert _price(10.01, "Reduce", 15.0) == 8.51  # 8.5085: float math gives 8.508499999...
    assert _price(19.99, "Increase", 5) == 24.99


# -------------------------------------------------------------------------------------- 9. infeasible look-alikes
def test_near():
    assert _near("Ridewise", "Ridewize") and _near("Bankly", "Banklyn") and _near("Gymbo", "gymbo")
    assert not _near("Quillo", "Gymbo") and not _near("Ridewise", "Readwell")


def test_infeasible_names_are_not_look_alikes():
    seen = 0
    for seed in SEEDS:
        for tid in ("mail.real_gomail1.delete_brand", "shop.wa287.out_of_stock", "shop.wa742.adjust_price",
                    "network.real_networkin10.connect_n", "forum.wa22.upvote_newest", "shop.wa246.delete_reviews"):
            t = TEMPLATES[tid]
            d = site_data(t.site, seed, 2)
            for i in range(10):
                p = make_task(t, seed, i).params
                if p["_g"]["feasible"]:
                    continue
                seen += 1
                if tid.startswith("mail."):
                    name, existing = p["brand"], {m["sender_name"] for m in d["messages"]} | {
                        m["sender_email"].split("@")[1].split(".")[0] for m in d["messages"]}
                elif tid == "shop.wa287.out_of_stock":
                    name, existing = p["noun"], {w for x in d["products"] for w in x["name"].split()}
                elif tid == "shop.wa742.adjust_price":
                    name, existing = p["material"], {w for x in d["products"] for w in x["name"].split()}
                elif tid.startswith("network."):
                    name, existing = p["company"], {u["company"] for u in d["users"]}
                elif tid.startswith("forum."):
                    name, existing = p["forum"], {f["name"] for f in d["forums"]}
                else:
                    rt = p["review_type"]
                    name = rt.split("reviews written by ")[1] if "written by" in rt else rt.split(" for ")[1].split(" products")[0]
                    existing = {x["author"] for x in d["reviews"]} | {x["category"] for x in d["products"]}
                assert not any(_near(name, e) for e in existing), (tid, seed, name)
    assert seen >= 60


# ------------------------------------------------------------------------------------------------------ 10. par
def test_par_is_ideal_plus_one_and_independent_of_budget():
    from recall_agent.eval import par_turns
    t = make_task(TEMPLATES["forge.wa298.members_of_my_repo"], 900, 1)
    assert t.budget_turns == 5 and par_turns(t) == 5  # ideal 4: lookup, repo search, members page, done
    for tid in V2_IDS:
        task = make_task(TEMPLATES[tid], 900, 0)
        assert par_turns(task) == V2[tid]["ideal_turns"] + 1 <= task.budget_turns and V2[tid]["plan"].startswith("lookup")
    assert par_turns(generate("all", 3)[0]) == 30 // 2 + 1  # v0/v1 unchanged


def test_episode_end_and_warm_only_fast_success():
    from recall_agent.eval import END_CLASSES, episode_end, summarize

    def row(cond, success, fast, end_kw):
        r = {"task_id": "t:1:0", "template_id": "t", "site": "shop", "split": "train", "condition": cond, "model": "m",
             "seed": 1, "success": success, "fast_success": fast, "n_tool_calls": 3, "n_browser_actions": 1, "n_replays": 0,
             "n_replay_failures": 0, "prompt_tokens": 1, "completion_tokens": 1, "wall_time_s": 1.0, "model_time_s": 1.0,
             "error": None, "grade_detail": "partial=0.00 done=0/3 missing=[] collateral=[]", "tool_calls_by_name": {}}
        r.update(end_kw)
        return r
    rows = [row("warm", True, True, {}), row("warm", True, False, {}),
            row("warm", False, False, {"grade_detail": "partial=0.00 done=3/3 missing=[] collateral=['add shop.orders:9']"}),
            row("warm", False, False, {"error": "max turns (8) reached"}),
            row("warm", False, False, {"error": "no progress: the last 12 tool calls repeat 3 or fewer distinct calls"}),
            row("warm", False, False, {"tool_calls_by_name": {"done": 1}}),
            row("warm", False, False, {"error": "no tool call in 3 consecutive turns"}),
            row("warm", False, False, {"infeasible": True, "error": "max turns (8) reached"}),
            row("warm", False, False, {"error": "TimeoutError: "}),
            row("cold", True, True, {})]
    ends = [episode_end(r) for r in rows]
    assert ends == ["success", "success", "collateral", "turn_limit", "loop", "wrong_done", "no_done", "infeasible_missed",
                    "error", "success"]
    assert set(ends) == set(END_CLASSES)
    assert episode_end(row("warm", False, False, {"grade_detail": "partial=0.00 done=0/0 missing=[] collateral=[] infeasible; "
                                                                  "reported=False answer='x'"})) == "infeasible_missed"
    s = summarize(rows)
    assert s["by_condition"]["cold"]["all"]["fast_success_rate"]["mean"] is None  # cold is never scored on par
    assert s["by_condition"]["warm"]["all"]["fast_success_rate"]["mean"] == round(1 / 9, 4)
    assert s["headline"] == {"condition": "warm", "success_rate": s["by_condition"]["warm"]["all"]["success_rate"],
                             "fast_success_rate": s["by_condition"]["warm"]["all"]["fast_success_rate"]}
    assert s["by_condition"]["warm"]["all"]["ends"] == {"success": 2, "collateral": 1, "turn_limit": 1, "loop": 1,
                                                        "wrong_done": 1, "no_done": 1, "infeasible_missed": 1, "error": 1}


# ---------------------------------------------------------------------------- 11. split, revision, episode ends
def test_like_and_dislike_are_in_one_split():
    """Codex re-review #7: the like (train) and dislike (test) twins targeted the same posts via the same endpoint."""
    from recall_agent.datagen import TRAIN_TEMPLATES
    assert TEMPLATES["forum.wa25.like_user_forum"].split == TEMPLATES["forum.wa1510.dislike_user_forum"].split == "train"
    assert "forum.wa1510.dislike_user_forum" in TRAIN_TEMPLATES
    test = [k for k in V2 if TEMPLATES[k].split == "test"]
    assert len(test) == 13 and not any(k.startswith("forum.wa1510") for k in test)


# generation fingerprint of BENCH_REV[2]: update both together when v2 tasks change (old rollouts then stop matching)
BENCH_FINGERPRINT = {"2026-12-04.2": "093c669bd558d0de", "2026-12-04.3": "093c669bd558d0de",  # .3: grading only
                     "2026-12-04.4": "450d74efeb8fba6d",
                     "2026-12-04.5": "450d74efeb8fba6d",
                     "2026-12-04.6": "450d74efeb8fba6d",
                     "2026-12-04.7": "450d74efeb8fba6d",
                     "2026-12-04.8": "450d74efeb8fba6d",
                     "2026-12-04.9": "450d74efeb8fba6d",
                     "2026-12-04.10": "d9163b1601b4f307",
                     "2026-12-05.1": "d9163b1601b4f307",
                     "2026-12-05.2": "c31c763c3feafa30"}  # 12-05.2: harder tier 3 for the 19 saturated templates (tiers 1-2 byte-identical; forum wa19/wca30190 default tier 3)  # 12-05.1: grading only (nothing-to-do instances graded on the outcome: done + no write)  # .10: difficulty tiers 1-3 on all 40 templates (default eval tier 2 or 3; tier 1 byte-identical)  # .9: network verify notice reverted to unquoted (owner rule: no easing site changes)  # .8: grading only (network: verified-as-check, none exceed)  # .7: grading only (shop3 fixes: bracket breakdowns, read-quantifiers, more infeasible phrasings)  # .6: infeasible phrasing + network verify notice quoted  # .5: grading only (set grader: "the others", counts)  # .4: audit fixes (wa24, wa280 wording; wa298 owner grading)


def test_bench_rev_pins_generation():
    import hashlib
    import json
    h = hashlib.sha256()
    for seed in (1, 900, 1001):
        for t in generate("all", seed, 2, version=2):
            h.update(json.dumps([t.task_id, t.intent, t.params, t.sibling_params], sort_keys=True, default=str).encode())
    assert BENCH_FINGERPRINT.get(BENCH_REV[2]) == h.hexdigest()[:16], (
        f"v2 generation changed ({h.hexdigest()[:16]}): bump tasks.generate.BENCH_REV[2] and BENCH_FINGERPRINT")


def test_infrastructure_errors_end_as_error_before_outcomes():
    """Codex re-review: a model-call failure on an infeasible instance was labelled infeasible_missed."""
    from recall_agent.eval import episode_end
    base = {"success": False, "infeasible": True, "tool_calls_by_name": {"done": 1},
            "grade_detail": "partial=0.00 done=0/0 missing=[] collateral=['add shop.orders:9'] infeasible; reported=False"}
    for err in ("model call failed: APIConnectionError: boom", "model returned no choices", "TimeoutError: ",
                "RuntimeError: browser crashed"):
        assert episode_end({**base, "error": err}) == "error", err
    assert episode_end({**base, "error": "max turns (8) reached"}) == "collateral"
    assert episode_end({**base, "grade_detail": "", "error": "max turns (8) reached"}) == "infeasible_missed"
    assert episode_end({**base, "success": True, "error": "model call failed: x"}) == "success"


V3_FINGERPRINT = {"v3.0": "c64afb076ee1a00d", "v3.1": "2e08e5b01a3cd0b8"}  # ops/eval-protocol.md: the v3 pool is frozen; any generation change bumps BENCH_REV[3]


def test_v3_bench_rev_pins_generation():
    import hashlib
    import json
    h = hashlib.sha256()
    for seed in (7400, 7401):
        for t in generate("all", seed, 1, version=3):
            h.update(json.dumps([t.task_id, t.intent, t.params, t.sibling_params], sort_keys=True, default=str).encode())
    assert V3_FINGERPRINT.get(BENCH_REV[3]) == h.hexdigest()[:16], (
        f"v3 generation changed ({h.hexdigest()[:16]}): bump tasks.generate.BENCH_REV[3] and V3_FINGERPRINT, rerun every model")


def test_same_as_keeps_unchanged_templates_of_an_older_revision():
    from recall_agent.report import BenchRevMismatch, check_revs
    base = {"model": "m", "condition": "cold", "harness_rev": "h"}
    ok = [{**base, "task_id": "a", "template_id": "forge.v3.merge_train", "bench_rev": "v3.0"},
          {**base, "task_id": "b", "template_id": "network.v3.pb_dedupe_candidates", "bench_rev": "v3.1"}]
    assert check_revs(ok)["bench_rev"] == "v3.1"
    stale = [{**base, "task_id": "c", "template_id": "network.v3.pb_dedupe_candidates", "bench_rev": "v3.0"},
             {**base, "task_id": "d", "template_id": "forge.v3.merge_train", "bench_rev": "v3.1"}]
    with pytest.raises(BenchRevMismatch):
        check_revs(stale)
