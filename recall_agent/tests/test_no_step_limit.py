from recall_agent.harness.pi_agent import LOOP_WINDOW, looping


def _m(name, args):
    return {"role": "assistant", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def test_looping_detects_repeats_only():
    assert looping([_m("bash", "ls"), _m("click", "x")] * LOOP_WINDOW)
    assert not looping([_m("bash", str(i)) for i in range(3 * LOOP_WINDOW)])
    assert not looping([_m("bash", "ls")] * (LOOP_WINDOW - 1))  # too few calls to judge


def test_v3_declines_and_unfinished_counts_are_not_answers():
    from recall_agent.tasks.v2 import _v3_not_asserted
    assert _v3_not_asserted("Not possible: the report shows 11 pages of order lines.")
    assert _v3_not_asserted("I've confirmed 5 matches so far; this is not yet the final count.")
    assert not _v3_not_asserted("Total: 11")
    assert not _v3_not_asserted("bolt_schmidt58 (posted at least 3 times)")
