"""Two-step chain mode (eval --mode chain, recall_agent/chain.py): step 2's store holds exactly step 1's recordings,
card notes carry what a recorder sees and never the task, per-step metrics and the chain headline, and resume."""
import dataclasses
import json
import re
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request

from recall_agent import chain, eval as ev
from recall_agent.harness import config as harness_config
from recall_agent.harness.recall_client import BROWSER_RECALL
from recall_agent.tasks import generate, sibling
from recall_agent.tasks.generate import canonical_goal, goal_targets
from test_harness import serve


# ---------------------------------------------------------------- recorder note
def test_recorder_note_keeps_titles_and_click_labels_only():
    rec = SimpleNamespace(pages=["<html><title>Orders · Shop Admin</title></html>", "<title>Order #12 · Shop Admin</title>",
                                 "<title>Orders · Shop Admin</title>", "no title"])
    traj = [{"role": "user", "content": "Task: Cancel order #12 and #13"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "browser_open", "arguments": '{"url": "/admin/orders"}'}}]},
            {"role": "tool", "content": 'title: Orders\n[e3] link "#12" -> /admin/orders/12\n[e4] button "Search"'},
            {"role": "assistant", "tool_calls": [{"function": {"name": "browser_click", "arguments": '{"ref": "e3"}'}}]},
            {"role": "tool", "content": 'title: Order #12\n[e3] button "Cancel Order" form=POST /admin/orders/12/cancel'},
            {"role": "assistant", "tool_calls": [{"function": {"name": "browser_click", "arguments": '{"ref": "e3"}'}},
                                                 {"function": {"name": "browser_click", "arguments": '{"ref": "e99"}'}}]}]
    note = chain.recorder_note(rec, traj)
    assert note == "pages: Orders · Shop Admin | Order #12 · Shop Admin; clicked: #12 | Cancel Order"
    assert "Cancel order #12 and #13" not in note


# ---------------------------------------------------------------- chain tasks
def test_chain_step2_is_feasible_and_step1_is_another_instance():
    tasks = generate("train", 900, 1, version=2) + generate("test", 900, 1, version=2)
    chains = chain.chain_tasks(tasks)
    assert len(chains) == len(tasks) and any(t.task_id.endswith("f") for t in chains)
    for t in chains:
        first = sibling(t)
        assert t.params["_g"]["feasible"] and first.params["_g"]["feasible"]
        assert canonical_goal(first.params) != canonical_goal(t.params) and first.seed != t.seed
        if t.task_id.endswith("f"):  # a replaced infeasible instance: its step 1 was sampled for it
            assert not (goal_targets(first.params) & goal_targets(t.params))


# ---------------------------------------------------------------- metrics
def _row(chain_id, step, success, calls, tokens, wall, replays=0, fails=0, site="shop"):
    return {"chain_id": chain_id, "step": step, "task_id": f"{chain_id}:{step}", "model": "m", "bench_rev": "r", "site": site,
            "success": success, "n_tool_calls": calls, "n_turns": calls // 2, "prompt_tokens": tokens, "completion_tokens": 10,
            "reasoning_tokens": 4, "wall_time_s": wall, "model_time_s": wall / 2, "tool_time_s": wall / 4,
            "n_replays": replays, "n_replay_failures": fails, "end": "success" if success else "wrong_done", "fast_success": success}


def test_chain_summary_ratios_success_and_recall_use():
    rows = [_row("a", 1, True, 20, 990, 100.0), _row("a", 2, True, 4, 190, 20.0, replays=3),           # recall, 1/5
            _row("b", 1, True, 10, 490, 50.0), _row("b", 2, True, 10, 490, 50.0, replays=1, fails=1),  # replay failed
            _row("c", 1, False, 30, 990, 90.0), _row("c", 2, True, 6, 290, 30.0, replays=2),
            _row("d", 1, True, 10, 490, 40.0, site="forum")]                                           # incomplete chain
    cs = chain.chain_summary(rows)
    h = cs["headline"]
    assert h["n_chains"] == 3 and h["n_both_success"] == 2
    assert h["step1_success_rate"] == round(2 / 3, 4) and h["step2_success_rate"] == 1.0
    assert h["step2_used_recall_rate"] == round(2 / 3, 4)
    assert h["step1"]["tool_calls"] == 15.0 and h["step2"]["tool_calls"] == 7.0
    assert h["ratio"]["tool_calls"] == round(7 / 15, 4) and h["median_ratio"]["tool_calls"] == 0.6  # median(0.2, 1.0)
    assert h["step1"]["total_tokens"] == 750.0 and h["ratio"]["total_tokens"] == round(350 / 750, 4)
    assert h["ratio"]["wall_time_s"] == round(35 / 75, 4) and h["ratio"]["tool_time_s"] == round(35 / 75, 4)
    assert h["ratio"]["reasoning_tokens"] == 1.0
    used, not_used = cs["by_recall_use"]["used"], cs["by_recall_use"]["not_used"]
    assert used["n_chains"] == 2 and used["n_both_success"] == 1 and used["ratio"]["tool_calls"] == 0.2
    assert not_used["n_chains"] == 1 and not_used["ratio"]["tool_calls"] == 1.0
    assert set(cs["by_site"]) == {"shop"}
    s = ev.summarize([{**r, "condition": f"chain{r['step']}", "seed": 1, "split": "train"} for r in rows])
    assert set(s["by_condition"]) == {"chain1", "chain2"} and s["chain"]["headline"]["n_chains"] == 3


# ---------------------------------------------------------------- end to end with a scripted model, then resume
PROMPTS: list[str] = []
LOOKUPS: dict[str, str] = {}  # task text -> recall_lookup output


def make_chain_llm() -> FastAPI:
    """Turn 1: open an order search (a query GET the recorder keeps) + recall_lookup; turn 2: click an order link;
    turn 3: done."""
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        msgs = body["messages"]
        task = next(m["content"] for m in msgs if m["role"] == "user")
        step = sum(m["role"] == "assistant" for m in msgs)
        if step == 0:
            PROMPTS.append(task)
            calls = [("browser_open", {"url": "/admin/orders?q=1"}), ("recall_lookup", {"site": "shop", "intent": "cancel order"})]
        elif step == 1:
            LOOKUPS[task] = msgs[-1]["content"]
            snap = msgs[-2]["content"]
            ref = re.search(r'\[(e\d+)\] link "#\d+"', snap) or re.search(r'\[(e\d+)\] link', snap)
            calls = [("browser_click", {"ref": ref.group(1)})]
        else:
            calls = [("done", {"answer": "ok"})]
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "reasoning": f"thinking about step {step}",
                    "tool_calls": [{"id": f"c{step}{i}", "type": "function",
                                    "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    return app


@pytest.mark.parametrize("backend", ["python", pytest.param("browser_recall", marks=pytest.mark.skipif(
    not (BROWSER_RECALL / "node_modules").is_dir(), reason="browser-recall not installed"))])
def test_chain_end_to_end_store_notes_metrics_and_resume(tmp_path, monkeypatch, backend):
    """python: step 2's RecallStore holds exactly the cards step 1 recorded; browser_recall: step 1 writes a daemon card
    store and step 2 reads only that store (the cards are checked through the recall_lookup outputs)."""
    monkeypatch.setattr(harness_config, "CFG", dataclasses.replace(harness_config.CFG, recall_backend=backend))
    daemon = backend == "browser_recall"
    llm = serve(make_chain_llm())
    calls = []
    real_run_task = ev.run_task

    async def spy(task, condition, pool, client, args, *, store=None, recorded=None):
        before = list(store) if daemon else [c["id"] for c in store.all()]
        row = await real_run_task(task, condition, pool, client, args, store=store, recorded=recorded)
        calls.append({"task": task, "condition": condition, "store": before, "recorded": recorded, "row": row})
        return row

    async def no_handpicked(*a, **k):
        raise AssertionError("chain mode must not preload oracle or library cards")

    monkeypatch.setattr(ev, "run_task", spy)
    monkeypatch.setattr(ev, "record_sibling", no_handpicked)
    monkeypatch.setattr(ev, "record_library", no_handpicked)
    argv = ["--base-url", llm + "/v1", "--model", "stub", "--mode", "chain", "--split", "train", "--seed", "900",
            "--n-per-template", "1", "--templates", "shop.wa257,shop.wa287", "--concurrency", "2", "--out", str(tmp_path)]
    ev.main(argv)

    assert len(calls) == 4
    by_cid = {}
    for c in calls:
        by_cid.setdefault(c["row"]["chain_id"], {})[c["row"]["step"]] = c
    assert len(by_cid) == 2
    for cid, steps in by_cid.items():
        s1, s2 = steps[1], steps[2]
        assert s1["condition"] == "chain1" and s2["condition"] == "chain2" and s2["task"].task_id == cid
        assert s1["task"].task_id == sibling(s2["task"]).task_id
        # step 1 starts empty; step 2's store is exactly what step 1's own traffic recorded
        assert s1["store"] == [] and s1["row"]["n_cards_preloaded"] == 0
        lookup2 = LOOKUPS[next(p for p in PROMPTS if s2["task"].intent in p)]
        if daemon:
            assert s2["store"] == [s1["recorded"]] and s2["recorded"] is None
            assert s2["row"]["n_cards_preloaded"] == s1["row"]["n_cards_recorded"] > 0
            assert "no cards recorded" in LOOKUPS[next(p for p in PROMPTS if s1["task"].intent in p)]
            assert re.search(r"^card \S+: GET /admin/orders", lookup2, re.M)
            assert 'recorded for: "pages: ' in lookup2 and "clicked: " in lookup2 and s1["task"].intent[:30] not in lookup2
            for r in (s1["row"], s2["row"]):
                assert r["n_turns"] == 3 and r["n_tool_calls"] == 4 and r["harness"]["recall_backend"] == "browser_recall"
            continue
        rec_ids = sorted(c["id"] for c in s1["recorded"])
        assert rec_ids and sorted(s2["store"]) == rec_ids == sorted(set(rec_ids))
        assert s2["row"]["n_cards_preloaded"] == s1["row"]["n_cards_recorded"] == len(rec_ids)
        assert any("/admin/orders" in c["url_pattern"] and c["method"] == "GET" for c in s1["recorded"])
        assert "no cards recorded" in LOOKUPS[next(p for p in PROMPTS if s1["task"].intent in p)]
        assert all(i in LOOKUPS[next(p for p in PROMPTS if s2["task"].intent in p)] for i in rec_ids)
        # card notes: page titles and click labels, never the task text
        for c in s1["recorded"]:
            note = c["effect"].split('recorded for: "', 1)[1]
            assert note.startswith("pages: ") and "clicked: " in note
            assert s1["task"].intent[:30] not in c["effect"] and s2["task"].intent[:30] not in c["effect"]
            assert "Task:" not in c["effect"]
        # per-step metrics from the scripted run: 3 turns, 4 tool calls, 10 + 5 tokens per turn
        for r in (s1["row"], s2["row"]):
            assert r["n_turns"] == 3 and r["n_tool_calls"] == 4 and r["n_browser_actions"] == 2
            assert r["prompt_tokens"] == 30 and r["completion_tokens"] == 15 and r["reasoning_tokens"] > 0
            assert r["tool_time_s"] > 0 and r["wall_time_s"] >= r["model_time_s"] + r["tool_time_s"]
            assert r["seed"] == 900 and r["bench_rev"] and r["used_recall"] is False
        assert s1["row"]["data_seed"] != 900 and s2["row"]["data_seed"] == 900

    rows = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert sorted((r["chain_id"], r["step"]) for r in rows) == sorted((cid, k) for cid in by_cid for k in (1, 2))
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["chain"]["headline"]["n_chains"] == 2 and summary["chain"]["headline"]["step2_used_recall_rate"] == 0.0

    # resume: chain A complete, chain B lost its step 2 -> only chain B reruns (both steps), A's rows stay as they were
    a, b = sorted(by_cid)
    keep = [r for r in rows if not (r["chain_id"] == b and r["step"] == 2)]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
    calls.clear()
    ev.main(argv + ["--resume"])
    assert sorted((c["row"]["chain_id"], c["row"]["step"]) for c in calls) == [(b, 1), (b, 2)]
    rows2 = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert sorted((r["chain_id"], r["step"]) for r in rows2) == sorted((cid, k) for cid in (a, b) for k in (1, 2))
    assert [r for r in rows2 if r["chain_id"] == a] == [r for r in rows if r["chain_id"] == a]
    assert json.loads((tmp_path / "summary.json").read_text())["chain"]["headline"]["n_chains"] == 2
