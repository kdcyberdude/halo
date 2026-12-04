"""Harness settings (harness/config.py): overrides parse, digests can keep text, and diff snapshots show only changes."""
import dataclasses

import pytest

from recall_agent.harness import agent, config
from recall_agent.harness.browser import render_diff, render_snapshot


def _snap(elements, text, url="http://h/f/x", title="f/x"):
    return {"title": title, "url": url, "header": "Signed in as bob", "elements": elements, "text": text}


def test_load_overrides_and_rejects_unknown():
    c = config.load('{"max_context_chars": 80000, "diff_snapshots": true}')
    assert c.max_context_chars == 80000 and c.diff_snapshots and c.keep_snapshots == 2
    assert config.load("{}") == config.HarnessConfig()
    with pytest.raises(ValueError):
        config.load('{"nope": 1}')


def test_compact_uses_settings(monkeypatch):
    snap = render_snapshot(_snap(['[e1] link "Post 12" -> /posts/12'], "alpha beta gamma " * 50))
    msgs = [{"role": "user", "content": "task"}] + [{"role": "tool", "content": snap} for _ in range(4)]
    idx = [1, 2, 3, 4]
    assert agent.compact(msgs, idx) == msgs  # under the default trigger
    monkeypatch.setattr(config, "CFG", dataclasses.replace(config.CFG, max_context_chars=100, keep_snapshots=1,
                                                           digest_text_chars=30))
    out = agent.compact(msgs, idx)
    assert [m["content"] == snap for m in out[1:]] == [False, False, False, True]
    assert "/posts/12" in out[1]["content"] and "| text: alpha beta" in out[1]["content"] and len(out[1]["content"]) < 250


def test_diff_snapshot_shows_only_changes():
    els = [f'[e{i}] button "Upvote" #up-{i}' for i in range(1, 21)]
    prev = _snap(els, "Post one score 5 Post two score 7 " + "filler words here " * 30)
    cur = _snap([*els[:2], '[e3] button "Upvoted" #up-3', *els[3:]],
                "Post one score 6 Post two score 7 " + "filler words here " * 30)
    d = render_diff(prev, cur)
    assert d.startswith("title: f/x\nurl: http://h/f/x\nsame page as before")
    assert '[e3] button "Upvoted" #up-3' in d and "[e4]" not in d and '[6] (was "5")' in d
    assert len(d) < len(render_snapshot(cur)) / 3
    assert "(nothing visible changed)" in render_diff(prev, prev)
    assert render_diff(prev, _snap(els, prev["text"], url="http://h/f/y")) is None  # another page: full snapshot
    assert render_diff(None, cur) is None
    assert render_diff(prev, _snap([f'[e{i}] link "x{i}" -> /p/{i}' for i in range(20)], prev["text"])) is None
    assert render_diff(prev, _snap(els, "completely different page text " * 20)) is None
