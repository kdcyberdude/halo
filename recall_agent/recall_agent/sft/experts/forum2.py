"""Experts for the forum train templates (second half)."""
from __future__ import annotations

import re

from ..core import T_HELPER, card_note, expert, find_card, parse_cards  # noqa: F401


@expert("forum.v3.repost_cleanup")
def repost_cleanup(c):
    out = yield c.lookups((c.site, "remove a repost"), (c.site, "comment on a post"))
    out = yield c.first("x", 'print(view("/", tag="body")[:600])')
    yield c.done("x", "x")


@expert("forum.v3.rule_breakers_count")
def rule_breakers_count(c):
    out = yield c.lookup("count posts that break rules")
    out = yield c.first("x", 'print(view("/", tag="body")[:600])')
    yield c.done("x", "0")


@expert("forum.v3.sticky_rotation")
def sticky_rotation(c):
    out = yield c.lookups((c.site, "pin a post as announcement"), (c.site, "lock a post"))
    out = yield c.first("x", 'print(view("/", tag="body")[:600])')
    yield c.done("x", "x")


@expert("forum.v3.strike_bans")
def strike_bans(c):
    out = yield c.lookup("ban a member")
    out = yield c.first("x", 'print(view("/", tag="body")[:600])')
    yield c.done("x", "x")
