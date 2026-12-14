"""Dated routing notices in the RecallBench v5 Mail archive."""

from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from random import Random

DESKS = {"shop": "Commerce", "forge": "Engineering", "forum": "Community", "network": "People", "mail": "Office"}
SENDER = "dispatch@operations.example"


@dataclass(frozen=True)
class Notice:
    effective: str
    approved: bool
    reference: str
    volume: int
    exceptions: int
    both: bool
    lead: str
    coordinator: str

    def recipient(self, a, b):
        high, flagged = a >= self.volume, b >= self.exceptions
        escalate = (high and flagged) if self.both else (high or flagged)
        return self.lead if escalate else self.coordinator

    def body(self):
        conjunction = "and" if self.both else "or"
        return (f"{'Approved' if self.approved else 'Proposed'} for {self.effective}. "
                f"If A is at least {self.volume} {conjunction} B is at least {self.exceptions}, "
                f"route the report to {self.lead}. Otherwise use {self.coordinator}. "
                f'Use the subject "{self.reference}".')


def notices(seed, contacts, desk):
    r = Random(f"routing:{seed}:{desk}")
    names = Counter(c["name"] for c in contacts)
    # Two successive shifts, an expired policy, a future one and an unapproved change.
    offsets = [r.randint(-18, -12), r.randint(-6, -1), r.randint(1, 5), r.randint(6, 15), 0]
    people = r.sample([n for n, count in names.items() if count == 1], 2 * len(offsets))
    refs = r.sample(range(1000, 10000), len(offsets))
    rows = []
    for offset, ref in zip(offsets, refs, strict=True):
        day = date(2026, 12, 4) + timedelta(days=offset)
        rows.append(Notice(day.isoformat(), offset != 0, f"{desk}-{ref}", r.randint(8, 30), r.randint(3, 12),
                           r.choice([True, False]), people.pop(), people.pop()))
    r.shuffle(rows)
    return rows


def add_notices(seed, data):
    messages = data["messages"]
    mid = max(m["id"] for m in messages)
    for desk in DESKS.values():
        for minute, notice in enumerate(notices(seed, data["contacts"], desk)):
            mid += 1
            messages.append({
                "id": mid, "thread_id": mid, "sender_name": "Operations", "sender_email": SENDER,
                "subject": f"{desk} routing", "body": notice.body(), "received": f"2026-12-03 10:{minute:02}",
                "to_addr": data["users"][0]["email"], "cc": "", "folder": "archive", "label": "",
                "is_read": 1, "snoozed_until": None, "starred": 0, "list_id": None, "reported": None,
            })
