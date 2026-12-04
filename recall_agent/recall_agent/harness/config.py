"""Harness settings that decide what the model sees each turn (context use). Defaults live here; a sweep or an
ablation overrides them for one process:

  RECALL_HARNESS='{"max_context_chars": 80000, "diff_snapshots": true}' python -m recall_agent.eval ...

Every eval/rollout row records the settings it ran with (`harness`).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class HarnessConfig:
    max_context_chars: int = 40000  # compaction starts once the conversation text passes this (about 10k tokens)
    keep_snapshots: int = 2         # newest page snapshots left whole when compacting; older ones become a digest
    digest_text_chars: int = 0      # page text kept in a digest, after its title, url and ids (0 = none)
    max_elements: int = 80          # interactive elements listed per snapshot
    max_text: int = 2500            # chars of page text per snapshot
    max_resp_get: int = 3000        # chars returned from a replayed GET (a list page)
    diff_snapshots: bool = False    # after click/type/select on the same page, return only what changed


def load(env: str | None = None) -> HarnessConfig:
    raw = json.loads(env if env is not None else os.environ.get("RECALL_HARNESS") or "{}")
    unknown = set(raw) - {f.name for f in fields(HarnessConfig)}
    if unknown:
        raise ValueError(f"unknown harness settings: {sorted(unknown)}")
    return replace(HarnessConfig(), **raw)


CFG = load()


def as_dict() -> dict:
    return asdict(CFG)
