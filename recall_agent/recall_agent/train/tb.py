"""Scalars to TensorBoard event files and to metrics.jsonl, with no dependency (the Halo image and the rollout
environment do not share one). Format: TFRecord framing with masked CRC32C around hand-encoded Event protos."""
from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path

_CRC_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0x82F63B78 if _c & 1 else _c >> 1
    _CRC_TABLE.append(_c)


def crc32c(data: bytes) -> int:
    c = 0xFFFFFFFF
    for b in data:
        c = _CRC_TABLE[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def _masked(data: bytes) -> int:
    c = crc32c(data)
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _field(num: int, wire: int, payload: bytes) -> bytes:
    return _varint(num << 3 | wire) + (_varint(len(payload)) + payload if wire == 2 else payload)


def event(wall_time: float, step: int, tag: str | None = None, value: float = 0.0, file_version: str | None = None) -> bytes:
    """Event{wall_time=1 (double), step=2 (int64), file_version=3 | summary=5{value=1{tag=1, simple_value=2}}}."""
    body = _field(1, 1, struct.pack("<d", wall_time)) + _field(2, 0, _varint(step))
    if file_version:
        return body + _field(3, 2, file_version.encode())
    val = _field(1, 2, tag.encode()) + _field(2, 5, struct.pack("<f", value))
    return body + _field(5, 2, _field(1, 2, val))


def record(data: bytes) -> bytes:
    head = struct.pack("<Q", len(data))
    return head + struct.pack("<I", _masked(head)) + data + struct.pack("<I", _masked(data))


class Scalars:
    """scalars(values, step) appends to <dir>/events.out.tfevents.* and to <dir>/metrics.jsonl. No file stays open
    between calls (a mounted volume that is synced between machines refuses to reload under open files)."""

    def __init__(self, logdir, name: str = "loop"):
        self.dir = Path(logdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events = self.dir / f"events.out.tfevents.{int(time.time())}.{os.getpid()}.{name}"
        self.events.write_bytes(record(event(time.time(), 0, file_version="brain.Event:2")))

    def scalars(self, values: dict, step: int) -> None:
        now = time.time()
        values = {tag: float(v) for tag, v in values.items() if v is not None}
        with open(self.events, "ab") as f:
            f.write(b"".join(record(event(now, int(step), tag, v)) for tag, v in values.items()))
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write("".join(json.dumps({"t": round(now, 3), "step": int(step), "tag": tag, "value": v}) + "\n"
                            for tag, v in values.items()))

    def close(self) -> None:
        pass
