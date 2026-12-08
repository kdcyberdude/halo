"""Fold an attention-only LoRA adapter into a copy of the release-format Inkling-2-Mini checkpoint.

runs/fold_lora_release.py (the path served so far) rewrites the whole 18 GB shard and needs a Halo-merged checkpoint
to find the tensor names. Here the names come from that script's mapping (checked there numerically on 120/120
modules), and only the adapted tensors' bytes are rewritten: out_dir gets a copy of the base's weight shard once, then
every fold reads the base tensor at its byte range, adds B@A*alpha/r and writes the result at the same range of the
copy. Files the fold never writes (config, tokenizer, the DSpark draft head) are hard links to the base's.
numpy only; bf16 is handled on its bit pattern (round to nearest even, as torch's .to(bfloat16)).

fold()          out_dir = base + adapter; the same out_dir can be folded again (always from the base)
fold_version()  root/v<version>, built beside its name and renamed into place: never half-written
prune()         keep the newest K of those"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import time
from pathlib import Path

import numpy as np

NAMES = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "relative_position_bias": "wr_du", "o_proj": "wo_ud"}
FOLD_MAP = "lora_fold_map.json"
FOLD_SOURCE = "lora_fold_source.json"
_DTYPES = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "BF16": np.uint16}


def release_name(module: str) -> str:
    """PEFT module name (Halo's live tree) -> release tensor name."""
    k = re.sub(r"^base_model\.model\.", "", module).replace(".language_model.", ".llm.").replace(".self_attn.", ".attn.")
    k = re.sub(r"\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear$", lambda m: "." + NAMES[m.group(1)], k)
    return k + ".weight"


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = (bits.astype(np.uint64) + 0x7FFF + ((bits >> 16) & 1)) >> 16  # round to nearest, ties to even
    return np.where(np.isnan(x), np.uint64(0x7FC0), rounded).astype(np.uint16)


def read_header(path) -> tuple[dict, int]:
    """A safetensors file's header and the offset its data starts at."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


def read_tensor(f, header: dict, base: int, name: str) -> np.ndarray:
    """As float32 (bf16 widened), whatever the stored dtype."""
    info = header[name]
    begin, end = info["data_offsets"]
    f.seek(base + begin)
    raw = np.frombuffer(f.read(end - begin), dtype=_DTYPES[info["dtype"]]).reshape(info["shape"])
    return bf16_to_f32(raw) if info["dtype"] == "BF16" else raw.astype(np.float32)


def to_bytes(x: np.ndarray, dtype: str) -> bytes:
    return (f32_to_bf16(x) if dtype == "BF16" else x.astype(_DTYPES[dtype])).tobytes()


def write_safetensors(path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """{name: (dtype name, float32 array)}; used by the tests and the fake trainer."""
    header, blobs, at = {}, [], 0
    for name, (dtype, x) in tensors.items():
        b = to_bytes(np.asarray(x, dtype=np.float32), dtype)
        header[name] = {"dtype": dtype, "shape": list(np.shape(x)), "data_offsets": [at, at + len(b)]}
        blobs.append(b)
        at += len(b)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def adapter_factors(adapter_dir) -> tuple[float, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """(alpha/r, {release tensor name: (B, A)}) from a PEFT adapter directory. Raises on anything in it that this fold
    would not apply (another scaling rule, per-module ranks, tensors beside lora_A / lora_B)."""
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    odd = [k for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save") if cfg.get(k)]
    if odd:
        raise ValueError(f"{adapter_dir}: adapter_config sets {odd}; the fold only knows W + B@A*lora_alpha/r")
    scale = cfg["lora_alpha"] / cfg["r"]
    path = adapter_dir / "adapter_model.safetensors"
    header, base = read_header(path)
    header.pop("__metadata__", None)
    mods = sorted({k.split(".lora_")[0] for k in header if ".lora_A" in k})
    if not mods:
        raise ValueError(f"{path}: no LoRA tensors")
    other = sorted(set(header) - {f"{m}.lora_{x}.weight" for m in mods for x in "AB"})
    if other:
        raise ValueError(f"{path}: {len(other)} tensors the fold does not apply, e.g. {other[:3]}")
    out = {}
    with open(path, "rb") as f:
        for m in mods:
            a = read_tensor(f, header, base, f"{m}.lora_A.weight")
            b = read_tensor(f, header, base, f"{m}.lora_B.weight")
            out[release_name(m)] = (b, a)
    return scale, out


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _source(base_dir, adapter_dir) -> dict:
    """What a folded checkpoint was made from."""
    adapter_dir = Path(adapter_dir)
    return {"base": str(Path(base_dir).resolve()), "adapter_sha256": sha256(adapter_dir / "adapter_model.safetensors"),
            "adapter_config_sha256": sha256(adapter_dir / "adapter_config.json")}


def _place(src: Path, dst: Path, private: bool) -> str | None:
    """dst = the base's file: its own copy when the fold will write into it, else a hard link (a copy where links
    cannot be made). Returns what was done, None when dst was already right."""
    if dst.exists():
        linked = os.path.samefile(src, dst)
        if dst.stat().st_size == src.stat().st_size and not (linked and private):
            return None
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not private:
        try:
            os.link(src, dst)
            return "linked"
        except OSError:  # another filesystem
            pass
    shutil.copyfile(src, dst)
    return "copied"


def fold(base_dir, adapter_dir, out_dir) -> dict:
    """out_dir becomes base + adapter. Returns {"tensors": rewritten, "zero": modules whose delta is exactly zero (B = 0;
    they keep the base's bytes), "copied": files newly placed in out_dir, "linked": how many of those as hard links,
    "seconds"}. Raises before anything is written if a LoRA module has no release tensor of its shape: a silent skip
    would serve a policy that is not the trained one."""
    t0, base_dir, out_dir = time.monotonic(), Path(base_dir), Path(out_dir)
    if out_dir.resolve() == base_dir.resolve():
        raise ValueError("fold: out_dir is the base checkpoint")
    scale, deltas = adapter_factors(adapter_dir)
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    missing = [k for k in deltas if k not in index]
    if missing:
        raise ValueError(f"{len(missing)} LoRA modules have no release tensor, e.g. {missing[:3]}")
    headers = {shard: read_header(base_dir / shard) for shard in {index[k] for k in deltas}}
    for k, (b, a) in deltas.items():
        shape = tuple(headers[index[k]][0][k]["shape"])
        if (b.shape[0], a.shape[1]) != shape:
            raise ValueError(f"{k}: adapter delta {(b.shape[0], a.shape[1])} vs release tensor {shape}")
    n_modules = len(deltas)
    deltas = {k: (b, a) for k, (b, a) in deltas.items() if b.any() and a.any()}
    prev = out_dir / FOLD_MAP
    restore = set(json.loads(prev.read_text())) - set(deltas) if prev.exists() else set()  # folded before, not now
    by_shard: dict[str, list[str]] = {}
    for k in list(deltas) + sorted(restore):
        by_shard.setdefault(index[k], []).append(k)
    placed = {"copied": 0, "linked": 0}
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]  # .cache: the download's bookkeeping
        for fn in sorted(files):
            rel = (Path(root) / fn).relative_to(base_dir)
            if not fn.startswith("."):
                did = _place(base_dir / rel, out_dir / rel, private=str(rel) in by_shard)
                if did:
                    placed[did] += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    for shard, keys in by_shard.items():
        header, base = headers.get(shard) or read_header(base_dir / shard)
        if os.path.samefile(base_dir / shard, out_dir / shard):
            raise RuntimeError(f"fold: {out_dir / shard} is the base's own file; refusing to write into it")
        with open(base_dir / shard, "rb") as src, open(out_dir / shard, "r+b") as dst:
            for k in keys:
                w = read_tensor(src, header, base, k)
                if k in deltas:  # one delta at a time: all of Mini's at once are 3.4 GB, which on the box (little
                    w = w + (deltas[k][0] @ deltas[k][1]) * scale  # free memory) took 50-200 s to allocate
                dst.seek(base + header[k]["data_offsets"][0])
                dst.write(to_bytes(w, header[k]["dtype"]))
            dst.flush()
            os.fsync(dst.fileno())
    source = _source(base_dir, adapter_dir)
    for name, value in ((FOLD_SOURCE, source), (FOLD_MAP, sorted(deltas))):  # the map last: it marks the fold complete
        tmp = out_dir / (name + ".tmp")
        tmp.write_text(json.dumps(value))
        os.replace(tmp, out_dir / name)
    return {"tensors": len(deltas), "zero": n_modules - len(deltas), "copied": placed["copied"] + placed["linked"],
            "linked": placed["linked"], **source, "seconds": round(time.monotonic() - t0, 2)}


def fold_version(base_dir, adapter_dir, root, version: int) -> tuple[Path, dict]:
    """root/v<version> = base + adapter, complete or absent: it is built as v<version>.tmp and renamed. One that exists
    is reused if it was folded from this base and these adapter files (by hash), and replaced otherwise."""
    out = Path(root) / f"v{version:05d}"
    if (out / FOLD_MAP).exists() and (out / FOLD_SOURCE).exists():
        source = json.loads((out / FOLD_SOURCE).read_text())
        if source == _source(base_dir, adapter_dir):
            return out, {**source, "reused": True, "seconds": 0.0}
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    info = fold(base_dir, adapter_dir, tmp)
    shutil.rmtree(out, ignore_errors=True)
    os.rename(tmp, out)
    return out, info


def prune(root, keep: int, protect=()) -> list[str]:
    """Delete the folded checkpoints root/v<number> except the `keep` newest and the paths in `protect` (the one being
    served). Returns what was removed. Files shared with the base only lose a link."""
    found = sorted((int(p.name[1:]), p) for p in Path(root).glob("v*") if p.is_dir() and p.name[1:].isdigit())
    safe = {p.resolve() for _, p in found[len(found) - max(0, keep):]} | {Path(p).resolve() for p in protect}
    gone = [p for _, p in found if p.resolve() not in safe]
    for p in gone:
        shutil.rmtree(p)
    return [str(p) for p in gone]


if __name__ == "__main__":
    import sys

    print(fold(*sys.argv[1:4]))
