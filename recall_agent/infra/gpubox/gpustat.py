#!/usr/bin/env python3
"""Runs on the GPU box: summary of the last N minutes of gpu.csv per GPU (mean util/power, share of samples with a
request running, mean gen tok/s, accept length) plus queue state. Exit code 0.
   python3 /alex/halo/gpubox/gpustat.py [MINUTES]     (--idle-alert M: print one line per GPU idle for the last M min)"""
import csv, datetime as dt, glob, os, sys

args = sys.argv[1:]
alert = None
if args[:1] == ["--idle-alert"]:
    alert = float(args[1]); args = args[2:]
mins = float(args[0]) if args else 10
since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=alert or mins)
def _ts(r):  # a power cut can leave a padded/partial line: skip it
    try:
        return dt.datetime.fromisoformat((r.get("ts") or "").strip().replace("Z", "+00:00"))
    except ValueError:
        return None
rows = [r for r in csv.DictReader(open("/alex/halo/gpubox/gpu.csv", errors="replace")) if (t := _ts(r)) and t >= since]
f = lambda x: float(x) if x not in ("", None) else 0.0
by = {}
for r in rows:
    by.setdefault(r["gpu"], []).append(r)
import json
def _jobs(state):
    out = []
    for p in glob.glob(f"/alex/halo/q/{state}/*.json"):
        try:
            out.append(json.load(open(p)))
        except (OSError, ValueError):
            pass
    return out
pend_all = _jobs("pending")
pending = {g: sum(j["gpu"] in ("any", g) for j in pend_all) for g in by}
active = {g: [j["id"] for j in _jobs("running") if str(j.get("ran_on", j.get("gpu"))) == g] for g in by}
for g, rs in sorted(by.items()):
    busy = sum(f(r["running"]) > 0 or f(r["util"]) > 30 for r in rs) / len(rs)
    if alert is not None:
        if busy < 0.05:
            print(f"IDLE gpu{g}: no requests and <30% util for {alert:.0f} min; queue pending={pending[g]} running={active[g]}")
        continue
    mean = lambda k: sum(f(r[k]) for r in rs) / len(rs)
    print(f"gpu{g}: busy {busy:4.0%} util {mean('util'):3.0f}% power {mean('power_w'):3.0f} W  running {mean('running'):4.1f} "
          f"queued {mean('queued'):4.1f} gen {mean('gen_tok_s'):5.0f} tok/s  kv {mean('kv_use'):.0%}  cache-hit "
          f"{mean('cache_hit'):.0%}  accept {mean('accept_len'):.2f} | queue pending {pending[g]} running {active[g]}")
