#!/usr/bin/env python3
"""GPU job scheduler for the 5090 box: priorities, any-GPU jobs, re-prioritising, and filler work so no GPU idles.

Each GPU has a model server on port 30000+GPU (runs/gpus_serve.sh); jobs are client commands that load it (evals,
practice runs) or maintenance (restart a server with another model). A job sees PORT, BASE_URL and GPU.

  gq.py add [--prio N] [--gpu G|any] NAME 'command'   higher prio runs first (default 0); any = first free GPU
  gq.py filler G 'command' | gq.py filler G --off      low-priority work a GPU runs whenever nothing is pending
                                                       (keep it chunked: a real job waits for the chunk to end)
  gq.py ls [--all]                                     pending (by priority), running, recent done
  gq.py prio ID N | gq.py cancel ID | gq.py log ID [N]
  gq.py worker G                                       one per GPU (started by gq.py start)
  gq.py start                                          start missing workers for all GPUs
  gq.py boot                                           after a reboot / power cut (cron @reboot, gpubox/boot.sh):
                                                       requeue jobs left in running/, start the model containers,
                                                       wait until every server answers, then start the workers
State: /alex/halo/q/{pending,running,done}/<id>.json, logs in /alex/halo/q/logs/<id>.log."""
import json, os, signal, subprocess, sys, time

Q = "/alex/halo/q"
for d in ("pending", "running", "done", "logs", "filler"):
    os.makedirs(f"{Q}/{d}", exist_ok=True)
NGPU = 3


def _load(state):
    out = []
    for f in os.listdir(f"{Q}/{state}"):
        try:
            out.append(json.load(open(f"{Q}/{state}/{f}")))
        except (OSError, ValueError):
            pass
    return out


def _save(state, job):
    tmp = f"{Q}/{state}/.{job['id']}.tmp"
    json.dump(job, open(tmp, "w"), indent=1)
    os.replace(tmp, f"{Q}/{state}/{job['id']}.json")


def _find(jid):
    for st in ("pending", "running", "done"):
        p = f"{Q}/{st}/{jid}.json"
        if os.path.exists(p):
            return st, json.load(open(p))
    sys.exit(f"no job {jid}")


def add(argv):
    prio, gpu = 0, "any"
    while argv and argv[0].startswith("--"):
        k, v, argv = argv[0], argv[1], argv[2:]
        prio, gpu = (int(v), gpu) if k == "--prio" else (prio, v)
    name, cmd = argv
    jid = f"{time.strftime('%m%d-%H%M%S')}-{name}"
    _save("pending", {"id": jid, "name": name, "cmd": cmd, "prio": prio, "gpu": gpu, "added": time.time()})
    print(jid)


def _next(g):
    jobs = [j for j in _load("pending") if j["gpu"] in ("any", str(g))]
    jobs.sort(key=lambda j: (-j["prio"], j["gpu"] == "any", j["added"]))  # this GPU's own jobs before shared ones
    for j in jobs:
        try:  # claim atomically: only one worker wins the rename
            os.rename(f"{Q}/pending/{j['id']}.json", f"{Q}/running/{j['id']}.json")
            return j
        except FileNotFoundError:
            continue
    return None


def _run(job, g):
    env = {**os.environ, "GPU": str(g), "PORT": str(30000 + g), "BASE_URL": f"http://localhost:{30000 + g}/v1",
           "UV_CACHE_DIR": "/alex/halo/uv-cache"}
    job.update(started=time.time(), ran_on=g)
    _save("running", job)
    with open(f"{Q}/logs/{job['id']}.log", "a") as log:
        rc = subprocess.call(["bash", "-lc", job["cmd"]], stdout=log, stderr=subprocess.STDOUT, env=env)
    job.update(ended=time.time(), exit=rc)
    _save("done", job)
    try:
        os.remove(f"{Q}/running/{job['id']}.json")
    except FileNotFoundError:
        pass


def worker(g):
    g = int(g)
    while True:
        job = _next(g)
        if job is None:
            fcmd = f"{Q}/filler/{g}.cmd"
            if os.path.exists(fcmd):
                job = {"id": f"{time.strftime('%m%d-%H%M%S')}-filler{g}", "name": f"filler{g}", "cmd": open(fcmd).read(),
                       "prio": -999, "gpu": str(g), "added": time.time()}
                _save("running", job)
            else:
                time.sleep(2)
                continue
        _run(job, g)


def ls(argv):
    now = time.time()
    pend = sorted(_load("pending"), key=lambda j: (-j["prio"], j["added"]))
    print(f"PENDING {len(pend)}")
    for j in pend:
        print(f"  prio {j['prio']:>4} gpu {j['gpu']:>3}  {j['id']}")
    print("RUNNING")
    for j in _load("running"):
        print(f"  gpu {j.get('ran_on', '?')}  {(now - j.get('started', now)) / 60:5.1f} min  {j['id']}")
    done = sorted(_load("done"), key=lambda j: j.get("ended", 0), reverse=True)
    print("DONE (latest)")
    for j in done[: (None if "--all" in argv else 8)]:
        print(f"  exit {j['exit']} gpu {j['ran_on']} {(j['ended'] - j['started']) / 60:5.1f} min  {j['id']}")
    for g in range(NGPU):
        f = f"{Q}/filler/{g}.cmd"
        if os.path.exists(f):
            print(f"FILLER gpu{g}: {open(f).read()[:100]}")


def start():
    out = subprocess.run(["pgrep", "-af", "gq.py worker"], capture_output=True, text=True).stdout
    for g in range(NGPU):
        if f"gq.py worker {g}" not in out:
            subprocess.Popen(["setsid", "nohup", sys.executable, os.path.abspath(__file__), "worker", str(g)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
            print(f"started worker {g}")


def boot():
    import urllib.request
    out = subprocess.run(["pgrep", "-af", "gq.py worker"], capture_output=True, text=True).stdout
    if "gq.py worker" in out:
        print("workers already running; nothing to do"); return
    for j in _load("running"):  # interrupted by the power cut: fillers are dropped, real jobs go back to pending
        os.remove(f"{Q}/running/{j['id']}.json")
        if j.get("prio", 0) > -999:
            j.pop("started", None); j.pop("ran_on", None)
            j["requeued"] = j.get("requeued", 0) + 1
            _save("pending", j)
            print(f"requeued {j['id']}")
    for g in range(NGPU):
        subprocess.run(["docker", "start", f"halo-mini-gpu{g}"], capture_output=True)
    t0 = time.time()
    left = set(range(NGPU))
    while left and time.time() - t0 < 1800:
        for g in sorted(left):
            try:
                urllib.request.urlopen(f"http://localhost:{30000 + g}/v1/models", timeout=5).read()
                left.discard(g); print(f"server {g} up after {time.time() - t0:.0f}s")
            except Exception:
                pass
        time.sleep(10)
    if left:
        print(f"servers {sorted(left)} not up after 30 min; starting workers anyway")
    start()


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "ls"
    if cmd == "add":
        add(a[1:])
    elif cmd == "ls":
        ls(a[1:])
    elif cmd == "prio":
        st, j = _find(a[1]); assert st == "pending", f"{a[1]} is {st}"; j["prio"] = int(a[2]); _save("pending", j); print("ok")
    elif cmd == "cancel":
        st, j = _find(a[1])
        if st == "pending":
            os.remove(f"{Q}/pending/{a[1]}.json"); print("removed")
        else:
            print(f"{a[1]} is {st}; kill its process by hand if needed")
    elif cmd == "log":
        print(subprocess.run(["tail", f"-{a[2] if len(a) > 2 else 20}", f"{Q}/logs/{a[1]}.log"], capture_output=True, text=True).stdout)
    elif cmd == "filler":
        f = f"{Q}/filler/{a[1]}.cmd"
        if a[2] == "--off":
            os.path.exists(f) and os.remove(f); print("filler off")
        else:
            open(f, "w").write(a[2]); print("filler set")
    elif cmd == "worker":
        worker(a[1])
    elif cmd == "start":
        start()
    elif cmd == "boot":
        boot()
    else:
        sys.exit(__doc__)
