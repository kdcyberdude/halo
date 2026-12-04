import json, os, sys, time, urllib.request, concurrent.futures as cf
U = sys.argv[1].rstrip("/") + "/v1/chat/completions"; K = os.environ.get(sys.argv[2], "x")
def one(i, n=400):
    b = json.dumps({"model": "mini", "messages": [{"role": "user", "content": f"Write a 300-word story #{i}."}], "max_tokens": n}).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request(U, b, {"Content-Type": "application/json", "Authorization": f"Bearer {K}"}), timeout=900))
for _ in range(60):
    try: one(0, 5); break
    except Exception: time.sleep(15)
t = time.time(); r = one(0); print(f"single: {r['usage']['completion_tokens']/(time.time()-t):.0f} tok/s")
t = time.time()
with cf.ThreadPoolExecutor(16) as ex: rs = list(ex.map(one, range(16)))
tok = sum(x["usage"]["completion_tokens"] for x in rs); print(f"16x: {tok/(time.time()-t):.0f} tok/s")
