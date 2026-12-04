import json, re, statistics, collections
PAR=json.load(open("/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts/par.json"))
BROWSER = {"browser_open","browser_click","browser_type","browser_select","browser_snapshot"}
CARD = re.compile(r"card (\S+): (GET|POST|PUT|DELETE|PATCH)")
GIVEUP = re.compile(r"not possible|cannot be (done|completed)|impossible|unable to|could not|couldn't|does not exist|doesn't exist|no such|not found|cannot", re.I)

def cat(name):
    if name in BROWSER: return "browse"
    return {"recall_lookup":"lookup","recall_replay":"replay","python":"python","done":"done"}.get(name,"other")

def feats(r):
    tr = r["trajectory"]
    methods = {}
    turns = []  # list of (calls[(name,args,out)], content)
    outs = {m.get("tool_call_id"): m["content"] for m in tr if m["role"]=="tool"}
    nudges = sum(1 for m in tr[2:] if m["role"]=="user")
    for m in tr:
        if m["role"]=="tool":
            for cid, meth in CARD.findall(str(m["content"])): methods[cid]=meth
    for m in tr:
        if m["role"]!="assistant": continue
        calls=[]
        for tc in m.get("tool_calls") or []:
            try: a=json.loads(tc["function"]["arguments"] or "{}")
            except Exception: a={}
            if not isinstance(a,dict): a={}
            calls.append((tc["function"]["name"], a, str(outs.get(tc["id"],""))))
        turns.append((calls, m.get("content") or ""))
    f = {}
    f["turns"]=len(turns)
    first = next((c[0][0] for c,_ in turns if c), "none")
    f["first"] = {"recall_lookup":"lookup","browser_snapshot":"snapshot","browser_open":"open"}.get(first, first)
    ct = [c for c,_ in turns if c]
    f["calls_per_turn"] = statistics.fmean(len(c) for c in ct) if ct else 0
    nd = [c for c in ct if not all(x[0]=="done" for x in c)]
    f["max_calls_turn"] = max((len(c) for c in ct), default=0)
    f["multi_call_turn_share"] = sum(len(c)>1 for c in nd)/len(nd) if nd else 0
    for k in ["lookup","replay","browse","python"]:
        f["turnshare_"+k] = sum(any(cat(x[0])==k for x in c) for c in ct)/len(ct) if ct else 0
        f["n_"+k] = sum(cat(x[0])==k for c in ct for x in c)
    f["used_python"] = f["n_python"]>0
    f["used_replay"] = f["n_replay"]>0
    f["text_chars"] = sum(len(t) for _,t in turns)
    f["answer_chars"] = len(r.get("answer") or "")
    # replays
    rep=[]; idx=0
    for ti,(c,_) in enumerate(turns):
        for name,a,o in c:
            if name=="recall_replay":
                cid=a.get("card_id"); meth=methods.get(cid,"?")
                ok = "check_passed: True" in o
                rep.append((ti,cid,meth,ok,o.startswith("error")))
    mut_ok=[x for x in rep if x[2]!="GET" and x[3]]
    f["mut_replays"]=sum(1 for x in rep if x[2]!="GET")
    f["get_replays"]=sum(1 for x in rep if x[2]=="GET")
    f["replay_fail"]=sum(1 for x in rep if not x[3])
    # verify: browser call or GET replay in a turn after the last successful mutating replay
    if mut_ok:
        last=max(x[0] for x in mut_ok)
        ver=[x for c,_ in turns[last+1:] for x in c if cat(x[0])=="browse" or (x[0]=="recall_replay" and methods.get(x[1].get("card_id"))=="GET")]
        f["verify_after_replay"]= len(ver)>0
        f["verify_calls"]=len(ver)
    else:
        f["verify_after_replay"]=None; f["verify_calls"]=None
    # read before first mutating replay (browse or GET replay or python)
    fm = next((x[0] for x in rep if x[2]!="GET"), None)
    if fm is not None:
        f["read_before_mut"] = any(cat(x[0])=="browse" or (x[0]=="recall_replay" and methods.get(x[1].get("card_id"))=="GET") for c,_ in turns[:fm+1] for x in c if not (x[0]=="recall_replay" and methods.get(x[1].get("card_id"))!="GET"))
    else: f["read_before_mut"]=None
    # browse fallback after a replay was used
    f["browse_after_replay_fail"] = None
    # errors and recovery
    errs=0; retry_same=0; switch_browse=0; end_after=0; err_events=0
    for ti,(c,_) in enumerate(turns):
        bad=[(n,a) for n,a,o in c if o.startswith("error") or (n=="recall_replay" and "check_passed: False" in o)]
        if not bad: continue
        err_events+=1; errs+=len(bad)
        nxt = turns[ti+1][0] if ti+1<len(turns) else []
        names={x[0] for x in nxt}
        if any(n in names for n,_ in bad): retry_same+=1
        elif names & BROWSER: switch_browse+=1
        elif "done" in names or not nxt: end_after+=1
    f["err_events"]=err_events; f["retry_same"]=retry_same; f["switch_browse"]=switch_browse; f["end_after_err"]=end_after
    f["tool_errors"]=sum(1 for c,_ in turns for x in c if x[2].startswith("error"))
    f["nudges"]=nudges
    called_done = any(x[0]=="done" for c,_ in turns for x in c)
    f["finished"]=called_done
    err = r.get("error") or ""
    f["hit_turn_limit"] = "max turns" in err
    f["no_tool_exit"] = "no tool call" in err
    inf = "infeasible" in r["grade_detail"]
    f["infeasible"]=inf
    f["claims_impossible"] = bool(called_done and GIVEUP.search(r.get("answer") or ""))
    f["gave_up_feasible"] = (not inf) and f["claims_impossible"]
    f["success"]=bool(r["success"])
    par = r.get("par_turns") or PAR.get(r["template_id"])
    f["fast"]=bool(r["success"] and r["condition"]=="warm" and r["n_turns"]<=par) if "fast_success" not in r else bool(r["fast_success"])
    f["n_turns"]=r["n_turns"]; f["par"]=r.get("par_turns")
    f["prompt_tokens"]=r.get("prompt_tokens",0); f["completion_tokens"]=r.get("completion_tokens",0)
    f["wall"]=r.get("wall_time_s",0)
    f["collateral"] = "collateral=[]" not in r["grade_detail"]
    f["infeasible_changed"] = inf and ("collateral=[]" not in r["grade_detail"])
    f["n_lookup_distinct"] = len({(x[1].get("site"),x[1].get("intent")) for c,_ in turns for x in c if x[0]=="recall_lookup"})
    return f

def load(path):
    return [json.loads(l) for l in open(path)]

PAGE = re.compile(r"[?&]page=(\d+)")
def feats2(r):
    tr=r["trajectory"]; f=feats(r)
    outs = {m.get("tool_call_id"): str(m["content"]) for m in tr if m["role"]=="tool"}
    methods={}
    for m in tr:
        if m["role"]=="tool":
            for cid, meth in CARD.findall(str(m["content"])): methods[cid]=meth
    A=[m for m in tr if m["role"]=="assistant"]
    f["stall_turns"]=sum(1 for m in A if not m.get("tool_calls"))
    rt=[m for m in A if any(tc["function"]["name"]=="recall_replay" for tc in m.get("tool_calls") or [])]
    f["replay_turns"]=len(rt)
    f["replays_per_replay_turn"]= f["n_replay"]/len(rt) if rt else None
    bt=[m for m in A if any(tc["function"]["name"] in BROWSER for tc in m.get("tool_calls") or [])]
    f["browse_turns"]=len(bt)
    f["browse_per_browse_turn"]=f["n_browse"]/len(bt) if bt else None
    pages=set(); 
    for m in A:
        for tc in m.get("tool_calls") or []:
            a=tc["function"]["arguments"] or ""
            for p in PAGE.findall(a): pages.add(int(p))
            if '"page"' in a:
                mm=re.search(r'"page"\s*:\s*"?(\d+)',a)
                if mm: pages.add(int(mm.group(1)))
    f["max_page"]=max(pages) if pages else 1
    f["paginates"]=f["max_page"]>=2
    # pattern
    nb, nr = f["n_browse"], f["n_replay"]
    mut = f["mut_replays"]
    if nr==0 and nb==0: pat="no-action"
    elif nr==0: pat="browser-only"
    elif nb==0: pat="replay-only"
    else:
        # browse before first replay?  browse after last replay?
        seq=[]
        for m in A:
            for tc in m.get("tool_calls") or []:
                n=tc["function"]["name"]
                if n in BROWSER: seq.append("b")
                elif n=="recall_replay": seq.append("r")
        fr=seq.index("r"); lr=len(seq)-1-seq[::-1].index("r")
        before = "b" in seq[:fr]; after="b" in seq[lr+1:]
        pat = "browse->replay" if before and not after else ("replay->browse" if after and not before else "mixed")
    f["pattern"]=pat
    return f
