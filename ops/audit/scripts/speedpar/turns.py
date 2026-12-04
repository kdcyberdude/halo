import re
CARD_RE=re.compile(r"card (\S+): (\w+) (\S+)")
def parse(r):
    """returns list of turns: dict(calls=[(name,args,result,kind)], text)"""
    traj=r['trajectory']; turns=[]; cmap={}
    i=2
    while i<len(traj):
        m=traj[i]
        if m['role']=='assistant':
            t={'calls':[], 'text':m.get('content') or '', 'nudge':not m.get('tool_calls')}
            tcs=m.get('tool_calls') or []
            res={}
            j=i+1
            while j<len(traj) and traj[j]['role']=='tool':
                res[traj[j]['tool_call_id']]=traj[j]['content']; j+=1
            for tc in tcs:
                name=tc['function']['name']; a=tc['function']['arguments']
                out=res.get(tc['id'],'')
                if name=='recall_lookup':
                    for cid,meth,pat in CARD_RE.findall(out): cmap[cid]=(meth,pat)
                t['calls'].append([name,a,out,None])
            turns.append(t); i=j
        else:
            i+=1
    for t in turns:
        for c in t['calls']:
            name,a,out,_=c
            if name=='recall_replay':
                m=re.search(r'"card_id"\s*:\s*"([^"]+)"',a)
                cid=m.group(1) if m else None
                meth=cmap.get(cid,('?',))[0]
                ok='check_passed: True' in out
                err=out.startswith('error')
                c[3]=('replay_get' if meth=='GET' else 'replay_write') + ('' if ok else '_fail')
            elif name.startswith('browser_'): c[3]='browse'
            elif name=='recall_lookup': c[3]='lookup'
            elif name=='python': c[3]='python'
            elif name=='done': c[3]='done'
            else: c[3]='other'
    return turns
