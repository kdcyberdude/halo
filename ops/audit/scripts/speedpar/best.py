exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
import re
def short(c):
    name,a,out,k=c
    try: aa=json.loads(a)
    except: aa={}
    if name=='browser_open': s=aa.get('url','')
    elif name=='recall_replay': s=aa.get('card_id','')+' '+json.dumps(aa.get('params',{}))[:60]
    elif name=='recall_lookup': s=aa.get('intent','')[:50]
    elif name=='browser_type': s=aa.get('text','')[:30]
    elif name=='browser_click': s=aa.get('ref','')
    elif name=='done': s=str(aa.get('answer',''))[:40]
    else: s=a[:40]
    return f"{name.replace('browser_','b.').replace('recall_','')}[{s}]{'' if not k.endswith('fail') else '!FAIL'}"
tids=sys.argv[1].split(',') if len(sys.argv)>1 else sorted(BUD)
runs=sys.argv[2].split(',') if len(sys.argv)>2 else list(R)
for tid in tids:
    print('=====',tid,'budget',BUD[tid],'par',PAR[tid])
    rows=[(n,r) for n in runs for r in R[n] if r['template_id']==tid and r['condition']=='warm' and r['success'] and r['feasible']!=False]
    rows.sort(key=lambda x:x[1]['n_turns'])
    for n,r in rows[:int(sys.argv[3]) if len(sys.argv)>3 else 2]:
        print(f'-- {n} {r["task_id"]} turns={r["n_turns"]}')
        for i,t in enumerate(parse(r)):
            calls=t['calls']
            # compress repeated replays
            cnt=collections.Counter(c[0] for c in calls)
            if len(calls)>4:
                print(f'  T{i+1}: {len(calls)} calls', dict(cnt), short(calls[0]), short(calls[-1]))
            else:
                print(f'  T{i+1}:', ' | '.join(short(c) for c in calls) or 'NUDGE '+t['text'][:80])
