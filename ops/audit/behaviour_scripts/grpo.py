import sys, json, collections, statistics, re; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import BROWSER, CARD
from q1 import mean
def comp_feats(comp, prompt):
    A=[m for m in comp if m['role']=='assistant']
    calls=[tc for m in A for tc in (m.get('tool_calls') or [])]
    names=[tc['function']['name'] for tc in calls]
    def args(tc):
        a=tc['function']['arguments']; 
        return a if isinstance(a,dict) else (json.loads(a) if a else {})
    done=[args(tc) for tc in calls if tc['function']['name']=='done']
    ans=(done[0].get('answer') if done else None) or ''
    nudges=sum(1 for m in comp if m['role']=='user')
    methods={}
    for m in comp:
        if m['role']=='tool':
            for cid,meth in CARD.findall(str(m['content'])): methods[cid]=meth
    mut=sum(1 for tc in calls if tc['function']['name']=='recall_replay' and methods.get(args(tc).get('card_id'))!='GET')
    reads=sum(1 for tc in calls if tc['function']['name'] in BROWSER or (tc['function']['name']=='recall_replay' and methods.get(args(tc).get('card_id'))=='GET'))
    fails=sum(1 for m in comp if m['role']=='tool' and ('check_passed: False' in str(m['content']) or str(m['content']).startswith('error')))
    return dict(turns=len(A), calls=len(calls), finished=bool(done), ans=ans, ans_len=len(ans), nudges=nudges, mut=mut, reads=reads,
                impossible=bool(re.search(r'not possible|impossible|cannot be|does not exist|doesn\'t exist|no such',ans,re.I)), fails=fails,
                replay=names.count('recall_replay'), browse=sum(n in BROWSER for n in names), lookup=names.count('recall_lookup'),
                text=sum(len(m.get('content') or '') for m in A))
def outcome(R, fast_bonus):
    if R>0.45: 
        return 'success_fast' if (fast_bonus and R>=0.9) else 'success'
    return 'fail'
for rnd, fb in [('r1',0),('r2',0.3)]:
    G=[json.loads(l) for l in open(f'/Users/kd/Desktop/proj/halo/data/grpo-v2-{rnd}/train.jsonl')]
    types=collections.Counter(); rows=[]
    allfail_best=collections.Counter(); allsucc=collections.Counter(); mixed=collections.Counter()
    for g in G:
        rs=g['rewards']; cf=[comp_feats(c,g['prompt']) for c in g['completions']]
        oc=[outcome(r,fb) for r in rs]
        task=g['prompt'][1]['content']
        succ=[o!='fail' for o in oc]
        t='mixed' if any(succ) and not all(succ) else ('all_success' if all(succ) else 'all_fail')
        if t=='all_success' and fb and len(set(oc))>1: t='all_success_fastsplit'
        types[t]+=1
        bi=max(range(len(rs)),key=lambda i:rs[i]); wi=min(range(len(rs)),key=lambda i:rs[i])
        b,w=cf[bi],cf[wi]
        rows.append((t,rs[bi]-rs[wi],b,w,task,oc[bi],oc[wi]))
    print(f'\n## {rnd}: {len(G)} groups', dict(types))
    for t in ['mixed','all_success','all_success_fastsplit','all_fail']:
        X=[x for x in rows if x[0]==t]
        if not X: continue
        print(f'### {t} n={len(X)} mean spread {mean([x[1] for x in X]):.2f}')
        for k in ['turns','calls','reads','mut','replay','browse','lookup','fails','ans_len','text','finished','impossible','nudges']:
            print(f'   {k}: best {mean([float(x[2][k]) for x in X]):.2f}  worst {mean([float(x[3][k]) for x in X]):.2f}')
