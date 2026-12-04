import sys, json, collections, re; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import BROWSER, CARD
def sig(m, methods):
    out=[]
    for tc in m.get('tool_calls') or []:
        n=tc['function']['name']; a=tc['function']['arguments']; a=a if isinstance(a,dict) else json.loads(a or '{}')
        if n=='recall_replay': out.append('replay-GET' if methods.get(a.get('card_id'))=='GET' else 'replay-MUT')
        elif n in BROWSER: out.append('browse')
        elif n=='recall_lookup': out.append('lookup')
        else: out.append(n)
    if not out: return 'no-call'
    c=collections.Counter(out); return '+'.join(f'{k}x{v}' if v>1 else k for k,v in sorted(c.items()))
def coarse(s):
    if s=='no-call': return s
    parts=set(p.split('x')[0] for p in s.split('+'))
    return '+'.join(sorted(parts))
for rnd,fb in [('r1',0),('r2',0.3)]:
    G=[json.loads(l) for l in open(f'/Users/kd/Desktop/proj/halo/data/grpo-v2-{rnd}/train.jsonl')]
    pairs=collections.Counter(); idx=collections.Counter(); same_turns=0; allsucc=0; tokonly=0
    pair_by_type=collections.defaultdict(collections.Counter)
    for g in G:
        rs=g['rewards']; bi=max(range(len(rs)),key=lambda i:rs[i]); wi=min(range(len(rs)),key=lambda i:rs[i])
        def turns(c):
            methods={}
            for m in c:
                if m['role']=='tool':
                    for cid,meth in CARD.findall(str(m['content'])): methods[cid]=meth
            return [sig(m,methods) for m in c if m['role']=='assistant']
        tb,tw=turns(g['completions'][bi]),turns(g['completions'][wi])
        succ=[r>0.45 for r in rs]
        typ='mixed' if any(succ) and not all(succ) else ('all_success' if all(succ) else 'all_fail')
        if typ=='all_success':
            allsucc+=1
            if len(tb)==len(tw): same_turns+=1
        k=next((i for i in range(min(len(tb),len(tw))) if tb[i]!=tw[i]), None)
        if k is None: 
            pair_by_type[typ][('(prefix)', f'len {len(tb)} vs {len(tw)}')]+=1; continue
        idx[k]+=1
        pair_by_type[typ][(coarse(tb[k]),coarse(tw[k]))]+=1
    print(f'## {rnd}: divergence turn index (0=first assistant turn):', sorted(idx.items()))
    print(f'   all-success groups: {allsucc}; best and worst same #turns: {same_turns} (ranking decided by tokens/errors only)')
    for typ,c in pair_by_type.items():
        print(f'   [{typ}] top divergences (best choice | worst choice):')
        for (b,w),v in c.most_common(8): print(f'      {v:4d}  {b:28s} | {w}')
