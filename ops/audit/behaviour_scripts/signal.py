import sys, json, collections, itertools; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from habits import habits
from waste import waste
from q1 import D, mean
def L(p): return [json.loads(l) for l in open(p)]
def vis_tokens(r):
    n=0
    for m in r['trajectory']:
        if m['role']=='assistant':
            n+=len(m.get('content') or '')
            for tc in m.get('tool_calls') or []: n+=len(tc['function']['name'])+len(tc['function']['arguments'] or '')
    return n/3.5
def reward(r, fast):
    A=sum(1 for m in r['trajectory'] if m['role']=='assistant')
    errs=sum(1 for m in r['trajectory'] if m['role']=='tool' and str(m['content']).startswith('error:'))
    bonus=fast if (r['success'] and r['n_turns']<=r['par_turns']) else 0
    return float(r['success'])+bonus-min(0.4,0.03*A+0.02*vis_tokens(r)/1000+0.05*errs)
def feats_all(r):
    h=habits(r); w=waste(r); f=feats2(r)
    return {'first turn multi-call':h['first_multi'],'first turn = lookup alone':w['first_lookup_alone'],'any parallel reads':h['par_reads'],'URL query built':h['url_query'],
            'numeric notes in text':h['notes'],'GET replay used':h['get_replay'],'all mutations in 1 turn':h['batch_all'],'verifies after replay':f['verify_after_replay'],
            'python used':f['used_python'],'>=2 single-read turns':w['single_read_turns']>=2,'>=2 lookups':f['n_lookup']>=2,'browser-only (no replay)':f['pattern']=='browser-only',
            'calls done':f['finished']}
for name,path,fast in [('r1 (base samples)','mini_v2-r1',0.0),('r2 (round-1 samples)','mini_v2-r2',0.3)]:
    rs=L(D%path); G=collections.defaultdict(list)
    for r in rs: G[r['task_id']].append(r)
    agg=collections.defaultdict(lambda:[0,0,0]); present=collections.Counter(); ng=0
    gtype=collections.Counter()
    for t,eps in G.items():
        if len(eps)<2: continue
        ng+=1
        F=[feats_all(r) for r in eps]; Rw=[reward(r,fast) for r in eps]
        s=[r['success'] for r in eps]; gtype['mixed' if any(s) and not all(s) else ('all success' if all(s) else 'all fail')]+=1
        for k in F[0]:
            vals=[f[k] for f in F]
            if any(v is True for v in vals): present[k]+=1
            for i,j in itertools.combinations(range(len(eps)),2):
                a,b=F[i][k],F[j][k]
                if a is None or b is None or a==b or abs(Rw[i]-Rw[j])<0.02: continue
                hi = i if Rw[i]>Rw[j] else j
                agg[k][0]+=1; agg[k][1]+= (F[hi][k] is True)
    print(f'\n### {name}: {ng} groups {dict(gtype)}')
    print('| habit | groups where >=1 sample has it | discordant pairs | P(higher-reward sample has habit) |'); print('|---|---|---|---|')
    for k in F[0]:
        n,w,_=agg[k]
        print(f'| {k} | {present[k]/ng:.2f} | {n} | {w/n if n else float("nan"):.2f} |')
