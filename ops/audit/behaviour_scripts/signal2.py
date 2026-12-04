import sys, json, collections, itertools; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from signal import reward, L, D, feats2, waste, habits
for name,path,fast in [('r1','mini_v2-r1',0.0),('r2','mini_v2-r2',0.3)]:
    rs=L(D%path); G=collections.defaultdict(list)
    for r in rs: G[r['task_id']].append(r)
    c=collections.Counter()
    for t,eps in G.items():
        X=[]
        for r in eps:
            f=feats2(r); w=waste(r); h=habits(r)
            reads=f['n_browse']+f['get_replays']; rt=w['read_only_turns']+0.0
            X.append((reward(r,fast), reads, (reads/rt) if rt else None, h['url_query'], f['n_browse']>0))
        for a,b in itertools.combinations(X,2):
            if abs(a[0]-b[0])<0.02: continue
            hi,lo=(a,b) if a[0]>b[0] else (b,a)
            if a[1]>=2 and b[1]>=2 and a[2] and b[2] and a[2]!=b[2]:
                c['par_pairs']+=1; c['par_hi_more_parallel']+= hi[2]>lo[2]
            if a[4] and b[4] and a[3]!=b[3]:
                c['url_pairs']+=1; c['url_hi_has']+= hi[3]
            if a[1]!=b[1]:
                c['reads_pairs']+=1; c['reads_hi_fewer']+= hi[1]<lo[1]
    print(name, dict(c), 'P(hi more parallel | both read>=2)=%.2f'%(c['par_hi_more_parallel']/c['par_pairs']), 'P(hi has URL query | both browse)=%.2f'%(c['url_hi_has']/c['url_pairs']), 'P(hi fewer reads)=%.2f'%(c['reads_hi_fewer']/c['reads_pairs']))
