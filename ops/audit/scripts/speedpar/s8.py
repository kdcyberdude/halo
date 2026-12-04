exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
# parallelism stats
for n,rows in R.items():
    T=0; multi=0; ncalls=0; ep_multi=0; wt=[]; wcalls=[]
    for r in rows:
        if r['condition']!='warm' or not r['trajectory']: continue
        ts=parse(r); any_m=False
        for t in ts:
            T+=1; k=len(t['calls']); ncalls+=k
            if k>1: multi+=1; any_m=True
            nw=sum(1 for c in t['calls'] if c[3].startswith('replay_write'))
            if nw: wt.append(nw)
        ep_multi+=any_m
    nw=len([r for r in rows if r['condition']=='warm'])
    print(f"{n:14} turns {T} multi-call turns {multi/T:.2f} calls/turn {ncalls/T:.2f} episodes with a multi-call turn {ep_multi}/{nw}  write-replay turns {len(wt)} mean writes/turn {sum(wt)/max(1,len(wt)):.2f} single-write turns {sum(1 for x in wt if x==1)}")
