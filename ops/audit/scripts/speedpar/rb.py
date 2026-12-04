exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
for g,ns in {'base':['base'],'grpo1':['grpo1'],'DS+GLM':['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te','glm_chore_tr','glm_chore_te']}.items():
    rt=rt1=0; wt=wt1=0; wcalls=0; rcalls=0; nwr=0
    for n in ns:
        for r in R[n]:
            if r['condition']!='warm': continue
            for i,t in enumerate(parse(r)):
                if i==0: continue
                ks=[c[3] for c in t['calls']]
                w=[k for k in ks if k.startswith('replay_write')]
                rd=[k for k in ks if k in('browse','replay_get','replay_get_fail')]
                if w: wt+=1; wt1+= len(w)==1; wcalls+=len(w)
                elif rd: rt+=1; rt1+= len(rd)==1; rcalls+=len(rd)
    print(f"{g}: read turns (after T1) {rt}, single-read {rt1} ({rt1/rt:.0%}), reads/turn {rcalls/rt:.2f} | write turns {wt}, single-write {wt1} ({wt1/max(wt,1):.0%}), writes/turn {wcalls/max(wt,1):.2f}")
