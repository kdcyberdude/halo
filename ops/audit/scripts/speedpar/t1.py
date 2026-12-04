exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
for g,ns in {'base':['base'],'grpo1':['grpo1'],'DS+GLM':['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te','glm_chore_tr','glm_chore_te']}.items():
    c=collections.Counter()
    for n in ns:
        for r in R[n]:
            if r['condition']!='warm': continue
            t=parse(r)[0]; names=[x[0] for x in t['calls']]
            lab=('lookup' if 'recall_lookup' in names else 'no-lookup')+('+open' if any(x in names for x in('browser_open','browser_click','browser_type')) else '')+('+snapshot' if 'browser_snapshot' in names else '')
            c[lab]+=1
    print(g,dict(c))
