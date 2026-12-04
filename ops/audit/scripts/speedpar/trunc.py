exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
for g,ns in {'base':['base'],'grpo1':['grpo1']}.items():
    n_get=tr=0; by=collections.Counter()
    for n in ns:
        for r in R[n]:
            if r['condition']!='warm': continue
            for t in parse(r):
                for c in t['calls']:
                    if c[3] and c[3].startswith('replay_get'):
                        n_get+=1
                        if c[2].rstrip().endswith('…'): tr+=1; by[r['template_id']]+=1
    print(g,'GET replays',n_get,'truncated at max_resp_get',tr,dict(by))
