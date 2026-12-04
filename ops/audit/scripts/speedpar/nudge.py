exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
for n in ['base','grpo1','ds_v2cal_tr','ds_chore_tr','glm_chore_tr']:
    k=0; ex=[]; td=0; mx=collections.Counter()
    for r in R[n]:
        if r['condition']!='warm': continue
        if r.get('text_done'): td+=1
        for t in parse(r):
            mx[min(len(t['calls']),10)]+=1
            if t['nudge']:
                k+=1
                if len(ex)<3: ex.append(t['text'][:150].replace('\n',' '))
    print(n,'nudge turns',k,'text-done eps',td,'calls/turn hist',dict(sorted(mx.items())),ex)
