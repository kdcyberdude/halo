exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
for g,ns in {'base':['base'],'grpo1':['grpo1'],'API lived-in (chore)':['ds_chore_tr','ds_chore_te','glm_chore_tr','glm_chore_te']}.items():
    tot=miss=0; multi=0; per=collections.Counter(); nl=collections.Counter()
    for n in ns:
        for r in R[n]:
            if r['condition']!='warm': continue
            ts=parse(r)
            lk=[c for t in ts for c in t['calls'] if c[0]=='recall_lookup']
            nl[len(lk)]+=1
            if not lk: continue
            first_turn=next(i for i,t in enumerate(ts) if any(c[0]=='recall_lookup' for c in t['calls']))
            first_out=' '.join(c[2] for c in ts[first_turn]['calls'] if c[0]=='recall_lookup')
            used={json.loads(c[1]).get('card_id') for t in ts for c in t['calls'] if c[3] and c[3].startswith('replay_write') and not c[3].endswith('fail')}
            for u in used:
                tot+=1
                if u not in first_out: miss+=1; per[r['template_id']]+=1
    print(g,'write cards used',tot,'not in first-turn lookup results',miss, dict(per), 'lookups/episode',dict(sorted(nl.items())))
