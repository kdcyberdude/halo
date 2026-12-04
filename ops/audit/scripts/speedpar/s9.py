exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
def ttype(t):
    ks=set(c[3] for c in t['calls'])
    if t['nudge']: return 'nudge'
    w=any(k.startswith('replay_write') for k in ks)
    rd=any(k in('browse','replay_get','replay_get_fail') for k in ks)
    lk='lookup' in ks; py='python' in ks; dn='done' in ks
    s=[]
    if lk: s.append('L')
    if rd: s.append('R')
    if py: s.append('P')
    if w: s.append('W')
    if dn: s.append('D')
    return '+'.join(s)
run=sys.argv[1]; only_slow=len(sys.argv)>2
for tid in sorted(BUD):
    rows=[r for r in R[run] if r['template_id']==tid and r['condition']=='warm' and r['success']]
    if only_slow: rows=[r for r in rows if not r['fast']]
    for r in rows:
        ts=parse(r)
        print(f"{tid:42} p{r['par']} n{r['n_turns']} {'F' if r['fast'] else 'S'} {'inf' if r['feasible']==False else '   '} ", ' '.join(ttype(t)+f"({len(t['calls'])})" for t in ts))
