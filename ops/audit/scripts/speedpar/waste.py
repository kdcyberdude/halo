exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/ideal.py').read())
from urllib.parse import urlsplit, parse_qsl
def url_of(c):
    name,a,out,k=c
    try: aa=json.loads(a)
    except: return None
    if name=='browser_open': 
        u=aa.get('url','')
        sp=urlsplit(u); return sp.path, tuple(sorted(parse_qsl(sp.query)))
    if name=='recall_replay' and k.startswith('replay_get'):
        p=aa.get('params') or {}
        if isinstance(p,str):
            try: p=json.loads(p)
            except: p={}
        return aa.get('card_id'), tuple(sorted((str(x),str(y)) for x,y in p.items()))
    return None
def classify(r):
    ts=parse(r)
    labels=[]
    seen=set(); seen_nopage=set()
    first_write=None; lookups_done=False; prev_write_fail=False; write_turns=0; read_turns_pre=0
    for i,t in enumerate(ts):
        ks=[c[3] for c in t['calls']]
        if t['nudge']: labels.append('nudge'); continue
        has_w=any(k.startswith('replay_write') for k in ks)
        has_r=any(k in('browse','replay_get','replay_get_fail') for k in ks)
        has_l='lookup' in ks; has_p='python' in ks; has_d='done' in ks
        if has_w:
            write_turns+=1
            if write_turns==1: lab='write'
            else: lab='write_retry' if prev_write_fail else 'write_split'
            prev_write_fail=any(k=='replay_write_fail' for k in ks)
            if has_d: lab+='+done'
            labels.append(lab); first_write=first_write if first_write is not None else i
            for c in t['calls']:
                u=url_of(c)
                if u: seen.add(u)
            continue
        if has_d and not has_r and not has_p: labels.append('done'); continue
        if has_p and not has_r: labels.append('python'); continue
        if has_r:
            us=[url_of(c) for c in t['calls'] if c[3] in('browse','replay_get','replay_get_fail')]
            kinds=[c[0] for c in t['calls'] if c[3] in('browse','replay_get','replay_get_fail')]
            if first_write is not None:
                lab='read_after_write'
            elif i==0 and has_l:
                lab='lookup+read'
            else:
                ui=any(k in('browser_click','browser_type','browser_select') for k in kinds) or any(u and u[0] in('/',) and not u[1] for u in us if u)
                snap_only=all(k=='browser_snapshot' for k in kinds)
                re=[u for u in us if u and u in seen]
                pag=[u for u in us if u and any(dict(u[1]).get('page') for _ in [0]) ]
                if snap_only: lab='read_snapshot'
                elif re and len(re)==len([u for u in us if u]): lab='read_repeat'
                elif ui: lab='read_ui_nav'
                elif pag and len(pag)==len([u for u in us if u]): lab='read_pagination'
                else: lab='read'
                if len(t['calls'])==1: lab+='(1)'
            for u in us:
                if u: seen.add(u)
            if has_l and lab!='lookup+read': lab+='+lookup'
            labels.append(lab); continue
        if has_l:
            labels.append('lookup' if not lookups_done else 'lookup_again'); lookups_done=True; continue
        labels.append('other:'+','.join(ks))
        continue
    return labels
if __name__=='__main__':
    run=sys.argv[1]
    for r in R[run]:
        if r['condition']!='warm' or not r['success']: continue
        print(f"{r['task_id']:45} n{r['n_turns']} p{r['par']} ", ' '.join(classify(r)))
