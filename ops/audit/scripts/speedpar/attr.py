exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/ideal.py').read())
import re as _re
from urllib.parse import urlsplit, parse_qsl
DETAIL=_re.compile(r"^/(people|posts|m|companies|users|u)/[^/]+$|^/admin/(orders|customers|products|returns)/\d+|^/projects/\d+(/issues/\d+)?$")
def key_of(c):
    name,a,out,k=c
    try: aa=json.loads(a)
    except: aa={}
    if name=='browser_open':
        sp=urlsplit(aa.get('url','')); q=dict(parse_qsl(sp.query))
        return ('open',sp.path,tuple(sorted((x,y) for x,y in q.items() if x!='page'))), q.get('page'), sp.path
    if name=='recall_replay':
        p=aa.get('params') or {}
        if isinstance(p,str):
            try: p=json.loads(p)
            except: p={}
        if not isinstance(p,dict): p={}
        return ('rp',aa.get('card_id'),tuple(sorted((str(x),str(y)) for x,y in p.items() if x!='page'))), p.get('page'), ''
    return (name,a),None,''
def write_targets(t):
    out=set()
    for c in t['calls']:
        if c[3].startswith('replay_write'):
            try: p=json.loads(c[1]).get('params') or {}
            except: p={}
            if isinstance(p,str):
                try:p=json.loads(p)
                except:p={}
            if isinstance(p,dict):
                out.add(tuple(sorted((k,str(v)) for k,v in p.items() if k.endswith('id') or k in('username','m_id'))))
    return out
def ideal_of(r):
    a,b,c=IDEAL[r['template_id']]
    return b if (r['feasible']==False and b) else a
def analyse(r):
    ts=parse(r); kind=TEMPLATES[r['template_id']].kind
    ideal=ideal_of(r)
    mut=(kind=='mutate' and r['feasible']!=False)
    ideal_reads=ideal-2-(1 if mut else 0)
    prompt=r['trajectory'][1]['content']
    cnt=collections.Counter(); seen=set(); seen_pg=collections.defaultdict(set)
    pre_reads=[]; first_write=False; prev_fail=False; prev_targets=set(); nlook=0
    for i,t in enumerate(ts):
        ks=[c[3] for c in t['calls']]
        if t['nudge']: cnt['nudge (no tool call)']+=1; continue
        has_w=any(k.startswith('replay_write') for k in ks)
        reads=[c for c in t['calls'] if c[3] in('browse','replay_get','replay_get_fail')]
        has_l='lookup' in ks; has_p='python' in ks; has_d='done' in ks
        if has_l: nlook+=1
        if has_w:
            tg=write_targets(t)
            if first_write:
                if prev_fail: cnt['extra write turn: retry after failed check']+=1
                elif tg & prev_targets: cnt['extra write turn: redo after silent failure (check passed)']+=1
                else: cnt['extra write turn: batch split across turns']+=1
            first_write=True; prev_fail=any(k=='replay_write_fail' for k in ks); prev_targets|=tg
            continue
        if i==0:
            # first turn: the lookup turn (reads in it are free)
            for c in reads: seen.add(key_of(c))
            if not has_l: pre_reads.append('first turn without lookup')
            continue
        if has_d and not reads and not has_p:
            continue
        if has_p and not reads: cnt['python turn']+=1; continue
        if reads:
            if first_write: cnt['read after writes (verification)']+=1
            else:
                labs=[]
                for c in reads:
                    k,pg,path=key_of(c)
                    if c[0]=='browser_snapshot': labs.append('re-snapshot'); continue
                    if c[0] in('browser_click','browser_type','browser_select'): labs.append('UI navigation (click/type)'); continue
                    if k in seen and (pg in seen_pg[k] or pg is None and not seen_pg[k]): labs.append('re-read same page'); continue
                    if k in seen and pg is not None: labs.append('next page of a list'); continue
                    if path=='/' and k[2]==(): labs.append('UI navigation (click/type)'); continue
                    if DETAIL.match(path or ''): labs.append('per-item detail page'); continue
                    labs.append('list/search read')
                for c in reads:
                    k,pg,_=key_of(c); seen.add(k); seen_pg[k].add(pg)
                order=['re-read same page','re-snapshot','UI navigation (click/type)','next page of a list','per-item detail page','list/search read']
                lab=min(labs,key=order.index) if labs else 'list/search read'
                # a turn holding new list/detail reads counts by its most useful content
                useful=[l for l in labs if l in('list/search read','per-item detail page','next page of a list')]
                if useful: lab=max(useful,key=order.index) if 'list/search read' in useful else ('per-item detail page' if 'per-item detail page' in useful else 'next page of a list')
                # independent of the previous turn? (no number in the call args that first showed up in the previous turn's results)
                prev_out=' '.join(c[2] for c in ts[i-1]['calls']) if i>0 else ''
                dep=False
                for c in reads:
                    for num in _re.findall(r'\d+', c[1]):
                        if num in prev_out and num not in prompt and len(num)>=1 and not num in ('1',):
                            dep=True
                    if c[0] in('browser_click','browser_type','browser_select','browser_snapshot'): dep=True
                if lab=='next page of a list': dep=True
                pre_reads.append(lab+('' if dep else ' [independent of previous turn]'))
            if has_l: cnt['lookup repeated (with reads)']+=0
            continue
        if has_l and not reads: cnt['extra lookup turn']+=1; continue
        cnt['other']+=1
    # excess pre-write reads, allocated to most wasteful first
    excess=max(0,len([p for p in pre_reads if p!='first turn without lookup'])-ideal_reads)
    order=['re-read same page','re-snapshot','UI navigation (click/type)','next page of a list','per-item detail page','list/search read']
    base_of=lambda p: p.split(' [')[0]
    rs=sorted([p for p in pre_reads if p!='first turn without lookup'],key=lambda p:(order.index(base_of(p)), '[' not in p))
    for p in rs[:excess]: cnt['excess read turn: '+p]+=1
    if 'first turn without lookup' in pre_reads: cnt['first turn spent before lookup']+=1
    total_excess=r['n_turns']-ideal
    return ideal,total_excess,cnt
if __name__=='__main__':
    groups={'base':['base'],'grpo1':['grpo1'],'API (DeepSeek+GLM, all splits)':['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te','glm_chore_tr','glm_chore_te']}
    sel=sys.argv[1] if len(sys.argv)>1 else 'slow'
    for g,ns in groups.items():
        C=collections.Counter(); TE=0; N=0; unexpl=0; neg=0
        for n in ns:
            for r in R[n]:
                if r['condition']!='warm' or not r['success']: continue
                if sel=='slow' and r['fast']: continue
                ideal,te,cnt=analyse(r)
                N+=1; TE+=te; C.update(cnt)
                d=te-sum(cnt.values())
                if d<0: neg+=1
                unexpl+=d
        print(f'== {g}: {N} episodes ({sel}), total turns over ideal = {TE}; attributed {sum(C.values())}, residual {unexpl} (episodes below ideal: {neg})')
        for k,v in C.most_common(): print(f'   {v:4d}  {k}')
