import sys, json, collections, re, statistics; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from q1 import R, D, mean
def L(p): return [json.loads(l) for l in open(p)]
NUM=re.compile(r'\b\d{2,}\b')
def habits(r):
    tr=r['trajectory']; methods={}
    for m in tr:
        if m['role']=='tool':
            for cid, meth in CARD.findall(str(m['content'])): methods[cid]=meth
    A=[m for m in tr if m['role']=='assistant']
    mut_turns=[]; opens=[]; seen=set(); reopen=0; q=0; notes=0; get_rep=0; first_multi=False
    for i,m in enumerate(A):
        tcs=m.get('tool_calls') or []
        if i==0: first_multi=len(tcs)>=2
        mt=0; o=0
        for tc in tcs:
            n=tc['function']['name']
            try: a=json.loads(tc['function']['arguments'] or '{}')
            except: a={}
            if not isinstance(a,dict): a={}
            if n=='recall_replay':
                if methods.get(a.get('card_id'))=='GET': get_rep+=1
                else: mt+=1
            if n=='browser_open':
                o+=1; u=re.sub(r'https?://[^/]+','',str(a.get('url','')))
                if '?' in u: q+=1
                if u in seen: reopen+=1
                seen.add(u)
        if mt: mut_turns.append(mt)
        opens.append(o)
        txt=(m.get('content') or '')
        if tcs and not any(tc['function']['name']=='done' for tc in tcs) and len(NUM.findall(txt))>=3: notes+=1
    nm=sum(mut_turns); f=feats2(r)
    return dict(
        batch_all = (len(mut_turns)==1) if nm>=2 else None,
        par_reads = any(o>=2 for o in opens),
        url_query = q>0,
        notes = notes>0,
        no_reopen = reopen==0,
        no_verify = (not f['verify_after_replay']) if f['verify_after_replay'] is not None else None,
        first_multi = first_multi,
        get_replay = get_rep>0,
        python = f['used_python'],
        success=f['success'], fast=f['fast'], turns=f['n_turns'])
H=['batch_all','par_reads','url_query','notes','no_reopen','no_verify','first_multi','get_replay','python']
def L2(*ps): return sum((L(p) for p in ps),[])
sets={'DeepSeek warm (v2+chore)':[r for r in L2(R%'v2cal_deepseek_train_s900',R%'v2cal_deepseek_test_s901',R%'chore_deepseek_train_s900',R%'chore_deepseek_test_s901') if r['condition']=='warm'],
 'GLM warm (chore)':[r for r in L2(R%'chore_glm_train_s900',R%'chore_glm_test_s901') if r['condition']=='warm'],
 'Mini base warm (v2+chore evals)':[r for r in L2(R%'modal_v2cal-base_train_s900',R%'modal_v2cal-base_test_s901',R%'modal_chore-base_train_s900',R%'modal_chore-base_test_s901') if r['condition']=='warm'],
 'Mini dev4 base warm':[r for r in L(R%'modal_dev4-base_train_s900') if r['condition']=='warm'],
 'Mini dev4 grpo1 warm':[r for r in L(R%'modal_dev4-grpo1_train_s900') if r['condition']=='warm'],
 'r1 selfplay':L(D%'mini_v2-r1'),'r2 selfplay':L(D%'mini_v2-r2'),
 'DeepSeek cold':[r for r in L2(R%'v2cal_deepseek_train_s900',R%'v2cal_deepseek_test_s901',R%'chore_deepseek_train_s900',R%'chore_deepseek_test_s901') if r['condition']=='cold'],
 'Mini base cold (v2+chore)':[r for r in L2(R%'modal_v2cal-base_train_s900',R%'modal_v2cal-base_test_s901',R%'modal_chore-base_train_s900',R%'modal_chore-base_test_s901') if r['condition']=='cold'],
 'GLM cold':[r for r in L2(R%'chore_glm_train_s900',R%'chore_glm_test_s901') if r['condition']=='cold'],
}
print('| set | n | '+' | '.join(H)+' |'); print('|'+'---|'*(len(H)+2))
HS={}
for k,rs in sets.items():
    hs=[(r['template_id'],habits(r)) for r in rs]; HS[k]=hs
    print(f'| {k} | {len(hs)} | '+' | '.join('%.2f'%mean([h[x] for _,h in hs]) for x in H)+' |')
# within-template effect in self-play
for k in ['r1 selfplay','r2 selfplay']:
    print(f'\n### {k}: within-template effect of habit (mean over templates where both present; diff = with - without)')
    print('| habit | templates | prevalence | d success | d fast | d turns |'); print('|---|---|---|---|---|---|')
    by=collections.defaultdict(list)
    for t,h in HS[k]: by[t].append(h)
    for x in H:
        ds_,df_,dt_=[],[],[]; nt=0
        for t,hs in by.items():
            w=[h for h in hs if h[x] is True]; wo=[h for h in hs if h[x] is False]
            if len(w)>=2 and len(wo)>=2:
                nt+=1
                ds_.append(mean([h['success'] for h in w])-mean([h['success'] for h in wo]))
                df_.append(mean([h['fast'] for h in w])-mean([h['fast'] for h in wo]))
                dt_.append(mean([h['turns'] for h in w])-mean([h['turns'] for h in wo]))
        print(f'| {x} | {nt} | {mean([h[x] for _,h in HS[k]]):.2f} | {mean(ds_):+.2f} | {mean(df_):+.2f} | {mean(dt_):+.2f} |')
