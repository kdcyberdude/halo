import sys, json, collections, re; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from q1 import R, D, mean, show
def L(p): return [json.loads(l) for l in open(p)]
EX=re.compile(r"(\w+)\((\w+),(\w+)(?:,req)?,e\.g\. '([^']*)'\)")
def ex_copy(r):
    if len(r['trajectory'])<2: return 0,0
    prompt=r['trajectory'][1]['content']; ex={}; n=0; c=0
    for m in r['trajectory']:
        if m['role']=='tool':
            for blk in str(m['content']).split('\n\n'):
                mm=re.match(r'card (\S+): (\w+)',blk)
                if mm and mm.group(2)!='GET':
                    ex[mm.group(1)]={p:v for p,_,_,v in EX.findall(blk)}
    for m in r['trajectory']:
        for tc in m.get('tool_calls') or []:
            if tc['function']['name']!='recall_replay': continue
            try: a=json.loads(tc['function']['arguments'] or '{}')
            except: continue
            cid=a.get('card_id'); ps=a.get('params') if isinstance(a.get('params'),dict) else {}
            if cid not in ex: continue
            n+=1
            if any(str(v)==ex[cid].get(k) and ex[cid].get(k) and ex[cid].get(k) not in prompt and len(ex[cid].get(k))>1 for k,v in ps.items()): c+=1
    return n,c
sets={'Mini dev4 base':L(R%'modal_dev4-base_train_s900'),'Mini dev4 grpo1':L(R%'modal_dev4-grpo1_train_s900'),
 'DeepSeek (v2+chore, train+test)':L(R%'v2cal_deepseek_train_s900')+L(R%'v2cal_deepseek_test_s901')+L(R%'chore_deepseek_train_s900')+L(R%'chore_deepseek_test_s901'),
 'GLM (chore)':L(R%'chore_glm_train_s900')+L(R%'chore_glm_test_s901'),
 'Mini base (v2+chore, train+test)':L(R%'modal_v2cal-base_train_s900')+L(R%'modal_v2cal-base_test_s901')+L(R%'modal_chore-base_train_s900')+L(R%'modal_chore-base_test_s901'),
 'r1':L(D%'mini_v2-r1'),'r2':L(D%'mini_v2-r2')}
rows=[]
for k,rs in sets.items():
  for c in ['cold','warm']:
    rr=[r for r in rs if r['condition']==c]
    if not rr: continue
    F=[r for r in rr if not r['success']]
    n=len(F) or 1
    lim=sum(1 for r in F if 'max turns' in (r.get('error') or ''))
    other_err=sum(1 for r in F if r.get('error') and 'max turns' not in r['error'])
    fin=[r for r in F if not r.get('error')]
    coll=sum(1 for r in fin if 'collateral=[]' not in r['grade_detail'])
    inf_unrep=sum(1 for r in fin if 'infeasible; reported=False' in r['grade_detail'] and 'collateral=[]' in r['grade_detail'])
    wrong=len(fin)-coll-inf_unrep
    nrep=0; ncopy=0
    for r in rr:
        a,b=ex_copy(r); nrep+=a; ncopy+=b
    rows.append((f'{k} {c}',dict(n=len(rr),fails=len(F),turn_limit=lim/n,other_err=other_err/n,done_collateral=coll/n,done_infeasible_not_reported=inf_unrep/n,done_wrong_or_incomplete=wrong/n,
                                example_copy=ncopy/max(nrep,1))))
show(rows,['n','fails','turn_limit','other_err','done_collateral','done_infeasible_not_reported','done_wrong_or_incomplete','example_copy'])
# infeasible behaviour detail r1/r2
for k in ['r1','r2','Mini dev4 base','Mini dev4 grpo1']:
    I=[r for r in sets[k] if 'infeasible' in r['grade_detail'] and r['condition']=='warm']
    c=collections.Counter()
    for r in I:
        if r['success']: c['reported impossible, no change']+=1
        elif 'max turns' in (r.get('error') or ''): c['ran out of turns']+=1
        elif 'collateral=[]' not in r['grade_detail']: c['made changes']+=1
        else: c['done, not reported impossible']+=1
    t=[r['n_turns'] for r in I if r['success']]
    print(k,len(I),dict(c),'turns when solved %.1f'%mean(t) if t else '')
