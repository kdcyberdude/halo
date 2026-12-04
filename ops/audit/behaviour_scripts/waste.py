import sys, json, collections; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from q1 import R, D, mean, show
def L(p): return [json.loads(l) for l in open(p)]
def waste(r):
    tr=r['trajectory']; methods={}
    for m in tr:
        if m['role']=='tool':
            for cid,meth in CARD.findall(str(m['content'])): methods[cid]=meth
    T=[]
    for m in tr:
        if m['role']!='assistant': continue
        ks=[]
        for tc in m.get('tool_calls') or []:
            n=tc['function']['name']
            try: a=json.loads(tc['function']['arguments'] or '{}')
            except: a={}
            if n=='recall_replay': ks.append('mut' if methods.get(a.get('card_id') if isinstance(a,dict) else None)!='GET' else 'read')
            elif n in BROWSER: ks.append('read')
            elif n=='recall_lookup': ks.append('lookup')
            else: ks.append(n)
        T.append(ks)
    lookup_turns=sum(1 for k in T if k and all(x=='lookup' for x in k))
    extra_lookup=sum(1 for i,k in enumerate(T) if 'lookup' in k and i>0)
    read_turns=sum(1 for k in T if k and all(x=='read' for x in k))
    single_read=sum(1 for k in T if k==['read'])
    mut_turns=sum(1 for k in T if 'mut' in k)
    lastmut=max((i for i,k in enumerate(T) if 'mut' in k), default=None)
    ver= sum(1 for k in T[lastmut+1:] if 'read' in k) if lastmut is not None else 0
    stall=sum(1 for k in T if not k)
    lookup_alone_first = T and T[0]==['lookup']
    return dict(turns=len(T), lookup_only_turns=lookup_turns, extra_lookup=extra_lookup, read_only_turns=read_turns, single_read_turns=single_read, mut_turns=mut_turns, verify_turns=ver, stall=stall, first_lookup_alone=bool(lookup_alone_first))
sets={'Mini base v2 (2 cards)':[r for r in L(R%'modal_v2cal-base_train_s900')+L(R%'modal_v2cal-base_test_s901')],
      'DeepSeek v2 (2 cards)':L(R%'v2cal_deepseek_train_s900')+L(R%'v2cal_deepseek_test_s901'),
      'Mini base chore':L(R%'modal_chore-base_train_s900')+L(R%'modal_chore-base_test_s901'),
      'DeepSeek chore':L(R%'chore_deepseek_train_s900')+L(R%'chore_deepseek_test_s901'),
      'GLM chore':L(R%'chore_glm_train_s900')+L(R%'chore_glm_test_s901'),
      'Mini dev4 base':L(R%'modal_dev4-base_train_s900'),'Mini dev4 grpo1':L(R%'modal_dev4-grpo1_train_s900'),
      'r1':L(D%'mini_v2-r1'),'r2':L(D%'mini_v2-r2')}
rows=[]
for k,rs in sets.items():
    W=[waste(r) for r in rs if r['condition']=='warm' and r['success']]
    rows.append((k+' warm successes',{x:mean([w[x] for w in W]) for x in W[0]} | {'n':len(W)}))
    W=[waste(r) for r in rs if r['condition']=='warm' and not r['success']]
    if W: rows.append((k+' warm failures',{x:mean([w[x] for w in W]) for x in W[0]} | {'n':len(W)}))
show(rows,['n','turns','first_lookup_alone','lookup_only_turns','extra_lookup','read_only_turns','single_read_turns','mut_turns','verify_turns','stall'])
