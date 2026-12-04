import sys, json, collections, pickle; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from q1 import R, D, mean, show
def L(p): return [json.loads(l) for l in open(p)]
sets={
 'Mini-base v2':L(R%'modal_v2cal-base_train_s900')+L(R%'modal_v2cal-base_test_s901'),
 'DeepSeek v2':L(R%'v2cal_deepseek_train_s900')+L(R%'v2cal_deepseek_test_s901'),
 'Mini-base chore':L(R%'modal_chore-base_train_s900')+L(R%'modal_chore-base_test_s901'),
 'DeepSeek chore':L(R%'chore_deepseek_train_s900')+L(R%'chore_deepseek_test_s901'),
 'GLM chore':L(R%'chore_glm_train_s900')+L(R%'chore_glm_test_s901'),
 'dev4 base':L(R%'modal_dev4-base_train_s900'),'dev4 grpo1':L(R%'modal_dev4-grpo1_train_s900'),
 'r1':L(D%'mini_v2-r1'),'r2':L(D%'mini_v2-r2')}
rows=[]
for name,rs in sets.items():
  for c in ['cold','warm']:
    rr=[r for r in rs if r['condition']==c]
    if not rr: continue
    cnt=collections.Counter(); q=0; opens_turn=[]; snap_after_open=0; reopen=0; nopen=0
    py_purpose=collections.Counter(); textturns=0; nturns=0; get_replay_q=0
    for r in rr:
        seen=set()
        for m in r['trajectory']:
            if m['role']!='assistant': continue
            nturns+=1
            if (m.get('content') or '').strip(): textturns+=1
            o=0
            for tc in m.get('tool_calls') or []:
                n=tc['function']['name']; a=tc['function']['arguments'] or ''
                cnt[n]+=1
                if n=='browser_open':
                    o+=1; nopen+=1
                    try: u=json.loads(a).get('url','')
                    except: u=''
                    if '?' in u: q+=1
                    key=re.sub(r'https?://[^/]+','',u)
                    if key in seen: reopen+=1
                    seen.add(key)
                if n=='python':
                    try: code=json.loads(a).get('code','')
                    except: code=''
                    py_purpose['regex/parse' if ('re.' in code or 'split' in code) else ('arith' if any(x in code for x in ['sum(','*','/','round','mean','len(']) else 'other')]+=1
            if o: opens_turn.append(o)
    nb=sum(cnt[k] for k in BROWSER)
    rows.append((f'{name} {c}',dict(n=len(rr), open=cnt['browser_open']/max(nb,1), click=cnt['browser_click']/max(nb,1), type=cnt['browser_type']/max(nb,1), select=cnt['browser_select']/max(nb,1), snap=cnt['browser_snapshot']/max(nb,1),
         open_q=q/max(nopen,1), opens_per_open_turn=mean(opens_turn), reopen=reopen/max(nopen,1), textturn=textturns/max(nturns,1), py_calls=cnt['python']/len(rr))))
    if py_purpose: print(name,c,dict(py_purpose))
show(rows,['n','open','click','type','select','snap','open_q','opens_per_open_turn','reopen','textturn','py_calls'])
