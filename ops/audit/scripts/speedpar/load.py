import json,glob,collections,statistics as st,sys
R={}
for name,path in [("base","runs/modal_dev4-base_train_s900"),("grpo1","runs/modal_dev4-grpo1_train_s900"),
  ("ds_v2cal_tr","runs/v2cal_deepseek_train_s900"),("ds_v2cal_te","runs/v2cal_deepseek_test_s901"),
  ("ds_chore_tr","runs/chore_deepseek_train_s900"),("ds_chore_te","runs/chore_deepseek_test_s901"),
  ("glm_chore_tr","runs/chore_glm_train_s900"),("glm_chore_te","runs/chore_glm_test_s901"),
  ("v2cal_base_tr","runs/modal_v2cal-base_train_s900"),("v2cal_base_te","runs/modal_v2cal-base_test_s901")]:
    R[name]=[json.loads(l) for l in open(path+"/results.jsonl")]
import sys; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/recall_agent')
from recall_agent.tasks import TEMPLATES
BUD={k:t.budget_turns for k,t in TEMPLATES.items() if getattr(t,'version',0)>=2}
PAR={k:b//2+1 for k,b in BUD.items()}
for n,rows in R.items():
    for r in rows:
        r['par']=PAR.get(r['template_id'])
        r['fast']=bool(r['success'] and r['par'] and r['n_turns']<=r['par'])
TASKS=json.load(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/tasks.json'))
import re as _re
for n,rows in R.items():
    for r in rows:
        t=TASKS.get(r['task_id'])
        r['feasible']=t['feasible'] if t else None
        r['intent_ok']= bool(t) and r['trajectory'] and ('Task: '+t['intent']) in r['trajectory'][1]['content']
