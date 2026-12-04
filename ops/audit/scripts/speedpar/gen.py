import json,sys
from recall_agent.tasks import generate
out={}
for split,seed in [('train',900),('test',901)]:
    for t in generate(split,seed,5,version=2):
        p=t.params; g=p['_g']
        out[t.task_id]={'feasible':g['feasible'],'intent':t.intent,'n_want':len(g['want']),'n_adds':len(g['adds']),
            'answer':g.get('answer'),'params':{k:v for k,v in p.items() if k!='_g'},'sib_intent':t.intent if False else None,
            'sib_params':{k:v for k,v in t.sibling_params.items() if k!='_g'}}
json.dump(out,open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/tasks.json','w'),default=str)
print(len(out))
