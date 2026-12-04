import json,re
from recall_agent.tasks.v2 import ENDPOINTS
from recall_agent.tasks import TEMPLATES
L=json.load(open('/private/tmp/claude-501/s/381429368473/scratchpad/library.json'))
for split in ['train','test']:
    cards=[c for v in L.values() if v['split']==split for c in v['cards']]
    have={(c['site'],c['method'],re.sub(r'\{[^}]+\}','{id}',c['url_pattern'])) for c in cards}
    for tid,eps in ENDPOINTS.items():
        if TEMPLATES[tid].split!=split: continue
        for e in eps:
            site,meth,path=e.split(' ',2)
            ok=(site,meth,path) in have
            if not ok: print('MISSING',split,tid,e)
    print(split,'checked',len(have))
