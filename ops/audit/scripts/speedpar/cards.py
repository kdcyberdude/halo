import json
from recall_agent.harness.recorder import render_card
L=json.load(open('/private/tmp/claude-501/s/381429368473/scratchpad/library.json'))
for split in ['train','test']:
    ids=set()
    for k,v in L.items():
        if v['split']!=split: continue
        print('=====',k, v['task_id'])
        for c in v['cards']:
            ids.add(c['id'])
            print(render_card(c)); print()
    print('#### split',split,'unique card ids',len(ids))
