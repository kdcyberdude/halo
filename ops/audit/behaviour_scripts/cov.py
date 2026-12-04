import json, re, collections, sys, glob
sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from recall_agent.tasks import TEMPLATES
from recall_agent.tasks.v2 import V2
from feat import feats2, CARD
from q1 import mean
R='/Users/kd/Desktop/proj/halo/runs/%s/results.jsonl'
files=['modal_dev4-base_train_s900','modal_dev4-grpo1_train_s900','v2cal_deepseek_train_s900','v2cal_deepseek_test_s901','chore_deepseek_train_s900','chore_deepseek_test_s901','chore_glm_train_s900','chore_glm_test_s901','modal_v2cal-base_test_s901','modal_chore-base_test_s901']
rs=[json.loads(l) for f in files for l in open(R%f)]
rs+= [json.loads(l) for l in open('/Users/kd/Desktop/proj/halo/data/raw/mini_v2-r2.jsonl')]
by=collections.defaultdict(list)
for r in rs: by[r['template_id']].append(r)
print('| template | split | kind | budget | tier | infeasible | extra_sites | targets (done=x/y, median y) | succ warm runs: max page read | distinct mutating cards | GET replay w/ extra params | python share | sites touched |')
print('|---|'*13)
for t,T in sorted(TEMPLATES.items()):
    if T.version!=2: continue
    E=by.get(t,[])
    ys=[int(m.group(1)) for r in E for m in [re.search(r'done=\d+/(\d+)',r['grade_detail'])] if m]
    ys=sorted(ys); my=ys[len(ys)//2] if ys else None
    W=[r for r in E if r['condition']=='warm' and r['success']]
    pages=[]; cards=[]; getx=0; py=0; sites=[]
    for r in W:
        f=feats2(r); pages.append(f['max_page']); py+=f['used_python']
        methods={}; ex={}
        for m in r['trajectory']:
            if m['role']=='tool':
                for cid,meth in CARD.findall(str(m['content'])): methods[cid]=meth
                for blk in str(m['content']).split('\n\n'):
                    mm=re.match(r'card (\S+): (\w+) (\S+)',blk)
                    if mm:
                        pm=re.search(r'params: (.*)',blk); ex[mm.group(1)]=set(re.findall(r'(\w+)\(',pm.group(1))) if pm else set()
        mc=set(); hosts=set()
        for m in r['trajectory']:
            for tc in m.get('tool_calls') or []:
                try: a=json.loads(tc['function']['arguments'] or '{}')
                except: a={}
                if not isinstance(a,dict): continue
                if tc['function']['name']=='recall_replay':
                    cid=a.get('card_id')
                    if methods.get(cid)!='GET': mc.add(cid)
                    elif set((a.get('params') or {}) if isinstance(a.get('params'),dict) else {})-ex.get(cid,set()): getx+=1
                    if cid: hosts.add(cid.split('-')[0])
                if tc['function']['name']=='recall_lookup': pass
                if tc['function']['name']=='browser_open':
                    u=str(a.get('url',''))
                    hm=re.match(r'https?://[^/]+:(\d+)',u)
                    if hm: hosts.add(hm.group(1))
        cards.append(len(mc)); sites.append(len(hosts))
    print(f"| {t} | {T.split} | {T.kind} | {T.budget_turns} | {V2.get(t,{}).get('tier','')} | {V2.get(t,{}).get('infeasible')} | {','.join(T.extra_sites)} | {my} | {(mean(pages) if pages else -1):.2f} | {(mean(cards) if cards else -1):.2f} | {getx} | {py/len(W) if W else 0:.2f} | n={len(W)} |")
