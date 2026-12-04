import json,re,sys
sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from q1 import mean
R='/Users/kd/Desktop/proj/halo/runs/%s/results.jsonl'; D='/Users/kd/Desktop/proj/halo/data/raw/%s.jsonl'
def dup(r):
    outs={m.get('tool_call_id'):str(m['content']) for m in r['trajectory'] if m['role']=='tool'}
    got=set(); d=0; n=0
    for m in r['trajectory']:
        for tc in m.get('tool_calls') or []:
            n_=tc['function']['name']
            if n_=='recall_replay':
                o=outs.get(tc['id'],''); mm=re.search(r'final_url: https?://[^/]+(\S+)',o)
                if mm and 'check_passed: True' in o: got.add(mm.group(1))
            if n_=='browser_open':
                try: u=re.sub(r'https?://[^/]+','',json.loads(tc['function']['arguments']).get('url',''))
                except: u=''
                n+=1
                if u in got: d+=1
    return d>0
for name,fs in [('Mini base v2',[R%'modal_v2cal-base_train_s900',R%'modal_v2cal-base_test_s901']),('DeepSeek v2',[R%'v2cal_deepseek_train_s900',R%'v2cal_deepseek_test_s901']),('Mini chore',[R%'modal_chore-base_train_s900',R%'modal_chore-base_test_s901']),('DeepSeek chore',[R%'chore_deepseek_train_s900',R%'chore_deepseek_test_s901']),('GLM chore',[R%'chore_glm_train_s900',R%'chore_glm_test_s901']),('dev4 base',[R%'modal_dev4-base_train_s900']),('dev4 grpo1',[R%'modal_dev4-grpo1_train_s900']),('r1',[D%'mini_v2-r1']),('r2',[D%'mini_v2-r2'])]:
    rs=[json.loads(l) for f in fs for l in open(f)]; rs=[r for r in rs if r['condition']=='warm']
    print(name, 'warm episodes that browser-open a page already fetched by a GET replay: %.2f'%mean([dup(r) for r in rs]))
