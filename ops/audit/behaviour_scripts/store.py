import sys, json, collections; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from q1 import R, mean
def L(p): return [json.loads(l) for l in open(p)]
mv={(r['task_id'],r['condition']):r for r in L(R%'modal_v2cal-base_train_s900')}
b4={(r['task_id'],r['condition']):r for r in L(R%'modal_dev4-base_train_s900')}
ds={(r['task_id'],r['condition']):r for r in L(R%'v2cal_deepseek_train_s900')}
for c in ['cold','warm']:
    ks=[k for k in mv if k[1]==c]
    for name,src in [('Mini 2-card store (v2cal-base)',mv),('Mini 36-card store (dev4-base)',b4),('DeepSeek 2-card',ds)]:
        F=[feats2(src[k]) for k in ks]
        print(c,name,len(F),'succ %.2f turns %.2f nlook %.2f used_replay %.2f browser-only %.2f fast %.2f'%(mean([f['success'] for f in F]),mean([f['n_turns'] for f in F]),mean([f['n_lookup'] for f in F]),mean([f['used_replay'] for f in F]),mean([f['pattern']=='browser-only' for f in F]),mean([f['fast'] for f in F])))
# first lookup contains the eventually-replayed mutating card?
def first_hit(r):
    tr=r['trajectory']; outs={m.get('tool_call_id'):str(m['content']) for m in tr if m['role']=='tool'}
    lk=[]; reps=[]
    for m in tr:
        if m['role']!='assistant': continue
        for tc in m.get('tool_calls') or []:
            n=tc['function']['name']
            if n=='recall_lookup': lk.append(outs.get(tc['id'],''))
            if n=='recall_replay':
                try: reps.append(json.loads(tc['function']['arguments']).get('card_id'))
                except: pass
    if not lk or not reps: return None
    return any(('card %s:'%c) in lk[0] for c in reps)
for name,src in [('Mini 2-card',mv),('Mini 36-card',b4),('DS 2-card',ds)]:
    xs=[first_hit(src[k]) for k in src if k[1]=='warm' and k in mv]
    xs=[x for x in xs if x is not None]
    print(name,'first lookup contained a replayed card: %.2f (n=%d)'%(mean(xs),len(xs)))
