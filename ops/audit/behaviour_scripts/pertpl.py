import sys, json, statistics, collections; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from q1 import R, D, mean
def L(p): return [json.loads(l) for l in open(p)]
ds=L(R%'v2cal_deepseek_train_s900')+L(R%'chore_deepseek_train_s900'); gl=L(R%'chore_glm_train_s900')
b4=L(R%'modal_dev4-base_train_s900'); g4=L(R%'modal_dev4-grpo1_train_s900')
r1=L(D%'mini_v2-r1'); r2=L(D%'mini_v2-r2')
keep={(r['task_id'],r['condition']) for r in ds}
def bt(rs, c, k=None):
    d=collections.defaultdict(list)
    for r in rs:
        if r['condition']!=c: continue
        if k is not None and (r['task_id'],c) not in k: continue
        f=feats2(r); d[r['template_id']].append(f)
    return d
for c in ['warm','cold']:
    B=bt(b4,c,keep); G=bt(g4,c,keep); S=bt(ds,c); GL=bt(gl,c); BA=bt(b4,c); GA=bt(g4,c)
    P1=bt(r1,'warm'); P2=bt(r2,'warm')
    print(f'\n## {c}: per template success / mean turns (Mini base all4 | grpo1 all4 | Mini base DSmatch2 | DeepSeek 2 | GLM 2) pattern(dominant) ; r1 r2 succ')
    print('| template | par | base(4) | grpo1(4) | base(2) | DS(2) | GLM(2) | DS pattern | base pattern | r1 succ/turns | r2 succ/turns |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for t in sorted(BA):
        def s(F): return '%.2f/%.1f'%(mean([f['success'] for f in F]), mean([f['n_turns'] for f in F])) if F else '-'
        def pat(F): return ','.join(sorted(set(f['pattern'] for f in F))) if F else '-'
        print(f"| {t} | {PAR[t]} | {s(BA[t])} | {s(GA[t])} | {s(B.get(t))} | {s(S.get(t))} | {s(GL.get(t))} | {pat(S.get(t))} | {pat(BA.get(t))} | {s(P1.get(t)) if c=='warm' else ''} | {s(P2.get(t)) if c=='warm' else ''} |")
