import json, re, collections, sys
sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from q1 import mean
P=re.compile(r'127\.0\.0\.1:\d+')
def sig(msgs):
    out=[]
    for m in msgs:
        if m['role']!='assistant': continue
        for tc in m.get('tool_calls') or []:
            a=tc['function']['arguments']
            try: a=a if isinstance(a,dict) else json.loads(a or '{}')
            except Exception: a={'raw':a}
            out.append((tc['function']['name'], P.sub('H',json.dumps(a,sort_keys=True))))
    return tuple(out)
for rnd,raw in [('r1','mini_v2-r1'),('r2','mini_v2-r2')]:
    kept=set()
    for l in open(f'/Users/kd/Desktop/proj/halo/data/grpo-v2-{rnd}/train.jsonl'):
        g=json.loads(l)
        for c in g['completions']: kept.add(sig(c))
    rs=[json.loads(l) for l in open(f'/Users/kd/Desktop/proj/halo/data/raw/{raw}.jsonl')]
    K=[r for r in rs if sig(r['trajectory'][2:]) in kept]; Dr=[r for r in rs if sig(r['trajectory'][2:]) not in kept]
    def d(X): return 'n=%d succ=%.2f fast=%.2f turns=%.1f prompt_tok=%.0fk infeasible=%.2f'%(len(X),mean([r['success'] for r in X]),mean([r['fast_success'] for r in X]),mean([r['n_turns'] for r in X]),mean([r['prompt_tokens'] for r in X])/1000,mean(['infeasible' in r['grade_detail'] for r in X]))
    print(rnd,'kept   ',d(K)); print(rnd,'dropped',d(Dr))
    # by template share dropped
    t=collections.Counter(r['template_id'] for r in Dr); n=collections.Counter(r['template_id'] for r in rs)
    print('  most-dropped templates', [(k,f'{v}/{n[k]}') for k,v in t.most_common(6)])
    # dropped successes that were slow vs fast
    print('  dropped slow successes (success & not fast):', sum(1 for r in Dr if r['success'] and not r['fast_success']), ' kept slow successes:', sum(1 for r in K if r['success'] and not r['fast_success']))
