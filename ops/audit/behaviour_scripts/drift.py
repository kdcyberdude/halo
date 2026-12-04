import sys, json, collections, statistics, random; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from habits import habits
from q1 import R, D, mean
def L(p): return [json.loads(l) for l in open(p)]
b={(r['task_id'],r['condition']):r for r in L(R%'modal_dev4-base_train_s900')}
g={(r['task_id'],r['condition']):r for r in L(R%'modal_dev4-grpo1_train_s900')}
def boot(d, n=2000):
    random.seed(0); m=[]
    for _ in range(n):
        s=[random.choice(d) for _ in d]; m.append(statistics.fmean(s))
    m.sort(); return m[int(.025*n)], m[int(.975*n)]
print('## dev4 paired (grpo1 - base), 95% bootstrap CI')
for c in ['warm','cold']:
    ks=[k for k in b if k[1]==c]
    for name,fn in [('success',lambda f,h:f['success']),('fast',lambda f,h:f['fast']),('turns',lambda f,h:f['n_turns']),('tool calls',lambda f,h:f['turns']*f['calls_per_turn']),
                    ('calls/turn',lambda f,h:f['calls_per_turn']),('completion tok',lambda f,h:f['completion_tokens']),('prompt tok(k)',lambda f,h:f['prompt_tokens']/1000),
                    ('visible text chars',lambda f,h:f['text_chars']),('answer chars',lambda f,h:f['answer_chars']),('first turn multi-call',lambda f,h:h['first_multi']),
                    ('lookups',lambda f,h:f['n_lookup']),('replays',lambda f,h:f['n_replay']),('browser calls',lambda f,h:f['n_browse']),('stall turns',lambda f,h:f['stall_turns']),('wall s',lambda f,h:f['wall'])]:
        d=[]
        for k in ks:
            fb,fg=feats2(b[k]),feats2(g[k]); hb,hg=habits(b[k]),habits(g[k])
            d.append(float(fn(fg,hg))-float(fn(fb,hb)))
        lo,hi=boot(d)
        base=mean([float(fn(feats2(b[k]),habits(b[k]))) for k in ks])
        print(f'| {c} | {name} | {base:.2f} | {mean(d):+.2f} | [{lo:+.2f}, {hi:+.2f}] |')
# r1 vs r2 per template (20 shared templates), episode-level
r1=L(D%'mini_v2-r1'); r2=L(D%'mini_v2-r2'); T={r['template_id'] for r in r1}
print('\n## r1 -> r2 self-play, 20 shared templates (template-balanced means)')
def tb(rs, fn):
    by=collections.defaultdict(list)
    for r in rs:
        if r['template_id'] in T: by[r['template_id']].append(fn(r))
    return by
for name,fn in [('success',lambda r:feats2(r)['success']),('fast',lambda r:feats2(r)['fast']),('turns',lambda r:r['n_turns']),('turns (successes)',lambda r:r['n_turns'] if r['success'] else None),
                ('calls/turn',lambda r:feats2(r)['calls_per_turn']),('completion tok',lambda r:r['completion_tokens']),('visible text chars',lambda r:feats2(r)['text_chars']),('answer chars',lambda r:feats2(r)['answer_chars']),
                ('first turn multi-call',lambda r:habits(r)['first_multi']),('par reads',lambda r:habits(r)['par_reads']),('GET replay used',lambda r:habits(r)['get_replay']),('verify after replay',lambda r:feats2(r)['verify_after_replay']),
                ('lookups',lambda r:r['tool_calls_by_name'].get('recall_lookup',0)),('browser calls',lambda r:feats2(r)['n_browse']),('python used',lambda r:feats2(r)['used_python']),
                ('hit turn limit',lambda r:feats2(r)['hit_turn_limit']),('infeasible solved',lambda r:r['success'] if 'infeasible' in r['grade_detail'] else None),
                ('feasible: claims impossible',lambda r:feats2(r)['claims_impossible'] if 'infeasible' not in r['grade_detail'] else None),('collateral',lambda r:feats2(r)['collateral'])]:
    a=tb(r1,fn); c=tb(r2,fn)
    ma=mean([mean([x for x in v if x is not None]) for v in a.values() if any(x is not None for x in v)])
    mc=mean([mean([x for x in v if x is not None]) for v in c.values() if any(x is not None for x in v)])
    up=sum(1 for t in a if mean([x for x in c[t] if x is not None])>mean([x for x in a[t] if x is not None])) if True else 0
    print(f'| {name} | {ma:.2f} | {mc:.2f} | {mc-ma:+.2f} | {up}/20 up |')
