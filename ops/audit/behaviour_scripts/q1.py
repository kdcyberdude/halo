import sys, json, statistics, collections
sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import feats, load
R='/Users/kd/Desktop/proj/halo/runs/%s/results.jsonl'
D='/Users/kd/Desktop/proj/halo/data/raw/%s.jsonl'
def mean(xs):
    xs=[x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float('nan')
def agg(F):
    n=len(F)
    fc=collections.Counter(f['first'] for f in F)
    return dict(n=n, succ=mean([f['success'] for f in F]), fast=mean([f['fast'] for f in F]),
        turns=mean([f['n_turns'] for f in F]),
        first_lookup=fc['lookup']/n, first_snap=fc['snapshot']/n, first_open=fc['open']/n,
        ts_replay=mean([f['turnshare_replay'] for f in F]), ts_browse=mean([f['turnshare_browse'] for f in F]),
        ts_python=mean([f['turnshare_python'] for f in F]), ts_lookup=mean([f['turnshare_lookup'] for f in F]),
        cpt=mean([f['calls_per_turn'] for f in F]), multi=mean([f['multi_call_turn_share'] for f in F]), maxc=mean([f['max_calls_turn'] for f in F]),
        used_replay=mean([f['used_replay'] for f in F]),
        verify=mean([f['verify_after_replay'] for f in F]),
        read_before=mean([f['read_before_mut'] for f in F]),
        py=mean([f['used_python'] for f in F]),
        err_ep=mean([f['err_events']>0 for f in F]),
        retry=sum(f['retry_same'] for f in F)/max(1,sum(f['err_events'] for f in F)),
        sw=sum(f['switch_browse'] for f in F)/max(1,sum(f['err_events'] for f in F)),
        giveup=mean([f['gave_up_feasible'] for f in F]),
        limit=mean([f['hit_turn_limit'] for f in F]), notool=mean([f['no_tool_exit'] for f in F]),
        inf_n=sum(f['infeasible'] for f in F), inf_succ=mean([f['success'] for f in F if f['infeasible']]),
        inf_claim=mean([f['claims_impossible'] for f in F if f['infeasible']]),
        inf_changed=mean([f['infeasible_changed'] for f in F if f['infeasible']]),
        ptok=mean([f['prompt_tokens'] for f in F])/1000, ctok=mean([f['completion_tokens'] for f in F]),
        text=mean([f['text_chars'] for f in F]), ans=mean([f['answer_chars'] for f in F]), wall=mean([f['wall'] for f in F]),
        nlook=mean([f['n_lookup'] for f in F]), coll=mean([f['collateral'] for f in F]))
def show(rows, cols):
    print('| set | '+' | '.join(cols)+' |'); print('|'+'---|'*(len(cols)+1))
    for name,a in rows:
        print('| '+name+' | '+' | '.join(('%.2f'%a[c] if isinstance(a[c],float) else str(a[c])) for c in cols)+' |')
