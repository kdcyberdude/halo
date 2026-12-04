import sys, json, statistics, collections, pickle; sys.path.insert(0,'/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts')
from feat import *
from q1 import R, D, mean, show
def L(p): return [json.loads(l) for l in open(p)]
def C(rs,c): return [feats2(r) for r in rs if r['condition']==c]
mv=L(R%'modal_v2cal-base_train_s900')+L(R%'modal_v2cal-base_test_s901')
dv=L(R%'v2cal_deepseek_train_s900')+L(R%'v2cal_deepseek_test_s901')
mc=L(R%'modal_chore-base_train_s900')+L(R%'modal_chore-base_test_s901')
dc=L(R%'chore_deepseek_train_s900')+L(R%'chore_deepseek_test_s901')
gc=L(R%'chore_glm_train_s900')+L(R%'chore_glm_test_s901')
b4=L(R%'modal_dev4-base_train_s900'); g4=L(R%'modal_dev4-grpo1_train_s900')
b2=L(R%'modal_dev2-base_train_s900'); g2=L(R%'modal_dev2-grpo1_train_s900')
r1=L(D%'mini_v2-r1'); r2=L(D%'mini_v2-r2'); r1t={r['template_id'] for r in r1}
S={}
for c in ['cold','warm']:
    S[f'A Mini-base v2 {c}']=C(mv,c); S[f'A DeepSeek v2 {c}']=C(dv,c)
    S[f'B Mini-base chore {c}']=C(mc,c); S[f'B DeepSeek chore {c}']=C(dc,c); S[f'B GLM chore {c}']=C(gc,c)
    S[f'C dev4 base {c}']=C(b4,c); S[f'C dev4 grpo1 {c}']=C(g4,c)
    S[f'C dev2 base {c}']=C(b2,c); S[f'C dev2 grpo1 {c}']=C(g2,c)
S['D r1 selfplay (base, 20 tpl)']=C(r1,'warm'); S['D r2 selfplay (grpo1, same 20 tpl)']=[feats2(r) for r in r2 if r['template_id'] in r1t]
S['D r2 selfplay (grpo1, all 26)']=C(r2,'warm')
pickle.dump(S, open('/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts/S.pkl','wb'))
def agg(F):
    n=len(F); fc=collections.Counter(f['first'] for f in F); pc=collections.Counter(f['pattern'] for f in F)
    ne=sum(f['err_events'] for f in F)
    return dict(n=n, succ=mean([f['success'] for f in F]), fast=mean([f['fast'] for f in F]), turns=mean([f['n_turns'] for f in F]),
      first_lookup=fc['lookup']/n, first_snap=fc['snapshot']/n, first_open=fc['open']/n,
      ts_lookup=mean([f['turnshare_lookup'] for f in F]), ts_replay=mean([f['turnshare_replay'] for f in F]), ts_browse=mean([f['turnshare_browse'] for f in F]), ts_python=mean([f['turnshare_python'] for f in F]),
      cpt=mean([f['calls_per_turn'] for f in F]), multi=mean([f['multi_call_turn_share'] for f in F]), rprt=mean([f['replays_per_replay_turn'] for f in F]), bpbt=mean([f['browse_per_browse_turn'] for f in F]),
      used_replay=mean([f['used_replay'] for f in F]), verify=mean([f['verify_after_replay'] for f in F]), read_before=mean([f['read_before_mut'] for f in F]),
      py=mean([f['used_python'] for f in F]), err_ep=mean([f['err_events']>0 for f in F]), n_err=ne,
      retry=sum(f['retry_same'] for f in F)/ne if ne else float('nan'), sw=sum(f['switch_browse'] for f in F)/ne if ne else float('nan'),
      limit=mean([f['hit_turn_limit'] for f in F]), stall_ep=mean([f['stall_turns']>0 for f in F]), stall=mean([f['stall_turns'] for f in F]),
      inf_n=sum(f['infeasible'] for f in F), inf_succ=mean([f['success'] for f in F if f['infeasible']]), inf_changed=mean([f['infeasible_changed'] for f in F if f['infeasible']]),
      feas_claim=mean([f['claims_impossible'] for f in F if not f['infeasible']]),
      ptok=mean([f['prompt_tokens'] for f in F])/1000, ctok=mean([f['completion_tokens'] for f in F]), ctok_med=statistics.median([f['completion_tokens'] for f in F]),
      text=mean([f['text_chars'] for f in F]), ans=mean([f['answer_chars'] for f in F]), nlook=mean([f['n_lookup'] for f in F]),
      paginates=mean([f['paginates'] for f in F]),
      p_ro=pc['replay-only']/n, p_br=pc['browse->replay']/n, p_rb=pc['replay->browse']/n, p_mx=pc['mixed']/n, p_bo=pc['browser-only']/n,
      s_bo=mean([f['success'] for f in F if f['pattern']=='browser-only']), s_rep=mean([f['success'] for f in F if f['pattern']!='browser-only']))
A=[(k,agg(v)) for k,v in S.items()]
pickle.dump(A, open('/Users/kd/Desktop/proj/halo/ops/audit/behaviour_scripts/A.pkl','wb'))
show(A,['n','succ','fast','turns','first_lookup','first_snap','first_open','ts_lookup','ts_replay','ts_browse','ts_python','nlook'])
print(); show(A,['n','cpt','multi','rprt','bpbt','used_replay','read_before','verify','paginates','py'])
print(); show(A,['n','err_ep','n_err','retry','sw','limit','stall_ep','stall','inf_n','inf_succ','inf_changed','feas_claim'])
print(); show(A,['n','p_ro','p_br','p_rb','p_mx','p_bo','s_rep','s_bo'])
print(); show(A,['n','ptok','ctok','ctok_med','text','ans'])
