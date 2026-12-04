exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/md.py').read().split('VER=')[0])
NEW={k:v[1]+1 for k,v in ID.items()}
ch={k:(PAR[k],NEW[k]) for k in NEW if NEW[k]!=PAR[k]}
print('changes',len(ch)); 
for k,v in sorted(ch.items()): print('  ',k,v)
for g,ns in {'base':['base'],'grpo1':['grpo1'],'DS+GLM chore (lived-in)':['ds_chore_tr','ds_chore_te','glm_chore_tr','glm_chore_te'],'DS v2cal (sibling-only store)':['ds_v2cal_tr','ds_v2cal_te']}.items():
    W=[r for n in ns for r in R[n] if r['condition']=='warm']
    old=sum(r['fast'] for r in W); new=sum(r['success'] and r['n_turns']<=NEW[r['template_id']] for r in W)
    print(f"{g}: n={len(W)} success {sum(r['success'] for r in W)/len(W):.1%} fast(old par) {old/len(W):.1%} fast(proposed par) {new/len(W):.1%}")
