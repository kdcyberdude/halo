exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/attr.py').read().split("if __name__=='__main__':")[0])
avoid=lambda k: ('*' in k or '[independent' in k or k in('extra lookup turn','python turn','read after writes (verification)','excess read turn: re-snapshot','excess read turn: re-read same page','first turn spent before lookup','nudge (no tool call)'))
for g,ns in {'base':['base'],'grpo1':['grpo1'],'DS+GLM':['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te','glm_chore_tr','glm_chore_te']}.items():
    W=[r for n in ns for r in R[n] if r['condition']=='warm']
    fast=sum(r['fast'] for r in W); fast2=0; fast3=0; succ=sum(r['success'] for r in W)
    for r in W:
        if not r['success']: continue
        ideal,te,cnt=analyse(r)
        saved=sum(v for k,v in cnt.items() if avoid(k))
        saved=min(saved, max(0,r['n_turns']-ideal))
        if r['n_turns']-saved<=r['par']: fast2+=1
        if r['n_turns']-saved-1<=r['par']: fast3+=1
    print(f"{g}: warm n={len(W)} success {succ/len(W):.0%} fast {fast/len(W):.0%} -> if avoidable turns removed: {fast2/len(W):.0%}; and lookup merged into first read turn: {fast3/len(W):.0%}")
