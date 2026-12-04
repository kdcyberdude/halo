exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
def obs(rows):
    w=[r for r in rows if r['condition']=='warm']
    if not w: return '-'
    s=[r['n_turns'] for r in w if r['success']]
    f=sum(r['fast'] for r in w)
    return f"{sum(r['success'] for r in w)}/{len(w)} f{f} " + (f"min{min(s)} med{st.median(s):g}" if s else "")
groups={'base':['base'],'grpo1':['grpo1'],'DS':['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te'],'GLM':['glm_chore_tr','glm_chore_te'],'oldbase':['v2cal_base_tr','v2cal_base_te']}
for tid in sorted(BUD, key=lambda k:(TEMPLATES[k].split,k)):
    out=[]
    for g,ns in groups.items():
        rows=[r for n in ns for r in R[n] if r['template_id']==tid]
        out.append(f"{g}:{obs(rows)}")
    print(f"{TEMPLATES[tid].split[:2]} {tid:42} b{BUD[tid]} p{PAR[tid]} | "+" | ".join(out))
