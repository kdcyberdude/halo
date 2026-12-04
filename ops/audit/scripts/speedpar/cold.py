exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/turns.py').read())
groups={'base':['base'],'grpo1':['grpo1'],'DS':['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te'],'GLM':['glm_chore_tr','glm_chore_te']}
tot=collections.Counter()
for tid in sorted(BUD, key=lambda k:(TEMPLATES[k].split,k)):
    out=[]
    for g,ns in groups.items():
        rows=[r for n in ns for r in R[n] if r['template_id']==tid and r['condition']=='cold']
        if not rows: out.append(f"{g}:-"); continue
        s=[r['n_turns'] for r in rows if r['success']]
        f=sum(r['fast'] for r in rows)
        tot[g+'n']+=len(rows); tot[g+'s']+=len(s); tot[g+'f']+=f
        # writes via UI clicks count
        out.append(f"{g}:{len(s)}/{len(rows)} f{f} "+(f"min{min(s)} med{st.median(s):g}" if s else ''))
    print(f"{TEMPLATES[tid].split[:2]} {tid:42} b{BUD[tid]} p{PAR[tid]} cold-max{3*BUD[tid]} | "+" | ".join(out))
for g in groups: print(g,'cold success',tot[g+'s'],'/',tot[g+'n'],'fast',tot[g+'f'])
