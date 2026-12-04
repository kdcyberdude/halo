exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/attr.py').read().split("if __name__=='__main__':")[0])
groups={'base':['base'],'grpo1':['grpo1'],'DS':['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te'],'GLM':['glm_chore_tr','glm_chore_te']}
def short(k): return k.replace('excess read turn: ','').replace(' [independent of previous turn]','*')
for tid in sorted(BUD, key=lambda k:(TEMPLATES[k].split,k)):
    I=IDEAL[tid]
    cells=[]; C=collections.Counter(); ex=[]
    for g,ns in groups.items():
        rows=[r for n in ns for r in R[n] if r['template_id']==tid and r['condition']=='warm']
        if not rows: cells.append('-'); continue
        s=[r['n_turns'] for r in rows if r['success']]
        f=sum(r['fast'] for r in rows)
        cells.append(f"{f}/{len(rows)} ({len(s)}s; {min(s) if s else '-'}/{st.median(s) if s else '-':g})" if s else f"{f}/{len(rows)} (0s)")
        if g in('base','grpo1'):
            for r in rows:
                if r['success']:
                    ideal,te,cnt=analyse(r); C.update(cnt); ex.append(te)
    top=', '.join(f"{short(k)} {v}" for k,v in C.most_common(3))
    print(f"{tid:42} b{BUD[tid]:2} p{PAR[tid]} I{I} | "+' | '.join(cells)+f" | b+g excess mean {st.mean(ex) if ex else float('nan'):.1f} | {top}")
