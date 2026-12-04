exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
from recall_agent.harness.agent import compact
from recall_agent.harness.tools import BROWSER_TOOLS
for g,ns in {'base':['base'],'grpo1':['grpo1'],'DS+GLM':['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te','glm_chore_tr','glm_chore_te']}.items():
    batches=0; batches_lost=0; snaps_lost=0; snaps_in_batches=0; ep_lost=set(); fresh_single_lost=0; turns_compacted=0; turns=0
    for n in ns:
        for r in R[n]:
            if r['condition']!='warm' or not r['trajectory']: continue
            msgs=r['trajectory']; snap_idx=[]; id2name={}
            # walk: before each assistant msg (index>=2), compute compact of prefix
            last_turn_snaps=[]
            for i,m in enumerate(msgs):
                if m['role']=='assistant' and i>=2:
                    turns+=1
                    view=compact(msgs[:i], snap_idx)
                    if view is not msgs[:i] and any(view[j]['content']!=msgs[j]['content'] for j in snap_idx): turns_compacted+=1
                    if len(last_turn_snaps)>=2:
                        batches+=1; snaps_in_batches+=len(last_turn_snaps)
                        lost=[j for j in last_turn_snaps if view[j]['content']!=msgs[j]['content']]
                        if lost: batches_lost+=1; snaps_lost+=len(lost); ep_lost.add(r["task_id"]+n); print("   ",n,r["task_id"],"succ",r["success"],"batch",len(last_turn_snaps),"digested",len(lost),"turns",r["n_turns"])
                    last_turn_snaps=[]
                    for tc in m.get('tool_calls') or []: id2name[tc['id']]=tc['function']['name']
                elif m['role']=='tool':
                    if id2name.get(m['tool_call_id']) in BROWSER_TOOLS:
                        snap_idx.append(i); last_turn_snaps.append(i)
    print(f"{g}: turns {turns}, turns where old snapshots were compacted {turns_compacted}; turns with >=2 browser results: {batches}; of these, {batches_lost} had pages digested BEFORE the model saw them ({snaps_lost}/{snaps_in_batches} pages), episodes affected {len(ep_lost)}")
