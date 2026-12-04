exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
# ideal: (blind/known pages, page-1-first or safe-check variant)
ID={
'forum.wa25.like_user_forum':(4,5),'forum.wa24.downvote_top_k':(4,4),'forum.wa22.upvote_newest':(4,4),'forum.wa6.bio':(3,3),
'forum.wa19.post_in_forums':(4,4),'forge.wa330.follow':(4,4),'forge.wa351.add_members':(4,4),'forge.wa293.invite_collaborators':(4,4),
'forge.wa328.open_issue':(4,4),'forge.wa298.members_of_my_repo':(4,4),'shop.wa257.cancel_orders':(3,3),'shop.wa280.notify':(4,4),
'shop.wa287.out_of_stock':(4,5),'shop.wa742.adjust_price':(4,5),'shop.wa284.tracking':(3,3),'shop.wa368.sku_units_left':(4,5),
'network.real_networkin10.connect_n':(4,5),'network.real_networkin6.invite_role_city':(4,6),'mail.real_gomail1.delete_brand':(4,4),
'mail.real_gomail21.snooze_label':(4,4),'network.chore.role_outreach':(4,5),'shop.chore.cancel_low_stock':(4,5),
'shop.wca10160.total_completed':(4,5),'forge.chore.staff_by_workload':(5,6),'forum.wca30190.upvote_above_avg':(4,5),
'forum.wca30120.top_in_both':(3,3),'forum.wa1510.dislike_user_forum':(4,5),'forum.wa4.subscribe_from_post':(4,4),
'forum.wa27.edit_add_line':(5,6),'forge.wa999.assign_issues':(5,6),'forge.wa354.star_top':(4,4),'shop.wa246.delete_reviews':(4,5),
'shop.wa240.order_address':(4,4),'shop.wa288.count_reviews_term':(3,3),'network.real_networkin1.follow_companies':(4,4),
'mail.real_otp.verify':(4,4),'network.chore.cofounders':(5,6),'mail.chore.otp_batch':(4,4),'shop.chore.process_returns':(5,5),
'forge.chore.assign_to_author':(6,6)}
VER=json.load(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/verdicts.json'))
def cell(rows):
    s=[r['n_turns'] for r in rows if r['success']]
    return (f"{min(s)}/{st.median(s):g}" if s else "–")
def fr(rows):
    return f"{sum(r['fast'] for r in rows)}/{len(rows)}" if rows else "–"
print("| template | split | budget | par | ideal (blind pages / page-1-first or safe) | par − ideal | min/median turns of successes: base · grpo1 · API | fast: base | fast: grpo1 | fast: API (model) | verdict |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for tid in sorted(BUD, key=lambda k:(TEMPLATES[k].split!='train',k)):
    W=lambda ns:[r for n in ns for r in R[n] if r['template_id']==tid and r['condition']=='warm']
    b,g=W(['base']),W(['grpo1'])
    ds=W(['ds_v2cal_tr','ds_v2cal_te','ds_chore_tr','ds_chore_te']); gl=W(['glm_chore_tr','glm_chore_te'])
    api=[]
    if ds: api.append(('DS',ds))
    if gl: api.append(('GLM',gl))
    best=max(api,key=lambda x: sum(r['fast'] for r in x[1])/len(x[1])) if api else None
    apicell=' / '.join(f"{nm} {cell(rs)}" for nm,rs in api) or '–'
    fapi=' · '.join(f"{nm} {fr(rs)}" for nm,rs in api) or '–'
    i1,i2=ID[tid]; p=PAR[tid]
    sl=f"{p-i2:+d}" if i1==i2 else f"{p-i1:+d} / {p-i2:+d}"
    print(f"| {tid} | {TEMPLATES[tid].split} | {BUD[tid]} | {p} | {i1 if i1==i2 else f'{i1} / {i2}'} | {sl} | {cell(b)} · {cell(g)} · {apicell} | {fr(b)} | {fr(g)} | {fapi} | {VER.get(tid,'')} |")
