| template | split | budget | par | ideal (blind pages / page-1-first or safe) | par − ideal | min/median turns of successes: base · grpo1 · API | fast: base | fast: grpo1 | fast: API (model) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| forge.chore.staff_by_workload | train | 10 | 6 | 5 / 6 | +1 / +0 | 8/8.5 · 8/8 · DS 6/8 / GLM 8/8 | 0/4 | 0/4 | DS 1/2 · GLM 0/2 | Tight (0-1). Both repo searches fit in 1 turn; agents use 2-3. 0 fast for base/grpo1. |
| forge.wa293.invite_collaborators | train | 8 | 5 | 4 | +1 | 5/6.5 · 5/7.5 · DS 4/4.5 | 1/4 | 1/4 | DS 2/2 | OK. Same UI-navigation waste. |
| forge.wa298.members_of_my_repo | train | 5 | 3 | 4 | -1 | 5/5 · 5/5 · DS – | 0/4 | 0/4 | DS 0/2 | **Unreachable** (par 3 < ideal 4: lookup, repo search, members page, done). Only possible by skipping or merging the lookup. No card for the members page. 0 fast in every model. |
| forge.wa328.open_issue | train | 8 | 5 | 4 | +1 | 4/4.5 · 4/5 · DS 5/5 | 2/4 | 2/4 | DS 2/2 | OK. |
| forge.wa330.follow | train | 8 | 5 | 4 | +1 | 4/6 · 4/5 · DS 4/4 | 1/4 | 2/4 | DS 2/2 | OK. |
| forge.wa351.add_members | train | 8 | 5 | 4 | +1 | 5/5.5 · 5/5 · DS 5/5.5 | 2/4 | 3/4 | DS 1/2 | OK. Agents type into the UI search instead of opening /?q= (+1-2). |
| forum.wa19.post_in_forums | train | 8 | 5 | 4 | +1 | 5/6.5 · 6/6 · DS 5/5.5 | 1/4 | 0/4 | DS 1/2 | OK. /forums shows forum ids (#sub-N); agents open /forums and then /submit (+1). |
| forum.wa22.upvote_newest | train | 10 | 6 | 4 | +2 | 4/4 · 4/4 · DS 6/8 | 3/4 | 3/4 | DS 1/2 | Too lenient (+2). |
| forum.wa24.downvote_top_k | train | 10 | 6 | 4 | +2 | 4/4.5 · 5/5 · DS 4/4 | 4/4 | 4/4 | DS 2/2 | Too lenient (+2): k is given, so the page count is known. |
| forum.wa25.like_user_forum | train | 10 | 6 | 4 / 5 | +2 / +1 | 5/6.5 · 6/6 · DS 5/5.5 | 2/4 | 2/4 | DS 2/2 | OK. User-page count unknown, so page 1 then rest; 2nd lookup and 1-by-1 post pages make runs slow. |
| forum.wa6.bio | train | 4 | 3 | 3 | +0 | 3/3 · 3/3 · DS 3/3 | 4/4 | 4/4 | DS 2/2 | Zero slack, but trivially met (100%). |
| forum.wca30120.top_in_both | train | 6 | 4 | 3 | +1 | 4/5.5 · 4/4 · DS 5/5 / GLM 5/5 | 1/4 | 3/4 | DS 0/2 · GLM 0/2 | OK (+1). n is given, so the pages are known. |
| forum.wca30190.upvote_above_avg | train | 8 | 5 | 4 / 5 | +1 / +0 | 5/6 · 5/6 · DS 5/5 / GLM 5/6 | 1/4 | 1/4 | DS 1/2 · GLM 1/2 | Tight: 0 slack if python is used for the average (every model does). |
| mail.real_gomail1.delete_brand | train | 8 | 5 | 4 | +1 | 5/5 · 5/5 · DS 5/6.5 | 3/4 | 3/4 | DS 1/2 | OK. Waste: re-searching after the deletes (6 verification turns). |
| mail.real_gomail21.snooze_label | train | 8 | 5 | 4 | +1 | 4/4 · 4/4 · DS 4/4 | 4/4 | 4/4 | DS 2/2 | OK (all fast). |
| network.chore.role_outreach | train | 8 | 5 | 4 / 5 | +1 / +0 | 7/7 · 6/7 · DS 8/8 / GLM 6/7 | 0/4 | 0/4 | DS 0/2 · GLM 0/2 | Tight (0-1) if person pages are checked. 0 fast in every model. |
| network.real_networkin10.connect_n | train | 8 | 5 | 4 / 5 | +1 / +0 | 8/8 · 6/7 · DS 5/6.5 | 0/4 | 0/4 | DS 1/2 | Tight (0-1). Incoming invites are visible only on /network; per-person status needs person pages. |
| network.real_networkin6.invite_role_city | train | 10 | 6 | 4 / 6 | +2 / +0 | 8/8.5 · 8/8 · DS 8/8 | 0/4 | 0/4 | DS 0/2 | Tight (0-2). Role search spans 3-5 pages, plus a /network or person-page status check. Every model has a min of 8. |
| shop.chore.cancel_low_stock | train | 10 | 6 | 4 / 5 | +2 / +1 | – · 9/9 · DS 9/9.5 / GLM – | 0/4 | 0/4 | DS 0/2 · GLM 0/2 | OK. Both reports are independent and fit in 1 turn; the designer plan reads them in sequence. |
| shop.wa257.cancel_orders | train | 8 | 5 | 3 | +2 | 3/3 · 3/3 · DS 3/3 | 4/4 | 4/4 | DS 2/2 | Too lenient (+2): needs no read at all. |
| shop.wa280.notify | train | 8 | 5 | 4 | +1 | 7/7 · 5/5 · DS 6/6.5 | 0/4 | 1/4 | DS 0/2 | OK. /admin/orders?q=<name>&status=pending gives the target order; agents go via customer pages. |
| shop.wa284.tracking | train | 8 | 5 | 3 | +2 | 4/4 · 4/4 · DS 5/5 | 4/4 | 4/4 | DS 1/2 | Too lenient (+2), but the card hides a trap: 'Federal Express' must be sent as 'FedEx', and the check passes when the server ignores it. 8/8 base+grpo1 runs need a redo turn. |
| shop.wa287.out_of_stock | train | 8 | 5 | 4 / 5 | +1 / +0 | 4/4 · 4/4 · DS – | 3/4 | 1/4 | DS 0/2 | OK. |
| shop.wa368.sku_units_left | train | 8 | 5 | 4 / 5 | +1 / +0 | 6/7 · 7/7.5 · DS 4/4.5 | 0/4 | 0/4 | DS 2/2 | Tight (0-1). The target page in the qty-sorted list is unknown. A 19-page batch was compacted away (failure). |
| shop.wa742.adjust_price | train | 10 | 6 | 4 / 5 | +2 / +1 | 6/6 · 6/6 · DS 7/8.5 | 2/4 | 2/4 | DS 0/2 | OK / lenient. Waste: reads after the writes to verify (4). |
| shop.wca10160.total_completed | train | 10 | 6 | 4 / 5 | +2 / +1 | 5/5 · 5/5.5 · DS 5/5 / GLM 5/5.5 | 3/4 | 3/4 | DS 2/2 · GLM 2/2 | OK / lenient. Ideal is 3 if summed mentally; python is a turn of its own. |
| forge.chore.assign_to_author | test | 12 | 7 | 6 | +1 | – · – · DS 6/6 / GLM 6/6 | – | – | DS 3/3 · GLM 3/3 | OK. |
| forge.wa354.star_top | test | 8 | 5 | 4 | +1 | – · – · DS 4/4 | – | – | DS 3/3 | OK. |
| forge.wa999.assign_issues | test | 10 | 6 | 5 / 6 | +1 / +0 | – · – · DS 5/5 | – | – | DS 3/3 | Tight (0-1). The repo search can be merged with the lookup. |
| forum.wa1510.dislike_user_forum | test | 10 | 6 | 4 / 5 | +2 / +1 | – · – · DS 5/5 | – | – | DS 3/3 | OK (test store has a GET /u/{u_slug} card). |
| forum.wa27.edit_add_line | test | 10 | 6 | 5 / 6 | +1 / +0 | – · – · DS 4/8 | – | – | DS 1/3 | Tight: the body is required, so each post must be read. |
| forum.wa4.subscribe_from_post | test | 8 | 5 | 4 | +1 | – · – · DS 7/7 | – | – | DS 0/3 | OK. The grader ignores 'from the page of the post', and /forums gives the ids. DS opens the post pages (0/3 fast). |
| mail.chore.otp_batch | test | 8 | 5 | 4 | +1 | – · – · DS – / GLM 8/8 | – | – | DS 0/3 · GLM 0/3 | OK. Same as otp.verify; models open every email one by one. |
| mail.real_otp.verify | test | 8 | 5 | 4 | +1 | – · – · DS 8/8 | – | – | DS 0/3 | OK. The code is in the email subject, so one search per request is enough; agents open messages and use the UI. |
| network.chore.cofounders | test | 10 | 6 | 5 / 6 | +1 / +0 | – · – · DS 10/10 / GLM 6/6 | – | – | DS 0/3 · GLM 2/3 | Tight (0-1). |
| network.real_networkin1.follow_companies | test | 8 | 5 | 4 | +1 | – · – · DS 5/5.5 | – | – | DS 1/3 | OK. |
| shop.chore.process_returns | test | 10 | 6 | 5 | +1 | – · – · DS 6/6.5 / GLM 5/6 | – | – | DS 1/3 · GLM 2/3 | OK. |
| shop.wa240.order_address | test | 10 | 6 | 4 | +2 | – · – · DS 4/5 | – | – | DS 2/3 | Lenient (+2): /admin/orders?q=<customer>&status=… is 1 read. |
| shop.wa246.delete_reviews | test | 10 | 6 | 4 / 5 | +2 / +1 | – · – · DS 4/5 | – | – | DS 3/3 | OK / lenient. |
| shop.wa288.count_reviews_term | test | 5 | 3 | 3 | +0 | – · – · DS 3/4 | – | – | DS 1/3 | Zero slack (par = ideal = 3). |
