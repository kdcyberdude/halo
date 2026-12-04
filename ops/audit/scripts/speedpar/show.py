exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
run,tid,cond=sys.argv[1],sys.argv[2],sys.argv[3]
idx=int(sys.argv[4]) if len(sys.argv)>4 else 0
W=int(sys.argv[5]) if len(sys.argv)>5 else 400
rows=[r for r in R[run] if (r['task_id'].startswith(tid) or r['template_id']==tid) and r['condition']==cond]
r=rows[idx]
print(r['task_id'],'succ',r['success'],'turns',r['n_turns'],'par',r['par'],r['tool_calls_by_name'],'cards',r['n_cards_preloaded'],r['grade_detail'][:300])
for m in r['trajectory'][1:]:
    if m['role']=='assistant':
        print('\n>>> ASSIST:',(m['content'] or '')[:300])
        for tc in m.get('tool_calls',[]): print('   CALL',tc['function']['name'],tc['function']['arguments'][:W])
    else:
        print('  <',m['role'],(m['content'] or '')[:W].replace('\n','\n    '))
