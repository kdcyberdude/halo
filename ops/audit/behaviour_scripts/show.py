import json,sys
# usage: show.py file filter_expr [n] [maxchars]
f, expr = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv)>3 else 1
mc = int(sys.argv[4]) if len(sys.argv)>4 else 400
k=0
for l in open(f):
    r=json.loads(l)
    if not eval(expr): continue
    k+=1
    print('#'*20, r['task_id'], r['condition'], 'succ',r['success'], 'fast',r.get('fast_success'), 'turns',r['n_turns'],'par',r.get('par_turns'), r['grade_detail'][:200], 'err', r.get('error'))
    print('ANSWER:', str(r['answer'])[:300])
    for m in r['trajectory'][1:]:
        if m['role']=='user': print('USER:', m['content'][:mc]); continue
        if m['role']=='assistant':
            print('A>', (m.get('content') or '')[:mc].replace('\n',' / '))
            for tc in m.get('tool_calls') or []:
                print('   CALL', tc['function']['name'], tc['function']['arguments'][:mc])
        else:
            print('   T:', str(m['content'])[:mc].replace('\n',' / '))
    if k>=n: break
