exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/attr.py').read().split("if __name__=='__main__':")[0])
for n in R:
    for r in R[n]:
        if r['condition']=='warm' and r['success']:
            ideal,te,cnt=analyse(r)
            if te<0 or te<sum(cnt.values()): print(n, r['task_id'], 'turns',r['n_turns'],'ideal',ideal,'feas',r['feasible'],dict(cnt))
