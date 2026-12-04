exec(open('/private/tmp/claude-501/s/381429368473/scratchpad/speedpar/load.py').read())
for n in ['base','grpo1']:
    W=[r for r in R[n] if r['condition']=='warm']
    s=[r for r in W if r['success']]; sl=[r for r in s if not r['fast']]
    print(n,'succ',len(s),'slow',len(sl),'replay failures in successes',sum(r['n_replay_failures'] for r in s),'in slow',sum(r['n_replay_failures'] for r in sl),
      'python calls slow',sum(r['tool_calls_by_name'].get('python',0) for r in sl),'mean turns slow',st.mean(r['n_turns'] for r in sl), 'mean excess over par', st.mean(r['n_turns']-r['par'] for r in sl),
      'over par by 1:',sum(1 for r in sl if r['n_turns']-r['par']==1),'by2',sum(1 for r in sl if r['n_turns']-r['par']==2),'by3+',sum(1 for r in sl if r['n_turns']-r['par']>=3))
