from recall_agent.tasks import TEMPLATES
from recall_agent.tasks import v2
for k,t in TEMPLATES.items():
    if getattr(t,'version',0)>=2:
        print(t.split, t.budget_turns, k, t.kind, '|', t.intent[:110], '|', v2.V2.get(k,{}).get('targets'))
