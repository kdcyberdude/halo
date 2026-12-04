import asyncio, json, sys, time
from recall_agent.eval import record_sibling
from recall_agent.harness.browser import BrowserPool
from recall_agent.tasks import generate
async def main():
    pool = await BrowserPool().start()
    out = {}
    try:
        for split, seed in [('train',900),('test',901)]:
            tasks = generate(split, seed, 1, version=2)
            for t in tasks:
                t0=time.time()
                try:
                    cards = await asyncio.wait_for(record_sibling(t, pool), 300)
                except Exception as e:
                    cards = {'error': repr(e)[:300]}
                out[t.template_id] = {'task_id': t.task_id, 'split': split, 'sib_intent': None, 'cards': cards}
                print(t.template_id, len(cards) if isinstance(cards,list) else cards, f'{time.time()-t0:.1f}s', flush=True)
    finally:
        await pool.stop()
    json.dump(out, open('/private/tmp/claude-501/s/381429368473/scratchpad/library.json','w'), default=str, indent=1)
asyncio.run(main())
