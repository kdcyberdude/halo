"""TEMPORARY spike (Dec 8): snapshots of the shop admin pages; overrides shop.v3.fraud_hold. Delete after."""
import re
from ..core import expert


@expert("shop.v3.fraud_hold")
def spike(c):
    yield c.lookup("put an order on hold")
    a = (yield c.browse("Admin.", "/admin"))[-1]
    pol = re.search(r"/url: (\S*polic\S*)", a).group(1)
    b = (yield c.browse("Policies.", pol))[-1]
    fr = re.findall(r"/url: (\S+)", b[b.index("main"):])
    fr = [u for u in fr if "fraud" in u] or fr
    d = (yield c.browse("Fraud.", fr[0]))[-1]
    yield c.done("Spike.", "ADMIN<<" + a[a.index("main"):][:2500] + ">>POL<<" + b[b.index("main"):][:2000] + ">>FRAUD<<" + d[d.index("main"):][:2500] + ">>" + str((len(a), len(b), len(d))))
