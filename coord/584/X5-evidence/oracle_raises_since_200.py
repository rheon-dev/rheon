import tomllib, sys, collections, datetime as dt
from pathlib import Path
wt = Path(sys.argv[1])
d = tomllib.loads((wt / "oracles.toml").read_text())
r = d["raised"]
since = [e for e in r if str(e["date"]) >= "2026-11-19"]
print("raises total", len(r), "since 2.0.0 (2026-11-19):", len(since))
rat = []
for e in since:
    f, t = e["from"], e["to"]
    if isinstance(f,(int,float)) and isinstance(t,(int,float)) and f:
        rat.append((t/f, e))
rat.sort(key=lambda x: -x[0])
for q, e in rat[:14]:
    print(f"{q:6.2f}x {e['date']} {e['key'][:80]}\n        reason: {str(e['reason'])[:260]}")
# cases whose current worst exceeds the worst at the first ledger version they appear? (needs history; skip)
# keys raised more than once since 2.0.0
c = collections.Counter(e['key'] for e in since)
print("keys raised >1 since 2.0.0:", [(k,v) for k,v in c.items() if v>1][:10])
