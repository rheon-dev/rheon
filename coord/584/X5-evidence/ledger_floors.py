import tomllib, sys
from pathlib import Path
wt = Path(sys.argv[1])
doc = tomllib.loads((wt / "oracles.toml").read_text())
cases = doc["case"]
tol = doc["meta"]["tolerance"]
rows = []
for c, e in cases.items():
    if "floor" in e and "worst" in e:
        ideal = e.get("ideal", 0.0)
        gap = abs(e["worst"] - ideal)
        rows.append((e["floor"] / gap if gap else float("inf"), c, e["floor"], e["worst"]))
rows.sort()
print("cases with a floor:", len(rows), "of", len(cases))
import math
fin = [r for r in rows if math.isfinite(r[0])]
q = lambda p: fin[int(p * (len(fin) - 1))][0]
print("floor / measured gap quantiles: min %.2f q25 %.2f median %.2f q75 %.2f q90 %.2f max %.2f" % (q(0), q(.25), q(.5), q(.75), q(.9), q(1)))
print("floor at or above 10x the measured gap:", sum(1 for r in rows if r[0] >= 10), " infinite (gap 0):", sum(1 for r in rows if not math.isfinite(r[0])))
for r in rows[-12:]:
    print("  %.1fx %s floor=%g worst=%g" % r)
# statistical cases: tolerance 2% => case can move 2% each push? no, judged against fixed ledger.
