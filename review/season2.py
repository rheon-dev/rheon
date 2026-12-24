import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from season import *
SEEDS = 4
def avg(case, per, wn, hs, **kw):
    outs = [run(case, per, wn, hs, seed=sd, **kw) for sd in range(SEEDS)]
    return {k: [np.sqrt(np.mean([np.square(o[k][b]) for o in outs], 0)) for b in range(len(BANDS))] for k in outs[0]}
print("seasons 1 / 2-3 / 4-10 / 11-40 after the start; columns " + ", ".join(FORMS) + f"; {SEEDS} streams of 200 series a line")
cases = [("busy", 1, "unit", (1, 4), None, "2 of 6 phases have 10 rows a bucket, the rest 1"),
         ("busy", 1, "logn1", (1, 4), None, "the same, lognormal weights"),
         ("busy_w", 1, "unit", (1, 4), None, "2 of 6 phases have rows of weight 10"),
         ("quiet", 1, "unit", (1, 4), None, "2 of 6 phases have rows of weight 0.1"),
         ("empty", 1, "unit", (1, 4), None, "2 of 6 phases are empty in 7 seasons of 10"),
         ("empty_all", 1, "unit", None, None, "every bucket empty half the time"),
         ("empty_all", 3, "logn1", None, None, "the same, 3 rows a bucket, lognormal"),
         ("late", 1, "unit", (2,), None, "one phase first seen 8 seasons in"),
         ("drift", 1, "unit", None, None, "rows a bucket rise from 1 to 4 over seasons 4-16"),
         ("even", 1, "unit", (0,), 0.01, "first row of weight 0.01"),
         ("even", 1, "unit", (0,), 100.0, "first row of weight 100"),
         ("even", 3, "unit", (0,), 0.01, "3 rows a bucket, first row of weight 0.01"),
         ("even", 3, "unit", (0,), 100.0, "3 rows a bucket, first row of weight 100"),
         ("poisson", 1, "logn1", None, None, "a row a bucket on average at random times, lognormal"),
         ("poisson", 3, "logn1", None, None, "3 a bucket on average at random times, lognormal")]
for hs in (3.0, 10.0):
    for case, per, wn, klass, first, note in cases:
        o = avg(case, per, wn, hs, klass=klass, first=first)
        print(f"hs {hs:2.0f}  {note}")
        for k, v in o.items():
            print(f"      {dict(all='all rows', **{'in': 'those phases', 'out': 'the others'})[k]:13s} | " + line(v), flush=True)
