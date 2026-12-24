import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from season import *
F = ("rel", "Aup", "lvl", "re")
SEEDS = 4
def avg(case, per, wn, hs, **kw):
    outs = [run(case, per, wn, hs, seed=sd, forms=F, **kw) for sd in range(SEEDS)]
    return {k: [np.sqrt(np.mean([np.square(o[k][b]) for o in outs], 0)) for b in range(len(BANDS))] for k in outs[0]}
print("seasons 1 / 2-3 / 4-10 / 11-40; columns " + ", ".join(F))
for hs in (3.0, 10.0):
    for case, per, wn, first, note in [("even", 1, "logn2", None, "1 row a bucket, lognormal sigma 2"), ("even", 3, "logn2", None, "3 rows a bucket, lognormal sigma 2"),
                                       ("poisson", 3, "logn2", None, "3 on average at random times, lognormal sigma 2"),
                                       ("even", 1, "unit", (3, 100.0), "fourth row of weight 100"), ("even", 3, "unit", (7, 100.0), "3 rows a bucket, eighth row of weight 100"),
                                       ("even", 3, "unit", (7, 0.01), "3 rows a bucket, eighth row of weight 0.01")]:
        o = avg(case, per, wn, hs, first=first)
        print(f"hs {hs:2.0f} {note:48s} | " + line(o["all"], F), flush=True)
