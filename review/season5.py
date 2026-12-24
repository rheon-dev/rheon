import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from season import *
import season
SEEDS = 3
def avg(case, per, wn, hs, F, **kw):
    outs = [run(case, per, wn, hs, seed=sd, forms=F, **kw) for sd in range(SEEDS)]
    return [np.sqrt(np.mean([np.square(o["all"][b]) for o in outs], 0)) for b in range(len(season.BANDS))]
print("a 2.2.0 state loaded n seasons after its start: kept (rel); each seen phase's weight cut to the settled weight at the level's rate where the level's start was too heavy (cutmin); the new form from the start (lvl)")
F = ("rel", "cutmin", "lvl")
for n0 in (3, 12):
    season.BANDS = ((n0, n0 + 3), (n0 + 3, n0 + 10), (n0 + 10, 40))
    for hs in (3.0, 10.0):
        for case, per, wn, note in [("even", 1, "x0.001", "every weight 0.001"), ("even", 1, "logn1", "lognormal weights"), ("even", 1, "x1000", "every weight 1,000"), ("even", 3, "unit", "3 rows a bucket"),
                                    ("even", 1, "unit", "1 row a bucket"), ("poisson", 1, "unit", "a row a bucket on average, random times"), ("quiet", 1, "unit", "2 of 6 phases at weight 0.1"),
                                    ("busy_w", 1, "x0.001", "weights 0.001, 2 of 6 phases 0.01")]:
            o = avg(case, per, wn, hs, F, load=n0)
            print(f"  hs {hs:2.0f} loaded {n0:2d} seasons in, {note:40s}: next 3 seasons / 7 more / the rest | " + line(o, F), flush=True)
