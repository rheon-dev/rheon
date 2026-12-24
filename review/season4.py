import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from season import *
import season
SEEDS = 3
def avg(case, per, wn, hs, F, **kw):
    outs = [run(case, per, wn, hs, seed=sd, forms=F, **kw) for sd in range(SEEDS)]
    return [np.sqrt(np.mean([np.square(o["all"][b]) for o in outs], 0)) for b in range(len(season.BANDS))]
print("(a) a level half-life of a quarter season; seasons 1 / 2-3 / 4-10 / 11-40; columns rel, Aup, lvl")
F = ("rel", "Aup", "lvl")
for case, per, wn, note in [("even", 1, "unit", "1 row a bucket"), ("even", 3, "unit", "3 rows a bucket"), ("even", 12, "logn1", "12 rows a bucket, lognormal"), ("busy", 1, "unit", "2 of 6 phases have 10 rows"),
                            ("even", 1, "x0.001", "every weight 0.001"), ("poisson", 3, "logn1", "3 on average at random times, lognormal")]:
    print(f"  hs 3 {note:42s} | " + line(avg(case, per, wn, 3.0, F, hl_seasons=0.25), F), flush=True)
print("(b) a 2.2.0 state loaded n seasons after its start: kept (rel), the unit start's share cut to the level's rate (cut), the same with T a season long (cut+), and the new form from the start (lvl)")
F = ("rel", "cut", "cut+", "lvl")
season.BANDS = ((3, 6), (6, 13), (13, 40))
for hs in (3.0, 10.0):
    for case, per, wn, note in [("even", 1, "x0.001", "every weight 0.001"), ("even", 1, "x1000", "every weight 1,000"), ("even", 3, "unit", "3 rows a bucket"), ("even", 1, "unit", "1 row a bucket"),
                                ("quiet", 1, "unit", "2 of 6 phases at weight 0.1")]:
        o = avg(case, per, wn, hs, F, load=3)
        print(f"  hs {hs:2.0f} loaded 3 seasons in, {note:28s}: seasons 4-6 / 7-13 / 14-40 | " + line(o, F), flush=True)
