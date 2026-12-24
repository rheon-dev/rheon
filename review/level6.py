"""2.2.0 known-start states loaded: u = A/W, u = 1 - lam^T, and the larger of the two (W never above the settled weight its rows give)."""
import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level2 import *
def b3(p, ref, lv, n0):
    return " / ".join(f"{np.sqrt(np.mean((p[n0+a:n0+b] - lv[n0+a:n0+b])**2) / np.mean((ref[n0+a:n0+b] - lv[n0+a:n0+b])**2)):.2f}" for a, b in ((0, 10), (10, 50), (50, 200)))
print(__doc__)
print("rows 1-10 / 11-50 / 51-200 after the load, over the never-stopped fit's")
print(f"{'case':44s} | {'2.2.0 going on':18s} | {'u = A/W':18s} | {'u = 1 - lam^T':18s} | {'the larger':18s}")
for ck, first, c, hl, n0 in [("even",1,1,20,100),("even",1/3600,1,20,10),("even",1/3600,1,20,100),("even",1/3600,1,50,100),("poisson",1/3600,1,50,100),("even",60,1,20,10),
                             ("even",1,1000.0,20,10),("even",1,1000.0,50,10),("even",1,1000.0,50,60),("poisson",1,1000.0,50,10),("even",1,0.001,20,60),("even",1,0.001,50,60),("even",1/3600,1000.0,50,60)]:
    rng = np.random.default_rng([len(ck), int(first * 3600), int(c * 1000), hl, n0])
    s, w, lv, y, _ = make(ck, "unit", hl, rng); ws = w * c
    ref = run(s, y, w, hl, first, "ref"); lvB = lv[B:]
    rel = run(s, y, ws, hl, first, "rel")
    res = [b3(run(s, y, ws, hl, first, "Au", load=(n0, how)), ref, lvB, n0) for how in ("AW", "T", "max")]
    print(f"{ck:8s} first {first:8.2g} weights x{c:<6g} hl {hl} n0 {n0:3d} | {b3(rel, ref, lvB, n0):18s} | " + " | ".join(f"{x:18s}" for x in res), flush=True)
