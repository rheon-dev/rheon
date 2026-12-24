"""Every weight times a constant: the truth unchanged, only the fit sees the scale. Then the same states loaded."""
import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level2 import *
def b3(p, ref, lv, n0):
    return " / ".join(f"{np.sqrt(np.mean((p[n0+a:n0+b] - lv[n0+a:n0+b])**2) / np.mean((ref[n0+a:n0+b] - lv[n0+a:n0+b])**2)):.2f}" for a, b in ((0, 10), (10, 50), (50, 200)))
for ck, c, hl in [("even", 1000.0, 20), ("even", 1000.0, 50), ("poisson", 1000.0, 50), ("even", 0.001, 20), ("even", 0.001, 50)]:
    rng = np.random.default_rng([len(ck), int(c * 1000), hl])
    s, w, lv, y, (r, ql, qb) = make(ck, "unit", hl, rng)
    ref = run(s, y, w, hl, 1.0, "ref"); lvB = lv[B:]; ws = w * c
    out = {f: run(s, y, ws, hl, 1.0, f) for f in ("rel", "Au", "onestep")}
    same = np.abs(out["Au"] - run(s, y, w, hl, 1.0, "Au")).max()
    print(f"{ck} every weight {c:g}, hl {hl}: from the start, rows 1-10 / 11-50 / 51-200 / 201-1200: 2.2.0 {bands(out['rel'], ref, lvB)} | one step {bands(out['onestep'], ref, lvB)} | A/u {bands(out['Au'], ref, lvB)} (max move of A/u's forecasts against weight 1: {same:.1e})")
    for n0 in (10, 60):
        aw = run(s, y, ws, hl, 1.0, "Au", load=(n0, "AW")); tt = run(s, y, ws, hl, 1.0, "Au", load=(n0, "T"))
        print(f"     saved by 2.2.0 after {n0} rows, rows 1-10 / 11-50 / 51-200 after the load: 2.2.0 going on {b3(out['rel'], ref, lvB, n0)} | u = A/W {b3(aw, ref, lvB, n0)} | u = 1 - lam^T {b3(tt, ref, lvB, n0)}")
