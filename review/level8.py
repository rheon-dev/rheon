"""(a) A row of weight 2 against the row twice at one stamp, and a light row before or after it, from a common first stamp on.
(b) 2.2.0 states loaded into the capped mean."""
import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level2 import *
K2 = 400
def streams(wk, first, hl, rng, stamps=120, common=1):
    """Three streams of the same stamps: once (2w, light), twice (w, w, light), turned (light, 2w)."""
    d = np.concatenate([[1.0], rng.exponential(1.0, stamps - 1)]) if True else None
    r, ql, qb = matched(hl)
    ys = rng.standard_normal((stamps, K2)).cumsum(0) * 0.05 + rng.standard_normal((stamps, K2))
    ws = np.ones((stamps, K2)) if wk == "unit" else rng.lognormal(0, 1.0, (stamps, K2))
    out = {}
    for name in ("once", "twice", "turned"):
        S, Y, Wt, mark = [], [], [], []
        # burn-in so that run()'s handover has a fit behind it
        for i in range(60):
            S.append(np.ones(K2)); Y.append(rng.standard_normal(K2) * 0 + ys[0]); Wt.append(np.ones(K2)); mark.append(False)
        for i in range(stamps):
            w = ws[i]; light = 0.01 * w; y = ys[i]
            if i < common: rows = [(y, w)]
            elif name == "once": rows = [(y, 2 * w), (-y, light)]
            elif name == "twice": rows = [(y, w), (y, w), (-y, light)]
            else: rows = [(-y, light), (y, 2 * w)]
            for k, (yy, ww) in enumerate(rows):
                S.append(np.full(K2, d[i] if k == 0 else 0.0)); Y.append(yy); Wt.append(ww); mark.append(k == 0 and i > 0)
        out[name] = (np.array(S), np.array(Y), np.array(Wt), np.array(mark[60:]))
    return out
import level2
print("(a) forecast of the next stamp: |once - twice| and |once - turned|, max over 400 series, in the noise's sd (1), by stamps after the common one")
for wk in ("unit", "logn1"):
    for first, hl in ((1.0, 8), (1 / 3600, 8), (1.0, 40)):
        for form in ("Au", "capmean", "held", "heldcap"):
            rng = np.random.default_rng([len(wk), int(first * 3600), hl])
            st = streams(wk, first, hl, rng)
            level2.B = 60
            f = {n: level2.run(s, y, w, hl, first, form, B=60)[m] for n, (s, y, w, m) in st.items()}
            d1 = np.abs(f["once"] - f["twice"]); d2 = np.abs(f["once"] - f["turned"])
            print(f"  weights {wk:6s} first {first:8.2g} hl {hl:2d} {form:8s}: twice {d1[:5].max():.1e} / {d1[5:20].max():.1e} / {d1[20:].max():.1e}   turned {d2[:5].max():.1e} / {d2[5:20].max():.1e} / {d2[20:].max():.1e}   (stamps 1-5 / 6-20 / 21 on)")
level2.B = 1500
def b3(p, ref, lv, n0):
    return " / ".join(f"{np.sqrt(np.mean((p[n0+a:n0+b] - lv[n0+a:n0+b])**2) / np.mean((ref[n0+a:n0+b] - lv[n0+a:n0+b])**2)):.2f}" for a, b in ((0, 10), (10, 50), (50, 200)))
print("(b) rows 1-10 / 11-50 / 51-200 after the load, over the never-stopped fit's; the capped mean after the load")
print(f"{'case':52s} | {'2.2.0 going on':18s} | {'u = A/W':18s} | {'u = 1 - lam^T':18s} | {'the larger':18s}")
for ck, first, c, hl, n0 in [("even",1,1,20,100),("even",1/3600,1,20,10),("even",1/3600,1,20,100),("even",1/3600,1,50,100),("poisson",1/3600,1,50,100),("even",60,1,20,10),
                             ("even",1,1000.0,20,10),("even",1,1000.0,50,10),("even",1,1000.0,50,60),("poisson",1,1000.0,50,10),("even",1,0.001,20,60),("even",1,0.001,50,60),("five",1/3600,1,50,60)]:
    rng = np.random.default_rng([len(ck), int(first * 3600), int(c * 1000), hl, n0])
    s, w, lv, y, _ = make(ck, "unit", hl, rng); ws = w * c
    ref = run(s, y, w, hl, first, "ref"); lvB = lv[1500:]
    rel = run(s, y, ws, hl, first, "rel")
    res = [b3(run(s, y, ws, hl, first, "heldcap", load=(n0, how)), ref, lvB, n0) for how in ("AW", "T", "max")]
    print(f"{ck:8s} first {first:8.2g} weights x{c:<6g} hl {hl} n0 {n0:3d} | {b3(rel, ref, lvB, n0):18s} | " + " | ".join(f"{x:18s}" for x in res), flush=True)
