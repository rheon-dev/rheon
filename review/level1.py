import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level import *
N, K = 1200, 400
def steps(kind, first, rng):
    if kind == "even": s = np.ones((N, K))
    elif kind == "poisson": s = rng.exponential(1.0, (N, K))
    elif kind == "bursty": s = np.maximum(rng.gamma(0.3, 1 / 0.3, (N, K)), 1e-9)
    elif kind == "five": s = np.where((np.arange(N) % 5 == 0)[:, None], 5.0, 0.0) * np.ones((N, K))
    elif kind == "int3":
        t = np.floor(np.cumsum(rng.exponential(1 / 3, (N, K)), axis=0)); s = np.diff(t, axis=0, prepend=0.0)
    s[0] = first
    return s
def weights(kind, rng):
    if kind == "unit": return np.ones((N, K))
    if kind == "logn1": return rng.lognormal(0, 1, (N, K))
    if kind == "logn2": return rng.lognormal(0, 2, (N, K))
    if kind == "heavy1": w = np.ones((N, K)); w[0] = 100.0; return w
    if kind == "light1": w = np.ones((N, K)); w[0] = 0.01; return w
    if kind == "heavy5": w = np.ones((N, K)); w[4] = 100.0; return w
    if kind == "zero20": w = np.ones((N, K)); w[rng.random((N, K)) < 0.2] = 0.0; return w
f = lambda v: " / ".join(f"{x:.2f}" if x < 100 else f"{x:.0f}" for x in v)
print("rms forecast error over the exact filter's, rows 1-10 / 11-50 / 51-200 / 201-1200; 400 series a line")
print(f"{'clock':8s} {'first':>8s} {'weights':8s} {'hl':>3s} | {'2.2.0':27s} | {'one step':27s} | {'A/u':27s} | {'A/u, rate of rows before':27s}")
cases = [("even",1,"unit",20),("even",1/3600,"unit",20),("even",1/3600,"unit",50),("even",60,"unit",20),("poisson",1,"unit",50),("poisson",1/3600,"unit",50),
         ("bursty",1,"unit",20),("five",1/3600,"unit",50),("five",1,"unit",20),("int3",1,"unit",20),("even",1,"logn1",20),("even",1,"logn2",20),("poisson",1,"logn2",20),
         ("even",1,"heavy1",20),("even",1,"light1",20),("even",1,"heavy5",20),("even",1/3600,"heavy1",20),("even",1,"zero20",20),("int3",1,"logn1",20)]
for ck, first, wk, hl in cases:
    rng = np.random.default_rng([len(ck), int(first * 3600), len(wk), hl])
    r, ql, qb = matched(hl); P0 = settled(r, ql, qb)
    s = steps(ck, first, rng); w = weights(wk, rng)
    lv, y, given = truth(s, w, r, ql, qb, P0, rng)
    kfp = exact(s, y, w, r, ql, qb, P0, given)
    line = f"{ck:8s} {first:8.2g} {wk:8s} {hl:3d} |"
    for form in ("rel", "onestep", "Au", "Au_prev"):
        line += " " + f"{f(ratios(holt_known(s, y, w, hl, given, form), kfp, lv)):27s}" + " |"
    print(line, flush=True)
