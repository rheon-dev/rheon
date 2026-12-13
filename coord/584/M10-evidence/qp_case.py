import sys, math
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from qp_port import solve_ridge_qp, CONVERGED
from qp_fuzz2 import problem, exact

def kkt(h, c, lo, hi, total, x):
    g = h @ x - c
    tol = 1e-8 * (1 + np.abs(x))
    at_lo = np.isfinite(lo) & (x <= lo + tol); at_hi = np.isfinite(hi) & (x >= hi - tol)
    free = ~at_lo & ~at_hi
    mu = 0.0
    if total is not None and free.any(): mu = g[free].mean()
    r = g - (mu if total is not None else 0.0)
    return dict(stat=np.abs(r[free]).max() if free.any() else 0.0, dual=max(0.0, (-r[at_lo]).max() if at_lo.any() else 0.0, (r[at_hi]).max() if at_hi.any() else 0.0), gmax=np.abs(g).max(), cmax=np.abs(c).max())

for (seed, singular, scales, want) in ((13, True, False, (251, 1191)), (14, True, True, (1051, 1088))):
    rng = np.random.default_rng(seed)
    for t in range(1500):
        h, c, ridge, lo, hi, total, warm, kind = problem(rng, singular, scales)
        d = len(c); info = {}
        sol, status, iters = solve_ridge_qp(h, c, ridge, lo, hi, total, warm, info=info)
        rng.normal(size=d)
        if t in want:
            fe, xe = exact(h, c, lo, hi, total)
            print(f"seed {seed} trial {t} kind {kind} d {d} status {status} iters {iters} {info}")
            print("   eig h", np.linalg.eigvalsh(h))
            print("   x", sol, "\n   xe", xe)
            print("   f", 0.5*sol@h@sol - c@sol, "fe", fe, "kkt", kkt(h, c, lo, hi, total, sol))
            print("   lo", lo, "hi", hi, "total", total, "warm", warm)
