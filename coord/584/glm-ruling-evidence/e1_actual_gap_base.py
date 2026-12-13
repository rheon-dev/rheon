"""The built branch wheel (slot 3, _rheon.abi3.so of 22:32, sources at b6ebef9b4's glm)
on tests/convergence.py's own consistency stream: signed gap to statsmodels' MLE per
coefficient, per cut, 50 seeds, at the registered truth (+0.5) and at intercept -0.5.
Read-only: imports the built module, writes e1_actual_gap_base.npz beside this file."""
import sys, json
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/4/tests")
import numpy as np
import convergence as cv

CUTS = [500, 2000, 8000, 32000]
reg = cv.REGISTRY["glm"]
out = {}
for name, truth in (("plus", np.array([0.5, 0.3, -0.2])), ("minus", np.array([-0.5, 0.3, -0.2]))):
    D = np.zeros((50, len(CUTS), 3)); T = np.zeros_like(D); O = np.zeros_like(D)
    for seed in cv.seeds(50):
        s = cv.poisson(CUTS[-1], seed, coef=truth)
        path = cv.fit(reg.build(cv.INF), s.frame, CUTS)
        for ci, c in enumerate(CUTS):
            o = cv.oracle_at(reg, s, c, cv.INF)
            D[seed, ci] = path[c] - o
            T[seed, ci] = path[c] - truth
            O[seed, ci] = o - truth
    out[name] = (D, T, O)
    print(name, "truth", truth)
    for ci, c in enumerate(CUTS):
        g = np.abs(D[:, ci]).max(axis=1)
        print(f"  n={c:6d} gap worst {g.max():.6g} p95 {np.quantile(g,0.95):.6g} median {np.median(g):.6g}"
              f" | mean signed diff x n: {np.round(D[:,ci].mean(axis=0)*c,3)} sd x n: {np.round(D[:,ci].std(axis=0)*c,3)}"
              f" | oracle-truth mean x n {np.round(O[:,ci].mean(axis=0)*c,2)} | max|to truth| mean {np.abs(T[:,ci]).max(axis=1).mean():.5f}")
np.savez("/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence/e1_actual_gap_base.npz",
         **{f"{k}_{n}": v for k, t in out.items() for n, v in zip("DTO", t)})
print("seeds", list(cv.seeds(50))[:5], "...")
