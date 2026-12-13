"""tests/test_second_opinion_glm.py's twenty-coefficient Poisson design (the glum_twenty grid's):
gap to statsmodels' unpenalized fit in its standard errors, the built wheel, the replica, and the
replica with the proposed term. Also which coefficient carries the gap, and the calibration of the
predictions' total (sum of the fit's means over the rows / sum of the targets) at the end."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence")
import numpy as np, statsmodels.api as sm
import test_second_opinion_glm as t
import replica2 as r2

for n in (10_000, 100_000):
    S = 5
    data = [t.design("poisson", 20, n, s) for s in range(S)]
    built = np.array([t.online("poisson", X, y)[0] if t.online("poisson", X, y).ndim > 1 else t.online("poisson", X, y) for X, y in data])
    fits = [sm.GLM(y, X, family=sm.families.Poisson()).fit(tol=1e-12, maxiter=200) for X, y in data]
    orc = np.array([f.params for f in fits]); se = np.array([f.bse for f in fits])
    print(f"n={n}")
    g = np.abs(built - orc) / se
    print(f"  wheel          worst seed's max gap {g.max(axis=1).max():.4f} SE; per seed {np.round(g.max(axis=1), 3)}; intercept gap/SE {np.round(((built - orc) / se)[:, 0], 3)}")
    for mode in ("built", "rho"):
        rep, n0 = r2.run(data, [n], np.inf, mode)
        rep = rep[:, 0]
        if mode == "built":
            print(f"  replica - wheel {np.abs(rep - built).max():.2e}; commit rows {sorted(set(n0))}")
        g = np.abs(rep - orc) / se
        tot = [np.exp(X @ b).sum() / y.sum() for (X, y), b in zip(data, rep)]
        print(f"  replica {mode:6s} worst seed's max gap {g.max(axis=1).max():.4f} SE; per seed {np.round(g.max(axis=1), 3)}; intercept gap/SE {np.round(((rep - orc) / se)[:, 0], 3)}; in-sample total fitted/observed - 1: {np.round(np.array(tot) - 1, 5)}")
