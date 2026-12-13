"""expectile's default ridge, 1e-6 on the mean-form Gram in the features' squared units, against the feature's scale;
and the log-link guard's step on either side of its threshold."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from exp3_expectile import Exp, exact
print("(a) y = 1 + 2 z + noise, the feature x = sd * z: the fitted slope times sd, 2 where the fit is free of the feature's units")
for tau in (0.5, 0.9):
    for sd in (1.0, 1e-2, 1e-3, 1e-4):
        rng = np.random.default_rng(3)
        N = 4000
        z = rng.standard_normal(N)
        y = 1 + 2 * z + rng.standard_normal(N)
        X = np.column_stack([np.ones(N), sd * z])
        m = Exp(2, tau, adaptive=False)          # one pass, ridge 1e-6
        for i in range(N):
            m.step(X[i], y[i])
        ex = exact(X, y, np.ones(N), tau, 1e-6)  # the penalized minimiser the refit and a window compute
        free = exact(X, y, np.ones(N), tau, 0.0)
        print(f"  tau {tau} sd {sd:7}: one pass {m.b[1]*sd:7.4f}   exact at ridge 1e-6 {ex[1]*sd:7.4f}   at ridge 0 {free[1]*sd:7.4f}")
