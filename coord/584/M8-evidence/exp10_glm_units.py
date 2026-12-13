"""glm's default ridge, R = 1 on the sum scale, against a feature's units: Poisson, log mean 0.5 + 0.3 z,
the feature handed as x = sd * z. The fitted slope times sd is 0.3 where the fit is free of the units."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from glm_replica import Glm, batch_fit
for sd in (1.0, 0.1, 1e-2, 1e-3):
    for N in (2000, 20000, 200000):
        rng = np.random.default_rng(11)
        z = rng.standard_normal(N)
        y = rng.poisson(np.exp(0.5 + 0.3 * z)).astype(float)
        X = np.column_stack([np.ones(N), sd * z])
        if N <= 20000:
            m = Glm("poisson", 2)
            for i in range(N):
                m.step(X[i], y[i])
            one = f"{m.b[1]*sd:7.4f}"
        else:
            one = "   -   "
        pen, _, _ = batch_fit("poisson", X, y, np.ones(N), 1.0)
        print(f"  sd {sd:6} rows {N:6d}: the recursion {one}   the penalized batch fit it tracks {pen[1]*sd:7.4f}   (truth 0.3)")
