"""M20 evidence: the regressor's default radius = 0.25 is in the feature's own units. A feature on the
scale of a return (+-0.02) lands in two buckets (floor(x / 0.25) is -1 or 0), so the only threshold a
leaf can ever score is the midpoint of the two bucket means, about 0. Run on the repo's longhand
reference (tests/test_hoeffding_tree_regressor.py lines 46-258, the class rheon is held to bit parity with)."""
import math, sys
import numpy as np
src = open(sys.argv[1]).read().splitlines()
ns = {"math": math}; exec("\n".join(src[45:258]), ns); Ref = ns["_RefHTRegressor"]
rng = np.random.default_rng(0); n = 20000
x = rng.uniform(-0.02, 0.02, (n, 2)); y = (x[:, 0] > 0.01).astype(float) + 0.05 * rng.standard_normal(n)
for radius in (0.25, 0.0025):
    t = Ref(2, radius=radius); err = []
    for i in range(n):
        xi = [float(v) for v in x[i]]; p = t.predict(xi)
        if i >= n // 2: err.append(abs(y[i] - p))
        t.learn(xi, float(y[i]), 1.0)
    thr = sorted(round(b[1], 5) for b in t.branches if b[0] == 0)
    print(f"radius {radius}: leaves {len(t.leaves)}, tail MAE {np.mean(err):.3f}, thresholds on x0: {thr[:8]}")
print("the noise floor's MAE is", round(0.05 * math.sqrt(2 / math.pi), 3))
