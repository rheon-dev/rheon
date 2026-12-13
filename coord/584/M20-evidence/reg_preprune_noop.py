"""M20 evidence: hoeffding_tree_regressor's merit_preprune is a no-op, and the tree
grows on pure noise. Uses the repo's own longhand reference (_RefHTRegressor, the
class tests/test_hoeffding_tree_regressor.py holds rheon to bit parity against),
exec'd from the reviewed commit's file text (lines 46-258), nothing imported from the repo."""
import math, sys
import numpy as np
src = open(sys.argv[1]).read().splitlines()
ns = {"math": math}
exec("\n".join(src[45:258]), ns)
Ref = ns["_RefHTRegressor"]

def run(k, n, preprune, seed, scale=1.0, **kw):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, k)) * scale
    y = rng.standard_normal(n)
    t = Ref(k, merit_preprune=preprune, **kw)
    preds = []
    first_split = None
    for i in range(n):
        xi = [float(v) for v in x[i]]
        preds.append(t.predict(xi))
        t.learn(xi, float(y[i]), 1.0)
        if first_split is None and len(t.leaves) > 1:
            first_split = i + 1
    p = np.array([np.nan if v is None else v for v in preds])
    # out-of-sample MSE of the tree vs the running mean (the no-split model)
    run_mean = np.concatenate([[np.nan], np.cumsum(y)[:-1] / np.arange(1, n)])
    tail = slice(n // 2, n)
    return len(t.leaves), first_split, p, float(np.mean((y[tail] - p[tail]) ** 2)), float(np.mean((y[tail] - run_mean[tail]) ** 2))

for k in (1, 2, 5):
    for seed in (0, 1, 2):
        a = run(k, 20000, True, seed)
        b = run(k, 20000, False, seed)
        same = np.array_equal(a[2], b[2], equal_nan=True)
        print(f"k={k} seed={seed}: leaves preprune=True {a[0]} / False {b[0]}; first split at row {a[1]} / {b[1]}; "
              f"identical preds: {same}; tail MSE tree {a[3]:.4f} vs running mean {a[4]:.4f}")
# features on a small scale (returns): radius 0.25 leaves at most 2 slots
a = run(2, 20000, True, 0, scale=0.02)
print("scale 0.02: leaves", a[0], "first split", a[1])
