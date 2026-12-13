# TREE-04 alternative for numeric features: the class-means test (one-way ANOVA on the feature across classes),
# from the same per-class (n, mean, var) the Gaussian observers hold. Null level under heavy tails, and rows to find a real split.
import numpy as np
from scipy import stats
def Fstat(x, y):
    n = x.shape[1]
    n1 = y.sum(1); n0 = n - n1
    m1 = (x * y).sum(1) / n1; m0 = (x * ~y).sum(1) / n0
    v1 = (((x - m1[:, None]) ** 2) * y).sum(1); v0 = (((x - m0[:, None]) ** 2) * ~y).sum(1)
    sp2 = (v1 + v0) / (n - 2)
    return (m1 - m0) ** 2 / sp2 * n0 * n1 / n
rng = np.random.default_rng(13)
print("null: P(F > chi2_1 cut) at alpha = 1e-2, 1e-3, 1e-4, 1e-5 (nominal = alpha)")
for feat in ("n", "t5", "t3", "t2.5", "lognormal", "t3+outlier1000sd"):
    for n, R in ((400, 2000000), (3200, 400000)):
        F = []
        for _ in range(R // 4000):
            if feat == "n": x = rng.standard_normal((4000, n))
            elif feat == "lognormal": x = np.exp(rng.standard_normal((4000, n)))
            elif feat.startswith("t3+"):
                x = rng.standard_t(3.0, (4000, n)); x[:, 0] = 1000.0
            else: x = rng.standard_t(float(feat[1:]), (4000, n))
            y = rng.random((4000, n)) < 0.5
            F.append(Fstat(x, y))
        F = np.concatenate(F)
        print(f"  {feat:18s} n={n:5d}: " + " ".join(f"{(F > stats.chi2.isf(a, 1)).mean():.1e}" for a in (1e-2, 1e-3, 1e-4, 1e-5)), flush=True)
# power: a mean shift d between classes on a N(0,1) feature; true information gain of the best cut (bits), and rows to pass at delta=1e-7
def true_ig(d):
    cuts = np.linspace(-2, 2 + d, 801)
    pL0 = stats.norm.cdf(cuts); pL1 = stats.norm.cdf(cuts - d)
    def h(p): p = np.clip(p, 1e-300, 1); return -p * np.log2(p) - (1 - p) * np.log2(np.clip(1 - p, 1e-300, 1))
    nL = 0.5 * (pL0 + pL1); ig = 1.0 - nL * h(0.5 * pL0 / nL) - (1 - nL) * h(0.5 * (1 - pL0) / (1 - nL))
    return ig.max()
print("power: mean shift d (class sd 1), true best-cut gain in bits, rows for F's expectation to reach the chi2_1 cut at 1e-7/10, rows for Hoeffding eps (R=1, delta=1e-7), rows for a count G-test at 1e-7/10")
cF = stats.chi2.isf(1e-8, 1)
for d in (0.1, 0.17, 0.24, 0.37, 0.53):
    ig = true_ig(d)
    nF = cF * 4 / d ** 2                       # F ~ n d^2 / 4 at balanced classes
    nH = np.log(1e7) / (2 * ig ** 2)
    nG = cF / (2 * np.log(2) * ig)
    print(f"  d={d:.2f}: gain {ig:.4f} bits; F {nF:8.0f}; Hoeffding {nH:9.0f}; count G {nG:8.0f}")
