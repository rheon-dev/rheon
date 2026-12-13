"""bocpd/hazard.rs nb_branches ported line for line, against scipy's nbinom:
L - k ~ nbinom(k, p) (failures before the k-th success), H(r) = P(L = r+1) / P(L >= r+1)."""
import math
from scipy.stats import nbinom

def nb_h(k, p, r):
    t = r + 1
    if t < k: return 0.0
    if p >= 1.0: return 1.0
    if k == 1: return p
    qp = (1 - p) / p
    c, s = 1.0, 0.0
    for m in range(1, k):
        c *= ((k - m) / (t - k + m)) * qp
        s += c
    return p / (1 + s)

worst = 0.0
n = 0
for k in (1, 2, 3, 5, 20, 60):
    for p in (0.9, 0.5, 0.1, 0.01, 0.004):
        for r in (0, 1, k - 2, k - 1, k, k + 1, 10, 100, 1000, 9999):
            if r < 0: continue
            got = nb_h(k, p, r)
            f = r + 1 - k
            want = 0.0 if f < 0 else nbinom.pmf(f, k, p) / nbinom.sf(f - 1, k, p)
            if f < 0:
                assert got == 0.0
            elif math.isfinite(want) and nbinom.sf(f - 1, k, p) > 1e-250:
                worst = max(worst, abs(got - want) / want)
                n += 1
print("worst relative gap to scipy over", n, "cells:", worst)
print("mean segment length k/p, e.g. k=3 p=0.012:", 3 / 0.012, "; scipy mean of L:", nbinom.mean(3, 0.012) + 3)
