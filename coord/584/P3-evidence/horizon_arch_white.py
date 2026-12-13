"""P3: ARCH LM, White and Spiegelhalter under a look-ahead target (a horizon of h rows).

The fit is exact (it predicts the conditional mean, 0, or the true probability), so a
test that holds its level rejects on about 5% of streams. statsmodels' het_arch and
het_white are the run-once forms rheon's arch_lm and white are held to.
"""
import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import het_arch, het_white, het_breuschpagan

rng = np.random.default_rng(584)
n, sims = 3000, 300

def ar1(phi, n):
    x = np.empty(n); x[0] = rng.standard_normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + np.sqrt(1 - phi * phi) * rng.standard_normal()
    return x

for h in (1, 5, 10, 20):
    arch = white = bp = spieg = 0
    for _ in range(sims):
        eps = rng.standard_normal(n + h)
        c = np.cumsum(eps)
        e = c[h:] - c[:-h]            # y_t = sum of the next h shocks; the exact fit predicts 0
        arch += het_arch(e, nlags=10)[1] < 0.05
        x = ar1(0.95, n)
        X = np.column_stack([np.ones(n), x])
        white += het_white(e, X)[1] < 0.05
        bp += het_breuschpagan(e, X)[1] < 0.05
        # a binary look-ahead label: 1 where the next h shocks sum above 0, p = 1/2 +- a feature
        z = ar1(0.9, n)
        p = stats.norm.cdf(0.5 * z)
        lat = (c[h:] - c[:-h]) / np.sqrt(h)
        y = (lat < stats.norm.ppf(p)).astype(float)   # P(y=1) = p exactly, overlapping across rows
        a = 1 - 2 * p
        zs = np.sum((y - p) * a) / np.sqrt(np.sum(a * a * p * (1 - p)))
        spieg += abs(zs) > 1.96
    print(f"h={h:3d}  arch_lm {arch/sims:5.1%}  white {white/sims:5.1%}  breusch_pagan(plain) {bp/sims:5.1%}  spiegelhalter {spieg/sims:5.1%}")
