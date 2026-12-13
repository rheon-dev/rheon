"""P7: which effective size governs the exponentially weighted t statistic of diebold_mariano /
clark_west with half_life (lags=0)?  stat = m * W1 / sqrt(S), m the mean at weights w = lam^age,
W1 = sum w, S = sum w^2 (d - m)^2 (eval.py:4819-4838, the docstring's lag-0 sum).
Kish's size of the mean is n1 = (sum w)^2 / sum w^2 -> (1+lam)/(1-lam). The variance estimate S is a
sum at weights w^2, whose own size is n2 = (sum w^2)^2 / sum w^4 -> (1+lam^2)/(1-lam^2), about n1/2.
The code gates min_samples, the '4 per lag' rule and Harvey's factor on n1."""
import numpy as np
from scipy import stats

rng = np.random.default_rng(11)
reps, n = 200_000, 400
print("half_life   n1 (Kish)   n2 (of S)   P(|stat|>1.96): simulated | t(n1-1) | t(n2-1) | normal 0.050")
for h in (5.0, 10.5, 20.0, 50.0):
    lam = 0.5 ** (1 / h)
    w = lam ** np.arange(n - 1, -1, -1.0)
    w1, w2, w4 = w.sum(), (w**2).sum(), (w**4).sum()
    n1, n2 = w1 * w1 / w2, w2 * w2 / w4
    hits = 0
    for _ in range(reps // 20_000):
        d = rng.standard_normal((20_000, n))
        m = d @ w / w1
        s = ((d - m[:, None]) ** 2) @ (w**2)
        stat = m * w1 / np.sqrt(s)
        hits += int((np.abs(stat) > 1.96).sum())
    sim = hits / reps
    print(f"{h:9}   {n1:9.2f}   {n2:9.2f}   {sim:.4f} | {2*stats.t.sf(1.96, n1-1):.4f} | {2*stats.t.sf(1.96, n2-1):.4f}")
