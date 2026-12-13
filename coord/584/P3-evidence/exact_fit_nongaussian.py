"""P3: the specification and tail tests on the residuals of an exactly fitted
logistic or Poisson mean (y - mu at the true mu), the residuals ftrl, sgd(loss="logistic"),
sgd(loss="poisson") and a non-Gaussian kalman write. A test that holds its level
rejects on about 5% of streams."""
import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.stattools import jarque_bera

rng = np.random.default_rng(5843)
n, sims = 3000, 300
for name in ("logistic", "poisson"):
    bp = wh = jb = 0
    for _ in range(sims):
        x = rng.standard_normal(n)
        if name == "logistic":
            mu = 1 / (1 + np.exp(-(0.3 + 1.5 * x)))
            y = (rng.random(n) < mu).astype(float)
        else:
            mu = np.exp(0.5 + 0.5 * x)
            y = rng.poisson(mu).astype(float)
        e = y - mu
        X = np.column_stack([np.ones(n), x])
        bp += het_breuschpagan(e, X)[1] < 0.05
        wh += het_white(e, X)[1] < 0.05
        jb += jarque_bera(e)[1] < 0.05
    print(f"{name:9s} exact mean, n={n}: breusch_pagan {bp/sims:5.1%}  white {wh/sims:5.1%}  jarque_bera {jb/sims:5.1%}")
