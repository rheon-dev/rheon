"""M9: the default evidence_prior = 1e-6 is BayesianRidge's Gamma rate, a number in the
target's squared units. sklearn's own fit, the same rows at several target scales: the noise
sd its alpha reports over the true one. (ewridge's evidence=True is held to these numbers at 1e-9.)"""
import numpy as np
from sklearn.linear_model import BayesianRidge
rng = np.random.default_rng(7)
k = 4
for n in (50, 200, 2000):
    X = rng.standard_normal((n, k)); beta = rng.standard_normal(k)
    eps = rng.standard_normal(n)
    row = []
    for scale in (1.0, 1e-2, 1e-3, 1e-4, 1e-5):
        y = scale * (0.3 + X @ beta + 0.5 * eps)        # true noise sd = 0.5 * scale
        d = BayesianRidge(tol=1e-12, max_iter=5000).fit(X, y)
        z = BayesianRidge(alpha_1=0, alpha_2=0, lambda_1=0, lambda_2=0, tol=1e-12, max_iter=5000).fit(X, y)
        row.append(f"{scale:.0e}: {np.sqrt(1/d.alpha_)/(0.5*scale):6.2f} ({np.sqrt(1/z.alpha_)/(0.5*scale):.2f})")
    print(f"n={n:5d}  noise sd reported / true, default 1e-6 (prior 0):  " + "   ".join(row))
