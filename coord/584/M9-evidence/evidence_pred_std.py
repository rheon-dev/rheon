"""M9: BayesianRidge's pred_std leaves out the intercept's own variance 1/(alpha n) and
counts no degree of freedom for the intercept in alpha. Coverage of a 90% normal interval
at the next row, over many streams, at small n. (ewridge's evidence=True is held to these numbers.)"""
import numpy as np
from sklearn.linear_model import BayesianRidge
from scipy.stats import norm

z90 = norm.ppf(0.95)
rng = np.random.default_rng(0)
k = 4
for n in (8, 12, 20, 50, 200):
    hit_sk = hit_fix = 0; ratio = []
    trials = 3000
    for _ in range(trials):
        X = rng.standard_normal((n + 1, k)); beta = rng.standard_normal(k)
        y = 2.0 + X @ beta + rng.standard_normal(n + 1)
        br = BayesianRidge(tol=1e-10, max_iter=2000).fit(X[:n], y[:n])
        p, s = br.predict(X[n:], return_std=True)
        gamma = np.sum(br.alpha_ * np.linalg.eigvalsh((X[:n] - X[:n].mean(0)).T @ (X[:n] - X[:n].mean(0))) /
                       (br.lambda_ + br.alpha_ * np.linalg.eigvalsh((X[:n] - X[:n].mean(0)).T @ (X[:n] - X[:n].mean(0)))))
        # the same posterior with the intercept counted: noise variance over n-1-gamma, plus 1/(alpha n)
        var_noise = (1.0 / br.alpha_) * (n - gamma) / max(n - 1 - gamma, 1e-9)
        s_fix = np.sqrt(var_noise * (1 + 1.0 / n) + (s[0] ** 2 - 1.0 / br.alpha_) * var_noise * br.alpha_)
        e = abs(y[n] - p[0])
        hit_sk += e <= z90 * s[0]; hit_fix += e <= z90 * s_fix
        ratio.append(s_fix / s[0])
    print(f"n={n:4d}: coverage of the 90% interval, sklearn's pred_std {hit_sk/trials:.3f}; with the intercept counted {hit_fix/trials:.3f}; median std ratio {np.median(ratio):.3f}")
