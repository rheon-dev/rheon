"""OAS: Chen, Wiesel, Eldar and Hero (2010) Eq. 23 against scikit-learn's form (the 2/p terms dropped)."""
import numpy as np
from sklearn.covariance import oas as sk_oas, OAS
import sklearn
def paper(S, n):
    p = S.shape[0]; tr = np.trace(S); tr2 = np.sum(S * S)
    den = (n + 1 - 2 / p) * (tr2 - tr * tr / p)
    return 1.0 if den <= 0 else min(((1 - 2 / p) * tr2 + tr * tr) / den, 1.0)
def skform(S, n):
    p = S.shape[0]; tr = np.trace(S); tr2 = np.sum(S * S)
    den = (n + 1) * (tr2 - tr * tr / p)
    return 1.0 if den <= 0 else min((tr2 + tr * tr) / den, 1.0)
print("scikit-learn", sklearn.__version__)
rng = np.random.default_rng(0)
for p, n in ((2, 20), (2, 100), (3, 30), (5, 30), (20, 30), (20, 400)):
    # truth: an AR(1)-like covariance with unequal variances
    A = np.array([[0.7 ** abs(i - j) * (1 + 0.5 * i) * (1 + 0.5 * j) for j in range(p)] for i in range(p)])
    L = np.linalg.cholesky(A)
    sp, ss, lp, ls, le = [], [], [], [], []
    for _ in range(4000):
        X = rng.normal(size=(n, p)) @ L.T
        S = X.T @ X / n                      # the paper's setting: mean known to be 0
        a, b = paper(S, n), skform(S, n)
        if _ == 0:
            assert abs(sk_oas(X, assume_centered=True)[1] - b) < 1e-12
        mu = np.trace(S) / p
        sp.append(a); ss.append(b)
        lp.append(np.sum(((1 - a) * S + a * mu * np.eye(p) - A) ** 2))
        ls.append(np.sum(((1 - b) * S + b * mu * np.eye(p) - A) ** 2))
        le.append(np.sum((S - A) ** 2))
    print(f"p={p:2d} n={n:3d}: mean intensity paper {np.mean(sp):.3f} sklearn-form {np.mean(ss):.3f};"
          f" Frobenius risk / sample covariance's: paper {np.mean(lp)/np.mean(le):.3f} sklearn-form {np.mean(ls)/np.mean(le):.3f}")
