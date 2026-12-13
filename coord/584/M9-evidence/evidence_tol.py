"""M9: evidence.rs's stop is sum|coef - coef_old| < 1e-12, an absolute number in the target's
units over the feature's. A port of mackay_fixed_point's loop (3d174eac1) counting its iterations."""
import numpy as np

def iterations(X, y, tol=1e-12, cap=500, prior=1e-6):
    n, k = X.shape
    Xc, yc = X - X.mean(0), y - y.mean()
    e, V = np.linalg.eigh(Xc.T @ Xc)
    vtx = V.T @ (Xc.T @ yc); yy = yc @ yc
    alpha, lam = 1.0 / (yc.var() + np.finfo(float).eps), 1.0
    old = None
    for it in range(cap):
        c = vtx / (e + lam / alpha); coef = V @ c
        sse = max(yy - np.sum(c * (2 * vtx - e * c)), 0.0)
        gamma = np.sum(alpha * e / (lam + alpha * e))
        lam = (gamma + 2 * prior) / (c @ c + 2 * prior)
        alpha = (n - gamma + 2 * prior) / (sse + 2 * prior)
        if it != 0 and np.sum(np.abs(coef - old)) < tol:
            return it + 1, coef
        old = coef
    return cap, coef

rng = np.random.default_rng(5)
n, k = 200, 6
X = rng.standard_normal((n, k)); beta = rng.standard_normal(k)
y = 1.0 + X @ beta + 0.5 * rng.standard_normal(n)
for scale in (1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9):
    it, coef = iterations(X, scale * y)
    print(f"target in units of {scale:7.0e}: {it:3d} iterations{'  (the cap: never under the tolerance)' if it == 500 else ''}")
