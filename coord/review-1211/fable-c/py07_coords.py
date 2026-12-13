"""PY-07: on a collinear system the pseudo-inverse in equilibrated coordinates is not the
ridge path's limit (nor numpy's lstsq); the identified coefficients agree in every solution."""
import numpy as np
rng = np.random.default_rng(3)
n = 500
x0 = rng.standard_normal(n); x1 = rng.standard_normal(n); x3 = rng.standard_normal(n)
for name, x2 in (("x2 = 100 x0 + 3", 100 * x0 + 3), ("x2 = x0 + x1", x0 + x1)):
    X = np.column_stack([x0, x1, x2, x3])
    y = 1.0 * x0 + 0.5 * x1 + 0.25 * x3 + 0.1 * rng.standard_normal(n)
    Xc = X - X.mean(0); yc = y - y.mean()
    A = Xc.T @ Xc / n; b = Xc.T @ yc / n
    k = 4
    ridge = np.linalg.solve(A + 1e-10 * np.eye(k), b)
    lst = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    e = np.sqrt(np.diag(A)); H = A / np.outer(e, e)
    d, v = np.linalg.eigh(H)
    keep = d > d.max() * k * np.finfo(float).eps
    eq = (v[:, keep] @ ((v[:, keep].T @ (b / e)) / d[keep])) / e
    N = v[:, ~keep] / e[:, None]
    ident = np.abs(N).max(1) < 1e-9 * np.abs(N).max()
    print(name); print("  ridge 1e-10        ", np.round(ridge, 5)); print("  numpy lstsq        ", np.round(lst, 5))
    print("  equilibrated pinv  ", np.round(eq, 5)); print("  identified         ", ident, np.round(eq[ident], 5))
    print("  intercept identified", abs(X.mean(0) @ N[:, 0]) < 1e-9 * np.abs(N).max())
