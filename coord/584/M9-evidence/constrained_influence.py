"""M9-1: under linear equality constraints R b = r, a row's leverage and its
leave-one-out coefficient change are the projected ones; the unprojected
x' A^-1 x (what `row_gram_leverage_into` forms under need_vec) is another number."""
import numpy as np
from scipy.optimize import minimize, LinearConstraint

rng = np.random.default_rng(3)
n, k = 60, 3
X = rng.standard_normal((n, k))
y = X @ np.array([0.5, 0.3, 0.2]) + 0.3 * rng.standard_normal(n)
R = np.array([[1.0, 1.0, 1.0]]); r = np.array([1.0])
ridge = 0.0

def fit(Xm, ym):
    A = Xm.T @ Xm + ridge * np.eye(k)
    b = np.linalg.solve(A, Xm.T @ ym)
    Ai = np.linalg.inv(A)
    lam = np.linalg.solve(R @ Ai @ R.T, R @ b - r)
    return b - Ai @ R.T @ lam, Ai

bc, Ai = fit(X, y)
M = Ai - Ai @ R.T @ np.linalg.solve(R @ Ai @ R.T, R @ Ai)   # projected inverse
i = 7
x = X[i]
h_proj = x @ M @ x
h_plain = x @ Ai @ x
keep = np.arange(n) != i
b_loo, _ = fit(X[keep], y[keep])
e = y[i] - x @ bc
print("constraint holds:", R @ bc, R @ b_loo)
print("h projected %.6f  h unprojected %.6f  ratio %.3f" % (h_proj, h_plain, h_plain / h_proj))
print("LOO change, refit      :", bc - b_loo)
print("LOO change, projected  :", M @ x * e / (1 - h_proj))
print("LOO change, unprojected:", Ai @ x * e / (1 - h_plain))
# over all rows: how far the unprojected leverage is from the projected
hp = np.einsum("ij,jk,ik->i", X, M, X); hu = np.einsum("ij,jk,ik->i", X, Ai, X)
print("median ratio unprojected/projected leverage: %.3f, max %.2f" % (np.median(hu / hp), np.max(hu / hp)))
print("sum projected %.3f (k - q = %d), sum unprojected %.3f (k = %d)" % (hp.sum(), k - 1, hu.sum(), k))
