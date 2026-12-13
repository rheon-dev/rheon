"""M10-1: on a collinear design at ridge = 0 the QP's answer is the minimizer nearest its start, so ewridge (warm-started
from its last fit) and gram.solve (started at the projection of zero) read different coefficients off the same moments.
Replica of solve_bounded's centred branch (standardize=False): A the centred co-moments, rhs the centred cross-moments."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from qp_port import solve_ridge_qp

rng = np.random.default_rng(31337)
n = 60
x0, x1 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
X = np.column_stack([x0, x1, x0, np.full(n, 5.0)])           # x2 == x0, x3 constant
y = 1.0 + 0.7 * x0 + 0.3 * x1 + 0.02 * rng.uniform(-1, 1, n)
lo, hi, total = np.zeros(4), np.full(4, np.inf), 1.0

def moments(t):
    Xc = X[:t] - X[:t].mean(0); yc = y[:t] - y[:t].mean()
    return Xc.T @ Xc / t, Xc.T @ yc / t

warm = None
for t in range(6, n + 1):                                      # a solve on every row from the sixth
    A, c = moments(t)
    warm, status, _ = solve_ridge_qp(A, c, 0.0, lo, hi, total, warm)
A, c = moments(n)
cold, status2, _ = solve_ridge_qp(A, c, 0.0, lo, hi, total, None)
obj = lambda b: 0.5 * b @ A @ b - c @ b
print("ewridge's chain (warm-started):", np.round(warm, 6), status, "objective", obj(warm))
print("gram.solve (cold start):       ", np.round(cold, 6), status2, "objective", obj(cold))
print("largest coefficient difference:", np.abs(warm - cold).max())
# and the same stream solved only every 7th row: another chain, another answer
warm7 = None
for t in range(6, n + 1, 6):
    A_, c_ = moments(t)
    warm7, _, _ = solve_ridge_qp(A_, c_, 0.0, lo, hi, total, warm7)
print("solved every 6th row instead:  ", np.round(warm7, 6), "objective", obj(warm7))
