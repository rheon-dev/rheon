"""vector_ar under ridge > 0: fit.rs reads SSE = S_yy - R'R with L L' = S + ridge I, R = L^-1 S_zy.
That is the penalized objective at the ridge fit, SSE_resid + ridge B'B, not the residuals' co-moments,
and (S + ridge I)^-1 sigma^2 / n is not the ridge estimator's sampling variance. select and causality are
refused beside a ridge for this reason; emit_se_coef and ModelBank.vector_ar's reads are not."""
import numpy as np
rng = np.random.default_rng(1)
n, k = 400, 2
y = np.zeros((n, k)); a = np.array([[0.5, 0.2], [0.0, 0.4]])
for t in range(1, n): y[t] = y[t - 1] @ a.T + rng.standard_normal(k)
Z = y[:-1] - y[:-1].mean(0); Y = y[1:] - y[1:].mean(0)
S, Szy, Syy = Z.T @ Z / len(Z), Z.T @ Y / len(Z), Y.T @ Y / len(Z)
for ridge in (0.0, 0.5, 2.0):
    L = np.linalg.cholesky(S + ridge * np.eye(k)); R = np.linalg.solve(L, Szy)
    B = np.linalg.solve(S + ridge * np.eye(k), Szy)
    read = Syy - R.T @ R
    resid = (Y - Z @ B).T @ (Y - Z @ B) / len(Z)
    A = np.linalg.inv(S + ridge * np.eye(k))
    print(f"ridge {ridge}: SSE read / residual co-moment (diag) = {np.round(np.diag(read) / np.diag(resid), 4)}; "
          f"(S+rI)^-1 diag / sandwich (S+rI)^-1 S (S+rI)^-1 diag = {np.round(np.diag(A) / np.diag(A @ S @ A), 3)}")
