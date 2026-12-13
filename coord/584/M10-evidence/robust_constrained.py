"""emit_robust_se beside constraints=(R, r): the sandwich B^-1 M B^-1 the code forms against the constrained fit's
true covariance P B^-1 M B^-1 P', P = I - B^-1 R'(R B^-1 R')^-1 R, and the spread over 4000 redraws of the noise."""
import numpy as np
rng = np.random.default_rng(3); n, k = 400, 3
X = np.column_stack([np.ones(n), rng.normal(size=(n, k))]); R = np.array([[0.0, 1, 1, 1]]); r = np.array([1.0])
beta = np.array([0.5, 0.2, 0.3, 0.5]); sig = 0.4 + 0.8 * np.abs(X[:, 1])
B = X.T @ X; Bi = np.linalg.inv(B); P = np.eye(4) - Bi @ R.T @ np.linalg.inv(R @ Bi @ R.T) @ R
fit = lambda y: (lambda bu: bu - Bi @ R.T @ np.linalg.inv(R @ Bi @ R.T) @ (R @ bu - r))(Bi @ X.T @ y)
draws = np.array([fit(X @ beta + sig * rng.normal(size=n)) for _ in range(4000)])
y = X @ beta + sig * rng.normal(size=n); e = y - X @ fit(y)
M = (X * (e ** 2)[:, None]).T @ X
V = Bi @ M @ Bi
print("true sd of the constrained coefficients:", np.round(draws.std(0), 4))
print("unprojected sandwich (what is emitted):  ", np.round(np.sqrt(np.diag(V)), 4))
print("projected sandwich P V P':               ", np.round(np.sqrt(np.diag(P @ V @ P.T)), 4))
vu, vp = [], []
for _ in range(2000):
    y = X @ beta + sig * rng.normal(size=n); e = y - X @ fit(y)
    V = Bi @ ((X * (e ** 2)[:, None]).T @ X) @ Bi
    vu.append(np.diag(V)); vp.append(np.diag(P @ V @ P.T))
print("over 2000 draws, sqrt(mean variance): unprojected", np.round(np.sqrt(np.mean(vu, 0)), 4), "projected", np.round(np.sqrt(np.mean(vp, 0)), 4))
