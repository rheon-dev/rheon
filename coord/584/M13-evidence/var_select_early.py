"""vector_ar's `select` on the early rows (fit.rs criterion(), choose()): an order whose residual
co-moments are not positive definite is given -inf, "an exact fit, which is then the best". With k series
and n learned rows, order q's residual matrix (n x k) has rank at most df = n - (kq + 1), so det SSE = 0
whenever df < k: every such order "fits exactly" on any data at all. White noise, k = 3, p = 4: the true
order is 0."""
import numpy as np
rng = np.random.default_rng(2)
k, p = 3, 4
y = rng.standard_normal((400, k))
def chosen(n_learned, ic="aic"):
    rows = np.arange(p, p + n_learned)
    best = None
    for q in range(p + 1):
        Z = np.column_stack([np.ones(len(rows))] + [y[rows - l] for l in range(1, q + 1)])
        m = Z.shape[1]
        if np.linalg.matrix_rank(Z - Z.mean(0) if q else Z) < (m - 1 if q else 1):   # the order's moments identified
            break
        if q and np.linalg.matrix_rank(Z) < m: break
        B, *_ = np.linalg.lstsq(Z, y[rows], rcond=None)
        E = y[rows] - Z @ B
        sse = E.T @ E / len(rows)
        try:
            L = np.linalg.cholesky(sse); ld = 2 * np.log(np.diag(L)).sum()
            if not np.isfinite(ld) or np.linalg.eigvalsh(sse).min() < 1e-13 * np.trace(sse): ld = -np.inf
        except np.linalg.LinAlgError:
            ld = -np.inf
        free = q * k * k + k
        v = ld + (2 * free / len(rows) if ic == "aic" else np.log(len(rows)) * free / len(rows))
        if best is None or v < best[0]: best = (v, q, len(rows) - m)
    return best
print("learned rows -> order chosen (its criterion, its residual df), AIC | BIC")
for n in [3, 5, 6, 8, 10, 12, 14, 15, 16, 17, 20, 30, 60, 200]:
    a, b = chosen(n, "aic"), chosen(n, "bic")
    print(f"  n={n:3d}: aic order {a[1]} (value {a[0]:8.2f}, df {a[2]:3d})   bic order {b[1]} (value {b[0]:8.2f}, df {b[2]:3d})")
