"""`ar`'s first predictions (ar.rs:369-416, 732): the guard is the Gram's
definiteness at 1e-10, so a target predicts from as many learned rows as it
has coefficients. The docstring's own series, y = 2 + 0.6 y1 - 0.3 y2 + e
(noise sd 1), lags=2 with the intercept: the one-step error of least squares
fitted on the n learned rows before the row (what `ar` reports with no decay),
over 2,000 seeds, against the noise's sd of 1. ewridge's own default gate
withholds while the estimation variance is above the noise's (inflation
sqrt(2)): the share of rows that gate would withhold is in the last column.
"""
import numpy as np

K = 3  # intercept, lag1, lag2
rows = {}
for seed in range(2000):
    rng = np.random.default_rng(seed)
    y = [5.0, 5.0]
    for e in rng.standard_normal(60):
        y.append(2.0 + 0.6 * y[-1] - 0.3 * y[-2] + e)
    y = np.array(y)
    for n in (3, 4, 5, 6, 8, 12, 20, 40):
        t = 2 + n  # learned rows 2..t-1 are in the fit
        Z = np.column_stack([np.ones(n), y[1 : t - 1], y[0 : t - 2]])
        G = Z.T @ Z
        if np.linalg.cond(G) > 1e10:
            continue
        beta = np.linalg.solve(G, Z.T @ y[2:t])
        z = np.array([1.0, y[t - 1], y[t - 2]])
        infl = np.sqrt(1.0 + z @ np.linalg.solve(G, z))
        rows.setdefault(n, []).append((z @ beta - y[t], infl))
print(" learned rows | rmse of pred | median |err| | 99th pct |err| | share with inflation > sqrt(2)")
for n, v in rows.items():
    err = np.array([a for a, _ in v]); infl = np.array([b for _, b in v])
    print(f" {n:12d} | {np.sqrt(np.mean(err**2)):12.2f} | {np.median(np.abs(err)):12.2f} | "
          f"{np.quantile(np.abs(err), 0.99):14.2f} | {np.mean(infl > np.sqrt(2)):.2f}")
