"""X2 evidence: ewridge's default gate sqrt(1 + edf/n_kish) <= sqrt(2) against the out-of-sample error it
stands for, on unit weights with no decay (n_kish = n). The fit is the mean-form ridge the docstring states:
slopes = (S + r I)^-1 s_xy on the centred moments, ridge r = 1e-6 (the default), intercept unpenalized.
edf = 1 + tr((S + r I)^-1 S), the guide's statistic (docs/WARMUP-AND-CONVERGENCE.md 2.1).
Run: uv run --no-sync python -I .claude/coord/584/X2-evidence/noise_gate.py"""
import numpy as np

rng = np.random.default_rng(552)
R = 1e-6
SIG = 1.0


def one(k, n):
    X = rng.standard_normal((n, k))
    beta = rng.standard_normal(k)
    y = 0.3 + X @ beta + SIG * rng.standard_normal(n)
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    S = Xc.T @ Xc / n
    A = S + R * np.eye(k)
    b = np.linalg.solve(A, Xc.T @ yc / n)
    edf = 1.0 + np.trace(np.linalg.solve(A, S))
    xn = rng.standard_normal((200, k))
    err = (0.3 + xn @ beta) - (ym + (xn - xm) @ b)  # estimation error of the prediction
    return edf, np.mean(err**2) / SIG**2  # h: estimation variance over the noise


print("k   n    n/k_total  gate sqrt(1+edf/n)  opens(<=sqrt2)  observed h = est.var/noise: median, mean   exact k/(n-k-2)+1/n")
for k in (5, 20):
    kt = k + 1
    for n in (kt, kt + 1, kt + 2, int(1.5 * kt), 2 * kt, 2 * kt + 2, int(2.3 * kt), 3 * kt, 5 * kt, 12 * kt):
        res = np.array([one(k, n) for _ in range(4000)])
        edf, h = res[:, 0], res[:, 1]
        gate = np.sqrt(1 + edf.mean() / n)
        exact = k / (n - k - 2) + 1 / n if n > k + 2 else float("inf")
        print(f"{k:<3d} {n:<4d} {n / kt:6.2f}     {gate:6.3f}             {str(gate <= np.sqrt(2)):5s}          "
              f"{np.median(h):10.3g}  {h.mean():10.3g}        {exact:8.3f}")
print("gate statistic implies h = edf/n; the row at which the *observed* h falls to 1 (estimation variance = noise):")
for k in (5, 20, 50):
    # exact for Gaussian features, unit weights: h(n) = k/(n-k-2) + 1/n ; solve h = 1
    n = k + 3
    while k / (n - k - 2) + 1 / n > 1:
        n += 1
    print(f"  k = {k}: first n with exact h <= 1 is {n} = {n / (k + 1):.2f} rows an unknown; the gate opens at n = {k + 1}")
