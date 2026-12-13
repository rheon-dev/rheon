"""M14: Chatterjee's xi with ties in x broken by arrival order (the Rust rule,
ranks.rs:417 stable sort) against the average over uniformly random tie breaks
(Chatterjee 2021's rule, in expectation), on x independent of y."""
import numpy as np
from scipy import stats

def xi_arrival(x, y):
    n = len(x)
    ox = np.argsort(x, kind="stable")
    r = stats.rankdata(y, method="max")
    l = stats.rankdata(-y, method="max")
    num = np.abs(np.diff(r[ox])).sum()
    den = 2 * np.sum(l * (n - l))
    return 1 - n * num / den if den > 0 else np.nan

def xi_expected(x, y):
    """Exact mean of xi over uniformly random tie breaks in x (closed form)."""
    n = len(x)
    r = stats.rankdata(y, method="max")
    l = stats.rankdata(-y, method="max")
    den = 2 * np.sum(l * (n - l))
    if den <= 0:
        return np.nan
    ox = np.argsort(x, kind="stable")
    xs, rs = x[ox], r[ox]
    bounds = np.flatnonzero(np.diff(xs) != 0) + 1
    groups = np.split(rs, bounds)
    num = 0.0
    for g in groups:
        m = len(g)
        if m > 1:
            s = np.sort(g)
            # sum_{a<b} |r_a - r_b| = sum_i s_i * (2i - m + 1)
            num += 2.0 / m * np.sum(s * (2 * np.arange(m) - m + 1))
    for g, h in zip(groups[:-1], groups[1:]):
        num += np.abs(g[:, None] - h[None, :]).mean()
    return 1 - n * num / den

def xi_random(x, y, rng, reps=400):
    out = []
    for _ in range(reps):
        d = rng.uniform(0, 1e-9, size=len(x))
        out.append(xi_arrival(x + d, y))
    return float(np.mean(out))

rng = np.random.default_rng(584)
n = 500
print("check closed form against Monte Carlo (iid y, 5-level x):")
x = rng.integers(5, size=n).astype(float); y = rng.standard_normal(n)
print("  expected", xi_expected(x, y), "monte carlo", xi_random(x, y, rng))

print("x independent of y; y a random walk (serially dependent), window n=500")
for levels in (1, 2, 5, 20, 100):
    a, e = [], []
    for rep in range(200):
        x = rng.integers(levels, size=n).astype(float)
        y = np.cumsum(rng.standard_normal(n))
        a.append(xi_arrival(x, y)); e.append(xi_expected(x, y))
    print(f"  x levels={levels:4d}: arrival-order xi mean={np.mean(a):+.3f} (min {np.min(a):+.3f})"
          f"   random-tie-average xi mean={np.mean(e):+.3f}")
print("x independent of y; y AR(1) phi=0.9")
for levels in (1, 2, 5, 20):
    a, e = [], []
    for rep in range(200):
        x = rng.integers(levels, size=n).astype(float)
        eps = rng.standard_normal(n); y = np.empty(n); y[0] = eps[0]
        for i in range(1, n): y[i] = 0.9 * y[i-1] + eps[i]
        a.append(xi_arrival(x, y)); e.append(xi_expected(x, y))
    print(f"  x levels={levels:4d}: arrival-order xi mean={np.mean(a):+.3f}   random-tie-average xi mean={np.mean(e):+.3f}")
print("null sd of xi at n=500 is about sqrt(2/5/n) =", (0.4 / n) ** 0.5)
# constant x and a trend in y
x = np.zeros(n); y = np.arange(n, dtype=float)
print("constant x, y a trend: arrival-order xi =", xi_arrival(x, y), " expected over ties =", xi_expected(x, y))
