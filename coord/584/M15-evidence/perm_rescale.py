"""perm_crit_for: a permutation critical value drawn over windows of (a, b) rows, rescaled by
sqrt((1/n1+1/n2)/(1/a+1/b)) to a report over (n1, n2) rows. Size of the report's test, one pair, L1 norm."""
import numpy as np

def corr(x, y):
    dx = x - x.mean(-1, keepdims=True); dy = y - y.mean(-1, keepdims=True)
    return (dx * dy).sum(-1) / np.sqrt((dx * dx).sum(-1) * (dy * dy).sum(-1))

def pair(rng, n, rho):
    a = rng.standard_normal(n); e = rng.standard_normal(n)
    return a, rho * a + np.sqrt(1 - rho**2) * e

def drawn_crit(rng, a, b, rho, B=200, alpha=0.05):
    x, y = pair(rng, a + b, rho)
    stats = []
    for _ in range(B):
        p = rng.permutation(a + b)
        s = abs(corr(x[p[:a]], y[p[:a]]) - corr(x[p[a:]], y[p[a:]]))
        if np.isfinite(s):
            stats.append(s)
    stats = np.sort(stats)
    m = int(np.floor(alpha * (len(stats) + 1) * (1 + 4 * 2**-53)))
    return stats[len(stats) - m]

def size(a, b, n1, n2, rho, reps=3000, seed=0):
    rng = np.random.default_rng(seed)
    flags = 0
    for _ in range(reps):
        c = drawn_crit(rng, a, b, rho) * np.sqrt((1 / n1 + 1 / n2) / (1 / a + 1 / b))
        x, y = pair(rng, n1 + n2, rho)
        flags += abs(corr(x[:n1], y[:n1]) - corr(x[n1:], y[n1:])) > c
    return flags / reps

if __name__ == "__main__":
    for rho in (0.0, 0.6, 0.9):
        for (a, b, n1, n2) in ((100, 100, 100, 100), (100, 100, 50, 50), (100, 100, 200, 200), (20, 20, 200, 200), (5, 8, 200, 200), (200, 200, 5, 8), (200, 200, 20, 20)):
            print(f"rho={rho}: drawn over ({a},{b}), report over ({n1},{n2}): share flagged={size(a, b, n1, n2, rho, seed=a + n1):.3f}")
