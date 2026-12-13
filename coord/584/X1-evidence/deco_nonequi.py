"""X1: an independent check of M14-6's adoption. M14's evidence draws exactly
equicorrelated rows. deco's stated estimand is the AVERAGE pairwise correlation of
series that are not equicorrelated. Here: what do (a) the ratio E[A]/E[V] and
(b) g_n^{-1}(E[u]) read on rows whose correlations differ by pair?
Population values by Monte Carlo on unit-variance columns (no standardiser noise)."""
import numpy as np
from scipy import integrate, stats, optimize

def eu(n, rho):
    lam1 = 1 + (n - 1) * rho
    f = lambda b: lam1 * b / (lam1 * b + (1 - rho) * (1 - b)) * stats.beta.pdf(b, 0.5, (n - 1) / 2)
    return n / (n - 1) * integrate.quad(f, 0, 1, limit=400)[0] - 1 / (n - 1)

def g_inv(n, m):
    return optimize.brentq(lambda r: eu(n, r) - m, -1 / (n - 1) + 1e-9, 1 - 1e-9)

rng = np.random.default_rng(5841)
T = 400_000

def report(name, C, tail=None):
    n = C.shape[0]
    L = np.linalg.cholesky(C)
    z = rng.standard_normal((T, n)) @ L.T
    if tail:
        s = np.sqrt(tail / rng.chisquare(tail, T)); z = z * s[:, None]
        z = z / np.sqrt(tail / (tail - 2))      # unit variance columns (nu > 2)
    s1 = z.sum(1); s2 = (z * z).sum(1)
    A = (s1 * s1 - s2) / (n * (n - 1)); V = s2 / n
    avg = (C.sum() - n) / (n * (n - 1))
    ratio = A.mean() / V.mean()
    inv = g_inv(n, (A / V).mean())
    print(f"{name:46s} n={n:3d} mean corr {avg:.4f} | ratio {ratio:.4f} ({ratio-avg:+.4f}) | g^-1(mean u) {inv:.4f} ({inv-avg:+.4f})")

def one_factor(load):
    load = np.asarray(load); C = np.outer(load, load); np.fill_diagonal(C, 1.0); return C

def blocks(sizes, within, between):
    n = sum(sizes); C = np.full((n, n), between); i = 0
    for s, w in zip(sizes, within):
        C[i:i+s, i:i+s] = w; i += s
    np.fill_diagonal(C, 1.0); return C

report("equicorrelated 0.5 (M14's case)", np.full((10, 10), 0.5) + 0.5 * np.eye(10))
report("one factor, loadings 0.3..0.95", one_factor(np.linspace(0.3, 0.95, 10)))
report("one factor, loadings 0.1..0.9, n=30", one_factor(np.linspace(0.1, 0.9, 30)))
report("two blocks 5+5: within 0.8, between 0.1", blocks([5, 5], [0.8, 0.8], 0.1))
report("three sectors 10 each: within 0.6, between 0.2", blocks([10, 10, 10], [0.6, 0.6, 0.6], 0.2))
report("two blocks 5+5: within 0.8/0.2, between 0.0", blocks([5, 5], [0.8, 0.2], 0.0))
report("half the series independent of the rest (0.7)", blocks([5, 1, 1, 1, 1, 1], [0.7, 1, 1, 1, 1, 1], 0.0))
report("two blocks, t(5) rows", blocks([5, 5], [0.8, 0.8], 0.1), tail=5)
report("three sectors, t(4) rows", blocks([10, 10, 10], [0.6, 0.6, 0.6], 0.2), tail=4)
