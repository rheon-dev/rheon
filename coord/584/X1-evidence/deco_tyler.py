"""X1: is there a level that is bounded and scale-free like u AND keeps the ratio's
estimand on rows that are not equicorrelated? Candidate: the ratio with each row
divided by its Mahalanobis radius under the current equicorrelation R(rho)
(Tyler's M-estimator restricted to one parameter; O(n) a row since
z'R^-1 z = (S2 - rho*S1^2/(1+(n-1)rho))/(1-rho)). Population fixed points by Monte Carlo."""
import numpy as np
from scipy import integrate, stats, optimize
rng = np.random.default_rng(5842)
T = 300_000

def eu(n, rho):
    lam1 = 1 + (n - 1) * rho
    f = lambda b: lam1 * b / (lam1 * b + (1 - rho) * (1 - b)) * stats.beta.pdf(b, 0.5, (n - 1) / 2)
    return n / (n - 1) * integrate.quad(f, 0, 1, limit=400)[0] - 1 / (n - 1)
def g_inv(n, m):
    return optimize.brentq(lambda r: eu(n, r) - m, -1 / (n - 1) + 1e-9, 1 - 1e-9)

def blocks(sizes, within, between):
    n = sum(sizes); C = np.full((n, n), between); i = 0
    for s, w in zip(sizes, within):
        C[i:i+s, i:i+s] = w; i += s
    np.fill_diagonal(C, 1.0); return C
def one_factor(load):
    load = np.asarray(load); C = np.outer(load, load); np.fill_diagonal(C, 1.0); return C

def tyler(A, V, s1, s2, n):
    rho = 0.0
    for _ in range(200):
        d2 = (s2 - rho * s1 * s1 / (1 + (n - 1) * rho)) / (1 - rho) / n
        new = (A / d2).mean() / (V / d2).mean()
        if abs(new - rho) < 1e-10: break
        rho = new
    return rho

def report(name, C, tail=None):
    n = C.shape[0]
    z = rng.standard_normal((T, n)) @ np.linalg.cholesky(C).T
    if tail:
        z = z * np.sqrt(tail / rng.chisquare(tail, T))[:, None]
    s1 = z.sum(1); s2 = (z * z).sum(1)
    A = (s1 * s1 - s2) / (n * (n - 1)); V = s2 / n
    avg = (C.sum() - n) / (n * (n - 1))
    ratio = A.mean() / V.mean(); inv = g_inv(n, (A / V).mean()); ty = tyler(A, V, s1, s2, n)
    print(f"{name:44s} mean corr {avg:.4f} | ratio {ratio-avg:+.4f} | g^-1(mean u) {inv-avg:+.4f} | radius-weighted ratio {ty-avg:+.4f}")

report("equicorrelated 0.5, n=10", np.full((10, 10), 0.5) + 0.5 * np.eye(10))
report("equicorrelated 0.5, n=10, t(3) rows", np.full((10, 10), 0.5) + 0.5 * np.eye(10), tail=3)
report("one factor 0.3..0.95, n=10", one_factor(np.linspace(0.3, 0.95, 10)))
report("two blocks 5+5: 0.8 within, 0.1 between", blocks([5, 5], [0.8, 0.8], 0.1))
report("two blocks 5+5, t(3) rows", blocks([5, 5], [0.8, 0.8], 0.1), tail=3)
report("three sectors of 10: 0.6 / 0.2", blocks([10, 10, 10], [0.6, 0.6, 0.6], 0.2))
report("blocks 5+5: 0.8 / 0.2 within, 0 between", blocks([5, 5], [0.8, 0.2], 0.0))
