"""P1b: what a harmonic read is where c(phi) < 0 (the 'keep reading c < 0' decision), and what the mean is there.

Rows on the first fifth of a period (the first hours of the first day, or a session), unit noise about a level
of 100, read at phases inside and beyond the rows. c(phi) = 1 - sum a_i^2; the mean read's variance is
sigma^2 sum a_i^2, so c < 0 is exactly 'the fitted mean at phi is noisier than one row read alone'."""
import numpy as np
rng = np.random.default_rng(5843)
def basis(phi, K):
    phi = np.atleast_1d(phi)
    cols = [np.ones_like(phi)]
    for h in range(1, K + 1):
        cols += [np.cos(2 * np.pi * h * phi), np.sin(2 * np.pi * h * phi)]
    return np.stack(cols, axis=1)
PIVOT = 1e-12
def chol_ok(G):
    """harm.rs solve(): refuse a pivot at or below PIVOT * the largest diagonal entry."""
    p = len(G); L = np.zeros_like(G); scale = G.diagonal().max()
    for j in range(p):
        d = G[j, j] - L[j, :j] @ L[j, :j]
        if not d > PIVOT * scale:
            return False
        L[j, j] = np.sqrt(d)
        for i in range(j + 1, p):
            L[i, j] = (G[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
    return True
for K, n, span in [(1, 200, 0.2), (2, 200, 0.2), (3, 200, 0.2), (3, 2000, 0.4)]:
    phi = np.sort(rng.random(n)) * span
    Z = basis(phi, K); G = Z.T @ Z
    print(f"K={K}, {n} rows on phases [0, {span}], passes harm.rs's pivot rule: {chol_ok(G)}, cond(G) {np.linalg.cond(G):.2e}")
    for at in [span / 2, span + 0.01, span + 0.05, span + 0.15, 0.6]:
        z = basis(at, K)[0]; g = np.linalg.solve(G, z)
        a = Z @ g; c = 1 - a @ a
        means, vs = [], []
        for _ in range(2000):
            x = 100 + rng.standard_normal(n); xc = x - x.mean()
            m = a @ xc; v = a @ xc**2 - m * m
            means.append(x.mean() + m); vs.append(v)
        means, vs = np.array(means), np.array(vs)
        pos = vs[vs >= 0]
        print(f"   phi={at:5.3f}: c={c:+11.3e}  mean read: sd {means.std():10.3e} (sqrt(sum a^2) = {np.sqrt(a@a):10.3e})"
              f" | variance read (truth 1): {len(pos)/len(vs)*100:5.1f}% not null, median of those {np.median(pos) if len(pos) else float('nan'):10.3e}")
