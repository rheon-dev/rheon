"""ewm_profile's harmonic variance as harm.rs defines it: the K-harmonic WLS fit of x^2 at phi less the square of
the K-harmonic fit of x (Gram::read: v = z'G^-1 r2 - (z'G^-1 r1)^2), on rows whose noise variance is known.
Equal weights, no decay, phases uniform: the friendliest case. x = mu(phi) + sigma * eps."""
import numpy as np
rng = np.random.default_rng(584)
def basis(phi, K):
    cols = [np.ones_like(phi)]
    for h in range(1, K + 1):
        cols += [np.cos(2 * np.pi * h * phi), np.sin(2 * np.pi * h * phi)]
    return np.stack(cols, axis=1)
def harm_var(phi, x, K, at, K2=None):
    Z = basis(phi, K); G = Z.T @ Z
    z = basis(np.array([at]), K)[0]
    c = x.mean()                       # the shift harm.rs keeps; the estimate does not depend on it
    m = z @ np.linalg.solve(G, Z.T @ (x - c))
    if K2 is None:
        s = z @ np.linalg.solve(G, Z.T @ (x - c) ** 2)
    else:                              # the second moment on 2K harmonics, where mu^2 lives
        Z2 = basis(phi, K2); z2 = basis(np.array([at]), K2)[0]
        s = z2 @ np.linalg.solve(Z2.T @ Z2, Z2.T @ (x - c) ** 2)
    g = np.linalg.solve(G, z); share = 1 - g @ (Z.T @ Z) @ g   # c(phi), equal weights: G2 = G
    return s - m * m, share
n, sigma = 200_000, 1.0
phi = rng.random(n)
print("true noise variance at every phase: 1.0;  K = 1 harmonic, n = 200,000 rows")
for A in [0.0, 0.5, 1.0, 3.0]:
    x = A * np.cos(2 * np.pi * phi) + sigma * rng.standard_normal(n)
    row = []
    for at in [0.0, 0.125, 0.25, 0.5]:
        v, c = harm_var(phi, x, 1, at)
        v2, _ = harm_var(phi, x, 1, at, K2=2)
        row.append(f"phi={at}: {v:+.3f} (theory {sigma**2 - A*A/2*np.cos(4*np.pi*at):+.3f}; x^2 on 2K harmonics {v2:+.3f})")
    print(f" mean curve A cos(2 pi phi), A = {A}:  " + "  ".join(row))
# few rows: the share c(phi) the read keeps, never divided out (bias is refused for harmonics, bins divide by it)
vs = []; cs = []
for rep in range(20000):
    ph = rng.random(8); xx = rng.standard_normal(8)
    v, c = harm_var(ph, xx, 1, 0.3)
    vs.append(v); cs.append(c)
vs, cs = np.array(vs), np.array(cs)
ok = cs > 0.2
print(f" 8 rows, flat mean, read at phi = 0.3: mean v {vs[ok].mean():.3f} against sigma^2 = 1; mean c(phi) {cs[ok].mean():.3f}; mean v / c {np.mean(vs[ok] / cs[ok]):.3f}")
