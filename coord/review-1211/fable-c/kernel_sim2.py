"""As kernel_sim.py with k AR(phi) features. Slope 1's se and level under four fallback rules for the
truncated window: (PD) Bartlett when the meat is not positive definite; (own) Bartlett when that
coefficient's own variance is not above 0; (max) the larger of the truncated and Bartlett variances."""
import numpy as np
rng = np.random.default_rng(11)
def run(n, h, phi, k, R):
    L = 2 * h; M = L + 1; burn = 200
    e = rng.standard_normal((R, n + burn, k)); x = np.zeros((R, n + burn, k)); s = np.sqrt(1 - phi * phi)
    for t in range(1, n + burn):
        x[:, t] = phi * x[:, t - 1] + s * e[:, t]
    x = x[:, burn:]
    u = rng.standard_normal((R, n + h)); cs = np.cumsum(u, axis=1)
    y = (cs[:, h:] - cs[:, :-h])[:, :n] / np.sqrt(h)
    X = np.concatenate([np.ones((R, n, 1)), x], axis=2)
    A = np.einsum('rni,rnj->rij', X, X); Ainv = np.linalg.inv(A)
    b = np.einsum('rij,rj->ri', Ainv, np.einsum('rni,rn->ri', X, y))
    res = y - np.einsum('rni,ri->rn', X, b)
    U = X * res[:, :, None]
    G0 = np.einsum('rni,rnj->rij', U, U)
    Sb = G0.copy(); St = G0.copy(); Sz = G0.copy()
    for l in range(1, L + 1):
        G = np.einsum('rni,rnj->rij', U[:, l:], U[:, :n - l]); G = G + np.swapaxes(G, 1, 2)
        Sb += (1 - l / M) * G; Sz += min(1.0, 2 * (1 - l / M)) * G
        if l <= h - 1: St += G
    V = lambda S: np.einsum('rij,rjk,rkl->ril', Ainv, S, Ainv)
    Vb, Vt, Vz = V(Sb), V(St), V(Sz)
    vb, vt, vz = Vb[:, 1, 1], Vt[:, 1, 1], Vz[:, 1, 1]
    pdt = np.linalg.eigvalsh(St)[:, 0] > 0; pdz = np.linalg.eigvalsh(Sz)[:, 0] > 0
    sd = b[:, 1].std()
    rules = {"bartlett": vb, "trap PD": np.where(pdz, vz, vb), "trunc PD": np.where(pdt, vt, vb),
             "trunc own": np.where(vt > 0, vt, vb), "trunc max": np.maximum(vt, vb)}
    line = f"n={n:5d} h={h:2d} phi={phi:4.2f} k={k} | notPD trunc {100*(~pdt).mean():4.1f}% trap {100*(~pdz).mean():4.1f}% own<=0 {100*(vt<=0).mean():4.2f}% |"
    for name, v in rules.items():
        se = np.sqrt(v); t = b[:, 1] / se
        line += f" {name}: {se.mean()/sd:.3f} {100*np.mean(np.abs(t) > 1.96):4.1f}% |"
    print(line)
print("cell | not PD | rule: mean se/sd, share |t|>1.96 (slope 1)")
for c in [(150, 5, 0.9, 1, 3000), (150, 5, 0.0, 1, 3000), (300, 10, 0.98, 3, 2000), (300, 30, 0.98, 3, 2000), (150, 30, 0.98, 3, 2000),
          (600, 10, 0.5, 3, 2000), (600, 5, 0.9, 3, 2000), (4000, 10, 0.98, 3, 600), (4000, 10, 0.0, 3, 600)]:
    run(*c)
