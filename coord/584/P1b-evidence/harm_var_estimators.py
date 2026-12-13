"""P1b: ewm_profile's harmonic variance, three estimators against a known noise variance.

current : z'G^-1 r2 - (z'G^-1 r1)^2 on K harmonics (harm.rs Gram::read), as read (no division by c)
A       : x^2 fitted on 2K harmonics less the square of the K-harmonic mean, over c(phi)   (P1a-2's fix)
B       : the K-harmonic fit of the squared residuals about the K-harmonic mean, over its own share c_B(phi)
The mean fit is statsmodels' WLS (the repo's oracle); the residual fit is WLS on the squared residuals.
x = level + A cos(2 pi phi) + sigma eps, sigma = 1, weights w * 0.5^(age/half_life).
"""
import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(5841)

def basis(phi, K):
    cols = [np.ones_like(phi)]
    for h in range(1, K + 1):
        cols += [np.cos(2 * np.pi * h * phi), np.sin(2 * np.pi * h * phi)]
    return np.stack(cols, axis=1)

def reads(phi, x, w, K, at):
    Z = basis(phi, K); z = basis(np.array([at]), K)[0]
    xc = x - np.average(x, weights=w)
    fit1 = sm.WLS(xc, Z, weights=w).fit()
    m = z @ fit1.params
    s = z @ sm.WLS(xc ** 2, Z, weights=w).fit().params
    G = Z.T @ (w[:, None] * Z); G2 = Z.T @ ((w ** 2)[:, None] * Z)
    g = np.linalg.solve(G, z)
    c = 1 - g @ G2 @ g
    cur = s - m * m
    Z2 = basis(phi, 2 * K); z2 = basis(np.array([at]), 2 * K)[0]
    s2 = z2 @ sm.WLS(xc ** 2, Z2, weights=w).fit().params
    a_fix = (s2 - m * m) / c
    e2 = fit1.resid ** 2
    vb = z @ sm.WLS(e2, Z, weights=w).fit().params
    # c_B = sum_i a_i (1 - 2 h_ii + z_i' M z_i), a_i = w_i z_i'g, h_ii = w_i z_i'G^-1 z_i, M = G^-1 G2 G^-1
    Ginv = np.linalg.inv(G); M = Ginv @ G2 @ Ginv
    a = w * (Z @ g)
    h = w * np.einsum("ij,jk,ik->i", Z, Ginv, Z)
    zMz = np.einsum("ij,jk,ik->i", Z, M, Z)
    cB = np.sum(a * (1 - 2 * h + zMz))
    return cur, c, a_fix, vb / cB

def trial(n, A, K, at, hl, reps):
    out = []
    for _ in range(reps):
        t = np.sort(rng.random(n)) * 20.0            # 20 periods
        phi = t % 1.0
        w = (0.5 + rng.random(n)) * 0.5 ** ((20.0 - t) / hl)
        x = 100.0 + A * np.cos(2 * np.pi * phi) + rng.standard_normal(n)
        out.append(reads(phi, x, w, K, at))
    o = np.array(out)
    cur, c, fa, fb = o.T
    def s(v):
        return f"mean {np.mean(v):+8.3f} rmse {np.sqrt(np.mean((v-1)**2)):7.3f} neg {np.mean(v<0)*100:5.1f}%"
    print(f"n={n:5d} A={A:4.1f} K={K} phi={at:4.2f} hl={hl:4.1f} | current: {s(cur)} | A (2K, /c): {s(fa)} | B (resid, /cB): {s(fb)}")

print("true noise variance 1.0 at every phase")
for n, hl in [(300, 5.0), (5000, 5.0)]:
    for A in [0.0, 1.0, 3.0, 10.0]:
        for at in [0.0, 0.25]:
            trial(n, A, 1, at, hl, 400)
print("K = 2, mean on harmonic 2 (A cos 4 pi phi folded in by using K=2 and a mean that uses both harmonics)")
for A in [3.0]:
    for at in [0.0, 0.125]:
        trial(2000, A, 2, at, 5.0, 300)
