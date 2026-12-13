"""Rows form, equal weights. y_t = sum of next h shocks (MA(h-1)), x AR(phi). OLS (1, x).
HAC meat with: Bartlett L=2h (M=2h+1); trapezoid on the same lags min(1,2(1-l/M)) with fallback to
Bartlett when not PD; truncated at h-1 with the same fallback. Slope and intercept t tests."""
import sys, numpy as np
from scipy import stats
rng = np.random.default_rng(7)
def run(n, h, phi, R):
    L = 2 * h; M = L + 1
    burn = 200
    e = rng.standard_normal((R, n + burn))
    x = np.zeros((R, n + burn))
    s = np.sqrt(1 - phi * phi)
    for t in range(1, n + burn):
        x[:, t] = phi * x[:, t - 1] + s * e[:, t]
    x = x[:, burn:]
    u = rng.standard_normal((R, n + h))
    cs = np.cumsum(u, axis=1)
    y = (cs[:, h:] - cs[:, :-h])[:, :n] / np.sqrt(h)   # sum of next h shocks, var 1
    xm = x - x.mean(1, keepdims=True); ym = y - y.mean(1, keepdims=True)
    sxx = (xm * xm).sum(1)
    b1 = (xm * ym).sum(1) / sxx
    b0 = y.mean(1) - b1 * x.mean(1)
    res = y - b0[:, None] - b1[:, None] * x
    X = np.stack([np.ones_like(x), x], axis=2)            # R n 2
    U = X * res[:, :, None]
    A = np.einsum('rni,rnj->rij', X, X)
    Ainv = np.linalg.inv(A)
    G = np.empty((L + 1, R, 2, 2))
    for l in range(L + 1):
        G[l] = np.einsum('rni,rnj->rij', U[:, l:], U[:, :n - l])
    lags = np.arange(1, L + 1)
    w = {'bart': 1 - lags / M, 'trap': np.minimum(1.0, 2 * (1 - lags / M)), 'trunc': (lags <= h - 1).astype(float)}
    S = {}
    for k, wk in w.items():
        S[k] = G[0] + np.einsum('l,lrij->rij', wk, G[1:] + np.swapaxes(G[1:], 2, 3))
    out = {}
    sd = np.array([b0.std(), b1.std()])
    # equivalent df 2n / (M * int K^2): bart 3n/(2h)... on its own reach
    df = {'bart': 3 * n / M, 'trap': 1.5 * n / M, 'trunc': n / h}
    for k in w:
        V = Ainv @ S[k] @ Ainv
        Vb = Ainv @ S['bart'] @ Ainv
        ev = np.linalg.eigvalsh(S[k])
        bad = ev[:, 0] <= 0
        if k != 'bart':
            V = np.where(bad[:, None, None], Vb, V)
        d = np.einsum('rii->ri', V)
        badd = (d <= 0).any(1)
        se = np.sqrt(np.where(d > 0, d, np.nan))
        t0 = b0 / se[:, 0]; t1 = b1 / se[:, 1]
        cv = stats.t.ppf(0.975, df[k])
        out[k] = (np.nanmean(se, 0) / sd, 100 * np.mean(np.abs(t0) > 1.96), 100 * np.mean(np.abs(t1) > 1.96),
                  100 * np.mean(np.abs(t0) > cv), 100 * np.mean(np.abs(t1) > cv), 100 * bad.mean(),
                  np.nanstd(se, 0) / np.nanmean(se, 0))
    return out
print("n h phi | kernel: se/sd (icpt, slope) | N(0,1) size icpt, slope | t(df) size icpt, slope | notPD% | cv(se) icpt, slope")
for (n, h, phi, R) in [(150, 5, 0.9, 4000), (150, 5, 0.0, 4000), (300, 20, 0.9, 4000), (600, 20, 0.98, 3000), (600, 5, 0.9, 3000), (4000, 10, 0.98, 1000), (4000, 10, 0.5, 1000), (4000, 30, 0.98, 1000)]:
    o = run(n, h, phi, R)
    for k, v in o.items():
        print(f"{n:5d} {h:2d} {phi:4.2f} | {k:5s}: {v[0][0]:.3f} {v[0][1]:.3f} | {v[1]:5.1f} {v[2]:5.1f} | {v[3]:5.1f} {v[4]:5.1f} | {v[5]:5.2f} | {v[6][0]:.3f} {v[6][1]:.3f}")
