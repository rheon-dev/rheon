"""F4: h-row forward target on persistent features. Long-run meat by Bartlett at 2h, trapezoid to 2h,
truncated at h-1. SE(slope 1) over the true spread; relative rmse of the SE; share of streams whose
meat is indefinite / has a non-positive variance. k features AR(1) phi, one-step noise iid."""
import numpy as np
rng = np.random.default_rng(5)
def sim(n, h, phi, k, reps):
    res = {m: [] for m in ("bart2h", "trap2h", "trunc", "bart4h")}; bad = dict.fromkeys(res, 0); neg = dict.fromkeys(res, 0); coefs = []
    for _ in range(reps):
        T = n + h + 200
        e = rng.standard_normal((T, k)); x = np.zeros((T, k))
        for t in range(1, T): x[t] = phi * x[t-1] + e[t]
        x = x[200:]; u = rng.standard_normal(len(x) + h)
        y = np.array([u[t+1:t+h+1].sum() for t in range(n)])   # forward h-sum, no true slope
        X = np.c_[np.ones(n), x[:n]]
        b = np.linalg.lstsq(X, y, rcond=None)[0]; coefs.append(b[1])
        s = X * (y - X @ b)[:, None]; Bi = np.linalg.inv(X.T @ X)
        def lrv(wts):
            M = s.T @ s
            for l, wl in enumerate(wts, 1):
                if wl == 0: continue
                G = s[l:].T @ s[:-l]; M += wl * (G + G.T)
            return M
        L = 2 * h
        ws = {"bart2h": [1 - l/(L+1) for l in range(1, L+1)],
              "trap2h": [min(1.0, 2*(1 - l/(L+1))) for l in range(1, L+1)],
              "trunc": [1.0]*(h-1),
              "bart4h": [1 - l/(4*h+1) for l in range(1, 4*h+1)]}
        for m, wts in ws.items():
            M = lrv(wts); V = Bi @ M @ Bi
            if np.linalg.eigvalsh(M).min() <= 0: bad[m] += 1
            if V[1, 1] <= 0: neg[m] += 1; res[m].append(np.nan)
            else: res[m].append(np.sqrt(V[1, 1]))
    true = np.std(coefs)
    line = f"n={n:5d} h={h:2d} phi={phi} k={k}: "
    for m in res:
        a = np.array(res[m])
        line += f"{m} {np.nanmean(a)/true:.2f} (rmse {np.sqrt(np.nanmean((a/true-1)**2)):.2f}, indef {bad[m]/reps:.0%}, var<=0 {neg[m]/reps:.1%}) | "
    print(line)
for (n, h, phi, k) in ((4000, 10, .98, 1), (600, 10, .98, 1), (600, 30, .98, 1), (300, 30, .98, 3), (150, 30, .98, 3), (600, 10, .5, 3), (300, 10, .98, 3)):
    sim(n, h, phi, k, 300)
