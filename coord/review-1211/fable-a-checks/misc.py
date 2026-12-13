import numpy as np
rng = np.random.default_rng(21)
# ---- F9: OAS / LW with a diagonal target = sklearn's estimator on standardized columns, scaled back
from sklearn.covariance import OAS, LedoitWolf, oas
n, p = 250, 6
L = rng.standard_normal((p, p)); X = rng.standard_normal((n, p)) @ L.T
def oas_on_R(S, n):
    d = np.sqrt(np.diag(S)); R = S / np.outer(d, d); p = len(d)
    tr2 = (R * R).sum(); mu = 1.0
    num = (1 - 2 / p) * tr2 + p * p; den = (n + 1 - 2 / p) * (tr2 - p * p / p)
    s = 1.0 if den == 0 else min(num / den, 1.0)
    return ((1 - s) * R + s * np.eye(p)) * np.outer(d, d), s
for unit in (1.0, 100.0, 1e-4):
    Xu = X.copy(); Xu[:, 1] *= unit
    Xc = Xu - Xu.mean(0); S = Xc.T @ Xc / n; sd = np.sqrt(np.diag(S))
    mine, s = oas_on_R(S, n)
    sk = OAS(assume_centered=True).fit(Xc / sd)
    back = sk.covariance_ * np.outer(sd, sd)
    plain = OAS(assume_centered=True).fit(Xc)
    c = lambda M: (M / np.sqrt(np.outer(np.diag(M), np.diag(M))))[0, 1]
    print(f"F9 unit {unit:g}: OAS-on-R s={s:.6f} sklearn-on-standardized s={sk.shrinkage_:.6f} max rel diff {np.abs(mine/back-1).max():.1e}; corr01 sample {c(S):.4f} diag-target {c(mine):.4f} mu*I {c(plain.covariance_):.4f}")
# ---- F12: how flat is kernel ridge error in the width? Friedman 1, 4 informative + 1 noise feature... k=5
from sklearn.kernel_ridge import KernelRidge
def fried(n):
    X = rng.uniform(0, 1, (n, 5)); y = 10*np.sin(np.pi*X[:,0]*X[:,1]) + 20*(X[:,2]-.5)**2 + 10*X[:,3] + 5*X[:,4] + rng.standard_normal(n)
    return X, y
Xtr, ytr = fried(400); Xte, yte = fried(4000)
v = Xtr.var(0).mean(); base = 1 / (5 * v); out = []
for m in (1/8, 1/4, 1/2, 1/1.5, 1/1.25, 1, 1.25, 1.5, 2, 4, 8):
    best = min(np.sqrt(np.mean((KernelRidge(kernel="rbf", gamma=base*m, alpha=a).fit(Xtr, ytr).predict(Xte) - yte)**2)) for a in (1e-3, 1e-2, 1e-1, 1))
    out.append((m, best))
print("F12 test rmse by width multiplier (gamma = m/(k v)), ridge tuned:", " ".join(f"{m:.3g}:{r:.3f}" for m, r in out))
# ---- F8: LMS on standardized features: constant 0.01 against the decay's own gain
def lms(k, H, rho, N, seeds, sched):
    lam = 0.5 ** (1 / H); res = np.zeros(3)
    C = (1 - rho) * np.eye(k) + rho * np.ones((k, k)); Lc = np.linalg.cholesky(C)
    for s in range(seeds):
        r = np.random.default_rng(100 + s); b = r.standard_normal(k) / np.sqrt(k); w = np.zeros(k); ne = 0.0; ex = np.zeros(N)
        Z = r.standard_normal((N, k)) @ Lc.T; e = r.standard_normal(N)
        for t in range(N):
            z = Z[t]; err = z @ (b - w); ex[t] = err * err
            if sched == "const": lr = 0.01
            elif sched == "gain": lr = 1 / (1 + lam * ne)
            lr = min(lr, 1 / (z @ z))
            w += lr * (err + e[t]) * z; ne = lam * ne + 1
        res += [ex[200:2000].mean(), ex[2000:10000].mean(), ex[N//2:].mean()]
    return res / seeds
for k, H, rho in ((20, 1000, 0.0), (20, 1000, 0.9), (20, 100, 0.0), (20, 100, 0.9), (20, 100, 0.5)):
    a = lms(k, H, rho, 40000, 2, "const"); g = lms(k, H, rho, 40000, 2, "gain")
    print(f"F8 k={k} H={H} rho={rho}: excess/noise rows 200-2k, 2k-10k, 20k-40k | const 0.01: {a[0]:.3f} {a[1]:.3f} {a[2]:.4f} | decay's gain: {g[0]:.3f} {g[1]:.3f} {g[2]:.4f} | EW-OLS theory {(1-0.5**(1/H))*(k)/2:.4f}")
