"""Additive season, one row of weight 1 a bucket: the heuristic start's three claims one at a time. numpy, K series at once."""
import numpy as np
def run(m, h, hs, season_moves=0.0, K=1500, seasons=30, seed=0):
    rng = np.random.default_rng([seed, m, int(10*h)]); n0 = 5*m if m > 2 else 12; n = n0 + seasons*m
    H = h*m; ll, lb, ls = 0.5**(1/H), 0.5**(1/(4*H)), 0.5**(1/hs); a, be = 1-ll, 1-lb
    l = np.zeros(K); b = np.zeros(K); s = np.tile(3*np.sin(2*np.pi*np.arange(m)/m), (K, 1)).T.copy()
    y = np.empty((n, K)); sg = np.empty((n, K)); e = rng.standard_normal((n, K))
    for i in range(n):
        s[i % m] += season_moves*(1-ls)*rng.standard_normal(K)
        sg[i] = l + b + s[i % m]; y[i] = sg[i] + e[i]; big = l+b; l = big + a*e[i]; b = b + a*be*e[i]
    # the heuristic's states
    back = m//2; ma = np.full((n0, K), np.nan)
    c = np.array([y[i-back:i-back+m].mean(0) if i >= back and i-back+m <= n0 else np.full(K, np.nan) for i in range(n0)]+[np.full(K, np.nan)])
    ma = (c[:-1]+c[1:])/2 if m % 2 == 0 else c[:-1]
    S0 = np.array([np.nanmean((y[:n0]-ma)[p::m], 0) for p in range(m)]); S0 -= S0.mean(0)
    base = ma[~np.isnan(ma[:, 0])][:10]; x = np.arange(1, 11.); sl = ((x-5.5)[:, None]*base).sum(0)/82.5
    out = {}
    for name, (lv, tr, se) in dict(present=(0,0,0), level=(1,0,0), trend=(0,1,0), season=(0,0,1), built=(1,1,1), capped=(1,1,2)).items():
        L, B, SS = base.mean(0)-5.5*sl, sl.copy(), S0.copy(); A, u, V = 0., 0., 1/(1-lb); W = np.full(m, 1/(1-ls)); G = np.zeros(m); N = np.zeros(m); err = []
        for i in range(n):
            p = i % m; big = L+B
            if i >= n0: err.append(((big+SS[p]-sg[i])**2).mean())
            A = ll*A+1; u = u+a*(1-u); g = u/A; Ln = big+g*(y[i]-SS[p]-big); V = lb*V+1; B = B+(Ln-L-B)/V
            W[p] = ls*W[p]+1; G[p] = ls*G[p]+1; N[p] += 1; SS[p] = SS[p]+(y[i]-big-SS[p])/W[p]; L = Ln
            if i == n0-1:
                if lv: u = 1.
                if tr: V = min(V, 9.)
                if se == 1: W = G.copy()
                if se == 2: W = np.minimum(W, N)
        err = np.array(err); out[name] = [np.sqrt(err[i*m:j*m].mean()) for i, j in ((0, 2), (2, 6), (6, 14), (14, 30))]
    return out
for m, h, hs in ((6, .5, 3), (6, .25, 3), (12, .5, 3), (4, .5, 3), (6, .5, 1.5), (6, .5, 10), (6, 2, 3), (6, 2, 10), (12, 3, 10), (12, 3, 30), (12, 10, 10), (4, 10, 20)):
    for mv in (0., 1.):
        o = run(m, h, hs, mv); print(f"m {m} level hl {h} seasons, season hl {hs}, season moves {mv:g}: " + " | ".join(f"{k} " + " ".join(f"{v:.3f}" for v in x) for k, x in o.items()), flush=True)
