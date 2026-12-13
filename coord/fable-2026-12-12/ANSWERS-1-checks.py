# Standalone checks behind ANSWERS-1.md (numpy/scipy only; nothing from the repo is imported).
# Run: .venv/bin/python -I ANSWERS-1-checks.py   (about a minute)

import numpy as np
from scipy import special, stats
rng = np.random.default_rng(7)

print("== 1. Gamma mean unit deviance 2(ln nu - psi(nu)) vs phi")
for phi in (0.25, 1.0, 4.0):
    nu = 1/phi
    print(phi, 2*(np.log(nu) - special.digamma(nu)))

print("== 2. flat feature: q = q_data + D^2/R, and unit dependence")
n=25; x0 = rng.normal(size=n); W = 2.0
def q_at(scale, query, R=1.0):
    X = np.column_stack([np.ones(n), x0, np.full(n, 3.0*scale)])
    G = W * X.T @ X
    P = np.diag([0.0, R*x0.var(), R])   # zero spread -> fallback R raw
    xq = np.array([1.0, 0.0, query*scale])
    return xq @ np.linalg.solve(G+P, xq)
print("query 3.0:", q_at(1,3.0), " 3.5:", q_at(1,3.5), " 100:", q_at(1,100.0))
print("same rows, feature x10: query 3.5 ->", q_at(10,3.5), "; x0.1 ->", q_at(0.1,3.5), "; 100 at x0.01 ->", q_at(0.01,100.0))

print("== 3. decay: prior-averaged MSE of eta-hat, rho*q vs rho*q+(1-rho)x'APAx")
k=3; R=20.0; hl=40.0; lam=0.5**(1/hl); n=250
xq = np.array([1.0, 0.0, 2.0])
reps=4000; err2=[]; rq=[]; ex=[]
for r in range(reps):
    beta = np.concatenate([[0.7], rng.normal(size=k-1)/np.sqrt(R)])
    X = np.column_stack([np.ones(n), rng.normal(size=(n,k-1))])
    y = X@beta + rng.normal(size=n)
    om = lam**np.arange(n-1,-1,-1)
    G = (X*om[:,None]).T@X; P = np.diag([0.0]+[R]*(k-1))
    A = np.linalg.inv(G+P)
    bh = A@((X*om[:,None]).T@y)
    rho = (om**2).sum()/om.sum()
    a = A@xq
    q = xq@a
    err2.append((xq@(bh-beta))**2); rq.append(rho*q); ex.append(rho*q+(1-rho)*(P.diagonal()*a*a).sum())
print("MSE", np.mean(err2), " rho*q", np.mean(rq), " exact", np.mean(ex), " ratios", np.mean(err2)/np.mean(rq), np.mean(err2)/np.mean(ex))
# after a long silent gap of 20 half-lives (G decays, P does not; fit re-solved at decayed G)
err2=[]; rq=[]; ex=[]
gap = 0.5**20
for r in range(reps):
    beta = np.concatenate([[0.7], rng.normal(size=k-1)/np.sqrt(R)])
    X = np.column_stack([np.ones(n), rng.normal(size=(n,k-1))])
    y = X@beta + rng.normal(size=n)
    om = gap*lam**np.arange(n-1,-1,-1)
    G = (X*om[:,None]).T@X; P = np.diag([0.0]+[R]*(k-1))
    A = np.linalg.inv(G+P)
    bh = A@((X*om[:,None]).T@y)
    rho = (om**2).sum()/om.sum()
    a = A@xq; q = xq@a
    err2.append((xq@(bh-beta))**2); rq.append(rho*q); ex.append(rho*q+(1-rho)*(P.diagonal()*a*a).sum())
print("after 20 half-lives silent: MSE", np.mean(err2), " rho*q", np.mean(rq), " exact", np.mean(ex))

print("== 4. empirical-quantile interval coverage (k_hi-k_lo)/(n+1) at 0.90")
for nn in (1,5,10,19,20,50,100,200,300,1000):
    klo = max(int(np.ceil(0.05*nn)),1); khi = int(np.ceil(0.95*nn))
    print(nn, (khi-klo)/(nn+1))

print("== 5. weighted conformal: weight-counted coverage by test mass, n=50 and 1000, alpha=0.1")
def run(n, reps=40000, sig=1.0):
    cov = {m:[0.0,0.0] for m in ("own","mean","kish","max")}
    for r in range(reps):
        w = rng.lognormal(sigma=sig, size=n+1); s = rng.exponential(size=n+1)
        idx = np.argsort(s[:n]); ss = s[:n][idx]; ws = w[:n][idx]; Wt = ws.sum()
        for m in cov:
            mass = {"own": w[n], "mean": Wt/n, "kish": (ws**2).sum()/Wt, "max": ws.max()}[m]
            target = 0.9*(Wt+mass)
            c = np.cumsum(ws)
            j = np.searchsorted(c, target, side="left")
            q = ss[j] if j < n else np.inf
            cov[m][0] += w[n]*(s[n] <= q); cov[m][1] += w[n]
    return {m: v[0]/v[1] for m,v in cov.items()}
print(50, run(50))
print(1000, run(1000, reps=4000))

# ---- weighted conformal, by the test row's mass ----

rng = np.random.default_rng(11)
def run(n, reps, sig, cov_lvl=0.9, dep=False):
    w = rng.lognormal(sigma=sig, size=(reps, n+1))
    s = rng.exponential(size=(reps, n+1))
    if dep:  # heavier rows have larger scores (weights follow the misses)
        s = s * w**0.5
    idx = np.argsort(s[:, :n], axis=1)
    ss = np.take_along_axis(s[:, :n], idx, 1); ws = np.take_along_axis(w[:, :n], idx, 1)
    c = np.cumsum(ws, 1); Wt = c[:, -1]
    out = {}
    for m in ("own", "mean", "kish"):
        mass = {"own": w[:, n], "mean": Wt/n, "kish": (ws**2).sum(1)/Wt}[m]
        target = cov_lvl*(Wt+mass)
        j = (c < target[:, None]).sum(1)
        q = np.where(j < n, ss[np.arange(reps), np.minimum(j, n-1)], np.inf)
        covd = s[:, n] <= q
        out[m] = (round(float((w[:, n]*covd).sum()/w[:, n].sum()), 4), round(float(covd.mean()), 4), round(float(np.isinf(q).mean()), 4))
    return out
for n, sig in ((50, 1.0), (200, 1.0), (1000, 1.0), (50, 0.5), (1000, 1.5)):
    print("n", n, "sigma", sig, "(weight-counted cov, row-counted cov, share infinite):", run(n, 100000 if n < 1000 else 20000, sig))
print("weights follow the scores:")
for n in (50, 1000):
    print("n", n, run(n, 100000 if n < 1000 else 20000, 1.0, dep=True))

# ---- a new indicator's first sightings ----

# A dummy that is 0 for n0 rows, then 1 on m rows. Fisher weight W constant.
# standardize=True penalty: R * spread about the mean; zero spread -> fallback R (raw).
def s2_seq(n0, R, W, m_max=6):
    out = []
    for m in range(0, m_max):
        d = np.r_[np.zeros(n0), np.ones(m)]
        X = np.column_stack([np.ones(len(d)), d])
        G = W * X.T @ X
        spread = d.var()
        P = np.diag([0.0, R * spread if spread > 0 else R])
        xq = np.array([1.0, 1.0])
        out.append(round(float(xq @ np.linalg.solve(G + P, xq)), 3))
    return out
for R in (1.0, 1.5, 4.0):
    for W in (1.0, 0.05):
        print("R", R, "W", W, "s2 at the dummy's 1st, 2nd, ... sighting:", s2_seq(200, R, W))
