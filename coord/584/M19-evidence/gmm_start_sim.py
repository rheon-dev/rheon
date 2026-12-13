"""M19: a numpy replay of gmm.rs's start (try_start, best_fit, em, kmeanspp, identified) at unit weights
and no decay, full covariance, to see when (or whether) the start is taken on overlapping mixtures
within the default buffer (max_state_bytes = 256 KiB -> floor(262144 / (8 (k+1))) rows).
Not the Rust code: the same rules written out, with numpy's RNG in place of SplitMix64, so start rows
are indicative, not bit-for-bit."""
import numpy as np, sys

REG = 1e-6; TOL = 1e-3; MAX_ITER = 100; DELTA_BIC = 10.0

def log_terms(fit, x):
    w, mu, cov = fit
    n, k = x.shape; K = len(w)
    out = np.empty((n, K))
    for j in range(K):
        s = cov[j] + REG * np.eye(k)
        L = np.linalg.cholesky(s)
        d = np.linalg.solve(L, (x - mu[j]).T)
        q = (d * d).sum(0)
        out[:, j] = np.log(w[j]) - 0.5 * (k * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + q)
    return out

def normalize(lp):
    top = lp.max(1, keepdims=True)
    r = np.exp(lp - top); s = r.sum(1, keepdims=True)
    return r / s, (top + np.log(s))[:, 0]

def mean_ll(fit, x):
    return normalize(log_terms(fit, x))[1].mean()

def m_step(x, resp):
    mass = resp.sum(0)
    if (mass <= 0).any(): return None
    mu = (resp.T @ x) / mass[:, None]
    cov = []
    for j in range(resp.shape[1]):
        d = x - mu[j]
        cov.append((resp[:, j, None] * d).T @ d / mass[j])
    eff = mass ** 2 / (resp ** 2).sum(0)
    return (mass / mass.sum(), mu, np.array(cov)), eff

def em(x, fit):
    ll = -np.inf; eff = None
    for _ in range(MAX_ITER):
        resp, l = normalize(log_terms(fit, x))
        new = l.mean()
        ms = m_step(x, resp)
        if ms is None: return None
        fit, eff = ms
        moved = abs(new - ll); ll = new
        if moved < TOL: break
    return fit, eff

def kmeanspp(x, K, rng):
    n = len(x)
    c = [rng.integers(n)]
    d2 = np.full(n, np.inf)
    while len(c) < K:
        d2 = np.minimum(d2, ((x - x[c[-1]]) ** 2).sum(1))
        if d2.sum() <= 0: return None
        c.append(rng.choice(n, p=d2 / d2.sum()))
    lab = np.argmin(((x[:, None, :] - x[c][None]) ** 2).sum(2), 1)
    resp = np.zeros((n, K)); resp[np.arange(n), lab] = 1
    ms = m_step(x, resp)
    return None if ms is None else ms[0]

def best_fit(x, K, warm, seed):
    if len(x) < K: return None
    rng = np.random.default_rng(seed)
    best = None
    cands = []
    if warm is not None and len(warm[0]) == K: cands.append(warm)
    s = kmeanspp(x, K, rng)
    if s is not None: cands.append(s)
    for c in cands:
        try:
            r = em(x, c)
        except np.linalg.LinAlgError:
            r = None
        if r is None: continue
        sc = mean_ll(r[0], x)
        if np.isfinite(sc) and (best is None or sc > best[2]): best = (r[0], r[1], sc)
    return best

def params(k, K): return (K - 1) + K * k + K * k * (k + 1) // 2

def start_row(x, K, cap_rows, seed=0):
    k = x.shape[1]
    nxt = 1; prev = None; prev_fewer = None; reason = "warm"
    n = 0
    while True:
        n = nxt
        if n > cap_rows or n > len(x): return None, reason, min(cap_rows, len(x))
        buf = x[:n]
        nxt = 2 * n
        p0, pf0 = prev, prev_fewer
        prev = None; prev_fewer = None
        fit = best_fit(buf, K, p0[0] if p0 else None, seed)
        if fit is None: reason = "not_identified"; continue
        prev = (fit[0], n)
        fewer = best_fit(buf, K - 1, None, seed) if K > 1 else None
        prev_fewer = fewer[0] if fewer else None
        need = k + k * (k + 1) / 2
        w, mu, cov = fit[0]
        ident = all(fit[1] > need) and all(np.linalg.eigvalsh(c - REG * np.eye(k)).min() > 0 for c in cov)
        if not ident: reason = "not_identified"; continue
        if K > 1 and fewer is not None:
            bic = lambda f, c: -2 * n * mean_ll(f, buf) + params(k, c) * np.log(n)
            if not (bic(fewer[0], K - 1) - bic(fit[0], K) >= DELTA_BIC): reason = "not_separated"; continue
        if p0 is None: reason = "not_converged"; continue
        new = buf[p0[1]:]
        held = mean_ll(p0[0], new)
        if K > 1 and pf0 is not None:
            if not (2 * len(new) * (held - mean_ll(pf0, new)) >= DELTA_BIC): reason = "not_separated"; continue
        gain = mean_ll(fit[0], new) - held
        if not (gain <= 3 * params(k, K) / n): reason = "not_converged"; continue
        return n, "started", n

def mixture(n, k, K, sep, rng, weights=None):
    weights = np.full(K, 1 / K) if weights is None else np.array(weights)
    lab = rng.choice(K, n, p=weights)
    centres = np.zeros((K, k))
    for j in range(K): centres[j, j % k] = sep * (j // k + 1) if j else 0.0
    # K centres pairwise at least `sep` apart along distinct axes
    centres = np.array([np.eye(k)[j % k] * sep * (1 + j // k) if j else np.zeros(k) for j in range(K)])
    return centres[lab] + rng.standard_normal((n, k))

if __name__ == "__main__":
    cases = [(2, 2, 6.0), (2, 2, 4.0), (2, 2, 3.0), (2, 2, 2.5), (5, 3, 4.0), (5, 3, 3.0), (10, 3, 4.0), (10, 4, 4.0), (20, 2, 6.0), (20, 4, 6.0)]
    for k, K, sep in cases:
        cap = 262144 // (8 * (k + 1))
        res = []
        for seed in range(6):
            rng = np.random.default_rng(100 + seed)
            x = mixture(cap + 10, k, K, sep, rng)
            res.append(start_row(x, K, cap, seed))
        need = k + k * (k + 1) / 2
        print(f"k={k} K={K} sep={sep}: cap {cap} rows, last try at {2 ** int(np.log2(cap))}, need eff>{need:.0f}/comp, p={params(k, K)} ->",
              [(r[0], r[1]) for r in res], flush=True)
