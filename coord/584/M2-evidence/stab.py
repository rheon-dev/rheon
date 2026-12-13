# A numpy port of hmm's stabilized-forgetting rule in its co-moment form (the documented
# equations: MODELS.md "The update"), to compare prior shapes. Not the library's arithmetic.
import numpy as np
from sklearn.cluster import KMeans

def run(x, k, h, p0=None, prior="diag", warm=500, tau=1.0, seed=0, trace=None, e_cap=None, post_out=None, labels=None, diag_model=False, ll_out=None):
    n, d = x.shape
    p0 = float(d) if p0 is None else p0
    lam = 1.0 if np.isinf(h) else 0.5 ** (1.0 / h)
    slow = lam ** 0.1
    km = KMeans(k, n_init=10, random_state=seed).fit(x[:warm])
    lab = km.labels_ if labels is None else labels[:warm]
    mu = np.array([x[:warm][lab == s].mean(0) for s in range(k)])
    M = np.array([np.cov(x[:warm][lab == s].T, bias=True).reshape(d, d) for s in range(k)])
    W = np.array([(lab == s).sum() for s in range(k)], float)
    s_hat = (W[:, None] * np.array([np.diag(M[s]) for s in range(k)])).sum(0) / W.sum()
    S_full = (W[:, None, None] * M).sum(0) / W.sum()      # pooled within covariance (full)
    V = W.sum()
    N = np.zeros((k, k)); p = np.full(k, 1.0 / k)
    state = np.full(n, -1)
    for t in range(warm, n):
        xt = x[t]
        N *= lam; W = W * lam
        Pi = (N + tau); Pi = Pi / Pi.sum(1, keepdims=True)
        pred = p @ Pi
        psi = np.maximum(s_hat, 2.0 ** -100 * s_hat.max())
        logf = np.empty(k)
        for s in range(k):
            if prior == "diag":
                Psi = np.diag(psi)
            elif prior == "ridge":
                Psi = np.diag(psi)
            elif prior == "pooled":        # the pooled within-state covariance, tracked like psi
                Psi = S_full
            Sig = (W[s] * M[s] + p0 * Psi) / (W[s] + p0)
            if prior == "ridge":      # about 2.0.0's read: the co-moments and a small ridge
                Sig = M[s] + 1e-3 * np.eye(d)
            dlt = xt - mu[s]
            sign, ld = np.linalg.slogdet(Sig)
            logf[s] = -0.5 * (d * np.log(2 * np.pi) + ld + dlt @ np.linalg.solve(Sig, dlt))
        state[t] = pred.argmax()
        if ll_out is not None:
            aa_ = np.log(pred) + logf; ll_out.append(aa_.max() + np.log(np.exp(aa_ - aa_.max()).sum()))
        a = np.log(pred) + logf; a -= a.max(); post = np.exp(a); post /= post.sum()
        f = np.exp(logf - logf.max())
        J = p[:, None] * Pi * f[None, :]; N += J / J.sum()
        dl = xt[None, :] - mu
        e = (post[:, None] * dl ** 2).sum(0)
        E = (post[:, None, None] * dl[:, :, None] * dl[:, None, :]).sum(0)
        for s in range(k):
            ws = post[s]
            if ws <= 0: continue
            Wn = W[s] + ws; aa, bb = W[s] / Wn, ws / Wn
            M[s] = aa * M[s] + aa * bb * np.outer(dl[s], dl[s])
            if diag_model: M[s] = np.diag(np.diag(M[s]))
            mu[s] = mu[s] + bb * dl[s]; W[s] = Wn
        if e_cap is not None:
            e = np.minimum(e, e_cap * psi)
        V = slow * V + 1.0
        s_hat = s_hat + (e - s_hat) / V
        S_full = S_full + (E - S_full) / V
        p = post
        if post_out is not None: post_out.append(post.copy())
        if trace is not None: trace.append((t, s_hat.copy(), W.copy(), [np.diag(M[s]).copy() for s in range(k)]))
    return state, mu, M, W, s_hat

def share(state, truth, lo, hi):
    a = (state[lo:hi] == truth[lo:hi]).mean()
    return max(a, 1 - a)
