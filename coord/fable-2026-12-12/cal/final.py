"""The design's calibrator, as specified in DESIGN-BOOST-CALIBRATION.md: experts (beta_j, gamma_i),
forecast (1 - gamma) p^beta / sum p^beta + gamma / K, posterior in the linear domain, a w / W share
returned to the uniform prior after each labelled row. Vectorised over seeds."""
import numpy as np

BETAS = np.sort(np.concatenate([2.0 ** np.arange(-2, 6), 3 * 2.0 ** np.arange(-3, 4)]))  # 1/4 .. 32, 15 nodes
GAMMAS = np.concatenate([[0.0], 2.0 ** np.arange(-6, 0)])  # 0, 1/64 .. 1/2, 7 nodes


def powers(p, betas=BETAS):
    """p^beta renormalised over the classes, (S, J, K); 0^beta = 0."""
    with np.errstate(divide="ignore"):
        lp = np.log(p)
    x = betas[None, :, None] * lp[:, None, :]
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def calibrate(z, y, w, betas=BETAS, gammas=GAMMAS, share=True, return_state=False, weight_rule='kish'):
    S, T, K = z.shape
    J, I = len(betas), len(gammas)
    pi = np.full((S, J, I), 1.0 / (J * I))
    W = np.zeros(S); W1 = np.zeros(S); W2 = np.zeros(S); WM = np.zeros(S)
    q = np.full((S, T, K), np.nan)
    mb = np.full((S, T), np.nan); mg = np.full((S, T), np.nan)
    rows = np.arange(S)
    omg = (1.0 - gammas)[None, None, :]; gk = (gammas / K)[None, None, :]
    for t in range(T):
        zt = z[:, t, :]
        ok = np.isfinite(zt).all(-1)
        zz = np.where(ok[:, None], zt, 1.0 / K)
        s = powers(zz, betas)
        a = (pi * omg).sum(-1)
        b = (pi * gk).sum((1, 2))
        qt = (a[:, :, None] * s).sum(1) + b[:, None]
        q[ok, t, :] = qt[ok]
        mb[:, t] = np.exp((pi.sum(-1) * np.log(betas)[None, :]).sum(1)); mg[:, t] = (pi.sum(1) * gammas[None, :]).sum(1)
        wt = np.where(ok, w[:, t], 0.0)
        W1 += wt; W2 += wt * wt; WM = np.maximum(WM, wt)
        if weight_rule == 'w':
            pass
        elif weight_rule == 'wmax':
            wt = np.where(WM > 0, wt / np.where(WM > 0, WM, 1.0), 0.0)
        elif weight_rule == 'kish':
            wt = np.minimum(1.0, np.where(W2 > 0, wt * W1 / np.where(W2 > 0, W2, 1.0), 0.0))
        elif weight_rule == 'kish_uncapped':
            wt = np.where(W2 > 0, wt * W1 / np.where(W2 > 0, W2, 1.0), 0.0)
        lik = omg * s[rows, :, y[:, t]][:, :, None] + gk
        lik = np.where(wt[:, None, None] == 1.0, lik, lik ** wt[:, None, None])
        new = pi * lik
        tot = new.sum((1, 2), keepdims=True)
        new = np.where(tot > 0, new / np.where(tot > 0, tot, 1.0), pi)
        if share:
            W += wt
            al = (wt / (1.0 + W))[:, None, None]  # wt is eta here; the prior counts as one row
            new = (1 - al) * new + al / (J * I)
        pi = np.where((wt > 0)[:, None, None], new, pi)
    if return_state:
        return q, mb, mg, pi
    return q, mb, mg


def lean(s, b, y, w):
    """(a): the pool-level Brier lean between pooled shares s and pooled naive Bayes b, pre-target."""
    S, T, K = s.shape
    A = np.zeros(S); B = np.zeros(S)
    out = np.full((S, T, K), np.nan); la = np.zeros((S, T))
    oh = np.eye(K)
    for t in range(T):
        st, bt = s[:, t], b[:, t]
        ok = np.isfinite(st).all(-1) & np.isfinite(bt).all(-1)
        a = np.clip(np.where(B > 0, A / np.where(B > 0, B, 1.0), 0.0), 0.0, 1.0)
        p = st + a[:, None] * (bt - st)
        p = np.where(ok[:, None], p, np.where(np.isfinite(st).all(-1)[:, None], st, np.nan))
        out[:, t] = p; la[:, t] = a
        d = np.where(ok[:, None], bt - st, 0.0); r = np.where(ok[:, None], oh[y[:, t]] - st, 0.0)
        A += w[:, t] * (d * r).sum(-1); B += w[:, t] * (d * d).sum(-1)
    return out, la


def calibrate_multi(zs, y, w, betas=BETAS, gammas=GAMMAS):
    """The same mixture over several pooled forecasts at once: experts (source, beta, gamma).
    A source that does not read on a row (NaN) is given the first source's forecast there."""
    S, T, K = zs[0].shape
    M, J, I = len(zs), len(betas), len(gammas)
    n = M * J * I
    pi = np.full((S, M, J, I), 1.0 / n)
    W1 = np.zeros(S); W2 = np.zeros(S); N = np.zeros(S)
    q = np.full((S, T, K), np.nan); src = np.full((S, T, M), np.nan)
    rows = np.arange(S)
    omg = (1.0 - gammas)[None, None, None, :]; gk = (gammas / K)[None, None, None, :]
    for t in range(T):
        ok = np.isfinite(zs[0][:, t, :]).all(-1)
        base = np.where(ok[:, None], zs[0][:, t, :], 1.0 / K)
        s = np.stack([powers(np.where(np.isfinite(z[:, t, :]).all(-1)[:, None], z[:, t, :], base), betas) for z in zs], axis=1)  # S, M, J, K
        a = (pi * omg).sum(-1)  # S, M, J
        b = (pi * gk).sum((1, 2, 3))
        qt = (a[..., None] * s).sum((1, 2)) + b[:, None]
        q[ok, t, :] = qt[ok]
        src[:, t, :] = pi.sum((2, 3))
        wt = np.where(ok, w[:, t], 0.0)
        W1 += wt; W2 += wt * wt
        eta = np.minimum(1.0, np.where(W2 > 0, wt * W1 / np.where(W2 > 0, W2, 1.0), 0.0))
        lik = omg * s[rows, :, :, y[:, t]][..., None] + gk
        lik = np.where(eta[:, None, None, None] == 1.0, lik, lik ** eta[:, None, None, None])
        new = pi * lik
        tot = new.sum((1, 2, 3), keepdims=True)
        new = np.where(tot > 0, new / np.where(tot > 0, tot, 1.0), pi)
        N += eta
        al = (eta / (1.0 + N))[:, None, None, None]
        new = (1 - al) * new + al / n
        pi = np.where((eta > 0)[:, None, None, None], new, pi)
    return q, src
