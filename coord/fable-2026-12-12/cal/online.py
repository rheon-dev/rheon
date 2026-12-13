"""Online, strictly pre-target calibrators of a pooled forecast z (S, T, K); vectorised over seeds."""
import numpy as np
from scipy.special import log_softmax, logsumexp


def grid(lo=-2.0, hi=6.0, per_octave=2, zero=True):
    g = 2.0 ** np.arange(lo, hi + 1e-9, 1.0 / per_octave)
    return np.concatenate([[0.0], g]) if zero else g


def mixture(z, y, w, betas, share=None, discount=1.0, raw_expert=False, leader=False, prior=None):
    """Bayes mixture over temperatures `betas` of softmax(beta z): the forecast for row t uses the
    cumulative weighted log losses of rows before t. `share`: 'inv_t' mixes a w_t / W_t share of
    the posterior back to the prior after each row (fixed share at a decreasing rate).
    Returns q (S, T, K) and the posterior-mean beta (S, T)."""
    S, T, K = z.shape
    J = len(betas)
    nexp = J + int(raw_expert)
    logp = np.full((S, nexp), -np.log(nexp)) if prior is None else np.tile(np.log(prior), (S, 1))
    logprior = logp.copy()
    W = np.zeros(S)
    q = np.full((S, T, K), np.nan)
    bm = np.full((S, T), np.nan)
    rows = np.arange(S)
    for t in range(T):
        zt = z[:, t, :]
        ok = np.isfinite(zt).all(-1)
        zz = np.where(ok[:, None], zt, 1.0 / K)
        lq = log_softmax(betas[None, :, None] * zz[:, None, :], axis=-1)  # S, J, K
        if raw_expert:
            lraw = np.log(np.clip(zz, 1e-300, 1.0))[:, None, :]
            lq = np.concatenate([lq, lraw], axis=1)
        if leader:
            j = logp.argmax(1)
            lmix = lq[rows, j, :]
        else:
            lmix = logsumexp(logp[:, :, None] + lq, axis=1)
        qt = np.exp(lmix)
        q[ok, t, :] = qt[ok]
        bm[:, t] = (np.exp(logp[:, :J]) * betas[None, :]).sum(1) / np.exp(logp[:, :J]).sum(1)
        wt = np.where(ok, w[:, t], 0.0)
        ly = lq[rows, :, y[:, t]]  # S, nexp: log prob of the realised class under each expert
        ly = np.maximum(ly, -745.0)
        logp = discount * logp + wt[:, None] * ly
        logp -= logsumexp(logp, axis=1, keepdims=True)
        if share == "inv_t":
            W += wt
            a = np.where(W > 0, wt / np.where(W > 0, W, 1.0), 0.0)[:, None]
            a = np.clip(a, 0.0, 1.0)
            with np.errstate(divide="ignore"):
                logp = np.logaddexp(np.log1p(-a * (1 - 1e-16)) + logp, np.log(a) + logprior)
    return q, bm


def recursive_newton(z, y, w, discount=1.0):
    """One-temperature recursive Newton on the log loss: beta <- beta - g / H, H the accumulated
    curvature; emits the raw pool until the fit is identified (the pool has been both right and
    wrong, so the leader is finite) and H > 0."""
    S, T, K = z.shape
    beta = np.zeros(S)
    H = np.zeros(S)
    lo = np.zeros(S)  # sum w (z_y - mean_k z): > 0 needed
    hi = np.zeros(S)  # sum w (max z - z_y): > 0 needed
    q = np.full((S, T, K), np.nan)
    bt = np.full((S, T), np.nan)
    rows = np.arange(S)
    for t in range(T):
        zt = z[:, t, :]
        ok = np.isfinite(zt).all(-1)
        zz = np.where(ok[:, None], zt, 1.0 / K)
        ident = (lo > 0) & (hi > 0) & (H > 0) & (beta > 0)
        qc = np.exp(log_softmax(beta[:, None] * zz, axis=-1))
        qt = np.where(ident[:, None], qc, zz)
        q[ok, t, :] = qt[ok]
        bt[:, t] = np.where(ident, beta, np.nan)
        wt = np.where(ok, w[:, t], 0.0)
        zy = zz[rows, y[:, t]]
        ez = (qc * zz).sum(-1)
        var = (qc * zz * zz).sum(-1) - ez * ez
        g = wt * (ez - zy)
        H = discount * H + wt * var
        lo = discount * lo + wt * (zy - zz.mean(-1))
        hi = discount * hi + wt * (zz.max(-1) - zy)
        step = np.where(H > 0, g / np.where(H > 0, H, 1.0), 0.0)
        beta = np.clip(beta - step, 0.0, 1e3)
    return q, bt


def leader_exact(z, y, w, every=1):
    """The exact leader: beta_t = argmin of the weighted log loss over rows before t (Newton from
    the last fit); the raw pool until that minimum is finite and positive."""
    S, T, K = z.shape
    q = np.full((S, T, K), np.nan)
    bt = np.full((S, T), np.nan)
    for s in range(S):
        beta = 1.0
        zs, ys, ws = np.nan_to_num(z[s], nan=1.0 / K), y[s], np.where(np.isfinite(z[s]).all(-1), w[s], 0.0)
        zy = zs[np.arange(T), ys]
        lo = np.cumsum(ws * (zy - zs.mean(-1)))
        hi = np.cumsum(ws * (zs.max(-1) - zy))
        fitted = False
        for t in range(T):
            if t > 0 and lo[t - 1] > 0 and hi[t - 1] > 0:
                if (t % every) == 0 or not fitted:
                    Z, Wt, ZY = zs[:t], ws[:t], zy[:t]
                    for _ in range(50):
                        lq = log_softmax(beta * Z, axis=-1)
                        qq = np.exp(lq)
                        ez = (qq * Z).sum(-1)
                        g = (Wt * (ez - ZY)).sum()
                        h = (Wt * ((qq * Z * Z).sum(-1) - ez * ez)).sum()
                        if h <= 0:
                            break
                        d = g / h
                        beta = min(max(beta - d, 1e-6), 1e3)
                        if abs(d) < 1e-10 * max(1.0, beta):
                            break
                    fitted = True
                qt = np.exp(log_softmax(beta * zs[t]))
                bt[s, t] = beta
            else:
                qt = zs[t]
            if np.isfinite(z[s, t]).all():
                q[s, t] = qt
    return q, bt
