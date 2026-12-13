"""The two-parameter mixture: experts (beta_j, gamma_i), forecast (1 - gamma) softmax(beta z) + gamma / K,
posterior weights kept in the linear domain, a w_t / W_t share returned to the prior after each row."""
import numpy as np
from scipy.special import softmax

def betas_default(lo=-2.0, hi=6.0, per_octave=2):
    return 2.0 ** np.arange(lo, hi + 1e-9, 1.0 / per_octave)

def gammas_default(lo=-6, hi=-1):
    return np.concatenate([[0.0], 2.0 ** np.arange(lo, hi + 1e-9, 1.0)])

def mix2(z, y, w, betas=None, gammas=None, share=True, share_rule='w/W', uniform_expert=True, transform=None, raw_expert=False, discount=None):
    """Returns q (S, T, K), and the posterior means of beta and gamma (S, T)."""
    betas = betas_default() if betas is None else betas
    gammas = gammas_default() if gammas is None else gammas
    S, T, K = z.shape
    J, I = len(betas), len(gammas)
    n = J * I + int(uniform_expert) + int(raw_expert)
    pi = np.full((S, n), 1.0 / n)
    prior = pi.copy()
    W = np.zeros(S)
    q = np.full((S, T, K), np.nan)
    mb = np.full((S, T), np.nan); mg = np.full((S, T), np.nan)
    rows = np.arange(S)
    one_m_g = (1.0 - gammas)[None, None, :]
    g_k = (gammas / K)[None, None, :]
    for t in range(T):
        zt = z[:, t, :]
        ok = np.isfinite(zt).all(-1)
        zz = np.where(ok[:, None], zt, 1.0 / K)
        feat = zz if transform is None else transform(zz)
        s = softmax(betas[None, :, None] * feat[:, None, :], axis=-1)  # S, J, K
        pij = pi[:, : J * I].reshape(S, J, I)
        a = (pij * one_m_g).sum(-1)  # S, J
        b = (pij * g_k).sum((1, 2))  # S
        qt = (a[:, :, None] * s).sum(1) + b[:, None]
        extra = J * I
        if uniform_expert:
            qt = qt + pi[:, extra, None] / K
            extra += 1
        if raw_expert:
            qt = qt + pi[:, extra, None] * zz
        q[ok, t, :] = qt[ok]
        mb[:, t] = (pij.sum(-1) * betas[None, :]).sum(1) / np.maximum(pij.sum((1, 2)), 1e-300)
        mg[:, t] = (pij.sum(1) * gammas[None, :]).sum(1) / np.maximum(pij.sum((1, 2)), 1e-300)
        wt = np.where(ok, w[:, t], 0.0)
        sy = s[rows, :, y[:, t]]  # S, J
        lik = (one_m_g[0] * sy[:, :, None] + g_k[0]).reshape(S, J * I)
        cols = [lik]
        if uniform_expert:
            cols.append(np.full((S, 1), 1.0 / K))
        if raw_expert:
            cols.append(np.maximum(zz[rows, y[:, t]], 1e-300)[:, None])
        lik = np.concatenate(cols, axis=1)
        lik = np.where(wt[:, None] == 1.0, lik, lik ** wt[:, None])
        if discount is not None:
            pi = pi ** discount
        new = pi * lik
        tot = new.sum(1, keepdims=True)
        new = np.where(tot > 0, new / np.where(tot > 0, tot, 1.0), pi)
        if share:
            W += wt
            if share_rule == 'w/W':
                al = np.where(W > 0, wt / np.where(W > 0, W, 1.0), 0.0)[:, None]
            elif share_rule == 'w/(W+w)':
                al = np.where(W > 0, wt / np.where(W > 0, W + wt, 1.0), 0.0)[:, None]
            else:
                al = np.where(W > 0, 0.5 * wt / np.where(W > 0, W, 1.0), 0.0)[:, None]
            new = (1 - al) * new + al * prior
        pi = new
    return q, mb, mg

def histbin(z, y, w, B=20, discount=1.0):
    """Binary only: decayed histogram binning of the pooled p1 with a half-count Jeffreys prior per bin."""
    S, T, K = z.shape
    cw = np.zeros((S, B)); cs = np.zeros((S, B))
    q = np.full((S, T, K), np.nan)
    rows = np.arange(S)
    for t in range(T):
        p1 = z[:, t, 1]; ok = np.isfinite(p1)
        b = np.clip((np.nan_to_num(p1, nan=0.5) * B).astype(int), 0, B - 1)
        q1 = (cs[rows, b] + 0.5) / (cw[rows, b] + 1.0)
        q[ok, t, 1] = q1[ok]; q[ok, t, 0] = 1 - q1[ok]
        wt = np.where(ok, w[:, t], 0.0)
        cw *= discount; cs *= discount
        cw[rows, b] += wt; cs[rows, b] += wt * y[:, t]
    return q
