"""Shared loaders and fits for the calibration scratch."""
import glob
import os
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
M = 10
TINY = 1e-12


def load(stream, wrapper, base):
    (path,) = glob.glob(f"{D}/{stream}__{wrapper}__{base}__k*_r*_s*.f32")
    k, r, s = map(int, re.search(r"k(\d+)_r(\d+)_s(\d+)", path).groups())
    a = np.fromfile(path, dtype="<f4").astype(np.float64).reshape(s, r, 2 + k + M * (k + 1))
    y = a[:, :, 0].astype(int)
    w = a[:, :, 1]
    emitted = a[:, :, 2 : 2 + k]
    mem = a[:, :, 2 + k :].reshape(s, r, M, k + 1)
    return dict(k=k, rows=r, seeds=s, y=y, w=w, emitted=emitted, mp=mem[..., :k], vote=mem[..., k])


def pool(d):
    """The wrapper's linear pool rebuilt from the members: vote-weighted, uniform where no vote."""
    mp, vote = d["mp"], d["vote"]
    ok = np.isfinite(mp).all(-1)
    v = np.where(ok, vote, 0.0)
    tot = v.sum(-1)
    u = ok.astype(float)
    use = np.where((tot > 0)[..., None], v, u)
    den = use.sum(-1)
    p = (np.nan_to_num(mp) * use[..., None]).sum(-2) / np.where(den > 0, den, 1.0)[..., None]
    p[den == 0] = np.nan
    return p, np.where(tot > 0, tot, 0.0)


def ll_rows(q, y):
    """Per-row log loss of forecast q (.., k) for class y, NaN rows scored at ln k."""
    k = q.shape[-1]
    py = np.take_along_axis(q, y[..., None], -1)[..., 0]
    out = -np.log(np.clip(py, 1e-15, 1.0))
    return np.where(np.isfinite(py), out, np.log(k))


def score(q, y, w=None, start=500):
    """Mean log loss, its se over seeds, mean confidence, accuracy over rows >= start."""
    l = ll_rows(q, y)[:, start:]
    ww = np.ones_like(l) if w is None else w[:, start:]
    per = (l * ww).sum(1) / ww.sum(1)
    qq = np.nan_to_num(q[:, start:], nan=1.0 / q.shape[-1])
    conf = ((qq.max(-1)) * ww).sum(1) / ww.sum(1)
    acc = ((qq.argmax(-1) == y[:, start:]) * ww).sum(1) / ww.sum(1)
    return per, conf, acc


def fmt(per):
    return f"{per.mean():.4f}"


def softmax_fit(z, y, w, bias):
    """Hindsight fit of softmax(beta z + b) by weighted log loss; z (n, k), returns (beta, b)."""
    n, k = z.shape
    oh = np.eye(k)[y]

    def f(t):
        beta = t[0]
        b = np.concatenate([t[1:], [0.0]]) if bias else np.zeros(k)
        lp = log_softmax(beta * z + b, axis=1)
        q = np.exp(lp)
        loss = -(w * (lp * oh).sum(1)).sum()
        r = (q - oh) * w[:, None]
        g = [(r * z).sum()]
        if bias:
            g += list(r.sum(0)[:-1])
        return loss, np.array(g)

    t0 = np.zeros(k if bias else 1)
    t0[0] = 1.0
    res = minimize(f, t0, jac=True, method="BFGS")
    beta = res.x[0]
    b = np.concatenate([res.x[1:], [0.0]]) if bias else np.zeros(k)
    return beta, b


def apply(z, beta, b):
    return np.exp(log_softmax(beta * z + b, axis=-1))
