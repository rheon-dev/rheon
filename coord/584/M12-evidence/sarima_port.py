"""A numpy port of rheon-core's sarima estimator at 3d174eac1 (sarima/est.rs,
sarima/transform.rs), for the M12 review: the transforms, the conditional
recursion's rings and signals, the start's gate quantities, and the per-row
recursive-prediction-error step (`Run::slot`). No regressors, no missing slots
(where the signals' psi is the exact gradient, est.rs:531).

The start's optimum is found by scipy (L-BFGS on the same concentrated
conditional likelihood in the same unconstrained coordinates), not by the
port of garch's projected Newton, so "replica" numbers are the gate's
quantities at the optimum, not the Rust build's bits.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

BOUND_MARGIN = 1e-3
MAX_SE = 0.1
RETRY_GROWTH = 1.5


def constrain(u, ar):
    """transform.rs constrain_into: coefficients and Jacobian d coef_i / d u_m."""
    n = len(u)
    sign = -1.0 if ar else 1.0
    y = np.zeros(n)
    dy = np.zeros((n, n))
    for k in range(n):
        s = np.sqrt(1.0 + u[k] * u[k])
        r = u[k] / s
        dr = 1.0 / (s * s * s)
        ny = y.copy()
        ndy = dy.copy()
        for i in range(k):
            j = k - i - 1
            ny[i] = y[i] + r * y[j]
            ndy[i, :] = dy[i, :] + r * dy[j, :]
            ndy[i, k] += dr * y[j]
        ny[k] = r
        ndy[k, :] = 0.0
        ndy[k, k] = dr
        y, dy = ny, ndy
    return sign * y, sign * dy


class Shape:
    def __init__(self, p, q, sp, sq, s, stationary=True, invertible=True):
        self.p, self.q, self.sp, self.sq, self.s = p, q, sp, sq, s
        self.stationary, self.invertible = stationary, invertible

    @property
    def n(self):
        return self.p + self.q + self.sp + self.sq

    @property
    def lags(self):
        return max(self.p + self.s * self.sp, self.q + self.s * self.sq, 1)

    def blocks(self):
        return [
            (self.p, True if self.stationary else None),
            (self.q, False if self.invertible else None),
            (self.sp, True if self.stationary else None),
            (self.sq, False if self.invertible else None),
        ]

    def params(self, x):
        n = self.n
        par = np.array(x, dtype=float)
        jac = np.zeros((n, n))
        at = 0
        for ln, form in self.blocks():
            if form is not None and ln > 0:
                y, dy = constrain(x[at : at + ln], form)
                par[at : at + ln] = y
                jac[at : at + ln, at : at + ln] = dy
            else:
                for i in range(at, at + ln):
                    jac[i, i] = 1.0
            at += ln
        return par, jac

    def on_bound(self, x):
        at = 0
        hit = False
        for ln, on in [
            (self.p, self.stationary),
            (self.q, self.invertible),
            (self.sp, self.stationary),
            (self.sq, self.invertible),
        ]:
            if on:
                u = np.asarray(x[at : at + ln])
                r = u / np.sqrt(1.0 + u * u)
                if np.any(np.abs(r) >= 1.0 - BOUND_MARGIN):
                    hit = True
            at += ln
        return hit


def lag_poly(coefs, step, sign):
    out = np.zeros(len(coefs) * step + 1)
    out[0] = 1.0
    for i, c in enumerate(coefs):
        out[(i + 1) * step] = sign * c
    return out


class Polys:
    def __init__(self, shape, par):
        p, q, sp = shape.p, shape.q, shape.sp
        s = max(shape.s, 1)
        self.phi = lag_poly(par[:p], 1, -1.0)
        self.theta = lag_poly(par[p : p + q], 1, 1.0)
        self.sphi = lag_poly(par[p + q : p + q + sp], s, -1.0)
        self.stheta = lag_poly(par[p + q + sp :], s, 1.0)
        self.a = np.convolve(self.phi, self.sphi)
        self.c = np.convolve(self.theta, self.stheta)


class Rings:
    """est.rs Rings: each signal's last L values, newest last (index -lag)."""

    def __init__(self, shape):
        L = shape.lags
        self.L = L
        self.z = np.zeros(L)
        self.e = np.zeros(L)
        self.u = np.zeros(L)
        self.v = np.zeros(L)
        self.r = np.zeros(L)
        self.g = np.zeros(L)

    def copy(self):
        o = Rings.__new__(Rings)
        o.L = self.L
        for k in "zeuvrg":
            setattr(o, k, getattr(self, k).copy())
        return o

    @staticmethod
    def _apply(poly, ring, now):
        acc = poly[0] * now
        for i in range(1, len(poly)):
            if poly[i] != 0.0:
                acc += poly[i] * ring[-i]
        return acc

    @staticmethod
    def _over_c(c, x, ring):
        acc = x
        for j in range(1, len(c)):
            if c[j] != 0.0:
                acc -= c[j] * ring[-j]
        return acc

    def z_hat(self, pol):
        acc = 0.0
        for i in range(1, len(pol.a)):
            if pol.a[i] != 0.0:
                acc -= pol.a[i] * self.z[-i]
        for j in range(1, len(pol.c)):
            if pol.c[j] != 0.0:
                acc += pol.c[j] * self.e[-j]
        return acc

    def psi(self, shape):
        s = max(shape.s, 1)
        out = [self.u[-i] for i in range(1, shape.p + 1)]
        out += [self.r[-j] for j in range(1, shape.q + 1)]
        out += [self.v[-s * i] for i in range(1, shape.sp + 1)]
        out += [self.g[-s * j] for j in range(1, shape.sq + 1)]
        return np.array(out)

    def keep(self, pol, z, e):
        u = self._over_c(pol.c, self._apply(pol.sphi, self.z, z), self.u)
        v = self._over_c(pol.c, self._apply(pol.phi, self.z, z), self.v)
        r = self._over_c(pol.c, self._apply(pol.stheta, self.e, e), self.r)
        g = self._over_c(pol.c, self._apply(pol.theta, self.e, e), self.g)
        for name, val in (("z", z), ("e", e), ("u", u), ("v", v), ("r", r), ("g", g)):
            ring = getattr(self, name)
            ring[:-1] = ring[1:]
            ring[-1] = val


def run_sums(shape, w, wt, par, grad=True):
    """est.rs run(): S, W, W2, g = sum w e psi, h = sum w psi psi', rings."""
    n = shape.n
    pol = Polys(shape, par)
    rings = Rings(shape)
    S = W = W2 = 0.0
    g = np.zeros(n)
    h = np.zeros((n, n))
    es = np.empty(len(w))
    for t in range(len(w)):
        z_hat = rings.z_hat(pol)
        e = w[t] - z_hat
        es[t] = e
        if grad:
            psi = rings.psi(shape)
            g += wt[t] * e * psi
            h += wt[t] * np.outer(psi, psi)
        S += wt[t] * e * e
        W += wt[t]
        W2 += wt[t] * wt[t]
        rings.keep(pol, z_hat + e, e)
    return S, W, W2, g, h, rings, es


def grid(shape):
    G = 0.55
    m = shape.n
    out = []
    if m <= 4:
        for code in range(3**m):
            c = code
            pt = []
            for _ in range(m):
                pt.append([0.0, -G, G][c % 3])
                c //= 3
            out.append(np.array(pt))
    else:
        out.append(np.zeros(m))
        for i in range(m):
            for v in (-G, G):
                a = np.zeros(m)
                a[i] = v
                out.append(a)
    return out


def fit(shape, w, wt, bound=MAX_SE):
    """The start's fit and its gate quantities at the optimum (scipy finds it).
    Returns (accepted: dict | None, why: str, info: dict)."""

    def negll(x):
        par, _ = shape.params(x)
        with np.errstate(all="ignore"):
            S, W, *_ = run_sums(shape, w, wt, par, grad=False)
        if not (np.isfinite(S) and S > 0 and W > 0):
            return 1e300
        return 0.5 * W * np.log(S / W)

    best = min(grid(shape), key=negll)
    res = minimize(negll, best, method="BFGS", options={"gtol": 1e-10, "maxiter": 500})
    x = res.x
    par, jac = shape.params(x)
    S, W, W2, g, h, rings, es = run_sums(shape, w, wt, par, grad=True)
    kish = W * W / W2
    sigma2 = S / W
    info = h / W / sigma2
    try:
        cov = np.linalg.inv(info)
        se = np.sqrt(np.diag(cov) / kish)
    except np.linalg.LinAlgError:
        se = np.full(shape.n, np.inf)
    d = es * es - sigma2
    rel = np.sqrt((wt * d * d).sum() / W / kish) / sigma2
    out = dict(x=x, par=par, se=se, rel=rel, kish=kish, sigma2=sigma2)
    if shape.on_bound(x):
        return None, "on_bound", out
    if not (np.all(np.isfinite(se)) and np.all(se <= bound) and np.isfinite(rel) and rel <= bound):
        return None, "not_identified", out
    acc = dict(x=x.copy(), sigma2=sigma2, v=W, rm=jac.T @ (h / W) @ jac, rings=rings)
    return acc, "accepted", out


class RunState:
    """est.rs Run: the estimator after its start."""

    def __init__(self, shape, acc):
        self.shape = shape
        self.x = acc["x"].copy()
        self.sigma2 = acc["sigma2"]
        self.v = acc["v"]
        self.rm = acc["rm"].copy()
        self.rings = acc["rings"].copy()

    def slot(self, w, weight=1.0):
        """Run::slot for an observed row: returns w_hat (before the update)."""
        shape = self.shape
        par, jac = shape.params(self.x)
        pol = Polys(shape, par)
        w_hat = self.rings.z_hat(pol)
        if not np.isfinite(w_hat):
            # est.rs:999-1002: not learned; pass(None) keeps z = z_hat, e = 0
            self.rings.keep(pol, w_hat, 0.0)
            return w_hat
        e = w - w_hat
        psi = self.rings.psi(shape)
        pu = jac.T @ psi
        self.v += weight
        a = weight / self.v
        self.rm += a * (np.outer(pu, pu) - self.rm)
        try:
            L = np.linalg.cholesky(self.rm)
            step = np.linalg.solve(L.T, np.linalg.solve(L, pu * e))
            self.x = self.x + a * step
        except np.linalg.LinAlgError:
            pass
        self.sigma2 += a * (e * e - self.sigma2)
        par, jac = shape.params(self.x)
        pol = Polys(shape, par)
        z_hat = self.rings.z_hat(pol)
        self.rings.keep(pol, w, w - z_hat)
        return w_hat

    def params(self):
        return self.shape.params(self.x)[0]


def stream(shape, w, bound=MAX_SE, floor=None, wt=None):
    """Est::buffer then Run::slot over the differenced series `w`: returns
    (run or None, opened_at, list of (kish, why, info) per fit tried, preds)."""
    n = len(w)
    wt = np.ones(n) if wt is None else wt
    floor = shape.n + 1 if floor is None else floor
    next_try = 0.0
    sw = sw2 = 0.0
    run = None
    tries = []
    preds = np.full(n, np.nan)
    opened = None
    for t in range(n):
        if run is not None:
            preds[t] = run.slot(w[t], wt[t])
            continue
        sw += wt[t]
        sw2 += wt[t] * wt[t]
        kish = sw * sw / sw2
        if not (kish > floor and kish >= next_try):
            continue
        acc, why, info = fit(shape, w[: t + 1], wt[: t + 1], bound)
        tries.append((t + 1, why, info))
        if acc is not None:
            run = RunState(shape, acc)
            opened = t + 1
        else:
            next_try = kish * RETRY_GROWTH
    return run, opened, tries, preds


def simulate(phi, theta, sphi, stheta, s, n, seed, burn=500, sigma=1.0):
    a = np.convolve(lag_poly(phi, 1, -1.0), lag_poly(sphi, max(s, 1), -1.0))
    c = np.convolve(lag_poly(theta, 1, 1.0), lag_poly(stheta, max(s, 1), 1.0))
    rng = np.random.default_rng(seed)
    e = sigma * rng.standard_normal(n + burn)
    u = np.zeros(n + burn)
    for t in range(n + burn):
        acc = sum(c[j] * e[t - j] for j in range(len(c)) if t >= j and c[j])
        acc -= sum(a[i] * u[t - i] for i in range(1, len(a)) if t >= i and a[i])
        u[t] = acc
    return u[burn:], e[burn:]
