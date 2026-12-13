"""A numpy replica of rheon-core glm.rs at 3d174eac1 (log and logit links):
Fisher step, waiting cap, target guard, refit, adaptive rule. Not the Rust build."""
import numpy as np
from scipy.optimize import brentq

ETA_CLIP = 30.0
H_CUT = 1 / 16
MIN_INIT = 16
PLATEAU = 1.15


def working(fam, eta, y, p=1.5):
    e = np.clip(eta, -ETA_CLIP, ETA_CLIP)
    if fam == "binomial":
        mu = 1 / (1 + np.exp(-e))
        v = mu * (1 - mu)
        return mu, v, e + (y - mu) / v, e
    mu = np.exp(e)
    if fam == "poisson":
        W = mu
    elif fam == "gamma":
        W = np.ones_like(mu)
    else:
        W = mu ** (2 - p)
    return mu, W, e + (y - mu) / mu, e


def dev(fam, y, mu, p=1.5):
    if fam == "poisson":
        t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
        return 2 * (t - (y - mu))
    if fam == "gamma":
        return 2 * (-np.log(y / mu) + (y - mu) / mu)
    if fam == "binomial":
        a = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
        b = np.where(y < 1, (1 - y) * np.log(np.where(y < 1, 1 - y, 1) / (1 - mu)), 0.0)
        return 2 * (a + b)
    a = np.where(y > 0, y ** (2 - p) / ((1 - p) * (2 - p)), 0.0)
    return 2 * (a - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))


def start_eta(fam, ybar):
    if fam == "binomial":
        m = min(max(ybar, 1e-12), 1 - 1e-12)
        return np.log(m / (1 - m))
    return np.log(max(ybar, 1e-12))


def batch_fit(fam, X, y, v, R, p=1.5, b0=None, iters=200):
    """Penalized IRLS with halving, as refit_fit (objective sum v d/2 + R/2 |b|^2)."""
    k = X.shape[1]
    b = np.zeros(k)
    if b0 is None:
        b[0] = np.clip(start_eta(fam, (v * y).sum() / v.sum()), -ETA_CLIP, ETA_CLIP)
    else:
        b = b0.copy()

    def F(b):
        mu = working(fam, X @ b, y, p)[0]
        return 0.5 * (v * dev(fam, y, mu, p)).sum() + 0.5 * R * b @ b

    f = F(b)
    for it in range(iters):
        mu, W, z, e = working(fam, X @ b, y, p)
        c = v * W
        g = X.T @ (c * (z - e)) - R * b
        H = (X * c[:, None]).T @ X + R * np.eye(k)
        d = np.linalg.solve(H, g)
        if np.abs(d).max() <= 4 * np.finfo(float).eps * (1 + np.abs(b).max()):
            return b, it + 1, True
        t = 1.0
        ok = False
        for _ in range(40):
            ft = F(b + t * d)
            if ft <= f:
                ok = True
                break
            t *= 0.5
        if not ok:
            return b, it + 1, True
        if f - ft <= 1e-14 * (1 + abs(f)) and np.abs(d).max() < 1e-9:
            return b + t * d, it + 1, True
        b = b + t * d
        f = ft
    return b, iters, False


def guard_root(eta, wq, p, ln_y):
    if not (wq > 0 and np.isfinite(wq)):
        return ln_y
    h = lambda u: u - eta - wq * np.exp(ln_y + (1 - p) * u) * (-np.expm1(u - ln_y))
    return brentq(h, eta, ln_y, xtol=1e-14, rtol=1e-14)


class Glm:
    def __init__(self, fam, k, R=1.0, lam=1.0, refit_rows=0, adaptive=True, max_step=np.inf,
                 cap_rows=None, p=1.5, rule="coded"):
        self.fam, self.k, self.R, self.lam, self.p = fam, k, R, lam, p
        self.G = np.zeros((k, k))
        self.b = np.zeros(k)
        self.refit_rows, self.adaptive, self.max_step = refit_rows, adaptive, max_step
        self.refits = adaptive or refit_rows > 0
        self.done = not self.refits
        self.buf = []
        self.tried, self.prev_kish = 0, 0.0
        nf = k - 1
        self.cap_rows = cap_rows or (256 * 1024) // (8 * (nf + 2))
        self.commit_row = None
        self.commit_why = None
        self.rule = rule
        self.guarded = 0
        self.vp = {"poisson": 1.0, "gamma": 2.0}.get(fam, p)

    def step(self, x, y, w=1.0):
        eta = x @ self.b
        mu, W, z, e = working(self.fam, eta, y, self.p)
        pred = mu
        if self.lam != 1.0:
            self.G *= self.lam
        c = w * W
        s = c * (z - e)
        self.G += c * np.outer(x, x)
        d = np.linalg.solve(self.G + self.R * np.eye(self.k), s * x)
        moved = x @ d
        waiting = not self.done
        cap = min(self.max_step, 1.0) if waiting else self.max_step
        scale = cap / abs(moved) if abs(moved) > cap else 1.0
        if self.fam != "binomial" and not waiting and y > mu:
            step = scale * moved
            if step > 1 - mu / y:
                ln_y = np.log(y)
                if e + step > ln_y:
                    qp = moved / s
                    q = qp / (1 - c * qp)
                    u = guard_root(e, w * q, self.vp, ln_y)
                    scale = (u - e) / moved
                    self.guarded += 1
        self.b = self.b + scale * d
        if not self.done:
            if self.lam != 1.0:
                for r in self.buf:
                    r[2] *= self.lam
            self.buf.append([x.copy(), y, w])
            n = len(self.buf)
            if self.adaptive:
                nd = min(max(2 * self.k, MIN_INIT), self.cap_rows) if self.tried == 0 else min(2 * self.tried, self.cap_rows)
                if n >= nd:
                    self.check(n)
            elif n >= self.refit_rows:
                self.commit(n, "count")
        return pred

    def arrays(self):
        X = np.array([r[0] for r in self.buf])
        y = np.array([r[1] for r in self.buf])
        v = np.array([r[2] for r in self.buf])
        return X, y, v

    def commit(self, n, why, b=None):
        X, y, v = self.arrays()
        if b is None:
            b, _, _ = batch_fit(self.fam, X, y, v, self.R, self.p)
        mu, W, z, e = working(self.fam, X @ b, y, self.p)
        self.G = (X * (v * W)[:, None]).T @ X
        self.b = b
        self.done = True
        self.buf = []
        self.commit_row, self.commit_why = n, why

    def check(self, n):
        X, y, v = self.arrays()
        if n >= self.cap_rows:
            return self.commit(n, "cap")
        b, _, conv = batch_fit(self.fam, X, y, v, self.R, self.p)
        mu, W, z, e = working(self.fam, X @ b, y, self.p)
        c = v * W
        G = (X * c[:, None]).T @ X
        P = np.linalg.inv(G + self.R * np.eye(self.k))
        h = np.minimum(c * np.einsum("ij,jk,ik->i", X, P, X), 1.0)
        hmax, edf = h.max(), h.sum()
        hi = h > 0.5 * H_CUT
        Gb = (X[~hi] * c[~hi][:, None]).T @ X[~hi]
        edf_alone = self.k - self.R * np.trace(np.linalg.inv(Gb + self.R * np.eye(self.k)))
        kish = v.sum() ** 2 / (v ** 2).sum()
        primary = hmax <= H_CUT and kish >= 16 * edf
        bulk = 20 * hi.sum() <= n and kish >= 16 * edf and 2 * edf_alone >= edf
        plateau = self.tried > 0 and self.prev_kish > 0 and kish <= PLATEAU * self.prev_kish
        self.last = dict(n=n, hmax=hmax, edf=edf, kish=kish, edf_alone=edf_alone, primary=primary, bulk=bulk, plateau=plateau)
        ok = primary or bulk or plateau
        if self.rule == "data":
            # the ridge as k pseudo-rows: each coefficient's share held by the penalty at most 1/16
            prior = self.R * np.diag(P)
            ok = (ok and prior.max() <= H_CUT) or plateau
            self.last["prior"] = prior.max()
        if not ok:
            self.tried, self.prev_kish = n, kish
            if getattr(self, "install", False):
                # the fit the check just computed, kept while the buffer goes on filling
                self.G, self.b = G.copy(), b.copy()
            return
        self.commit(n, "primary" if primary else "bulk" if bulk else "plateau", b)
