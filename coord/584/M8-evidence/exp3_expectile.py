"""A numpy replica of expectile.rs's one pass and adaptive refit (no decay, ridge 1e-6), and where it commits at a tail level."""
import numpy as np

def exact(X, y, v, tau, ridge, b=None):
    n, p = X.shape
    V = v.sum()
    D = np.eye(p); D[0, 0] = 0
    if b is None:
        b = np.linalg.solve((X * (0.5 * v)[:, None]).T @ X + ridge * V * D, X.T @ (0.5 * v * y))
    for _ in range(200):
        a = np.where(y - X @ b > 0, tau, 1 - tau)
        c = v * a
        nb = np.linalg.solve((X * c[:, None]).T @ X + ridge * V * D, X.T @ (c * y))
        if np.array_equal(np.where(y - X @ nb > 0, tau, 1 - tau), a):
            return nb
        b = nb
    return b

class Exp:
    def __init__(self, p, tau, ridge=1e-6, adaptive=True, refit_rows=0, rule="coded"):
        self.p, self.tau, self.ridge = p, tau, ridge
        self.S = 0.0; self.G = np.zeros((p, p)); self.c = np.zeros(p); self.W = 0.0
        self.b = np.zeros(p); self.fitted = False
        self.adaptive, self.refit_rows, self.rule = adaptive, refit_rows, rule
        self.done = not (adaptive or refit_rows > 0)
        self.buf = []; self.tried = 0; self.commit_row = None; self.why = None
        self.D = np.eye(p); self.D[0, 0] = 0

    def step(self, x, y, w=1.0):
        pred = x @ self.b
        a = (self.tau if y - pred > 0 else 1 - self.tau) if self.fitted else 0.5
        self.W += w
        c = w * a
        self.S += c
        f = c / self.S
        self.G += f * (np.outer(x, x) - self.G)
        self.c += f * (x * y - self.c)
        try:
            self.b = np.linalg.solve(self.G + self.ridge * (self.W / self.S) * self.D, self.c)
            self.fitted = True
        except np.linalg.LinAlgError:
            pass
        if not self.done:
            self.buf.append((x.copy(), y, w))
            n = len(self.buf)
            if self.adaptive:
                nd = max(2 * self.p, 16) if self.tried == 0 else 2 * self.tried
                if n >= nd:
                    self.check(n)
            elif n >= self.refit_rows:
                self.commit(n, "count")
        return pred

    def arrays(self):
        return (np.array([r[0] for r in self.buf]), np.array([r[1] for r in self.buf]), np.array([r[2] for r in self.buf]))

    def commit(self, n, why, b=None):
        X, y, v = self.arrays()
        if b is None:
            b = exact(X, y, v, self.tau, self.ridge, self.b if self.fitted else None)
        a = v * np.where(y - X @ b > 0, self.tau, 1 - self.tau)
        self.S = a.sum(); self.G = (X * a[:, None]).T @ X / self.S; self.c = X.T @ (a * y) / self.S
        self.b = b; self.fitted = True; self.done = True; self.buf = []
        self.commit_row, self.why = n, why

    def check(self, n):
        X, y, v = self.arrays()
        b = exact(X, y, v, self.tau, self.ridge, self.b if self.fitted else None)
        c = v * np.where(y - X @ b > 0, self.tau, 1 - self.tau)
        H = (X * c[:, None]).T @ X + self.ridge * v.sum() * self.D
        h = np.minimum(c * np.einsum("ij,jk,ik->i", X, np.linalg.inv(H), X), 1.0)
        hmax, edf = h.max(), h.sum()
        kish = v.sum() ** 2 / (v ** 2).sum()
        if self.rule == "kish_c":
            kish = c.sum() ** 2 / (c ** 2).sum()
        primary = hmax <= 1 / 16 and kish >= 16 * edf
        bulk = 20 * (h > 1 / 32).sum() <= n and kish >= 16 * edf
        self.last = dict(n=n, hmax=hmax, edf=edf, kish=kish, above=int((y - X @ b > 0).sum()))
        if primary or bulk:
            return self.commit(n, "primary" if primary else "bulk", b)
        self.tried = n
        if getattr(self, "install", False):
            # the exact fit the check computed, its sums at its sides, kept while the buffer goes on filling
            self.S = c.sum(); self.G = (X * c[:, None]).T @ X / self.S; self.c = X.T @ (c * y) / self.S
            self.b = b; self.fitted = True

def one(tau, noise, N, seed, **kw):
    rng = np.random.default_rng(seed)
    p = 3
    X = np.column_stack([np.ones(N), rng.standard_normal((N, p - 1))])
    e = rng.standard_normal(N) if noise == "normal" else rng.exponential(1.0, N) if noise == "exp" else rng.standard_t(3, N)
    y = X @ np.array([1.0, 0.5, -0.5]) + e
    m = Exp(p, tau, **kw)
    for i in range(N):
        m.step(X[i], y[i])
    bb = exact(X, y, np.ones(N), tau, 1e-6)
    r = y - X @ bb
    yard = np.sqrt((r ** 2).mean()) * np.sqrt(p / N)
    return m.commit_row, m.why, np.abs(X @ (m.b - bb)).max() / yard, getattr(m, "last", {})

if __name__ == "__main__":
    N = 5000
    for tau in (0.5, 0.9, 0.99, 0.999):
        for noise in ("normal", "exp"):
            for label, kw in [("adaptive (coded)", dict()), ("refit_rows=200", dict(adaptive=False, refit_rows=200)),
                              ("no refit", dict(adaptive=False)), ("adaptive, Kish of v·a", dict(rule="kish_c"))]:
                res = [one(tau, noise, N, s, **kw) for s in range(12)]
                rows = [r[0] or 0 for r in res]; gaps = [r[2] for r in res]
                ab = [r[3].get("above", -1) for r in res]
                print(f"tau {tau:5} {noise:6s} {label:24s} commit median {int(np.median(rows)):5d} (min {min(rows)}, max {max(rows)}) "
                      f"{sorted(set(str(r[1]) for r in res))} rows above the fit at commit: median {int(np.median(ab))}  "
                      f"gap in yardsticks at {N}: median {np.median(gaps):.3f} max {max(gaps):.3f}", flush=True)
