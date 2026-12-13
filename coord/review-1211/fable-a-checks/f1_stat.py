"""F1: the out-of-sample variance ratio V = E_x[x' A^-1 G2 A^-1 x] for weighted LS,
against (a) today's r = k/n_kish, (b) cand2 r/(1-r-1/n), (c) cand1 second order with S3,
(d) the deterministic equivalent (DE). MC is the truth. No intercept, Gaussian features."""
import numpy as np
from scipy.optimize import brentq
rng = np.random.default_rng(7)

def de(w, k):
    w = np.asarray(w, float)
    if (w > 0).sum() <= k:
        return np.inf
    f = lambda lt: np.sum(w * np.exp(lt) / (1 + w * np.exp(lt))) - k
    tau = np.exp(brentq(f, -60, 60))
    return tau * np.sum(w**2 / (1 + w * tau) ** 2) / np.sum(w / (1 + w * tau) ** 2)

def mc(w, k, reps=3000):
    w = np.asarray(w, float); n = len(w); out = []
    for _ in range(reps):
        X = rng.standard_normal((n, k))
        A = (X * w[:, None]).T @ X
        G2 = (X * (w**2)[:, None]).T @ X
        Ai = np.linalg.inv(A)
        out.append(np.trace(Ai @ G2 @ Ai))
    out = np.array(out)
    return np.mean(out), np.median(out)

def stats(w, k):
    w = np.asarray(w, float)
    W, Q, S3 = w.sum(), (w**2).sum(), (w**3).sum()
    n = W * W / Q; r = k / n
    c = 3 - 2 * S3 * W / Q**2
    d1 = 1 - c * r - c / n
    d2 = 1 - r - 1 / n
    return n, r, (r / d2 if d2 > 0 else np.inf), (r / d1 if d1 > 0 else np.inf), c

def row(name, w, k, reps=3000):
    n, r, c2, c1, c = stats(w, k)
    m, med = mc(w, k, reps)
    print(f"{name:34s} k={k:3d} n_kish={n:7.2f} today={r:6.3f} cand2={c2:7.3f} cand1={c1:7.3f} (c={c:6.2f}) DE={de(w,k):7.3f} MC mean={m:7.3f} med={med:7.3f}")


if __name__ == "__main__":
    k = 10
    for n in (12, 13, 16, 21, 30, 60):
        row(f"equal n={n}", np.ones(n), k)
    for H, n in ((500, 21), (30, 30), (30, 60), (30, 2000), (10, 2000), (7, 2000), (5, 2000), (4, 2000)):
        lam = 0.5 ** (1 / H)
        row(f"EW H={H} rows={n}", lam ** np.arange(n)[::-1], k)
    for s in (1.0, 2.0):
        row(f"lognormal sd={s} n=40", np.exp(s * rng.standard_normal(40)), k)
        row(f"lognormal sd={s} n=200", np.exp(s * rng.standard_normal(200)), k)
    row("two block 30x1 + 30x0.05", np.r_[np.ones(30), 0.05 * np.ones(30)], k)
    row("two block 15x1 + 200x0.05", np.r_[np.ones(15), 0.05 * np.ones(200)], k)
    row("one heavy: 400x1 + 1x20", np.r_[np.ones(400), 20.0], k)
    row("heavy few: 400x1 + 5x20", np.r_[np.ones(400), 20.0 * np.ones(5)], k)
    row("pareto a=1.5 n=100", (rng.pareto(1.5, 100) + 1), k)
    row("pareto a=1.5 n=400", (rng.pareto(1.5, 400) + 1), k)
