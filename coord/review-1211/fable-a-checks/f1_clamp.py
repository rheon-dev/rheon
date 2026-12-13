import numpy as np
from f1_stat import de, mc, stats
rng = np.random.default_rng(12)
k = 10
rows = []
def cl(w):
    w = np.asarray(w, float); W, Q, S3 = w.sum(), (w**2).sum(), (w**3).sum()
    n = W*W/Q; r = k/n; c = min(1.0, max(1/3, 3 - 2*S3*W/Q**2)); d = 1 - c*r - c/n
    return (r/d if d > 0 else np.inf), n, c
for trial in range(12000):
    kind = rng.integers(0, 4)
    if kind == 0:
        w = np.r_[np.ones(rng.integers(1, 40)), np.full(rng.integers(1, 600), 10 ** rng.uniform(-3, 0))]
    elif kind == 1:
        w = np.r_[np.ones(rng.integers(1, 30)), np.full(rng.integers(1, 100), 10 ** rng.uniform(-2, 0)), np.full(rng.integers(1, 600), 10 ** rng.uniform(-4, -1))]
    elif kind == 2:
        H = 10 ** rng.uniform(0.5, 2.5); n = rng.integers(12, 300); lam = 0.5 ** (1 / H)
        w = lam ** np.arange(n)[::-1].astype(float); cut = rng.integers(1, n); w[:cut] *= 10 ** rng.uniform(-3, 0)
    else:
        H = 10 ** rng.uniform(0.7, 2.5); n = rng.integers(12, 400); lam = 0.5 ** (1 / H)
        w = lam ** np.arange(n)[::-1] * (rng.pareto(rng.uniform(1.1, 3), n) + 1)
    w = w[w > 1e-12 * w.max()]
    d = de(w, k)
    if not np.isfinite(d) or not (0.4 < d < 4): continue
    v, n, c = cl(w)
    rows.append((v/d if np.isfinite(v) else 99, d, v, n, c, kind, w))
a = np.array([t[0] for t in rows])
print(len(rows), f"clamped cand1 / DE: min {a.min():.3f} 1% {np.quantile(a,.01):.3f} 10% {np.quantile(a,.1):.3f} med {np.median(a):.3f} 90% {np.quantile(a,.9):.3f}")
# served-when-should-not: reads <= 1 while DE > 1.1
bad = [t for t in rows if t[2] <= 1.0 and t[1] > 1.1]
print("reads <=1 where DE > 1.1:", len(bad), "of", sum(1 for t in rows if t[1] > 1.1))
for t in sorted(bad, key=lambda t: -t[1])[:5]:
    m, med = mc(t[-1], k, 2000)
    print(f"  kind {t[5]} n_kish={t[3]:.1f} c={t[4]:.2f} reads={t[2]:.3f} DE={t[1]:.3f} MC mean={m:.3f} rows={len(t[-1])}")
