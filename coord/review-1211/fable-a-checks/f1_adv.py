"""Adversarial search: where is cand1 (S3 form) liberal against the truth near V = 1?
Truth by MC (2000 reps) for the worst profiles the DE screen finds."""
import numpy as np
from f1_stat import de, mc, stats
rng = np.random.default_rng(11)
k = 10
worst = []
for trial in range(6000):
    kind = rng.integers(0, 4)
    if kind == 0:   # two block
        n1, n2 = rng.integers(1, 40), rng.integers(1, 600)
        w = np.r_[np.ones(n1), np.full(n2, 10 ** rng.uniform(-3, 0))]
    elif kind == 1: # three block
        w = np.r_[np.ones(rng.integers(1, 30)), np.full(rng.integers(1, 100), 10 ** rng.uniform(-2, 0)), np.full(rng.integers(1, 600), 10 ** rng.uniform(-4, -1))]
    elif kind == 2: # EW with a gap (old block decayed) and warm-up
        H = 10 ** rng.uniform(0.5, 2.5); n = rng.integers(12, 300); lam = 0.5 ** (1 / H)
        w = lam ** np.arange(n)[::-1].astype(float)
        cut = rng.integers(1, n); w[:cut] *= 10 ** rng.uniform(-3, 0)
    else:           # heavy tailed user weights times EW
        H = 10 ** rng.uniform(0.7, 2.5); n = rng.integers(12, 400); lam = 0.5 ** (1 / H)
        w = lam ** np.arange(n)[::-1] * (rng.pareto(rng.uniform(1.1, 3), n) + 1)
    w = w[w > 1e-12 * w.max()]
    nk, r, c2, c1, c = stats(w, k)
    d = de(w, k)
    if not np.isfinite(d) or not (0.4 < d < 3):
        continue
    worst.append((c1 / d if np.isfinite(c1) else 99, c2 / d if np.isfinite(c2) else 99, r / d, d, c1, c2, r, c, nk, kind, w))
worst.sort(key=lambda t: t[0])
r1 = np.array([t[0] for t in worst]); r2 = np.array([t[1] for t in worst]); r0 = np.array([t[2] for t in worst])
print("profiles with DE in (0.4,3):", len(worst))
for nm, a in (("cand1/DE", r1), ("cand2/DE", r2), ("today/DE", r0)):
    print(f"{nm}: min {a.min():.3f}  1% {np.quantile(a,.01):.3f}  10% {np.quantile(a,.1):.3f}  med {np.median(a):.3f}  90% {np.quantile(a,.9):.3f}  99% {np.quantile(a,.99):.3f} max {a.max():.2f}")
print("share cand2 < DE:", np.mean(r2 < 1), " share cand1 < 0.9 DE:", np.mean(r1 < 0.9), " share today < 0.9 DE:", np.mean(r0 < 0.9))
print("\nmost liberal for cand1, checked by MC:")
for t in worst[:6]:
    m, med = mc(t[-1], k, 2000)
    print(f" kind {t[9]} n_kish={t[8]:.1f} c={t[7]:.2f} today={t[6]:.3f} cand1={t[4]:.3f} cand2={t[5]:.3f} DE={t[3]:.3f} MC mean={m:.3f} med={med:.3f} rows={len(t[-1])}")
print("\nmost liberal for cand2 (if any), by MC:")
for t in sorted(worst, key=lambda t: t[1])[:4]:
    m, med = mc(t[-1], k, 2000)
    print(f" kind {t[9]} n_kish={t[8]:.1f} c={t[7]:.2f} today={t[6]:.3f} cand1={t[4]:.3f} cand2={t[5]:.3f} DE={t[3]:.3f} MC mean={m:.3f} med={med:.3f} rows={len(t[-1])}")
