# Page-Hinkley on |r|/sigma with EW sigma and EW mean at the model's half-life (numpy model of drift.rs)
import numpy as np, sys
from scipy import optimize, stats

def theta_star(c, delta):
    # root of E exp(theta (min(|z|,c) - m - delta)) = 1 for z~N(0,1)
    x = np.linspace(0, min(c, 12.0), 400001); dx = x[1] - x[0]
    pdf = 2 * stats.norm.pdf(x)
    tail = 2 * stats.norm.sf(x[-1])
    trap = lambda y: (y.sum() - 0.5 * (y[0] + y[-1])) * dx
    m = trap(x * pdf) + x[-1] * tail
    def f(th):
        return trap(np.exp(th * (x - m - delta)) * pdf) + np.exp(th * (x[-1] - m - delta)) * tail - 1
    return optimize.brentq(f, 1e-3, 6.0), m

def run(h, T, S, dist, cap, delta, thr, stud_z=0.0, brk=None, seed=0):
    rng = np.random.default_rng(seed)
    lam = 2.0 ** (-1.0 / h)
    sw = np.zeros(S); s2 = np.zeros(S)          # sigma^2 EW sums (before the row)
    w = np.zeros(S); mean = np.zeros(S); cum = np.zeros(S); mn = np.zeros(S)
    w2 = np.zeros(S)
    flags_early = 0; flags_late = 0; rows_early = 0; rows_late = 0
    caught = np.zeros(S, bool); first = np.full(S, -1)
    for t in range(T):
        if dist == "n":
            r = rng.standard_normal(S)
        else:
            nu = float(dist[1:]); r = rng.standard_t(nu, S) / np.sqrt(nu / (nu - 2))
        if brk is not None and t >= brk[0]:
            r = r * brk[1] + brk[2]
        ok = sw > 1.5
        sig = np.sqrt(np.where(ok, s2 / np.maximum(sw, 1e-300), 1.0))
        e = np.minimum(np.abs(r) / sig, cap)
        # PH update on rows with a sigma
        wn = lam * w + 1.0
        w2n = lam * lam * w2 + 1.0
        meann = mean + (e - mean) / wn
        nk = wn * wn / w2n
        allow = delta + (stud_z * np.sqrt(np.maximum(1.0 - meann**2, 0.05) / nk) if stud_z > 0 else 0.0)
        cumn = cum + (e - meann - allow)
        w = np.where(ok, wn, w); w2 = np.where(ok, w2n, w2); mean = np.where(ok, meann, mean); cum = np.where(ok, cumn, cum)
        mn = np.minimum(mn, cum)
        f = (cum - mn) > thr
        if brk is None:
            if t < 3 * h: flags_early += f.sum(); rows_early += S
            else: flags_late += f.sum(); rows_late += S
        else:
            if t >= brk[0]:
                newly = f & ~caught
                first[newly] = t - brk[0]; caught |= f
        # reset flagged
        w[f] = 0; w2[f] = 0; mean[f] = 0; cum[f] = 0; mn[f] = 0
        # sigma fold after scoring
        sw = lam * sw + 1.0; s2 = lam * s2 + r * r
    if brk is None:
        return 1e5 * flags_early / max(rows_early, 1), 1e5 * flags_late / max(rows_late, 1)
    return caught.mean(), np.median(first[caught]) if caught.any() else np.nan

if __name__ == "__main__":
    for c, d in [(np.inf, 0.5), (4.0, 0.5), (3.0, 0.5), (4.0, 0.25)]:
        th, m = theta_star(c, d)
        print(f"cap {c} delta {d}: capped mean {m:.4f} theta* {th:.4f}; thr for ARL 1e4/1e5/1e6 (ln(ARL*theta*delta)/theta): " +
              " ".join(f"{np.log(a*th*d)/th:.2f}" for a in (1e4, 1e5, 1e6)))
