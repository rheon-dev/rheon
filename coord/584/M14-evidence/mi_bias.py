"""M14: plug-in binned MI on INDEPENDENT x, y under the defaults (16 x 16 bins),
for a decay and for a row window; and the Miller-Madow correction with Kish's
effective sample size N_kish = (sum w)^2 / sum w^2 in place of N."""
import numpy as np

def mi_tables(c):
    n = c.sum(); na = c.sum(1); nb = c.sum(0)
    nz = c > 0
    mi = (c[nz] / n * np.log(c[nz] / np.outer(na, nb)[nz] * n)).sum()
    bxy = nz.sum(); bx = (na > 0).sum(); by = (nb > 0).sum()
    return max(mi, 0.0), (bxy - bx - by + 1)

rng = np.random.default_rng(584)
def run(B, half_life=None, window=None, n=4000, reps=40):
    out, mm = [], []
    for _ in range(reps):
        x = rng.integers(B, size=n); y = rng.integers(B, size=n)   # exact equal-probability bins
        if half_life is not None:
            lam = 0.5 ** (1 / half_life)
            w = lam ** np.arange(n - 1, -1, -1)
        else:
            w = np.zeros(n); w[-window:] = 1.0
        c = np.zeros((B, B)); np.add.at(c, (x, y), w)
        mi, dof = mi_tables(c)
        nk = w.sum() ** 2 / (w ** 2).sum()
        out.append(mi); mm.append(mi - dof / (2 * nk))
    return np.mean(out), np.mean(mm), nk

print("independent x and y (true MI = 0), mean over 40 streams of 4000 rows")
for B in (4, 8, 16):
    for hl in (50, 200, 1000):
        mi, mm, nk = run(B, half_life=hl)
        print(f"  bins={B:2d} half_life={hl:5d}: N_kish={nk:7.1f}  plug-in MI={mi:.3f} nats   Kish-Miller-Madow={mm:+.3f}"
              f"   first-order bias (B-1)^2/(2 N_kish)={(B-1)**2/(2*nk):.3f}   5*B*B={5*B*B}")
    for W in (100, 300, 1280):
        mi, mm, nk = run(B, window=W)
        print(f"  bins={B:2d} window_rows={W:5d}: N={nk:7.1f}  plug-in MI={mi:.3f} nats   Miller-Madow={mm:+.3f}")
print("reference: a bivariate normal with rho=0.5 has MI = %.3f nats, rho=0.7: %.3f" % (-0.5*np.log(1-0.25), -0.5*np.log(1-0.49)))
