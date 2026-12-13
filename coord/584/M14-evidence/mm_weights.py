"""M14: Miller-Madow with Kish's effective size under row weights that are not 1
(today mi_mm is null there). Independent x, y; weights uniform(0.25, 2.5)."""
import numpy as np
rng = np.random.default_rng(584)
def one(B, n):
    x = rng.integers(B, size=n); y = rng.integers(B, size=n); w = rng.uniform(0.25, 2.5, n)
    c = np.zeros((B, B)); np.add.at(c, (x, y), w)
    N = c.sum(); na = c.sum(1); nb = c.sum(0); nz = c > 0
    mi = (c[nz] / N * np.log(c[nz] * N / np.outer(na, nb)[nz])).sum()
    dof = nz.sum() - (na > 0).sum() - (nb > 0).sum() + 1
    nk = w.sum() ** 2 / (w ** 2).sum()
    return mi, mi - dof / (2 * N), mi - dof / (2 * nk), mi - dof / (2 * n)
for B, n in ((4, 200), (8, 500), (8, 2000)):
    r = np.array([one(B, n) for _ in range(2000)]).mean(0)
    print(f"bins={B} rows={n}: plug-in {r[0]:.4f}   corrected with N=sum w {r[1]:+.4f}   with Kish size {r[2]:+.4f}   with the row count {r[3]:+.4f}")
