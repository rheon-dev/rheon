"""X2 evidence: the same comparison at a decayed steady state (Kish's size fixed by the half-life).
Run: uv run --no-sync python -I .claude/coord/584/X2-evidence/noise_gate_decay.py"""
import numpy as np

rng = np.random.default_rng(5521)
R = 1e-6


def one(k, lam, n=400):
    w = lam ** np.arange(n - 1, -1, -1.0)
    X = rng.standard_normal((n, k))
    beta = rng.standard_normal(k)
    y = 0.3 + X @ beta + rng.standard_normal(n)
    W = w.sum()
    xm, ym = (w @ X) / W, (w @ y) / W
    Xc, yc = X - xm, y - ym
    S = (Xc * w[:, None]).T @ Xc / W
    A = S + R * np.eye(k)
    b = np.linalg.solve(A, (Xc * w[:, None]).T @ yc / W)
    edf = 1.0 + np.trace(np.linalg.solve(A, S))
    xn = rng.standard_normal((200, k))
    err = (0.3 + xn @ beta) - (ym + (xn - xm) @ b)
    return edf, np.mean(err**2), W * W / (w @ w)


print("k   n_kish/k_total  n_kish   gate h = edf/n_kish   observed h: median, mean   edf/(n_kish-edf-1)")
for k in (5, 20):
    kt = k + 1
    for ratio in (1.2, 1.5, 2.0, 2.3, 3.0, 5.0, 12.0):
        nk = ratio * kt
        lam = (nk - 1) / (nk + 1)
        res = np.array([one(k, lam, n=max(400, int(40 * nk))) for _ in range(1500)])
        edf, h, kish = res[:, 0].mean(), res[:, 1], res[:, 2].mean()
        alt = edf / (kish - edf - 1) if kish > edf + 1 else float("inf")
        print(f"{k:<3d} {ratio:6.2f}         {kish:7.2f}   {edf / kish:8.3f}             {np.median(h):8.3g} {h.mean():10.3g}        {alt:8.3f}")
