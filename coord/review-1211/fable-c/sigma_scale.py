"""Which scale se_coef may read. EW least squares (k features + intercept, tiny ridge), unit noise,
steady state. S = EW mean of e^2 / eps^2 under three deflators: the mean form 1 + p/(n_kish - p - 1);
the exact per-row 1 + x'A^-1 G2 A^-1 x (G2 the squared-weight Gram); the cheap per-row
1 + (W2/W1) x'A^-1 x. sqrt(S) against the noise (1), and the row scale eps_t sqrt(S) under the mean form."""
import sys, numpy as np
rng = np.random.default_rng(21)
def run(k, hl, n, reps):
    lam = 2.0 ** (-1.0 / hl); p = k + 1
    acc = {m: [] for m in ("raw", "mean", "exact", "kish", "s3")}
    nk_last = None
    for _ in range(reps):
        A = 1e-9 * np.eye(p); G2 = np.zeros((p, p)); b = np.zeros(p); W1 = W2 = W3 = 0.0
        S = dict.fromkeys(acc, 0.0); Sw = 0.0
        for t in range(n):
            x = np.r_[1.0, rng.standard_normal(k)]; y = rng.standard_normal()
            if W1 > 0 and W1 * W1 / W2 > p + 1.5:
                Ai = np.linalg.inv(A); beta = Ai @ b; e = y - x @ beta
                nk = W1 * W1 / W2
                d = {"raw": 1.0, "mean": 1 + p / (nk - p - 1), "exact": 1 + x @ Ai @ G2 @ Ai @ x,
                     "kish": 1 + (W2 / W1) * (x @ Ai @ x),
                     "s3": 1 + (p / nk) + (3.0 - 2.0 * W3 * W1 / (W2 * W2)) * (p / nk) ** 2}
                if t > n // 2:      # steady state only
                    for m in acc: S[m] = lam * S[m] + e * e / d[m]
                    Sw = lam * Sw + 1.0
                nk_last = nk
            A = lam * A + np.outer(x, x); G2 = lam * lam * G2 + np.outer(x, x); b = lam * b + x * y
            W1 = lam * W1 + 1; W2 = lam * lam * W2 + 1; W3 = lam ** 3 * W3 + 1
        for m in acc: acc[m].append(S[m] / Sw)
    eps2 = 1 + p / (nk_last - p - 1)
    r = {m: np.sqrt(np.mean(v)) for m, v in acc.items()}
    print(f"k={k:2d} half-life={hl:5.0f} n_kish={nk_last:6.1f} eps_mean^2={eps2:5.2f} | sqrt(S): mean form {r['mean']:.3f}  exact per-row {r['exact']:.3f}  "
          f"cheap per-row {r['kish']:.3f}  S3 second-order form {r['s3']:.3f} | raw fold {r['raw']:.3f} | row scale under the mean form eps*sqrt(S) {np.sqrt(eps2)*r['mean']:.3f}")
for k, hl, n, reps in ((10, 200, 3000, 40), (10, 50, 1200, 150), (10, 20, 600, 400), (10, 10, 400, 600), (10, 5, 300, 800), (3, 5, 300, 800), (30, 50, 1200, 80)):
    run(k, hl, n, reps)
