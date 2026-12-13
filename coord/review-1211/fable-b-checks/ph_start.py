# REG-02 with a model behind it: Page-Hinkley (cap 4, delta 0.5) on the out-of-sample residuals of an EW least-squares fit,
# k features, half-life h. Score forms: raw |r|/sigma (today), and |r|/(sigma_noise*sqrt(1+V)) with V the mean form or the row's own.
import numpy as np, sys
START = int(sys.argv[1])
def run(k, h, S, T, thr, seed=0, cap=4.0, delta=0.5):
    rng = np.random.default_rng(seed); p = k + 1; lam = 2.0 ** (-1.0 / h)
    A = np.tile(np.eye(p) * 1e-8, (S, 1, 1)); A2 = np.zeros((S, p, p)); bv = np.zeros((S, p))
    W = Q = S3 = 0.0
    forms = ("raw", "mean", "row")
    fold = {f: np.zeros(S) for f in forms}; fw = {f: 0.0 for f in forms}
    ph = {f: dict(w=np.zeros(S), mean=np.zeros(S), cum=np.zeros(S), mn=np.zeros(S)) for f in forms}
    flags = {f: 0 for f in forms}; rows = 0
    for t in range(T):
        x = rng.standard_normal((S, p)); x[:, 0] = 1.0; y = rng.standard_normal(S)
        if t >= START:
            beta = np.linalg.solve(A, bv[:, :, None])[:, :, 0]
            e = y - (x * beta).sum(1)
            u = np.linalg.solve(A, x[:, :, None])[:, :, 0]
            hrow = np.einsum("si,sij,sj->s", u, A2, u)
            nk = W * W / Q; r = p / nk; c = 3.0 - 2.0 * S3 * W / (Q * Q); den = 1 - c * r - c / nk
            V = {"raw": 0.0, "mean": (r / den if den > 0 else np.nan), "row": hrow}
            for f in forms:
                v = V[f]
                if np.all(np.isfinite(v)) and fw[f] > 0:
                    sig = np.sqrt(fold[f] / fw[f] * (1.0 + v))
                    sc = np.minimum(np.abs(e) / sig, cap)
                    d = ph[f]
                    d["w"] = lam * d["w"] + 1.0; d["mean"] += (sc - d["mean"]) / d["w"]; d["cum"] += sc - d["mean"] - delta
                    d["mn"] = np.minimum(d["mn"], d["cum"])
                    fl = (d["cum"] - d["mn"]) > thr
                    flags[f] += int(fl.sum())
                    for key in d: d[key][fl] = 0.0
                if np.all(np.isfinite(v)):
                    fold[f] = lam * fold[f] + e * e / (1.0 + v); fw[f] = lam * fw[f] + 1.0
            rows += S
        A = lam * A + x[:, :, None] * x[:, None, :]; A2 = lam * lam * A2 + x[:, :, None] * x[:, None, :]; bv = lam * bv + x * y[:, None]
        W = lam * W + 1; Q = lam * lam * Q + 1; S3 = lam ** 3 * S3 + 1
    return {f: 1e5 * flags[f] / rows for f in forms}
if __name__ == "__main__":
    print("false flags per 100k rows on Gaussian data with a model behind the residual (includes each stream's start)")
    for k, h in ((10, 50), (10, 200), (3, 50), (30, 100)):
        for thr in (6.0, 8.0):
            o = run(k, h, 500, 6000, thr, seed=9)
            print(f"  k={k} h={h} (k+1)/n_kish={(k+1)/(2.885*h):.3f} thr {thr}: " + "  ".join(f"{f} {v:.2f}" for f, v in o.items()), flush=True)
