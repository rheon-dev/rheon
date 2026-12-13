"""The kalman_share_p_se grid's ratio, taken apart (read-only check, 2026-12-02).

For each of the grid's 50 seeds: the bank's se_coef under share_p (slot 2's
build, head 03d2579e9's Rust), each target's own Kalman filter at the true
noise (numpy, checked against filterpy on seed 0), and three noise estimates
computed from the TRUE-noise filter's own innovations:
  new:  EW mean (half-life 500, a row counting once) of e^2 / s,  s = S / r
  old:  EW mean of e^2
The ratio the grid records is se / own = sqrt(sigma2_hat / r) if P agrees.
"""
import sys
import numpy as np
import polars as pl
try:
    from rheon import polars as rp
except ImportError:
    import polars_online as rp

SHARED_NOISE = (0.01, 1.0)
H = 50.0
LAM = 2.0 ** (-1.0 / 500.0)

def rows(seed, n=6000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    Z = np.column_stack([np.ones(n), x])
    ys = {}
    for j, r in enumerate(SHARED_NOISE):
        q = r * (np.log(2.0) / H) ** 2
        b = np.array([0.5, -0.3, 0.2]) + np.cumsum(np.sqrt(q) * rng.normal(size=(n, 3)), 0)
        ys[f"y{j}"] = (Z * b).sum(axis=1) + np.sqrt(r) * rng.normal(size=n)
    return Z, ys, pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], **ys})

def bank_se(frame):
    spec = rp.spec.kalman("k", targets=["y0", "y1"], features=["x0", "x1"],
        coef_half_life=H, half_life=500.0, min_weight=0.0, standardize=False,
        share_p=True, emit_se_coef=True, coef_every=1)
    out = rp.ModelBank([spec]).fit_predict(frame)["k"].struct.field("se_coef")
    return np.array(out.to_list(), dtype=float)

def own_filter(Z, y, r):
    """filterpy's recursion written out: x0 = 0, P0 = r I, Q = r (ln2/H)^2 I, R = r."""
    n = len(Z)
    x = np.zeros(3); P = np.eye(3) * r
    Q = np.eye(3) * r * (np.log(2.0) / H) ** 2
    se = np.empty((n, 3)); e = np.empty(n); S = np.empty(n)
    for i in range(n):
        P = P + Q
        z = Z[i]
        Pz = P @ z
        s = z @ Pz + r
        err = y[i] - z @ x
        K = Pz / s
        x = x + K * err
        IKH = np.eye(3) - np.outer(K, z)
        P = IKH @ P @ IKH.T + r * np.outer(K, K)
        se[i] = np.sqrt(np.diag(P)); e[i] = err; S[i] = s
    return se, e, S

def ew_mean(v):
    out = np.empty(len(v)); m = 0.0; w = 0.0
    for i, a in enumerate(v):
        w = LAM * w; m = (w * m + a) / (w + 1.0); w += 1.0
        out[i] = m
    return out

def stats(ratio):
    lo, hi = np.quantile(ratio, [0.01, 0.99])
    return float(np.median(ratio)), float(lo), float(hi)

def main():
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    res = {}
    def put(k, v): res.setdefault(k, []).append(v)
    for seed in range(nseeds):
        Z, ys, frame = rows(seed)
        se = bank_se(frame)
        for j, r in enumerate(SHARED_NOISE):
            own, e, S = own_filter(Z, ys[f"y{j}"], r)
            if seed == 0 and j == 0:
                from filterpy.kalman import KalmanFilter
                kf = KalmanFilter(dim_x=3, dim_z=1); kf.x = np.zeros((3, 1)); kf.P = np.eye(3) * r
                fp = np.empty((300, 3))
                for i in range(300):
                    kf.predict(Q=np.eye(3) * r * (np.log(2.0) / H) ** 2)
                    kf.update(ys["y0"][i], R=r, H=Z[i][None, :])
                    fp[i] = np.sqrt(np.diag(kf.P))
                print("numpy filter vs filterpy, 300 rows, max rel:", np.max(np.abs(fp / own[:300] - 1)))
            ratio = se[2000:, 3 * j:3 * j + 3] / own[2000:]
            new = np.sqrt(ew_mean(e * e / (S / r)) / r)       # sqrt(sigma2_new / r)
            old = np.sqrt(ew_mean(e * e) / r)                 # sqrt(sigma2_old / r)
            for name, v in zip(("median", "q01", "q99"), stats(ratio)): put(f"bank y{j} {name}", v)
            for name, v in zip(("median", "q01", "q99"), stats(new[2000:])): put(f"oracle-new y{j} {name}", v)
            for name, v in zip(("median", "q01", "q99"), stats(old[2000:])): put(f"oracle-old y{j} {name}", v)
            # the bank's se against the true filter's se times the oracle estimate of the noise
            sharp = ratio / new[2000:, None]
            put(f"bank/(own*sqrt(new/r)) y{j} maxgap", float(np.max(np.abs(sharp - 1))))
            put(f"bank/(own*sqrt(new/r)) y{j} maxgap_after3000", float(np.max(np.abs(sharp[1000:] - 1))))
            # spread across the three coefficients on a row: is the ratio one number a row?
            put(f"bank ratio spread across coefs y{j}", float(np.max(ratio.max(1) - ratio.min(1))))
            put(f"mean e^2/S (calibration) y{j}", float(np.mean((e * e / S)[2000:])))
            put(f"mean e^2/r (old's bias) y{j}", float(np.mean((e * e / r)[2000:])))
    print(f"{nseeds} seeds")
    for k, v in res.items():
        a = np.asarray(v)
        gap = np.abs(a - 1)
        if "maxgap" in k or "spread" in k:
            print(f"{k:48s} worst {a.max():.3e}  median {np.median(a):.3e}")
        else:
            w = a[np.argmax(gap)]
            p95 = np.sort(gap)[int(np.ceil(0.95 * len(a))) - 1]
            print(f"{k:48s} mean {a.mean():.4f}  min {a.min():.4f} max {a.max():.4f}  worst {w:.4f} (gap {gap.max():.4f})  p95 gap {p95:.4f}")

main()
