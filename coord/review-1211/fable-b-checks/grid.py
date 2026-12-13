# STR-01/02: a half-life grid of EW-RLS fits; selection and averaging rules on one stream
import numpy as np, sys, time
HL = np.array([25., 100., 400., 1600., 6400.])
def stream(T, seed, kind):
    rng = np.random.default_rng(seed)
    k = 3
    x = rng.standard_normal((T, k)); x[:, 0] = 1.0
    if kind == "stat":
        step = np.full(T, 0.004)
    else:  # the best half-life changes: step alternates every 5000 rows
        step = np.where((np.arange(T) // 5000) % 2 == 0, 0.002, 0.05)
    beta = np.cumsum(rng.standard_normal((T, k)) * step[:, None], axis=0) + 1.0
    y = (x * beta).sum(1) + rng.standard_normal(T)
    return x, y
def fit(x, y):
    T, k = x.shape; m = len(HL)
    lam = 2.0 ** (-1.0 / HL)
    A = np.tile(np.eye(k) * 1e-6, (m, 1, 1)); r = np.zeros((m, k)); b = np.zeros((m, k))
    pred = np.empty((T, m))
    xx = x[:, :, None] * x[:, None, :]
    for t in range(T):
        xt = x[t]
        pred[t] = b @ xt
        A = lam[:, None, None] * A + xx[t]
        r = lam[:, None] * r + xt * y[t]
        if t >= k:
            b = np.linalg.solve(A, r[:, :, None])[:, :, 0]
    return pred
def ew(e2, h):
    lam = 2.0 ** (-1.0 / h) if np.isfinite(h) else 1.0
    out = np.empty_like(e2); s = np.zeros(e2.shape[1]); w = 0.0
    for t in range(e2.shape[0]):
        out[t] = s / w if w > 0 else np.nan      # score before the row (out of sample)
        s = lam * s + e2[t]; w = lam * w + 1.0
    return out
def rules(pred, y, burn=2000):
    e = y[:, None] - pred; e2 = e * e
    T, m = e2.shape
    res = {}
    fixed = e2[burn:].mean(0)
    best = fixed.min(); res["fixed"] = fixed
    # own decay
    own = np.column_stack([ew(e2[:, [j]], HL[j])[:, 0] for j in range(m)])
    def sel(score):
        j = np.nanargmin(np.where(np.isnan(score), np.inf, score), axis=1)
        return e2[np.arange(T), j][burn:].mean(), np.bincount(j[burn:], minlength=m) / (T - burn)
    def avg(score, eta):
        sb = np.nanmin(score, axis=1, keepdims=True)
        wgt = np.exp(-eta * (score / sb - 1.0)); wgt = np.where(np.isnan(wgt), 0, wgt)
        p = (wgt * pred).sum(1) / np.maximum(wgt.sum(1), 1e-300)
        return ((y - p) ** 2)[burn:].mean()
    out = {}
    out["sel own"] = sel(own)[0] - best
    out["avg own eta1"] = avg(own, 1.0) - best
    out["avg own eta10"] = avg(own, 10.0) - best
    for hs in (25., 100., 400., 1600., 6400., np.inf):
        sc = ew(e2, hs)
        W = hs / np.log(2) if np.isfinite(hs) else None
        out[f"sel common {hs:g}"] = sel(sc)[0] - best
        if W is not None:
            for mult, nm in ((0.125, "W/8"), (0.25, "W/4"), (0.5, "W/2"), (1.0, "W"), (2.0, "2W")):
                out[f"avg common {hs:g} eta {nm}"] = avg(sc, mult * W) - best
    return out, fixed
if __name__ == "__main__":
    kind = sys.argv[1]; seeds = int(sys.argv[2]); T = 40000
    acc = {}; fx = []
    t0 = time.time()
    for s in range(seeds):
        x, y = stream(T, 100 + s, kind)
        o, fixed = rules(fit(x, y), y)
        fx.append(fixed)
        for k_, v in o.items(): acc.setdefault(k_, []).append(v * 1e4)
    print(kind, "fixed-slot MSE", np.round(np.mean(fx, 0), 4), "secs", round(time.time() - t0))
    for k_, v in acc.items():
        v = np.array(v); print(f"  {k_:28s} excess {v.mean():8.1f} +- {v.std(ddof=1)/np.sqrt(len(v)):5.1f}")
