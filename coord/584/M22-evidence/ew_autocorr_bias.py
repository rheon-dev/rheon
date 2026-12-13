"""Replica of EwAutoCorr::update_weighted (stats.rs:906-936 at 3d174eac1, plain
doubles for the mean; the compensated low part moves no digit shown here)
against the decayed lag-1 autocorrelation from its definition, both legs about
their own decayed means (numpy), on an AR(1) at 0.8 and on (-1)^t."""
import numpy as np

def code(x, lam, lag=1):
    w = mean = var = cross = wp = 0.0
    buf = []
    for v in x:
        buf.append(v)
        if len(buf) > lag + 1:
            buf.pop(0)
        w_new = lam * w + 1.0
        a, b = lam * w / w_new, 1.0 / w_new
        d = v - mean
        var = a * var + a * b * d * d
        if len(buf) == lag + 1:
            wp_new = lam * wp + 1.0
            ap, bp = lam * wp / wp_new, 1.0 / wp_new
            cross = ap * cross + a * bp * d * (buf[0] - mean)
            wp = wp_new
        else:
            wp *= lam
        mean += b * d
        w = w_new
    return max(-1.0, min(1.0, cross / var))

def definition(x, lam, lag=1):
    x = np.asarray(x)
    n = len(x)
    v = lam ** np.arange(n - 1, -1, -1.0)
    cur, lagd, vp = x[lag:], x[:-lag], v[lag:]
    mc = (vp * cur).sum() / vp.sum()
    ml = (vp * lagd).sum() / vp.sum()
    c = (vp * (cur - mc) * (lagd - ml)).sum() / vp.sum()
    vc = (vp * (cur - mc) ** 2).sum() / vp.sum()
    vl = (vp * (lagd - ml) ** 2).sum() / vp.sum()
    return c / np.sqrt(vc * vl)

rng = np.random.default_rng(3)
alt = [(-1.0) ** t for t in range(4000)]
print("half-life rows | lam    | (-1)^t: code, definition | AR(1) 0.8 (mean over 200 streams): code, definition")
for hl in (1, 2, 5, 10, 20, 50, 100, 500):
    lam = 0.5 ** (1.0 / hl)
    cs, ds = [], []
    for s in range(200):
        e = rng.standard_normal(4000)
        y = np.zeros(4000)
        for t in range(1, 4000):
            y[t] = 0.8 * y[t - 1] + e[t]
        cs.append(code(y, lam)); ds.append(definition(y, lam))
    print(f"{hl:5d} | {lam:.4f} | {code(alt, lam): .4f} {definition(alt, lam): .4f} | {np.mean(cs): .4f} {np.mean(ds): .4f}")
