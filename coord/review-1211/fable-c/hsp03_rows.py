"""HSP-03 on the rows form (released code path): weekday clock, target sums the next h ROWS,
horizon_rows=h, gap_cap below (weekends capped -> clear_lags) vs above the weekend gap."""
import sys, warnings
import numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
h = int(sys.argv[1]); S = int(sys.argv[2]); n = int(sys.argv[3]); mode = sys.argv[4]; HL = float(sys.argv[5])
def stream(seed):
    rng = np.random.default_rng(seed)
    days = np.arange(n * 2)
    t = days[(days % 7) < 5][:n].astype(float)
    x = np.zeros(n + 200); e = rng.standard_normal(n + 200)
    for i in range(1, n + 200):
        x[i] = 0.9 * x[i - 1] + np.sqrt(0.19) * e[i]
    x = x[200:]
    u = rng.standard_normal(n + h)
    fwd = np.convolve(u, np.ones(h), "valid")[1 : n + 1] / np.sqrt(h)
    return pl.DataFrame({"t": t, "x0": x, "y": 0.5 + x + fwd})
res = {}
for cap in (1.5, 50.0):
    kw = dict(targets=["y"], features=["x0"], half_life=HL, clock="t", gap_cap=cap, emit_robust_se=True)
    if mode == "rows":
        kw["horizon_rows"] = h
    else:
        kw["horizon_span"] = float(h) * 7 / 5  # h business days in calendar days
    spec = rp.spec.ewridge("m", **kw)
    co, se = [], []
    for s in range(S):
        out = rp.ModelBank([spec]).fit_predict(stream(1000 + s)).unnest("m")
        if s == 0 and cap == 1.5:
            print([c for c in out.columns if "coef" in c])
        row = out.tail(1)
        c = row["coef"][0] if "coef" in out.columns else None
        hac = row["se_coef_hac"][0]
        co.append(list(c)[-1]); se.append(list(hac)[-1])
    co, se = np.array(co), np.array(se)
    tt = (co - 1.0) / se
    res[cap] = (np.nanmean(se) / np.nanstd(co), np.mean(np.abs(tt) > 1.96))
    print(f"mode={mode} h={h} gap_cap={cap}: mean se_hac/sd(slope)={res[cap][0]:.3f}  |t|>1.96: {100*res[cap][1]:.1f}%  (S={S}, n={n})")
