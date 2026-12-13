"""Without robust (outer = 0, the default) STL is linear in its window: every loess weight is a function of
positions alone. So the value an operator emits is one fixed dot product of the ring, w . y, w fixed by the
settings, W and the position read. Checked against statsmodels' STL: the filter from W unit impulses."""
import time, numpy as np
from statsmodels.tsa.seasonal import STL
rng = np.random.default_rng(5)
for p, s in [(24, 7), (12, 11)]:
    h = p * (s - 1) // 2; W = 2 * h + 1; at = h
    filt = {k: np.zeros(W) for k in ("trend", "seasonal")}
    for i in range(W):
        e = np.zeros(W); e[i] = 1.0
        f = STL(e, period=p, seasonal=s).fit()
        filt["trend"][i] = f.trend[at]; filt["seasonal"][i] = f.seasonal[at]
    worst = 0.0
    for _ in range(50):
        y = 100.0 + np.cumsum(rng.standard_normal(W)) + 5 * np.sin(2 * np.pi * np.arange(W) / p)
        f = STL(y, period=p, seasonal=s).fit()
        for k in filt:
            worst = max(worst, abs(filt[k] @ y - getattr(f, k)[at]) / np.abs(y).max())
    y = rng.standard_normal(W)
    t0 = time.perf_counter(); [filt["trend"] @ y for _ in range(10000)]; dot = (time.perf_counter() - t0) / 10000
    t0 = time.perf_counter(); [STL(y, period=p, seasonal=s).fit() for _ in range(20)]; fit = (time.perf_counter() - t0) / 20
    print(f"p={p} s={s} W={W}: filter against the fit, worst |diff| / max|y| = {worst:.2e}; "
          f"a fit {fit*1e6:.0f} us, a dot product {dot*1e6:.2f} us (numpy), sum of trend weights {filt['trend'].sum():.12f}")
