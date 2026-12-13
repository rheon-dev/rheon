"""rp.ops.stl reads the decomposition of the last W = 2h + 1 learned rows at its centre, h = p (s - 1) / 2.
(1) How far is that from the decomposition of the whole history at the same row ("where the decomposition
    has stopped moving", the docstring)?  (2) What does a fit of W rows cost?  (3) What does one null
    (a row the ring skips) do to the rows after it?  statsmodels' STL is the operator's definition."""
import time, numpy as np
from statsmodels.tsa.seasonal import STL

rng = np.random.default_rng(3)
def series(n, p, noise=1.0):
    t = np.arange(n)
    season = 5.0 * np.sin(2 * np.pi * t / p) + 2.0 * np.cos(4 * np.pi * t / p)
    trend = 0.01 * t + 3.0 * np.sin(2 * np.pi * t / (11.3 * p))
    return trend + season + noise * rng.standard_normal(n), trend, season

print("(1) window centre against the whole history, in units of the noise's sd (1.0)")
for p, s in [(24, 7), (7, 7), (24, 13), (168, 7)]:
    h = p * (s - 1) // 2
    W = 2 * h + 1
    n = 12 * W
    y, tr, se = series(n, p)
    full = STL(y, period=p, seasonal=s).fit()
    for mult, name in [(1, "W = 2h+1 (default)"), (2, "W = 4h+1, lag 2h")]:
        hh = mult * h
        d_tr, d_se = [], []
        for c in range(4 * W, 8 * W, max(1, W // 7)):
            w = STL(y[c - hh:c + hh + 1], period=p, seasonal=s).fit()
            d_tr.append(w.trend[hh] - full.trend[c]); d_se.append(w.seasonal[hh] - full.seasonal[c])
        print(f"  p={p:3d} s={s:2d} {name:22s} rms trend diff {np.sqrt(np.mean(np.square(d_tr))):.4f}  "
              f"rms seasonal diff {np.sqrt(np.mean(np.square(d_se))):.4f}  (n={len(d_tr)})")
    # how good is the whole-history fit itself, for scale
    c = slice(4 * W, 8 * W)
    print(f"  p={p:3d} s={s:2d} whole history's own error: trend {np.sqrt(np.mean((full.trend[c]-tr[c])**2)):.4f} "
          f"seasonal {np.sqrt(np.mean((full.seasonal[c]-se[c])**2)):.4f}")

print("(2) one fit of the default window (statsmodels' compiled loop, the same operations)")
for p, s, robust in [(24, 7, False), (168, 7, False), (168, 7, True), (1440, 7, False)]:
    h = p * (s - 1) // 2; W = 2 * h + 1
    y, _, _ = series(W, p)
    reps = 3 if W > 3000 else 20
    t0 = time.perf_counter()
    for _ in range(reps):
        STL(y, period=p, seasonal=s, robust=robust).fit()
    dt = (time.perf_counter() - t0) / reps
    print(f"  p={p:4d} W={W:5d} robust={robust}: {dt*1e3:8.2f} ms a fit -> {dt*1e6/3600:8.1f} hours per million rows, per component")

print("(3) one null at row 600 of 2000 (p=24, s=7, W=145, lag 73): the ring drops the row, so every later row sits one phase early")
p, s = 24, 7; h = p * (s - 1) // 2; W = 2 * h + 1
y, tr, se = series(2000, p, noise=0.2)
kept = np.delete(y, 600)
def online(v):
    out = np.full(len(v), np.nan)
    for t in range(W, len(v)):
        out[t] = STL(v[t - W:t], period=p, seasonal=s).fit().seasonal[W - (h + 1)]   # closed="left", lag h+1
    return out
a = online(y)            # no null: row t reads row t-h-1
b = online(kept)         # with the null dropped: learned row i reads learned row i-h-1
# align b to original row numbers: learned row i is original row i (i<600) or i+1
truth = lambda t: se[t - h - 1]
err_a = [a[t] - truth(t) for t in range(700, 900)]
# original row t>600 is learned row t-1; it reads learned row t-1-h-1 = original row t-h-1 (if that is > 600) 
err_b = {}
for t in range(601, 900):
    i = t - 1
    src = i - h - 1
    src_orig = src if src < 600 else src + 1
    err_b[t] = b[i] - se[src_orig]
win_with_gap = [abs(err_b[t]) for t in range(601, 601 + W)]
after = [abs(err_b[t]) for t in range(601 + W + 5, 899)]
print(f"  seasonal amplitude 5; rms error, no null: {np.sqrt(np.mean(np.square(err_a))):.3f}")
print(f"  rms error while the null is inside the window (next {W} rows): {np.sqrt(np.mean(np.square(win_with_gap))):.3f}, max {max(win_with_gap):.3f}")
print(f"  rms error once it has left: {np.sqrt(np.mean(np.square(after))):.3f}")
