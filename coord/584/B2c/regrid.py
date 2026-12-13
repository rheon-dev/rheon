import sys
sys.path.insert(0, "tests")
import numpy as np, polars as pl
import test_corrchange as tc
reps = 4000
for key in tc.MONITOR_SIZE:
    dgp, rho = key
    row = []
    for T in (8, 20, 100, 200, 1000):
        rng = np.random.default_rng(553_000 + T)
        x, y = tc._streams(rng, reps, T, rho, dgp)
        out = tc._grouped(x, y, window_rows=T).filter(pl.col("i") == T - 1)
        row.append(round(float((out["flag"] == True).sum()) / reps, 3))
    print("SIZE", key, tuple(row), flush=True)
for brk in tc.MONITOR_POWER:
    r0, r1, at = brk
    row = {}
    for T in tc.MONITOR_POWER[brk]:
        rng = np.random.default_rng(553_100 + T)
        rho = np.where(np.arange(T) < int(at * T), r0, r1)
        x, y = tc._streams(rng, reps, T, rho, "gauss")
        out = tc._grouped(x, y, window_rows=T).filter(pl.col("i") == T - 1)
        row[T] = round(float((out["flag"] == True).sum()) / reps, 3)
    print("POWER", brk, row, flush=True)
for key in tc.SEQUENTIAL_SIZE:
    dgp, rho, gamma = key
    row = []
    for m in (50, 100, 250, 1000):
        r = 4000 if m < 1000 else 2000
        rng = np.random.default_rng(553_200 + m)
        x, y = tc._streams(rng, r, 2 * m, rho, dgp)
        row.append(round(float((tc._first_flags(x, y, m, gamma) > 0).mean()), 3))
    print("SEQSIZE", key, tuple(row), flush=True)
for brk in tc.SEQUENTIAL_POWER:
    r0, r1, k, gamma = brk
    m = 250
    rng = np.random.default_rng(553_300 + k)
    rho = np.full(2 * m, r0); rho[m + k:] = r1
    x, y = tc._streams(rng, reps, 2 * m, rho, "gauss")
    first = tc._first_flags(x, y, m, gamma)
    early = float(((first > 0) & (first <= k)).mean()); late = first[first > k]
    print("SEQPOWER", brk, (round(early, 3), round(late.size / reps, 3), int(np.median(late - k)) if late.size else None), flush=True)
