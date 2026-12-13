"""Scratch: does rp.ops.ewm_sum of ones per group equal the decayed arrival
intensity lambda_i = lambda_{i-1} exp(-a dt) + 1, and the direct sum?"""
import math
import numpy as np
import polars as pl
from rheon import polars as rp

rng = np.random.default_rng(1)
n = 4000
g = rng.integers(0, 5, n)
t = np.cumsum(rng.exponential(1.0, n)).round(1)  # rounding creates dt = 0 ties
df = pl.DataFrame({"t": t, "g": g.astype(str), "one": np.ones(n)})
hl_fast, hl_slow = 2.0, 50.0
out = rp.stream.with_windows(
    df,
    fast=rp.ops.ewm_sum("one", half_life=hl_fast),
    slow=rp.ops.ewm_sum("one", half_life=hl_slow),
    clock="t", gap_cap=1e12, group="g",
)
worst = 0.0
for key in sorted(set(g.astype(str))):
    sub = out.filter(pl.col("g") == key)
    ts = sub["t"].to_numpy()
    for hl, col in ((hl_fast, "fast"), (hl_slow, "slow")):
        a = math.log(2) / hl
        # direct definition, every event at or before t (ties: whole stamp)
        direct = np.array([np.exp(-a * (ti - ts[ts <= ti])).sum() for ti in ts])
        # recursion as the requirement writes it, ties summed into the stamp
        lam, rec, last = 0.0, [], None
        for ti in ts:
            lam = (lam * math.exp(-a * (ti - last)) if last is not None else 0.0) + 1.0
            last = ti
            rec.append(lam)
        rec = np.array(rec)
        # the recursion gives a running count inside a tie; the stamp total is its last value
        stamp_total = pl.DataFrame({"t": ts, "r": rec}).with_columns(pl.col("r").last().over("t"))["r"].to_numpy()
        got = sub[col].to_numpy()
        worst = max(worst, np.max(np.abs(got - direct) / direct), np.max(np.abs(stamp_total - direct) / direct))
print("max rel err vs direct sum:", worst)
ratio = out.with_columns(burst=(pl.col("fast") / pl.col("slow")))
print(ratio["burst"].describe())
ties = int((np.diff(t) == 0).sum())
print("rows with dt=0:", ties)
