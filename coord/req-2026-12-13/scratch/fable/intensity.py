"""Fable scratch: ewm_sum of ones vs the requirement's recursion, at ties and at gap_cap."""
import math
import numpy as np
import polars as pl
from rheon import polars as rp

rng = np.random.default_rng(7)
n = 3000
t = np.cumsum(rng.exponential(1.0, n)).round(1)
# a few long dormant gaps
for k in (700, 1500, 2300):
    t[k:] += 40.0
df = pl.DataFrame({"t": t, "one": np.ones(n)})
h = 5.0
a = math.log(2) / h

def recursion(ts):
    lam, last, out = 0.0, None, []
    for ti in ts:
        lam = (lam * math.exp(-a * (ti - last)) if last is not None else 0.0) + 1.0
        last = ti
        out.append(lam)
    return np.array(out)

rec = recursion(t)
ties = np.r_[False, np.diff(t) == 0] | np.r_[np.diff(t) == 0, False]
print("rows in tied stamps:", int(ties.sum()))
for gap_cap in (1e12, 200.0, 30.0, 10.0):
    for tie in ("instant", "prefix"):
        out = rp.stream.with_windows(
            df, lam=rp.ops.ewm_sum("one", half_life=h, ties=tie), clock="t", gap_cap=gap_cap
        )
        got = out["lam"].to_numpy()
        rel = np.abs(got - rec) / rec
        print(f"gap_cap={gap_cap:g} ties={tie:8s} max rel err vs recursion: all rows {rel.max():.3e}; "
              f"untied rows {rel[~ties].max():.3e}; rows differing >1e-9: {(rel > 1e-9).sum()}")
# closed="left": the intensity before the row's own event
out = rp.stream.with_windows(df, lam=rp.ops.ewm_sum("one", half_life=h, closed="left"), clock="t", gap_cap=1e12)
got = out["lam"].to_numpy()
# expected: recursion value minus the stamp's own rows
stamp_cnt = pl.DataFrame({"t": t}).with_columns(c=pl.len().over("t"))["c"].to_numpy()
stamp_last = pl.DataFrame({"t": t, "r": rec}).with_columns(pl.col("r").last().over("t"))["r"].to_numpy()
print("closed=left equals stamp total minus the stamp's rows:", np.max(np.abs(got - (stamp_last - stamp_cnt))))
