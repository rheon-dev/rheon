import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import numpy as np, pandas as pd, math
from datetime import datetime, date, timedelta
from statsmodels.tsa.deterministic import Fourier, CalendarFourier
print("pandas", pd.__version__, "numpy", np.__version__)
# 1. fixed period on an integer clock, incl. negative values and a nonzero origin; exact reference with python ints
t = [-10**15 - 7, -25, -24, -1, 0, 1, 5, 23, 24, 10**17 + 5, None]
out = pl.DataFrame({"t": t}, schema={"t": pl.Int64}).with_columns(rp.ops.fourier("t", period=24, order=3, origin=5))
worst = 0.0
for row in out.iter_rows(named=True):
    if row["t"] is None:
        assert all(row[f"t_{f}{i}_24"] is None for f in ("sin", "cos") for i in (1,2,3)); continue
    for i in (1,2,3):
        r = (i * (row["t"] - 5)) % 24
        worst = max(worst, abs(row[f"t_sin{i}_24"] - math.sin(2*math.pi*(r/24))), abs(row[f"t_cos{i}_24"] - math.cos(2*math.pi*(r/24))))
print("integer clock, floor mod incl. negatives: worst abs diff vs python", worst)
# 2. temporal, before 1970 and weekly origin
ts = [datetime(1969,12,29,0,0), datetime(1969,12,31,23,0), datetime(1970,1,5), datetime(2026,3,9,12), datetime(2026,3,8,12)]
o = pl.DataFrame({"t": ts}).with_columns(rp.ops.fourier("t", period="1w", order=1))
print(o.select("t", pl.col("t").dt.weekday().alias("wd"), pl.col("^t_sin.*$").round(6), pl.col("^t_cos.*$").round(6)))
# 3. statsmodels Fourier at the same phase
idx = pd.date_range("2026-01-01", periods=24*14, freq="h")
ref = Fourier(24, 2).in_sample(idx).to_numpy()
got = pl.DataFrame({"t": idx.to_numpy()}).with_columns(rp.ops.fourier("t", period="1d", order=2)).drop("t").to_numpy()
d = np.abs(ref - got)
print("fourier vs statsmodels Fourier(24,2): max abs", d.max(), "exact equal share by column", (ref == got).mean(axis=0))
# 4. CalendarFourier in ns and in us
for unit in ("ns", "us", "ms"):
    idx = pd.date_range("2025-11-28", periods=3000, freq="37min")
    for freq_pd, freq in (("h","1h"),("D","1d"),("W","1w"),("M","1mo"),("Q","1q"),("Y","1y")):
        try:
            ref = CalendarFourier(freq_pd, 2).in_sample(idx).to_numpy()
        except Exception as ex:
            try: ref = CalendarFourier({"M":"ME","Q":"QE","Y":"YE"}.get(freq_pd,freq_pd), 2).in_sample(idx).to_numpy()
            except Exception as ex2: print(freq, "statsmodels ERR", ex2); continue
        s = pl.Series("t", idx.to_numpy()).dt.cast_time_unit(unit)
        got = pl.DataFrame({"t": s}).select(rp.ops.calendar_fourier("t", freq=freq, order=2)).to_numpy()
        print(unit, freq, "max abs", np.abs(ref-got).max(), "bit-equal share", (ref == got).mean())
# 5. Date clock with sub-day freq, and period
dd = pl.DataFrame({"t": [date(2026,1,1), date(2026,1,16)]})
for f in ("1h", "1d", "1mo"):
    try: print("Date", f, dd.select(rp.ops.calendar_fourier("t", freq=f, order=1)).rows())
    except Exception as ex: print("Date", f, type(ex).__name__, str(ex)[:200])
# 6. names and period spellings; duplicate names with two origins
print([e.meta.output_name() for e in rp.ops.fourier("t", period="24h", order=1)], [e.meta.output_name() for e in rp.ops.fourier("t", period=timedelta(hours=36), order=1)])
try:
    print(dd.with_columns(rp.ops.fourier("t", period="1w", order=1) + rp.ops.fourier("t", period="1w", order=1, origin=date(2026,1,1))).columns)
except Exception as ex: print("two origins:", type(ex).__name__, str(ex)[:160])
# 7. error paths
for kw in ({"period": np.int64(24), "order": 1}, {"period": 24.0, "order": 1}, {"period": "1mo", "order": 1}, {"period": "0s", "order": 1}, {"period": "abc", "order": 1}, {"period": 2**62, "order": 2}, {"period": 24, "order": 1, "origin": date(2026,1,1)}):
    try: rp.ops.fourier("t", **kw); print(kw, "ok")
    except Exception as ex: print(kw, "->", type(ex).__name__, str(ex)[:230])
fl = pl.DataFrame({"t": [0.5, 1.5]})
for call in (lambda: fl.with_columns(rp.ops.fourier("t", period=24, order=1)), lambda: fl.with_columns(rp.ops.fourier("t", period="1d", order=1)), lambda: fl.with_columns(rp.ops.calendar_fourier("t", freq="1d", order=1)), lambda: fl.with_columns(rp.ops.fourier("nope", period=24, order=1))):
    try: call(); print("ok")
    except Exception as ex: print(type(ex).__name__, str(ex)[:260])
# 8. zoned clock across a DST change
z = pl.DataFrame({"t": pl.datetime_range(datetime(2026,3,7,12), datetime(2026,3,9,12), "12h", time_zone="America/New_York", eager=True)})
print(z.with_columns(rp.ops.fourier("t", period="1d", order=1)).with_columns(pl.col("^t_.*$").round(6)))
# 9. lazy/streaming works and no python function in the plan for an accepted clock
lf = pl.DataFrame({"t": idx.to_numpy()}).lazy().with_columns(rp.ops.fourier("t", period="1d", order=1))
print("map_batches in plan:", "python" in lf.explain().lower() or "map_batches" in lf.explain().lower()); print(lf.collect(engine="streaming").shape)
