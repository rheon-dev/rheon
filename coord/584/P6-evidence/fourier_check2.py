import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import numpy as np, pandas as pd
from statsmodels.tsa.deterministic import Fourier, CalendarFourier
# F1: "statsmodels' Fourier(n, 1).in_sample at the same phase, to the last bit"
for n in (24, 7, 1440, 86400, 365):
    idx = pd.RangeIndex(n)
    ref = Fourier(n, 1).in_sample(idx).to_numpy()
    got = pl.DataFrame({"t": np.arange(n)}).select(rp.ops.fourier("t", period=n, order=1)).to_numpy()
    print("Fourier(n,1) one period, n =", n, "bit-equal share", (ref == got).mean(), "max abs", np.abs(ref - got).max())
# higher harmonics and later periods are not the same number as statsmodels' unreduced angle
n = 24; idx = pd.RangeIndex(24*400)
ref = Fourier(n, 3).in_sample(idx).to_numpy()
got = pl.DataFrame({"t": np.arange(24*400)}).select(rp.ops.fourier("t", period=n, order=3)).to_numpy()
print("Fourier(24,3) over 400 periods: bit-equal share", (ref == got).mean(), "max abs", np.abs(ref - got).max())
# F3: statsmodels on a daily index with an hourly calendar frequency
idx = pd.date_range("2026-01-01", periods=3, freq="D")
print("statsmodels CalendarFourier('h') on dates:", CalendarFourier("h", 1).in_sample(idx).to_numpy().tolist())
from datetime import date
print("rheon calendar_fourier('1h') on a Date:", pl.DataFrame({"t": [date(2026,1,1), date(2026,1,2)]}).select(rp.ops.calendar_fourier("t", freq="1h", order=1)).rows())
print("rheon calendar_fourier('1h') on a Datetime at midnight:", pl.DataFrame({"t": [date(2026,1,1), date(2026,1,2)]}).select(pl.col("t").cast(pl.Datetime)).select(rp.ops.calendar_fourier("t", freq="1h", order=1)).rows())
