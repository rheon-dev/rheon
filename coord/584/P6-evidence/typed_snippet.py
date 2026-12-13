import polars as pl
from rheon import polars as rp

df = pl.DataFrame({"t": [1, 2, 3], "x": [1.0, 2.0, 3.0]})
bars = rp.stream.bars(df, clock="t", kind="count", threshold=2, n=pl.len())
reveal_type(bars)
print(bars.rows())
merged = rp.stream.merge(df, df, clock="t")
reveal_type(merged)
ww = rp.stream.with_windows(df, m=rp.ops.ewm_mean("x", half_life=1.0))
reveal_type(ww)
grid = rp.stream.refresh_time(df, series="x", names=["a", "b"], clock="t", value="x")
reveal_type(grid)
terms = rp.ops.fourier("t", period=24, order=2)
reveal_type(terms)
import numpy as np
rp.ops.fourier("t", period=np.int64(24), order=2)
rp.ops.mstl("x", periods=(24, 168))
rp.ops.bspline("x", (0.0, 1.0))
