import polars as pl
from rheon import polars as rp

df = pl.DataFrame({"t": [1, 2, 3], "x": [1.0, 2.0, 3.0]})
lf = df.lazy()
a = rp.stream.merge(lf, lf, clock="t")
reveal_type(a)
a.collect()
b = rp.stream.merge({"q": df, "p": df}, clock="t")
reveal_type(b)
b.rows()
