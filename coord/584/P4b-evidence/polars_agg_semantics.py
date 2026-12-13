"""Polars' own group_by semantics for the aggregations a bar takes, to hold
bars.rs's accumulators against (read, not run: no rheon build here)."""
import polars as pl
nan = float("nan"); inf = float("inf")
def agg(values, dtype, *exprs):
    df = pl.DataFrame({"g": [0] * len(values), "x": pl.Series(values, dtype=dtype)})
    return df.group_by("g").agg(*exprs).drop("g")
x = pl.col("x")
print(pl.__version__)
for vals in ([nan, 1.0, 2.0], [nan, None], [None, None], [nan, nan], [-0.0, 0.0], [0.0, -0.0]):
    print("f64", vals, agg(vals, pl.Float64, x.min().alias("min"), x.max().alias("max"), x.sum().alias("sum"), x.first().alias("first"), x.last().alias("last"), x.count().alias("count"), pl.len()).rows())
for vals in ([inf, -inf], [inf, 1.0], [1e308, 1e308], [1e308, 1e308, -1e308], [nan, inf]):
    print("f64 sum", vals, agg(vals, pl.Float64, x.sum()).rows())
for dt in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Boolean):
    vals = [True, None, True] if dt == pl.Boolean else [1, None, 2]
    out = agg(vals, dt, x.sum().alias("sum"), x.min().alias("min"), x.first().alias("first"), x.count().alias("count"), pl.len().alias("len"))
    print(dt, out.schema, out.rows())
# all-null integer sum, Int32 overflow
print("all-null int", agg([None, None], pl.Int64, x.sum(), x.min().alias("m")).rows())
try:
    print("i32 overflow", agg([2**31 - 1, 1], pl.Int32, x.sum()).rows())
except Exception as e:
    print("i32 overflow raises", type(e).__name__, e)
try:
    print("i64 overflow", agg([2**63 - 1, 1], pl.Int64, x.sum()).rows())
except Exception as e:
    print("i64 overflow raises", type(e).__name__, e)
import datetime as dt_
for dt, vals in ((pl.Date, [dt_.date(2024,1,2), None]), (pl.Datetime("ms"), [dt_.datetime(2024,1,2), None]), (pl.Duration("us"), [dt_.timedelta(seconds=1), None]), (pl.Time, [dt_.time(1,2,3), None])):
    try:
        out = agg(vals, dt, x.min().alias("min"), x.max().alias("max"), x.first().alias("first"), x.last().alias("last"))
        print(dt, out.schema, out.rows())
    except Exception as e:
        print(dt, "raises", e)
    try:
        print(dt, "sum:", agg(vals, dt, x.sum()).schema)
    except Exception as e:
        print(dt, "sum raises", type(e).__name__)
# float32 sum: rounding
import numpy as np, math
rng = np.random.default_rng(0)
v = rng.standard_normal(1001).astype(np.float32)
print("f32 sum polars", agg(v.tolist(), pl.Float32, x.sum()).item(), "fsum->f32", float(np.float32(math.fsum(map(float, v)))))
