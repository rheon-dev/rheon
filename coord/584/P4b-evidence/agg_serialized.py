"""How Polars 2.0.0 serializes the aggregations `_bar_aggregates` walks
(stream.py:966-1003 reads only body["input"] of First/Last/Min/Max/Sum and
`include_nulls` of Count): any other option in the body is dropped unread."""
import json, inspect
import polars as pl
print(pl.__version__)
x = pl.col("x")
cases = {
    "min": x.min(), "nan_min": x.nan_min(), "max": x.max(), "nan_max": x.nan_max(),
    "first": x.first(), "last": x.last(), "sum": x.sum(), "count": x.count(), "len": x.len(), "pl.len": pl.len(),
    "null_count": x.null_count(), "mean": x.mean(),
}
for name in ("first", "last"):
    sig = inspect.signature(getattr(pl.Expr, name))
    print(name, "signature:", sig)
    if "ignore_nulls" in sig.parameters:
        cases[f"{name}(ignore_nulls=True)"] = getattr(x, name)(ignore_nulls=True)
for name, e in cases.items():
    print(f"{name:28s}", json.dumps(json.loads(e.meta.serialize(format="json")))[:200])
df = pl.DataFrame({"g": [0, 0, 0], "x": [float("nan"), 1.0, None]})
print(df.group_by("g").agg(mn=x.min(), nan_mn=x.nan_min(), mx=x.max(), nan_mx=x.nan_max()).rows())
df = pl.DataFrame({"g": [0, 0, 0], "x": [None, 1.0, None]})
if "first(ignore_nulls=True)" in cases:
    print(df.group_by("g").agg(f=x.first(), f_nn=x.first(ignore_nulls=True), l=x.last(), l_nn=x.last(ignore_nulls=True)).rows())
