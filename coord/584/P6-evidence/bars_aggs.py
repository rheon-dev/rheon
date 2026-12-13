import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import json, math, warnings
nan = float("nan")
for e in [pl.col("x").max(), pl.col("x").nan_max(), pl.col("x").nan_min(), pl.col("x").last(), pl.col("x").first(),
          pl.col("x").count(), pl.col("x").len(), pl.len(), pl.col("x").sum(), pl.col("x").mean(), pl.col("x").null_count()]:
    print(e, "->", e.meta.serialize(format="json"))
for kw in ({"ignore_nulls": True},):
    try:
        e = pl.col("x").last(**kw); print(e, "->", e.meta.serialize(format="json"))
        e = pl.col("x").first(**kw); print(e, "->", e.meta.serialize(format="json"))
    except Exception as ex: print("no ignore_nulls:", type(ex).__name__, ex)
t = pl.DataFrame({"t": [1, 2, 3, 4, 5, 6], "g": [1,1,1,1,1,1],
                  "x": [1.0, nan, 3.0, None, 5.0, nan]})
def run(**aggs):
    try:
        return rp.stream.bars(t, clock="t", kind="count", threshold=3, **aggs)
    except Exception as ex:
        return f"ERR {type(ex).__name__}: {str(ex)[:300]}"
print(run(hi=pl.col("x").max(), nhi=pl.col("x").nan_max(), lo=pl.col("x").min(), nlo=pl.col("x").nan_min()))
ref = t.with_columns(bar=(pl.col("t")-1)//3).group_by("bar", maintain_order=True).agg(
    hi=pl.col("x").max(), nhi=pl.col("x").nan_max(), lo=pl.col("x").min(), nlo=pl.col("x").nan_min(),
    last=pl.col("x").last(), first=pl.col("x").first(), s=pl.col("x").sum(), c=pl.col("x").count(), n=pl.len())
print("polars group_by:", ref)
print(run(last=pl.col("x").last(), first=pl.col("x").first(), s=pl.col("x").sum(), c=pl.col("x").count(), n=pl.len()))
try:
    print(run(last=pl.col("x").last(ignore_nulls=True), first=pl.col("x").first(ignore_nulls=True)))
    print(t.with_columns(bar=(pl.col("t")-1)//3).group_by("bar", maintain_order=True).agg(last=pl.col("x").last(ignore_nulls=True), first=pl.col("x").first(ignore_nulls=True)))
except Exception as ex: print("ERR", type(ex).__name__, ex)
# threshold checks
for th in (nan, float("inf"), 0, -1, True, 2**53+1, "nope", None, 1e101, 2.5):
    try:
        out = rp.stream.bars(t, clock="t", kind="count", threshold=th, n=pl.len())
        print("threshold", th, "ok", out.height)
    except Exception as ex:
        print("threshold", repr(th), "->", type(ex).__name__, str(ex)[:220])
for cap in ("1MB", 1.5, True, 0):
    try:
        rp.stream.bars(t, clock="t", kind="count", threshold=3, max_state_bytes=cap, n=pl.len())
    except Exception as ex:
        print("max_state_bytes", repr(cap), "->", type(ex).__mro__[:3], str(ex)[:120])
