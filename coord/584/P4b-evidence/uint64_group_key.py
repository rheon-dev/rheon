"""bars.rs:1339 writes an integer group column back from its key text by
`strict_cast(Int64)` then `strict_cast(d)`. For a UInt64 key past i64::MAX
(half of all `pl.col(...).hash()` values) the first hop cannot hold it."""
import polars as pl
print(pl.__version__)
keys = pl.Series("g", [3, 2**63 + 5, 2**64 - 1], dtype=pl.UInt64)
text = keys.cast(pl.String)
print("key text:", text.to_list())
try:
    print(text.cast(pl.Int64, strict=True).cast(pl.UInt64, strict=True))
except Exception as e:
    print("String -> Int64 (strict) -> UInt64:", type(e).__name__, str(e).splitlines()[0])
print("String -> UInt64 (strict), direct:", text.cast(pl.UInt64, strict=True).to_list())
for dt in (pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32):
    print(dt, pl.Series(["7", None]).cast(dt, strict=True).to_list())
h = pl.DataFrame({"s": [f"sym{i}" for i in range(1000)]}).select(pl.col("s").hash())
print("share of hash() keys past i64::MAX:", (h["s"] > 2**63 - 1).mean())
