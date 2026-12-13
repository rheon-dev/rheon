"""P1b: profile.rs reads a period of a whole number of weeks from Monday 1970-01-05 (MONDAY_NS), and every
other period from the epoch. Is that Polars' t - t.dt.truncate(P), as the docstring says, for 2w, 3w, and
for day multiples (2d, 7d, 14d)?"""
import polars as pl
from datetime import datetime, timedelta
print(pl.__version__)
DAY = 86_400_000_000_000
t = [datetime(2026, 1, 1) + timedelta(hours=7 * i) for i in range(2000)]
df = pl.DataFrame({"t": t}).with_columns(pl.col("t").dt.cast_time_unit("ns"))
ns = pl.col("t").cast(pl.Int64)
for per, p_ns in [("1w", 7 * DAY), ("2w", 14 * DAY), ("3w", 21 * DAY), ("2d", 2 * DAY), ("7d", 7 * DAY), ("14d", 14 * DAY), ("5h", 5 * 3600 * 10**9), ("36h", 36 * 3600 * 10**9)]:
    monday = p_ns % (7 * DAY) == 0     # profile.rs:739
    origin = 4 * DAY if monday else 0
    out = df.select(
        polars=(pl.col("t") - pl.col("t").dt.truncate(per)).dt.total_nanoseconds(),
        rheon=(ns - origin) % p_ns,
    )
    same = (out["polars"] == out["rheon"]).all()
    print(f"period {per:>4}: rheon's phase is Polars' t - truncate: {same}", "" if same else f"(first rows: {out.head(3).rows()})")
