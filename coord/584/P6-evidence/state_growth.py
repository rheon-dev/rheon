import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import numpy as np, os, tempfile
d = tempfile.mkdtemp()
def sizes(days):
    n = days * 4
    t = np.arange(n, dtype=float)
    long = pl.DataFrame({"t": t, "day": np.arange(n) // 4, "series": ["A", "B"] * (n // 2), "v": np.ones(n)})
    p = os.path.join(d, f"rt{days}"); rp.stream.refresh_time(long, series="series", names=["A", "B"], clock="t", value="v", group="day", save_state=p)
    a = long.filter(pl.col("series") == "A").select("t", "day", x="v"); b = long.filter(pl.col("series") == "B").select("t", "day", y="v")
    q = os.path.join(d, f"mg{days}"); rp.stream.merge(a, b, clock="t", group="day", carry=["x"], save_state=q)
    r = os.path.join(d, f"ww{days}"); rp.stream.with_windows(long, m=rp.ops.ewm_mean("v", half_life=3.0), clock="t", gap_cap=100.0, group="day", save_state=r)
    s = os.path.join(d, f"bars{days}"); rp.stream.bars(long, clock="t", kind="count", threshold=3, group="day", save_state=s, n=pl.len())
    s2 = os.path.join(d, f"barsm{days}"); rp.stream.bars(long, clock="t", kind="count", threshold=3, group="day", group_close="monotone", save_state=s2, n=pl.len())
    return [os.path.getsize(x) for x in (p, q, r, s, s2)]
print("state bytes for refresh_time(group=day), merge(group=day, carry), with_windows(group=day), bars(group=day), bars(group_close=monotone)")
for days in (10, 100, 1000, 10000):
    print(days, "groups:", sizes(days))
