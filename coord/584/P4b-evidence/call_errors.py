"""Two call errors of rp.stream.bars that arrive as Polars' own, run through
the package's Python with the native module stubbed (neither reaches it,
or reaches it only after the error)."""
import sys, types
class _Any(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: 0
sys.modules["rheon._rheon"] = _Any("rheon._rheon")
sys.path.insert(0, ".claude/coord/584/wt-P4b/python")
import polars as pl
from rheon.polars import stream
df = pl.DataFrame({"t": [0, 1], "sym": ["a", "a"], "q": [1.0, 2.0]})
try:
    stream.bars(df.lazy(), clock="t", kind="count", threshold=2, last=pl.col("nope").last())
except Exception as e:
    print("aggregate over a missing column:", type(e).__module__, type(e).__name__, "|", str(e).splitlines()[0][:120])
# The output's select, as `finish` builds it, for an aggregate named as the group column.
finals = [pl.col("sym"), pl.col("bar"), pl.col("_rp_bars_agg0").alias("sym")]
try:
    pl.DataFrame({"sym": ["a"], "bar": [0], "_rp_bars_agg0": [1.0]}).select(finals)
except Exception as e:
    print("aggregate named as the group column:", type(e).__module__, type(e).__name__, "|", str(e).splitlines()[0][:120])
