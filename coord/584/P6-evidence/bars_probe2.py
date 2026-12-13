import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
t = pl.DataFrame({"t": [1, 2, 3, 4, 5, 6], "price": [10.0, 10.5, 10.25, 10.0, 9.75, 10.0], "size": [4.0, 6.0, 3.0, 35.0, 2.0, 8.0]})
for label, kw in [
    ("quantity = tick_sign * size", dict(kind="imbalance", quantity=rp.ops.tick_sign("price") * pl.col("size"), threshold=5.0)),
    ("aggregate over an operator", dict(kind="count", threshold=2, s=rp.ops.ewm_mean("price", half_life=1.0).last())),
    ("threshold = operator", dict(kind="count", threshold=rp.ops.ewm_mean("price", half_life=1.0))),
    ("quantity = shift", dict(kind="sum", quantity=pl.col("size").shift(1), threshold=5.0)),
    ("aggregate mean", dict(kind="count", threshold=2, m=pl.col("price").mean())),
]:
    try:
        print(f"[{label}]", rp.stream.bars(t, clock="t", n=pl.len(), **kw).rows()[:3])
    except Exception as ex:
        print(f"[{label}] {type(ex).__name__}: {str(ex)[:420]}")
