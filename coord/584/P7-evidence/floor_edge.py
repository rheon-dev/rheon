"""P7: eval._floor_edge (eval.py:1890-1896), the window edge of an Int64 clock, verbatim."""
import polars as pl

def _floor_edge(value, whole):
    rest = value % whole
    return value - rest, value < pl.lit(-(2**63), pl.Int64) + rest

lo = -(2**63)
df = pl.DataFrame({"t": [lo, lo + 1, lo + 99, lo + 100, -201, -200, -120, -1, 0, 1, 99, 100, 2**63 - 1]}, schema={"t": pl.Int64})
for whole in (100, 7, 2**62):
    start, below = _floor_edge(pl.col("t"), whole)
    out = df.with_columns(start.alias("start"), below.alias("below"))
    bad = []
    for t, s, b in out.rows():
        want = (t // whole) * whole          # Python's floor
        if want < lo:
            if not b:
                bad.append((t, s, b, "should be below"))
        elif b or s != want:
            bad.append((t, s, b, want))
    print(f"whole={whole}: {'ok' if not bad else bad}")
