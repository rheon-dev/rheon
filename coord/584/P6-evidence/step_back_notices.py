import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import warnings
t = [0.0, 1.0, 0.5, 2.0, 3.0, 2.5, 4.0, 5.0, 4.5, 6.0, 7.0, 6.5]
df = pl.DataFrame({"t": t, "x": [float(i) for i in range(12)], "y": [float(i) for i in range(12)], "series": ["A", "B"] * 6})
def count(label, fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    rw = [x for x in w if issubclass(x.category, rheon.ReadinessWarning)]
    print(f"{label}: {len(rw)} ReadinessWarning(s); first: {str(rw[0].message)[:150] if rw else None}")
    return out
count("with_windows chunk 3", lambda: rp.stream.with_windows(df, m=rp.ops.ewm_mean("x", half_life=2.0), clock="t", gap_cap=10.0, on_step_back="skip", chunk_size=3))
count("bars chunk 3", lambda: rp.stream.bars(df, clock="t", kind="count", threshold=2, on_step_back="skip", chunk_size=3, n=pl.len()))
count("refresh_time chunk 3", lambda: rp.stream.refresh_time(df, series="series", names=["A", "B"], clock="t", value="x", on_step_back="skip", chunk_size=3))
count("merge chunk 3", lambda: rp.stream.merge(df, df.head(2), clock="t", on_step_back="skip", chunk_size=3))
spec = rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=10.0, clock="t", gap_cap=10.0, on_step_back="skip")
count("lf.rheon.fit_predict chunk 3", lambda: df.lazy().rheon.fit_predict([spec], chunk_size=3).collect())
def bank():
    b = rp.ModelBank([spec])
    for i in range(0, 12, 3): b.fit_predict(df.slice(i, 3))
count("ModelBank.fit_predict x4", bank)
