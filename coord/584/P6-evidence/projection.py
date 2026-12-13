import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import numpy as np, warnings
from polars.testing import assert_frame_equal
rng = np.random.default_rng(3)
n = 400
df = pl.DataFrame({
    "t": np.arange(n, dtype=float) // 2, "sym": (["A", "B"] * (n // 2)),
    "x": rng.normal(size=n), "y": rng.normal(size=n), "w": rng.uniform(0.5, 2, n),
    "f": rng.normal(size=n), "e": np.arange(n, dtype=float) // 2 - rng.uniform(0, 1, n),
    "ev": rng.uniform(size=n) < 0.05, "isref": (["A", "B"] * (n // 2)),
}).with_columns(f=pl.when(pl.int_range(pl.len()) % 17 == 3).then(float("nan")).otherwise(pl.col("f")),
                x=pl.when(pl.int_range(pl.len()) % 23 == 5).then(None).otherwise(pl.col("x")))
o = rp.ops
X = o.unknown()
forms = dict(
    a=o.ewm_mean("x", half_life=3.0), b=o.ewm_sum(pl.col("x") * pl.col("w"), half_life=3.0, window_size=5.0, reverse=True),
    c=o.ewm_var("x", half_life=4.0), d=o.rolling_max("x", since=pl.col("ev")), e_=o.rolling_quantile("x", quantile=0.5, window_size=6.0),
    g=o.ewm_moments({"x": 1, "y@1": 1}, half_life=5.0), h=o.cross_mean("x", weight="w"), i=o.cross_ref("x", where=pl.col("isref") == "A"),
    j=o.ewm_profile("x", period=8.0, half_life=20.0, bins=4, weight="w"), k=o.tick_sign("y"), l=o.run_length("ev"),
    m=o.clock_lag("t", "e", half_life=10.0), nn=o.clock_step("e", half_life=10.0),
    p=o.invert(X * X * X + X, "y", -5.0, 5.0, increasing=True), q=o.increment("y"),
)
kw = dict(clock="t", gap_cap=10.0, group="sym")
full = rp.stream.with_windows(df.lazy(), **forms, **kw).collect()
names = list(forms)
proj = rp.stream.with_windows(df.lazy(), **forms, **kw).select(names).collect()
assert_frame_equal(full.select(names), proj); print("projection: every operator kind equal under select(outputs)")
for nm in names:
    one = rp.stream.with_windows(df.lazy(), **forms, **kw).select(nm).collect()
    assert_frame_equal(full.select(nm), one)
print("projection: each single output equal")
# like=: the spec's features and weight decide which rows a look-ahead window skips
spec = rp.spec.ewridge("m", targets=["y"], features=["f"], half_life=50.0, weight="w", clock="t", gap_cap=10.0, group="sym")
fl = rp.stream.with_windows(df.lazy(), tgt=o.ewm_sum("y", half_life=3.0, window_size=5.0, reverse=True), like=spec)
a = fl.collect().select("tgt"); b = fl.select("tgt").collect()
assert_frame_equal(a, b); print("projection under like=: equal; nulls", a["tgt"].null_count())
# predicate + slice pushdown
ww = rp.stream.with_windows(df.lazy(), **forms, **kw)
assert_frame_equal(ww.filter(pl.col("a") > 0).collect(), full.filter(pl.col("a") > 0))
assert_frame_equal(ww.head(37).collect(), full.head(37))
assert_frame_equal(ww.filter(pl.col("a") > 0).head(11).collect(), full.filter(pl.col("a") > 0).head(11))
assert_frame_equal(ww.head(50).filter(pl.col("a") > 0).collect(), full.head(50).filter(pl.col("a") > 0))
assert_frame_equal(ww.tail(13).collect(), full.tail(13))
assert_frame_equal(ww.slice(20, 30).collect(), full.slice(20, 30))
print("with_windows pushdowns: equal")
# the same for bars, merge and refresh_time
bars = lambda: rp.stream.bars(df.lazy(), clock="t", kind="sum", quantity="w", threshold=5.0, group="sym", hi=pl.col("y").max(), n=pl.len())
fb = bars().collect()
assert_frame_equal(bars().select("hi", "bar").collect(), fb.select("hi", "bar"))
assert_frame_equal(bars().filter(pl.col("n") > 3).head(5).collect(), fb.filter(pl.col("n") > 3).head(5))
assert_frame_equal(bars().head(7).filter(pl.col("n") > 3).collect(), fb.head(7).filter(pl.col("n") > 3))
assert_frame_equal(bars().slice(3, 4).collect(), fb.slice(3, 4))
print("bars pushdowns: equal")
A = df.filter(pl.col("sym") == "A").select("t", "x"); Bf = df.filter(pl.col("sym") == "B").select("t", "y")
mg = lambda: rp.stream.merge({"a": A.lazy(), "b": Bf.lazy()}, clock="t", carry=["x"])
fm = mg().collect()
assert_frame_equal(mg().select("x", "source").collect(), fm.select("x", "source"))
assert_frame_equal(mg().filter(pl.col("source") == "b").head(9).collect(), fm.filter(pl.col("source") == "b").head(9))
assert_frame_equal(mg().head(9).filter(pl.col("source") == "b").collect(), fm.head(9).filter(pl.col("source") == "b"))
assert_frame_equal(mg().slice(5, 20).collect(), fm.slice(5, 20))
ref = pl.concat([A.with_columns(source=pl.lit("a")), Bf.with_columns(source=pl.lit("b"))], how="diagonal").sort("t", maintain_order=True)
assert_frame_equal(fm.select("t", "y", "source"), ref.select("t", "y", "source"))
print("merge pushdowns and the diagonal-concat sort: equal")
long = df.select("t", series=pl.col("sym"), v=pl.col("y"))
rt_ = lambda: rp.stream.refresh_time(long.lazy(), series="series", names=["A", "B"], clock="t", value="v", age=True)
fr = rt_().collect()
assert_frame_equal(rt_().select("A_value", "B_age").collect(), fr.select("A_value", "B_age"))
assert_frame_equal(rt_().filter(pl.col("A_value") > 0).head(9).collect(), fr.filter(pl.col("A_value") > 0).head(9))
assert_frame_equal(rt_().slice(5, 20).collect(), fr.slice(5, 20))
print("refresh_time pushdowns: equal")
# the streaming engine
assert_frame_equal(ww.collect(engine="streaming"), full); assert_frame_equal(bars().collect(engine="streaming"), fb); assert_frame_equal(mg().collect(engine="streaming"), fm)
print("streaming engine: equal")
