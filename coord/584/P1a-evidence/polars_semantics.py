"""What Polars 2.0.0 itself does, for each 'as Polars' claim in rp.ops' window operators."""
import inspect, math
import polars as pl
print("polars", pl.__version__)
E = pl.Expr
for name in ["ewm_mean", "ewm_mean_by", "ewm_sum_by", "ewm_var", "ewm_std", "rolling_sum_by", "rolling_mean_by",
             "rolling_max_by", "rolling_min_by", "rolling_quantile_by", "rolling_rank_by", "rolling_std_by", "rolling_var_by"]:
    f = getattr(E, name, None)
    print(name, "MISSING" if f is None else str(inspect.signature(f)))

print("\n-- C. rolling_sum_by on an empty window (closed='left', first row) and all-null window")
df = pl.DataFrame({"t": [0, 1, 1, 2, 5], "x": [1.0, None, 2.0, 3.0, None]})
for ms in [None, 0, 1]:
    kw = {} if ms is None else {"min_samples": ms}
    print("min_samples", ms, df.select(pl.col("x").rolling_sum_by("t", "2i", closed="left", **kw))["x"].to_list(),
          df.select(pl.col("x").rolling_sum_by("t", "1i", closed="right", **kw))["x"].to_list())

print("\n-- A. ewm_mean_by with a null and a repeated stamp")
df = pl.DataFrame({"t": [0, 1, 2, 4, 4, 6], "x": [1.0, 2.0, None, 4.0, 10.0, 3.0]})
print(df.select(pl.col("x").ewm_mean_by("t", half_life="1i"))["x"].to_list())
# rheon's reading: a value is held from the last valued row; the null row gives the standing value
y = None; last_t = None; out = []
for t, x in zip(df["t"], df["x"]):
    if x is None: out.append(y); continue
    if y is None: y = x
    else:
        a = 1 - 0.5 ** ((t - last_t) / 1.0); y = a * x + (1 - a) * y
    last_t = t; out.append(y)
print("held-from-last-valued", out)

if hasattr(E, "ewm_sum_by"):
    print("\n-- B. ewm_sum_by with a null and a repeated stamp")
    print(df.select(pl.col("x").ewm_sum_by("t", half_life="1i"))["x"].to_list())

print("\n-- D. ewm_var / ewm_std first row, adjust False")
d2 = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
print(d2.select(pl.col("x").ewm_var(half_life=1.0, adjust=False))["x"].to_list())
print(d2.select(pl.col("x").ewm_var(half_life=1.0, adjust=False, bias=True))["x"].to_list())

print("\n-- ewm_mean_by on a unit clock == ewm_mean(adjust=False)?")
import random
random.seed(1)
xs = [random.gauss(0, 1) for _ in range(300)]
d3 = pl.DataFrame({"t": list(range(300)), "x": xs})
a = d3.select(pl.col("x").ewm_mean_by("t", half_life="3i"))["x"].to_list()
b = d3.select(pl.col("x").ewm_mean(half_life=3.0, adjust=False))["x"].to_list()
print("max abs diff", max(abs(p - q) for p, q in zip(a, b)), "bit-equal rows", sum(p == q for p, q in zip(a, b)), "of", len(a))

print("\n-- E. ewm_mean(adjust=True, ignore_nulls=False) with nulls")
d4 = pl.DataFrame({"x": [None, 1.0, 2.0, None, None, 4.0, 3.0]})
print(d4.select(pl.col("x").ewm_mean(half_life=2.0, adjust=True, ignore_nulls=False))["x"].to_list())
print(d4.select(pl.col("x").ewm_mean(half_life=2.0, adjust=True, ignore_nulls=True))["x"].to_list())

print("\n-- G/H. signed zeros")
dz = pl.DataFrame({"t": [0, 1, 2, 3], "x": [0.0, -0.0, 0.0, -0.0]})
mx = dz.select(pl.col("x").rolling_max_by("t", "2i"))["x"].to_list()
mn = dz.select(pl.col("x").rolling_min_by("t", "2i"))["x"].to_list()
print("max", [math.copysign(1, v) for v in mx], "min", [math.copysign(1, v) for v in mn])
print("rank", dz.select(pl.col("x").rolling_rank_by("t", "4i"))["x"].to_list())
print("NaN in rolling_max_by", pl.DataFrame({"t": [0, 1, 2], "x": [1.0, float("nan"), 0.5]}).select(pl.col("x").rolling_max_by("t", "2i"))["x"].to_list())
print("null row in rolling_max_by", pl.DataFrame({"t": [0, 1, 2], "x": [1.0, None, 0.5]}).select(pl.col("x").rolling_max_by("t", "2i"))["x"].to_list())
print("null row in rolling_quantile_by", pl.DataFrame({"t": [0, 1, 2], "x": [1.0, None, 0.5]}).select(pl.col("x").rolling_quantile_by("t", "2i", quantile=0.5))["x"].to_list())
print("null row in rolling_rank_by", pl.DataFrame({"t": [0, 1, 2], "x": [1.0, None, 0.5]}).select(pl.col("x").rolling_rank_by("t", "2i"))["x"].to_list())
print("null row in rolling_sum_by", pl.DataFrame({"t": [0, 1, 2], "x": [1.0, None, 0.5]}).select(pl.col("x").rolling_sum_by("t", "2i"))["x"].to_list())
