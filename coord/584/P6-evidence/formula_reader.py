import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import numpy as np, datetime as dt, math
from polars.testing import assert_frame_equal
from rheon.polars import _formula as F
df = pl.DataFrame({"x": [1.5, -2.0, None, 4.0, 0.0], "y": [2.0, 3.0, 5.0, None, 1.0], "i": [1, 2, 3, 4, 5], "b": [True, False, None, True, False], "s": ["a", "b", "a", None, "c"],
                   "d": [dt.date(2026, 1, k) for k in range(1, 6)]})
c = pl.col
exprs = {
 "arith": (c("x") + 1) * c("y") / 2 - c("i"),
 "neg": -c("x"), "abs": c("x").abs(), "exp": c("x").exp(), "sqrt": c("y").sqrt(), "log": c("y").log(), "log2": c("y").log(2.0), "log10": c("y").log10(), "log1p": c("y").log1p(),
 "pow": c("x") ** 2, "pow_e": c("y") ** c("x"), "pow_m": c("y").pow(0.5),
 "clip": c("x").clip(-1, 1), "clip_lo": c("x").clip(lower_bound=0.0), "clip_hi": c("x").clip(upper_bound=0.0), "clip_e": c("x").clip(c("i") - 3, c("y")),
 "fill": c("x").fill_null(0.0), "fill_e": c("x").fill_null(c("y")), "isnull": c("x").is_null(), "notnull": c("x").is_not_null(),
 "when": pl.when(c("x") > 0).then(c("x")).otherwise(-1.0), "when2": pl.when(c("x") > 0).then(1).when(c("x") < 0).then(-1).otherwise(0), "when_nootherwise": pl.when(c("b")).then(c("x")),
 "cmp": (c("x") >= c("y")) & (c("i") != 3) | c("b"), "eq_str": c("s") == "a", "cast": c("i").cast(pl.Float64) / 2, "cast_ns": c("s").cast(pl.Float64, strict=False),
 "lit_typed": c("x") + pl.lit(2, dtype=pl.Int32), "lit_np": c("x") * np.float32(1.1), "lit_date": c("d") > dt.date(2026, 1, 3), "lit_bool": c("b") == True, "lit_null": c("x") + pl.lit(None),
 "alias": (c("x") + 1).alias("z"), "int_div_true": c("i") / 2, "bigint": c("i") + 2**62,
}
bad = {
 "not": ~c("b"), "shift": c("x").shift(1), "cum_sum": c("x").cum_sum(), "mean": c("x").mean(), "over": c("x").sum().over("s"), "floordiv": c("i") // 2, "mod": c("i") % 2, "xor": c("b") ^ c("b"),
 "is_nan": c("x").is_nan(), "sin": c("x").sin(), "round": c("x").round(2), "sign": c("x").sign(), "is_finite": c("x").is_finite(), "inf": c("x") + float("inf"), "nan": c("x").fill_null(float("nan")),
 "str": c("s").str.len_chars(), "dt": c("d").dt.weekday(), "is_in": c("i").is_in([1, 2]), "is_between": c("x").is_between(0, 2), "coalesce": pl.coalesce(c("x"), c("y")), "max_h": pl.max_horizontal("x", "y"),
 "len": pl.len(), "all": pl.all(), "rolling": c("x").rolling_mean(2), "cast_dt": c("d").cast(pl.Datetime), "cast_wrap": c("i").cast(pl.Int8, wrap_numerical=True), "lit_list": c("x") + pl.lit([1.0]), "eq_missing": c("x").eq_missing(c("y")),
 "cbrt": c("x").cbrt(), "floor": c("x").floor(), "tanh": c("x").tanh(), "sq": c("x").pow(2).neg() if hasattr(pl.Expr, "neg") else c("x"),
}
ok = 0
for name, e in exprs.items():
    try:
        tree = F.to_tree(e, "t"); back = F.from_tree(tree)
        a = df.select(e.alias("o")); b = df.select(back.alias("o"))
        assert_frame_equal(a, b); ok += 1
    except Exception as ex:
        print(f"ACCEPTED-FORM PROBLEM [{name}] {type(ex).__name__}: {str(ex)[:300]}")
print("round trips equal:", ok, "of", len(exprs))
for name, e in bad.items():
    try:
        tree = F.to_tree(e, "t"); print(f"[{name}] ACCEPTED as {str(tree)[:100]}")
    except Exception as ex:
        m = str(ex); i = m.find("holds "); print(f"[{name}] {type(ex).__name__}: ...{m[i:i+90]}")
