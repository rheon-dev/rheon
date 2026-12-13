"""P7: metrics(quantiles=...) joins the pinball frame, rebuilt from Python rows, onto the
scores by the keys. Which key dtypes survive the round trip through Python objects?"""
import datetime as dt
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import polars as pl
from load_intervals import load, scored, weighed

m = load()
n = 60
base = pl.DataFrame({
    "y": [float(i % 7) for i in range(n)],
    "m": [{"pred_y": float((i * 3) % 5)} for i in range(n)],
})
slots = [("pred_y", "y", pl.col("y"))]

def run(label, keycol):
    df = base.with_columns(keycol.alias("g"))
    keys = ["slot", "target", "g"]
    # the scores frame as eval._scores returns it: keys in the frame's own dtypes
    res = (df.select("g", pl.lit("pred_y").alias("slot"), pl.lit("y").alias("target"))
             .group_by(keys).agg(pl.len().alias("n")).sort(keys))
    try:
        q = m.pinball_and_d2_frame(df, "m", slots, ["g"], keys, [0.5], 1, scored_fn=scored, weighed_fn=weighed)
        out = res.join(q, on=keys, how="left", maintain_order="left")
        print(f"{label:28s} res.g={res.schema['g']!s:22s} q.g={q.schema['g']!s:22s} ->",
              out.select("g", "n", "pinball_q0.5").rows())
    except Exception as e:
        print(f"{label:28s} RAISES {type(e).__name__}: {str(e)[:150]}")

idx = pl.int_range(pl.len())
run("String", pl.when(idx % 2 == 0).then(pl.lit("a")).otherwise(pl.lit("b")))
run("Int64", (idx % 2).cast(pl.Int64))
run("Int32", (idx % 2).cast(pl.Int32))
run("UInt8", (idx % 2).cast(pl.UInt8))
run("Float32", (idx % 2).cast(pl.Float32))
run("Categorical", pl.when(idx % 2 == 0).then(pl.lit("a")).otherwise(pl.lit("b")).cast(pl.Categorical))
run("Enum", pl.when(idx % 2 == 0).then(pl.lit("a")).otherwise(pl.lit("b")).cast(pl.Enum(["a", "b"])))
run("String with a null key", pl.when(idx % 2 == 0).then(pl.lit("a")).otherwise(pl.lit(None, dtype=pl.String)))
run("Date", pl.when(idx % 2 == 0).then(pl.lit(dt.date(2024, 1, 1))).otherwise(pl.lit(dt.date(2024, 1, 2))))
run("Datetime(ns)", pl.when(idx % 2 == 0).then(pl.lit(dt.datetime(2024, 1, 1))).otherwise(pl.lit(dt.datetime(2024, 1, 2))).cast(pl.Datetime("ns")))
run("Datetime(us)", pl.when(idx % 2 == 0).then(pl.lit(dt.datetime(2024, 1, 1))).otherwise(pl.lit(dt.datetime(2024, 1, 2))).cast(pl.Datetime("us")))
run("Datetime(ms)", pl.when(idx % 2 == 0).then(pl.lit(dt.datetime(2024, 1, 1))).otherwise(pl.lit(dt.datetime(2024, 1, 2))).cast(pl.Datetime("ms")))
run("Datetime(us, UTC)", pl.when(idx % 2 == 0).then(pl.lit(dt.datetime(2024, 1, 1))).otherwise(pl.lit(dt.datetime(2024, 1, 2))).cast(pl.Datetime("us", "UTC")))
run("Duration(ns)", pl.when(idx % 2 == 0).then(pl.lit(dt.timedelta(days=1))).otherwise(pl.lit(dt.timedelta(days=2))).cast(pl.Duration("ns")))
run("Boolean", idx % 2 == 0)
