"""X1: P4a-6 adopts one append-only Enum for withheld_reason. What does a reader who
stacks or compares outputs of two releases (the list one reason longer) meet?"""
import polars as pl
print("polars", pl.__version__)
old = pl.Enum(["below_min_weight", "not_identified"])
new = pl.Enum(["below_min_weight", "not_identified", "not_converged"])   # appended
a = pl.DataFrame({"r": ["not_identified", None]}, schema={"r": old})
b = pl.DataFrame({"r": ["not_converged", "below_min_weight"]}, schema={"r": new})
print("dtypes equal:", a.schema == b.schema)
for how in ("vertical", "vertical_relaxed", "diagonal", "diagonal_relaxed"):
    try:
        print(how, "->", pl.concat([a, b], how=how).schema["r"])
    except Exception as e:
        print(how, "-> error:", type(e).__name__, str(e)[:110].replace("\n", " "))
try:
    print("join eq ->", a.join(b, on="r", how="inner").height)
except Exception as e:
    print("join -> error:", type(e).__name__, str(e)[:110].replace("\n", " "))
try:
    print("compare ->", (a["r"] == b["r"]).to_list())
except Exception as e:
    print("compare -> error:", type(e).__name__, str(e)[:110].replace("\n", " "))
# the same with Categorical and with String
ca = a.with_columns(pl.col("r").cast(pl.String).cast(pl.Categorical)); cb = b.with_columns(pl.col("r").cast(pl.String).cast(pl.Categorical))
print("categorical dtypes equal:", ca.schema == cb.schema, "| concat ->", pl.concat([ca, cb]).schema["r"], "| filter by literal ->", pl.concat([ca, cb]).filter(pl.col("r") == "not_converged").height)
print("enum filter by a literal outside the list ->", end=" ")
try:
    print(a.filter(pl.col("r") == "not_converged").height)
except Exception as e:
    print("error:", type(e).__name__, str(e)[:110].replace("\n", " "))
import io
buf = io.BytesIO(); a.write_parquet(buf); buf.seek(0); print("parquet round trip of the Enum ->", pl.read_parquet(buf).schema["r"])
