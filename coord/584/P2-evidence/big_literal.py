"""P2-2: a Dyn Int literal above i64::MAX. Polars compares it as an integer;
formula.rs's Literal::from_json reads it with as_i64() -> None -> as_f64(), a double."""
import polars as pl
ids = [2**64 - 1, 2**64 - 2, 2**64 - 1025, 2**63 + 1, 2**63]
df = pl.DataFrame({"id": pl.Series(ids, dtype=pl.UInt64)})
for lit in (2**64 - 1, 2**63 + 1):
    exact = df.select((pl.col("id") == lit).alias("polars")).to_series().to_list()
    # what the rebuilt expression compares: the literal as the nearest double (Rust lit(f64), a Dyn Float)
    as_float = df.select((pl.col("id") == float(lit)).alias("float")).to_series().to_list()
    print(lit, "float(lit) =", repr(float(lit)))
    print("  Polars, the expression as written :", exact)
    print("  the literal read as a double      :", as_float)
