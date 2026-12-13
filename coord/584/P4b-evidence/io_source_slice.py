"""What Polars 2.0.0 hands an IO source under filter+head, and whether it
re-applies a slice when the source returns more rows than n_rows."""
import polars as pl
from polars.io.plugins import register_io_source

def make(extra):
    calls = []
    def source(with_columns, predicate, n_rows, batch_size):
        calls.append((with_columns, None if predicate is None else str(predicate), n_rows))
        df = pl.DataFrame({"a": list(range(10)), "ok": [i % 2 == 0 for i in range(10)]})
        # a source that overshoots n_rows by `extra`
        if n_rows is not None:
            df = df.head(n_rows + extra)
        if predicate is not None:
            df = df.filter(predicate)
        yield df
    lf = register_io_source(source, schema={"a": pl.Int64, "ok": pl.Boolean}, validate_schema=True)
    return lf, calls

for engine in ("in-memory", "streaming"):
    lf, calls = make(3)
    out = lf.head(4).collect(engine=engine)
    print(engine, "head(4), source overshoots by 3 ->", out.height, "rows; calls", calls)
    lf, calls = make(0)
    out = lf.filter(pl.col("ok")).head(3).collect(engine=engine)
    print(engine, "filter.head(3) ->", out["a"].to_list(), "calls", calls)
    lf, calls = make(0)
    out = lf.head(3).filter(pl.col("ok")).collect(engine=engine)
    print(engine, "head(3).filter ->", out["a"].to_list(), "calls", calls)
