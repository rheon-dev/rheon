"""P5: what Polars' own writers write for a zoned Datetime, against the
runner's `temporal_text` (UTC with +0000 / +00:00)."""
import io
from datetime import datetime
import polars as pl

df = pl.DataFrame({"t": [datetime(2024, 10, 27, 0, 30)]}).with_columns(
    pl.col("t").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Amsterdam")
)
print("polars", pl.__version__)
print("csv   :", df.write_csv().splitlines()[1])
buf = io.BytesIO(); df.write_ndjson(buf); print("ndjson:", buf.getvalue().decode().strip())
print("runner csv   : 2024-10-27T00:30:00.000000+0000   (temporal_text, runner.rs)")
print("runner ndjson: 2024-10-27T00:30:00+00:00")
