"""The stream functions' types, as a caller's type checker sees them.

The package ships ``py.typed``, so a caller's mypy reads these signatures.
``bars`` had no overloads and ``merge`` none for lazy streams or a mapping,
so the docstrings' own examples failed mypy (review 584, P6-2): each call
below is the shape its docstring shows, held to the frame type it returns.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from mypy import api

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]

SNIPPET = """
import polars as pl
from rheon import polars as rp

df = pl.DataFrame({"t": [1, 2], "x": [1.0, 2.0]})
lf = df.lazy()
a: pl.DataFrame = rp.stream.bars(df, clock="t", kind="count", threshold=1, c=pl.col("x").last())
b: pl.LazyFrame = rp.stream.bars(lf, clock="t", kind="count", threshold=1)
c: pl.LazyFrame = rp.stream.merge(lf, lf, clock="t")
d: pl.DataFrame = rp.stream.merge(df, df, clock="t")
e: pl.DataFrame = rp.stream.merge({"a": df, "b": df}, clock="t")
f: pl.LazyFrame = rp.stream.merge({"a": lf, "b": lf}, clock="t")
g: pl.LazyFrame = rp.stream.with_windows(lf, clock="t", m=rp.ops.ewm_mean("x", half_life=1.0))
h: pl.DataFrame = rp.stream.refresh_time(
    df, names=["a"], series="s", clock="t", value="x"
)
print(a.rows(), b.collect(), c.collect(), d.rows(), e.rows(), f.collect(), g, h)
"""


def test_the_stream_functions_return_the_frame_they_are_given(tmp_path: Path) -> None:
    path = tmp_path / "snippet.py"
    path.write_text(textwrap.dedent(SNIPPET), encoding="utf-8")
    out, err, status = api.run(
        [
            "--config-file",
            str(REPO / "pyproject.toml"),
            "--no-incremental",
            "--cache-dir",
            str(tmp_path / ".mypy"),
            str(path),
        ]
    )
    assert status == 0, out + err
