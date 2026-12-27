"""A lazy query that keeps only a model's output still reads every column the
model names: Polars asks the source for the columns selected, and the source
adds the ones the specs read."""

import inspect
import math

import numpy as np
import polars as pl
import pytest

import rheon
import rheon.polars as rp
from rheon.polars._frame import _MODEL_COLUMN_KEYS

TIER = "essential"


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    rng = np.random.default_rng(11)
    n = 400
    x = rng.normal(size=n)
    off = rng.normal(scale=0.5, size=n)
    exposure = rng.uniform(0.5, 2.0, size=n)
    latent = 0.3 + 0.8 * x + off + rng.normal(scale=0.7, size=n)
    lo, hi = -1.0 + 0.2 * off, 1.5 + 0.2 * off
    return pl.DataFrame(
        {
            "x": x,
            "off": off,
            "off_b": -off,
            "off_c": off / 2,
            "exposure": exposure,
            "lo": lo,
            "hi": hi,
            "limited": np.clip(latent, lo, hi),
            "count": rng.poisson(exposure * np.exp(0.2 + 0.4 * x + off)).astype(float),
            "class": np.array(["a", "b", "c"])[rng.integers(0, 3, size=n)],
        }
    )


CLASSES = ["a", "b", "c"]
SPECS = {
    "glm": lambda: rheon.spec.glm(
        "m",
        half_life=200.0,
        targets=["count"],
        features=["x"],
        family="poisson",
        offset="off",
        exposure="exposure",
    ),
    "ordinal": lambda: rheon.spec.ordinal(
        "m", half_life=200.0, features=["x"], label="class", classes=CLASSES, offset="off"
    ),
    "multinomial": lambda: rheon.spec.multinomial(
        "m",
        half_life=200.0,
        features=["x"],
        label="class",
        classes=CLASSES,
        offset=["off", "off_b", "off_c"],
    ),
    "tobit": lambda: rheon.spec.tobit(
        "m",
        half_life=200.0,
        targets=["limited"],
        features=["x"],
        left_column="lo",
        right_column="hi",
        offset="off",
    ),
}


@pytest.mark.parametrize("kind", SPECS)
@pytest.mark.parametrize("source", ["memory", "parquet"])
def test_selecting_the_output_alone_reads_the_models_columns(kind, source, frame, tmp_path):
    spec = SPECS[kind]()
    if source == "parquet":
        frame.write_parquet(tmp_path / "rows.parquet")
        lf = pl.scan_parquet(tmp_path / "rows.parquet")
    else:
        lf = frame.lazy()
    whole = rp.ModelBank([spec]).fit_predict(frame).select("m")
    alone = lf.rheon.fit_predict([spec]).select("m").collect()
    assert alone.equals(whole)
    pred = whole["m"].struct.unnest().select(pl.selectors.float()).to_series(0)
    assert any(v is not None and math.isfinite(v) for v in pred)


def test_every_option_that_names_a_column_is_read():
    """A builder's option called an offset, an exposure or `*_column` names an
    input column; one that is missing here would be left out of the query."""
    named = {
        option
        for name, builder in inspect.getmembers(rheon.spec, inspect.isfunction)
        if not name.startswith("_")
        for option in inspect.signature(builder).parameters
        if option in ("offset", "exposure") or option.endswith("_column")
    }
    assert named
    assert named <= set(_MODEL_COLUMN_KEYS)
