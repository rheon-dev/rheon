"""The compiled bindings' own behaviour where no other test reaches it: inputs
in a type the engine casts, instruments that are not finite, a classifier's
states merged, and the LightGBM and sampler handles."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp
from rheon import _rheon as native
from rheon.polars import _gbdt

TIER = "essential"


def _two_specs(dtype: type[pl.DataType] = pl.Float64, n: int = 400) -> pl.DataFrame:
    """Two specs' output columns for the target ``y`` and an instrument ``z``,
    with values exact in float32, so a cast loses nothing."""
    rng = np.random.default_rng(3)
    draws = rng.standard_normal((3, n)).astype(np.float32).astype(np.float64)
    ra, rb, z = draws[0], 2.0 * draws[1], draws[2]
    return pl.DataFrame(
        {
            "a": pl.DataFrame({"resid_y": ra}, schema={"resid_y": dtype}).to_struct("a"),
            "b": pl.DataFrame({"resid_y": rb}, schema={"resid_y": dtype}).to_struct("b"),
            "z": z,
        }
    )


def _gw(df: pl.DataFrame, half_life: float | None) -> pl.DataFrame:
    return rp.eval.giacomini_white(
        df, a="a", b="b", targets=["y"], instruments=["z"], half_life=half_life
    )


@pytest.mark.parametrize("half_life", [None, 50.0])
def test_giacomini_white_reads_float32_residuals_as_float64(half_life: float | None) -> None:
    got = _gw(_two_specs(pl.Float32), half_life)
    assert got.equals(_gw(_two_specs(), half_life))


@pytest.mark.parametrize("half_life", [None, 50.0])
def test_an_instrument_that_is_not_finite_drops_its_row_as_a_missing_one(
    half_life: float | None,
) -> None:
    df = _two_specs()
    at = pl.int_range(pl.len()).is_in([7, 60, 201])

    def run(value: float | None) -> pl.DataFrame:
        holed = df.with_columns(z=pl.when(at).then(pl.lit(value, dtype=pl.Float64)).otherwise("z"))
        # The statistic alone: the input columns beside it hold the holes.
        return _gw(holed, half_life).drop("z", strict=False)

    missing = run(None)
    assert run(float("inf")).equals(missing)
    assert run(float("nan")).equals(missing)


def test_the_runner_reads_group_ids_of_any_integer_type() -> None:
    d = pl.Series("d", np.random.default_rng(5).standard_normal(120))
    gids = [i % 2 for i in range(120)]

    def summary(dtype: type[pl.DataType]) -> list[tuple[int, int, float | None]]:
        runner = native.GwRunner(0, 1, 1, 1, 1.0)
        runner.step_summary(d, [], pl.Series("g", gids, dtype=dtype))
        return runner.summary(10)

    assert summary(pl.Int64) == summary(pl.UInt32)


def test_the_runner_reads_float32_differences_as_float64() -> None:
    d = pl.Series("d", np.random.default_rng(7).standard_normal(120), dtype=pl.Float32)

    def summary(values: pl.Series) -> list[tuple[int, int, float | None]]:
        runner = native.GwRunner(0, 1, 1, 1, 1.0)
        runner.step_summary(values, [])
        return runner.summary(10)

    assert summary(d) == summary(d.cast(pl.Float64))


def test_classification_metrics_read_float32_probabilities_and_integer_labels() -> None:
    rng = np.random.default_rng(11)
    p = rng.random(500).astype(np.float32)
    y = (rng.random(500) < p).astype(np.int8)
    narrow = pl.DataFrame({"p": p, "y": y}, schema={"p": pl.Float32, "y": pl.Int8})
    wide = narrow.cast(pl.Float64)
    want = rp.eval.classification_metrics(wide, pred="p", target="y")
    got = rp.eval.classification_metrics(narrow, pred="p", target="y")
    assert got.equals(want)


@pytest.mark.parametrize("bins_only", [False, True])
def test_merged_classification_states_hold_both_parts_rows(bins_only: bool) -> None:
    rng = np.random.default_rng(13)
    p = pl.Series("p", rng.random(300))
    y = pl.Series("y", (rng.random(300) < 0.4).astype(np.float64))

    def state(lo: int, hi: int) -> native.ClassMetrics:
        acc = native.ClassMetrics(bins=5, bins_only=bins_only)
        acc.update_batch(p[lo:hi], y[lo:hi])
        return acc

    merged, whole = state(0, 120), state(0, 300)
    merged.merge(state(120, 300))
    assert merged.n == 300
    # Counts and weights are exact; the means are sums in another order.
    for got, want in zip(merged.bins(), whole.bins(), strict=True):
        assert got[:4] == want[:4]
        assert got[4:] == pytest.approx(want[4:], rel=1e-12)


def test_classification_states_of_two_kinds_do_not_merge() -> None:
    full = native.ClassMetrics(bins=5, bins_only=False)
    bins = native.ClassMetrics(bins=5, bins_only=True)
    with pytest.raises(ValueError, match="bins-only"):
        full.merge(bins)


@pytest.mark.parametrize(
    ("kinds", "levels"), [(["num", "num"], [0]), (["num"], [0, 0])], ids=["kinds", "levels"]
)
def test_a_sampler_given_lengths_that_disagree_is_refused(
    kinds: list[str], levels: list[int]
) -> None:
    with pytest.raises(Exception, match="1 names, .* kinds and .* level counts"):
        native.GbdtSampler(["x"], kinds, levels, "y", None, 100, 0, 1)


def test_the_memory_read_is_the_machines() -> None:
    free = native.gbdt_available_memory()
    assert free > 1 << 24
    if hasattr(os, "sysconf"):
        assert free <= os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


@pytest.mark.parametrize("engine", ["native", "python"])
def test_an_empty_source_is_refused_by_name(engine: Literal["native", "python"]) -> None:
    empty = pl.DataFrame(schema={"x": pl.Float64, "y": pl.Float64})
    with pytest.raises(ValueError, match="the source has no rows"):
        _gbdt.xgboost_matrix(empty, label="y", features=["x"], engine=engine)


def test_the_installed_lightgbm_takes_an_arrow_stream() -> None:
    import lightgbm as lgb

    from rheon.polars._gbdt import _library_path

    lib = native.GbdtLightgbm(_library_path(lgb.basic._LIB), lgb.__version__)
    version = tuple(int(part) for part in lgb.__version__.split(".")[:2])
    assert lib.has_arrow == (version >= (4, 7))


#: Every function the engine calls from LightGBM but the Arrow stream one.
OLDER_LIGHTGBM = [
    "LGBM_GetLastError",
    "LGBM_GetSampleCount",
    "LGBM_SampleIndices",
    "LGBM_DatasetCreateFromSampledColumn",
    "LGBM_DatasetCreateByReference",
    "LGBM_DatasetInitStreaming",
    "LGBM_DatasetPushRowsWithMetadata",
    "LGBM_DatasetMarkFinished",
    "LGBM_DatasetGetField",
    "LGBM_DatasetSetField",
    "LGBM_DatasetSetFeatureNames",
    "LGBM_DatasetFree",
    "LGBM_DatasetGetNumData",
]


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("cc") is None, reason="needs cc")
def test_a_lightgbm_without_the_arrow_stream_function_says_so(tmp_path: Path) -> None:
    source = tmp_path / "older.c"
    source.write_text(
        "".join(f"int {name}(void) {{ return 0; }}\n" for name in OLDER_LIGHTGBM),
        encoding="utf-8",
    )
    library = tmp_path / "lib_older_lightgbm.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-o", str(library), str(source)], check=True)
    assert native.GbdtLightgbm(str(library), "4.6.0").has_arrow is False


@pytest.mark.parametrize("threads", [0, -1])
def test_the_compiled_entry_points_refuse_a_thread_count_below_one_too(threads: int) -> None:
    # The bindings' `threads_arg`: the Python wrappers refuse these before it.
    # Below 1 is refused as not a number of threads, never as too many.
    with pytest.raises(ValueError, match=f"threads: {threads} is not a number of threads"):
        native.thread_pool_size(threads)


def test_a_sampler_counts_the_rows_offered() -> None:
    sampler = native.GbdtSampler(["x"], ["float"], [0], "y", None, 4, 0, 1)
    assert sampler.rows_seen == 0
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [0.0, 1.0, 0.0]})
    sampler.push(frame)
    sampler.push(frame)
    assert sampler.rows_seen == 6
