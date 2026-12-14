"""A saved bank keeps the defaults it was built under.

A setting a spec leaves out takes a default chosen in the library. The bank
writes each default it resolved into the state it saves, so a release that
moves a default moves new banks only: a saved bank goes on under the value
it was built with. These tests move a default the way a later release, or a
caller's own builder, would -- a builder whose default is flipped -- and
check that the saved bank goes on to the bit, that a new bank takes the new
value, and that the load still compares what the specs mean: a default
spelled out is the default, and another value is refused.
"""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np
import polars as pl
import polars.testing as plt
import pytest

import rheon
from rheon import polars as rp

TIER = "essential"

SAVED_AT = 150


def _frame(n: int, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    slope = np.where(np.arange(n) < 200, 1.0, -2.0)
    y = slope * x0 + 0.5 * x1 + 0.3 * rng.normal(size=n)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y})


def _builder(**defaults: object):  # type: ignore[no-untyped-def]
    """`rheon.spec.ewridge` with the given keywords as its defaults: a
    caller's builder, or this library's at another release."""
    return functools.partial(rheon.spec.ewridge, **defaults)


def _spec(build) -> dict:  # type: ignore[no-untyped-def]
    return build(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=40.0,
        emit_drift=True,
        emit_sigma=True,
    )


def _saved(spec: dict) -> tuple[bytes, pl.DataFrame]:
    df = _frame(400)
    bank = rp.ModelBank([spec])
    bank.fit_predict(df.head(SAVED_AT))
    data = bank.save_bytes()
    return data, bank.fit_predict(df.slice(SAVED_AT))


def test_a_flipped_builder_default_moves_new_banks_only() -> None:
    """A bank saved while its builder's default was 0.01 (at threshold 8.0)
    goes on at 0.01 under the builder that leaves it out, and says so; a new
    bank of that builder takes the library's 0.5."""
    old = _spec(_builder(drift_delta=0.01, drift_threshold=8.0))
    new = _spec(_builder())
    assert "drift_delta" not in {k for k, v in new.items() if v is not None}
    data, went_on = _saved(old)
    loaded = rp.ModelBank.load_bytes(data, [new])
    with pytest.warns(rheon.ReadinessWarning, match=r"drift_delta goes on at 0\.01"):
        resumed = loaded.fit_predict(_frame(400).slice(SAVED_AT))
    plt.assert_frame_equal(resumed, went_on)
    # The bank shows the spec as the caller gave it; the file keeps the pin.
    assert loaded.specs == [new]
    again = rp.ModelBank.load_bytes(loaded.save_bytes(), [new])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rheon.ReadinessWarning)
        assert again.fit_predict(_frame(400).slice(SAVED_AT)).height == 250
    _, fresh = _saved(new)
    assert not fresh.equals(went_on), "the library's default is not the old builder's"


def test_a_default_spelled_out_loads_and_another_value_is_refused() -> None:
    plain = _spec(_builder())
    data, went_on = _saved(plain)
    for key, value, another in [
        ("ridge_factor", 1e-6, 1e-3),
        ("drift_delta", 0.5, 1.0),
        ("drift_threshold", 8.0, 20.0),
        ("drift_options", {"cap": 4.0}, {"cap": float("inf")}),
        ("min_settled_frac", 0.0, 0.5),
        ("max_error_inflation", math.sqrt(2.0), 2.0),
    ]:
        spelled = _spec(_builder(**{key: value}))
        loaded = rp.ModelBank.load_bytes(data, [spelled])
        plt.assert_frame_equal(loaded.fit_predict(_frame(400).slice(SAVED_AT)), went_on)
        other = _spec(_builder(**{key: another}))
        with pytest.raises(ValueError, match=f"do not match.*{key}"):
            rp.ModelBank.load_bytes(data, [other])


def test_shrinkage_target_and_dependence_measures_pin_on_save_and_load() -> None:
    """COV-01 and COV-02: a bank saved with explicit old defaults
    (``shrinkage_target="identity"`` or ``measures=["mi"]``) resumes under
    specs that omit them and emits a ReadinessWarning naming the moved key;
    spelling out the saved value loads silently and spelling out another value
    is refused."""
    df = _frame(400)
    # 1. ew_cov shrinkage_target
    cov_old = rp.spec.ew_cov(
        "c",
        features=["x0", "x1"],
        stats=["cov", "corr", "shrinkage"],
        half_life=40.0,
        shrinkage="ledoit_wolf",
        shrinkage_target="identity",
    )
    cov_unset = rp.spec.ew_cov(
        "c",
        features=["x0", "x1"],
        stats=["cov", "corr", "shrinkage"],
        half_life=40.0,
        shrinkage="ledoit_wolf",
    )
    cov_diag = rp.spec.ew_cov(
        "c",
        features=["x0", "x1"],
        stats=["cov", "corr", "shrinkage"],
        half_life=40.0,
        shrinkage="ledoit_wolf",
        shrinkage_target="diagonal",
    )
    data, went_on = _saved(cov_old)
    loaded = rp.ModelBank.load_bytes(data, [cov_unset])
    with pytest.warns(rheon.ReadinessWarning, match=r'shrinkage_target goes on at "identity"'):
        resumed = loaded.fit_predict(df.slice(SAVED_AT))
    plt.assert_frame_equal(resumed, went_on)
    # Spelling out "identity" loads silently; spelling out "diagonal" is refused.
    loaded_id = rp.ModelBank.load_bytes(data, [cov_old])
    plt.assert_frame_equal(loaded_id.fit_predict(df.slice(SAVED_AT)), went_on)
    with pytest.raises(ValueError, match="do not match"):
        rp.ModelBank.load_bytes(data, [cov_diag])
    # A new bank with shrinkage_target omitted takes "diagonal", different from "identity".
    _, fresh = _saved(cov_unset)
    _, explicit_diag = _saved(cov_diag)
    plt.assert_frame_equal(fresh, explicit_diag)

    # 2. dependence measures
    dep_old = rp.spec.dependence(
        "d", targets=["y"], features=["x0"], half_life=40.0, bins=4, measures=["mi"]
    )
    dep_unset = rp.spec.dependence("d", targets=["y"], features=["x0"], half_life=40.0, bins=4)
    dep_mm = rp.spec.dependence(
        "d", targets=["y"], features=["x0"], half_life=40.0, bins=4, measures=["mi_mm"]
    )
    d_data, d_went_on = _saved(dep_old)
    d_loaded = rp.ModelBank.load_bytes(d_data, [dep_unset])
    with pytest.warns(rheon.ReadinessWarning, match=r'measures goes on at \["mi"\]'):
        d_resumed = d_loaded.fit_predict(df.slice(SAVED_AT))
    plt.assert_frame_equal(d_resumed, d_went_on)
    with pytest.raises(ValueError, match="do not match"):
        rp.ModelBank.load_bytes(d_data, [dep_mm])
    _, d_fresh = _saved(dep_unset)
    _, d_explicit_mm = _saved(dep_mm)
    plt.assert_frame_equal(d_fresh, d_explicit_mm)


def test_hst_saved_with_explicit_limits_goes_on_under_them_when_omitted() -> None:
    """A half_space_trees bank saved with explicit (0, 1) limits continues under
    (0, 1) when loaded with default limits=None and warns once, while a fresh
    bank learns limits from the first window."""
    df = _frame(160)
    explicit = rp.spec.half_space_trees(
        "h",
        features=["x0", "x1"],
        n_trees=6,
        height=4,
        window_rows=20,
        limits={"x0": (0.0, 1.0), "x1": (0.0, 1.0)},
        seed=7,
    )
    default = rp.spec.half_space_trees(
        "h", features=["x0", "x1"], n_trees=6, height=4, window_rows=20, seed=7
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rheon.ReadinessWarning)
        bank = rp.ModelBank([explicit])
        bank.fit_predict(df.head(60))
        saved = bank.save_bytes()
        went_on = bank.fit_predict(df.slice(60))
    loaded = rp.ModelBank.load_bytes(saved, [default])
    with pytest.warns(rheon.ReadinessWarning, match=r"limits goes on"):
        resumed = loaded.fit_predict(df.slice(60))
    plt.assert_frame_equal(resumed, went_on)
    fresh_bank = rp.ModelBank([default])
    fresh_bank.fit_predict(df.head(60))
    fresh = fresh_bank.fit_predict(df.slice(60))
    assert not fresh.equals(went_on)


def test_tree_radius_default_is_pinned_across_save_and_load() -> None:
    """A hoeffding_tree_regressor saved under fixed radius=0.25 goes on at 0.25
    when loaded with the adaptive default (and warns naming radius); one saved
    under adaptive radius refuses an explicit radius=0.25 at load."""
    df = _frame(400).with_columns(pl.col("x0") * 1e-3, pl.col("x1") * 1e-3)
    kw = dict(targets=["y"], features=["x0", "x1"], grace_period=20.0, delta=0.01, max_slots=16)
    fixed = rheon.spec.hoeffding_tree_regressor("t", radius=0.25, **kw)
    auto = rheon.spec.hoeffding_tree_regressor("t", **kw)
    assert "radius" not in auto["model"]
    assert fixed["model"]["radius"] == 0.25

    bank_fixed = rp.ModelBank([fixed])
    bank_fixed.fit_predict(df.head(SAVED_AT))
    data_fixed = bank_fixed.save_bytes()
    went_fixed = bank_fixed.fit_predict(df.slice(SAVED_AT))

    loaded = rp.ModelBank.load_bytes(data_fixed, [auto])
    with pytest.warns(rheon.ReadinessWarning, match=r"radius goes on at 0\.25"):
        resumed = loaded.fit_predict(df.slice(SAVED_AT))
    plt.assert_frame_equal(resumed, went_fixed)

    bank_auto = rp.ModelBank([auto])
    bank_auto.fit_predict(df.head(SAVED_AT))
    data_auto = bank_auto.save_bytes()
    with pytest.raises(ValueError, match=r"do not match.*radius"):
        rp.ModelBank.load_bytes(data_auto, [fixed])
