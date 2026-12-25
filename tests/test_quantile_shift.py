"""A feature's lasting shift through the bank, at each robust kind's defaults:
the rows between two solves are scored at one fit, and what they ask of it
together must not throw it."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from rheon import polars as rp

TIER = "essential"
FEATURES = ["x0", "x1", "x2"]
COEF = np.array([1.0, -0.5, 0.3])


def _distance(kind: str, seed: int, **kw) -> np.ndarray:
    """How far each prediction is from the true line, whose noise is normal of
    deviation 1/2, where ``x0`` moves by 100 of its deviations at row 1,500."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((4000, 3))
    x[1500:, 0] += 100.0
    line = 1.0 + x @ COEF
    cols = {f: x[:, i] for i, f in enumerate(FEATURES)}
    df = pl.DataFrame(cols | {"y": line + 0.5 * rng.standard_normal(4000)})
    spec = getattr(rp.spec, kind)("m", targets=["y"], features=FEATURES, half_life=500.0, **kw)
    pred = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()
    return np.abs(pred - line)


@pytest.mark.parametrize("cadence", [{}, {"solve_every": 50.0}], ids=["default", "50 rows"])
@pytest.mark.parametrize(
    ("kind", "level"),
    [
        ("quantile", {"quantile": 0.5}),
        ("huber", {}),
        ("expectile", {"expectile": 0.5}),
    ],
    ids=["quantile", "huber", "expectile"],
)
def test_a_lasting_shift_of_a_feature_does_not_throw_the_fit(kind, level, cadence):
    """2.2.0's ``quantile`` went to 1e13 on most seeds: each row outside its
    band took the whole of the same residual, and the solve took their sum.
    The other two kinds never did, since a row of theirs brings its curvature
    with its step."""
    for seed in range(6):
        off = _distance(kind, seed, **level, **cadence)
        # The first solve after the shift is at most 50 rows on.
        assert np.max(off[1550:]) < 5.0, seed
        assert np.mean(off[-1000:]) < 0.1, seed


def _fit(x: np.ndarray, y: np.ndarray, **kw) -> np.ndarray:
    df = pl.DataFrame({f: x[:, i] for i, f in enumerate(FEATURES)} | {"y": y})
    spec = rp.spec.quantile("m", targets=["y"], features=FEATURES, half_life=500.0, **kw)
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["up", "down"])
@pytest.mark.parametrize("tau", [0.1, 0.9, 0.99])
def test_a_lasting_shift_does_not_throw_a_tail_quantile(tau, sign):
    """No prediction is further from the true quantile than the shift moved
    the target, 100: a fit that never learned the shift is that far off, and
    2.2.0 went past it on 3 to 5 seeds of 6 at each level and sign."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((4000, 3))
        x[1500:, 0] += sign * 100.0
        line = 1.0 + x @ COEF
        pred = _fit(x, line + 0.5 * rng.standard_normal(4000), quantile=tau)
        off = np.abs(pred - (line + 0.5 * NormalDist().inv_cdf(tau)))
        assert np.max(off[1550:]) < 100.0, seed


def test_a_change_of_a_features_unit_does_not_throw_the_fit():
    """``x0`` arrives in a unit 1,000 times smaller from row 1,500 on, the
    target unchanged, so its coefficient is 1,000 times smaller from there.
    A fit that kept the old coefficient is the bound: no later prediction is
    further off than its worst row. 2.2.0 went to 1e14 on 6 seeds of 6."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((4000, 3))
        line = 1.0 + x @ COEF
        x[1500:, 0] *= 1000.0
        off = np.abs(_fit(x, line + 0.5 * rng.standard_normal(4000), quantile=0.5) - line)
        never_learned = np.abs(1.0 + x @ COEF - line)[1500:].max()
        assert np.max(off[1550:]) < never_learned, seed
        assert np.mean(off[-1000:]) < 0.1, seed


def _two_targets(seed: int, at: int = 1500, n: int = 3000) -> pl.DataFrame:
    """``y`` on the line, and ``y1`` on another, null on every third row."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 3))
    x[at:, 0] += 100.0
    y1 = -2.0 + x @ np.array([0.4, 0.0, 1.0])
    cols = {f: x[:, i] for i, f in enumerate(FEATURES)}
    cols |= {"line": 1.0 + x @ COEF, "line1": y1}
    df = pl.DataFrame(cols | {"e": rng.standard_normal(n), "e1": rng.standard_normal(n)})
    return df.with_row_index("i").with_columns(
        y=pl.col("line") + 0.5 * pl.col("e"),
        y1=pl.when(pl.col("i") % 3 != 1).then(pl.col("line1") + 0.5 * pl.col("e1")),
    )


def test_a_second_target_with_nulls_is_not_thrown_and_moves_no_other():
    """The weight since the last solve is the model's, not a target's, so a
    target null on a third of the rows counts more copies of its step than it
    took: that reads what is left of its residual more often, which is exact.
    And the target beside it fits as it does alone."""
    for seed in range(4):
        df = _two_targets(seed)
        kw = {"features": FEATURES, "quantile": 0.5, "half_life": 500.0}
        both = rp.ModelBank([rp.spec.quantile("m", targets=["y", "y1"], **kw)])
        alone = rp.ModelBank([rp.spec.quantile("m", targets=["y"], **kw)])
        two = both.fit_predict(df).unnest("m")
        one = alone.fit_predict(df)["m"].struct.field("pred_y")
        assert (two["pred_y"] - two["line"]).abs()[1550:].max() < 5.0, seed
        assert (two["pred_y1"] - two["line1"]).abs()[1550:].max() < 5.0, seed
        assert two["pred_y"].equals(one, null_equal=True), seed


@pytest.mark.parametrize("cut", [1503, 1507, 1512, 1518, 1529])
def test_a_save_between_two_solves_after_a_shift_goes_on_to_the_bit(cut, tmp_path):
    """A row's step reads the rows since the last solve off the sums and their
    weight, all of it state: saved within the 30 rows after the shift and
    loaded, a bank goes on as one that never stopped."""
    df = _two_targets(1)
    kw = {"features": FEATURES, "quantile": 0.5, "half_life": 500.0}
    spec = rp.spec.quantile("m", targets=["y", "y1"], max_rows_between_coefs=1, **kw)
    whole = rp.ModelBank([spec])
    whole.fit_predict(df[:cut])
    whole.save(tmp_path / "m.state")
    loaded = rp.ModelBank.load(tmp_path / "m.state")
    assert_frame_equal(loaded.fit_predict(df[cut:]), whole.fit_predict(df[cut:]), check_exact=True)


@pytest.mark.parametrize("half_life", [500.0, float("inf")])
@pytest.mark.parametrize("cadence", [{}, {"max_rows_between_solves": 1}], ids=["default", "rows"])
def test_an_indicator_that_turns_on_for_good_is_learned(half_life, cadence):
    """0 for 1,500 rows and then 1, at an effect of ten noise deviations. A fit
    that never learns it is 5 off, which bounds what may be served from 50 rows
    on. 2.2.0 went to 165 on every seed at a half-life of 500, and stayed 5 off
    without one."""
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        x = rng.standard_normal((3000, 3))
        x[:, 0] = np.arange(3000) >= 1500
        line = 1.0 + x @ np.array([5.0, -0.5, 0.3])
        cols = {f: x[:, i] for i, f in enumerate(FEATURES)}
        df = pl.DataFrame(cols | {"y": line + 0.5 * rng.standard_normal(3000)})
        spec = rp.spec.quantile(
            "m", targets=["y"], features=FEATURES, quantile=0.5, half_life=half_life, **cadence
        )
        pred = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()
        off = np.abs(pred - line)
        assert np.max(off[1550:]) < 5.0, seed
        assert np.mean(off[-300:]) < 0.1, seed


@pytest.mark.parametrize(
    "delay", [{}, {"clock": "t", "gap_cap": 9.0, "embargo": 7.0}], ids=["at once", "late"]
)
@pytest.mark.parametrize("cuts", [(1500,), (1501,), (1500, 1501)], ids=["first", "last", "alone"])
def test_a_chunks_edge_at_the_first_moving_row_moves_nothing(cuts, delay):
    """The row that first moves the feature, 5 off and so outside the band, is
    solved on: first of its chunk, last of it or a chunk of its own, and learned
    at its own row or seven rows on."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1700, 3))
    x[:, 0] = np.arange(1700) >= 1500
    y = 1.0 + x @ np.array([5.0, -0.5, 0.3]) + 0.5 * rng.standard_normal(1700)
    cols = {f: x[:, i] for i, f in enumerate(FEATURES)}
    df = pl.DataFrame(cols | {"y": y, "t": np.arange(1700.0)})

    def bank() -> rp.ModelBank:
        spec = rp.spec.quantile(
            "m",
            targets=["y"],
            features=FEATURES,
            quantile=0.9,
            half_life=200.0,
            max_rows_between_coefs=1,
            **delay,
        )
        return rp.ModelBank([spec])

    whole = bank().fit_predict(df)
    cut = bank()
    edges = [0, *cuts, 1700]
    parts = [cut.fit_predict(df[a:b]) for a, b in zip(edges, edges[1:], strict=False)]
    assert_frame_equal(pl.concat(parts), whole, check_exact=True)
