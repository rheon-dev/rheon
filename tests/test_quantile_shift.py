"""A feature's lasting shift through the bank, at each robust kind's defaults:
the rows between two solves are scored at one fit, and what they ask of it
together must not throw it."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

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
