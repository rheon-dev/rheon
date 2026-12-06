"""``quantile``'s warm-up on rows of very unequal weight, held to a library.

Until a quantile fit's predictions are known to within the noise it fits,
about two rows a coefficient, every row is a least-squares row: the fit is
weighted least squares of its rows, which statsmodels' ``WLS`` computes. The
rows the warm-up counts are Kish's size of the rows' weights,
``(Σω)²/Σω²``, not the number of rows: a row of weight ``1e-9`` beside one
of weight 1 adds almost nothing to what the fit knows. Here one row in four
has weight 1 and the rest ``1e-9``, with no decay, so the count of rows
passes the warm-up's edge (6.37 rows at three coefficients) on the seventh
row and Kish's size on the 25th, the seventh row of weight. Until then the
fit is ``WLS`` of the rows before each one: within 4e-10 from the ninth row,
once three rows of weight determine it rather than the ridge, to the 28th.
A count of rows took quantile steps from the eighth row on, and 2.1.0's
predictions parted from ``WLS`` by 0.06 there and by up to 3.3 by the 12th,
the noise's spread being about 1.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import statsmodels.api as sm

from rheon import polars as rp

TIER = "essential"


def test_the_warm_up_is_weighted_least_squares_until_kishs_size_passes_it():
    rng = np.random.default_rng(11)
    n = 60
    x = rng.standard_normal((n, 2))
    y = 0.5 + x @ np.array([1.0, -0.25]) + rng.standard_exponential(n) - 1.0
    w = np.where(np.arange(n) % 4 == 0, 1.0, 1e-9)
    spec = rp.spec.quantile(
        "m",
        targets=["y0"],
        features=["x0", "x1"],
        quantile=0.7,
        half_life=float("inf"),
        max_rows_between_solves=1,
        min_weight=0.0,
        ridge=1e-12,
        coef_every=1,
        quantile_refit_rows=0,
        weight="w",
    )
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y0": y, "w": w})
    out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    pred = out["pred_y0"].fill_null(float("nan")).to_numpy()
    z = np.column_stack([np.ones(n), x])
    # The prediction of row t is the fit of the rows before it.
    kish = [w[:t].sum() ** 2 / (w[:t] ** 2).sum() for t in range(1, n)]
    edge = (7.0 + 33.0**0.5) / 2.0
    warm = [t for t in range(9, n) if kish[t - 1] < edge]
    assert warm[-1] == 24
    for t in warm:
        b = sm.WLS(y[:t], z[:t], weights=w[:t]).fit().params
        want = z[t] @ b
        assert abs(pred[t] - want) <= 1e-8 * (1.0 + abs(want)), (t, pred[t], want)
    # Past the edge the fit takes quantile steps and leaves least squares.
    gone = [
        t
        for t in range(26, n)
        if abs(pred[t] - z[t] @ sm.WLS(y[:t], z[:t], weights=w[:t]).fit().params) > 1e-4
    ]
    assert gone, "the fit never left least squares"
