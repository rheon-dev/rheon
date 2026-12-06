"""``d2_pinball``'s null model, the weighted quantile by the averaged inverted
CDF, read the same at every scale of the weights (review 2026-12-05,
THY-24)."""

from __future__ import annotations

import numpy as np
from sklearn.utils.stats import _weighted_percentile

from rheon.polars._eval_intervals import _weighted_percentile_avg

TIER = "essential"


def test_the_weighted_quantile_does_not_move_with_the_weights_scale():
    """scikit-learn's ``_weighted_percentile(average=True)`` reads a tie
    within an absolute ``eps`` and on one side of the target only, so on
    0..99 at equal weights its median is 50.5 at 1e-20 a row and its
    0.1-quantile 10.0 at 0.001 a row, where at weights of 1 they are 49.5
    and 9.5 -- the exact answers, a tie at ``10`` and ``50`` rows. Here the
    tolerance is relative to the total and the tie is read on both sides:
    every scale gives the unit weights' answer, and at unit weights the
    answer is scikit-learn's."""
    y = [float(v) for v in range(100)]
    rng = np.random.default_rng(642)
    uneven = rng.uniform(0.5, 2.0, size=100)
    for base in (np.ones(100), uneven):
        for q in (0.005, 0.1, 0.25, 0.5, 0.9):
            unit = _weighted_percentile_avg(y, list(base), q)
            want = float(_weighted_percentile(np.array(y), base, q * 100.0, average=True))
            assert unit == want, (q, unit, want)
            for s in (1e-20, 1e-16, 1e-3, 1e15):
                got = _weighted_percentile_avg(y, list(base * s), q)
                assert got == unit, (q, s, got, unit)
