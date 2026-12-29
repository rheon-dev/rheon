"""``outlier_threshold`` against third-party robust fits, where the two estimate
the same line.

On a stream whose far values are in the target, a Huber or a Tukey fit of
``statsmodels``'s, ``scikit-learn``'s ``HuberRegressor`` and the option all
estimate the line the other rows lie on. On a stream whose far values are in a
feature they do not: an M-estimator bounds a residual and not a leverage, and
``TheilSenRegressor``, which bounds both, is the second opinion there.

The distances are in standard errors of a slope, ``0.5 / sqrt(4000)``, on
``outlier_sim``'s line, without decay, from the seeds given.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import statsmodels.api as sm
from sklearn.linear_model import HuberRegressor, TheilSenRegressor

from outlier_sim import NOISE, coefficients, frame, line, spec

TIER = "mixed"

SE = NOISE / math.sqrt(4000)

STREAMS = {
    "clean": {},
    "1% of targets": {"targets": 0.01},
    "1% on one side": {"targets": 0.01, "sided": True},
    "3% on one side": {"targets": 0.03, "sided": True},
    "Student t3 noise": {"nu": 3.0},
}


def robust(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    design = sm.add_constant(x)
    huber = sm.RLM(y, design, M=sm.robust.norms.HuberT()).fit()
    # Tukey's loss is not convex, so it starts from Huber's answer.
    tukey = sm.RLM(y, design, M=sm.robust.norms.TukeyBiweight()).fit(start_params=huber.params)
    theirs = HuberRegressor(alpha=0.0, max_iter=500).fit(x, y)
    return {
        "statsmodels Huber": huber.params,
        "statsmodels Tukey": tukey.params,
        "sklearn Huber": np.r_[theirs.intercept_, theirs.coef_],
    }


@pytest.mark.parametrize(
    "stream",
    [
        "1% on one side",
        *(
            pytest.param(s, marks=pytest.mark.extended(reason="iterated fits of 4000 rows"))
            for s in STREAMS
            if s != "1% on one side"
        ),
    ],
)
def test_the_coefficients_are_a_robust_fits(stream):
    """Within 3 standard errors of each of the three on every seed (2.0 at
    worst, on 3% of targets on one side). Where the stream has far targets on
    one side the plain fit is more than 10 standard errors off."""
    for seed in range(5):
        x, y, _ = line(seed, **STREAMS[stream])
        ours = coefficients(spec(5.0), frame(x, y))
        plain = coefficients(spec(None), frame(x, y))
        for name, theirs in robust(x, y).items():
            assert np.abs(ours - theirs).max() < 3 * SE, (seed, name, ours, theirs)
        if "side" in stream:
            assert np.abs(plain - robust(x, y)["statsmodels Huber"]).max() > 10 * SE


@pytest.mark.extended(reason="a median of thousands of subsample fits")
def test_far_features_are_left_out_as_theil_sen_leaves_them_out():
    """1% of rows with ``x0`` 100 spreads away. ``TheilSenRegressor`` takes a
    median over subsamples, so those rows move it little, and the option is
    within 6 standard errors of it (3.4 at worst, Theil-Sen being the noisier
    of the two), where the plain fit is over 100 away."""
    for seed in range(5):
        x, y, _ = line(seed, features=0.01)
        theirs = TheilSenRegressor(random_state=seed, max_subpopulation=5000).fit(x, y)
        want = np.r_[theirs.intercept_, theirs.coef_]
        ours = coefficients(spec(5.0), frame(x, y))
        assert np.abs(ours - want).max() < 6 * SE, (seed, ours, want)
        assert np.abs(coefficients(spec(None), frame(x, y)) - want).max() > 100 * SE
