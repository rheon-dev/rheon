"""Bounded least squares against scipy's ``lsq_linear`` (bounded-variable
least squares) at target scales from 1e8 down to 1e-14: the fit under
bounds that scale with the target scales with it.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


class TestABoundedFitScalesWithItsTarget:
    """Review LIN-01. Least squares under bounds that scale with the target is
    homogeneous in it: ``y -> s y`` (with the bounds) takes every coefficient
    to ``s`` times its own. scipy's ``lsq_linear`` (bounded-variable least
    squares) is the oracle at each scale. The bounded solver once floored its
    stopping tolerances at an absolute 1 in the target's units, so on a target
    of standard deviation about 1e-10 and below it reported a converged fit
    with slopes left on their bounds."""

    @pytest.mark.parametrize("scale", [1e8, 1e4, 1.0, 1e-4, 1e-8, 1e-10, 1e-11, 1e-12, 1e-14])
    @pytest.mark.parametrize("box", [False, True], ids=["nonneg", "box"])
    def test_ewridge_under_bounds_is_lsq_linear_at_every_target_scale(self, scale, box):
        from scipy.optimize import lsq_linear

        rng = np.random.default_rng(17)
        n, k = 4000, 6
        x = rng.normal(0.0, 1.0, (n, k))
        x[:, 1] += 0.5 * x[:, 0]
        beta = np.array([0.6, 0.4, 0.2, -0.3, -0.1, 0.09])
        y = scale * (0.5 + x @ beta + 0.3 * rng.normal(0.0, 1.0, n))
        lo, hi = (-0.25 * scale, 0.5 * scale) if box else (0.0, np.inf)
        names = [f"x{i}" for i in range(k)]
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=names,
            ridge=0.0,
            half_life=float("inf"),
            coef_min=lo,
            coef_max=None if not box else hi,
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(pl.DataFrame({**{c: x[:, i] for i, c in enumerate(names)}, "y": y}))
        coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        ours = np.array([coef[c] for c in names])
        # The intercept is free, the slopes bounded.
        design = np.column_stack([np.ones(n), x])
        theirs = lsq_linear(
            design,
            y,
            bounds=([-np.inf] + [lo] * k, [np.inf] + [hi] * k),
            method="bvls",
            tol=1e-14,
        ).x[1:]
        assert (theirs <= lo + 1e-9 * scale).any(), "a bound must be active"
        np.testing.assert_allclose(ours / scale, theirs / scale, rtol=0.0, atol=1e-9)
