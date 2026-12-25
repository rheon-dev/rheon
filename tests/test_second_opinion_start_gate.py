"""The start gate of ``kalman`` and ``rls`` against numpy's Bayes filter on
coefficients that walk."""

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


class TestAFastFitIsServedNearTheBayesFilter:
    """The noise gate of ``kalman`` and ``rls`` counts the rows since the
    start, so a memory too short for Kish's size to reach ``2 k_total + 1``
    is served, and it is served because it is the better fit where the
    coefficients move.

    The reference is the Bayes filter of a random walk at the truth's own
    variances, in the information form (a posterior precision summed a row
    at a time, inverted by numpy's LAPACK), where the bank runs a covariance
    recursion with a discount and a QR recursion: no forecast from the same
    rows has a lower mean squared error.
    """

    K, GROUPS, ROWS = 20, 10, 300

    def stream(self, sd):
        rng = np.random.default_rng(901)
        shape = (self.GROUPS, self.ROWS, self.K)
        x = rng.normal(size=shape)
        walk = np.cumsum(sd * rng.normal(size=shape), axis=1)
        b = rng.normal(size=(self.GROUPS, 1, self.K)) + walk
        y = 0.5 + np.einsum("gtk,gtk->gt", x, b) + rng.normal(size=shape[:2])
        cols = {f"x{i}": x[:, :, i].ravel() for i in range(self.K)}
        g = np.repeat(np.arange(self.GROUPS), self.ROWS)
        return pl.DataFrame({**cols, "y": y.ravel(), "g": g}), x, y

    def bayes(self, x, y, sd):
        z = np.concatenate([np.ones((*y.shape, 1)), x], axis=2)
        k = z.shape[2]
        q = sd**2 * np.diag([0.0] + [1.0] * (k - 1))
        prec = np.repeat(np.eye(k)[None], self.GROUPS, axis=0)
        h = np.zeros((self.GROUPS, k))
        out = np.empty_like(y)
        for t in range(self.ROWS):
            beta = np.linalg.solve(prec, h[..., None])[..., 0]
            if t:
                prec = np.linalg.inv(np.linalg.inv(prec) + q)
                h = np.einsum("gij,gj->gi", prec, beta)
            out[:, t] = (z[:, t] * beta).sum(axis=1)
            prec = prec + np.einsum("gi,gj->gij", z[:, t], z[:, t])
            h = h + z[:, t] * y[:, t, None]
        return out

    def predict(self, model, df, **kw):
        build = {"kalman": rp.spec.kalman, "rls": rp.spec.rls}[model]
        x = [f"x{i}" for i in range(self.K)]
        out = rp.ModelBank([build("m", targets=["y"], features=x, group="g", **kw)]).fit_predict(df)
        pred = out["m"].struct.field("pred_y").to_numpy().reshape(self.GROUPS, self.ROWS)
        # Served from ``2 k_total + 2`` rows at the latest, on every row after.
        first = 2 * (self.K + 1) + 2
        assert np.isfinite(pred[:, first:]).all()
        return pred[:, first:]

    @pytest.mark.parametrize(
        ("sd", "half_life"),
        [(0.3, 3.0), (0.3, 5.0), (0.1, 14.0), (0.1, 15.0), (0.05, 20.0), (0.05, 30.0)],
    )
    def test_kalman_at_the_half_life_that_suits_the_walk(self, sd, half_life):
        df, x, y = self.stream(sd)
        pred = self.predict("kalman", df, coef_half_life=half_life, half_life=1000.0)
        best = self.bayes(x, y, sd)
        seen = y[:, -pred.shape[1] :]
        ratio = np.sqrt(
            np.mean((pred - seen) ** 2) / np.mean((best[:, -pred.shape[1] :] - seen) ** 2)
        )
        assert 1.0 < ratio < 1.1, ratio

    def test_rls_follows_a_walk_better_at_a_memory_kishs_size_would_withhold(self):
        # A half-life of 12 holds 34.6 rows by Kish's size of the 43 this
        # design would need; one of 30, the first the size would serve with
        # room, is further from the truth on every group.
        df, _, y = self.stream(0.3)
        mse = [
            np.mean((p - y[:, -p.shape[1] :]) ** 2, axis=1)
            for p in (self.predict("rls", df, half_life=h) for h in (12.0, 30.0))
        ]
        assert (mse[0] < mse[1]).all() and mse[0].mean() < 0.8 * mse[1].mean(), mse
