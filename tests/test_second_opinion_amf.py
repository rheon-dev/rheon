"""``amf_classifier`` and ``amf_regressor`` against river's
``forest.AMFClassifier`` and ``forest.AMFRegressor``.

The cuts are random, and river's draws are not ours, so the two forests
agree in distribution, not row by row: over a set of seeds, the paired
difference of their tail errors on the same rows is held to a small band.
river's trees grow without bound; ours stop cutting at ``max_state_bytes``,
so the parity runs at the 64 MiB ceiling, where no tree here reaches its
budget (at the default 256 KB, ten trees of two features hold about 270
nodes each, and 1500 rows of a smooth target ended 8% above river's error).

- The classifier at river's defaults (``dirichlet=0.5``, ``step=1``) on a
  ball in three features with 5% label noise: tail accuracy and log-loss.
- The regressor in river's own form (``step_scale="absolute"``) on a
  unit-variance smooth target, aggregated and not.
- The default ``step_scale="residual"`` on the same rows, below river's
  error: what the default is for.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from river.forest import AMFClassifier, AMFRegressor

from rheon import polars as rp

TIER = "essential"

SEEDS = range(12)
N = 1500
TAIL = slice(500, None)
CEILING = 1 << 26


def _ball(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, (N, 3))
    y = (((x - 0.5) ** 2).sum(axis=1) < 0.15).astype(int)
    flip = rng.uniform(size=N) < 0.05
    y[flip] = 1 - y[flip]
    return x, y


def _smooth(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, (N, 2))
    y = np.sin(4.0 * x[:, 0]) + np.cos(3.0 * x[:, 1])
    y = (y - y.mean()) / y.std() + 0.1 * rng.standard_normal(N)
    return x, y


def _scores(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    p = np.clip(p[TAIL], 1e-12, 1.0 - 1e-12)
    t = y[TAIL]
    acc = float(((p > 0.5) == t).mean())
    ll = float(-np.mean(t * np.log(p) + (1 - t) * np.log(1.0 - p)))
    return acc, ll


def test_the_classifier_matches_rivers_accuracy_and_log_loss():
    ours, theirs = [], []
    for seed in SEEDS:
        x, y = _ball(seed)
        model = AMFClassifier(n_estimators=10, step=1.0, dirichlet=0.5, seed=seed)
        p = np.empty(N)
        for i in range(N):
            row = {f"x{j}": x[i, j] for j in range(3)}
            p[i] = model.predict_proba_one(row).get(1, 0.5) if i else 0.5
            model.learn_one(row, int(y[i]))
        theirs.append(_scores(p, y))
        frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "lab": y.astype(str)})
        spec = rp.spec.amf_classifier(
            "f",
            features=["x0", "x1", "x2"],
            label="lab",
            classes=["0", "1"],
            seed=seed,
            max_state_bytes=CEILING,
        )
        out = rp.fit_predict(frame, [spec]).unnest("f")
        ours.append(_scores(out["p_1"].fill_null(0.5).to_numpy(), y))
    (acc, ll), (acc_r, ll_r) = np.mean(ours, axis=0), np.mean(theirs, axis=0)
    # Measured over 30 seeds: 0.8239 against 0.8231, 0.4098 against 0.4094.
    assert abs(acc - acc_r) <= 0.01, (acc, acc_r)
    assert abs(ll - ll_r) <= 0.01, (ll, ll_r)


def _river_mae(x: np.ndarray, y: np.ndarray, seed: int, aggregate: bool) -> float:
    model = AMFRegressor(n_estimators=10, step=1.0, use_aggregation=aggregate, seed=seed)
    p = np.empty(N)
    for i in range(N):
        row = {"x0": x[i, 0], "x1": x[i, 1]}
        p[i] = model.predict_one(row) if i else 0.0
        model.learn_one(row, float(y[i]))
    return float(np.abs(y[TAIL] - p[TAIL]).mean())


def _our_mae(x: np.ndarray, y: np.ndarray, seed: int, **kw) -> float:
    frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})
    spec = rp.spec.amf_regressor(
        "f", targets=["y"], features=["x0", "x1"], seed=seed, max_state_bytes=CEILING, **kw
    )
    out = rp.fit_predict(frame, [spec]).unnest("f")
    return float(np.abs(out["resid_y"].to_numpy()[TAIL]).mean())


def test_the_regressor_in_rivers_form_matches_its_error_and_the_default_is_below_it():
    river = {True: [], False: []}
    absolute = {True: [], False: []}
    residual = []
    for seed in SEEDS:
        x, y = _smooth(seed)
        for aggregate in (True, False):
            river[aggregate].append(_river_mae(x, y, seed, aggregate))
            absolute[aggregate].append(
                _our_mae(x, y, seed, step_scale="absolute", use_aggregation=aggregate)
            )
        residual.append(_our_mae(x, y, seed))
    for aggregate in (True, False):
        mae, mae_r = np.mean(absolute[aggregate]), np.mean(river[aggregate])
        # Measured over 20 seeds: 0.1125 against 0.1107 aggregated, 0.0999
        # against 0.0998 not.
        assert abs(mae / mae_r - 1.0) <= 0.04, (aggregate, mae, mae_r)
    # Measured over 30 seeds: 0.0953 against river's 0.1111.
    assert np.mean(residual) <= 0.92 * np.mean(river[True]), (residual, river[True])
