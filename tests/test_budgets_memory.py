"""The memory budgets in ``budgets.toml``: bytes per row of every output
field, and the peak resident memory of a few standard runs.

The bytes come from ``estimated_size()`` of each field of every model at its
fullest -- every output it can emit switched on, ``coef`` on every row --
over the same 20,000 rows, so a field that grows a byte a row, or a dtype
that turns dense (``coef`` as ``Array(Float64, k)`` held 1.6 GiB at a
million rows, where the list holds 7.8 MiB), fails here against a fixed
number rather than at a release. ``estimated_size()`` of the same rows is
the same number on every platform.

The peak resident memory is per platform: each run is a child interpreter,
and its budget is the peak over the baseline after its input is read, in
MiB, which the allocator's arenas move by a few percent from run to run.

Both are held by ``scripts/budgets.py``'s rules: past the budget by more
than the tolerance fails, and so does under it, naming the number to
tighten it to. ``RHEON_BUDGETS=measure`` makes a measuring run,
which reports and never fails; ``RHEON_BUDGETS_OUT=<dir>`` writes
the measurements there as JSON for ``scripts/budgets.py apply`` -- the
resident memory only on the leg that holds its budget, so no other leg's
peaks can be applied to it. A run in GitHub Actions writes its table to the
job summary.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import tomllib
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import child
from data import one_factor
from polars_version import needs_polars
from rheon import polars as rp

TIER = "mixed"
REPO = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # a dataclass looks its module up there
    spec.loader.exec_module(module)
    return module


budgets = _load("budgets")

#: The last release's measurements, read once a process, for the drift each
#: report shows; or why they could not be read, which fails nothing here
#: (the instruction counts' job is the one that requires them).
_baseline = functools.cache(budgets.baseline_or_reason)

#: The rows every field is measured over.
ROWS = 20_000


def stream(n: int = ROWS, seed: int = 7) -> pl.DataFrame:
    """Three interleaved groups on an irregular clock with two gaps past the
    cap, a session change halfway, null features and targets, zero weights,
    a 0/1 label, a class label, a block key that only increases, and two
    GARCH(1,1) return series, each group its own run of each."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.choice([0.5, 1.0, 1.5, 2.0], size=n))
    t[n // 4 :] += 40.0
    t[3 * n // 4 :] += 40.0
    x = rng.standard_normal((n, 3))
    y = 0.5 + x @ np.array([1.0, -0.5, 0.0]) + 0.3 * rng.standard_normal(n)
    z = 0.2 * y + x[:, 2] + 0.3 * rng.standard_normal(n)
    w = rng.uniform(0.5, 1.5, n)
    w[rng.choice(n, n // 25, replace=False)] = 0.0
    x0 = x[:, 0].copy()
    x0[rng.choice(n, n // 100, replace=False)] = np.nan
    yy = y.copy()
    yy[rng.choice(n, n // 100, replace=False)] = np.nan
    # `garch`'s targets: its start waits on returns with no conditional
    # variance, so a linear target would leave it at its emptiest
    rets = np.empty((n, 2))
    for col in range(2):
        for grp in range(3):
            rows = np.arange(grp, n, 3)
            s, e = 1.0, 0.0
            # `u`, not `z`: the target `z` above is the frame's column.
            for i, u in zip(rows, rng.standard_normal(len(rows)), strict=True):
                s = 0.05 + 0.15 * e * e + 0.8 * s
                e = np.sqrt(s) * u
                rets[i, col] = e
    return pl.DataFrame(
        {
            "t": t,
            "g": np.array(["a", "b", "c"])[np.arange(n) % 3],
            "s": np.where(np.arange(n) < n // 2, "am", "pm"),
            "block": np.arange(n) // 500,
            "x0": x0,
            "x1": x[:, 1],
            "x2": x[:, 2],
            "y": yy,
            "z": z,
            "w": w,
            "hit": (y > 0.5).astype(float),
            "lab": np.where(y > 0.5, "up", "down"),
            "ry": rets[:, 0],
            "rz": rets[:, 1],
        }
    ).with_columns(pl.col("x0", "y").fill_nan(None))


CLOCK = dict(clock="t", gap_cap=6.0, weight="w")
FIT = dict(targets=["y", "z"], features=["x0", "x1", "x2"], group="g", half_life=25.0, **CLOCK)

#: Every output a regression can emit, which every regression below takes
#: but for the ones its model has not (``EXCEPT``). ``coef_every=0`` puts
#: ``coef`` on every row, its largest form.
EVERY_OUTPUT = dict(
    coef_every=0,
    emit_clocks=True,
    emit_sigma=True,
    emit_zscore=True,
    emit_metrics=True,
    conformal=0.9,
    resid_quantiles=[0.1, 0.9],
    emit_autocorr=True,
    emit_drift=True,
    drift_threshold=20.0,
    emit_calibration=True,
    emit_breaks=True,
    emit_specification=True,
    emit_tails=True,
    emit_feature_health=True,
    emit_averaged=True,
    emit_error_inflation=True,
    emit_se_coef=True,
    emit_robust_se=True,
    emit_influence=True,
    emit_selected=True,
)

#: What each regression has not, as the spec checks refuse it. A single slot
#: has nothing to choose or average across, so ``emit_selected`` and
#: ``emit_averaged`` go wherever there is no grid (lasso's path is one; the
#: refusal of ``emit_averaged`` on one slot is task 278's).
ONE_SLOT = {"emit_selected", "emit_averaged"}
#: And what a model with no least-squares fit has not.
NOT_LEAST_SQUARES = {"emit_error_inflation", "emit_se_coef", "emit_robust_se", "emit_influence"}
EXCEPT = {
    "ewridge": ONE_SLOT,
    "rls": ONE_SLOT,
    "lasso": NOT_LEAST_SQUARES,
    "kalman": ONE_SLOT | {"emit_robust_se"},
    "huber": ONE_SLOT | NOT_LEAST_SQUARES,
    "quantile": ONE_SLOT | NOT_LEAST_SQUARES,
    # A logistic fit's residual variance follows its mean, as a glm's does.
    "ftrl": ONE_SLOT | NOT_LEAST_SQUARES | {"emit_specification", "emit_tails"},
    "sgd": ONE_SLOT | NOT_LEAST_SQUARES,
    "fm": ONE_SLOT | NOT_LEAST_SQUARES,
    "pa": ONE_SLOT | NOT_LEAST_SQUARES,
    # A glm's residuals are not of constant variance or normal, and an
    # expectile off the mean (0.8 here) has no mean-zero residual: each
    # refuses the checks whose null says so.
    "glm": ONE_SLOT | NOT_LEAST_SQUARES | {"emit_specification", "emit_tails"},
    "expectile": ONE_SLOT | NOT_LEAST_SQUARES | {"emit_calibration", "emit_breaks"},
    # Its residual about the censored mean is a point mass at the limit
    # beside a cut normal: every check of a constant, normal residual is
    # refused.
    "tobit": ONE_SLOT
    | NOT_LEAST_SQUARES
    | {"emit_calibration", "emit_breaks", "emit_specification", "emit_tails"},
    "holt": ONE_SLOT | NOT_LEAST_SQUARES | {"emit_feature_health"},
    "ar": ONE_SLOT | (NOT_LEAST_SQUARES - {"emit_se_coef"}),
    # A curve, not coefficients: no `coef` and no cadence for it.
    "isotonic": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "krls": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "vector_ar": ONE_SLOT | (NOT_LEAST_SQUARES - {"emit_se_coef"}),
    # Trees have no linear coefficients and no coef cadence.
    "hoeffding_tree_regressor": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "amf_regressor": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "hat_regressor": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "sgt_regressor": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "amrules": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "arf_regressor": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "online_bagging_regressor": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    # Neighbors, not coefficients.
    "knn_regressor": ONE_SLOT | NOT_LEAST_SQUARES | {"coef_every"},
    "sarima": ONE_SLOT | NOT_LEAST_SQUARES,
    # No features to watch, as `holt`.
    "dynamic_factor": ONE_SLOT | NOT_LEAST_SQUARES | {"emit_feature_health"},
}


def fullest(builder: str, **kw) -> dict:
    """``kw`` with every output ``builder``'s model can emit switched on."""
    every = {k: v for k, v in EVERY_OUTPUT.items() if k not in EXCEPT[builder]}
    if "emit_drift" not in every:
        every.pop("drift_threshold")
    return {**kw, **every}


#: (name, builder, keyword arguments, the specs it reads): every model at
#: its fullest. The models that are not regressions emit what they emit,
#: with ``emit_clocks`` and, where they have one, ``coef`` on every row.
WORKLOAD: list[tuple[str, str, dict, list[str]]] = [
    ("ewridge", "ewridge", fullest("ewridge", **FIT), []),
    ("rls", "rls", fullest("rls", **FIT), []),
    ("lasso", "lasso", fullest("lasso", **FIT, penalties=[0.2, 0.05, 0.0]), []),
    ("kalman", "kalman", fullest("kalman", **FIT, coef_half_life=50.0), []),
    ("huber", "huber", fullest("huber", **FIT), []),
    ("quantile", "quantile", fullest("quantile", **FIT, quantile=0.8), []),
    ("ftrl", "ftrl", fullest("ftrl", **dict(FIT, targets=["hit"])), []),
    ("sgd", "sgd", fullest("sgd", **FIT, learning_rate=0.01), []),
    ("fm", "fm", fullest("fm", **FIT, n_factors=4), []),
    ("pa", "pa", fullest("pa", **FIT), []),
    ("glm", "glm", fullest("glm", **dict(FIT, targets=["hit"])), []),
    ("expectile", "expectile", fullest("expectile", **FIT, expectile=0.8), []),
    ("tobit", "tobit", fullest("tobit", **FIT, left=0.0, right=1.5), []),
    ("holt", "holt", fullest("holt", targets=["y"], group="g", half_life=25.0, **CLOCK), []),
    ("ar", "ar", fullest("ar", **FIT, lags=[1, 3]), []),
    # No decay: its feature health and its break test read a memory of
    # their own, given here. A
    # slot is half a clock unit, so every step of the clock is whole slots;
    # the bound is loose so the start opens on the irregular clock and the
    # fields are dense.
    (
        "sarima",
        "sarima",
        fullest(
            "sarima",
            **{k: v for k, v in FIT.items() if k != "half_life"},
            order=(1, 0, 0),
            spacing=0.5,
            # The bound loose: this checks the plumbing, not the accuracy, which the oracle tests
            # hold at the default max_se.
            max_se=1e3,
            feature_health_half_life=100.0,
            breaks_half_life=100.0,
        ),
        [],
    ),
    (
        "isotonic",
        "isotonic",
        fullest("isotonic", **dict(FIT, features=["x0"]), window_size=50.0),
        [],
    ),
    (
        "krls",
        "krls",
        fullest("krls", **FIT, max_atoms=30, emit_n_atoms=True),
        [],
    ),
    (
        "vector_ar",
        "vector_ar",
        fullest(
            "vector_ar",
            **FIT,
            lags=2,
            select="aic",
            causality=[{"caused": "y", "causing": "z"}],
        ),
        [],
    ),
    (
        "hoeffding_tree_classifier",
        "hoeffding_tree_classifier",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            grace_period=20.0,
            delta=1e-2,
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "hoeffding_tree_regressor",
        "hoeffding_tree_regressor",
        fullest(
            "hoeffding_tree_regressor",
            **{k: v for k, v in FIT.items() if k != "half_life"},
            grace_period=20.0,
            delta=1e-2,
            # No decay: its feature health and its break test read a memory
            # of their own, given here.
            feature_health_half_life=25.0,
            breaks_half_life=25.0,
        ),
        [],
    ),
    (
        "amf_classifier",
        "amf_classifier",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            n_estimators=4,
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "amf_regressor",
        "amf_regressor",
        fullest(
            "amf_regressor",
            **{k: v for k, v in FIT.items() if k != "half_life"},
            n_estimators=4,
            feature_health_half_life=25.0,
            breaks_half_life=25.0,
        ),
        [],
    ),
    (
        "hat_classifier",
        "hat_classifier",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "sgt_classifier",
        "sgt_classifier",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "hat_regressor",
        "hat_regressor",
        fullest(
            "hat_regressor",
            **{k: v for k, v in FIT.items() if k != "half_life"},
            feature_health_half_life=25.0,
            breaks_half_life=25.0,
        ),
        [],
    ),
    (
        "sgt_regressor",
        "sgt_regressor",
        fullest(
            "sgt_regressor",
            **{k: v for k, v in FIT.items() if k != "half_life"},
            feature_health_half_life=25.0,
            breaks_half_life=25.0,
        ),
        [],
    ),
    (
        "amrules",
        "amrules",
        fullest(
            "amrules",
            **{k: v for k, v in FIT.items() if k != "half_life"},
            feature_health_half_life=25.0,
            breaks_half_life=25.0,
        ),
        [],
    ),
    (
        "knn_regressor",
        "knn_regressor",
        fullest(
            "knn_regressor",
            **FIT,
            window_size=40.0,
            feature_health_half_life=25.0,
            breaks_half_life=25.0,
        ),
        [],
    ),
    (
        "multinomial",
        "multinomial",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            group="g",
            half_life=200.0,
            coef_every=0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "knn_classifier",
        "knn_classifier",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            group="g",
            window_rows=40,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "ordinal",
        "ordinal",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            group="g",
            half_life=200.0,
            coef_every=0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "arf_classifier",
        "arf_classifier",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "arf_regressor",
        "arf_regressor",
        fullest(
            "arf_regressor",
            **{k: v for k, v in FIT.items() if k != "half_life"},
            feature_health_half_life=25.0,
            breaks_half_life=25.0,
        ),
        [],
    ),
    (
        "online_bagging_classifier",
        "online_bagging_classifier",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            base={"type": "hoeffding_tree_classifier", "grace_period": 20.0},
            method="adwin",
            n_models=3,
            group="g",
            emit_clocks=True,
            emit_n_replaced=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "online_bagging_regressor",
        "online_bagging_regressor",
        fullest(
            "online_bagging_regressor",
            **FIT,
            base={"type": "ewridge"},
            method="adwin",
            n_models=3,
            emit_n_replaced=True,
        ),
        [],
    ),
    (
        "online_boosting_classifier",
        "online_boosting_classifier",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            base={"type": "hoeffding_tree_classifier", "grace_period": 20.0},
            method="bole",
            n_models=3,
            group="g",
            emit_clocks=True,
            emit_n_replaced=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "ew_cov",
        "ew_cov",
        dict(
            features=["x0", "x1", "x2"],
            stats=["mean", "var", "std", "cov", "corr", "partial_corr", "mahal"],
            precision_prior=1e-6,
            mahal_quantiles=[0.5, 0.99],
            pca=2,
            group="g",
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "ew_cov_lags",
        "ew_cov",
        dict(
            features=["x1", "x2"],
            stats=["corr", "lag_corr"],
            lags=[1, 3],
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "kmeans",
        "kmeans",
        dict(features=["x1", "x2"], n_clusters=4, half_life=25.0, coef_every=0, emit_clocks=True)
        | CLOCK,
        [],
    ),
    (
        "gmm",
        "gmm",
        dict(features=["x1", "x2"], n_components=1, half_life=25.0, coef_every=0, emit_clocks=True)
        | CLOCK,
        [],
    ),
    (
        "micro",
        "micro",
        dict(features=["x1", "x2"], eps=0.5, half_life=25.0, coef_every=0, emit_clocks=True)
        | CLOCK,
        [],
    ),
    (
        "ew_class",
        "ew_class",
        dict(
            features=["x1", "x2"],
            label="lab",
            classes=["down", "up"],
            precision_prior=1.0,
            half_life=25.0,
            coef_every=0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "seqtest",
        "seqtest",
        dict(targets=["y"], a="ewridge", b="kalman", emit_clocks=True),
        ["ewridge", "kalman"],
    ),
    (
        "marginal",
        "marginal",
        dict(
            targets=["y"],
            features=["x1", "x2"],
            lags=[1],
            bins=4,
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "deco",
        "deco",
        dict(features=["x0", "x1", "x2"], half_life=25.0, coef_every=0, emit_clocks=True, **CLOCK),
        [],
    ),
    (
        "corrchange",
        "corrchange",
        dict(features=["x1", "x2"], window_rows=40, emit_clocks=True, **CLOCK),
        [],
    ),
    (
        "bocpd",
        "bocpd",
        dict(features=["x1", "x2"], covariance_prior=[1.0], emit_clocks=True, **CLOCK),
        [],
    ),
    (
        "hmm",
        "hmm",
        dict(
            features=["x1", "x2"],
            n_components=2,
            precision_prior=0.1,
            half_life=25.0,
            coef_every=0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "rcov",
        "rcov",
        dict(
            features=["x1", "x2"],
            group="block",
            group_close="monotone",
            block_rows=300,
            emit_clocks=True,
        ),
        [],
    ),
    (
        "audit",
        "audit",
        dict(columns=["x0", "x1", "y"], group="g", pairs=True, clock="t", gap_cap=6.0),
        [],
    ),
    # Each target a series of returns, after a start of 50 rows; GJR with a
    # t, a forecast three rows ahead: every field it has. Its `y` and `z`
    # are the stream's GARCH returns (`GARCH_TARGETS`).
    (
        "garch",
        "garch",
        dict(
            targets=["y", "z"],
            vol="gjr",
            dist="t",
            forecast_rows=[3],
            warm_rows=50,
            group="g",
            coef_every=0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    # Three return series through GARCH margins, the asymmetric model
    # estimated after both starts of 50 rows: every field it has.
    (
        "dcc",
        "dcc",
        dict(
            targets=["y", "z", "x0"],
            asymmetric=True,
            margin_warm_rows=50,
            warm_rows=50,
            half_life=50.0,
            group="g",
            coef_every=0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    # A digest a target, read at three levels, the tails withheld until the
    # rows identify them: every field it has.
    (
        "tdigest",
        "tdigest",
        dict(
            targets=["y", "z"],
            quantiles=[0.05, 0.25, 0.95],
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    # A sketch a target over a clock window, read at three levels with their
    # tail means: every field it has.
    (
        "ddsketch",
        "ddsketch",
        dict(
            targets=["y", "z"],
            quantiles=[0.05, 0.25, 0.95],
            window_size=50.0,
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "dependence",
        "dependence",
        dict(
            targets=["y", "z"],
            features=["x0", "x1"],
            measures=["mi", "spearman", "kendall", "xi"],
            bins=8,
            bin_warm_rows=20,
            window_rows=60,
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "spectral",
        "spectral",
        dict(
            targets=["y", "z"],
            periods=[8.0, 3.0],
            group="g",
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "hawkes",
        "hawkes",
        dict(
            targets=["y", "z"],
            kernel_decays=[0.5, 2.0],
            group="g",
            half_life=25.0,
            coef_every=0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),  # Two components of three columns, every field they have.
    (
        "pca",
        "pca",
        dict(
            features=["x0", "x1", "x2"],
            n_components=2,
            group="g",
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    # Each target a series of returns, every field it has: the estimators,
    # both tests and the flag.
    (
        "realized",
        "realized",
        dict(
            targets=["y", "z"],
            lm_window_rows=30,
            group="g",
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    # Each target a series of returns, a term of each kind and the count.
    (
        "power_variation",
        "power_variation",
        dict(
            targets=["y", "z"],
            terms={
                "rv": {"powers": [2]},
                "bv": {"powers": [1, 1], "normalize": True},
                "lrv": {"kernel": "parzen", "bandwidth": 5, "center": True},
                "sub": {"powers": [2], "scale": 4},
            },
            group="g",
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    # A moment, a standardized one and a lagged cross-moment, each with its
    # standard error: every field it has.
    (
        "ewm_moments",
        "ewm_moments",
        dict(
            terms={"m3": {"x0": 3}, "kurt": {"x0": 4}, "ac1": {"x0": 1, "x1@1": 1}},
            kind={"kurt": "standardized"},
            emit_se=True,
            group="g",
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "bandit",
        "bandit",
        dict(
            features=["x1", "x2"],
            arm="lab",
            arms=["down", "up"],
            reward="y",
            policy="epsilon_greedy",
            group="g",
            half_life=25.0,
            coef_every=0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "half_space_trees",
        "half_space_trees",
        dict(
            features=["x1", "x2"],
            n_trees=8,
            height=5,
            window_rows=50,
            group="g",
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    (
        "random_cut_forest",
        "random_cut_forest",
        dict(
            features=["x1", "x2"],
            n_trees=10,
            tree_size=64,
            group="g",
            clock="t",
            gap_cap=6.0,
            emit_clocks=True,
        ),
        [],
    ),
    # Two targets, two quantiles and a shortfall each: every field it has.
    (
        "dist_fit",
        "dist_fit",
        dict(
            targets=["y", "z"],
            quantiles=[0.05, 0.95],
            es_levels=[0.05],
            group="g",
            half_life=25.0,
            emit_clocks=True,
            **CLOCK,
        ),
        [],
    ),
    # Four series on one factor of a VAR(2), with a smoother of three rows:
    # every factor field filled.
    (
        "dynamic_factor",
        "dynamic_factor",
        fullest(
            "dynamic_factor",
            targets=["y", "z", "x1", "x2"],
            n_factors=1,
            factor_order=2,
            smooth_lag=3,
            group="g",
            half_life=25.0,
            **CLOCK,
        ),
        [],
    ),
]


#: The specs whose `y` and `z` are the stream's GARCH returns, `ry` and `rz`.
GARCH_TARGETS = {"garch"}


def measure_fields() -> dict[str, float]:
    """Bytes per row of every output field of every spec in ``WORKLOAD``,
    keyed ``memory.<spec>.<field>``."""
    frame = stream()
    returns = frame.with_columns(y=pl.col("ry"), z=pl.col("rz"))
    built: dict[str, dict] = {}
    out: dict[str, float] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        for name, builder, kw, reads in WORKLOAD:
            built[name] = getattr(rp.spec, builder)(name, **kw)
            df = returns if name in GARCH_TARGETS else frame
            if name == "dynamic_factor":
                # The workload's targets are lines of its features, which one
                # factor cannot start on.
                df = one_factor(df, ("y", "z", "x1", "x2"))
            result = rp.ModelBank([built[r] for r in reads] + [built[name]]).fit_predict(df)
            col = result[name]
            # A budget is the size of what the model emits, so a stream the
            # model cannot learn from (every row withheld) measures an empty
            # field: `vector_ar`'s `coef` was budgeted at 8.125 bytes a row,
            # a list that is null on every row, because the workload's `z`
            # was a constant (the GARCH loop below once reassigned the name),
            # which is collinear with the intercept, so its Gram was singular
            # on every platform and every row was `not_identified`. Every
            # model with a `coef` learns here: at most a quarter of its rows
            # are null (zero weights, null targets and features, the start).
            if "coef" in col.struct.fields:
                empty = col.struct.field("coef").is_null().mean()
                assert empty < 0.5, (
                    f"{name}: coef is null on {empty:.0%} of the rows, so its budget would "
                    "measure an empty field; make the workload one the model can learn from"
                )
            for field in col.struct.fields:
                size = col.struct.field(field).estimated_size()
                out[f"memory.{name}.{field}"] = size / df.height
    return out


def _held(kind: str, measured: dict[str, float], measure: bool = False) -> None:
    """Hold ``measured`` to the budgets, report it, and write it out; with
    ``measure``, or in a measuring run, report without failing."""
    doc = budgets.load()
    measure = measure or budgets.measuring()
    found = _baseline()
    baseline = found if isinstance(found, budgets.Baseline) else None
    verdicts = budgets.judge_all(doc, measured, measure, baseline)
    title = f"{kind} budgets ({sys.platform}, Python {sys.version_info.major}."
    title += f"{sys.version_info.minor})" + (" -- measuring run" if measure else "")
    budgets.write_summary(budgets.report(doc, verdicts, title=title, baseline=found))
    out = os.environ.get("RHEON_BUDGETS_OUT")
    # The resident memory only where its budget is held: every leg wrote it
    # under one name per platform, so `apply` could take a 3.14 leg's file.
    if out and (kind != "rss" or _rss_held_here()):
        Path(out).mkdir(parents=True, exist_ok=True)
        name = kind if kind == "memory" else f"{kind}-{PLATFORM}"
        (Path(out) / f"{name}.json").write_text(
            json.dumps(measured, indent=1, sort_keys=True), encoding="utf-8"
        )
    failed = [v.message for v in verdicts if v.failed]
    assert not failed, "\n".join(failed)


# `estimated_size()` is py-polars' count of the buffers: another Polars may count
# them otherwise, so the canary, which unpins it, leaves this out.
@pytest.mark.pins
def test_every_field_of_every_model_at_its_fullest_within_its_budget():
    measured = measure_fields()
    # Every model of the workload measured, at its fullest: a regression's
    # diagnostics are there, so a field that stopped being emitted shows.
    specs = {k.split(".")[1] for k in measured}
    assert specs == {name for name, *_ in WORKLOAD}
    for name, field in (
        ("ewridge", "coef"),
        ("ewridge", "lo_y"),
        ("ewridge", "influence_y"),
        ("ewridge", "se_coef_hc0"),
        ("lasso", "selected_y"),
        ("kalman", "se_coef"),
        ("ew_cov", "mahal_q0.99"),
        ("ew_cov", "pc1_score"),
    ):
        assert f"memory.{name}.{field}" in measured, sorted(k for k in measured if name in k)
    # `coef` on every row: the dense form, which the budget is for.
    assert measured["memory.ewridge.coef"] > 8 * 4
    budgeted = {k for k in budgets.entries(budgets.load()) if k.startswith("memory.")}
    stale = sorted(budgeted - set(measured))
    assert not stale, f"budgets for fields the workload no longer emits: {stale}"
    _held("memory", measured)


# --- peak resident memory ----------------------------------------------------------

PLATFORM = {"linux": "linux", "darwin": "darwin", "win32": "windows"}[sys.platform]

#: The child: read the input, return the allocator's freed memory, take the
#: baseline as the process's *current* resident size, run while a thread
#: samples the current resident size, and report the peak over the baseline in
#: MiB. It is not `ru_maxrss` or Windows' `peak_wset`: those are high-water
#: marks that never fall, so reading the input at a transient peak above the
#: run's own (multi-threaded decompression does that on Linux) left the run
#: no way to raise it, and the delta read 0.0 (CI, 2026-10-12). The sampler
#: sees a sustained peak, which is what a run's output and state are; a spike
#: shorter than its 2 ms period is not what this budget holds.
CHILD = textwrap.dedent(
    """
    import gc, json, sys, threading, time
    import polars as pl, rheon.polars as po, psutil

    proc = psutil.Process()
    case, src, dst, spec = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
    BARS_AGGS = dict(
        open=pl.col("x0").first(), high=pl.col("x0").max(), low=pl.col("x0").min(),
        close=pl.col("x0").last(), flow=pl.col("y0").sum(), rows=pl.len(),
    )
    df = None if case.startswith(("streaming", "collect", "bars")) else pl.read_parquet(src)
    if case.startswith("predict"):
        # Fitted before the baseline: the run is the scoring alone.
        bank = po.ModelBank([spec])
        bank.fit_predict(df)
    gc.collect()
    if sys.platform.startswith("linux"):
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)  # freed arenas back to the system
    base = proc.memory_info().rss
    peak = [base]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.002)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    if case.startswith("streaming"):
        pl.scan_parquet(src).rheon.fit_predict([spec]).sink_parquet(dst)
        rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
    elif case.startswith("bars"):
        po.stream.bars(pl.scan_parquet(src), **spec, **BARS_AGGS).sink_parquet(dst)
        rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
    elif case.startswith("collect"):
        # The negative control: the source read whole inside the run, and
        # then handed to the same plan.
        pl.read_parquet(src).lazy().rheon.fit_predict([spec]).sink_parquet(dst)
        rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
    elif case.startswith("predict"):
        out = bank.predict(df)
        rows = out.height
    else:
        out = po.ModelBank([spec]).fit_predict(df)
        rows = out.height
    peak[0] = max(peak[0], proc.memory_info().rss)
    stop.set()
    sampler.join()
    print(json.dumps({"rows": rows, "mib": (peak[0] - base) / 2**20}))
    """
)


def _frame(rows: int, k: int, m: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, k))
    y = x @ rng.standard_normal((k, m)) + 0.5 * rng.standard_normal((rows, m))
    data = {f"x{j}": x[:, j] for j in range(k)} | {f"y{j}": y[:, j] for j in range(m)}
    return pl.DataFrame(data | {"t": np.cumsum(rng.exponential(1.0, rows))})


def _spec(case: str) -> tuple[dict, pl.DataFrame]:
    if case == "ewridge_10_targets":
        df = _frame(200_000, 20, 10)
        spec = rp.spec.ewridge(
            "m", targets=[f"y{j}" for j in range(10)], features=[f"x{j}" for j in range(20)],
            clock="t", half_life=1000.0, gap_cap=100.0,
        )  # fmt: skip
    elif case == "ew_cov_wide":
        df = _frame(200_000, 20, 1)
        spec = rp.spec.ew_cov(
            "m", features=[f"x{j}" for j in range(20)], clock="t", half_life=1000.0, gap_cap=100.0
        )
    elif case == "predict_wide":
        df = _frame(20_000, 1_000, 1)
        spec = rp.spec.sgd(
            "m", targets=["y0"], features=[f"x{j}" for j in range(1_000)], clock="t",
            half_life=1000.0, gap_cap=100.0, learning_rate=0.001,
        )  # fmt: skip
    elif case == "ewridge_window":
        df = _frame(200_000, 20, 1)
        spec = rp.spec.ewridge(
            "m", targets=["y0"], features=[f"x{j}" for j in range(20)], clock="t",
            half_life=1000.0, gap_cap=100.0, window_size=20_000.0,
        )  # fmt: skip
    elif case == "bocpd_runs":
        df = _frame(50_000, 4, 1)
        spec = rp.spec.bocpd(
            "m", features=[f"x{j}" for j in range(4)], clock="t", gap_cap=100.0,
            prune_below=1e-6, max_run=200,
        )  # fmt: skip
    elif case == "bars_5m":
        # The call's keywords; the child adds the six aggregates.
        df = _frame(STREAMED_ROWS, 5, 1)
        spec = {"clock": "t", "kind": "count", "threshold": BAR_ROWS}
    else:
        df = _frame(STREAMED_ROWS, 5, 1)
        spec = rp.spec.ewridge(
            "m", targets=["y0"], features=[f"x{j}" for j in range(5)], clock="t",
            half_life=1000.0, gap_cap=100.0,
        )  # fmt: skip
    return spec, df


#: Rows of the streamed run: five times what a budget near 200 MiB could
#: hold whole. The frame is 267 MiB in memory and 251 MiB as parquet.
STREAMED_ROWS = 5_000_000

#: Rows of a bar in the streamed bars run: 50,000 bars of 100 rows each.
BAR_ROWS = 100

#: The standard runs: a ten-target regression over 200,000 rows (the shape
#: whose dense `coef` cost +3.9 GiB), 230 moments a row over 200,000, an eager
#: `predict` of 1,000 features over 20,000 rows (it copies the task's
#: features into rows, `n * k * 8` bytes), a windowed `ewridge` (its ring of
#: snapshots), `bocpd` holding up to 200 runs, and five million rows streamed
#: from a parquet scan to a parquet sink, through a bank and, as
#: `bars_5m`, through `rp.stream.bars` (count bars of 100 rows with six
#: aggregates). The bars' own state is the open bar, 825 bytes saved, at
#: any length; what the run's peak holds besides is the scan's decoded
#: batches ahead of the operator. Measured on Linux (4 threads, a prefetch
#: of one row group, 2026-11-23): 56, 98 and 136 MiB at 1M, 3M and 5M rows,
#: where the bank's run read 123 and 131 at 1M and 5M. The same rows fed
#: from memory hold flat, and a scan of the clock column alone grows by its
#: 8 bytes a row, so the growth is the scan's read-ahead, which this budget
#: holds at its 5M-row figure.
#:
#: The streamed run is what holds the plan to a bounded peak, so its input is
#: larger than any budget it could pass whole (review round 9, J-1: at a
#: million rows, 53 MiB, the plan fed a frame collected first peaked at 185.8
#: MiB, under the streaming run's own 192.8 and inside the budget). It rules
#: out a source read whole, a read-ahead without limit and chunks kept
#: instead of yielded: `collect_then_plan`, the same plan on the frame read
#: whole inside the run, must exceed the streamed run's budget by more than
#: its tolerance (`test_the_peak_memory_of_the_standard_runs_within_its_budget`).
#: Polars reads one row group ahead on four threads, and the allocator gives
#: back freed pages at once, so the peak is the live memory: on 2026-10-23
#: (macOS, load 21-23) 131 / 157 / 163 MiB streamed at 1M / 3M / 5M rows,
#: against 148 / 265 / 383 collected first. With the allocator's default page
#: retention the streamed peak grows with the file, 208 / 330 / 340 MiB, and
#: at a million rows the two could not be told apart (208 against 207).
RSS_CASES = (
    "ewridge_10_targets",
    "ew_cov_wide",
    "predict_wide",
    "ewridge_window",
    "bocpd_runs",
    "streaming_5m",
    "bars_5m",
)
#: Each case's environment beyond the child's own: the streamed run's and its
#: control's. `_RJEM_MALLOC_CONF` is Polars' jemalloc on Linux and macOS, and
#: `MIMALLOC_PURGE_DELAY` its mimalloc on Windows.
STREAMED_ENV = {
    "POLARS_ROW_GROUP_PREFETCH_SIZE": "1",
    "POLARS_MAX_THREADS": "4",
    "_RJEM_MALLOC_CONF": "dirty_decay_ms:0,muzzy_decay_ms:0",
    "MIMALLOC_PURGE_DELAY": "0",
}
RSS_ENV = {
    "streaming_5m": STREAMED_ENV,
    "collect_then_plan": STREAMED_ENV,
    "bars_5m": STREAMED_ENV,
}


def _floor_python() -> tuple[int, int]:
    """The oldest Python the package supports, from `requires-python`."""
    spec = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    major, minor = spec["project"]["requires-python"].removeprefix(">=").split(".")[:2]
    return int(major), int(minor)


#: Set to ``false`` by CI on a leg whose peak is reported but not held: the
#: second Windows image, `windows-2022`, beside `windows-latest`, which
#: holds the one ``rss.*.windows`` budget (ci.yml's pytest step says why).
RSS_HELD_VARIABLE = "RHEON_RSS_HELD"


def _rss_held_here() -> bool:
    """Whether this run holds the resident memory to its budget: CI's leg at
    each OS's floor Python, on the one image per OS that holds it."""
    return (
        os.environ.get("CI") == "true"
        and sys.version_info[:2] == _floor_python()
        and os.environ.get(RSS_HELD_VARIABLE, "true") != "false"
    )


def _peak(case: str, spec: dict, src: Path, dst: Path, rows: int) -> float:
    """The peak over the baseline of ``case`` in a child interpreter, MiB."""
    r = subprocess.run(
        [sys.executable, "-c", CHILD, case, str(src), str(dst), json.dumps(spec)],
        capture_output=True, text=True, encoding="utf-8",
        env=child.env(**RSS_ENV.get(case, {})), timeout=600,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    # The run happened, over every row, and took memory to do it.
    assert got["rows"] == rows, (case, got)
    assert got["mib"] > 1.0, (case, got)
    return got["mib"]


def _settled(got: float, budget: float, tol: float, again: Callable[[], float]) -> float:
    """The peak to judge: a reading that would fail its budget on either side
    is read once more. Past the tolerance the lesser is kept: one reading can
    read over what the run needs. CI's Windows leg read streaming_5m at
    114-130 MiB over 14 runs of rheon-dev/rheon (2026-11-21 to 11-28) and
    once at 155.4 (a15506fc), where the next run, of a tree with the same
    streamed path, read 118.6. Under the point that tightens the budget the
    greater is kept: the peak is sampled, and a sample can miss it. The same
    leg read ewridge_window at 132-152 MiB, and twice at 104 and 112 (CI
    51818408984). A growth, or a gain, reads past its line twice."""
    if budget and got > (1 + tol) * budget:
        return min(got, again())
    if got < (1 - tol * budgets.TIGHTEN_SHARE["rss"]) * budget:
        return max(got, again())
    return got


@pytest.mark.parametrize(
    ("first", "second", "want"),
    [
        (131.0, 90.0, 90.0),  # past 30% over: read again, the lesser
        (131.0, 140.0, 131.0),
        (130.0, 90.0, 130.0),  # at it: within, read once
        (92.0, 100.0, 100.0),  # past 7.5% under: read again, the greater
        (92.0, 80.0, 92.0),
        (92.5, 100.0, 92.5),  # at it: within, read once
    ],
)
def test_a_peak_that_would_fail_its_budget_is_read_twice(first, second, want):
    assert _settled(first, 100.0, 0.30, lambda: second) == want
    # With no budget yet there is nothing to fail: read once.
    assert _settled(first, 0.0, 0.30, lambda: second) == first


@pytest.mark.extended(reason="memory: eight child interpreters, up to five million rows each")
@pytest.mark.serial
@pytest.mark.pins
def test_the_peak_memory_of_the_standard_runs_within_its_budget(tmp_path):
    measured = {}
    doc = budgets.load()
    for case in RSS_CASES:
        spec, df = _spec(case)
        src, dst = tmp_path / f"{case}.parquet", tmp_path / f"{case}.out.parquet"
        df.write_parquet(src)
        rows = df.height // BAR_ROWS if case == "bars_5m" else df.height
        got = _peak(case, spec, src, dst, rows)
        table = doc["rss"].get(case, {}).get(PLATFORM, {})
        got = _settled(
            got,
            table.get("budget", 0.0),
            doc["meta"]["tolerance"]["rss"],
            functools.partial(_peak, case, spec, src, dst, rows),
        )
        measured[f"rss.{case}.{PLATFORM}"] = got
        if case == "streaming_5m":
            # The negative control: the same rows read whole and then planned
            # must fail the streamed run's budget, or the budget cannot see
            # the regression it is for.
            control = _peak("collect_then_plan", spec, src, dst, df.height)
            tolerance = doc["meta"]["tolerance"]["rss"]
            budget = doc["rss"].get("streaming_5m", {}).get(PLATFORM, {}).get("budget", 0.0)
            ceiling = (1 + tolerance) * max(measured[f"rss.{case}.{PLATFORM}"], budget)
            assert control > ceiling, (control, ceiling, measured)
        src.unlink()
    budgeted = {k for k in budgets.entries(budgets.load()) if k.startswith("rss.")}
    stale = sorted(k for k in budgeted if k.split(".")[1] not in RSS_CASES)
    assert not stale, f"budgets for runs this test no longer makes: {stale}"
    # Held where the budget is measured, CI's leg at each OS's floor Python,
    # and reported everywhere else. The interpreter and the machine each move
    # the peak by about a fifth by themselves (2026-10-12): on CI's
    # macOS runner 3.14 read 18-20% under 3.12, and the streaming run read
    # 291 MiB on a 14-core M4 Pro against 237 on that runner, one build.
    _held("rss", measured, measure=not _rss_held_here())


#: Two `fit_predict` calls in series, as one query (task 348): three factor
#: ridges, whose residuals, taken out of their structs by a `with_columns`,
#: feed a windowed ridge with a forward target and an embargo, about eight
#: times slower a row. The child reports the peak resident memory over its
#: baseline, sampled as `CHILD` does, and the rows it read.
CHAIN_CHILD = textwrap.dedent(
    """
    import gc, json, sys, threading, time
    import polars as pl, rheon.polars as po, psutil

    proc = psutil.Process()
    src = sys.argv[1]
    clock = dict(clock="ts", gap_cap="5m", group="g")
    factors = [
        po.spec.ewridge(
            f"fac{f}", targets=[f"d{f}"], features=[f"x{f}_{j}" for j in range(4)],
            half_life="2h", **clock,
        )
        for f in range(3)
    ]
    forward = po.ops.ewm_mean("y", half_life="30s", window_size="150s", reverse=True) - pl.col("y")
    stage2 = po.spec.ewridge(
        "stage2", targets=[forward.alias("B")], features=[f"resid_d{f}" for f in range(3)],
        window_size="2h", half_life=float("inf"), embargo="150s", min_weight=500.0, **clock,
    )
    residuals = [pl.col(f"fac{f}").struct.field(f"resid_d{f}") for f in range(3)]
    plan = (
        pl.scan_parquet(src)
        .rheon.fit_predict(factors)
        .with_columns(residuals)
        .rheon.fit_predict([stage2])
    )
    gc.collect()
    if sys.platform.startswith("linux"):
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    base = proc.memory_info().rss
    peak = [base]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.002)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    rows = 0
    for batch in plan.collect_batches():
        rows += batch.height
    peak[0] = max(peak[0], proc.memory_info().rss)
    stop.set()
    sampler.join()
    print(json.dumps({"rows": rows, "mib": (peak[0] - base) / 2**20}))
    """
)

#: The two lengths of the chained stream, rows.
CHAIN_ROWS = (1_000_000, 4_000_000)

#: The most the chained run's peak may grow from the shorter stream to the
#: longer, MiB. Measured on macOS (M4 Pro, py-polars 2.0.0, three runs,
#: 2026-11-06): 331 and 419 MiB, +88, where the source that handed Polars its
#: whole 100,000-row chunks read 369 and 1,222, +853. The first stage's
#: output is about 290 bytes a row, so a chain that kept what it ran ahead of
#: the second stage grows by about 830 MiB over the 3,000,000 rows between
#: the two. The +88 is not growth in time: the longer run holds about 405
#: MiB from its first second to the input's end, and the shorter one's input
#: runs out before its frames in flight fill.
CHAIN_GROWTH_MIB = 250.0

#: The child reads resident memory, and py-polars 1.x memory-maps the
#: parquet file it scans: the file's pages it has read count in the resident
#: set, though they are clean and the system drops them under pressure, so
#: the peak grows by the file's size. Measured on 2026-11-09 (macOS, the
#: test's settings, one wheel, load 3-7): 413 / 627 / 895 MiB at 1M / 2M /
#: 4M rows on 1.37.0, 414 / 642 / 878 on 1.44.2, 326 / 416 / 413 on 2.0.0,
#: and the most memory the process held at once 316 / 408 / 406 on 1.37.0
#: against 318 / 408 / 405 on 2.0.0. A bare scan of the 4M-row file, read
#: as fast as it comes, peaks at 540 MiB resident and 59 held on 1.37.0
#: (likewise 1.40.1, 1.42.1 and 1.44.2), and at 59 resident and 55 held on
#: 2.0.0 (60 and 56 on 2.1.0), where the file is not mapped. The frames Polars keeps in flight
#: are the same on both: 48 of a source's frames on four threads ahead of a
#: slow reader behind a `with_columns`.
NEEDS_UNMAPPED_SCAN = needs_polars(
    "2.0.0",
    "py-polars 1.x memory-maps the parquet file it scans, so the resident peak grows by the "
    "file's size",
)


def _chain_input(path: Path, rows: int) -> None:
    """The factor pipeline's columns, one instrument, a row a second:
    ``x<f>_<j>`` inputs, ``d<f>`` dependents on them with noise, and ``y``
    a random walk."""
    rng = np.random.default_rng(3)
    cols: dict[str, Any] = {}
    for f in range(3):
        xs = rng.standard_normal((4, rows))
        cols |= {f"x{f}_{j}": xs[j] for j in range(4)}
        cols[f"d{f}"] = rng.normal(0, 1, 4) @ xs + 0.3 * rng.standard_normal(rows)
    cols["y"] = np.cumsum(rng.normal(0, 0.01, rows))
    second = pl.Series(np.arange(rows, dtype=np.int64) * 1_000_000_000)
    pl.DataFrame(
        {"ts": second.cast(pl.Datetime("ns")), "g": pl.repeat("i0", rows, eager=True), **cols}
    ).write_parquet(path)


@pytest.mark.extended(reason="memory: two child interpreters, up to four million rows each")
@pytest.mark.serial
@NEEDS_UNMAPPED_SCAN
def test_two_fit_predicts_in_series_hold_memory_flat_in_the_streams_length(tmp_path):
    """Chained through a `with_columns`, the first stage's source runs ahead
    of the second by as many frames as Polars keeps in flight before a node
    that runs on every thread, about ten a thread. Handed over as 100,000-row
    chunks of its output, that was the whole of a four-million-row stream on
    four threads; in slices of at most a mebibyte it is a few chunks' worth,
    whatever the stream's length."""
    peaks = []
    for rows in CHAIN_ROWS:
        src = tmp_path / f"chain_{rows}.parquet"
        _chain_input(src, rows)
        r = subprocess.run(
            [sys.executable, "-c", CHAIN_CHILD, str(src)],
            capture_output=True, text=True, encoding="utf-8",
            env=child.env(**STREAMED_ENV), timeout=600,
        )  # fmt: skip
        assert r.returncode == 0, r.stderr[-3000:]
        got = json.loads(r.stdout.strip().splitlines()[-1])
        assert got["rows"] == rows, got
        assert got["mib"] > 1.0, got
        peaks.append(got["mib"])
        src.unlink()
    assert peaks[1] - peaks[0] < CHAIN_GROWTH_MIB, peaks


#: A command-line run's peak resident memory, in MiB, sampled every 2 ms
#: from the child's start: no baseline is taken, since both runs it is
#: compared with start alike.
def _cli_peak(cli: Path, *args: str) -> float:
    import threading
    import time

    import psutil

    proc = subprocess.Popen([str(cli), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    peak = [0]
    watched = psutil.Process(proc.pid)

    def sample():
        while proc.poll() is None:
            try:
                peak[0] = max(peak[0], watched.memory_info().rss)
            except psutil.Error:
                return
            time.sleep(0.002)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    out, err = proc.communicate(timeout=600)
    sampler.join()
    assert proc.returncode == 0, err.decode()[-3000:]
    return peak[0] / 2**20


#: The two streams of the closing run: groups of two rows, closed in key
#: order, so one is open at a time.
CLOSE_GROUPS = (250_000, 2_000_000)

#: The most the closing run's growth from the shorter stream to the longer
#: may exceed the control's, MiB. Each group closed was a map entry of its
#: key and its reason, about 190 bytes by the review's measurement of the
#: memory footprint. By this test's peak resident memory (2026-11-20, macOS,
#: a debug build), 151 MiB over the control before the closed groups'
#: entries were dropped, and under it after.
CLOSE_EXCESS_MIB = 100.0


def _closing_input(path: Path, groups: int) -> None:
    """``groups`` groups of two rows, keyed by integers in key order."""
    rng = np.random.default_rng(5)
    n = 2 * groups
    x = rng.normal(size=(3, n))
    keys = np.repeat(np.arange(groups, dtype=np.int64), 2)
    pl.DataFrame({"g": keys, "x0": x[0], "x1": x[1], "y": x[2]}).write_parquet(
        path, row_group_size=100_000
    )


@pytest.mark.extended(reason="memory: four command-line runs, up to four million rows each")
@pytest.mark.serial
def test_a_closing_run_holds_memory_flat_in_the_groups_it_closes(tmp_path, rheon_cli):
    """Review P5: a command-line run under ``group_close`` kept, for its
    closing lines, an entry for every group it ever saw, the closed ones
    too, so its memory grew with the groups the stream closed. ``ew_cov``
    emits ``withheld_reason``, which the entries hold, and ``marginal``
    does not, so its run is the control: whatever else grows with the
    groups grows in both."""
    growth = {}
    for model in ("ew_cov", "marginal"):
        config = tmp_path / f"{model}.toml"
        targets = 'targets = ["y"]\n' if model == "marginal" else ""
        config.write_text(
            f'chunk_size = 20000\n[[specs]]\nname = "c"\nfeatures = ["x0", "x1"]\n{targets}'
            'half_life = 500.0\ngroup = "g"\ngroup_close = "monotone"\n'
            f'[specs.model]\ntype = "{model}"\n',
            encoding="utf-8",
        )
        peaks = []
        for groups in CLOSE_GROUPS:
            src = tmp_path / f"close_{groups}.parquet"
            if not src.exists():
                _closing_input(src, groups)
            peaks.append(
                _cli_peak(
                    rheon_cli,
                    "--config",
                    str(config),
                    "--input",
                    str(src),
                    "--no-output",
                    "--closed-groups",
                    str(tmp_path / "closed.parquet"),
                )  # fmt: skip
            )
        growth[model] = peaks[1] - peaks[0]
    assert growth["ew_cov"] - growth["marginal"] < CLOSE_EXCESS_MIB, growth


@pytest.mark.parametrize(
    ("floor", "image_held"), [(True, None), (True, "true"), (True, "false"), (False, None)]
)
def test_the_resident_memory_is_written_out_only_where_its_budget_is_held(
    tmp_path, monkeypatch, floor, image_held
):
    """Every CI leg wrote ``rss-<platform>.json`` under one name, so
    ``budgets.py apply`` given a 3.14 leg's file would set the floor's
    budgets from peaks up to 7% apart (review 8, E-5). Only the leg that
    holds the budget writes it. Of the two Windows images at the floor,
    `windows-2022` is told it does not (task 273 (a2)): the two read the
    six runs up to 8% apart on one build, and each failed the budget as
    one to tighten."""
    module = sys.modules[__name__]
    here = sys.version_info[:2]
    monkeypatch.setattr(module, "_floor_python", lambda: here if floor else (here[0], here[1] + 1))
    monkeypatch.setenv("CI", "true")
    if image_held is None:
        monkeypatch.delenv(RSS_HELD_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(RSS_HELD_VARIABLE, image_held)
    held = floor and image_held != "false"
    monkeypatch.setenv("RHEON_BUDGETS_OUT", str(tmp_path))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    measured = {f"rss.{case}.{PLATFORM}": 1.0 for case in RSS_CASES}
    _held("rss", measured, measure=True)
    written = tmp_path / f"rss-{PLATFORM}.json"
    assert written.exists() == held
    if held:
        assert json.loads(written.read_text(encoding="utf-8")) == measured
    # The bytes per row are the same number on every leg, written by each.
    _held("memory", {"memory.ewridge.pred_y": 8.125}, measure=True)
    assert (tmp_path / "memory.json").exists()
