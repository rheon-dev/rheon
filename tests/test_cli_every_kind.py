"""The command line writes what the bank writes, for every kind at its fullest
(task 278, b32; PARAMS A8).

Each case is one kind with every option its TOML can carry switched on: the
stream keys (a clock, a half-life or ``lam``, a gap cap, a weight, a session
and its gap, groups, the readiness gates, the coefficient cadence, an
embargo), every diagnostic the kind takes with its memory, and every one of
the kind's model keys. Options that cannot sit together are split across a
kind's cases. The spec goes to the command line as TOML (``spec_toml``) over
a parquet file this module writes, and to ``ModelBank.fit_predict`` over the
same rows; every field of every spec is held to the bit, and so are the saved
state's bytes and, where groups close, the closed-groups sidecar. Both run
the same arithmetic, so any difference is a defect, not a tolerance.

The run-level keys vary from case to case: the chunk size (the bank takes
the whole frame in one call, so this is chunk invariance through the command
line too), the thread count, the output layout and the output format.

``test_every_kind_and_key_is_covered`` keeps the cases honest: every kind
the TOML takes has a case, every model key is used by a case
of its kind, and every ``[[specs]]`` key is used by a case of each kind or
refused by that kind.
"""

from __future__ import annotations

import datetime as dt
import re
import subprocess
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl
import pytest

from conftest import _toml_value, spec_toml
from data import one_factor
from rheon import polars as rp
from test_outliers import BOTH, FEATURES

TIER = "mixed"

REPO = Path(__file__).resolve().parent.parent
INF = float("inf")
F3 = ["x0", "x1", "x2"]
XY: dict[str, Any] = dict(targets=["y", "z"], features=F3)


def stream(n: int = 1500, seed: int = 7) -> pl.DataFrame:
    """Three interleaved groups on an irregular clock with two gaps past the
    cap, a session change and a level shift halfway, null features and
    targets, zero weights, a 0/1 target, a class label, a per-row hazard, an
    exogenous driver, 0/1 weights, monotone blocks of 500 rows, three series
    on one factor, and the clock again as a Datetime."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.choice([0.5, 1.0, 1.5, 2.0], size=n))
    t[n // 4 :] += 40.0
    t[3 * n // 4 :] += 40.0
    x = rng.standard_normal((n, 3))
    y = 0.5 + x @ np.array([1.0, -0.5, 0.0]) + 0.3 * rng.standard_normal(n)
    y[n // 2 :] += 2.0
    z = 0.2 * y + x[:, 2] + 0.3 * rng.standard_normal(n)
    w = rng.uniform(0.5, 1.5, n)
    w[rng.choice(n, n // 25, replace=False)] = 0.0
    x0 = x[:, 0].copy()
    x0[rng.choice(n, n // 100, replace=False)] = np.nan
    yy = y.copy()
    yy[rng.choice(n, n // 100, replace=False)] = np.nan
    df = pl.DataFrame(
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
            "h": rng.uniform(50.0, 200.0, n),
            "e": rng.standard_normal(n),
            "w01": (rng.uniform(size=n) > 0.05).astype(float),
        }
    ).with_columns(
        pl.col("x0", "y").fill_nan(None),
        ts=pl.datetime(2024, 1, 2) + pl.duration(microseconds=(pl.col("t") * 1e6).cast(pl.Int64)),
    )
    return one_factor(df.with_columns(f0=0.0, f1=0.0, f2=0.0), ("f0", "f1", "f2"))


# ------------------------------------------------------------- the key sets

#: The stream keys a kind with a decay takes together.
STREAM: dict[str, Any] = dict(
    clock="t",
    half_life=25.0,
    gap_cap=6.0,
    weight="w",
    session="s",
    session_gap=30.0,
    group="g",
    min_weight=3.0,
    min_settled_frac=0.05,
    max_rows_between_coefs=7,
    emit_clocks=True,
)
#: The other stream keys, which cannot sit beside the first set: ``lam`` for
#: ``half_life``, a session reset for a session gap, a clock cadence for the
#: row cap, and an embargo, which no group close can sit beside.
STREAM2: dict[str, Any] = dict(
    clock="t",
    lam=0.97,
    gap_cap=6.0,
    weight="w",
    restart_after_step_back=10.0,
    on_step_back="skip",
    session="s",
    session_gap="reset",
    coef_every=5.0,
    embargo=3.0,
    fit_intercept=False,
    emit_clocks=True,
)
#: One case of each kind runs its groups to a close: monotone blocks of 500
#: rows, each closed group drained to the sidecar. (Blocks of 100 rows were
#: too short for the diagnostics to warm up in.)
CLOSE: dict[str, Any] = dict(group="block", group_close="monotone")
#: The kinds that report no coefficients take no cadence for them.
NOCOEF = {k: v for k, v in STREAM.items() if k != "max_rows_between_coefs"}
NOCOEF2 = {k: v for k, v in STREAM2.items() if k != "coef_every"}
#: The kinds that decay nothing by a half-life take neither it nor a gate on
#: settling toward it.
NODECAY = {k: v for k, v in NOCOEF.items() if k not in ("half_life", "min_settled_frac")}
NODECAY2 = {k: v for k, v in NOCOEF2.items() if k != "lam"}

#: Every stream diagnostic, with its memory.
OUTPUTS: dict[str, Any] = dict(
    emit_sigma=True,
    emit_zscore=True,
    emit_metrics=True,
    conformal=0.9,
    conformal_rate=0.01,
    emit_conformal_p=True,
    conformal_p_window_rows=100,
    resid_quantiles=[0.1, 0.9],
    emit_autocorr=True,
    resid_autocorr_lag=2,
    emit_drift=True,
    drift_delta=0.01,
    drift_threshold=20.0,
    emit_calibration=True,
    calibration_half_life=40.0,
    emit_breaks=True,
    breaks_half_life=40.0,
    emit_specification=True,
    emit_arch_lm=True,
    arch_lm_lags=3,
    emit_white=True,
    white_interaction_terms=True,
    specification_half_life=40.0,
    ljung_box_lags=3,
    # 1, where the target does not look ahead: ARCH LM and White read their
    # residuals as independent and are refused above it (review 584, P3-2).
    horizon_rows=1,
    emit_tails=True,
    tails_half_life=40.0,
    emit_feature_health=True,
    feature_health_half_life=40.0,
    feature_ks_window_rows=30,
    feature_ks_recent_rows=10,
    emit_target_weight=True,
)
#: What a least-squares fit adds.
LS: dict[str, Any] = dict(
    emit_error_inflation=True,
    max_error_inflation=3.0,
    emit_se_coef=True,
    emit_robust_se=True,
    robust_se_half_life=40.0,
    robust_se_lags=2,
    emit_influence=True,
    emit_cooks_distance=True,
    emit_dfbetas=True,
    influence_half_life=40.0,
)
#: What a grid of slots adds.
GRID: dict[str, Any] = dict(emit_selected=True, emit_averaged=True, average_eta=0.5)
WINDOW: dict[str, Any] = dict(
    window_size=60.0,
    closed="both",
    snapshot_every=5.0,
    max_rows_between_snapshots=10,
    window_budget={"thin": 64.0},
)


def full(**kw: Any) -> dict[str, Any]:
    """A regression's first set: the stream keys and every diagnostic."""
    return {**XY, **STREAM, **OUTPUTS, **kw}


def full2(**kw: Any) -> dict[str, Any]:
    """A regression's second set, with drift resetting the fit: at threshold
    6 it fires a handful of times on this stream and leaves the diagnostics
    time to warm up between (at 2 it fired 35-50 times and they never did;
    measured 2026-10-25)."""
    return {
        **XY,
        **STREAM2,
        **without(OUTPUTS, ("conformal_p_window_rows",)),
        "emit_metrics": ["ic", "r2", "hit_rate", "mae", "pinball", "coverage", "width", "winkler"],
        "metric_quantiles": [0.2, 0.8],
        "conformal": [0.8, 0.9],
        "conformal_symmetric": False,
        "conformal_p_window_size": 40.0,
        "drift_action": "reset",
        "drift_threshold": 6.0,
        "drift_delta": 0.005,
        **kw,
    }


#: The checks of a constant, normal residual, which a fit whose variance
#: follows its mean refuses (a glm, a non-Gaussian kalman, a logistic or a
#: Poisson fit; review 584, P3-3), and the
#: mean's checks, which an expectile off the mean refuses, with their knobs.
NOT_GLM = (
    "emit_specification",
    "emit_white",
    "white_interaction_terms",
    "ljung_box_lags",
    "emit_tails",
    "tails_half_life",
    "emit_arch_lm",
    "arch_lm_lags",
    "specification_half_life",
)
NOT_OFF_MEAN = ("emit_calibration", "calibration_half_life", "emit_breaks", "breaks_half_life")
#: A tobit's residual about the censored mean is a point mass at the limit
#: beside a cut normal: it refuses both sets, and so has no reader of a
#: horizon.
NOT_TOBIT = (*NOT_GLM, *NOT_OFF_MEAN, "horizon_rows")


def without(kw: dict[str, Any], drop: tuple[str, ...]) -> dict[str, Any]:
    """``kw`` less the keys ``drop`` names."""
    return {k: v for k, v in kw.items() if k not in drop}


def no_features(kw: dict[str, Any]) -> dict[str, Any]:
    """``holt`` reads the target alone, so it has no features to watch."""
    drop = (
        "features",
        "emit_feature_health",
        "feature_health_half_life",
        "emit_white",
        "white_interaction_terms",
        "feature_ks_window_rows",
        "feature_ks_recent_rows",
    )
    return {k: v for k, v in kw.items() if k not in drop}


class Case(NamedTuple):
    label: str
    builder: str
    kw: dict[str, Any]
    #: Specs the case reads (a ``seqtest``'s two sides): (name, builder, kw).
    reads: list[tuple[str, str, dict[str, Any]]] = []


FWD = (
    rp.ops.ewm_mean("y", half_life=dt.timedelta(seconds=10), window_size="8s", reverse=True)
    - pl.col("y")
).alias("fwd")
SIDE: dict[str, Any] = dict(
    targets=["y"], features=F3, clock="t", gap_cap=6.0, half_life=25.0, max_rows_between_coefs=7
)

CASES: list[Case] = [
    Case(
        "ewridge",
        "ewridge",
        full(
            **LS,
            **GRID,
            ridge=[1e-3, 0.1],
            feature_sets={"a": ["x0"], "b": ["x1", "x2"]},
            standardize=True,
            solve_every=3.0,
            gram_block_rows=8,
            gram_threads=2,
            target_gaps="pairwise",
        ),
    ),
    Case(
        "ewridge_long",
        "ewridge",
        full2(
            # Robust errors are refused beside constraints (the sandwich is
            # the unconstrained fit's): those keys ride the plain cases.
            **{k: v for k, v in LS.items() if "robust_se" not in k},
            ridge=0.01,
            ridge_scale="sum",
            coef_prior=[[0.0, 1.0, -0.5], [0.0, 0.0, 0.0]],
            long_half_life=50.0,
            session_shrink=0.5,
            session_gap=30.0,
            max_rows_between_solves=4,
            constraints=([[1.0, 1.0, 1.0]], [1.0]),
            max_state_bytes=512 * 1024,
        ),
    ),
    Case("ewridge_window", "ewridge", full(**CLOSE, **LS, **WINDOW, ridge_factor=1e-5)),
    Case(
        "ewridge_bounded",
        "ewridge",
        full(
            **CLOSE,
            ridge=0.05,
            standardize=True,
            coef_min=0.0,
            coef_max=[0.8, 0.8, 0.8],
            coef_sum=1.0,
            solve_every=3.0,
        ),
    ),
    Case(
        "ewridge_parent_prior",
        "ewridge",
        full(
            **CLOSE,
            **LS,
            ridge=0.05,
            standardize=True,
            prior_from="ew_parent",
            prior_weight=5.0,
            prior_include_intercept=False,
            solve_every=3.0,
        ),
        [
            (
                "ew_parent",
                "ewridge",
                {
                    **XY,
                    **without(STREAM, ("group",)),
                    "ridge": 0.05,
                    "standardize": True,
                },
            ),
        ],
    ),
    Case(
        "ewridge_temporal",
        "ewridge",
        dict(
            targets=["y", FWD],
            features=F3,
            clock="ts",
            half_life=dt.timedelta(seconds=25),
            gap_cap="6s",
            embargo=dt.timedelta(seconds=10),
            restart_after_step_back="1m",
            session="s",
            session_gap="30s",
            coef_every="5s",
            group="g",
            min_weight=3.0,
            emit_clocks=True,
            emit_metrics=True,
            emit_calibration=True,
            calibration_half_life="40s",
            solve_every="3s",
        ),
    ),
    Case(
        "ewridge_evidence",
        "ewridge",
        full(
            evidence=True,
            evidence_prior=[1e-6, 1e-6, 1e-6, 1e-6],
            solve_every=3.0,
        ),
    ),
    Case(
        "quantile",
        "quantile",
        full(
            **CLOSE,
            quantile=0.8,
            ridge=0.01,
            standardize=True,
            solve_every=3.0,
            quantile_eps=1e-4,
            # Its sandwich over its errors' density, and each session a
            # cluster (review 584, M10-3).
            emit_robust_se=True,
            robust_se_half_life=40.0,
            robust_se_lags=2,
            robust_se_types=["hc0", "cluster"],
        ),
    ),
    Case("quantile2", "quantile", full2(quantile=0.3, max_rows_between_solves=4)),
    # The refit of each target's first rows at a count of its own, inside a
    # budget, and a budget below one group's buffer, every refit given up.
    Case(
        "quantile3",
        "quantile",
        full(quantile=0.6, quantile_refit_rows=40, refit_budget=8, ridge_factor=1e-5),
    ),
    Case(
        "quantile_span",
        "quantile",
        full(quantile=0.6, quantile_refit_span=40.0, max_state_bytes=200_000),
    ),
    Case("quantile4", "quantile", full2(quantile=0.5, quantile_refit_rows=50, refit_budget=0.001)),
    Case(
        "rls",
        "rls",
        full(
            **CLOSE,
            **LS,
            delta=0.5,
            coef_prior=[[0.0, 1.0, -0.5, 0.0], [0.0, 0.0, 0.0, 0.0]],
            robust_se_types=["hc0", "hc2"],
            max_state_bytes=512 * 1024,
        ),
    ),
    Case(
        "rls2",
        "rls",
        full2(
            **{k: v for k, v in LS.items() if "robust_se" not in k},
            constraints=([[1.0, 1.0, 1.0]], [1.0]),
            max_state_bytes=512 * 1024,
        ),
    ),
    Case(
        "kalman",
        "kalman",
        full(
            **CLOSE,
            **{k: v for k, v in LS.items() if "robust_se" not in k},
            coef_half_life=50.0,
            obs_var=0.2,
            p0=4.0,
            share_p=True,
            revert_half_life=[INF, 200.0, 200.0, 200.0],
            standardize=False,
            forecast_spans=[0.0, 3.0],
            smooth_lag=3,
            emit_smoothed_se=True,
            max_state_bytes=500_000,
            coef_prior=[[0.0, 1.0, -0.5, 0.0], [0.0, 0.0, 0.0, 0.0]],
            emit_loglik=True,
            emit_mahal=True,
        ),
    ),
    Case("kalman2", "kalman", full2(q=[0.0, 1e-4, 1e-4], covariance_form="square_root")),
    Case(
        "kalman_ukf",
        "kalman",
        {
            **without(
                full(
                    family="tweedie",
                    link="log",
                    var_power=1.5,
                    dispersion=0.5,
                    filter="ukf",
                    ukf_rule="merwe",
                    ukf_alpha=0.8,
                    ukf_beta=2.0,
                    ukf_kappa=0.0,
                    ukf_noise="expected",
                    q=[1e-4, 1e-4, 1e-4, 1e-4],
                    p0=1.0,
                ),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    Case(
        "kalman_ekf",
        "kalman",
        {
            **without(
                full(
                    family="binomial",
                    link="logit",
                    filter="ekf",
                    q=[1e-4, 1e-4, 1e-4, 1e-4],
                    p0=1.0,
                    smooth_lag=2,
                    coef_prior=[[0.1, -0.2, 0.3, 0.0]],
                ),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    Case(
        "kalman_smooth_embargo",
        "kalman",
        full2(
            coef_half_life=50.0,
            smooth_lag=3,
            emit_smoothed_se=True,
            max_state_bytes=500_000,
        ),
    ),
    # The smoother on the clock: a span longer than the embargo.
    Case(
        "kalman_smooth_span",
        "kalman",
        full2(
            coef_half_life=50.0,
            smooth_span=6.0,
            emit_smoothed_se=True,
            max_state_bytes=500_000,
        ),
    ),
    Case(
        "lasso",
        "lasso",
        full(
            **GRID,
            penalties=[0.2, 0.05, 0.0],
            l1_ratio=0.7,
            select_half_life=50.0,
            solve_every=3.0,
            max_iter=200,
            tol=1e-6,
            target_gaps="pairwise",
        ),
    ),
    Case(
        "lasso2",
        "lasso",
        full2(
            penalties=[0.1],
            max_rows_between_solves=4,
            max_error_inflation=3.0,
            max_state_bytes=512 * 1024,
        ),
    ),
    Case("lasso_window", "lasso", full(**CLOSE, penalties=[0.1, 0.0], **WINDOW)),
    Case(
        "lasso_positive",
        "lasso",
        full(penalties=[0.2, 0.05], positive=True, solve_every=3.0),
    ),
    Case(
        "holt",
        "holt",
        {
            **no_features(full(**CLOSE)),
            "targets": ["y"],
            "trend_half_life": 80.0,
            "forecast_spans": [1.0, 10.0],
        },
    ),
    Case("holt2", "holt", {**no_features(full2()), "targets": ["y"], "trend": False}),
    # The fixed forms: an additive season, a damped trend, the known start.
    Case(
        "holt3",
        "holt",
        {
            **no_features(full2()),
            "targets": ["y"],
            "seasonal": "add",
            "seasonal_periods": 4,
            "period": 8.0,
            "seasonal_half_life": 40.0,
            "damping_half_life": 30.0,
            "start": "known",
            "initial_level": 0.0,
            "initial_trend": 0.0,
            "initial_seasonal": [0.0, 0.1, -0.1, 0.0],
            "max_state_bytes": 100_000,
        },
    ),
    Case(
        "holt_known_horizons",
        "holt",
        {
            **no_features(full2()),
            "targets": ["y"],
            "start": "known",
            "initial_level": 0.0,
            "initial_trend": 0.0,
            "forecast_spans": [2.0, 5.0],
        },
    ),
    Case(
        "sgd",
        "sgd",
        full(
            loss="squared",
            learning_rate=0.01,
            schedule="inv_scaling",
            power=0.3,
            l2=1e-3,
            clip_gradient=5.0,
            standardize=False,
            coef_min=-3.0,
            coef_max=3.0,
            coef_sum=2.0,
        ),
    ),
    Case(
        "sgd_quantile",
        "sgd",
        full2(loss="quantile", quantile=0.7, learning_rate=0.05, schedule="adagrad"),
    ),
    Case(
        "sgd_quantile_start",
        "sgd",
        full(loss="quantile", quantile=0.7, start_outlier_threshold=3.0, learning_rate=0.05),
    ),
    Case(
        "sgd_eps",
        "sgd",
        full(
            **CLOSE,
            loss="epsilon_insensitive",
            eps=0.1,
            eps_outlier_threshold=10.0,
            start_outlier_threshold=INF,
            learning_rate=0.01,
        ),
    ),
    Case(
        "sgd_logistic",
        "sgd",
        {
            **without(
                full(
                    loss="logistic",
                    learning_rate=0.05,
                    strict_binary=True,
                    emit_spiegelhalter=True,
                ),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    Case("sgd_span", "sgd", full(loss="huber", huber_refit_span=40.0, max_state_bytes=200_000)),
    Case(
        "sgd_poisson",
        "sgd",
        {**without(full(loss="poisson", learning_rate=0.01), NOT_GLM), "targets": ["hit"]},
    ),
    Case(
        "sgd_variants",
        "sgd",
        full(
            loss="squared",
            schedule="optimal",
            l1=0.005,
            l2=0.05,
            average=True,
            invariant=True,
        ),
    ),
    Case(
        "fm_logistic",
        "fm",
        {
            **without(
                full(
                    **CLOSE,
                    loss="logistic",
                    n_factors=3,
                    learning_rate=0.8,
                    schedule="inv_scaling",
                    power=0.9,
                    latent_rate=6.0,
                    l2=1e-3,
                    l2_latent=1e-3,
                    init_scale=0.02,
                    seed=3,
                    emit_spiegelhalter=True,
                ),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    Case(
        "fm_ffm",
        "fm",
        full2(
            schedule="constant",
            learning_rate=0.05,
            fields=["a", "a", "b"],
            max_state_bytes=100_000,
        ),
    ),
    Case(
        "pa",
        "pa",
        full(
            **CLOSE,
            mode="pa2",
            c=0.5,
            eps=0.1,
            coef_min=-3.0,
            coef_max=3.0,
            coef_sum=2.0,
            standardize=False,
        ),
    ),
    Case("pa2", "pa", full2(mode="pa", max_state_bytes=512 * 1024)),
    Case(
        "pa_average",
        "pa",
        full(mode="pa1", c=0.5, eps=0.1, eps_outlier_threshold=INF, average=True),
    ),
    Case(
        "tobit",
        "tobit",
        without(
            full(
                **CLOSE,
                left=0.0,
                right=2.5,
                max_state_bytes=100_000,
                max_error_inflation=3.0,
                emit_error_inflation=True,
            ),
            NOT_TOBIT,
        ),
    ),
    # Each row's limits and a known part of its mean from columns.
    Case(
        "tobit_columns",
        "tobit",
        without(
            full2(left_column="e", right_column="h", offset="x2", features=["x0", "x1"]),
            NOT_TOBIT,
        ),
    ),
    Case(
        "glm",
        "glm",
        {
            **without(
                full(
                    **CLOSE,
                    family="binomial",
                    link="logit",
                    ridge=2.0,
                    refit_rows=30,
                    emit_spiegelhalter=True,
                    emit_error_inflation=True,
                    max_error_inflation=3.0,
                ),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    Case(
        "glm_tweedie",
        "glm",
        {
            **without(
                full(
                    family="tweedie", link="power", var_power=1.6, refit_rows=40, refit_budget=64.0
                ),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    Case(
        "glm2",
        "glm",
        {
            **without(
                full2(
                    refit_rows=0,
                    max_step=0.5,
                    standardize=False,
                    solve_every=6.0,
                    max_rows_between_solves=4,
                ),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    # The first rows' refit over a span of the clock (task 538).
    Case(
        "glm_span",
        "glm",
        {
            **without(full2(refit_span=40.0, max_state_bytes=200_000), NOT_GLM),
            "targets": ["hit"],
        },
    ),
    # The gate's settings on a Gamma amount: its limit, its dispersion's
    # confidence and the standard error it reads.
    Case(
        "glm_gate",
        "glm",
        {
            **without(
                full(family="gamma", max_se=1.5, dispersion_confidence=0.9, emit_se_eta=True),
                NOT_GLM,
            ),
            "targets": ["h"],
        },
    ),
    # The logit gate judged by the probability's expected error.
    Case(
        "glm_se_gate",
        "glm",
        {
            **without(
                full(family="binomial", max_se=0.7, se_gate="probability", emit_se_eta=True),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    # An offset and an exposure, each a column read as a feature is (the
    # first feature's nulls skip their rows either way).
    Case(
        "glm_offset",
        "glm",
        {
            **without(full(family="gamma", offset="e", exposure="t"), NOT_GLM),
            "targets": ["h"],
        },
    ),
    # The new links and families (task 805): the binomial's complementary
    # log-log, the negative binomial at a given alpha, the inverse Gaussian.
    Case(
        "glm_cloglog",
        "glm",
        {**without(full(family="binomial", link="cloglog"), NOT_GLM), "targets": ["hit"]},
    ),
    Case(
        "glm_negative_binomial",
        "glm",
        {**without(full(family="negative_binomial", alpha=0.4), NOT_GLM), "targets": ["hit"]},
    ),
    Case(
        "glm_inverse_gaussian",
        "glm",
        {**without(full(family="inverse_gaussian"), NOT_GLM), "targets": ["h"]},
    ),
    Case(
        "glm_identity",
        "glm",
        {**without(full(family="poisson", link="identity"), NOT_GLM), "targets": ["h"]},
    ),
    Case(
        "glm_sqrt",
        "glm",
        {**without(full(family="poisson", link="sqrt"), NOT_GLM), "targets": ["h"]},
    ),
    Case(
        "expectile_span",
        "expectile",
        without(
            full2(expectile=0.7, refit_span=40.0, solve_every=6.0, max_rows_between_solves=4),
            NOT_OFF_MEAN,
        ),
    ),
    Case(
        "expectile",
        "expectile",
        without(
            full(**CLOSE, expectile=0.8, refit_rows=30, refit_budget=64.0, standardize=False),
            NOT_OFF_MEAN,
        ),
    ),
    # A window of clock units and one of rows, refit exactly on every row: a
    # window takes no decay.
    Case(
        "expectile_window",
        "expectile",
        {
            **XY,
            "expectile": 0.3,
            "clock": "t",
            "gap_cap": 6.0,
            "half_life": float("inf"),
            "window_size": 40.0,
            "closed": "both",
            "max_rows_between_coefs": 7,
            "max_state_bytes": 200_000,
        },
    ),
    Case(
        "expectile_rows",
        "expectile",
        {
            **XY,
            "expectile": 0.6,
            "half_life": float("inf"),
            "window_rows": 30,
            "weight": "w",
            "max_rows_between_coefs": 7,
        },
    ),
    Case("expectile2", "expectile", without(full2(expectile=0.2, ridge=0.0), NOT_OFF_MEAN)),
    Case(
        "ftrl",
        "ftrl",
        {
            **without(
                full(
                    **CLOSE,
                    alpha=0.2,
                    beta=2.0,
                    l1=0.01,
                    l2=0.1,
                    strict_binary=True,
                    max_step=0.5,
                    emit_spiegelhalter=True,
                ),
                NOT_GLM,
            ),
            "targets": ["hit"],
        },
    ),
    Case("ftrl2", "ftrl", full2(loss="squared", standardize=True, max_state_bytes=512 * 1024)),
    Case(
        "seqtest",
        "seqtest",
        dict(
            targets=["y"],
            clock="t",
            gap_cap=6.0,
            **CLOSE,
            emit_clocks=True,
            emit_target_weight=True,
            a="ra",
            b="rb",
            a_suffix="__r0.001",
        ),
        [
            ("ra", "ewridge", dict(SIDE, **CLOSE, ridge=[0.001, 0.1])),
            ("rb", "kalman", dict(SIDE, **CLOSE, coef_half_life=50.0)),
        ],
    ),
    Case(
        "seqtest2",
        "seqtest",
        dict(
            targets=["y"],
            clock="t",
            gap_cap=6.0,
            session="s",
            session_gap="reset",
            embargo=2.0,
            fit_intercept=False,
            min_weight=2.0,
            restart_after_step_back=10.0,
            on_step_back="skip",
            a="ra",
            b="rb",
            a_suffix="",
            b_suffix="__r0.1",
        ),
        [
            ("ra", "kalman", dict(SIDE, coef_half_life=50.0)),
            ("rb", "ewridge", dict(SIDE, ridge=[0.001, 0.1])),
        ],
    ),
    Case(
        "marginal",
        "marginal",
        {
            **XY,
            **NOCOEF,
            "lags": [1, 3],
            "cross_lags": [3],
            "serial_rule": "bartlett",
            "bins": 4,
            "bin_rule": "quantile",
            "bin_warm_rows": 50,
            "bin_budget": 64,
            "bin_stat": "huber",
            "bin_huber_delta": 2.0,
            "bin_refit_rows": 80,
            "refit_budget": 16,
            "shards": 2,
            "feature_moments": "shared",
        },
    ),
    Case(
        "marginal2",
        "marginal",
        {
            **XY,
            **NOCOEF2,
            "bin_edges": [[-0.5, 0.5]] * 3,
            "shards": "auto",
            "max_state_bytes": 512 * 1024,
        },
    ),
    # The bins' refit beside given edges, holding its rows to the count.
    Case(
        "marginal_refit",
        "marginal",
        {
            **XY,
            **NOCOEF2,
            "bin_edges": [[-0.5, 0.5]] * 3,
            "bin_stat": "huber",
            "bin_refit_rows": 60,
        },
    ),
    # The bins' warm-up and refit over spans of the clock (task 538).
    Case(
        "marginal_spans",
        "marginal",
        {
            **XY,
            **NOCOEF2,
            "bins": 4,
            "bin_stat": "huber",
            "bin_warm_span": 20.0,
            "bin_refit_span": 50.0,
            "max_state_bytes": 200_000,
        },
    ),
    Case(
        "marginal_window",
        "marginal",
        {
            **XY,
            **NOCOEF,
            **CLOSE,
            **WINDOW,
            "lags": [1],
            "window_lags": True,
            "serial_rule": "geometric",
        },
    ),
    Case(
        "ew_cov",
        "ew_cov",
        {
            **NOCOEF,
            "features": F3,
            "stats": ["mean", "var", "std", "cov", "corr", "partial_corr", "mahal", "shrinkage"],
            "bias": True,
            "precision_prior": 1e-6,
            "mahal_quantiles": [0.5, 0.99],
            "pca": 2,
            "pca_every": 5.0,
            "gram_threads": 2,
            "shrinkage": "ledoit_wolf",
        },
    ),
    Case(
        "ew_cov2",
        "ew_cov",
        {
            **NOCOEF2,
            "features": ["x1", "x2"],
            "stats": ["corr", "lag_corr"],
            "lags": [1, 3],
            "pca": 1,
            "max_rows_between_pcas": 6,
            "shrinkage": 0.2,
            "shrinkage_target": [[1.0, 0.1], [0.1, 2.0]],
        },
    ),
    Case(
        "ew_cov_window",
        "ew_cov",
        {
            **NOCOEF,
            **CLOSE,
            **WINDOW,
            "features": F3,
            "stats": ["mean", "cov", "mahal"],
            "precision_prior": 1e-6,
        },
    ),
    Case(
        "ew_class",
        "ew_class",
        {
            **STREAM,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "covariance_type": "tied",
            "emit_target_weight": True,
            "precision_prior": 0.5,
            "shrinkage": "oas",
        },
    ),
    Case(
        "ew_class2",
        "ew_class",
        {
            **STREAM2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "covariance_type": "diag",
            "precision_prior": 0.5,
        },
    ),
    Case(
        "ew_class_window",
        "ew_class",
        {
            **STREAM,
            **CLOSE,
            **WINDOW,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "precision_prior": 1.0,
            "shrinkage": 0.3,
            "shrinkage_target": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
    ),
    Case(
        "ew_class_reg",
        "ew_class",
        {
            **STREAM,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "priors": [0.4, 0.6],
            "reg_param": 0.1,
        },
    ),
    Case(
        "ew_class_vs",
        "ew_class",
        {
            **STREAM2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "covariance_type": "diag",
            "priors": [0.4, 0.6],
            "var_smoothing": 1e-2,
        },
    ),
    # The discrete naive Bayes likelihoods: indicators of real features,
    # counts that are never below 0, and codes.
    Case(
        "ew_class_bernoulli",
        "ew_class",
        {
            **STREAM2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "likelihood": "bernoulli",
            "alpha": 0.5,
            "binarize": 0.2,
        },
    ),
    Case(
        "ew_class_complement",
        "ew_class",
        {
            **STREAM2,
            "features": ["h", "hit"],
            "label": "lab",
            "classes": ["down", "up"],
            "likelihood": "complement",
            "norm": True,
        },
    ),
    Case(
        "ew_class_categorical",
        "ew_class",
        {
            **STREAM2,
            "features": ["block", "hit"],
            "label": "lab",
            "classes": ["down", "up"],
            "likelihood": "categorical",
            "n_categories": [3, 2],
        },
    ),
    Case(
        "deco",
        "deco",
        {**STREAM, **CLOSE, "features": F3, "dynamics": "linear", "alpha": 0.05, "beta": 0.9},
    ),
    Case(
        "deco2",
        "deco",
        {**STREAM2, "features": [*F3, "z"], "blocks": {"p": ["x0", "x1"], "q": ["x2", "z"]}},
    ),
    # The bounded level (PLAN 584 M14-6).
    Case("deco_bounded", "deco", {**STREAM2, "features": F3, "level": "bounded"}),
    Case(
        "rcov",
        "rcov",
        {
            "features": F3,
            **CLOSE,
            "kind": "kernel",
            "kernel": "parzen",
            "jitter": 3,
            "psd": False,
            "block_rows": 40,
            "max_bandwidth": 20,
            "noise_stride": 2,
            "iv_stride": 10,
            "iv_floor": 0.1,
            "weight": "w01",
            "min_weight": 2.0,
            "restart_after_step_back": 10.0,
            "on_step_back": "skip",
            "fit_intercept": False,
            "session": "s",
            "session_gap": 30.0,
            "emit_clocks": True,
            "clock": "t",
            "gap_cap": 6.0,
        },
    ),
    Case(
        "rcov_bandwidth",
        "rcov",
        {"features": F3, **CLOSE, "bandwidth": 5, "max_state_bytes": 512 * 1024},
    ),
    Case(
        "rcov_preavg",
        "rcov",
        {"features": F3, **CLOSE, "kind": "preavg", "theta": 0.8, "psd": False, "block_rows": 40},
    ),
    Case("rcov_preavg_rows", "rcov", {"features": F3, **CLOSE, "kind": "preavg", "preavg_rows": 5}),
    Case(
        "rcov_plain",
        "rcov",
        {"features": F3, "group": "g", "group_close": "session", "session": "s", "kind": "plain"},
    ),
    # The covariance at each row, alone and beside a block.
    Case(
        "rcov_spot",
        "rcov",
        {
            "features": F3,
            "clock": "t",
            "gap_cap": 6.0,
            "group": "g",
            "weight": "w01",
            "spot_bandwidth": 20.0,
            "spot_kind": "plain",
        },
    ),
    Case(
        "rcov_spot_block",
        "rcov",
        {"features": F3, **CLOSE, "block_rows": 40, "spot_bandwidth": 15.0},
    ),
    # `hit` and `y` as two nodes: a row's value above 0 is an event of that
    # mark.
    Case(
        "hawkes",
        "hawkes",
        {
            **STREAM,
            **CLOSE,
            "targets": ["hit", "y"],
            "kernel_decays": [0.5, 2.0],
            "emit_target_weight": True,
        },
    ),
    Case(
        "hawkes2",
        "hawkes",
        {
            **STREAM2,
            "targets": ["hit", "y"],
            "kernel_decays": [0.5, 2.0],
            "max_error_inflation": 3.0,
        },
    ),
    # The kernels by their half-lives, as a temporal clock gives them.
    Case(
        "hawkes_half_lives",
        "hawkes",
        {**STREAM2, "targets": ["hit", "y"], "kernel_half_lives": [0.5, 2.0]},
    ),
    Case(
        "hawkes_window",
        "hawkes",
        {
            "targets": ["hit"],
            "kernel_decays": [1.0],
            "clock": "t",
            "gap_cap": 6.0,
            "half_life": float("inf"),
            "window_events": 20,
            "max_rows_between_coefs": 7,
            "max_state_bytes": 1 << 20,
        },
    ),
    # A window of clock units, which the CLI reads from its TOML as a bank
    # does from a spec: a span of the clock, its edge, and the cap its
    # state is checked against as the rows go in.
    Case(
        "hawkes_clock_window",
        "hawkes",
        {
            "targets": ["hit"],
            "kernel_decays": [1.0],
            "clock": "t",
            "gap_cap": 6.0,
            "half_life": float("inf"),
            "window_size": 12.0,
            "closed": "both",
            "max_rows_between_coefs": 7,
            "max_state_bytes": 1 << 20,
        },
    ),
    # Each target a return series: decayed, with Lee and Mykland's own window
    # and confidence, its groups run to a close; the other stream keys; a
    # window of rows; and a window of clock units, its edge and its cap.
    Case(
        "realized",
        "realized",
        {
            **NOCOEF,
            **CLOSE,
            "targets": ["y", "x0"],
            "lm_window_rows": 30,
            "lm_alpha": 0.05,
            "emit_target_weight": True,
        },
    ),
    Case("realized2", "realized", {**NOCOEF2, "targets": ["y", "x0"]}),
    Case(
        "realized_window",
        "realized",
        {
            "targets": ["y"],
            "clock": "t",
            "gap_cap": 6.0,
            "half_life": float("inf"),
            "window_rows": 40,
            "max_state_bytes": 1 << 20,
        },
    ),
    Case(
        "realized_clock_window",
        "realized",
        {
            "targets": ["y", "x0"],
            "clock": "t",
            "gap_cap": 6.0,
            "half_life": float("inf"),
            "window_size": 12.0,
            "closed": "both",
            "max_state_bytes": 1 << 20,
        },
    ),
    # Each target a return series, a term of each kind: decayed, its groups
    # run to a close; the other stream keys; a window of rows; and a window
    # of clock units, its edge and its cap.
    Case(
        "power_variation",
        "power_variation",
        {
            **NOCOEF,
            **CLOSE,
            "targets": ["y", "x0"],
            "emit_target_weight": True,
            "terms": {
                "rv": {"powers": [2]},
                "bv": {"powers": [1, 1], "normalize": True},
                "lrv": {"kernel": "tukey_hanning", "bandwidth": 4, "center": True},
                "rk": {"kernel": "rectangular", "bandwidth": 2, "flat_top": True, "scale": 2},
            },
        },
    ),
    Case(
        "power_variation2",
        "power_variation",
        {**NOCOEF2, "targets": ["y", "x0"], "terms": {"rv": {"powers": [2]}}},
    ),
    Case(
        "power_variation_window",
        "power_variation",
        {
            "targets": ["y"],
            "terms": {
                "rv": {"powers": [2]},
                "bv": {"powers": [1, 1], "normalize": True},
                "lrv": {"kernel": "tukey_hanning", "bandwidth": 4, "center": True},
                "rk": {"kernel": "rectangular", "bandwidth": 2, "flat_top": True, "scale": 2},
            },
            "clock": "t",
            "gap_cap": 6.0,
            "half_life": float("inf"),
            "window_rows": 40,
            "max_state_bytes": 1 << 20,
        },
    ),
    Case(
        "power_variation_clock_window",
        "power_variation",
        {
            "targets": ["y", "x0"],
            "terms": {
                "rv": {"powers": [2]},
                "bv": {"powers": [1, 1], "normalize": True},
                "lrv": {"kernel": "tukey_hanning", "bandwidth": 4, "center": True},
                "rk": {"kernel": "rectangular", "bandwidth": 2, "flat_top": True, "scale": 2},
            },
            "clock": "t",
            "gap_cap": 6.0,
            "half_life": float("inf"),
            "window_size": 12.0,
            "closed": "both",
            "max_state_bytes": 1 << 20,
        },
    ),
    # Two series, each on its own lags, with the features beside them and
    # every diagnostic, its groups run to a close; and a pure AR on the other
    # stream keys, drift resetting the fit.
    Case(
        "ar",
        "ar",
        full(
            **CLOSE,
            lags=[1, 3],
            ridge=0.01,
            max_state_bytes=1 << 20,
            emit_se_coef=True,
            max_error_inflation=3.0,
        ),
    ),
    # Under a hard window, its cadence, its edge and its budget.
    Case(
        "ar_window",
        "ar",
        full(
            lags=2,
            window_size=40.0,
            closed="both",
            snapshot_every=2.0,
            max_rows_between_snapshots=3,
            window_budget={"thin": 64.0},
        ),
    ),
    # Without the embargo, which `ar` refuses.
    Case(
        "ar_pure",
        "ar",
        {
            **{k: v for k, v in no_features(full2()).items() if k != "embargo"},
            "targets": ["y"],
            "lags": 2,
            "select": "bic",
        },
    ),
    # Lags in slots of the clock (PLAN 584 M12-18).
    Case(
        "ar_spacing",
        "ar",
        {
            **{k: v for k, v in STREAM2.items() if k != "embargo"},
            "targets": ["y"],
            "lags": [1, 2],
            "spacing": 1.0,
        },
    ),
    # Two series together, a lag of each in each equation, the features
    # beside them, a test of each on the other read per row and every
    # diagnostic its least squares takes, its groups run to a close.
    Case(
        "vector_ar",
        "vector_ar",
        full(
            **CLOSE,
            targets=["y", "x0"],
            features=["x1"],
            lags=2,
            causality=[{"caused": "y", "causing": "x0"}, {"caused": "x0"}],
            causality_kind="ssr_f",
            max_state_bytes=1 << 20,
            emit_se_coef=True,
            max_error_inflation=3.0,
            solve_every=3.0,
            max_rows_between_solves=5,
        ),
    ),
    # The order chosen, a ridge without tests, under a hard window with its
    # cadence, edge and budget.
    Case(
        "vector_ar_window",
        "vector_ar",
        full(
            targets=["y", "x0"],
            features=["x1"],
            lags=3,
            select="hqic",
            window_size=40.0,
            closed="both",
            snapshot_every=2.0,
            max_rows_between_snapshots=3,
            window_budget={"thin": 64.0},
        ),
    ),
    # A ridge, the other stream keys without the embargo it refuses.
    Case(
        "vector_ar_pure",
        "vector_ar",
        {
            **{k: v for k, v in full2().items() if k != "embargo"},
            "targets": ["y", "x0"],
            "features": ["x1"],
            "lags": 1,
            "ridge": 0.01,
        },
    ),
    # Three series on one factor of a VAR(2), estimated, with a smoother of
    # two rows and every diagnostic its predictions take, its groups run to
    # a close.
    Case(
        "dynamic_factor",
        "dynamic_factor",
        {
            **no_features(full(**CLOSE)),
            "targets": ["f0", "f1", "f2"],
            "n_factors": 1,
            "factor_order": 2,
            "smooth_lag": 2,
            "max_state_bytes": 1 << 20,
        },
    ),
    # At given parameters, no decay beside them; the other stream keys
    # without the embargo it refuses.
    Case(
        "dynamic_factor_given",
        "dynamic_factor",
        {
            **without(no_features(full2()), ("embargo", "half_life", "lam")),
            "targets": ["f0", "f1", "f2"],
            "n_factors": 1,
            "params": [0.5, 0.4, 0.3, 0.8, 0.9, 1.0, 0.5],
        },
    ),
    # Estimated under the second set's decay factor, without its embargo.
    Case(
        "dynamic_factor_lam",
        "dynamic_factor",
        {
            **without(no_features(full2()), ("embargo",)),
            "targets": ["f0", "f1", "f2"],
            "n_factors": 1,
        },
    ),
    # Each target's power at two periods, its groups run to a close; and the
    # other stream keys with the spectrum's scaling.
    Case(
        "spectral",
        "spectral",
        {
            # No coefficients, so no coefficient cadence.
            **{k: v for k, v in STREAM.items() if k != "max_rows_between_coefs"},
            **CLOSE,
            "targets": ["y", "x0"],
            "periods": [8.0, 3.0],
            "spacing": 1.0,
            "detrend": False,
            "emit_target_weight": True,
            "max_state_bytes": 1 << 20,
        },
    ),
    Case(
        "spectral_spectrum",
        "spectral",
        {
            **{k: v for k, v in STREAM2.items() if k != "coef_every"},
            "targets": ["y"],
            "periods": [6.0],
            "scaling": "spectrum",
        },
    ),
    # Lomb-Scargle under a hard window, its cadence, its edge and its budget.
    Case(
        "spectral_window",
        "spectral",
        {
            **{k: v for k, v in STREAM.items() if k != "max_rows_between_coefs"},
            "targets": ["y"],
            "periods": [8.0, 1.5],
            "method": "lomb_scargle",
            "window_size": 40.0,
            "closed": "both",
            "snapshot_every": 2.0,
            "max_rows_between_snapshots": 3,
            "window_budget": {"thin": 64.0},
        },
    ),
    # Each target a seasonal ARMA with the features as regressors, its
    # parameters estimated, every diagnostic on, its groups run to a close;
    # its estimate decayed, and gated on settling toward the half-life. A slot
    # is half a clock unit, so every step is whole slots; the bound is loose
    # so the starts open on this stream.
    Case(
        "sarima",
        "sarima",
        {
            **{k: v for k, v in STREAM.items() if k != "half_life"},
            **OUTPUTS,
            **CLOSE,
            **XY,
            "half_life": 200.0,
            "order": (1, 0, 1),
            "seasonal_order": (1, 0, 0, 4),
            # The bound loose: this checks the plumbing, not the accuracy, which the oracle tests
            # hold at the default max_se.
            "max_se": 1e3,
            "spacing": 0.5,
            "max_state_bytes": 1 << 20,
            "conformal_symmetric": False,
        },
    ),
    # The other stream keys but the embargo, which `sarima` refuses, with
    # differencing and both transforms off; a slot of two clock units, so
    # most steps are one slot and the differences are observed.
    Case(
        "sarima_differenced",
        "sarima",
        {
            **{k: v for k, v in STREAM2.items() if k != "embargo"},
            **XY,
            "order": (0, 1, 1),
            "seasonal_order": (0, 1, 1, 4),
            "enforce_stationarity": False,
            "enforce_invertibility": False,
            # The bound loose: this checks the plumbing, not the accuracy, which the oracle tests
            # hold at the default max_se.
            "max_se": 1e3,
            "spacing": 2.0,
            # Drift resetting the fit, as the regressions' second sets do.
            "emit_drift": True,
            "drift_action": "reset",
            "drift_threshold": 6.0,
            "drift_delta": 0.005,
            "max_state_bytes": 1 << 20,
        },
    ),
    # The exact filter at given parameters, one set a target in statsmodels'
    # order: the three features' coefficients, `phi`, `Theta_1`, `sigma2`.
    Case(
        "sarima_given",
        "sarima",
        {
            **{k: v for k, v in STREAM.items() if k not in ("half_life", "min_settled_frac")},
            **XY,
            "order": (1, 0, 0),
            "seasonal_order": (0, 0, 1, 4),
            "spacing": 0.5,
            "params": [[0.5, -0.25, 0.1, 0.4, -0.3, 1.0], [0.2, 0.1, 0.0, 0.6, 0.2, 2.0]],
        },
    ),
    # Each target a return series, its evidence decayed at a half-life long
    # enough for the fit to stay identified.
    Case(
        "garch",
        "garch",
        {
            **STREAM,
            "half_life": 500.0,
            "targets": ["y", "x0"],
            "vol": "gjr",
            "dist": "t",
            "warm_rows": 50,
            "forecast_rows": [3, 5],
            "max_forecast_work": 1000,
            "emit_target_weight": True,
            "max_state_bytes": 1 << 20,
        },
    ),
    # Three return series through GARCH margins, the asymmetric model
    # estimated after both starts.
    Case(
        "dcc",
        "dcc",
        {
            **STREAM,
            "targets": ["y", "x0", "x1"],
            "asymmetric": True,
            "emit_target_weight": True,
            "vol": "gjr",
            "dist": "t",
            "margin_warm_rows": 50,
            "warm_rows": 50,
            "max_state_bytes": 1 << 20,
        },
    ),
    # The other stream keys; FIGARCH margins of 50 lags, their start a span
    # of the clock.
    Case(
        "dcc_figarch",
        "dcc",
        {
            # Without the embargo, which `dcc` refuses (review 584, P4a-3).
            **{k: v for k, v in STREAM2.items() if k != "embargo"},
            "targets": ["y", "x0"],
            "vol": "figarch",
            "truncation": 50,
            "margin_warm_span": 40.0,
            "warm_rows": 50,
        },
    ),
    # Variance-targeted margins.
    Case(
        "dcc_targeted",
        "dcc",
        {
            "targets": ["y", "x0"],
            "variance_targeting": True,
            "margin_warm_rows": 50,
            "warm_rows": 50,
            "half_life": float("inf"),
            "clock": "t",
            "gap_cap": 6.0,
            "max_rows_between_coefs": 7,
        },
    ),
    # Given parameters on standardized residuals, the start a span of the
    # clock, its groups run to a close.
    Case(
        "dcc_given_span",
        "dcc",
        {
            **CLOSE,
            "targets": ["y", "x0"],
            "margins": "none",
            "asymmetric": True,
            "alpha": 0.03,
            "beta": 0.9,
            "gamma": 0.04,
            "warm_span": 60.0,
            "half_life": float("inf"),
            "clock": "t",
            "gap_cap": 6.0,
            # A cadence: without one the `coef` rows are each chunk's last,
            # which the case's chunk size (97 rows, by its place in the
            # list) moves off the blocks' ends.
            "max_rows_between_coefs": 50,
        },
    ),
    # Streaming components, each method and every key.
    Case(
        "pca",
        "pca",
        {**NOCOEF, "features": F3, "n_components": 2, "max_state_bytes": 1 << 16},
    ),
    Case(
        "pca_oja",
        "pca",
        {
            **NOCOEF2,
            "features": ["x1", "x2"],
            "n_components": 1,
            "method": "oja",
            "learning_rate": 3.0,
        },
    ),
    Case(
        "pca_ccipca",
        "pca",
        {
            **CLOSE,
            "features": F3,
            "method": "ccipca",
            "clock": "t",
            "gap_cap": 6.0,
            "half_life": 25.0,
        },
    ),
    # The other stream keys, and variance targeting.
    Case(
        "garch_targeted",
        "garch",
        {
            # Without the embargo, which `garch` refuses (review 584, P4a-3).
            **{k: v for k, v in STREAM2.items() if k != "embargo"},
            "lam": 0.999,
            "targets": ["y"],
            "variance_targeting": True,
            "warm_rows": 60,
        },
    ),
    # GARCH-X: features as inputs of EGARCH's variance equation, which
    # reads them at any sign.
    Case(
        "garch_x",
        "garch",
        {
            **{k: v for k, v in STREAM.items() if k not in ("half_life", "min_settled_frac")},
            "targets": ["y"],
            "features": ["x1", "x2"],
            "vol": "egarch",
            "warm_rows": 50,
            "forecast_rows": [2],
            "max_state_bytes": 1 << 20,
        },
    ),
    # FIGARCH, its start a span of the clock, checked as the rows go in, its
    # groups run to a close.
    Case(
        "garch_figarch_span",
        "garch",
        {
            **CLOSE,
            "targets": ["y"],
            "vol": "figarch",
            "truncation": 50,
            "warm_span": 40.0,
            "clock": "t",
            "gap_cap": 6.0,
            "max_rows_between_coefs": 7,
        },
    ),
    # A digest a target: decayed, no coefficients, every key it takes.
    Case(
        "tdigest",
        "tdigest",
        {
            **NOCOEF,
            "targets": ["y", "x0"],
            "quantiles": [0.05, 0.25, 0.95],
            "compression": 200.0,
            "emit_target_weight": True,
            "max_state_bytes": 1 << 20,
        },
    ),
    # The other stream keys.
    Case(
        "tdigest2",
        "tdigest",
        {**NOCOEF2, "targets": ["y"], "quantiles": [0.05, 0.95]},
    ),
    # Its groups run to a close.
    Case(
        "tdigest_close",
        "tdigest",
        {**CLOSE, "targets": ["y"], "quantiles": [0.25, 0.75]},
    ),
    # A monotone fit on one feature: no coefficients, so no cadence for
    # them; a row window, the bounds and the clip.
    Case(
        "isotonic",
        "isotonic",
        {
            **without(full(), ("max_rows_between_coefs",)),
            "features": ["x0"],
            "increasing": False,
            "y_min": -3.0,
            "y_max": 3.0,
            "out_of_bounds": "clip",
            "window_rows": 80,
            "max_state_bytes": 1 << 20,
        },
    ),
    # A clock window under the second stream's keys.
    Case(
        "isotonic2",
        "isotonic",
        {
            **without(full2(), ("coef_every",)),
            "features": ["x0"],
            "window_size": 30.0,
            "closed": "both",
        },
    ),
    # Its groups run to a close.
    Case(
        "isotonic_close",
        "isotonic",
        {**CLOSE, "targets": ["y"], "features": ["x0"]},
    ),
    # Neighbors over a row window by inverse Manhattan distance at given
    # scales; then the RBF over a clock window under the second stream's
    # keys; then a group run to a close. The classifier by inverse distance
    # over a clock window, then by Manhattan distance at given scales under
    # the second stream's keys.
    Case(
        "knn_regressor",
        "knn_regressor",
        {
            **without(full(), ("max_rows_between_coefs",)),
            "n_neighbors": 6,
            "weights": "distance",
            "metric": "manhattan",
            "scale": [1.0, 0.5, 2.0],
            "window_rows": 80,
            "max_state_bytes": 1 << 20,
        },
    ),
    Case(
        "knn_regressor2",
        "knn_regressor",
        {
            **without(full2(), ("coef_every",)),
            "n_neighbors": 8,
            "aggregation": "rbf",
            "kernel": "gaussian",
            "epsilon": 0.7,
            "degree": 1,
            "smoothing": 0.01,
            "window_size": 30.0,
            "closed": "both",
        },
    ),
    Case(
        "knn_regressor_close",
        "knn_regressor",
        {**CLOSE, "targets": ["y"], "features": F3, "window_rows": 40},
    ),
    Case(
        "knn_classifier",
        "knn_classifier",
        {
            **NOCOEF,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "n_neighbors": 7,
            "weights": "distance",
            "window_size": 40.0,
            "closed": "both",
            "max_state_bytes": 1 << 20,
        },
    ),
    Case(
        "knn_classifier2",
        "knn_classifier",
        {
            **NOCOEF2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "n_neighbors": 5,
            "metric": "manhattan",
            "scale": [1.0, 0.5, 2.0],
            "window_rows": 60,
            "emit_target_weight": True,
        },
    ),
    Case(
        "knn_classifier_close",
        "knn_classifier",
        {
            **CLOSE,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "window_rows": 30,
        },
    ),
    # Softmax regression: three classes with their ridge and the per-target
    # weight, a start's room of 240 rows, so every group's start ends inside
    # its rows whether or not they place its levels first, and a serving
    # gate wider than the default; no intercept on the second stream set,
    # with an offset a class; and a group close.
    Case(
        "multinomial",
        "multinomial",
        {
            **STREAM,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up", "flat"],
            "ridge": 2.0,
            "emit_target_weight": True,
            "max_state_bytes": 8 * 6 * 240,
            "max_se": 2.0,
        },
    ),
    Case(
        "multinomial2",
        "multinomial",
        {
            **STREAM2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "fit_intercept": False,
            "offset": ["e", "w01"],
            "se_gate": "probability",
        },
    ),
    Case(
        "multinomial_close",
        "multinomial",
        {
            **CLOSE,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "half_life": 200.0,
            "max_rows_between_coefs": 7,
        },
    ),
    # The cumulative link: a probit with its ridge and the per-target weight;
    # a complementary log-log with an offset and a looser max_se on the
    # second stream set; and a group close. A start's room of 240 rows, where
    # every group's start slides if its replay has not passed.
    Case(
        "ordinal",
        "ordinal",
        {
            **STREAM,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "link": "probit",
            "ridge": 2.0,
            "emit_target_weight": True,
            "max_state_bytes": 8 * 6 * 240,
        },
    ),
    Case(
        "ordinal2",
        "ordinal",
        {
            **STREAM2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "link": "cloglog",
            "offset": "e",
            "max_se": 2.0,
            "se_gate": "probability",
        },
    ),
    Case(
        "ordinal_close",
        "ordinal",
        {
            **CLOSE,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "half_life": 200.0,
            "max_rows_between_coefs": 7,
        },
    ),
    # Online kernel regression: ALD mode with polynomial kernel (covers kernel,
    # gamma, degree, coef0, ridge, max_atoms, ald_threshold, emit_n_atoms,
    # max_state_bytes).
    Case(
        "krls",
        "krls",
        {
            **without(full(), ("max_rows_between_coefs",)),
            "kernel": "poly",
            "gamma": 0.5,
            "degree": 2,
            "coef0": 1.5,
            "ridge": 0.5,
            "max_atoms": 30,
            "ald_threshold": 1e-2,
            "emit_n_atoms": True,
            "max_state_bytes": 1 << 20,
        },
    ),
    # Row sliding window (no decay).
    Case(
        "krls_rows",
        "krls",
        {
            **without(full2(), ("coef_every", "half_life", "lam")),
            "half_life": float("inf"),
            "kernel": "laplacian",
            "scale_precision": 0.25,
            "scale_drift_factor": 6.0,
            "window_rows": 30,
        },
    ),
    # Clock sliding window with closed="both" (no decay).
    Case(
        "krls_clock",
        "krls",
        {
            **without(full2(), ("coef_every", "half_life", "lam")),
            "half_life": float("inf"),
            "kernel": "linear",
            "window_size": 30.0,
            "closed": "both",
        },
    ),
    # Its groups run to a close, with per-step decay `lam`.
    Case(
        "krls_close",
        "krls",
        {**CLOSE, "targets": ["y"], "features": ["x0", "x1"], "lam": 0.97},
    ),
    # Online Hoeffding tree classifier: no decay, no coefficients, every model key.
    Case(
        "hoeffding_tree_classifier",
        "hoeffding_tree_classifier",
        {
            **NODECAY,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "grace_period": 20.0,
            "delta": 1e-2,
            "tau": 0.05,
            "split_criterion": "gini",
            "leaf_prediction": "naive_bayes",
            "nb_threshold": 5.0,
            "n_splits": 8,
            "min_branch_fraction": 0.02,
            "max_share_to_split": 0.95,
            "merit_preprune": False,
            "max_depth": 4,
            "max_state_bytes": 1 << 20,
            "emit_target_weight": True,
        },
    ),
    Case(
        "hoeffding_tree_classifier2",
        "hoeffding_tree_classifier",
        {
            **NODECAY2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "split_criterion": "hellinger",
            "split_test": "class_means",
            "leaf_prediction": "majority",
        },
    ),
    Case(
        "hoeffding_tree_classifier_two_part",
        "hoeffding_tree_classifier",
        {
            **NODECAY,
            "features": ["x0", "x1", "hit"],
            "label": "lab",
            "classes": ["down", "up"],
            "grace_period": 25.0,
            "leaf_prediction": "adaptive",
            "nb_prior": "two_part",
            "nb_prior_odds": 1.5,
        },
    ),
    # Drift adaptation by capped alternate subtrees, every key of it.
    Case(
        "hoeffding_tree_classifier_alternates",
        "hoeffding_tree_classifier",
        {
            **NODECAY,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "grace_period": 25.0,
            "alternate_share": 0.3,
            "alternate_delta": 0.01,
            "switch_significance": 0.1,
            "emit_n_replaced": True,
        },
    ),
    Case(
        "hoeffding_tree_classifier_close",
        "hoeffding_tree_classifier",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
        },
    ),
    # Online Hoeffding tree regressor: no decay, no coefficients, residual diagnostics,
    # and every model key.
    Case(
        "hoeffding_tree_regressor",
        "hoeffding_tree_regressor",
        {
            **without(full(), ("half_life", "min_settled_frac", "max_rows_between_coefs")),
            "grace_period": 20.0,
            "delta": 1e-2,
            "tau": 0.05,
            "radius": 0.5,
            "max_slots": 16,
            "min_child_weight": 4.0,
            "merit_preprune": False,
            "max_depth": 4,
            "max_state_bytes": 1 << 20,
        },
    ),
    Case(
        "hoeffding_tree_regressor2",
        "hoeffding_tree_regressor",
        {
            **without(full2(), ("lam", "min_settled_frac", "coef_every")),
            "grace_period": 25.0,
        },
    ),
    # Its leaf keys: a linear model in each leaf and each leaf's interval.
    Case(
        "hoeffding_tree_regressor_leaves",
        "hoeffding_tree_regressor",
        {
            **without(full2(), ("lam", "min_settled_frac", "coef_every")),
            "grace_period": 25.0,
            "leaf_prediction": "adaptive",
            "leaf_model": "ridge",
            "leaf_learning_rate": 0.02,
            "leaf_l2": 0.01,
            "leaf_ridge": 0.5,
            "leaf_standardize": False,
            "leaf_selector_decay": 0.9,
            "leaf_interval": [0.5, 0.9],
            "leaf_relative_accuracy": 0.02,
            "leaf_max_bins": 64,
        },
    ),
    Case(
        "hoeffding_tree_regressor_local_conformal",
        "hoeffding_tree_regressor",
        {
            **without(full2(), ("lam", "min_settled_frac", "coef_every")),
            "grace_period": 25.0,
            "leaf_prediction": "adaptive",
            "leaf_interval": [0.5, 0.9],
            "leaf_interval_kind": "conformal",
            "leaf_conformal_window_rows": 64,
        },
    ),
    Case(
        "hoeffding_tree_regressor_alternates",
        "hoeffding_tree_regressor",
        {
            **without(full2(), ("lam", "min_settled_frac", "coef_every")),
            "grace_period": 25.0,
            "leaf_prediction": "adaptive",
            "leaf_interval": 0.9,
            "alternate_share": 0.3,
            "alternate_delta": 0.01,
            "switch_significance": 0.1,
            "emit_n_replaced": True,
        },
    ),
    Case(
        "hoeffding_tree_regressor_close",
        "hoeffding_tree_regressor",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "targets": ["y"],
            "features": F3,
        },
    ),
    # Aggregated Mondrian forests: no decay, no coefficients, every model key.
    Case(
        "amf_classifier",
        "amf_classifier",
        {
            **NODECAY,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "n_estimators": 4,
            "step": 0.5,
            "use_aggregation": True,
            "dirichlet": 0.25,
            "split_pure": True,
            "max_nodes": 64,
            "seed": 3,
            "max_state_bytes": 1 << 20,
            "emit_target_weight": True,
        },
    ),
    Case(
        "amf_classifier2",
        "amf_classifier",
        {
            **NODECAY2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "n_estimators": 3,
        },
    ),
    Case(
        "amf_classifier_close",
        "amf_classifier",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "use_aggregation": False,
        },
    ),
    Case(
        "amf_regressor",
        "amf_regressor",
        {
            **without(full(), ("half_life", "min_settled_frac", "max_rows_between_coefs")),
            "n_estimators": 4,
            "step": 2.0,
            "step_scale": "target",
            "use_aggregation": True,
            "max_nodes": 64,
            "seed": 3,
            "max_state_bytes": 1 << 20,
        },
    ),
    Case(
        "amf_regressor2",
        "amf_regressor",
        {
            **without(full2(), ("lam", "min_settled_frac", "coef_every")),
            "n_estimators": 3,
            "step_scale": "absolute",
        },
    ),
    Case(
        "amf_regressor_close",
        "amf_regressor",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "targets": ["y"],
            "features": F3,
            "use_aggregation": False,
        },
    ),
    # Hoeffding adaptive trees: no decay, no coefficients, every model key.
    Case(
        "hat_classifier",
        "hat_classifier",
        {
            **NODECAY,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "grace_period": 20.0,
            "delta": 1e-2,
            "tau": 0.1,
            "split_criterion": "gini",
            "leaf_prediction": "naive_bayes",
            "nb_threshold": 5.0,
            "n_splits": 8,
            "min_branch_fraction": 0.05,
            "max_share_to_split": 0.95,
            "merit_preprune": False,
            "max_depth": 6,
            "bootstrap_sampling": False,
            "drift_window_threshold": 50,
            "adwin_delta": 0.01,
            "switch_significance": 0.1,
            "seed": 3,
            "max_state_bytes": 1 << 20,
            "emit_n_replaced": True,
            "emit_target_weight": True,
        },
    ),
    Case(
        "hat_classifier2",
        "hat_classifier",
        {
            **NODECAY2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
        },
    ),
    Case(
        "hat_classifier_close",
        "hat_classifier",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
        },
    ),
    Case(
        "hat_regressor",
        "hat_regressor",
        {
            **without(full(), ("half_life", "min_settled_frac", "max_rows_between_coefs")),
            "grace_period": 20.0,
            "delta": 1e-2,
            "tau": 0.1,
            "radius": 0.5,
            "max_slots": 16,
            "min_child_weight": 3.0,
            "merit_preprune": False,
            "max_depth": 6,
            "leaf_prediction": "model",
            "leaf_model": "ridge",
            "leaf_learning_rate": 0.02,
            "leaf_l2": 0.1,
            "leaf_ridge": 2.0,
            "leaf_standardize": False,
            "leaf_selector_decay": 0.9,
            "bootstrap_sampling": False,
            "drift_window_threshold": 50,
            "adwin_delta": 0.01,
            "switch_significance": 0.1,
            "seed": 3,
            "max_state_bytes": 1 << 20,
            "emit_n_replaced": True,
        },
    ),
    Case(
        "hat_regressor_close",
        "hat_regressor",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "targets": ["y"],
            "features": F3,
        },
    ),
    Case(
        "hat_regressor2",
        "hat_regressor",
        {
            **without(full2(), ("lam", "min_settled_frac", "coef_every")),
            "leaf_prediction": "mean",
        },
    ),
    # Stochastic gradient trees: no decay, no coefficients, every model key.
    Case(
        "sgt_classifier",
        "sgt_classifier",
        {
            **NODECAY,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "delta": 1e-2,
            "grace_period": 20.0,
            "init_pred": 0.1,
            "max_depth": 6,
            "lambda_value": 0.5,
            "gamma": 0.5,
            "radius": 0.5,
            "std_prop": 0.1,
            "max_bins": 16,
            "max_state_bytes": 1 << 20,
            "emit_target_weight": True,
        },
    ),
    Case(
        "sgt_classifier2",
        "sgt_classifier",
        {
            **NODECAY2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
        },
    ),
    Case(
        "sgt_classifier_close",
        "sgt_classifier",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
        },
    ),
    Case(
        "sgt_regressor",
        "sgt_regressor",
        {
            **without(full(), ("half_life", "min_settled_frac", "max_rows_between_coefs")),
            "delta": 1e-2,
            "grace_period": 20.0,
            "init_pred": 0.1,
            "max_depth": 6,
            "lambda_value": 0.5,
            "gamma": 0.5,
            "radius": 0.5,
            "std_prop": 0.1,
            "max_bins": 16,
            "max_state_bytes": 1 << 20,
        },
    ),
    Case(
        "sgt_regressor_close",
        "sgt_regressor",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "targets": ["y"],
            "features": F3,
        },
    ),
    Case(
        "sgt_regressor2",
        "sgt_regressor",
        without(full2(), ("lam", "min_settled_frac", "coef_every")),
    ),
    # Adaptive model rules: no decay, no coefficients, every model key.
    Case(
        "amrules",
        "amrules",
        {
            **without(full(), ("half_life", "min_settled_frac", "max_rows_between_coefs")),
            "n_min": 20.0,
            "delta": 1e-2,
            "tau": 0.1,
            "pred_type": "model",
            "pred_model": "ridge",
            "pred_learning_rate": 0.02,
            "pred_l2": 0.1,
            "pred_ridge": 2.0,
            "pred_standardize": False,
            "fading_factor": 0.9,
            "min_samples_split": 3.0,
            "radius": 0.5,
            "max_slots": 16,
            "adwin_delta": 0.01,
            "anomaly_threshold": -2.0,
            "m_min": 10.0,
            "ordered_rule_set": False,
            "max_rules": 8,
            "max_state_bytes": 1 << 20,
            "emit_n_dropped": True,
        },
    ),
    Case(
        "amrules2",
        "amrules",
        {
            **without(full2(), ("lam", "min_settled_frac", "coef_every")),
            "pred_type": "mean",
            "adwin_delta": 0.0,
            "anomaly_threshold": float("-inf"),
        },
    ),
    # Adaptive Random Forests: no decay, no coefficients, every model key.
    Case(
        "arf_classifier",
        "arf_classifier",
        {
            **NODECAY,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "n_models": 4,
            "max_features": 2,
            "lambda_value": 3.0,
            "weighted_vote": False,
            "adwin_delta": 0.01,
            "warning_delta": 0.05,
            "grace_period": 20.0,
            "delta": 1e-2,
            "tau": 0.1,
            "split_criterion": "hellinger",
            "leaf_prediction": "naive_bayes",
            "nb_threshold": 2.0,
            "n_splits": 8,
            "min_branch_fraction": 0.02,
            "max_share_to_split": 0.95,
            "merit_preprune": False,
            "max_depth": 6,
            "seed": 3,
            "max_state_bytes": 1 << 20,
            "emit_n_replaced": True,
            "emit_target_weight": True,
        },
    ),
    Case(
        "arf_classifier2",
        "arf_classifier",
        {
            **NODECAY2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "max_features": 0.5,
            "adwin_delta": 0.0,
            "warning_delta": 0.0,
        },
    ),
    Case(
        "arf_classifier_close",
        "arf_classifier",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
        },
    ),
    Case(
        "arf_regressor",
        "arf_regressor",
        {
            **without(full(), ("half_life", "min_settled_frac", "max_rows_between_coefs")),
            "n_models": 4,
            "max_features": "log2",
            "lambda_value": 3.0,
            "aggregation": "mean",
            "weighted_vote": True,
            "adwin_delta": 0.01,
            "warning_delta": 0.05,
            "grace_period": 20.0,
            "delta": 1e-2,
            "tau": 0.1,
            "radius": 0.5,
            "max_slots": 16,
            "min_child_weight": 3.0,
            "merit_preprune": False,
            "leaf_prediction": "model",
            "leaf_model": "ridge",
            "leaf_learning_rate": 0.02,
            "leaf_l2": 0.1,
            "leaf_ridge": 2.0,
            "leaf_standardize": False,
            "leaf_selector_decay": 0.9,
            "max_depth": 6,
            "seed": 3,
            "max_state_bytes": 1 << 20,
            "emit_n_replaced": True,
        },
    ),
    Case(
        "arf_regressor2",
        "arf_regressor",
        {
            **without(full2(), ("lam", "min_settled_frac", "coef_every")),
            "max_features": "all",
            "leaf_prediction": "mean",
            "adwin_delta": 0.0,
            "warning_delta": 0.0,
        },
    ),
    Case(
        "arf_regressor_close",
        "arf_regressor",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "targets": ["y"],
            "features": F3,
        },
    ),
    # The online bagging and boosting wrappers over a tree, which decays
    # nothing (no decay, no coefficients), and bagging over a decaying
    # `ewridge`: every model key.
    Case(
        "online_bagging_classifier",
        "online_bagging_classifier",
        {
            **NODECAY,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "base": {"type": "hoeffding_tree_classifier", "grace_period": 20.0},
            "method": "leveraging",
            "leveraging_rule": "me",
            "n_models": 4,
            "lambda_value": 3.0,
            "adwin_delta": 0.01,
            "seed": 3,
            "max_state_bytes": 1 << 20,
            "calibration": False,
            "emit_n_replaced": True,
            "emit_target_weight": True,
        },
    ),
    Case(
        "online_bagging_classifier2",
        "online_bagging_classifier",
        {
            **NODECAY2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "base": {"type": "hoeffding_tree_classifier"},
            "method": "adwin",
        },
    ),
    Case(
        "online_bagging_regressor",
        "online_bagging_regressor",
        {
            **without(full(), ("half_life", "min_settled_frac", "max_rows_between_coefs")),
            "base": {"type": "hoeffding_tree_regressor", "grace_period": 20.0},
            "method": "leveraging",
            "leveraging_rule": "half",
            "n_models": 4,
            "lambda_value": 3.0,
            "aggregation": "median",
            "adwin_delta": 0.01,
            "seed": 3,
            "max_state_bytes": 1 << 20,
            "emit_n_replaced": True,
        },
    ),
    Case(
        "online_bagging_regressor2",
        "online_bagging_regressor",
        {
            **without(full2(), ("coef_every",)),
            "base": {"type": "ewridge"},
            "n_models": 3,
        },
    ),
    Case(
        "online_boosting_classifier",
        "online_boosting_classifier",
        {
            **NODECAY,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "base": {"type": "hoeffding_tree_classifier", "grace_period": 20.0},
            "method": "bole",
            "n_models": 4,
            "error_bound": 0.4,
            "adwin_delta": 0.01,
            "seed": 3,
            "max_state_bytes": 1 << 20,
            "calibration": False,
            "emit_n_replaced": True,
            "emit_target_weight": True,
        },
    ),
    Case(
        "online_boosting_classifier2",
        "online_boosting_classifier",
        {
            **NODECAY2,
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "base": {"type": "hoeffding_tree_classifier"},
            "method": "adwin",
        },
    ),
    # Each wrapper under a group closed on a monotone column.
    Case(
        "online_bagging_classifier_close",
        "online_bagging_classifier",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "base": {"type": "hoeffding_tree_classifier"},
            "n_models": 3,
        },
    ),
    Case(
        "online_bagging_regressor_close",
        "online_bagging_regressor",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "targets": ["y"],
            "features": F3,
            "base": {"type": "hoeffding_tree_regressor"},
            "n_models": 3,
        },
    ),
    Case(
        "online_boosting_classifier_close",
        "online_boosting_classifier",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "features": F3,
            "label": "lab",
            "classes": ["down", "up"],
            "base": {"type": "hoeffding_tree_classifier"},
            "n_models": 3,
        },
    ),
    Case(
        "amrules_close",
        "amrules",
        {
            **{k: v for k, v in CLOSE.items() if k != "half_life"},
            "targets": ["y"],
            "features": F3,
        },
    ),
    # A sketch a target: no decay and no coefficients, every key it takes.
    Case(
        "ddsketch",
        "ddsketch",
        {
            **NODECAY,
            "targets": ["y", "x0"],
            "quantiles": [0.05, 0.25, 0.95],
            "relative_accuracy": 0.01,
            "window_rows": 60,
            "max_state_bytes": 1 << 20,
            "emit_target_weight": True,
        },
    ),
    # A clock window, the other stream keys.
    Case(
        "ddsketch2",
        "ddsketch",
        {
            **NODECAY2,
            "targets": ["y"],
            "quantiles": [0.1, 0.9],
            "window_size": 30.0,
            "closed": "both",
        },
    ),
    # Its groups run to a close.
    Case(
        "ddsketch_close",
        "ddsketch",
        {**CLOSE, "targets": ["y"], "quantiles": [0.25, 0.75]},
    ),
    # Nonlinear dependence: MI + Miller-Madow + all three rank measures under a
    # row window, covering measures, bins, target_bins, bin_rule, bin_warm_rows,
    # window_rows, rank_every_rows, and max_state_bytes.
    Case(
        "dependence",
        "dependence",
        {
            **NODECAY,
            "targets": ["y"],
            "features": ["x0", "x1"],
            "measures": ["mi", "mi_mm", "spearman", "kendall", "xi"],
            "bins": 6,
            "target_bins": 5,
            "bin_rule": "fixed",
            "bin_warm_rows": 12,
            "window_rows": 40,
            "rank_every_rows": 4,
            "max_state_bytes": 1 << 20,
            "emit_target_weight": True,
        },
    ),
    # Clock window + bin_warm_span + rank_every + closed="both" under the second
    # stream's keys.
    Case(
        "dependence2",
        "dependence",
        {
            **NODECAY2,
            "targets": ["y"],
            "features": ["x0"],
            "measures": ["mi", "spearman", "kendall", "xi"],
            "bin_warm_span": 15.0,
            "window_size": 30.0,
            "closed": "both",
            "rank_every": 5.0,
        },
    ),
    # Fixed edges (bin_edges + target_bin_edges) under decay, with groups running
    # to a close.
    Case(
        "dependence_close",
        "dependence",
        {
            **CLOSE,
            "targets": ["y"],
            "features": ["x0"],
            "measures": ["mi"],
            "bin_edges": [[-1.0, 0.0, 1.0]],
            "target_bin_edges": [[-1.0, 0.0, 1.0]],
        },
    ),
    # Moments on the clock: a lag as-of within a tolerance, a window of the
    # clock, each term's kind its own, the standard errors and a cap.
    Case(
        "ewm_moments",
        "ewm_moments",
        {
            **NOCOEF,
            "features": ["x0", "x1"],
            "terms": {
                "skew": {"x0": 3},
                "k4": {"x1": 4},
                "co": {"x0": 1, "x1": 2},
                "ac": {"x0": 1, "x0@2": 1},
            },
            "kind": {"skew": "standardized", "k4": "cumulant", "ac": "standardized"},
            "bias": False,
            "emit_se": True,
            "lag_tolerance": 1.0,
            "window_size": 40.0,
            "max_state_bytes": 1 << 20,
        },
    ),
    # The other stream keys, one kind for every term, and a window of rows.
    Case(
        "ewm_moments_rows",
        "ewm_moments",
        {
            **NOCOEF2,
            "terms": {"m3": {"x0": 3}, "xy": {"x1": 1, "x2@1.5": 1}},
            "kind": "raw",
            "window_rows": 50,
        },
    ),
    # Its groups run to a close, with no clock: a lag of rows.
    Case(
        "ewm_moments_close",
        "ewm_moments",
        {**CLOSE, "terms": {"ac": {"x0": 1, "x0@1": 1}}, "half_life": 50.0},
    ),
    Case(
        "audit",
        "audit",
        {
            "columns": ["x0", "x1", "y", "hit"],
            "pairs": True,
            "distinct_cap": 16,
            "group": "g",
            "clock": "t",
            "gap_cap": 6.0,
            "restart_after_step_back": 10.0,
            "on_step_back": "skip",
            "session": "s",
            "session_gap": 30.0,
            "emit_clocks": True,
        },
    ),
    Case("audit2", "audit", {"columns": ["x0", "y"], "group": "block", "fit_intercept": False}),
    Case(
        "audit_hll_rows",
        "audit",
        {
            "columns": ["x0", "x1", "y"],
            "distinct_precision": 10,
            "distinct_window_rows": 25,
            "max_state_bytes": 512 * 1024,
            "group": "g",
        },
    ),
    Case(
        "audit_hll_clock",
        "audit",
        {
            "columns": ["x0", "x1"],
            "distinct_precision": 10,
            "distinct_window_size": 15.0,
            "closed": "both",
            "clock": "t",
            "gap_cap": 6.0,
            "group": "g",
            "emit_clocks": True,
        },
    ),
    Case(
        "kmeans",
        "kmeans",
        {
            **STREAM,
            **CLOSE,
            "features": ["x1", "x2"],
            "n_clusters": 3,
            "warm_rows": 30,
            "init": "lloyd",
            "seed": 5,
            "update_every_rows": 3,
            "split_merge": 0.5,
            "split_merge_every_rows": 50,
            "dead_frac": 0.1,
            "standardize": False,
        },
    ),
    Case(
        "kmeans2",
        "kmeans",
        {
            **STREAM2,
            "features": ["x1", "x2"],
            "n_clusters": 2,
            "init": "farthest",
            "scale_floor": 1e-3,
        },
    ),
    Case(
        "gmm",
        "gmm",
        {
            **STREAM,
            **CLOSE,
            "features": ["x1", "x2"],
            "n_components": 1,
            "covariance_type": "diag",
            "reg_covar": 1e-5,
            "delta_bic": 6.0,
            "n_init": 2,
            "seed": 3,
            "max_iter": 50,
            "tol": 1e-4,
            "max_state_bytes": 65536,
        },
    ),
    Case("gmm2", "gmm", {**STREAM2, "features": ["x1", "x2"], "n_components": 1}),
    # Task 538: the warm-up and both cadences on the clock.
    Case(
        "kmeans3",
        "kmeans",
        {
            **STREAM,
            "features": ["x1", "x2"],
            "n_clusters": 3,
            "warm_span": 25.0,
            "max_state_bytes": 1 << 20,
            "update_every": 2.0,
            "split_merge_every": 40.0,
        },
    ),
    # PLAN 716: the radius outputs, `far` a Boolean through the CLI too.
    Case(
        "kmeans_radius",
        "kmeans",
        {**STREAM, "features": ["x1", "x2"], "n_clusters": 2, "emit_radius": True},
    ),
    Case(
        "kmeans_centers",
        "kmeans",
        {
            **STREAM,
            "features": ["x1", "x2"],
            "n_clusters": 2,
            "centers": [[-1.0, 0.0], [1.0, 0.0]],
            "learn": False,
            "emit_distances": True,
            "emit_inertia": True,
        },
    ),
    Case(
        "micro",
        "micro",
        {
            **STREAM,
            **CLOSE,
            "features": ["x1", "x2"],
            "eps": 0.5,
            "beta_mu": 0.3,
            "max_clusters": 20,
            "prune_every": 5.0,
            "macro_link": 2.0,
            "standardize": False,
            "max_state_bytes": 512 * 1024,
        },
    ),
    Case(
        "micro2",
        "micro",
        {
            **STREAM2,
            "features": ["x1", "x2"],
            "eps": 0.5,
            "max_rows_between_prunes": 20,
            "scale_floor": 1e-3,
        },
    ),
    Case(
        "hmm",
        "hmm",
        {
            **STREAM,
            **CLOSE,
            "features": ["x1", "x2"],
            "n_components": 2,
            "precision_prior": 0.1,
            "covariance_type": "diag",
            "transition_prior": 0.5,
            "warm_rows": 40,
            "init": "first",
            "init_metric": "spread",
            "seed": 3,
            "prior_rows": 1.5,
        },
    ),
    # Task 538: the warm-up over a span of the clock.
    Case(
        "hmm_span",
        "hmm",
        {
            **STREAM,
            "features": ["x1", "x2"],
            "n_components": 2,
            "covariance_type": "diag",
            "precision_prior": 0.1,
            "warm_span": 30.0,
        },
    ),
    Case(
        "hmm_given",
        "hmm",
        {
            **STREAM2,
            "features": ["x1", "x2"],
            "n_components": 2,
            "precision_prior": 0.1,
            "learn": False,
            "transition": [0.9, 0.1, 0.2, 0.8],
            "means": [-1.0, 0.0, 1.0, 0.0],
            "covs": [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        },
    ),
    Case(
        "hmm_tvtp",
        "hmm",
        {
            **STREAM,
            "features": ["x1", "x2"],
            "n_components": 2,
            "precision_prior": 0.1,
            "covariance_type": "tied",
            # Each group weighs about 9 rows at this half-life: the default
            # warm-up never ended, so nothing was scored.
            "warm_rows": 5,
            "exog_tvtp": "e",
            "tvtp_coef": [[2.0, -2.0, -2.0, 2.0], [0.5, -0.5, -0.5, 0.5]],
        },
    ),
    # PLAN 806: a Markov-switching regression with a lag, shared slopes and
    # switching variances, fitted from its first rows; and one at given
    # parameters.
    Case(
        "hmm_switching",
        "hmm",
        {
            **STREAM,
            "features": ["x1", "x2"],
            "targets": ["y"],
            "n_components": 2,
            "precision_prior": 0.1,
            "warm_rows": 40,
            "order": 1,
            "switching_trend": True,
            "switching_exog": False,
            "switching_ar": True,
            "switching_variance": True,
        },
    ),
    Case(
        "hmm_switching_given",
        "hmm",
        {
            **STREAM2,
            "features": ["x1"],
            "targets": ["y"],
            "n_components": 2,
            "precision_prior": 0.1,
            "learn": False,
            "transition": [0.95, 0.05, 0.05, 0.95],
            # No intercept under this stream: x1's coefficient per regime.
            "coefs": [1.0, -0.5],
            "variances": [0.5, 2.0],
            "switching_variance": True,
        },
    ),
    Case(
        "hmm_ext",
        "hmm",
        {
            **STREAM,
            "features": ["x1", "x2"],
            "n_components": 2,
            "precision_prior": 0.1,
            "covariance_type": "spherical",
            "means": [-1.0, 0.0, 1.0, 0.0],
            "covs": [0.5, 1.0],
            "smooth_lag": 4,
            "max_state_bytes": 131_072,
            "params": "mc",
            "means_weight": 2.0,
            "covariance_prior": [0.25],
            "covariance_weight": 3.0,
        },
    ),
    Case(
        "hmm_smooth_embargo",
        "hmm",
        {
            **without(STREAM2, ("fit_intercept",)),
            "features": ["x1", "x2"],
            "n_components": 2,
            "precision_prior": 0.1,
            "covariance_type": "spherical",
            "means": [-1.0, 0.0, 1.0, 0.0],
            "covs": [0.5, 1.0],
            "smooth_lag": 3,
            "max_state_bytes": 131_072,
        },
    ),
    Case(
        "hmm_smooth_span",
        "hmm",
        {
            **without(STREAM2, ("fit_intercept",)),
            "features": ["x1", "x2"],
            "n_components": 2,
            "precision_prior": 0.1,
            "covariance_type": "spherical",
            "means": [-1.0, 0.0, 1.0, 0.0],
            "covs": [0.5, 1.0],
            "smooth_span": 5.0,
            "max_state_bytes": 131_072,
        },
    ),
    Case(
        "bocpd",
        "bocpd",
        {
            **NODECAY,
            "features": ["x1", "x2"],
            "hazard": 100.0,
            "covariance_type": "full",
            "mean_prior": [0.0, 0.0],
            "mean_precision_prior": 0.5,
            "degrees_of_freedom_prior": 4.0,
            "covariance_prior": [1.0, 0.0, 0.0, 1.0],
            "prune_below": 1e-6,
            "max_break_date_error": 0.3,
            "max_run": 300,
        },
    ),
    Case(
        "bocpd_diag",
        "bocpd",
        {
            **NODECAY,
            **CLOSE,
            "features": ["x1", "x2"],
            "covariance_type": "diag",
            "prior_level": "birth",
            "robust_beta": 0.1,
            "covariance_prior": [1.0],
            "warm_rows": 20,
            "max_break_date_error": INF,
        },
    ),
    # The column's fallback is the per-row count (task 547).
    Case(
        "bocpd2",
        "bocpd",
        {**NODECAY2, "features": ["x1", "x2"], "hazard_col": "h", "hazard_rows": 80.0},
    ),
    # Task 538: the warm-up over a span of the clock.
    Case(
        "bocpd_span",
        "bocpd",
        {
            **NODECAY,
            "features": ["x1", "x2"],
            "covariance_type": "diag",
            "warm_span": 20.0,
            "warm_outlier_threshold": 3.0,
        },
    ),
    Case(
        "bocpd_nb_kv",
        "bocpd",
        {
            **NODECAY,
            "features": ["x1", "x2"],
            "hazard_kind": "neg_binomial",
            "hazard_k": 3,
            "hazard_p": 0.1,
            "obs_var": [0.5, 1.0],
            "mean_prior": [0.0, 0.0],
            "covariance_prior": [1.0, 2.0],
            "max_state_bytes": 131_072,
        },
    ),
    Case(
        "corrchange",
        "corrchange",
        {
            **NODECAY,
            "features": F3,
            "kind": "monitor",
            "window_rows": 30,
            "alpha": 0.01,
            "alpha_adjust": "none",
            "bandwidth": 3,
        },
    ),
    Case(
        "corrchange_holm",
        "corrchange",
        {
            **NODECAY,
            "features": F3,
            "kind": "monitor",
            "window_rows": 30,
            "alpha": 0.05,
            "alpha_adjust": "holm",
            "emit_n_flagged": True,
        },
    ),
    # Task 538: the window's redraw on the clock.
    Case(
        "corrchange_window_span",
        "corrchange",
        {
            **NODECAY,
            "features": F3,
            "kind": "window",
            "window_rows": 20,
            "n_perm": 30,
            "permute_every": 8.0,
        },
    ),
    # Task 553: each kind's span on the clock, the rows they hold capped.
    Case(
        "corrchange_seq_span",
        "corrchange",
        {
            **NODECAY,
            "features": F3,
            "kind": "sequential",
            "window_size": 29.0,
            "monitor_span": 39.0,
            "max_state_bytes": 1_000_000,
        },
    ),
    Case(
        "corrchange_seq",
        "corrchange",
        {
            **NOCOEF2,
            "features": F3,
            "kind": "sequential",
            "window_rows": 30,
            "scalar": True,
            "crit": 0.5,
            "monitor_rows": 40,
            "boundary_gamma": 0.2,
        },
    ),
    Case(
        "corrchange_window",
        "corrchange",
        {
            **NODECAY,
            **CLOSE,
            "features": F3,
            "kind": "window",
            "window_rows": 30,
            "norm": "linf",
            "change_action": "reset",
            "n_perm": 99,
            "permute_every_rows": 10,
            "perm_block": 3,
            "seed": 7,
        },
    ),
]

#: ``huber`` and ``sgd(loss="huber")``, registered once task 277's refit of
#: each target's first rows (schema 64) merged.
# A distribution fit takes its target alone: its family, a quantile pair and a shortfall.
CASES += [
    Case(
        "dist_fit",
        "dist_fit",
        {
            **{
                k: v
                for k, v in STREAM.items()
                if k not in ("features", "min_settled_frac", "max_rows_between_coefs", "coef_every")
            },
            "targets": ["y"],
            "family": "t",
            "quantiles": [0.05, 0.5],
            "es_levels": [0.05],
            "embargo": 2.0,
        },
    ),
    # The gates and the step-back rule, each a key the fit takes beside its half-life.
    Case(
        "dist_fit_gates",
        "dist_fit",
        {
            **{
                k: v
                for k, v in STREAM.items()
                if k not in ("features", "max_rows_between_coefs", "coef_every")
            },
            "targets": ["y"],
            "emit_target_weight": True,
            "fit_intercept": False,
            "restart_after_step_back": 10.0,
            "on_step_back": "skip",
            # The rows an embargo holds are what the cap bounds here.
            "embargo": 3.0,
            "max_state_bytes": 1 << 20,
        },
    ),
    # A decay by lambda, which takes the half-life's place.
    Case(
        "dist_fit_lam",
        "dist_fit",
        {
            **{
                k: v
                for k, v in STREAM.items()
                if k
                not in (
                    "features",
                    "half_life",
                    "min_settled_frac",
                    "max_rows_between_coefs",
                    "coef_every",
                )
            },
            "targets": ["y"],
            "lam": 0.95,
        },
    ),
    # A fixed location: the normal's fit takes the mean from the data no more.
    Case(
        "dist_fit_floc",
        "dist_fit",
        {
            **{
                k: v
                for k, v in STREAM.items()
                if k not in ("features", "min_settled_frac", "max_rows_between_coefs", "coef_every")
            },
            "targets": ["y"],
            "floc": 0.0,
        },
    ),
    # Lattice resolution: interval likelihood over bins of width 0.5.
    Case(
        "dist_fit_resolution",
        "dist_fit",
        {
            **{
                k: v
                for k, v in STREAM.items()
                if k not in ("features", "min_settled_frac", "max_rows_between_coefs", "coef_every")
            },
            "targets": ["y"],
            "resolution": 0.5,
        },
    ),
]

CASES += [
    Case(
        "huber",
        "huber",
        full(
            **CLOSE,
            **GRID,
            huber_delta=1.5,
            huber_scale="rms",
            huber_scale_half_life=40.0,
            ridge=0.01,
            standardize=True,
            solve_every=3.0,
            feature_sets={"a": ["x0"], "b": ["x1", "x2"]},
            emit_huber_scale=True,
            # Each group's first 100 learned rows refit, inside the budget.
            huber_refit_rows=100,
            refit_budget=1.0,
        ),
    ),
    Case("huber2", "huber", full2(max_rows_between_solves=4, ridge_scale="sum")),
    # The refit is refused beside ridge_scale "sum", so a case of its own;
    # and huber's M-estimator sandwich, with its lags and memory.
    Case(
        "huber3",
        "huber",
        full(
            huber_refit_rows=40,
            refit_budget=8,
            ridge_factor=1e-5,
            emit_robust_se=True,
            robust_se_lags=2,
            robust_se_half_life=60.0,
        ),
    ),
    # Task 538: the refit over a span of the clock.
    Case("huber_span", "huber", full(huber_refit_span=40.0, max_state_bytes=200_000)),
    # A budget below one group's buffer: every refit is given up.
    Case("huber4", "huber", full2(huber_refit_rows=50, refit_budget=0.001)),
    Case(
        "huber_tukey",
        "huber",
        full(norm="tukey", huber_delta=4.685, solve_every=3.0),
    ),
    Case(
        "sgd_huber",
        "sgd",
        full(
            loss="huber",
            huber_delta=1.5,
            huber_scale="rms",
            huber_scale_half_life=40.0,
            learning_rate=0.01,
            huber_refit_rows=40,
            refit_budget=8,
        ),
    ),
    Case(
        "bandit",
        "bandit",
        {
            **STREAM,
            **CLOSE,
            "features": F3,
            "arm": "lab",
            "arms": ["down", "up"],
            "reward": "y",
            "policy": "linucb",
            "alpha": 1.5,
            "ridge": 0.5,
            "seed": 7,
            "max_state_bytes": 262_144,
        },
    ),
    Case(
        "bandit_auto",
        "bandit",
        {
            **STREAM2,
            "features": F3,
            "arm": "lab",
            "arms": ["down", "up"],
            "reward": "y",
            "policy": "linucb",
            "alpha": "auto",
            "confidence": 0.9,
        },
    ),
    Case(
        "bandit_lints",
        "bandit",
        {
            **STREAM2,
            "features": F3,
            "arm": "lab",
            "arms": ["down", "up"],
            "reward": "y",
            "policy": "lints",
            "alpha": 0.5,
            "ridge": 1.0,
            "seed": 11,
        },
    ),
    Case(
        "bandit_eps",
        "bandit",
        {
            **STREAM,
            "features": F3,
            "arm": "lab",
            "arms": ["down", "up"],
            "reward": "y",
            "policy": "epsilon_greedy",
            "epsilon": 0.2,
            "ridge": 2.0,
            "seed": 13,
        },
    ),
    Case(
        "half_space_trees",
        "half_space_trees",
        {
            **NODECAY,
            **CLOSE,
            "features": F3,
            "n_trees": 8,
            "height": 5,
            "window_rows": 50,
            "limits": {"x0": [-4.0, 4.0], "x1": [-4.0, 4.0], "x2": [-4.0, 4.0]},
            "seed": 7,
            "max_state_bytes": 1_000_000,
        },
    ),
    Case(
        "half_space_trees2",
        "half_space_trees",
        {
            **NODECAY2,
            "features": F3,
            "n_trees": 6,
            "height": 4,
            "window_size": 30.0,
            "seed": 11,
        },
    ),
    Case(
        "random_cut_forest",
        "random_cut_forest",
        {
            **NODECAY,
            **CLOSE,
            "weight": "w01",
            "features": F3,
            "n_trees": 10,
            "tree_size": 64,
            "shingle_size": 1,
            "seed": 7,
            "max_state_bytes": 2_000_000,
        },
    ),
    Case(
        "random_cut_forest2",
        "random_cut_forest",
        {
            **NODECAY2,
            "weight": "w01",
            "features": F3,
            "n_trees": 8,
            "tree_size": 48,
            "shingle_size": 3,
            "seed": 11,
        },
    ),
]


# ---------------------------------------------------------------- comparing


def bits(s: pl.Series) -> tuple:
    """A series as its exact contents: floats by their bits (so -0.0 and
    0.0 differ, and so do two NaNs of different payloads), nested types by
    their parts, anything else by value."""
    dtype = s.dtype
    if dtype == pl.Float64:
        a = s.to_numpy(allow_copy=True)
        mask = s.is_null().to_numpy()
        return ("f", mask.tobytes(), np.where(mask, 0.0, a).view(np.uint64).tobytes())
    if isinstance(dtype, pl.List):
        return ("l", bits(s.is_null()), bits(s.list.len()), bits(s.explode()))
    if isinstance(dtype, pl.Array):
        return ("a", bits(s.is_null()), bits(s.arr.to_list()))
    if isinstance(dtype, pl.Struct):
        fields = tuple((f, bits(s.struct.field(f))) for f in dtype.to_schema())
        return ("s", bits(s.is_null()), fields)
    return ("v", str(dtype), tuple(s.to_list()))


def first_difference(a: pl.Series, b: pl.Series) -> str:
    for i, (p, q) in enumerate(zip(a.to_list(), b.to_list(), strict=True)):
        if p != q or repr(p) != repr(q):
            return f"row {i}: {p!r} vs {q!r}"
    return "the values compare equal but their bits differ"


def differences(
    want: pl.DataFrame, got: pl.DataFrame, field: Callable[[str, str], pl.Series]
) -> list[str]:
    """Every column of ``want`` that ``got`` does not hold to the bit; a
    struct column field by field, each read from ``got`` by ``field``."""
    bad = []
    for c in want.columns:
        if not isinstance(want.schema[c], pl.Struct):
            if bits(want[c]) != bits(got[c]):
                bad.append(f"{c}: {first_difference(want[c], got[c])}")
            continue
        for f in want.schema[c].to_schema():
            w, g = want[c].struct.field(f), field(c, f)
            # An IPC file holds one dictionary a column for all its batches,
            # so the command line writes every `Categorical` there as text
            # (`withheld_reason` among them): the same names.
            if w.dtype == pl.Categorical and g.dtype == pl.String:
                w = w.cast(pl.String)
            if w.dtype != g.dtype:
                bad.append(f"{c}.{f}: {w.dtype} vs {g.dtype}")
            elif bits(w) != bits(g):
                bad.append(f"{c}.{f}: {first_difference(w, g)}")
    return bad


# ------------------------------------------------------------------ the runs


def build(case: Case) -> list[dict[str, Any]]:
    specs = [getattr(rp.spec, b)(n, **kw) for n, b, kw in case.reads]
    return [*specs, getattr(rp.spec, case.builder)(case.label, **case.kw)]


#: The run-level keys, one row per case in turn: chunk size, threads,
#: output layout and output format.
RUNS = [(97, 1, "struct", "parquet"), (13, 3, "flat", "ipc"), (500, 2, "struct", "ipc")]


def check_the_cli_writes_what_the_bank_does(case: Case, index: int, exe: Path, tmp: Path) -> None:
    df = stream()
    specs = build(case)
    closes = any(s.get("group_close") for s in specs)
    bank = rp.ModelBank(specs, threads=1)
    # The warm-up and readiness warnings the fullest specs raise say the
    # same thing to both runs.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = bank.fit_predict(df)
    closed_want = bank.closed_groups() if closes else None
    chunk, threads, layout, fmt = RUNS[index % len(RUNS)]
    src, dst, state = tmp / "in.parquet", tmp / f"out.{fmt}", tmp / "bank.state"
    df.write_parquet(src)
    top = {
        "input": src.as_posix(),
        "output": dst.as_posix(),
        "save_state": state.as_posix(),
        "chunk_size": chunk,
        "threads": threads,
        "output_layout": layout,
    }
    if closes:
        top["closed_groups"] = (tmp / "closed.parquet").as_posix()
    lines = [f"{k} = {_toml_value(v)}" for k, v in top.items()]
    cfg = tmp / "bank.toml"
    cfg.write_text("\n".join(lines + [spec_toml(s) for s in specs]) + "\n", encoding="utf-8")
    res = subprocess.run(
        [str(exe), "--config", str(cfg), "--quiet"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert res.returncode == 0, res.stderr
    got = pl.read_parquet(dst) if fmt == "parquet" else pl.read_ipc(dst)
    if layout == "flat":
        flat = [
            f"{c}.{f}"
            for c in want.columns
            if isinstance(want.schema[c], pl.Struct)
            for f in want.schema[c].to_schema()
        ]
        plain = [c for c in want.columns if not isinstance(want.schema[c], pl.Struct)]
        assert got.columns == plain + flat
        bad = differences(want, got, lambda c, f: got[f"{c}.{f}"])
    else:
        assert got.columns == want.columns
        bad = differences(want, got, lambda c, f: got[c].struct.field(f))
    assert not bad, (
        f"{case.label} ({chunk} rows a chunk, {threads} threads, {layout}, {fmt}):\n"
        + ("\n".join(bad))
    )
    saved = state.read_bytes()
    assert saved == bank.save_bytes(), (
        f"{case.label}: the saved state is {len(saved)} bytes, the bank's {len(bank.save_bytes())}"
    )
    out = want[case.label].struct.unnest()
    # Evidence the paths ran: something in the struct moves, a reset fired
    # where drift resets, and groups closed where they close.
    moving = [
        c for c in out.columns if out[c].dtype == pl.Float64 and out[c].drop_nulls().n_unique() > 1
    ]
    assert moving, f"{case.label}: no field moves, so the comparison held nothing"
    if case.kw.get("drift_action") == "reset":
        drift = [c for c in out.columns if c.startswith("drift_")]
        assert any(out[c].any() for c in drift), f"{case.label}: drift never fired"
    if closes:
        assert closed_want is not None and closed_want.height > 0, f"{case.label}: no group closed"
        closed_got = pl.read_parquet(tmp / "closed.parquet")
        bad = differences(closed_want, closed_got, lambda c, f: closed_got[c].struct.field(f))
        assert closed_got.columns == closed_want.columns and not bad, "\n".join(bad)


#: Each kind with a part ``outlier_threshold`` judges, its first case with the
#: option on; ``fm``'s first judges its features alone, so it is passed over. A
#: kind outside the two lists refuses it.
JUDGED = BOTH | FEATURES
CASES += [
    Case(
        f"{kind}_outliers",
        kind,
        {**first.kw, "outlier_threshold": 3.0, "outlier_features": True},
        first.reads,
    )
    for kind in sorted(JUDGED)
    for first in [
        next(
            c for c in CASES if c.builder == kind and (kind, c.kw.get("loss")) != ("fm", "logistic")
        )
    ]
]

#: The essential case: the workhorse at its fullest.
ESSENTIAL = {"ewridge"}


@pytest.mark.parametrize(
    "index",
    [
        i
        if c.label in ESSENTIAL
        else pytest.param(
            i, marks=pytest.mark.extended(reason="every kind through the command line")
        )
        for i, c in enumerate(CASES)
    ],
    ids=[c.label for c in CASES],
)
def test_the_cli_writes_what_the_bank_does(index, rheon_cli, tmp_path):
    check_the_cli_writes_what_the_bank_does(CASES[index], index, rheon_cli, tmp_path)


@pytest.mark.extended(reason="a command-line run of a refusal")
def test_the_cli_stops_at_a_clock_windows_state_cap(rheon_cli, tmp_path):
    """A burst of events in one group, in a window of clock units, takes its
    state past ``max_state_bytes`` as the rows go in: the command line stops
    with the error naming the group and the bytes, as the bank does."""
    n = 200
    pl.DataFrame(
        {"g": ["a"] * n, "t": [i * 0.01 for i in range(n)], "hit": [1.0] * n}
    ).write_parquet(tmp_path / "in.parquet")
    spec = rp.spec.hawkes(
        "h",
        targets=["hit"],
        kernel_decays=[1.0],
        clock="t",
        gap_cap=6.0,
        half_life=float("inf"),
        window_size=1_000.0,
        max_state_bytes=3_000,
        group="g",
    )
    top = {
        "input": (tmp_path / "in.parquet").as_posix(),
        "output": (tmp_path / "out.parquet").as_posix(),
        "chunk_size": 1_000,
    }
    lines = [f"{k} = {_toml_value(v)}" for k, v in top.items()]
    cfg = tmp_path / "bank.toml"
    cfg.write_text("\n".join([*lines, spec_toml(spec)]) + "\n", encoding="utf-8")
    res = subprocess.run(
        [str(rheon_cli), "--config", str(cfg), "--quiet"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert res.returncode != 0
    assert 'spec "h" group "a"' in res.stderr, res.stderr
    assert "above max_state_bytes of 3000" in res.stderr, res.stderr


# ----------------------------------------------------------------- coverage


def toml_keys() -> tuple[list[str], dict[str, list[str]]]:
    """The ``[[specs]]`` keys and each kind's ``[specs.model]`` keys, from the
    API surface's ``[toml keys]`` section."""
    text = (REPO / "tests" / "api_surface.txt").read_text(encoding="utf-8")
    section = text[text.index("[toml keys]") : text.index("[cli flags]")]
    common = section[section.index("  [[specs]]:") : section.index("  [specs.model], by type:")]
    model = section[section.index("  [specs.model], by type:") :]
    keys = re.findall(r"^    (\w+)$", common, re.M)
    kinds = {m[1]: m[2].split(", ") for m in re.finditer(r"^    (\w+): (.*)$", model, re.M)}
    return keys, kinds


#: The companions a key needs before a kind can be asked whether it takes
#: the key at all: a memory needs its diagnostic, and so on.
NEEDS: dict[str, list[str]] = {
    "arch_lm_lags": ["emit_arch_lm"],
    "average_eta": ["emit_averaged"],
    "breaks_half_life": ["emit_breaks"],
    "calibration_half_life": ["emit_calibration"],
    "conformal_p_window_rows": ["emit_conformal_p"],
    "conformal_p_window_size": ["emit_conformal_p"],
    "conformal_rate": ["conformal"],
    "conformal_symmetric": ["conformal"],
    "drift_action": ["emit_drift"],
    "drift_delta": ["emit_drift"],
    "drift_threshold": ["emit_drift"],
    "feature_health_half_life": ["emit_feature_health"],
    "feature_ks_window_rows": ["feature_ks_recent_rows"],
    "feature_ks_recent_rows": ["feature_ks_window_rows"],
    "horizon_rows": ["emit_calibration"],
    "influence_half_life": ["emit_influence"],
    "ljung_box_lags": ["emit_specification"],
    "metric_quantiles": ["emit_metrics"],
    "outlier_features": ["outlier_threshold"],
    "resid_autocorr_lag": ["emit_autocorr"],
    "robust_se_half_life": ["emit_robust_se"],
    "robust_se_lags": ["emit_robust_se"],
    "robust_se_types": ["emit_robust_se"],
    "session_gap": ["session"],
    "specification_half_life": ["emit_specification"],
    "tails_half_life": ["emit_tails"],
    "white_interaction_terms": ["emit_white"],
}
SAMPLE: dict[str, Any] = {
    **STREAM,
    **OUTPUTS,
    **LS,
    **GRID,
    "conformal_symmetric": False,
    "conformal_p_window_size": 40.0,
    "metric_quantiles": [0.2, 0.8],
    "outlier_threshold": 3.0,
    "outlier_features": False,
    "drift_action": "reset",
    "embargo": 3.0,
    "lam": 0.97,
    "restart_after_step_back": 10.0,
    "on_step_back": "skip",
    "fit_intercept": False,
    "coef_every": 5.0,
    "targets": ["y"],
    "features": ["x1", "x2"],
    "robust_se_types": ["hc0", "hc1", "hc2", "hc3"],
    "max_state_bytes": 512 * 1024,
    **CLOSE,
}


def test_every_kind_and_key_is_covered():
    keys, kinds = toml_keys()
    constructors = {
        n for n in dir(rp.spec) if not n.startswith("_") and callable(getattr(rp.spec, n))
    }
    helpers = {"coef_fields", "coef_index", "output_fields", "output_index", "to_json"}
    # Every model the spec builders make is a kind the TOML takes.
    assert set(kinds) <= constructors, set(kinds) - constructors
    assert {c for c in constructors - helpers if c in kinds} == set(kinds)
    used: dict[str, set[str]] = {}
    for c in CASES:
        used.setdefault(c.builder, set()).update(c.kw)
    missing = []
    for kind, model_keys in sorted(kinds.items()):
        if kind not in used:
            missing.append(f"{kind}: no case")
            continue
        missing += [f"{kind}.{k}" for k in model_keys if k not in used[kind]]
        first = next(c for c in CASES if c.builder == kind)
        for k in keys:
            if k in ("name", "model") or k in used[kind]:
                continue
            # A key no case of the kind uses: the kind must refuse it.
            kw = {**first.kw, k: SAMPLE.get(k, True)}
            for need in NEEDS.get(k, []):
                kw[need] = SAMPLE.get(need, True)
            if k == "lam":
                kw.pop("half_life", None)
            try:
                rp.ModelBank([getattr(rp.spec, kind)("m", **kw)], threads=1)
            except (ValueError, TypeError):
                continue
            missing.append(f"{kind}: takes `{k}`, which no case uses")
    assert not missing, "\n".join(missing)
