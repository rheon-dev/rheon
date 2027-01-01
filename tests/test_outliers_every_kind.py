"""A wild value, on every kind that takes a part of ``outlier_threshold``.

For each kind: three seeded streams, five rows of each with a target 1e6 noise
spreads away, or a feature 100 or 1e6 of its spreads away to either side, and
the error about the truth over the 270 rows after the last of them. The
option's error is held to that of the plain fit on the same stream without the
wild values, and the plain fit's error with them says how much the wild values
would have done.

Both sides, because a score can grow without bound on one alone: under a log
link and a variance of ``mu^p`` it grows as the mean does for ``p < 2``, and as
the mean falls for ``p > 1``. Both sizes, because a mean is clipped far enough
out: at 1e6 a fit that is 13 times off at 100 can read as if it held.

A lag model's wild value also sits in the ring it predicts from, which the
option does not judge: those kinds are held to a wider bound, and the rows
until the value has left the ring are not counted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from outlier_sim import NOISE, preds, rms
from rheon import polars as rp

TIER = "mixed"

N = 2000
WILD = (900, 950, 1000, 1050, 1100)
#: The rows the error is read on.
AFTER = slice(1130, 1400)
FAR = 1e6


#: Where a feature's wild value lies, in its spreads.
SIDES = {"above": 100.0, "below": -100.0, "far above": FAR, "far below": -FAR}


def line(seed: int, wild: str | None = None) -> tuple[pl.DataFrame, np.ndarray]:
    r = np.random.default_rng(seed)
    x = r.normal(size=(N, 2))
    mu = 1.0 + 2.0 * x[:, 0] - x[:, 1]
    y = mu + NOISE * r.normal(size=N)
    if wild == "target":
        y[list(WILD)] += FAR * NOISE
    if wild in SIDES:
        x[list(WILD), 0] += SIDES[wild]
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y}), mu


def probs(seed: int, wild: str | None = None) -> tuple[pl.DataFrame, np.ndarray]:
    """Two classes, ``a`` of probability ``p = 1/(1 + exp(-1.2 x0 + 0.8 x1))``:
    as a label, as 0 and 1, and as ``p`` with noise."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(N, 2))
    p = 1 / (1 + np.exp(-1.2 * x[:, 0] + 0.8 * x[:, 1]))
    hit = r.random(N) < p
    noisy = p + 0.1 * r.normal(size=N)
    if wild in SIDES:
        x[list(WILD), 0] += SIDES[wild]
    cols = {"label": np.where(hit, "a", "b"), "y": hit.astype(float), "noisy": noisy}
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1]} | cols), p


def growth(seed: int, wild: str | None = None) -> tuple[pl.DataFrame, np.ndarray]:
    """``y = exp(0.3 + 0.5 x0 - 0.3 x1)`` with normal noise of 0.5."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(N, 2))
    mu = np.exp(0.3 + 0.5 * x[:, 0] - 0.3 * x[:, 1])
    y = mu + 0.5 * r.normal(size=N)
    if wild in SIDES:
        x[list(WILD), 0] += SIDES[wild]
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y}), mu


def counts(seed: int, wild: str | None = None) -> tuple[pl.DataFrame, np.ndarray]:
    """Poisson counts of mean ``exp(0.3 + 0.5 x0 - 0.3 x1)``."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(N, 2))
    mu = np.exp(0.3 + 0.5 * x[:, 0] - 0.3 * x[:, 1])
    y = r.poisson(mu).astype(float)
    if wild in SIDES:
        x[list(WILD), 0] += SIDES[wild]
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y}), mu


def series(seed: int, wild: str | None = None) -> tuple[pl.DataFrame, np.ndarray]:
    """An AR(1) of coefficient 0.8, and two noisy readings of it."""
    r = np.random.default_rng(seed)
    e = r.normal(size=N)
    s = np.zeros(N)
    for i in range(1, N):
        s[i] = 0.8 * s[i - 1] + e[i]
    mu = 0.8 * np.r_[0.0, s[:-1]]
    y = s.copy()
    if wild == "target":
        y[list(WILD)] += FAR
    readings = {"x0": 0.7 * s + r.normal(size=N), "x1": 0.5 * s + r.normal(size=N)}
    return pl.DataFrame({"y": y} | readings), mu


FEATURES: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"], "half_life": 200.0}

#: Kinds of the line, each with what it needs.
LINE: dict[str, dict[str, Any]] = {
    "ewridge": {},
    "rls": {},
    "lasso": {"penalties": [1e-6]},
    "kalman": {"coef_half_life": 1000.0},
    "sgd": {"learning_rate": 0.02},
    "pa": {},
    "krls": {},
    "knn_regressor": {"window_rows": 500},
    "isotonic": {"features": ["x0"]},
    "hoeffding_tree_regressor": {"half_life": None},
    "hat_regressor": {"half_life": None},
    "sgt_regressor": {"half_life": None},
    "amrules": {"half_life": None},
    "arf_regressor": {"half_life": None},
    "expectile": {"expectile": 0.5},
    "tobit": {},
    "online_bagging_regressor": {},
    "fm": {"n_factors": 3},
    "huber": {},
    "quantile": {"quantile": 0.5},
    "ftrl": {},
}

#: Kinds that judge the features alone, so a wild target is their loss's to
#: bound.
FEATURES_ONLY = {"huber", "quantile", "ftrl"}

#: Where the wild values do the plain fit at least twice the clean stream's
#: error. The rest are bounded already (a loss, a tree that splits on neither,
#: ``pa``'s tube, which one far target at most doubles the sum of squares of),
#: so the test holds only that the option does them no harm.
BITES = {
    "target": set(LINE) - FEATURES_ONLY - {"sgt_regressor", "pa"},
    "feature": {
        "ewridge", "rls", "lasso", "kalman", "sgd", "knn_regressor", "hoeffding_tree_regressor",
        "hat_regressor", "amrules", "expectile", "huber", "quantile", "online_bagging_regressor",
    },
}  # fmt: skip

ESSENTIAL = ("ewridge", "kalman")


def build(kind: str, c: float | None) -> dict:
    args = dict(FEATURES, min_weight=0.0, **LINE[kind])
    if args["half_life"] is None:
        del args["half_life"]
    if c is not None:
        args["outlier_threshold"] = c
    if kind == "online_bagging_regressor":
        base = rp.spec.hoeffding_tree_regressor(
            "m", targets=["y"], features=["x0", "x1"], min_weight=0.0
        )
        wrapped = rp.spec.online_bagging(base, n_models=3)
        return {**wrapped, "outlier_threshold": c} if c is not None else wrapped
    return getattr(rp.spec, kind)("m", **args)


def cases() -> list[Any]:
    out = []
    for kind in LINE:
        for wild in ("target", *SIDES):
            marks = []
            if kind not in ESSENTIAL:
                marks.append(pytest.mark.extended(reason="three streams a kind past two kinds"))
            out.append(pytest.param(kind, wild, marks=marks, id=f"{kind}-{wild}"))
    return out


def errors_of(gen, spec, read, wild: str) -> dict[str, float]:
    """The median error over three streams: of the plain fit on the clean
    stream, of the plain fit with the wild values, and of the option's."""
    errors: dict[str, list[float]] = {"clean": [], "plain": [], "option": []}
    for seed in range(3):
        clean, mu = gen(seed)
        bad, _ = gen(seed, wild)
        for name, c, df in (("clean", None, clean), ("plain", None, bad), ("option", 5.0, bad)):
            p = read(spec(c), df)[AFTER]
            # A prediction withheld on most rows is no fit.
            errors[name].append(rms(p - mu[AFTER]) if np.isfinite(p).mean() > 0.5 else np.inf)
    return {k: float(np.median(v)) for k, v in errors.items()}


@pytest.mark.parametrize(("kind", "wild"), cases())
def test_a_wild_value_leaves_the_fit_as_without_it(kind, wild):
    """The option's error is within 1.2 times the clean stream's (the worst
    measured: ``huber``'s wild target at 1.10, which its own loss bounds; the
    rest within 1.03)."""
    got = errors_of(line, lambda c: build(kind, c), preds, wild)
    assert got["option"] < 1.2 * got["clean"], got
    # A rule of ``amrules`` starts above the wild values, never below them.
    bites = kind in BITES["target" if wild == "target" else "feature"]
    if bites and not (kind == "amrules" and "below" in wild):
        assert got["plain"] > 2 * got["clean"], got


def read(field: str):
    def of(spec: dict, df: pl.DataFrame) -> np.ndarray:
        out = rp.ModelBank([spec], threads=1).fit_predict(df)["m"].struct.unnest()
        return out[field].to_numpy().astype(float)

    return of


CLASSED: dict[str, Any] = {"label": "label", "classes": ["a", "b"]}
DECAYED: dict[str, Any] = {"half_life": 200.0}
NOISY: dict[str, Any] = {"targets": ["noisy"], "obs_var": 0.01, "p0": 1.0}
DRIFTS: dict[str, Any] = {"q": [1e-5] * 3, "filter": "ekf"}

#: Every kept form whose mean is not the line itself: the stream, the builder
#: and what it needs, the field read, and the bound on the option's error over
#: the clean stream's. The bound is 1.2 but where the measured one is past it:
#: ``negative_binomial`` at 1.16 for ``alpha=0.01``, whose score is bounded by
#: ``1/alpha`` alone; and ``hat_classifier`` at 1.8, which a wild row moves
#: even at a weight of 1e-10.
CURVED: dict[str, tuple[Any, str, dict[str, Any], str, float]] = {
    "glm logit": (probs, "glm", {"family": "binomial", **DECAYED}, "pred_y", 1.2),
    "glm probit": (
        probs, "glm", {"family": "binomial", "link": "probit", **DECAYED}, "pred_y", 1.2,
    ),
    "glm cloglog": (
        probs, "glm", {"family": "binomial", "link": "cloglog", **DECAYED}, "pred_y", 1.2,
    ),
    "glm negative_binomial": (
        counts, "glm", {"family": "negative_binomial", "alpha": 0.5, **DECAYED}, "pred_y", 1.2,
    ),
    "glm negative_binomial small alpha": (
        counts, "glm", {"family": "negative_binomial", "alpha": 0.01, **DECAYED}, "pred_y", 1.5,
    ),
    "kalman binomial": (
        probs, "kalman", {"family": "binomial", **DRIFTS, **DECAYED}, "pred_y", 1.2,
    ),
    "kalman gaussian logit": (
        probs, "kalman", {"link": "logit", **NOISY, **DRIFTS, **DECAYED}, "pred_noisy", 1.2,
    ),
    "kalman gaussian log": (
        growth, "kalman", {"link": "log", "obs_var": 0.25, "p0": 1.0, **DRIFTS, **DECAYED},
        "pred_y", 1.2,
    ),
    "sgd logistic": (
        probs, "sgd", {"loss": "logistic", "learning_rate": 0.02, **DECAYED}, "pred_y", 1.2,
    ),
    "sgd poisson": (
        counts, "sgd", {"loss": "poisson", "learning_rate": 0.02, **DECAYED}, "pred_y", 1.2,
    ),
    "ftrl logistic": (probs, "ftrl", DECAYED, "pred_y", 1.2),
    "fm logistic": (
        probs, "fm", {"loss": "logistic", "n_factors": 3, **DECAYED}, "pred_y", 1.2,
    ),
    "ordinal logit": (probs, "ordinal", {**CLASSED, **DECAYED}, "p_a", 1.2),
    "multinomial": (probs, "multinomial", {**CLASSED, **DECAYED}, "p_a", 1.2),
    "knn_classifier": (
        probs, "knn_classifier", {"window_rows": 500, **CLASSED, **DECAYED}, "p_a", 1.2,
    ),
    "hoeffding_tree_classifier": (probs, "hoeffding_tree_classifier", CLASSED, "p_a", 1.2),
    "hat_classifier": (probs, "hat_classifier", CLASSED, "p_a", 2.5),
    "sgt_classifier": (probs, "sgt_classifier", CLASSED, "p_a", 1.2),
    "arf_classifier": (probs, "arf_classifier", CLASSED, "p_a", 1.2),
}  # fmt: skip


@pytest.mark.parametrize("wild", SIDES)
@pytest.mark.parametrize(
    "form",
    [
        k if k == "glm logit" else pytest.param(k, marks=pytest.mark.extended(reason="past one"))
        for k in CURVED
    ],
)
def test_a_wild_feature_on_either_side_of_a_curved_mean(form, wild):
    gen, kind, needs, field, bound = CURVED[form]

    def spec(c: float | None) -> dict:
        more = {} if c is None else {"outlier_threshold": c}
        fit = {"features": ["x0", "x1"], "min_weight": 0.0, **needs, **more}
        if "label" not in needs:
            fit.setdefault("targets", ["y"])
        return getattr(rp.spec, kind)("m", **fit)

    got = errors_of(gen, spec, read(field), wild)
    assert got["option"] < bound * got["clean"], got


def probit(seed: int) -> tuple[pl.DataFrame, np.ndarray]:
    """Two classes, ``a`` of probability ``Phi(1.2 x0 - 0.8 x1)``."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(N, 2))
    p = norm.cdf(1.2 * x[:, 0] - 0.8 * x[:, 1])
    label = np.where(r.random(N) < p, "a", "b")
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "label": label}), p


def censored(seed: int) -> tuple[pl.DataFrame, np.ndarray]:
    """``1.2 x0 - 0.8 x1`` and noise of 0.5, censored from below at -0.5."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(N, 2))
    mu = 1.2 * x[:, 0] - 0.8 * x[:, 1]
    y = np.maximum(mu + 0.5 * r.normal(size=N), -0.5)
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y}), mu


GAUSSIANS: dict[str, Any] = {**CLASSED, "precision_prior": 1.0}
#: The kinds on which a far feature's pull is capped and does not fade.
LEVEL: dict[str, tuple[Any, str, dict[str, Any], str]] = {
    "ordinal probit": (probit, "ordinal", {"link": "probit", **CLASSED}, "p_a"),
    "tobit": (censored, "tobit", {"targets": ["y"], "left": -0.5}, "latent_mean_y"),
    "ew_class full": (probs, "ew_class", GAUSSIANS, "p_a"),
    "ew_class tied": (probs, "ew_class", {"covariance_type": "tied", **GAUSSIANS}, "p_a"),
    "ew_class diag": (probs, "ew_class", {"covariance_type": "diag", **GAUSSIANS}, "p_a"),
}


@pytest.mark.extended(reason="twelve fits of 2,000 rows a side and a kind")
@pytest.mark.parametrize("side", [1.0, -1.0], ids=["above", "below"])
@pytest.mark.parametrize("form", LEVEL)
def test_a_far_feature_adds_no_more_than_the_row_with_it_at_its_limit(form, side):
    """The option's error with ``x0`` at 100 or 1e6 on five rows, against the
    plain fit's with ``x0`` at 5, its limit, on the same rows.

    The margin is the limit's own widening. The far values enter the range at
    the limit, so with a share ``P`` of its weight they take its variance from
    1 to at most ``1 + 25 P``, and what a capped row adds goes as the limit's
    square. Five rows of the ``200/ln 2`` that a half-life of 200 holds are
    ``P < 0.0174``: a margin of 1.43. And the cap does not depend on how far
    the value is: 100 and 1e6 leave the same."""
    gen, kind, needs, field = LEVEL[form]
    get = read(field)

    def spec(c: float | None) -> dict:
        more = {} if c is None else {"outlier_threshold": c}
        fit = {"features": ["x0", "x1"], "min_weight": 0.0, **DECAYED, **needs, **more}
        return getattr(rp.spec, kind)("m", **fit)

    arms = {
        "plain at the limit": (None, 5.0),
        "plain at 100": (None, 100.0),
        "option at 100": (5.0, 100.0),
        "option at 1e6": (5.0, 1e6),
    }
    errors: dict[str, list[float]] = {name: [] for name in arms}
    for seed in range(3):
        df, mu = gen(seed)
        for name, (c, size) in arms.items():
            x0 = df["x0"].to_numpy().copy()
            x0[list(WILD)] = side * size
            p = get(spec(c), df.with_columns(x0=pl.Series(x0)))[AFTER]
            errors[name].append(rms(p - mu[AFTER]))
    got = {k: float(np.median(v)) for k, v in errors.items()}
    share = len(WILD) / (DECAYED["half_life"] / np.log(2))
    assert got["option at 100"] < (1 + 25 * share) * got["plain at the limit"], got
    assert got["option at 1e6"] == pytest.approx(got["option at 100"], rel=0.05), got
    assert got["plain at 100"] > 1.5 * got["option at 100"], got


PAIRED: dict[str, dict[str, Any]] = {
    "plain": {},
    "fields": {"fields": ["a", "a", "b", "b"]},
    "logistic": {"loss": "logistic"},
}


@pytest.mark.extended(reason="fifteen fits of 2,000 rows a case")
@pytest.mark.parametrize("sides", [(1, 1), (-1, -1), (1, -1), (-1, 1), (1, 0), (-1, 0)])
@pytest.mark.parametrize("form", PAIRED)
def test_far_features_add_no_more_than_at_their_limits_through_a_pair(form, sides):
    """``fm`` learns the products of its features, so two far ones of a row
    make a far product. With ``x0``, or ``x0`` and ``x1``, at 30 to 1e6 on
    every 50th row, the option's error is within 1.2 times the clean stream's
    (the worst measured: 1.05), and under the plain fit's with the same values
    at 5, their limit. ``fm`` draws its first latents from the spec's name, so
    each arm is a bank of its own with one name."""
    needs = {"n_factors": 3, "min_weight": 0.0, **DECAYED, **PAIRED[form]}
    get = read("pred_y")
    wild = np.arange(125, N, 50)
    tame = np.setdiff1d(np.arange(N // 2, N), wild)
    arms = {"clean": (None, None), "at the limit": (None, 5.0)}
    arms |= {f"option at {d:g}": (5.0, d) for d in (30.0, 1e3, 1e6)}
    errors: dict[str, list[float]] = {name: [] for name in arms}
    for seed in range(3):
        r = np.random.default_rng(seed)
        x = r.normal(size=(N, 4))
        mu = 1 + x[:, 0] - 0.5 * x[:, 1] + 0.8 * x[:, 0] * x[:, 1] + 0.6 * x[:, 2] * x[:, 3]
        y = mu + 0.5 * r.normal(size=N)
        if form == "logistic":
            mu = 1 / (1 + np.exp(-mu))
            y = (r.random(N) < mu).astype(float)
        for name, (c, size) in arms.items():
            bad = x.copy()
            for j, side in enumerate(sides):
                if size is not None and side:
                    bad[wild, j] = side * size
            df = pl.DataFrame({f"x{j}": bad[:, j] for j in range(4)} | {"y": y})
            more = {} if c is None else {"outlier_threshold": c}
            spec = rp.spec.fm("m", targets=["y"], features=list(df.columns[:4]), **needs, **more)
            errors[name].append(rms(get(spec, df)[tame] - mu[tame]))
    got = {k: float(np.median(v)) for k, v in errors.items()}
    worst = max(v for k, v in got.items() if k.startswith("option"))
    assert worst < 1.2 * got["clean"], got
    assert worst < got["at the limit"], got


#: The lag kinds, each with what it needs, and whether it decays.
LAGS: dict[str, dict[str, Any]] = {
    "holt": {"half_life": 200.0},
    "ar": {"lags": 2, "half_life": 200.0},
    "sarima": {"order": (1, 0, 0)},
    "vector_ar": {"lags": 1, "targets": ["y", "x0"], "half_life": 200.0},
    "dynamic_factor": {"targets": ["y", "x0", "x1"], "n_factors": 1},
}


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(k, marks=pytest.mark.extended(reason="three streams a lag kind"))
        if k != "holt"
        else k
        for k in LAGS
    ],
)
def test_a_wild_value_leaves_a_lag_models_fit(kind):
    """Five wild values: from 30 rows after the last, the error is within 20
    times the clean stream's and a fifth of the plain fit's (measured 1.0 to
    9.6 times the clean, and 1/11 or less of the plain's). The rows that carry
    a wild value as a lag are judged by their residuals alone, so they are
    learned at a small weight with a large lag and leave a bias in the
    coefficients, which a weight of 0 on the wild row would not."""
    args = {"targets": ["y"], "min_weight": 0.0} | LAGS[kind]
    errors: dict[str, list[float]] = {"clean": [], "plain": [], "option": []}
    for seed in range(3):
        clean, mu = series(seed)
        bad, _ = series(seed, "target")
        for name, c, df in (("clean", None, clean), ("plain", None, bad), ("option", 5.0, bad)):
            more = {} if c is None else {"outlier_threshold": c}
            s = getattr(rp.spec, kind)("m", **args, **more)
            errors[name].append(rms(preds(s, df)[AFTER] - mu[AFTER]))
    got = {k: float(np.median(v)) for k, v in errors.items()}
    assert got["option"] < 20 * got["clean"], got
    assert got["plain"] > 5 * got["option"], got
