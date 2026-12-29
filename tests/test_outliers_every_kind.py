"""A wild value, on every kind that takes a part of ``outlier_threshold``.

For each kind: three seeded streams, five rows of each with a target 1e6 noise
spreads away, or a feature 1e6 of its spreads away, and the error about the
truth over the 270 rows after the last of them. The option's error is held to
that of the plain fit on the same stream without the wild values, and the
plain fit's error with them says how much the wild values would have done.

A lag model's wild value also sits in the ring it predicts from, which the
option does not judge: those kinds are held to a wider bound, and the rows
until the value has left the ring are not counted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from outlier_sim import NOISE, preds, rms
from rheon import polars as rp

TIER = "mixed"

N = 2000
WILD = (900, 950, 1000, 1050, 1100)
#: The rows the error is read on.
AFTER = slice(1130, 1400)
FAR = 1e6


def line(seed: int, wild: str | None = None) -> tuple[pl.DataFrame, np.ndarray]:
    r = np.random.default_rng(seed)
    x = r.normal(size=(N, 2))
    mu = 1.0 + 2.0 * x[:, 0] - x[:, 1]
    y = mu + NOISE * r.normal(size=N)
    if wild == "target":
        y[list(WILD)] += FAR * NOISE
    if wild == "feature":
        x[list(WILD), 0] += FAR
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y}), mu


def counts(seed: int, wild: str | None = None) -> tuple[pl.DataFrame, np.ndarray]:
    """Poisson counts of mean ``exp(0.3 + 0.5 x0 - 0.3 x1)``."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(N, 2))
    mu = np.exp(0.3 + 0.5 * x[:, 0] - 0.3 * x[:, 1])
    y = r.poisson(mu).astype(float)
    if wild == "feature":
        x[list(WILD), 0] += FAR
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
    "amf_regressor": {"half_life": None},
    "arf_regressor": {"half_life": None},
    "expectile": {"expectile": 0.5},
    "tobit": {},
    "online_bagging_regressor": {},
    "fm": {"n_factors": 3},
    "huber": {},
    "quantile": {"quantile": 0.5},
    "ftrl": {},
    "glm": {"family": "poisson"},
}

#: Kinds that judge the features alone, so a wild target is their loss's to
#: bound; ``fm`` judges the target alone, and ``glm``'s counts have no far one.
FEATURES_ONLY = {"huber", "quantile", "ftrl", "glm"}
TARGET_ONLY = {"fm"}

#: Where the wild values do the plain fit at least twice the clean stream's
#: error. The rest are bounded already (a loss, a tree that splits on neither),
#: so the test holds only that the option does them no harm.
BITES = {
    "target": set(LINE) - FEATURES_ONLY - {"sgt_regressor"},
    "feature": {
        "ewridge", "rls", "lasso", "kalman", "sgd", "knn_regressor", "hoeffding_tree_regressor",
        "hat_regressor", "amrules", "expectile", "huber", "quantile", "online_bagging_regressor",
    },
}  # fmt: skip

#: A node of ``amf_regressor`` that a row is the first in takes the row's target
#: as its mean whatever the row's weight, and a far row starts a node of its
#: own. So a row of weight 1e-100 still moves the fit (an error of 7,600 after
#: one wild target, against 0.24 without the row and 30,400 at weight 1), and
#: the reduced weight does not protect the fit from it.
AMF_DEFECT = (
    "DEFECT: amf-outlier-weight -- amf_regressor's leaf takes a row's target at any weight, "
    "so outlier_threshold does not protect it against a wild target"
)

ESSENTIAL = ("ewridge", "kalman")


def build(kind: str, c: float | None) -> dict:
    args = dict(FEATURES, min_weight=0.0, **LINE[kind])
    if args["half_life"] is None:
        del args["half_life"]
    if c is not None:
        args["outlier_threshold"] = c
        if kind in TARGET_ONLY:
            args["outlier_features"] = False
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
        for wild in ("target", "feature"):
            if wild == "target" and kind in FEATURES_ONLY - {"huber", "quantile", "ftrl"}:
                continue
            marks = []
            if kind not in ESSENTIAL:
                marks.append(pytest.mark.extended(reason="three streams a kind past two kinds"))
            if (kind, wild) == ("amf_regressor", "target"):
                marks.append(
                    pytest.mark.xfail(strict=True, raises=AssertionError, reason=AMF_DEFECT)
                )
            out.append(pytest.param(kind, wild, marks=marks, id=f"{kind}-{wild}"))
    return out


@pytest.mark.parametrize(("kind", "wild"), cases())
def test_a_wild_value_leaves_the_fit_as_without_it(kind, wild):
    """The option's error is within 1.2 times the clean stream's (the worst
    measured: ``huber``'s wild target at 1.10, which its own loss bounds; the
    rest within 1.03). ``glm``'s wild feature is the exception: its plain fit
    overflows to no prediction at all, and the option's is finite but 4 times
    the clean one, so it is held only to 10 times."""
    gen = counts if kind == "glm" else line
    errors: dict[str, list[float]] = {"clean": [], "plain": [], "option": []}
    for seed in range(3):
        clean, mu = gen(seed)
        bad, _ = gen(seed, wild)
        for name, c, df in (("clean", None, clean), ("plain", None, bad), ("option", 5.0, bad)):
            p = preds(build(kind, c), df)[AFTER]
            errors[name].append(rms(p - mu[AFTER]) if np.isfinite(p).any() else np.inf)
    got = {k: float(np.median(v)) for k, v in errors.items()}
    assert got["option"] < (10.0 if kind == "glm" else 1.2) * got["clean"], got
    if kind in BITES[wild]:
        assert got["plain"] > 2 * got["clean"], got
    if kind == "glm":
        assert not got["plain"] < 1e3 * got["clean"], got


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
