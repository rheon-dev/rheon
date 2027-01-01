"""A row of next to no weight teaches next to nothing, on every kind that takes
``outlier_threshold``.

The option learns a far row at a small weight, so it protects a model only as
far as such a row moves it little. Here every seventh row weighs 1e-30, and two
fits without the option differ in those rows' values alone: as the stream has
them, and 1e6 farther out in a target or in a feature, to either side. A sum
that takes a row in proportion to its weight moves by 1e-24 of a row at most.
A prediction that moves more shows a value read past the weight.

Some kinds read one: a split, a neighbour or a knot is a value of a row,
whatever the row weighs. ``STRUCTURE`` lists them, each with its reason and how
far and how often its predictions may move, so a cure and a worsening both
show.

The kinds that predict from their own past targets or factors are left out
(``LAGS``): the row after a light one is predicted from the wild value at its
full size, so there a move says nothing of what the light row taught.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from test_outliers import BOTH, EKF, ESSENTIAL, FEATURES, full
from test_times_contract import frame

TIER = "mixed"

LAGS = {"ar", "vector_ar", "sarima", "dynamic_factor"}

N = 2500
#: The first of the light rows, one in seven from row 60, over four fits.
PHASES = (0, 2, 4, 6)
LIGHT = 1e-30
FAR = 1e6
#: How far a prediction may move, in the predictions' spreads, where a kind
#: learns in proportion to the weight (the most measured is 3e-11).
STILL = 1e-6


class Moves(NamedTuple):
    """What a light row's value may do past its weight: the most predictions,
    over the four fits, moved by more than one spread or withheld in one fit
    alone, and the farthest one may move, in spreads."""

    why: str
    most: int
    farthest: float = 3.0


SPLITS = "a split's candidates come from the values a leaf has seen, whatever they weigh"
NEIGHBOURS = "the nearest rows of the window are its neighbours, whatever they weigh"

#: Measured at both signs; ``most`` is about one and a half times the larger.
STRUCTURE: dict[tuple[str, str], Moves] = {
    ("amrules", "target"): Moves(
        "a new rule's level is the target of the first row in it", 12, math.inf
    ),
    ("amrules", "feature"): Moves(SPLITS, 70),
    ("isotonic", "target"): Moves(
        "a row past every other in the feature is a level of its own", 30, math.inf
    ),
    ("isotonic", "feature"): Moves("each row's feature is a knot of the fit", 170),
    ("knn_regressor", "target"): Moves(
        "where every neighbour is a light row, their mean is all there is", 15, math.inf
    ),
    ("knn_regressor", "feature"): Moves(NEIGHBOURS, 170),
    ("knn_classifier", "feature"): Moves(NEIGHBOURS, 65),
    ("krls", "feature"): Moves("a far row joins the dictionary the fit is written in", 10),
    ("quantile", "feature"): Moves("a light row counts among the rows a refit looks at", 10),
    ("glm", "feature"): Moves("a light row can decide whether the one refit is taken", 15),
    ("hat_classifier", "feature"): Moves(SPLITS, 960),
    ("hat_regressor", "feature"): Moves(SPLITS, 30),
    ("hoeffding_tree_classifier", "feature"): Moves(SPLITS, 630),
    ("hoeffding_tree_regressor", "feature"): Moves(SPLITS, 40),
    ("sgt_classifier", "feature"): Moves(SPLITS, 610),
    ("sgt_regressor", "feature"): Moves(SPLITS, 1100),
    ("arf_classifier", "feature"): Moves(SPLITS, 15),
    ("arf_regressor", "feature"): Moves(SPLITS, 15),
    ("online_bagging_classifier", "feature"): Moves(SPLITS, 200),
    ("online_bagging_regressor", "feature"): Moves(SPLITS, 15),
    ("online_boosting_classifier", "feature"): Moves(SPLITS, 600),
}

FIT: dict[str, Any] = {"targets": ["y", "z"], "features": ["x0", "x1"], "half_life": 50.0}
STEPS: dict[str, Any] = {**FIT, "learning_rate": 0.01}
#: The other losses and families that take the option: the kind whose stream
#: they read, and the spec.
FORMS: dict[str, tuple[str, dict]] = {
    "sgd huber": ("sgd", rp.spec.sgd("m", loss="huber", **STEPS)),
    "sgd quantile": ("sgd", rp.spec.sgd("m", loss="quantile", quantile=0.8, **STEPS)),
    "sgd epsilon_insensitive": ("sgd", rp.spec.sgd("m", loss="epsilon_insensitive", **STEPS)),
    "sgd logistic": ("ftrl", rp.spec.sgd("m", loss="logistic", **STEPS)),
    "sgd poisson": ("glm", rp.spec.sgd("m", loss="poisson", **STEPS)),
    "fm logistic": ("ftrl", rp.spec.fm("m", loss="logistic", n_factors=3, **FIT)),
    "fm fields": ("ewridge", rp.spec.fm("m", fields=["a", "b"], n_factors=3, **FIT)),
    "kalman binomial": (
        "ftrl",
        rp.spec.kalman("m", family="binomial", **{**FIT, **EKF, "q": [1e-4] * 3}),
    ),
}


def cases() -> list[Any]:
    out = []
    for kind in sorted((BOTH | FEATURES) - LAGS):
        for part in ("target", "feature"):
            if part == "target" and kind in FEATURES:
                continue
            if part == "feature" and "x0" not in (full(kind).get("features") or []):
                continue
            out.append((kind, part))
    out += [(form, "feature") for form in FORMS]
    out.append(("sgd epsilon_insensitive", "target"))
    slow = pytest.mark.extended(reason="sixteen fits a kind past two kinds")
    return [pytest.param(k, p, marks=[] if k in ESSENTIAL else slow, id=f"{k}-{p}") for k, p in out]


def predictions(spec: dict, df: pl.DataFrame) -> dict[str, np.ndarray]:
    out = rp.ModelBank([spec], threads=1).fit_predict(df)["m"].struct.unnest()
    return {
        c: out[c].to_numpy().astype(float)
        for c in out.columns
        if out[c].dtype == pl.Float64 and c.startswith(("pred_", "p_"))
    }


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["above", "below"])
@pytest.mark.parametrize(("kind", "part"), cases())
def test_a_row_of_next_to_no_weight_teaches_next_to_nothing(kind, part, sign):
    stream, spec = FORMS.get(kind) or (kind, full(kind))
    spec = {**spec, "weight": "w"}
    i = np.arange(N)
    moved = 0
    farthest = 0.0
    for phase in PHASES:
        light = (i >= 60) & (i % 7 == phase)
        near = frame(stream, N).with_columns(w=pl.Series(np.where(light, LIGHT, 1.0)))
        cols = ["x0"] if part == "feature" else ["y", "z"]
        far = near.with_columns(
            pl.when(pl.Series(light)).then(pl.col(c) + sign * FAR).otherwise(pl.col(c)).alias(c)
            for c in cols
        )
        a, b = predictions(spec, near), predictions(spec, far)
        assert a, "the kind has no prediction to compare"
        for c in a:
            # A wild feature moves the prediction of its own row, as it should.
            rows = ~light if part == "feature" else np.ones(N, bool)
            x, y = a[c][rows], b[c][rows]
            both = np.isfinite(x) & np.isfinite(y)
            assert both.sum() > N / 5, f"{c}: too few predictions to compare"
            gap = np.abs(x - y)[both] / np.std(x[both])
            farthest = max(farthest, float(gap.max()))
            moved += int((gap > 1).sum() + (np.isfinite(x) != np.isfinite(y)).sum())
    allowed = STRUCTURE.get((kind, part))
    said = f"{moved} predictions moved by over a spread, the farthest by {farthest:.3g}"
    if allowed is None:
        assert farthest <= STILL and moved == 0, said
        return
    assert farthest <= allowed.farthest and moved <= allowed.most, f"{said}: {allowed.why}"
    assert farthest > STILL, f"{said}: cured, so take ({kind!r}, {part!r}) out of STRUCTURE"


def test_the_exceptions_are_kinds_the_test_runs():
    run = {(p.values[0], p.values[1]) for p in cases()}
    assert set(STRUCTURE) <= run
