"""``outlier_threshold`` and ``outlier_features`` on a bank.

A row far from the rows before it is learned at a share of its weight:
``min(1, L²/e²)`` for its residual from the model's own prediction, and the
same for each feature's distance from its usual value
(``crates/rheon-core/src/outlier.rs`` has the equations, held to exact
rationals by ``test_second_opinion_outlier.py``). Here the bank's use of it:

- an oracle: the factors taken in plain Python from the definition, and a bank
  **without** the option fed the reduced weights one row a call, against one
  bank with the option fed one chunk;
- the contracts every option is held to, on every kind that takes a part:
  no prediction uses a target early, any chunks give the same output, and a
  delay, a group, a session, a reset, a copy and a saved state change nothing
  they should not;
- which kind takes which part, each in one list, and why the others do not.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
import re
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from test_times_contract import (
    GAP_CAP,
    KINDS,
    NO_DELAY,
    NO_LABEL_CLOCK,
    D,
    delayed,
    fit,
    frame,
    t1,
    unnest,
)
from test_times_contract import (
    full as fullest,
)

TIER = "mixed"

#: The kinds that take each part, in their plain form. ``sgd`` and ``ftrl``
#: with their losses, ``kalman`` and ``glm`` with their families and links,
#: ``ordinal`` with its link, and the wrappers with their bases move between
#: them (``FORMS``, ``REFUSED``). ``glm`` is here in a family that takes the
#: option (``TAKEN_AS``), which its default, the Poisson, does not.
BOTH = {
    "ewridge", "rls", "lasso", "kalman", "sgd", "pa", "krls", "knn_regressor", "isotonic",
    "hoeffding_tree_regressor", "hat_regressor", "sgt_regressor", "amrules",
    "arf_regressor", "expectile", "tobit", "fm", "holt", "ar", "sarima", "vector_ar",
    "dynamic_factor",
}  # fmt: skip
FEATURES = {
    "huber", "quantile", "ftrl", "glm", "ew_class", "multinomial", "ordinal", "knn_classifier",
    "hoeffding_tree_classifier", "hat_classifier", "sgt_classifier", "arf_classifier",
}  # fmt: skip
NEITHER = {
    "amf_regressor",
    "amf_classifier",
    "ew_cov",
    "ewm_moments",
    "pca",
    "corrchange",
    "dependence",
    "spectral",
    "marginal",
    "dist_fit",
    "tdigest",
    "ddsketch",
    "garch",
    "dcc",
    "deco",
    "realized",
    "power_variation",
    "rcov",
    "kmeans",
    "micro",
    "gmm",
    "half_space_trees",
    "random_cut_forest",
    "bocpd",
    "seqtest",
    "hmm",
    "hawkes",
    "bandit",
    "audit",
}
#: The wrappers take their base's parts; the registry's bases are trees.
FEATURES |= {"online_bagging_classifier", "online_boosting_classifier"}
BOTH |= {"online_bagging_regressor"}  # fmt: skip
#: Kinds that take the features' part and are fitted to none here.
NO_FEATURES = {"holt", "ar", "sarima", "vector_ar", "dynamic_factor"}

#: The model keys of a kind whose plain form refuses the option.
TAKEN_AS: dict[str, dict[str, Any]] = {"glm": {"family": "negative_binomial", "alpha": 0.5}}

ESSENTIAL = ("ewridge", "kalman")


def full(kind: str) -> dict:
    """The kind's fullest spec, in a form that takes the option if one does."""
    spec = fullest(kind)
    return {**spec, "model": {**spec["model"], **TAKEN_AS.get(kind, {})}}


def on(spec: dict, c: float = 5.0, **more: Any) -> dict:
    """``spec`` with the option."""
    return {**spec, "outlier_threshold": c, **more}


def _param(kind: str):
    if kind in ESSENTIAL:
        return kind
    return pytest.param(kind, marks=pytest.mark.extended(reason="the contracts past two kinds"))


TAKES = sorted(BOTH | FEATURES)
EVERY = [_param(k) for k in TAKES]


def wild(df: pl.DataFrame, kind: str) -> pl.DataFrame:
    """``df`` with a wild value every 23 rows, by turns a target and a
    feature, from row 30 on; a kind whose targets are classes or counts keeps
    those."""
    i = pl.int_range(pl.len())
    far = (i >= 30) & (i % 23 == 7)
    size = pl.when(i % 2 == 0).then(1e4).otherwise(-1e4)
    first = far & (i % 46 < 23)
    cols = [pl.when(first).then(pl.col("x0") + size).otherwise(pl.col("x0")).alias("x0")]
    if kind not in FEATURES:
        cols += [
            pl.when(far & ~first).then(pl.col(y) + size).otherwise(pl.col(y)).alias(y)
            for y in ("y", "z")
        ]
    return df.with_columns(cols)


def summary(bank: rp.ModelBank) -> dict[str, Any]:
    """The option's four counts, over the bank's groups."""
    s = bank.summary().select(pl.col("^outlier_.*$").sum())
    null = bank.summary().select(pl.col("^outlier_.*$").is_null().all())
    return {c: None if null[c][0] else s[c][0] for c in s.columns}


def quiet_bank(specs: list[dict], **kw: Any) -> rp.ModelBank:
    return rp.ModelBank(specs, threads=1, **kw)


# ---------------------------------------------------------------------------
# Which kind takes which part


def test_every_kind_is_in_one_list():
    lists = [BOTH, FEATURES, NEITHER]
    assert sum(map(len, lists)) == len(set().union(*lists)), "a kind in two lists"
    assert set().union(*lists) == set(KINDS)


@pytest.mark.parametrize("kind", KINDS)
def test_a_kind_takes_the_parts_of_its_list(kind):
    """The parts a kind applies are the ones ``summary()`` counts; a part it
    does not take is refused with its reason, once it alone is asked for."""
    spec = full(kind)
    if kind in NEITHER:
        with pytest.raises(ValueError, match=rf"outlier_threshold does not apply to {kind}, since"):
            quiet_bank([{**spec, "outlier_threshold": 5.0}])
        return
    bank = quiet_bank([on(spec)])
    fit_warned(bank, wild(frame(kind), kind))
    got = summary(bank)
    has_features = bool(spec.get("features"))
    assert (got["outlier_rows_feature"] is not None) == has_features
    assert (got["outlier_rows_target"] is not None) == (kind not in FEATURES)
    alone = {**spec, "outlier_threshold": 5.0, "outlier_features": False}
    if kind in FEATURES:
        with pytest.raises(
            ValueError, match="outlier_features=False leaves outlier_threshold only"
        ):
            quiet_bank([alone])
    else:
        quiet_bank([alone])


def fit_warned(bank: rp.ModelBank, df: pl.DataFrame) -> pl.DataFrame:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bank.fit_predict(df)


EKF: dict[str, Any] = {"q": [1e-4, 1e-4], "filter": "ekf"}

#: Forms of a kind that take other parts than its plain one, and why.
FORMS = {
    "sgd huber": (rp.spec.sgd, {"learning_rate": 0.01, "loss": "huber"}, "loss already bounds"),
    "sgd logistic": (rp.spec.sgd, {"learning_rate": 0.01, "loss": "logistic"}, "a class has no"),
    "sgd poisson": (rp.spec.sgd, {"learning_rate": 0.01, "loss": "poisson"}, "with their mean"),
    "kalman binomial": (rp.spec.kalman, {"family": "binomial", **EKF}, "a class has no"),
    "glm binomial": (rp.spec.glm, {"family": "binomial"}, "a class has no"),
    "glm negative_binomial": (
        rp.spec.glm,
        {"family": "negative_binomial", "alpha": 0.5},
        "with their mean",
    ),
}


@pytest.mark.parametrize("form", FORMS)
def test_a_loss_or_a_family_decides_the_target(form):
    builder, kw, why = FORMS[form]
    common = {"targets": ["y"], "features": ["x0"], "half_life": 50.0, "outlier_threshold": 5.0}
    builder("m", **common, **kw)
    with pytest.raises(ValueError, match=re.escape(why)):
        builder("m", **common, **kw, outlier_features=False)


EXPONENTIAL = "moves the predicted mean exponentially, up or down"
EDGE = "takes the predicted mean to the edge of its range"
BINOMIALS = 'set a family that takes it: "binomial" or "negative_binomial"'
GAUSSIAN = 'set a family that takes it: "gaussian" or "binomial"'
#: Forms refused where another form of the kind takes the option: the words
#: that name the form, the reason, and the forms that take it.
REFUSED: dict[str, tuple[str, dict[str, Any], str, str, str]] = {
    "glm": ("glm", {}, 'family="poisson"', EXPONENTIAL, BINOMIALS),
    "glm poisson": ("glm", {"family": "poisson"}, 'family="poisson"', EXPONENTIAL, BINOMIALS),
    "glm gamma": ("glm", {"family": "gamma"}, 'family="gamma"', EXPONENTIAL, BINOMIALS),
    "glm inverse_gaussian": (
        "glm", {"family": "inverse_gaussian"}, 'family="inverse_gaussian"', EXPONENTIAL, BINOMIALS,
    ),
    **{
        f"glm tweedie {p}": (
            "glm", {"family": "tweedie", "var_power": p}, 'family="tweedie"',
            EXPONENTIAL, BINOMIALS,
        )
        for p in (1.2, 1.9, 2.1, 3.0)
    },
    "glm poisson sqrt": (
        "glm", {"family": "poisson", "link": "sqrt"}, 'family="poisson"', EDGE, BINOMIALS,
    ),
    "glm gamma inverse": (
        "glm", {"family": "gamma", "link": "inverse"}, 'family="gamma"', EDGE, BINOMIALS,
    ),
    "glm binomial identity": (
        "glm", {"family": "binomial", "link": "identity"}, 'link="identity"', EDGE,
        'set a link that takes it: "logit", "probit" or "cloglog"',
    ),
    "glm negative_binomial identity": (
        "glm", {"family": "negative_binomial", "alpha": 0.5, "link": "identity"},
        'link="identity"', EDGE, 'set a link that takes it: "log"',
    ),
    "kalman poisson": (
        "kalman", {"family": "poisson", **EKF}, 'family="poisson"', EXPONENTIAL, GAUSSIAN,
    ),
    "kalman gamma": (
        "kalman", {"family": "gamma", **EKF}, 'family="gamma"', EXPONENTIAL, GAUSSIAN,
    ),
    "kalman gamma inverse": (
        "kalman", {"family": "gamma", "link": "inverse", **EKF}, 'family="gamma"', EDGE, GAUSSIAN,
    ),
    **{
        f"kalman tweedie {p}": (
            "kalman", {"family": "tweedie", "var_power": p, **EKF}, 'family="tweedie"',
            EXPONENTIAL, GAUSSIAN,
        )
        for p in (1.5, 3.0)
    },
    "ordinal cloglog": (
        "ordinal", {"link": "cloglog"}, 'link="cloglog"', "pulls on the fit exponentially",
        'set a link that takes it: "logit" or "probit"',
    ),
}  # fmt: skip


def refusal(kind: str, kw: dict[str, Any]) -> str:
    """What the option is refused with, over a spec that is taken without it."""
    fit: dict[str, Any] = {"features": ["x0"], "half_life": 50.0, **kw}
    if kind == "ordinal":
        fit |= {"label": "y", "classes": ["a", "b", "c"]}
    else:
        fit["targets"] = ["y"]
    builder = getattr(rp.spec, kind)
    quiet_bank([builder("m", **fit)])
    with pytest.raises(ValueError, match="outlier_threshold") as e:
        quiet_bank([builder("m", **fit, outlier_threshold=5.0)])
    return str(e.value)


@pytest.mark.parametrize("form", REFUSED)
def test_a_family_or_a_link_the_option_does_not_protect_is_refused(form):
    """The message names the form, why, and which forms take the option."""
    kind, kw, word, why, takes = REFUSED[form]
    said = refusal(kind, kw)
    assert f"does not apply to {kind} with {word}, since" in said
    assert why in said and takes in said, said


@pytest.mark.parametrize(
    ("kind", "why"),
    [
        ("amf_regressor", "the first row in a cell sets the cell's prediction"),
        ("amf_classifier", "a class has no distance from its prediction to judge, and less weight"),
    ],
)
def test_the_mondrian_forests_say_why_they_refuse(kind, why):
    with pytest.raises(ValueError, match=why):
        quiet_bank([{**full(kind), "outlier_threshold": 5.0}])


def test_a_wrapper_of_a_refused_family_names_its_base():
    base = rp.spec.glm("m", targets=["y"], features=["x0"], half_life=50.0)
    with pytest.raises(
        ValueError, match='does not apply to online_bagging_regressor of glm with family="poisson"'
    ):
        quiet_bank([{**rp.spec.online_bagging(base), "outlier_threshold": 5.0}])


def test_a_wrapper_takes_its_bases_parts():
    base = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1"], half_life=50.0)
    bag = {**rp.spec.online_bagging(base), "outlier_threshold": 5.0}
    df = wild(frame("ewridge"), "ewridge")
    bank = quiet_bank([bag])
    fit_warned(bank, df)
    got = summary(bank)
    assert got["outlier_rows_feature"] > 0 and got["outlier_rows_target"] > 0


@pytest.mark.parametrize("bad", [1.0, 0.0, -3.0, math.inf, math.nan])
def test_a_threshold_is_finite_and_above_one(bad):
    with pytest.raises(ValueError, match="outlier_threshold"):
        rp.spec.ewridge("m", targets=["y"], features=["x0"], half_life=9.0, outlier_threshold=bad)


def test_the_switch_needs_the_threshold():
    with pytest.raises(ValueError, match="outlier_features applies only when outlier_threshold"):
        rp.spec.ewridge("m", targets=["y"], features=["x0"], outlier_features=False)


# ---------------------------------------------------------------------------
# The oracle: the factors from the definition, and a bank without the option


def cut2(c: float, nu: float) -> float:
    a = (c * (8 * nu + 3) / (8 * nu + 1)) ** 2 / nu
    return nu * math.expm1(a) if a < 700 else math.inf


def near(a: float, b: float) -> bool:
    return abs(a - b) <= 8 * np.finfo(float).eps * max(abs(a), abs(b))


class Column:
    """The rows one column has been taught, each at its weight now: every sum
    is taken again over all of them on every row."""

    def __init__(self) -> None:
        self.w = np.empty(0)
        self.taken = np.empty(0)
        self.value = 0.0
        self.net = 0.0
        #: A target's: the weight, as given, of each row that had it.
        self.given = np.empty(0)

    def age(self, lam: float) -> None:
        self.w, self.given = self.w * lam, self.given * lam
        self.net *= lam

    def count(self) -> float:
        return self.w.sum() ** 2 / (self.w**2).sum() if self.w.size else 0.0

    def still(self) -> bool:
        return self.net > self.w.sum() / 2

    def add(self, w: float, taken: float, x: float) -> None:
        self.w, self.taken = np.append(self.w, w), np.append(self.taken, taken)
        if near(x, self.value):
            self.net += w
        elif self.net > w:
            self.net -= w
        else:
            self.value, self.net = x, w - self.net

    def residual(self, c: float, y: float, p: float, w: float) -> float:
        if not math.isfinite(y):
            return 1.0
        # The row counts for its weight times that of the rows before it.
        counts = w * self.given.sum()
        self.given = np.append(self.given, w)
        if not math.isfinite(p):
            return 1.0
        e2, limit = (y - p) ** 2, math.inf
        scale = np.average(self.taken, weights=self.w) if self.w.size else 0.0
        if scale > 0 and not self.still():
            limit = cut2(c, self.count()) * scale
        far = e2 > limit and not near(y, p)
        if counts > 0:
            self.add(counts, limit if far else e2, y)
        return limit / e2 if far else 1.0

    def distance(self, c: float, x: float, w: float) -> float:
        m = np.average(self.taken, weights=self.w) if self.w.size else 0.0
        v = np.average((self.taken - m) ** 2, weights=self.w) if self.w.size else 0.0
        n, d, limit = self.count(), x - m, math.inf
        if v > 0 and n > 1 and not self.still():
            limit = cut2(c, n - 1) * v * (n + 1) / (n - 1)
        far = d * d > limit and not near(x, m)
        self.add(w, m + math.copysign(math.sqrt(limit), d) if far else x, x)
        return limit / d**2 if far else 1.0


class Score:
    """One prediction's squared residuals, each at the weight its row was
    learned at, aged since."""

    def __init__(self) -> None:
        self.w, self.e2 = np.empty(0), np.empty(0)

    def take(self, y: float | None, p: float | None, w: float, lam: float) -> None:
        self.w = self.w * lam
        if y is not None and p is not None:
            self.w, self.e2 = np.append(self.w, w), np.append(self.e2, (y - p) ** 2)


def slots_of(p: dict[str, Any], name: str) -> list[str]:
    """The predictions of one target, in order."""
    return [f for f in p if f == name or f.startswith(name + "__")]


def leader_of(slots: list[tuple[Score, float | None]]) -> float:
    """The prediction with the least mean square so far, of those there are."""
    there = [(s, p) for s, p in slots if p is not None]
    known = [(np.average(s.e2, weights=s.w), p) for s, p in there if s.w.size]
    if known:
        return min(known, key=lambda k: k[0])[1]
    return there[0][1] if there else math.nan


CLOCK = {"clock": "t", "gap_cap": GAP_CAP}

ORACLE = {
    "ewridge": lambda **k: rp.spec.ewridge("m", ridge=1e-3, **k),
    "ewridge standardized": lambda **k: rp.spec.ewridge("m", standardize=True, **k),
    "rls": lambda **k: rp.spec.rls("m", **k),
    "kalman": lambda **k: rp.spec.kalman("m", coef_half_life=80.0, **k),
    "sgd": lambda **k: rp.spec.sgd("m", learning_rate=0.05, **k),
    "huber": lambda **k: rp.spec.huber("m", **k),
    "ridges": lambda **k: rp.spec.ewridge("m", ridge=[1e-3, 1.0, 100.0], **k),
    "sets": lambda **k: rp.spec.ewridge(
        "m", ridge=[1e-3, 1.0], feature_sets={"b": ["x0"], "a": ["x0", "x1"]}, **k
    ),
    "path": lambda **k: rp.spec.lasso("m", penalties=[0.5, 0.01], **k),
}


# The option judges a row by the prediction the gates would withhold; without
# them every prediction there is is written, and both sides read the same.
def by_hand(
    spec: dict, df: pl.DataFrame, c: float, half_life: float
) -> tuple[pl.DataFrame, np.ndarray]:
    """What a bank of ``spec`` without the option writes when each row is
    handed to it at the weight the definition gives, and those factors."""
    bank = quiet_bank([spec])
    kind = spec["model"]["type"]
    targets, features = spec["targets"], spec["features"]
    ranges = {name: Column() for name in [*targets, *features]}
    scores: dict[str, Score] = {}
    out, factors, last = [], [], None
    for i in range(df.height):
        row = df[i]
        w, now = row["w"][0], row["t"][0]
        f = 1.0
        if w > 0:
            # A copy's read of the row: before the first row too, where a bank
            # that has learned nothing predicts nothing.
            p = fields(copy.deepcopy(bank).fit_predict(row))
            lam = 1.0 if last is None else 0.5 ** (min(now - last, GAP_CAP) / half_life)
            last = now
            for col in ranges.values():
                col.age(lam)
            g = min(ranges[x].distance(c, row[x][0], w) for x in features)
            if kind not in FEATURES:
                at = []
                for y in targets:
                    slots = slots_of(p, f"pred_{y}")
                    lead = leader_of([(scores.setdefault(n, Score()), p[n]) for n in slots])
                    value = math.nan if row[y][0] is None else row[y][0]
                    at.append(ranges[y].residual(c, value, lead, w))
                f = min(at)
            f *= g
            for y in targets if scores else ():
                for name in slots_of(p, f"pred_{y}"):
                    scores[name].take(row[y][0], p[name], w * f, lam)
        out.append(bank.fit_predict(row.with_columns(w=pl.lit(w * f))))
        factors.append(f)
    return pl.concat(out), np.array(factors)


def fields(out: pl.DataFrame) -> dict[str, Any]:
    return out.select("m").unnest("m").row(0, named=True)


def oracle_frame(n: int = 260) -> pl.DataFrame:
    r = np.random.default_rng(976)
    df = wild(frame("ewridge", n), "ewridge")
    weights = np.where(r.random(n) < 0.08, 0.0, r.choice([0.25, 1.0, 1.0, 3.0], n))
    gone = pl.Series(r.random(n) < 0.06)
    return df.with_columns(w=pl.Series(weights), y=pl.when(gone).then(None).otherwise(pl.col("y")))


@pytest.mark.parametrize("c", [2.0, 5.0])
@pytest.mark.parametrize("model", ORACLE)
def test_the_fit_is_the_fit_at_the_weights_of_the_definition(model, c):
    """One chunk with the option against one row a call without it, at the
    weights the definition gives: every prediction, and the weight they are
    read from. The factors are good to some hundred roundings, and a wild row
    takes a prediction's digits with it, so the bound is on each field against
    the clean stream's spread of 1."""
    half_life = 40.0
    df = oracle_frame()
    common = {
        "targets": ["y", "z"], "features": ["x0", "x1"], "half_life": half_life,
        "clock": "t", "gap_cap": GAP_CAP, "weight": "w", "min_weight": 0.0,
    }  # fmt: skip
    if model not in ("sgd", "huber"):
        common["max_error_inflation"] = math.inf
    spec = ORACLE[model](**common)
    want, factors = by_hand(spec, df, c, half_life)
    bank = quiet_bank([{**spec, "outlier_threshold": c}])
    got, want = unnest(bank.fit_predict(df)), unnest(want)
    assert (factors < 1e-3).sum() >= 4 and (factors == 1).sum() > 100
    compared = [n for n in got.columns if n.startswith("pred_")]
    assert len(compared) >= 2
    for name in (*compared, "weight_sum"):
        assert got[name].is_null().equals(want[name].is_null()), name
        gap = (got[name] - want[name]).abs().fill_null(0.0)
        assert (gap <= 1e-8 * (1.0 + want[name].abs().fill_null(0.0))).all(), (name, gap.max())
    counted = summary(bank)
    assert counted["outlier_rows_feature"] >= 5
    given = df["w"].to_numpy()
    lost = counted["outlier_weight_feature"] + (counted["outlier_weight_target"] or 0.0)
    assert lost == pytest.approx((given * (1 - factors)).sum(), rel=1e-9)


@pytest.mark.parametrize("model", ["ewridge", "rls", "kalman"])
def test_a_withheld_prediction_still_judges_its_row(model):
    """A row is judged by the prediction the model makes of it, whether or not
    a gate withholds it: closing the gates moves no factor."""
    df = oracle_frame()
    common = {"targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "weight": "w", **CLOCK}
    counts = []
    for gates in ({"min_weight": 0.0, "max_error_inflation": math.inf}, {}, {"min_weight": 1e9}):
        bank = quiet_bank([{**ORACLE[model](**common, **gates), "outlier_threshold": 3.0}])
        out = unnest(fit_warned(bank, df))
        counts.append(summary(bank))
    assert out["pred_y"].null_count() == df.height
    assert counts[0]["outlier_rows_target"] >= 4
    for other in counts[1:]:
        assert other == pytest.approx(counts[0], rel=1e-9)


@pytest.mark.parametrize("model", ["ewridge", "lasso", "expectile"])
def test_a_late_row_is_judged_in_a_window_that_lost_rows(model):
    """A gap leaves three rows in the window, fewer than ``min_weight``, when a
    wild row's label comes: the row is learned at the weight its distance from
    their line leaves it, whether or not ``min_weight`` withholds what they
    predict. Each row is learned just before the next one is predicted, so it
    is judged in the window at the next row's time."""
    n, far, window, c = 75, 57, 30.0, 3.0
    i = np.arange(n)
    t = i + np.where(i <= far, 0.0, 25.0)
    a = (i * i * 5 % 17) / 8.0 - 1.0
    y = 1.0 + 2.0 * a + 0.02 * (i * 7 % 11 - 5.0)
    y[far] += 20.0
    df = pl.DataFrame({"t": t, "k": np.where(i == far, 81.0, t), "a": a, "y": y})
    kw: dict[str, Any] = {
        "targets": ["y"], "features": ["a"], "window_size": window, "half_life": math.inf,
        "clock": "t", "gap_cap": 100.0, "label_clock": "k",
    }  # fmt: skip
    build = {
        "ewridge": lambda **g: rp.spec.ewridge("m", ridge=1e-12, max_error_inflation=math.inf, **g),
        "lasso": lambda **g: rp.spec.lasso("m", penalties=[0.0], max_error_inflation=math.inf, **g),
        "expectile": lambda **g: rp.spec.expectile("m", expectile=0.5, **g),
    }[model]

    # By hand: each row's residual from the line through the rows of its window,
    # the first from the one row before it, then the rule's own scale of them.
    scale, factor = Column(), 1.0
    for j in range(far + 1):
        inside = np.flatnonzero((i < j) & (t > t[j + 1] - window))
        line = np.polyfit(a[inside], y[inside], min(len(inside) - 1, 1)) if len(inside) else None
        p = math.nan if line is None else np.polyval(line, a[j])
        # The decay of the window's Kish size.
        scale.age(math.exp(-2.0 / window))
        factor = scale.residual(c, y[j], p, 1.0)
        assert (factor < 1.0) == (j == far)
    assert len(inside) == 3 and factor < 1e-3

    runs = []
    for floor in (0.0, 10.0):
        bank = quiet_bank([on(build(min_weight=floor, **kw), c, outlier_features=False)])
        out = unnest(fit_warned(bank, df))
        assert out["weight_sum"][far + 1] - 3.0 == pytest.approx(factor, rel=2e-5)
        runs.append((out, summary(bank)["outlier_rows_target"]))
    (open_, seen), (shut, seen_shut) = runs
    assert seen == seen_shut
    assert open_["weight_sum"].equals(shut["weight_sum"])
    name = preds(shut)[0]
    assert shut[name][far + 1] is None
    both = shut[name].is_not_null() & (pl.int_range(n, eager=True) > far)
    assert both.sum() >= 5
    assert open_[name].filter(both).equals(shut[name].filter(both))


def test_each_half_life_judges_by_its_own_ranges():
    """A grid of half-lives is a fit each, so its instances are the specs
    fitted alone."""
    df = wild(frame("ewridge"), "ewridge")
    common = {"targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": GAP_CAP}
    grid = on(rp.spec.ewridge("m", half_life=[10.0, 80.0], **common), 3.0)
    both = unnest(fit([grid], df))
    for h in (10.0, 80.0):
        alone = unnest(fit([on(rp.spec.ewridge("m", half_life=h, **common), 3.0)], df))
        name = next(c for c in both.columns if c.startswith("pred_y") and f"{h:g}" in c)
        assert both[name].equals(alone["pred_y"], null_equal=True, check_names=False), h


# ---------------------------------------------------------------------------
# The contracts, on every kind that takes a part


@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
@pytest.mark.parametrize("kind", EVERY)
def test_no_field_uses_an_unknown_target(kind, delay):
    """T1 of the times contract with rows being capped: a target that is not
    known by a cut moves nothing at or before it."""
    if kind in (NO_LABEL_CLOCK if delay == "label_clock" else NO_DELAY) and delay != "none":
        return
    spec = on(delayed(full(kind), delay), 1.5)
    assert t1(spec, wild(frame(kind), kind), delay) == {}


@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
@pytest.mark.parametrize("kind", EVERY)
def test_any_chunks_give_the_same_output(kind, delay):
    if kind in (NO_LABEL_CLOCK if delay == "label_clock" else NO_DELAY) and delay != "none":
        return
    df = wild(frame(kind), kind)
    spec = on(delayed(full(kind), delay), 1.5, group="g")
    if rp.spec.coef_fields(spec).height:
        # At a cadence: by default they are written at a chunk's end.
        spec["coef_every"] = 5
    whole = quiet_bank([spec])
    want = fit_warned(whole, df)
    assert sum(v or 0 for k, v in summary(whole).items() if "rows" in k) > 0, "nothing was capped"
    for size in (1, 7):
        bank = quiet_bank([spec])
        got = pl.concat([fit_warned(bank, part) for part in df.iter_slices(size)])
        assert got.equals(want), size
        assert summary(bank) == summary(whole), size


@pytest.mark.parametrize("kind", EVERY)
def test_a_saved_bank_a_copy_and_a_pickle_go_on_as_one(kind):
    df = wild(frame(kind), kind)
    spec = on(full(kind), 2.0)
    bank = quiet_bank([spec])
    fit_warned(bank, df[:150])
    twins = [
        rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec]),
        rp.ModelBank.load_bytes(bank.save_bytes()),
        copy.deepcopy(bank),
        pickle.loads(pickle.dumps(bank)),
    ]
    want = fit_warned(bank, df[150:])
    for i, twin in enumerate(twins):
        assert fit_warned(twin, df[150:]).equals(want), i
        assert summary(twin) == summary(bank), i


# ---------------------------------------------------------------------------
# The scale against the residuals the fit makes


def linear(n: int, k: int, level: float, seed: int) -> pl.DataFrame:
    """A line in ``k`` features at a level, its noise of spread 1."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, k))
    y = level + x @ (r.normal(size=k) / math.sqrt(k)) + r.normal(size=n)
    return pl.DataFrame({f"x{i}": x[:, i] for i in range(k)} | {"y": y})


def on_target(kind: str, k: int, c: float, half_life: float, **kw: Any) -> dict:
    """The kind with its target judged and its features not."""
    common: dict[str, Any] = {"targets": ["y"], "features": [f"x{i}" for i in range(k)]}
    return getattr(rp.spec, kind)(
        "m",
        half_life=half_life,
        outlier_threshold=c,
        outlier_features=False,
        min_weight=0.0,
        **common,
        **kw,
    )


def target_limit(bank: rp.ModelBank, c: float) -> float:
    """The limit the next residual meets, from the saved state."""

    def found(at: Any) -> Any:
        if isinstance(at, dict) and at.get("outliers"):
            return at["outliers"][0]["targets"][0]
        inner = at.values() if isinstance(at, dict) else at if isinstance(at, list) else ()
        return next((f for f in map(found, inner) if f), None)

    t = found(json.loads(bank.write_json()))
    if not t["weight_sq"] or t["majority_net"] > t["weight"] / 2:
        return math.inf
    return math.sqrt(cut2(c, t["weight"] ** 2 / t["weight_sq"]) * t["scale_sq"])


#: The limit over the spread of the residuals of the last half of the rows, at
#: rows 100, 1000 and 3000: 3 where the scale is of the fit as it now is. With
#: every residual at its row's own weight ``sgd``'s were 27, 9.9 and 6.1 at a
#: level of 100 and 2,600, 940 and 530 at 1e4, and ``rls``'s 18, 8.0 and 5.2.
WARM_UP = {
    "sgd at a level of 100": ("sgd", 10, 100.0, (4.0, 3.2, 3.1)),
    "sgd at a level of 1e4": ("sgd", 10, 1e4, (4.0, 3.2, 3.1)),
    "rls of 30 features": ("rls", 30, 0.0, (25.0, 4.5, 3.3)),
}


@pytest.mark.parametrize("case", WARM_UP)
def test_the_residuals_of_a_fit_that_has_not_arrived_leave_the_scale(case):
    """The first residuals measure how far the fit still is from the data. No
    half-life ages them here, and the limit follows the fit all the same."""
    kind, k, level, bounds = WARM_UP[case]
    ratios = []
    for seed in range(5):
        df, bank = linear(3000, k, level, seed), quiet_bank([on_target(kind, k, 3.0, math.inf)])
        resid, at, row = np.empty(0), 0, []
        for n in (100, 1000, 3000):
            out = unnest(bank.fit_predict(df[at:n]))
            resid, at = np.append(resid, out["resid_y"].to_numpy()), n
            recent = resid[n // 2 :]
            row.append(target_limit(bank, 3.0) / math.sqrt(np.nanmean(recent**2)))
        ratios.append(row)
    for ratio, bound in zip(np.median(ratios, axis=0), bounds, strict=True):
        assert 2.8 < ratio < bound


SETTLED = {
    "ewridge": {},
    "rls": {},
    "kalman": {"coef_half_life": 1000.0},
    "sgd": {},
}


@pytest.mark.parametrize("half_life", [math.inf, 100.0])
@pytest.mark.parametrize("kind", SETTLED)
def test_clean_rows_are_capped_as_often_as_three_spreads_are_passed(kind, half_life):
    """A normal passes 3 spreads on 2.7e-3 of the rows: over 36,000 rows, with
    four standard errors either side."""
    capped = 0
    for seed in range(12):
        df = linear(3300, 5, 0.0, seed)
        bank = quiet_bank([on_target(kind, 5, 3.0, half_life, **SETTLED[kind])])
        bank.fit_predict(df[:300])
        before = summary(bank)["outlier_rows_target"]
        bank.fit_predict(df[300:])
        capped += summary(bank)["outlier_rows_target"] - before
    assert 1.6e-3 < capped / 36_000 < 3.9e-3


@pytest.mark.parametrize("half_life", [math.inf, 100.0])
@pytest.mark.parametrize("kind", SETTLED)
def test_a_wild_target_late_in_a_stream_moves_nothing(kind, half_life):
    df = linear(1100, 5, 0.0, 1)
    far = df.with_columns(
        y=pl.col("y") + pl.when(pl.int_range(pl.len()) == 800).then(1e6).otherwise(0)
    )
    spec = on_target(kind, 5, 5.0, half_life, **SETTLED[kind])
    a, b = (unnest(fit([spec], d))["pred_y"].to_numpy()[801:] for d in (df, far))
    assert math.sqrt(np.mean((a - b) ** 2)) < 0.03


#: Memories (``half_life / ln 2`` rows) until the predictions are within a
#: tenth of a new level, 1e4 and 1e6 spreads away.
BELIEVED = {2.0: (5.0, 7.6), 3.0: (3.0, 3.7), 5.0: (2.6, 2.7)}


@pytest.mark.parametrize("size", [0, 1], ids=["1e4", "1e6"])
@pytest.mark.parametrize("c", BELIEVED)
@pytest.mark.parametrize("kind", ["ewridge", "rls", "sgd"])
def test_a_new_level_is_believed_within_a_few_memories(kind, c, size):
    """The rows of a new level are capped at first and still teach the scale,
    at their weight as given: counted by the weight they were learned at,
    a shift of 1e6 took 17 memories at ``c = 2`` and 8 at ``c = 3``."""
    memory = 50.0 / math.log(2.0)
    warm, shift = int(8 * memory), (1e4, 1e6)[size]
    waits = []
    for seed in range(3):
        df = linear(warm + int(10 * memory), 3, 0.0, seed)
        df = df.with_columns(
            y=pl.col("y") + pl.when(pl.int_range(pl.len()) >= warm).then(shift).otherwise(0)
        )
        pred = unnest(fit([on_target(kind, 3, c, 50.0)], df))["pred_y"].to_numpy()[warm:]
        there = np.abs(pred - shift) < 0.1 * shift
        assert there.any()
        waits.append(np.argmax(there) / memory)
    assert np.median(waits) < BELIEVED[c][size]


# ---------------------------------------------------------------------------
# What the option does beside the rest of a spec


def line(name: str = "m", **kw: Any) -> dict:
    common: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"], "half_life": 60.0}
    return rp.spec.ewridge(name, **{**common, "outlier_threshold": 5.0, **kw})


def test_the_option_off_is_the_library_without_it():
    df = wild(frame("ewridge"), "ewridge")
    plain = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1"], half_life=60.0)
    off = line(outlier_threshold=None)
    assert plain == off
    bank = quiet_bank([off])
    bank.fit_predict(df)
    assert set(summary(bank).values()) == {None}
    assert "outlier" not in str(bank.specs)


def test_a_wild_row_leaves_the_fit_and_its_own_prediction_stands():
    """The wild value is still predicted from, as it is given; the rows after
    it are predicted as without it."""
    df = frame("ewridge")
    far = df.with_columns(
        x0=pl.when(pl.int_range(pl.len()) == 100).then(1e6).otherwise(pl.col("x0")),
        y=pl.when(pl.int_range(pl.len()) == 150).then(-1e6).otherwise(pl.col("y")),
    )
    clean, got = unnest(fit([line()], df)), unnest(fit([line()], far))
    without = unnest(fit([line(outlier_threshold=None)], far))
    assert abs(got["pred_y"][100]) > 1e5
    after = np.r_[101:150, 151:240]
    gap = (got["pred_y"] - clean["pred_y"]).abs().to_numpy()[after]
    assert gap.max() < 0.15
    assert (without["pred_y"] - clean["pred_y"]).abs().to_numpy()[after].max() > 1e3


@pytest.mark.parametrize("model", ["ewridge", "rls", "kalman"])
def test_an_embargo_judges_a_row_when_it_is_learned(model):
    """A held row is judged by the model as it stands when the row is
    released, which under one delay is the model that has learned every row
    before it: so the factors are those without the delay, and a row's
    prediction is that of a bank fed the rows known by then."""
    df = wild(frame("ewridge"), "ewridge").sort("t")
    kw = {"coef_half_life": 80.0} if model == "kalman" else {}
    build = getattr(rp.spec, model)

    def spec(**more):
        common = {"targets": ["y"], "features": ["x0", "x1"], "half_life": 60.0, "min_weight": 0.0}
        return build("m", **common, **CLOCK, **kw, outlier_threshold=3.0, **more)

    held = unnest(fit([spec(embargo=D)], df))["pred_y"]
    for s in (60, 111, 200, 239):
        bank = quiet_bank([spec()])
        bank.fit_predict(df.filter(pl.col("t") + D <= df["t"][s]))
        want = fields(bank.predict(df[s]))["pred_y"]
        assert held[s] == pytest.approx(want, rel=1e-9, abs=1e-9), s


def test_a_wild_label_that_comes_late_is_capped():
    """Out of order, long after its row: at its own weight it would move the
    fit; judged when it is learned it does not."""
    df = frame("ewridge")
    late = df.with_columns(
        lt=pl.when(pl.int_range(pl.len()) == 100).then(pl.col("t") + 60.0).otherwise(pl.col("lt")),
    )
    wild_late = late.with_columns(
        y=pl.when(pl.int_range(pl.len()) == 100).then(1e6).otherwise(pl.col("y"))
    )
    specs = [line(label_clock="lt", **CLOCK, outlier_threshold=c) for c in (5.0, None)]
    (clean, got), (_, bare) = (
        [unnest(fit([s], d))["pred_y"].to_numpy() for d in (late, wild_late)] for s in specs
    )
    came = late["t"].to_numpy() >= late["lt"][100]
    assert came.sum() > 50
    assert np.array_equal(got[~came], clean[~came], equal_nan=True)
    assert np.abs(got - clean)[came].max() < 0.1
    assert np.abs(bare - clean)[came].max() > 1e3


def test_a_group_has_its_own_ranges():
    """A group's rows are judged by its own: each is the bank fed it alone,
    and a group of a scale a thousand times another's caps nothing."""
    df = frame("ewridge").with_columns(
        y=pl.when(pl.col("g") == "a").then(pl.col("y") * 1e3).otherwise(pl.col("y")),
        x0=pl.when(pl.col("g") == "a").then(pl.col("x0") * 1e3).otherwise(pl.col("x0")),
    )
    spec = line(group="g")
    bank = quiet_bank([spec])
    out = bank.fit_predict(df)
    assert summary(bank)["outlier_rows_feature"] == summary(bank)["outlier_rows_target"] == 0
    for g in ("a", "b"):
        mine = df["g"] == g
        assert out.filter(mine).equals(fit([spec], df.filter(mine)))


@pytest.mark.parametrize("model", ["ewridge", "rls"])
def test_a_reset_starts_the_ranges_again(model):
    """After a drift resets the fit, its ranges are a new stream's too, and
    the counts go on: the rows past the reset are read as a new bank reads
    them."""
    r = np.random.default_rng(1)
    n = 600
    x = r.normal(size=n)
    y = np.where(np.arange(n) < 300, 2.0 * x, 500.0 - 40.0 * x) + 0.1 * r.normal(size=n)
    y[100] = 1e7
    df = pl.DataFrame({"x0": x, "y": y})
    spec = getattr(rp.spec, model)(
        "m", targets=["y"], features=["x0"], half_life=200.0, emit_drift=True,
        drift_threshold=20.0, drift_action="reset", outlier_threshold=5.0,
    )  # fmt: skip
    bank = quiet_bank([spec])
    out = unnest(fit_warned(bank, df))
    resets = np.flatnonzero(out["drift_y"].fill_null(False).to_numpy())
    resets = resets[resets >= 300]
    assert resets.size, "the shift was not detected"
    last = resets[-1]
    fresh = unnest(fit_warned(quiet_bank([spec]), df[last + 1 :]))
    tail = out[last + 40 :]
    # The fit that started again on the row of the reset has one row more.
    gap = (tail["pred_y"] - fresh["pred_y"][39:]).abs().max()
    assert gap < 0.5, gap
    assert (tail["pred_y"] - pl.Series(y[last + 40 :])).abs().median() < 0.2
    assert summary(bank)["outlier_rows_target"] >= 1


def test_a_session_keeps_the_ranges_as_the_fit_is_kept():
    """A break in the clock ages a fit by ``gap_cap`` and keeps it, and the
    ranges it is judged by with it: one wild row just after is capped."""
    df = frame("ewridge").with_columns(day=(pl.int_range(pl.len()) // 60).cast(pl.String))
    wild_open = df.with_columns(
        y=pl.when(pl.int_range(pl.len()) % 60 == 0).then(1e6).otherwise(pl.col("y"))
    ).with_columns(y=pl.when(pl.int_range(pl.len()) == 0).then(0.0).otherwise(pl.col("y")))
    spec = line(session="day", session_gap=20.0, **CLOCK)
    clean, got = (unnest(fit([spec], d))["pred_y"].to_numpy() for d in (df, wild_open))
    inside = np.arange(df.height) > 70
    assert np.abs(got - clean)[inside].max() < 0.5


def test_prior_from_reads_a_parent_with_the_option():
    """A child shrunk to a parent, both with the option: a wild row reaches
    neither, whichever of them learns it first."""
    df = frame("ewridge")
    far = df.with_columns(y=pl.when(pl.int_range(pl.len()) == 120).then(1e6).otherwise(pl.col("y")))
    specs = [line("all"), line("m", group="g", prior_from="all", prior_weight=20.0)]
    clean, got = (unnest(fit(specs, d))["pred_y"].to_numpy() for d in (df, far))
    assert np.abs(got - clean)[121:].max() < 0.3
    bare = [{k: v for k, v in s.items() if k != "outlier_threshold"} for s in specs]
    assert np.abs(unnest(fit(bare, far))["pred_y"].to_numpy() - clean)[121:].max() > 100
    specs = [{**s, "coef_every": 5} for s in specs]
    one = fit(specs, far)
    bank = quiet_bank(specs)
    assert pl.concat([fit_warned(bank, p) for p in far.iter_slices(7)]).equals(one)


@pytest.mark.parametrize("window", [{"window_size": 50.0}, {"window_size": 50.0, "embargo": D}])
def test_a_windows_fit_is_a_fit_of_its_rows_at_their_reduced_weights(window):
    """Rows leave a window at the weight they came in with: a fit under a
    window is a new fit of the rows inside at those weights. On an even clock
    a row releases one held row, so each weight is read off the counts."""
    delay = int(window.get("embargo", 0.0))
    df = wild(frame("ewridge"), "ewridge").with_columns(
        w=pl.lit(1.0), t=pl.int_range(pl.len()).cast(pl.Float64)
    )
    kw = {"half_life": math.inf, "min_weight": 0.0, "weight": "w", **CLOCK}
    spec = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1"], ridge=1e-6, **window, **kw)
    bank, lost, out = quiet_bank([{**spec, "outlier_threshold": 3.0}]), [0.0], []
    for row in df.iter_slices(1):
        out.append(bank.fit_predict(row))
        c = summary(bank)
        lost.append(c["outlier_weight_feature"] + c["outlier_weight_target"])
    got = unnest(pl.concat(out))["pred_y"]
    weights = np.ones(df.height)
    weights[: df.height - delay] = 1.0 - np.diff(lost)[delay:]
    assert (weights < 1e-3).sum() >= 6
    df = df.with_columns(w=pl.Series(weights).clip(1e-12, 1.0))
    # A row is learned before the row that releases it, and a row without a
    # delay after its own.
    learned = delay or 1
    for s in (90, 141, 200, 238):
        plain = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1"], ridge=1e-6, **kw)
        fresh = quiet_bank([plain])
        fresh.fit_predict(df[max(0, s - 49) : s - learned + 1])
        want = fields(fresh.predict(df[s]))["pred_y"]
        assert got[s] == pytest.approx(want, rel=1e-6, abs=1e-6), s


def test_check_lookahead_finds_nothing():
    df = wild(frame("ewridge"), "ewridge")
    bank = quiet_bank([line(embargo=D, **CLOCK), line("late", label_clock="lt", **CLOCK)])
    report = bank.check_lookahead(df, n=12)
    assert not report["early"].any() if "early" in report.columns else report.height


def test_the_weight_sum_is_of_the_reduced_weights():
    """``weight_sum`` is the weight the fit holds, so a capped row adds what
    it was learned at."""
    df = frame("ewridge").with_columns(
        y=pl.when(pl.int_range(pl.len()) == 100).then(1e8).otherwise(pl.col("y"))
    )
    out = unnest(fit([line(half_life=math.inf)], df))["weight_sum"]
    assert out[100] == pytest.approx(100.0)
    assert out[101] == pytest.approx(100.0, abs=1e-6)
    assert out[110] == pytest.approx(109.0, abs=0.5)


GRIDS = {
    "ridges": lambda **k: rp.spec.ewridge("m", ridge=[1e-3, 1.0, 100.0], **k),
    "sets": lambda **k: rp.spec.ewridge("m", feature_sets={"a": ["x0"], "b": ["x0", "x1"]}, **k),
    "path": lambda **k: rp.spec.lasso("m", penalties=[0.5, 0.01], **k),
}
ONE = {"targets": ["y"], "features": ["x0", "x1"], "half_life": 60.0}


def preds(out: pl.DataFrame) -> list[str]:
    return [c for c in out.columns if c.startswith("pred_")]


@pytest.mark.parametrize(
    "one",
    [
        ({"ridge": 0.1}, {"ridge": [0.1]}),
        ({}, {"feature_sets": {"all": ["x0", "x1"]}}),
    ],
    ids=["ridge", "set"],
)
def test_a_grid_of_one_is_the_spec_without_a_grid(one):
    df = wild(frame("ewridge"), "ewridge")
    alone, grid = (quiet_bank([on(rp.spec.ewridge("m", **ONE, **kw), 3.0)]) for kw in one)
    a, b = unnest(alone.fit_predict(df)), unnest(grid.fit_predict(df))
    assert a["pred_y"].equals(b[preds(b)[0]], null_equal=True, check_names=False)
    assert a["weight_sum"].equals(b["weight_sum"], null_equal=True)
    assert outlier_states(alone) == outlier_states(grid)
    assert outlier_states(grid)[0]["scores"] == []


def outlier_states(bank: rp.ModelBank) -> list[dict]:
    """The option's part of each instance's saved state."""

    def found(at: Any) -> Any:
        if isinstance(at, dict) and at.get("outliers"):
            return at["outliers"]
        inner = at.values() if isinstance(at, dict) else at if isinstance(at, list) else ()
        return next((f for f in map(found, inner) if f), None)

    return found(json.loads(bank.write_json()))


def leading(bank: rp.ModelBank) -> int:
    """The slot that would judge the next row, of a bank with one target."""
    return int(np.argmin([s["mean_sq"] for s in outlier_states(bank)[0]["scores"]]))


def many_sets(r: np.random.Generator, n: int, k: int) -> dict[str, list[str]]:
    """``n`` sets of half the ``k`` features."""
    return {f"s{i}": [f"x{j}" for j in sorted(r.permutation(k)[: k // 2])] for i in range(n)}


CLEAN = {
    "one ridge": {},
    "five ridges": {"ridge": list(np.logspace(-6, 2, 5))},
    "fifty ridges": {"ridge": list(np.logspace(-6, 2, 50))},
    "fifty sets": {"feature_sets": many_sets(np.random.default_rng(3), 50, 10)},
}


@pytest.mark.parametrize("c", [3.0, 5.0])
@pytest.mark.parametrize("grid", CLEAN)
def test_clean_rows_are_capped_no_more_often_on_a_wider_grid(grid, c):
    """The row is judged by the slot that has led so far. By the slot nearest
    to its target, fifty sets of half the features capped 7% of clean rows at
    ``c = 3``, where a normal passes it on 0.27%."""
    r = np.random.default_rng(5)
    n, warm = 40_000, 3000
    x = r.normal(size=(n, 10))
    signal = x @ r.normal(size=10)
    y = signal + r.normal(size=n) * signal.std() / 3.0
    df = pl.DataFrame({f"x{i}": x[:, i] for i in range(10)} | {"y": y})
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=[f"x{i}" for i in range(10)],
        half_life=200.0,
        outlier_threshold=c,
        outlier_features=False,
        **CLEAN[grid],
    )
    bank = quiet_bank([spec])
    fit_warned(bank, df[:warm])
    before = summary(bank)
    fit_warned(bank, df[warm:])
    after = summary(bank)
    rows = after["outlier_rows_target"] - before["outlier_rows_target"]
    lost = after["outlier_weight_target"] - before["outlier_weight_target"]
    if c == 3.0:
        assert 1.7e-3 < rows / (n - warm) < 3.9e-3
    else:
        assert rows <= 2 and lost < 0.1


def ridge_grid(ridges: list[float], **kw: Any) -> dict:
    return rp.spec.ewridge("m", **{**ONE, "ridge": ridges, "outlier_threshold": 3.0, **kw})


def test_a_slot_that_never_leads_changes_no_other():
    """An over-penalized slot, and one of two columns that are nearly equal
    and no penalty, beside the slots of a grid: those are as without them."""
    df = wild(frame("ewridge", 400), "ewridge").with_columns(twin=pl.col("x1") * (1 + 1e-9))
    sets = {"a": ["x0", "x1"], "b": ["x0"]}
    common = {**ONE, "features": ["x0", "x1", "twin"], "outlier_features": False}
    few = ridge_grid([1e-3, 0.1], **common, feature_sets=sets)
    wide = ridge_grid([1e-3, 0.1, 1e6], **common, feature_sets=sets)
    a_bank, b_bank = quiet_bank([few]), quiet_bank([wide])
    a, b = fit_warned(a_bank, df), fit_warned(b_bank, df)
    a, b = unnest(a), unnest(b)
    assert summary(a_bank)["outlier_rows_target"] >= 4
    for name in preds(a):
        assert a[name].equals(b[name], null_equal=True), name
    assert leading(b_bank) not in (2, 5)
    # The last set is a singular system, and lacks the column that matters most.
    twin = ridge_grid([0.0], **common, feature_sets={"b": ["x0", "x1"], "t": ["x1", "twin"]})
    alone = ridge_grid([0.0], **common, feature_sets={"b": ["x0", "x1"]})
    t_bank, o_bank = quiet_bank([twin]), quiet_bank([alone])
    t, o = unnest(fit_warned(t_bank, df)), unnest(fit_warned(o_bank, df))
    assert leading(t_bank) == 0
    assert t[preds(t)[0]].equals(o[preds(o)[0]], null_equal=True, check_names=False)


@pytest.mark.parametrize("slots", [5, 50])
def test_a_wild_target_is_judged_by_a_grid_as_by_its_best_slot(slots):
    """Rows 1e6 and 12 spreads out, each on 1 row in 400: all are given less
    weight, the leader stays, and the best slot errs as without them."""
    r = np.random.default_rng(8)
    n = 8000
    x = r.normal(size=(n, 10))
    truth = x @ r.normal(size=10)
    clean = truth + r.normal(size=n)
    i = np.arange(n)
    far, mid = (i > 1000) & (i % 400 == 90), (i > 1000) & (i % 400 == 290)
    y = clean + np.where(far, 1e6, 0.0) + np.where(mid, 12.0, 0.0)
    spec = on(
        rp.spec.ewridge(
            "m",
            targets=["y"],
            features=[f"x{j}" for j in range(10)],
            half_life=200.0,
            ridge=list(np.logspace(-6, 2, slots)),
            min_weight=0.0,
        ),
        outlier_features=False,
    )

    def run(target: np.ndarray) -> tuple[pl.DataFrame, dict[int, int], dict[str, Any]]:
        df = pl.DataFrame({f"x{j}": x[:, j] for j in range(10)} | {"y": target})
        bank, out, led, at = quiet_bank([spec]), [], {}, 0
        for cut in [*np.flatnonzero(far | mid), n]:
            for end in {min(cut + 1, n)}:
                out.append(unnest(bank.fit_predict(df[at:cut])))
                led[int(cut)] = leading(bank)
                if cut < n:
                    out.append(unnest(bank.fit_predict(df[cut:end])))
                    led[-int(cut)] = leading(bank)
                at = end
        return pl.concat(out), led, summary(bank)

    got, led, counts = run(y)
    base, _, _ = run(clean)
    wild_rows = int((far | mid).sum())
    assert counts["outlier_rows_target"] >= wild_rows
    # What a row keeps is L²/e², with L about 5.
    assert counts["outlier_weight_target"] > wild_rows - 0.3 * int(mid.sum())
    late = np.arange(n) > 1000

    def err(out: pl.DataFrame) -> float:
        return min(
            float(np.sqrt(np.mean((out[c].to_numpy() - truth)[late] ** 2))) for c in preds(out)
        )

    assert err(got) < 1.1 * err(base)
    for cut in np.flatnonzero(far):
        assert led[-int(cut)] == led[int(cut)], cut


def test_a_grids_slot_need_not_be_the_spec_fitted_alone():
    """One set of sums and one weight a row: the slot that judged every row is
    the spec alone to the bit, and one that never did is near it."""
    df = linear_frame()
    grid = quiet_bank([ridge_grid([1e-3, 3.0], outlier_features=False)])
    out = unnest(grid.fit_predict(df))
    slots = [out[c] for c in preds(out)]
    alone = [
        unnest(quiet_bank([ridge_grid([q], outlier_features=False)]).fit_predict(df))["pred_y"]
        for q in (1e-3, 3.0)
    ]
    assert leading(grid) == 0
    assert slots[0].equals(alone[0], null_equal=True, check_names=False)
    gap = (slots[1] - alone[1]).abs().drop_nulls().to_numpy()
    # 0.065 of the noise here, where that slot's own error is over the noise.
    assert 0.0 < gap.max() < 0.5
    assert math.sqrt(np.mean(gap**2)) < 0.1
    own = (alone[1] - (4.0 * df["x0"] - 3.0 * df["x1"])).to_numpy()[100:]
    assert math.sqrt(np.nanmean(own**2)) > 0.5


def linear_frame() -> pl.DataFrame:
    """A line of two features, 1 target in 200 far out and 1 a little out."""
    r = np.random.default_rng(12)
    x = r.normal(size=(1500, 2))
    y = 4.0 * x[:, 0] - 3.0 * x[:, 1] + r.normal(size=1500)
    i = np.arange(1500)
    y = y + np.where(i % 200 == 90, 1e6, 0.0) + np.where(i % 200 == 190, 12.0, 0.0)
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})


@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
@pytest.mark.parametrize("grid", GRIDS)
def test_a_grid_keeps_the_contracts(grid, delay):
    """Any chunks and a saved bank give one output, weight 0 and a wild value
    teach nothing, and no field uses a target early, two targets a row."""
    df = wild(frame("ewridge"), "ewridge")
    common = {**ONE, "targets": ["y", "z"], "min_weight": 0.0, "weight": "w"}
    spec = on(delayed(GRIDS[grid](**common), delay), 2.0)
    r = np.random.default_rng(1)
    df = df.with_columns(w=pl.Series(r.choice([0.0, 0.5, 1.0], df.height, p=[0.1, 0.3, 0.6])))
    whole = quiet_bank([spec])
    want = fit_warned(whole, df)
    assert summary(whole)["outlier_rows_target"] >= 4
    parts, bank = [], quiet_bank([spec])
    for at in range(0, df.height, 7):
        parts.append(fit_warned(bank, df[at : at + 7]))
        bank = pickle.loads(pickle.dumps(bank))
    names = [*preds(unnest(want)), "weight_sum"]
    got = unnest(pl.concat(parts))
    for name in names:
        assert got[name].equals(unnest(want)[name], null_equal=True), name
    assert outlier_states(bank) == outlier_states(whole)
    # A row of weight 0 says what it likes.
    loud = df.with_columns(
        pl.when(pl.col("w") == 0).then(1e30).otherwise(pl.col(c)).alias(c) for c in ("y", "z")
    )
    same = unnest(fit_warned(quiet_bank([spec]), loud))
    for name in names:
        assert same[name].equals(unnest(want)[name], null_equal=True), name
    # What comes after a row does not reach it.
    cut = df.height // 2
    later = df.with_columns(
        pl.when(pl.int_range(pl.len()) >= cut).then(-7.0).otherwise(pl.col(c)).alias(c)
        for c in ("y", "z")
    )
    early = unnest(fit_warned(quiet_bank([spec]), later))
    for name in names:
        assert early[name][: cut + 1].equals(unnest(want)[name][: cut + 1], null_equal=True), name


@pytest.mark.extended(reason="the command line builds the binary")
def test_the_command_line_takes_it(rheon_cli, tmp_path):
    from conftest import run_online

    df = wild(frame("ewridge"), "ewridge")
    df.write_parquet(tmp_path / "in.parquet")
    run_online(
        rheon_cli, tmp_path, [line()], input=tmp_path / "in.parquet",
        output=tmp_path / "out.parquet", chunk_size=50,
    )  # fmt: skip
    got = pl.read_parquet(tmp_path / "out.parquet").select("m").unnest("m")
    assert got["pred_y"].equals(unnest(fit([line()], df))["pred_y"], null_equal=True)
