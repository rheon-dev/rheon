"""``outlier_threshold`` on an ``ewridge`` against the whole rule, written out in
numpy: the ranges, the factor, and the fit they weigh, row by row.

``test_outliers.py`` feeds a bank without the option the reduced weights, so the
two share the model. Nothing here does: the fit is ``numpy.linalg.lstsq`` on the
rows learned so far, each at its own weight times its factor and the decay
since, and the rule is the recursion of ``crates/rheon-core/src/outlier.rs``'s
module docs, O(1) a row, kept in this file. At each row the prediction, the
weight read before it, the fit after it (``coef``) and, at the end, every number
of the saved ranges and the two counts must agree. ``statsmodels``' ``WLS`` then
fits the same rows at the same weights, as a second reader of those
coefficients.

Every stream is made from a seed: a line in ``k`` features with noise of spread
0.5, on which one row in 40 has a target 1e4 away and one row in 40 a feature
1e4 away, on an uneven clock with a gap now and then, weights from 0 to 3, and
holes in the targets and features.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "essential"

GAP_CAP = 5.0
EPS = float(np.finfo(float).eps)


def cut_squared(c: float, nu: float) -> float:
    """Wallace's Student-t cut, squared: the module docs' ``q(c, nu)^2``."""
    a = (c * (8.0 * nu + 3.0) / (8.0 * nu + 1.0)) ** 2 / nu
    return nu * math.expm1(a) if a < 700.0 else math.inf


def one_value(a: float, b: float) -> bool:
    return abs(a - b) <= 8.0 * EPS * max(abs(a), abs(b))


def vote(u: float, g: float, x: float, w: float) -> tuple[float, float]:
    """Boyer and Moore's majority vote, weighted."""
    if one_value(x, u):
        return u, g + w
    if g > w:
        return u, g - w
    return x, w - g


class Rule:
    """The option's state for one spec: the features share ``W`` and ``Q``."""

    def __init__(self, k: int, c: float, features: bool = True) -> None:
        self.c, self.features = c, features
        self.fw = self.fq = 0.0
        self.m, self.v, self.fu, self.fg = (np.zeros(k) for _ in range(4))
        self.given = self.tw = self.tq = self.scale = self.tu = self.tg = 0.0

    def judge_features(self, x: np.ndarray, w: float, lam: float) -> float:
        self.fw, self.fq = self.fw * lam, self.fq * lam * lam
        self.fg = self.fg * lam
        n = self.fw**2 / self.fq if self.fq > 0 else 0.0
        limit_v = cut_squared(self.c, n - 1.0) * ((n + 1.0) / (n - 1.0)) if n > 1 else math.inf
        held, total = self.fw, self.fw + w
        least = 1.0
        for j, value in enumerate(x):
            d = value - self.m[j]
            still = self.fg[j] > 0.5 * held
            limit = limit_v * self.v[j] if self.v[j] > 0 and not still else math.inf
            far = d * d > limit and not one_value(value, self.m[j])
            step = math.copysign(math.sqrt(limit), d) if far else d
            self.m[j] += w / total * step
            self.v[j] = held / total * (self.v[j] + w / total * step * step)
            self.fu[j], self.fg[j] = vote(self.fu[j], self.fg[j], value, w)
            if far:
                least = min(least, limit / (d * d))
        self.fw, self.fq = total, self.fq + w * w
        return least

    def judge_target(self, y: float, p: float, w: float, lam: float) -> float:
        self.given *= lam
        omega = w * self.given
        self.tw, self.tq = self.tw * lam, self.tq * lam * lam
        self.tg *= lam
        if math.isnan(y):
            return 1.0
        self.given += w
        if math.isnan(p):
            return 1.0
        e = y - p
        n = self.tw**2 / self.tq if self.tq > 0 else 0.0
        limit = math.inf
        if self.scale > 0 and n > 0 and not self.tg > 0.5 * self.tw:
            limit = cut_squared(self.c, n) * self.scale
        far = e * e > limit and not one_value(y, p)
        if omega > 0:
            total = self.tw + omega
            self.scale = self.tw / total * self.scale + omega / total * (limit if far else e * e)
            self.tw, self.tq = total, self.tq + omega * omega
            self.tu, self.tg = vote(self.tu, self.tg, y, omega)
        return limit / (e * e) if far else 1.0


class Fit:
    """Weighted least squares of the rows learned, taken again from them.

    As ``ewridge`` does, it first solves once Kish's size of the rows with a
    target reaches a row for each coefficient, and solves on from there."""

    def __init__(self, k: int) -> None:
        self.x = np.empty((0, k + 1))
        self.y = np.empty(0)
        self.w = np.empty(0)
        self.open = False

    def add(self, x: np.ndarray, y: float, w: float) -> None:
        self.x = np.vstack([self.x, np.r_[1.0, x]])
        self.y, self.w = np.append(self.y, y), np.append(self.w, w)

    def rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        has = ~np.isnan(self.y)
        return self.x[has], self.y[has], self.w[has]

    def coef(self) -> np.ndarray | None:
        x, y, w = self.rows()
        root = np.sqrt(w)
        if not self.open:
            size = w.sum() ** 2 / (w**2).sum() if w.size else 0.0
            self.open = size >= x.shape[1] * (1.0 - 1e-12)
        if not self.open or np.linalg.matrix_rank(x * root[:, None]) < x.shape[1]:
            return None
        return np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]


def by_hand(
    df: pl.DataFrame, k: int, c: float, half_life: float, features: bool = True
) -> dict[str, Any]:
    """Every output of the rows of ``df``, from the rule and the fit above."""
    rule, fit = Rule(k, c, features), Fit(k)
    names = [f"x{j}" for j in range(k)]
    preds, sums, coefs, factors = [], [], [], []
    last = None
    by_feature, by_target = [0, 0.0], [0, 0.0]
    for row in df.iter_rows(named=True):
        x = np.array([math.nan if row[n] is None else row[n] for n in names])
        y = math.nan if row["y"] is None else row["y"]
        w, t = row["w"], row["t"]
        beta = fit.coef()
        hole = np.isnan(x).any()
        preds.append(math.nan if beta is None or hole else float(beta @ np.r_[1.0, x]))
        sums.append(math.nan if hole else float(fit.w.sum()))
        factor = 1.0
        # A row of weight 0, or one with a feature the model cannot read,
        # teaches nothing and leaves the clock: the next row's step is from
        # the row last learned, at most the cap.
        if w > 0 and not hole:
            lam = 1.0 if last is None else 0.5 ** (min(t - last, GAP_CAP) / half_life)
            last = t
            fit.w = fit.w * lam
            g = rule.judge_features(x, w, lam) if features else 1.0
            f = rule.judge_target(y, preds[-1], w, lam)
            factor = g * f
            fit.add(x, y, w * factor)
            for count, share, weight in ((by_feature, g, w), (by_target, f, w * g)):
                count[0] += share < 1.0
                count[1] += weight * (1.0 - share)
        factors.append(factor)
        beta = fit.coef()
        coefs.append(None if beta is None else beta)
    return {
        "pred": np.array(preds),
        "weight_sum": np.array(sums),
        "coef": coefs,
        "factors": np.array(factors),
        "rule": rule,
        "fit": fit,
        "by_feature": by_feature,
        "by_target": by_target,
    }


def stream(n: int, k: int, seed: int, *, holes: bool = True) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, k))
    beta = np.array([2.0, -1.0, 0.5])[:k]
    y = 1.0 + x @ beta + 0.5 * r.normal(size=n)
    far = r.random(n)
    y = y + np.where((far < 0.025) & (np.arange(n) > 20), 1e4, 0.0)
    wild = (far > 0.975) & (np.arange(n) > 20)
    x[wild, 0] += 1e4
    t = np.cumsum(np.where(r.random(n) < 0.04, 40.0, r.choice([0.5, 1.0, 2.0], n)))
    w = r.choice([0.0, 0.25, 1.0, 1.0, 3.0], n)
    x_cols = {f"x{j}": x[:, j] for j in range(k)}
    df = pl.DataFrame(x_cols | {"y": y, "w": w, "t": t})
    if holes:
        gone_y, gone_x = r.random(n) < 0.05, r.random(n) < 0.03
        df = df.with_columns(
            y=pl.when(pl.Series(gone_y)).then(None).otherwise(pl.col("y")),
            x0=pl.when(pl.Series(gone_x)).then(None).otherwise(pl.col("x0")),
        )
    return df


def spec(k: int, c: float, half_life: float, features: bool = True) -> dict:
    return rp.spec.ewridge(
        "m",
        targets=["y"],
        features=[f"x{j}" for j in range(k)],
        half_life=half_life,
        clock="t",
        gap_cap=GAP_CAP,
        weight="w",
        ridge=0.0,
        # Solved on every row: the default cadence leaves a fit a little old.
        solve_every=0.0,
        min_weight=0.0,
        max_error_inflation=math.inf,
        # Written on every learned row.
        coef_every=0.0,
        outlier_threshold=c,
        outlier_features=features,
    )


def saved_ranges(bank: rp.ModelBank) -> dict[str, Any]:
    def found(at: Any) -> Any:
        if isinstance(at, dict) and at.get("outliers"):
            return at["outliers"][0]
        inner = at.values() if isinstance(at, dict) else at if isinstance(at, list) else ()
        return next((f for f in map(found, inner) if f), None)

    return found(json.loads(bank.write_json()))


def close(got: np.ndarray, want: np.ndarray, atol: float, what: str) -> None:
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert (np.isnan(got) == np.isnan(want)).all(), f"{what}: nulls differ"
    ok = np.nan_to_num(np.abs(got - want) - atol * (1.0 + np.nan_to_num(np.abs(want))))
    assert (ok <= 0).all(), (what, int(np.argmax(ok)), got[np.argmax(ok)], want[np.argmax(ok)])


#: (k, c, half_life, features, seed, rows)
CASES = {
    "one feature": (1, 3.0, 40.0, True, 0, 500),
    "one feature, no decay": (1, 5.0, math.inf, True, 1, 500),
    "three features": (3, 4.0, 60.0, True, 2, 500),
    "targets only": (2, 3.0, 40.0, False, 3, 500),
}


#: The two fits are of the same doubles, but one is a mean-form recursion and
#: the other an ``lstsq`` of weighted rows. Each value is held to 1e-11 of its
#: size plus 1e-11; the largest gap measured over these streams is 1.1e-14, so
#: the bound leaves room for another platform's ``expm1``.
TOL = 1e-11


@pytest.mark.parametrize("case", CASES)
def test_the_bank_is_the_rule_row_by_row(case):
    k, c, half_life, features, seed, n = CASES[case]
    df = stream(n, k, seed)
    want = by_hand(df, k, c, half_life, features)
    bank = rp.ModelBank([spec(k, c, half_life, features)], threads=1)
    out = bank.fit_predict(df).unnest("m")
    # The stream must reach the rule: far rows, and rows left alone.
    factors = want["factors"]
    assert (factors < 1e-3).sum() >= 8 and (factors == 1.0).sum() > 200

    close(out["pred_y"].to_numpy(), want["pred"], TOL, "pred")
    close(out["weight_sum"].to_numpy(), want["weight_sum"], TOL, "weight_sum")
    for i, (got, hand) in enumerate(zip(out["coef"].to_list(), want["coef"], strict=True)):
        if hand is not None and got is not None:
            close(got, hand, TOL, f"coef at row {i}")

    rule, state = want["rule"], saved_ranges(bank)
    if features:
        close(state["features"]["weight"], rule.fw, TOL, "W")
        close(state["features"]["weight_sq"], rule.fq, TOL, "Q")
        for j, column in enumerate(state["features"]["columns"]):
            close(column["center"], rule.m[j], TOL, f"centre {j}")
            close(column["variance"], rule.v[j], TOL, f"variance {j}")
    else:
        assert state["features"]["columns"] == []
    (target,) = state["targets"]
    for name, hand in (
        ("given", rule.given),
        ("weight", rule.tw),
        ("weight_sq", rule.tq),
        ("scale_sq", rule.scale),
    ):
        close(target[name], hand, TOL, name)
    counted = bank.summary()
    assert counted["outlier_rows_target"][0] == want["by_target"][0]
    close(counted["outlier_weight_target"][0], want["by_target"][1], TOL, "target weight")
    if features:
        assert counted["outlier_rows_feature"][0] == want["by_feature"][0]
        close(counted["outlier_weight_feature"][0], want["by_feature"][1], TOL, "feature weight")


@pytest.mark.parametrize("case", ["one feature", "three features"])
def test_the_coefficients_are_statsmodels_wls_at_the_weights_of_the_rule(case):
    """Sampled rows: ``statsmodels``' ``WLS`` on the rows so far, each at its
    weight times its factor and the decay since, has the bank's coefficients."""
    k, c, half_life, features, seed, n = CASES[case]
    df = stream(n, k, seed, holes=False)
    bank = rp.ModelBank([spec(k, c, half_life, features)], threads=1)
    coefs = bank.fit_predict(df).unnest("m")["coef"].to_list()
    for stop in (60, 200, 350, n):
        part = by_hand(df[:stop], k, c, half_life, features)
        x, y, w = part["fit"].rows()
        assert (part["factors"] < 1).any()
        reference = sm.WLS(y, x, weights=w).fit().params
        # ``coef`` is written on a row that is learned, the last one by then.
        got = next(c for c in reversed(coefs[:stop]) if c is not None)
        np.testing.assert_allclose(got, reference, rtol=1e-11, atol=1e-11)
