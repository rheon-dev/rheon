"""``multinomial`` and ``ordinal`` where features lie many of their spreads
from 0, against scikit-learn and statsmodels.

Beside an intercept or thresholds a feature's level is no part of the model:
the batch libraries are given the rows about their mean, and the streams the
same rows at the level. Read about 0, the information of a far feature loses
the feature's own spread, so the prior's ridge read its mean square in the
spread's place: from some 10,000 spreads the slope was pulled to 0, by 26 of
its standard errors at 100,000.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression
from statsmodels.discrete.discrete_model import MNLogit
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools import add_constant

from rheon import polars as rp

TIER = "essential"

INF = float("inf")
CLASSES = ["a", "b", "c"]
SPREADS = np.array([1.0, 2.0, 0.5])
LEVELS = [0.0, 1e4, 1e5, 1e7, 1e9]


def _grid(v: np.ndarray) -> np.ndarray:
    return np.round(v * 1024) / 1024


def _rows(n: int = 12_000) -> tuple[np.ndarray, np.ndarray]:
    """Three features about 0 and a class cut from a logistic latent."""
    rng = np.random.default_rng(11)
    x = _grid(rng.standard_normal((n, 3))) * SPREADS
    latent = x @ np.array([0.6, -0.2, 0.8]) + rng.logistic(size=n)
    return x, (latent > -0.5).astype(int) + (latent > 0.8).astype(int)


def _spec(kind: str, **settings: object) -> dict:
    return getattr(rp.spec, kind)(
        "m", features=["x0", "x1", "x2"], label="y", classes=CLASSES, **settings
    )


def _frame(x: np.ndarray, y: np.ndarray, level: float) -> pl.DataFrame:
    cols = {f"x{i}": x[:, i] + level * SPREADS[i] for i in range(3)}
    return pl.DataFrame({**cols, "y": np.array(CLASSES)[y]})


def _fit(kind: str, df: pl.DataFrame, **settings: object) -> tuple[dict[str, float], pl.DataFrame]:
    bank = rp.ModelBank([_spec(kind, half_life=INF, **settings)], threads=1)
    out = bank.fit_predict(df).unnest("m")
    return dict(bank.coef().select("term", "coef").rows()), out


@pytest.mark.parametrize("level", LEVELS)
def test_a_far_multinomial_is_scikit_learns_penalised_fit(level):
    """The ridge is ``R`` rows in each feature's own spread: scikit-learn's
    penalty ``C = 1/R`` on the standardised features, classes symmetric."""
    x, y = _rows()
    ridge = 30.0
    z = (x - x.mean(0)) / x.std(0)
    sk = LogisticRegression(C=1.0 / ridge, solver="newton-cg", tol=1e-10, max_iter=500)
    want = sk.fit(z, y).coef_ / x.std(0)
    se = MNLogit(y, add_constant(x - x.mean(0))).fit(disp=0).bse[1:]
    got, _ = _fit("multinomial", _frame(x, y, level), ridge=ridge)
    slopes = np.array([[got[f"{c}.x{i}"] for i in range(3)] for c in CLASSES])
    gap = np.abs((slopes[1:] - slopes[0]) - (want[1:] - want[0])).T / se
    # The one-pass fit's own distance from the batch fit, the same at 0.
    assert gap.max() < 0.12


@pytest.mark.parametrize("level", LEVELS)
def test_a_far_multinomial_is_statsmodels_fit(level):
    """Slopes and the intercepts at the features' mean, by ``MNLogit``."""
    x, y = _rows()
    sm = MNLogit(y, add_constant(x - x.mean(0))).fit(disp=0)
    got, _ = _fit("multinomial", _frame(x, y, level))
    at = x.mean(0) + level * SPREADS
    slopes = np.array([[got[f"{c}.x{i}"] for i in range(3)] for c in CLASSES])
    levels = np.array([got[f"{c}.intercept"] for c in CLASSES]) + slopes @ at
    fitted = np.column_stack([levels, slopes])
    gap = np.abs((fitted[1:] - fitted[0]).T - sm.params) / sm.bse
    assert gap.max() < 0.1


@pytest.mark.parametrize("level", LEVELS)
def test_a_far_ordinal_is_statsmodels_fit(level):
    """Slopes, and the thresholds at the features' mean, by ``OrderedModel``."""
    x, y = _rows()
    model = OrderedModel(y, x - x.mean(0), distr="logit")
    sm = model.fit(method="bfgs", disp=0, maxiter=500)
    got, _ = _fit("ordinal", _frame(x, y, level))
    slopes = np.array([got[f"x{i}"] for i in range(3)])
    cuts = np.array([got["a/b"], got["b/c"]]) - slopes @ (x.mean(0) + level * SPREADS)
    fitted = np.concatenate([slopes, [cuts[0], np.log(cuts[1] - cuts[0])]])
    assert (np.abs(fitted - sm.params) / sm.bse).max() < 0.1


@pytest.mark.parametrize("kind", ["multinomial", "ordinal"])
@pytest.mark.parametrize("half_life", [INF, 300.0])
def test_far_rows_of_every_kind_are_the_rows_near_zero(kind, half_life):
    """Null labels, null features, rows of weight 0 far from the rest and
    uneven weights at a level of 2^20: every probability, null and weight is
    the same rows' near 0, in one chunk or many and across a save."""
    x, y = _rows(3000)
    rng = np.random.default_rng(3)
    w = rng.integers(1, 5, len(y)) / 2.0
    w[rng.random(len(y)) < 0.05] = 0.0
    gone, missing = rng.random(len(y)) < 0.05, rng.random(len(y)) < 0.05

    def frame(level: float) -> pl.DataFrame:
        return (
            _frame(x, y, level)
            .with_columns(w=pl.Series(w), gone=pl.Series(gone), missing=pl.Series(missing))
            .with_columns(
                y=pl.when("gone").then(None).otherwise("y"),
                x1=pl.when("missing").then(None).otherwise("x1"),
                # Rows that teach nothing lie elsewhere altogether.
                x0=pl.when(pl.col("w") == 0).then(-1e9).otherwise("x0"),
            )
        )

    spec = _spec(kind, half_life=half_life, weight="w")
    served = [f"p_{c}" for c in CLASSES]

    def read(df: pl.DataFrame) -> pl.DataFrame:
        out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("m")
        return out.select(*served, "weight_sum", "withheld_reason")

    df = frame(2.0**20)
    near, far = read(frame(0.0)), read(df)
    learns = pl.Series(w > 0)
    near_l, far_l = near.filter(learns), far.filter(learns)
    assert near_l["weight_sum"].equals(far_l["weight_sum"])
    assert near_l["withheld_reason"].equals(far_l["withheld_reason"])
    a, b = (o.select(served).to_numpy() for o in (near_l, far_l))
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-9)
    assert np.isfinite(a).all(1).sum() > 2000

    for step in (1, 7, 501):
        bank = rp.ModelBank([spec], threads=1)
        parts = [bank.fit_predict(df[i : i + step]) for i in range(0, 700, step)]
        chunked = pl.concat(parts).unnest("m").select(far.columns).head(700)
        assert chunked.equals(far.head(700))


@pytest.mark.parametrize("kind", ["multinomial", "ordinal"])
def test_a_far_bank_saved_anywhere_goes_on_to_the_bit(kind, tmp_path):
    """Saved in the start's buffer, beside a fit still waiting to commit, and
    after it, each time with the reference held."""
    x, y = _rows(2000)
    df = _frame(x, y, 1e6)
    spec = _spec(kind, half_life=200.0)

    def served(out: pl.DataFrame) -> pl.DataFrame:
        # The coefficients are written at a chunk's end, and the cut makes one.
        return out.select("m").unnest("m").drop("coef")

    whole = served(rp.ModelBank([spec], threads=1).fit_predict(df))
    for cut in (5, 40, 100, 1500):
        bank = rp.ModelBank([spec], threads=1)
        head = bank.fit_predict(df[:cut])
        bank.save(tmp_path / "bank.state")
        tail = rp.ModelBank.load(tmp_path / "bank.state").fit_predict(df[cut:])
        assert served(pl.concat([head, tail])).equals(whole), cut
