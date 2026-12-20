"""``multinomial``: softmax logistic regression through the bank (PLAN 807).

The arithmetic is held in the core (``crates/rheon-core/src/multinomial/tests.rs``)
and against statsmodels' ``MNLogit`` and scikit-learn's ``LogisticRegression``
in ``tests/test_second_opinion_multinomial.py``. Here:

- the fields: ``class`` an ``Enum`` of the classes, the probabilities
  summing to 1, withheld as ``not_identified`` until the start has run;
- the stream contracts: chunk invariance, save and resume to the bit, a
  null label and a label outside the classes, zero-weight rows (hard rule 9);
- the coefficients' names and their centring;
- refusals, by name.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

CLASSES = ["red", "green", "blue"]
BETA = np.array([[0.0, 0.0, 0.0], [0.4, 1.0, -0.5], [-0.3, -0.6, 0.8]])


def _rows(n: int = 3_000, seed: int = 4) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0, x1 = rng.standard_normal(n), rng.standard_normal(n)
    z = BETA[:, 0] + np.outer(x0, BETA[:, 1]) + np.outer(x1, BETA[:, 2])
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    k = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    g = np.where(rng.random(n) < 0.5, "a", "b")
    return pl.DataFrame(
        {"x0": x0, "x1": x1, "y": np.array(CLASSES)[k], "g": g, "w": rng.uniform(0.5, 2.0, n)}
    )


def _spec(**kw) -> dict:
    kw = {"half_life": float("inf"), **kw}
    return rp.spec.multinomial("m", features=["x0", "x1"], label="y", classes=CLASSES, **kw)


def test_the_fields():
    out = rp.ModelBank([_spec()]).fit_predict(_rows()).unnest("m")
    assert out["class"].dtype == pl.Enum(CLASSES)
    p = out.drop_nulls("p_red").select(pl.sum_horizontal(f"p_{c}" for c in CLASSES))
    assert np.allclose(p.to_series().to_numpy(), 1.0, atol=1e-12)
    withheld = out.filter(pl.col("p_red").is_null())
    started = out.filter(pl.col("p_red").is_not_null())
    # The start waits for its rows to determine the fit, then never again.
    assert withheld.height > 0 and started.height > 0
    assert set(withheld["withheld_reason"].to_list()) == {"not_identified"}
    assert out["p_red"].is_null().arg_min() == withheld.height
    # The class is the most probable one.
    probs = np.stack([started[f"p_{c}"].to_numpy() for c in CLASSES], axis=1)
    assert (started["class"].to_physical().to_numpy() == probs.argmax(axis=1)).all()
    # The tail predicts better than the classes' shares alone.
    tail = started.tail(1_000)
    lp = np.log(
        np.choose(
            tail["y"].cast(pl.Enum(CLASSES)).to_physical().to_numpy(),
            [tail[f"p_{c}"].to_numpy() for c in CLASSES],
        )
    )
    share = tail["y"].value_counts(normalize=True)["proportion"].to_numpy()
    assert lp.mean() > float((share * np.log(share)).sum()) + 0.05


def test_chunks_and_a_save_change_nothing():
    df = _rows(1_500)
    spec = _spec(group="g", weight="w", half_life=300.0, coef_every=0)
    whole = rp.ModelBank([spec]).fit_predict(df)
    for size in (1, 7, 250):
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df[s : s + size]) for s in range(0, df.height, size)]
        assert pl.concat(parts).equals(whole), size
    warm = rp.ModelBank([spec])
    first = warm.fit_predict(df[:600])
    second = rp.ModelBank.load_bytes(warm.save_bytes()).fit_predict(df[600:])
    assert pl.concat([first, second]).equals(whole)


def test_a_zero_weight_row_changes_nothing():
    """A row of weight 0 is predicted and teaches nothing, and moves no
    clock: the rows after it read as if it were not there."""
    df = _rows(1_200)
    spec = _spec(weight="w", half_life=200.0)
    base = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    row = df[500:501].with_columns(pl.lit(0.0).alias("w"))
    mixed = pl.concat([df[:500], row, df[500:]])
    got = rp.ModelBank([spec]).fit_predict(mixed).unnest("m")
    assert got[501:].equals(base[500:])
    assert got["p_red"][500] is not None


def test_a_null_label_is_predicted_and_teaches_nothing():
    """A row with a null label takes its step of the row clock: its weight
    enters the shared ``weight_sum``, as every model's row with a null
    target does, and not the labeled rows' weight ``min_weight`` reads."""
    df = _rows(1_200)
    spec = _spec(half_life=200.0, emit_target_weight=True)
    row = df[500:501].with_columns(pl.lit(None, pl.String).alias("y"))
    mixed = pl.concat([df[:500], row, df[500:]])
    got = rp.ModelBank([spec]).fit_predict(mixed).unnest("m")
    assert got["p_red"][500] is not None
    lam = 0.5 ** (1 / 200.0)
    w, own = got["weight_sum"], got["weight_sum_y"]
    assert w[501] == pytest.approx(lam * w[500] + 1.0, rel=1e-12)
    assert own[501] == pytest.approx(lam * own[500], rel=1e-12)


def test_coef_names_each_class_and_centres_them():
    bank = rp.ModelBank([_spec()])
    bank.fit(_rows(6_000))
    coef = bank.coef()
    terms = coef["term"].to_list()
    assert terms == [f"{c}.{t}" for c in CLASSES for t in ("intercept", "x0", "x1")]
    b = np.array(coef["coef"].to_list()).reshape(3, 3)
    # Centred over the classes, as scikit-learn states them.
    assert np.abs(b.sum(axis=0)).max() < 1e-9
    # Against the first class, the draw's coefficients, within a few of
    # their standard errors (about 0.05 at these 6000 rows).
    assert np.abs((b - b[0]) - BETA).max() < 0.2, b - b[0]


def test_no_intercept_drops_each_class_intercept():
    bank = rp.ModelBank([_spec(fit_intercept=False)])
    bank.fit(_rows())
    assert bank.coef()["term"].to_list() == [f"{c}.{t}" for c in CLASSES for t in ("x0", "x1")]


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        ({"classes": ["a"]}, "at least 2"),
        ({"ridge": 0.0}, "ridge"),
        ({"max_state_bytes": 64}, "max_state_bytes"),
    ],
)
def test_refusals(kw, words):
    kw = {"classes": CLASSES, **kw}
    with pytest.raises((ValueError, TypeError), match=words):
        rp.spec.multinomial("m", features=["x0"], label="y", **kw)


def test_targets_are_refused():
    with pytest.raises(TypeError, match="label"):
        rp.spec.multinomial("m", features=["x0"], label="y", classes=CLASSES, targets=["y"])
