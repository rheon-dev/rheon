"""``multinomial``: softmax logistic regression through the bank (PLAN 807).

The arithmetic is held in the core (``crates/rheon-core/src/multinomial/tests.rs``)
and against statsmodels' ``MNLogit`` and scikit-learn's ``LogisticRegression``
in ``tests/test_second_opinion_multinomial.py``. Here:

- the fields: ``class`` an ``Enum`` of the classes, the probabilities
  summing to 1, withheld as ``not_identified`` until the start's first
  batch fit and where the gate reads the row unplaced;
- the offsets, one column a class;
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
    # Withheld until the first batch fit, then on each row the gate reads
    # unplaced: on these rows, after the first rows, almost none.
    assert withheld.height > 0 and started.height > 0
    assert set(withheld["withheld_reason"].to_list()) == {"not_identified"}
    first = out["p_red"].is_null().arg_min()
    assert first > 0 and out["p_red"][first:].is_null().sum() < 0.01 * (out.height - first)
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
        ({"max_se": 0.0}, "max_se"),
        ({"se_gate": "odds"}, 'se_gate must be "link" or "probability"'),
        ({"se_gate": "log_odds"}, 'se_gate must be "link" or "probability"'),
        ({"offset": ["o0", "o1"]}, "offset"),
        ({"offset": ["o0", "o0", "o1"]}, "offset"),
        ({"offset": ["x0", "o1", "o2"]}, "offset"),
    ],
)
def test_refusals(kw, words):
    kw = {"classes": CLASSES, **kw}
    with pytest.raises((ValueError, TypeError), match=words):
        rp.spec.multinomial("m", features=["x0"], label="y", **kw)


def test_targets_are_refused():
    with pytest.raises(TypeError, match="label"):
        rp.spec.multinomial("m", features=["x0"], label="y", classes=CLASSES, targets=["y"])


def test_an_offset_is_a_known_utility():
    """An offset a class enters each class's score with its coefficient held
    at 1: rows drawn with one are fitted to the coefficients they were drawn
    with when it is named, and away from them when it is not. An offset the
    same for every class moves no probability."""
    rng = np.random.default_rng(12)
    n = 8_000
    x0 = rng.standard_normal(n)
    o = np.column_stack([np.zeros(n), 1.5 * rng.standard_normal(n), 1.5 * rng.standard_normal(n)])
    z = np.array([0.0, 0.3, -0.4]) + np.outer(x0, [0.0, 0.7, -0.5]) + o
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    k = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    df = pl.DataFrame(
        {"x0": x0, "o0": o[:, 0], "o1": o[:, 1], "o2": o[:, 2], "y": np.array(CLASSES)[k]}
    )

    def fit(**kw) -> np.ndarray:
        spec = rp.spec.multinomial(
            "m", features=["x0"], label="y", classes=CLASSES, half_life=float("inf"), **kw
        )
        bank = rp.ModelBank([spec])
        bank.fit(df)
        b = np.array(bank.coef()["coef"].to_list()).reshape(3, 2)
        return b[1:] - b[0]

    want = np.array([[0.3, 0.7], [-0.4, -0.5]])
    assert np.abs(fit(offset=["o0", "o1", "o2"]) - want).max() < 0.1
    assert np.abs(fit() - want).max() > 0.1
    common = df.with_columns(pl.col("o1").alias("c0"), pl.col("o1").alias("c1"))
    spec = rp.spec.multinomial(
        "m", features=["x0"], label="y", classes=CLASSES, half_life=float("inf")
    )
    shared = rp.spec.multinomial(
        "m",
        features=["x0"],
        label="y",
        classes=CLASSES,
        half_life=float("inf"),
        offset=["c0", "c1", "o1"],
    )
    a = rp.ModelBank([spec]).fit_predict(common).unnest("m")
    b = rp.ModelBank([shared]).fit_predict(common).unnest("m")
    both = a["p_red"].is_not_null() & b["p_red"].is_not_null()
    assert both.sum() > 0.9 * n
    assert np.allclose(a.filter(both)["p_red"], b.filter(both)["p_red"], atol=1e-9)


def test_a_null_offset_skips_the_row():
    """A row with a null offset reports nothing, learns nothing and moves no
    clock: the other rows' outputs are those of the stream without it, and
    it is counted in ``rows_skipped``."""
    df = _rows(800).with_columns(
        pl.lit(0.0).alias("o0"),
        pl.col("x0").alias("o1"),
        pl.lit(0.0).alias("o2"),
        t=pl.int_range(pl.len()).cast(pl.Float64),
    )
    spec = _spec(offset=["o0", "o1", "o2"], half_life=100.0, clock="t", gap_cap=5.0)
    holed = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 400).then(None).otherwise(pl.col("o1")).alias("o1")
    )
    full = rp.ModelBank([spec])
    out = full.fit_predict(holed).select(pl.col("m").struct.unnest()).drop("coef")
    alone = rp.ModelBank([spec]).fit_predict(df.filter(pl.int_range(pl.len()) != 400))
    assert out.row(400) == tuple(None for _ in out.columns)
    kept = out.filter(pl.int_range(pl.len()) != 400)
    assert kept.equals(alone.select(pl.col("m").struct.unnest()).drop("coef"), null_equal=True)
    assert full.summary()["rows_skipped"].to_list() == [1]
