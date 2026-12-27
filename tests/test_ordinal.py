"""``ordinal``: the cumulative-link model through the bank (PLAN 809).

The arithmetic is held in the core (``crates/rheon-core/src/ordinal/tests.rs``)
and against statsmodels' ``OrderedModel`` in
``tests/test_second_opinion_ordinal.py``. Here:

- the fields: ``class`` an ``Enum`` of the classes, the probabilities
  summing to 1, withheld as ``not_identified`` until the start has run;
- the stream contracts: chunk invariance, save and resume to the bit, a
  null label, zero-weight rows (hard rule 9), an offset as a shift of the
  thresholds;
- ``max_se``: glm's name, meaning and default, a tighter one withholding
  more rows;
- refusals, by name.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

CLASSES = ["low", "mid", "high"]


def _rows(n: int = 3_000, seed: int = 4) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0, x1 = rng.standard_normal(n), rng.standard_normal(n)
    latent = 1.1 * x0 - 0.5 * x1 + rng.logistic(size=n)
    y = np.array(CLASSES)[np.searchsorted([-0.8, 0.9], latent)]
    g = np.where(rng.random(n) < 0.5, "a", "b")
    return pl.DataFrame(
        {"x0": x0, "x1": x1, "y": y, "g": g, "w": rng.uniform(0.5, 2.0, n), "o": 0.3 * x1}
    )


def _spec(**kw) -> dict:
    kw = {"half_life": float("inf"), **kw}
    return rp.spec.ordinal("m", features=["x0", "x1"], label="y", classes=CLASSES, **kw)


def test_the_fields():
    out = rp.ModelBank([_spec()]).fit_predict(_rows()).unnest("m")
    assert out["class"].dtype == pl.Enum(CLASSES)
    p = out.drop_nulls("p_low").select(pl.sum_horizontal(f"p_{c}" for c in CLASSES))
    assert np.allclose(p.to_series().to_numpy(), 1.0, atol=1e-12)
    withheld = out.filter(pl.col("p_low").is_null())
    started = out.filter(pl.col("p_low").is_not_null())
    # The start waits for its rows to determine the fit, then never again.
    assert withheld.height > 0 and started.height > 0
    assert set(withheld["withheld_reason"].to_list()) == {"not_identified"}
    # Withheld until the first batch fit, then on each row the gate reads
    # unsure: on these rows, after the first rows, almost none.
    first = out["p_low"].is_null().arg_min()
    assert first > 0 and out["p_low"][first:].is_null().sum() < 0.01 * (out.height - first)
    # The tail predicts better than the classes' shares alone.
    tail = started.tail(1_000)
    lp = np.log(
        np.choose(
            tail["y"].cast(pl.Enum(CLASSES)).to_physical().to_numpy(),
            [tail[f"p_{c}"].to_numpy() for c in CLASSES],
        )
    )
    share = tail["y"].value_counts(normalize=True)["proportion"].to_numpy()
    assert lp.mean() > float((share * np.log(share)).sum()) + 0.1


def test_chunks_and_a_save_change_nothing():
    df = _rows(1_500)
    spec = _spec(group="g", weight="w", half_life=300.0, offset="o", coef_every=0)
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
    assert got["p_low"][500] is not None


def test_a_null_label_is_predicted_and_teaches_nothing():
    """A row with a null label takes its step of the row clock: its weight
    enters the shared ``weight_sum``, as every model's row with a null
    target does, and not the labeled rows' weight ``min_weight`` reads."""
    df = _rows(1_200)
    spec = _spec(half_life=200.0, emit_target_weight=True)
    row = df[500:501].with_columns(pl.lit(None, pl.String).alias("y"))
    mixed = pl.concat([df[:500], row, df[500:]])
    got = rp.ModelBank([spec]).fit_predict(mixed).unnest("m")
    assert got["p_low"][500] is not None
    lam = 0.5 ** (1 / 200.0)
    w, own = got["weight_sum"], got["weight_sum_y"]
    assert w[501] == pytest.approx(lam * w[500] + 1.0, rel=1e-12)
    assert own[501] == pytest.approx(lam * own[500], rel=1e-12)


def test_an_offset_shifts_the_latent_scale():
    """An offset ``o`` is ``x' beta`` held at a slope of 1: fitting ``x1``
    with ``-0.5 x1`` moved into an offset leaves the slope on ``x1`` its
    remainder."""
    df = _rows(6_000).with_columns(o=-0.5 * pl.col("x1"))
    bank = rp.ModelBank([_spec(offset="o", half_life=float("inf"))])
    bank.fit(df)
    beta = bank.coef()["coef"].to_list()[:2]
    assert abs(beta[0] - 1.1) < 0.15 and abs(beta[1]) < 0.1, beta


def test_coef_names_the_thresholds():
    bank = rp.ModelBank([_spec()])
    bank.fit(_rows())
    terms = bank.coef()["term"].to_list()
    assert terms == ["x0", "x1", "low/mid", "mid/high"]


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        ({"classes": ["a"]}, "at least 2"),
        ({"link": "cauchit"}, "cauchit"),
        ({"ridge": 0.0}, "ridge"),
        ({"max_se": 0.0}, "max_se"),
        ({"max_se": -1.0}, "max_se"),
        ({"se_gate": "odds"}, 'se_gate must be "link" or "probability"'),
        ({"se_gate": "log_odds"}, 'se_gate must be "link" or "probability"'),
        ({"max_state_bytes": 64}, "max_state_bytes"),
    ],
)
def test_refusals(kw, words):
    kw = {"classes": CLASSES, **kw}
    with pytest.raises((ValueError, TypeError), match=words):
        rp.spec.ordinal("m", features=["x0"], label="y", **kw)


def test_max_se_cuts_what_is_served():
    """A row is served where its expected excess log loss is at most
    ``max_se**2 / 8``: at 1 (the default, unwritten) the same as left out, at
    ``inf`` every row from the start's first batch fit, a tighter one a
    subset of a looser one's rows, and one tighter than any row of a
    half-life of 60 rows reaches withholds every row."""
    df = _rows(n=1_500)

    def served(**kw) -> np.ndarray:
        out = rp.ModelBank([_spec(half_life=60.0, **kw)]).fit_predict(df).unnest("m")
        return out["p_low"].is_not_null().to_numpy()

    assert "max_se" not in _spec(max_se=1.0)["model"]
    assert _spec(max_se=float("inf"))["model"]["max_se"] == float("inf")
    default, loose = served(), served(max_se=float("inf"))
    half, tight = served(max_se=0.5), served(max_se=0.3)
    assert (served(max_se=1.0) == default).all()
    assert (tight <= half).all() and (half <= default).all() and (default <= loose).all()
    assert 0 < tight.sum() < default.sum()
    assert not served(max_se=0.15).any()


def test_targets_are_refused():
    with pytest.raises(TypeError, match="label"):
        rp.spec.ordinal("m", features=["x0"], label="y", classes=CLASSES, targets=["y"])
