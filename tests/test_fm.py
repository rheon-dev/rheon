"""``fm``: the factorization machine through the bank (PLAN 813).

The arithmetic is held in the core (``crates/rheon-core/src/fm/tests.rs``:
the score against a longhand sum over pairs, the step against central
differences of the loss, the stated state size) and row for row against
river's ``FMRegressor``, ``FMClassifier`` and their field-aware forms in
``tests/test_second_opinion.py``. Here:

- on a user-by-item interaction the machine reaches the noise floor where
  ``sgd`` on the same columns cannot, and the field-aware form does too;
- the stream contracts: chunk invariance, save and resume to the bit, a
  null target, zero-weight rows (hard rule 9);
- each group draws its own latents, and the same ones whatever its chunks;
- refusals, by name.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

USERS = [f"u{k}" for k in range(4)]
ITEMS = [f"i{k}" for k in range(4)]


def _ratings(n: int = 6_000, seed: int = 3) -> pl.DataFrame:
    """One-hot users and items; the rating a product of their tastes."""
    rng = np.random.default_rng(seed)
    u, i = rng.integers(0, 4, n), rng.integers(0, 4, n)
    taste = np.array([1.0, -1.0, 0.5, -0.5])
    y = taste[u] * taste[i] + 0.1 * rng.standard_normal(n)
    cols = {c: (u == k).astype(float) for k, c in enumerate(USERS)}
    cols |= {c: (i == k).astype(float) for k, c in enumerate(ITEMS)}
    g = np.where(rng.random(n) < 0.5, "a", "b")
    return pl.DataFrame({**cols, "y": y, "g": g, "w": rng.uniform(0.5, 2.0, n)})


def _fm(**kw) -> dict:
    kw = {"n_factors": 4, "learning_rate": 0.05, "half_life": float("inf"), "seed": 1, **kw}
    return rp.spec.fm("m", targets=["y"], features=USERS + ITEMS, **kw)


def _tail_mae(out: pl.DataFrame, name: str = "m") -> float:
    return float(out.unnest(name)["resid_y"].tail(1_000).abs().mean())


@pytest.mark.parametrize("fields", [None, ["user"] * 4 + ["item"] * 4])
def test_a_pair_no_linear_fit_sees_is_learned(fields):
    df = _ratings()
    fm = _tail_mae(rp.ModelBank([_fm(fields=fields)]).fit_predict(df))
    sgd = rp.spec.sgd("s", targets=["y"], features=USERS + ITEMS, half_life=float("inf"))
    linear = _tail_mae(rp.ModelBank([sgd]).fit_predict(df), "s")
    # The noise's MAE is 0.08; the linear fit's floor is the interaction's.
    assert fm < 0.12 < 0.4 < linear, (fm, linear)


def test_chunks_and_a_save_change_nothing():
    df = _ratings(1_500)
    # `coef` on every row: by default it comes at each chunk's end.
    spec = _fm(
        group="g", weight="w", schedule="adagrad", fields=["u"] * 4 + ["i"] * 4, coef_every=0
    )
    whole = rp.ModelBank([spec]).fit_predict(df)
    for size in (1, 7, 250):
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df[s : s + size]) for s in range(0, df.height, size)]
        assert pl.concat(parts).equals(whole), size
    warm = rp.ModelBank([spec])
    first = warm.fit_predict(df[:600])
    second = rp.ModelBank.load_bytes(warm.save_bytes()).fit_predict(df[600:])
    assert pl.concat([first, second]).equals(whole)


def test_each_group_draws_its_own_latents():
    df = _ratings(200)
    spec = _fm(group="g", min_weight=0)
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    # A group's first prediction is its latents' alone (the weights are 0):
    # two groups, two sets of draws.
    first = out.group_by("g", maintain_order=True).first()
    assert first["pred_y"].n_unique() == 2, first
    # The draws are the group's: the same whatever rows come before.
    alone = rp.ModelBank([spec]).fit_predict(df.filter(pl.col("g") == "b")).unnest("m")
    assert alone["pred_y"][0] == first.filter(pl.col("g") == "b")["pred_y"][0]


@pytest.mark.parametrize(
    ("skipped", "half_life"),
    [
        # A null target still ages the clock, so only without a decay is a
        # run without those rows the same run.
        (pl.col("y").is_null(), float("inf")),
        # A zero-weight row moves no clock (hard rule 9): under a decay too.
        (pl.col("w") == 0.0, 50.0),
    ],
)
def test_a_null_target_and_a_zero_weight_row_teach_nothing(skipped, half_life):
    df = _ratings(400).with_columns(
        y=pl.when(pl.int_range(pl.len()) % 5 == 0).then(None).otherwise(pl.col("y")),
        w=pl.when(pl.int_range(pl.len()) % 7 == 0).then(0.0).otherwise(pl.col("w")),
    )
    spec = _fm(weight="w", half_life=half_life, min_weight=0)
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    kept = df.with_row_index().filter(~skipped)
    alone = rp.ModelBank([spec]).fit_predict(kept.drop("index")).unnest("m")
    # The rows that teach are the same rows, so each prediction is too.
    got = out["pred_y"].gather(kept["index"]).to_numpy()
    np.testing.assert_array_equal(got, alone["pred_y"].to_numpy())


def test_logistic_is_a_probability_against_a_label():
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, (4_000, 2))
    hit = (x[:, 0] * x[:, 1] > 0).astype(float)
    df = pl.DataFrame({"a": x[:, 0], "b": x[:, 1], "hit": hit})
    spec = rp.spec.fm(
        "m", targets=["hit"], features=["a", "b"], loss="logistic", n_factors=2,
        learning_rate=0.1, half_life=float("inf"),
    )  # fmt: skip
    p = rp.ModelBank([spec]).fit_predict(df).unnest("m")["pred_hit"].tail(1_000).to_numpy()
    assert ((p >= 0.0) & (p <= 1.0)).all()
    assert ((p > 0.5) == (hit[-1_000:] > 0.5)).mean() > 0.9


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        (dict(n_factors=0), "n_factors"),
        (dict(init_std=0.0), "init_std"),
        (dict(learning_rate=0.0), "learning_rate"),
        (dict(l2_latent=-1.0), "l2_latent"),
        (dict(power=0.5), "power is inv_scaling's"),
        (dict(fields=["a"]), "fields gives 1 labels for 8 features"),
        (dict(n_factors=1_000, fields=[str(k) for k in range(8)]), "max_state_bytes"),
        (dict(loss="hinge"), "loss"),
    ],
)
def test_each_setting_is_refused_by_name(kw, says):
    with pytest.raises(ValueError, match=says):
        rp.ModelBank([_fm(**kw)])
