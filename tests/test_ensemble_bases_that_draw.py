"""Bases that draw random numbers of their own, under the online wrappers.

A Hoeffding adaptive tree weights each row at its leaf by a Poisson draw
(``bootstrap_sampling``, on by default). Under ``online_bagging_classifier``,
``online_bagging_regressor`` and ``online_boosting_classifier`` each member
draws from a stream of its own. That the streams share no draw, a replaced
member's included, is held in the core against lone trees built on each stream
(``crates/rheon-core/tests/model_contract/member_streams.rs``) and against
NumPy's Philox (``crates/rheon-core/src/philox.rs``). Here, through the bank:

- the stream contracts over a base that draws: chunk invariance, zero-weight
  rows (hard rule 9), save and resume to the bit, groups drawing apart;
- the base's seed is the wrapper's unless its table sets one;
- the oracle: river 0.26.1's ``BaggingClassifier`` over
  ``HoeffdingAdaptiveTreeClassifier`` on the same rows, the log loss paired
  over 50 streams.

River's rule for a resampled row is ``k`` calls, ours one step at ``k`` times
the weight, as the adaptive tree takes a weight. On a stream that does not
change the two agree. After a change a tree's detectors see ``k`` errors under
river's rule and one under ours, so there the second opinion is river's trees
under one call at weight ``k``, which ours must be no worse than.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import polars as pl
import pytest
from river import ensemble, tree
from river.utils.random import poisson

from rheon import polars as rp

TIER = "mixed"

FEATURES = ["x0", "x1", "x2", "x3"]
KINDS = ["bagging_classifier", "bagging_regressor", "boosting_classifier"]
CLF = {"type": "hat_classifier", "grace_period": 50.0, "delta": 1e-4}
REG = {"type": "hat_regressor", "grace_period": 50.0, "delta": 1e-4}


def _frame(seed: int, n: int = 1_500, flip: bool = True) -> pl.DataFrame:
    """A curved boundary with a twentieth of the labels wrong, turned over
    halfway under ``flip``, and a numeric target on the same score."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 4))
    sign = np.where(flip & (np.arange(n) >= n // 2), -1.0, 1.0)
    score = sign * (x[:, 0] * x[:, 1] + 0.6 * x[:, 2] - 0.3 * x[:, 3])
    lab = (score > 0) ^ (rng.uniform(size=n) < 0.05)
    return pl.DataFrame(
        {
            **{f: x[:, j] for j, f in enumerate(FEATURES)},
            "lab": np.where(lab, "b", "a"),
            "y": score + 0.1 * rng.standard_normal(n),
            "w": rng.uniform(0.5, 2.0, n),
        }
    )


def _spec(kind: str, base: dict[str, Any] | None = None, **kw: Any) -> dict:
    kw = {"n_models": 4, "method": "adwin", "adwin_delta": 0.05, **kw}
    if kind == "bagging_regressor":
        return rp.spec.online_bagging_regressor(
            "m", features=FEATURES, targets=["y"], base={**REG, **(base or {})}, **kw
        )
    build = getattr(rp.spec, f"online_{kind}")
    return build(
        "m", features=FEATURES, label="lab", classes=["a", "b"], base={**CLF, **(base or {})}, **kw
    )


def _run(spec: dict, df: pl.DataFrame) -> pl.Series:
    return rp.ModelBank([spec]).fit_predict(df)["m"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_base_that_draws_streams(kind, tmp_path):
    """Members are replaced on the way, and neither chunks, rows of weight 0
    nor a save moves a draw."""
    df = _frame(1)
    spec = _spec(kind, weight="w", emit_n_replaced=True)
    one = _run(spec, df)
    assert one.struct.field("n_replaced")[-1] > 0
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)

    zeros = df.head(40).with_columns(w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)

    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "drawing.state")
    rest = rp.ModelBank.load(tmp_path / "drawing.state").fit_predict(df.slice(1_123))["m"]
    assert one.equals(pl.concat([first, rest]), null_equal=True)


@pytest.mark.parametrize("kind", KINDS)
def test_the_draws_are_the_wrappers_seeds_and_the_groups(kind):
    df = _frame(2)
    at_3 = _run(_spec(kind, seed=3), df)
    assert at_3.equals(_run(_spec(kind, {"seed": 3}, seed=3), df), null_equal=True)
    # A seed the table sets is the trees', and moves them alone.
    assert not at_3.equals(_run(_spec(kind, {"seed": 4}, seed=3), df), null_equal=True)
    assert not at_3.equals(
        _run(_spec(kind, {"bootstrap_sampling": False}, seed=3), df), null_equal=True
    )
    two = pl.concat([df.with_columns(g=pl.lit("a")), df.with_columns(g=pl.lit("b"))])
    out = rp.ModelBank([_spec(kind, seed=3, group="g")]).fit_predict(two)
    a, b = (out.filter(pl.col("g") == g)["m"] for g in "ab")
    assert not a.equals(b, null_equal=True)


def test_the_base_draws_and_a_base_with_its_draws_off_does_not():
    """One member under ``"wt"``, whose wrapper's own draws do not read the
    base's seed: that seed moves the output through the tree's draws alone."""
    df = _frame(3, flip=False)
    kw: dict[str, Any] = {"n_models": 1, "method": "leveraging", "leveraging_rule": "wt"}
    draws = [_run(_spec("bagging_classifier", {"seed": s}, **kw), df) for s in (0, 1)]
    off = {"bootstrap_sampling": False}
    still = [_run(_spec("bagging_classifier", {"seed": s, **off}, **kw), df) for s in (0, 1)]
    assert not draws[0].equals(draws[1], null_equal=True)
    assert still[0].equals(still[1], null_equal=True)


# ---------------------------------------------------------------------------
# River

SEEDS = 50


class OneCall(ensemble.BaggingClassifier):
    """River's bagging, a row resampled ``k`` times learned in one call at
    weight ``k``."""

    def learn_one(self, x, y):  # noqa: ANN001, ANN201 (river's signature)
        for m in self:
            if k := poisson(1, self._rng):
                m.learn_one(x, y, w=float(k))


def _log_loss(p: list[float], lab: list[str]) -> float:
    hit = [v if c == "b" else 1.0 - v for v, c in zip(p, lab, strict=True)]
    held = [min(max(v, 1e-15), 1.0 - 1e-15) for v in hit]
    return -math.fsum(map(math.log, held[500:])) / len(held[500:])


def _rivers(bag: type[ensemble.BaggingClassifier], leaf: str, seed: int, df: pl.DataFrame) -> float:
    base = tree.HoeffdingAdaptiveTreeClassifier(
        grace_period=50, delta=1e-4, leaf_prediction=leaf, merit_preprune=False
    )
    model = bag(base, n_models=10, seed=seed)
    # River seeds a tree from the system, or every clone alike: a generator
    # each, so the run repeats and the members draw apart.
    for i, m in enumerate(model.models):
        m._rng = random.Random(1_000 * seed + i)
    p, lab = [], df["lab"].to_list()
    for row, c in zip(df.select(FEATURES).iter_rows(named=True), lab, strict=True):
        p.append(model.predict_proba_one(row).get("b", 0.0) if p else 0.5)
        model.learn_one(row, c)
    return _log_loss(p, lab)


def _ours(leaf: str, seed: int, df: pl.DataFrame) -> float:
    words = {"nb": "naive_bayes", "mc": "majority"}
    base = {"leaf_prediction": words[leaf], "merit_preprune": False}
    out = _run(
        _spec(
            "bagging_classifier",
            base,
            n_models=10,
            method="oza",
            adwin_delta=0.002,
            seed=seed,
            calibration=False,
            min_weight=0.0,
            max_state_bytes=16 << 20,
        ),
        df,
    )
    return _log_loss(out.struct.field("p_b").fill_null(0.5).to_list(), df["lab"].to_list())


def _paired(a: list[float], b: list[float]) -> tuple[float, float]:
    d = np.subtract(a, b)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


@pytest.mark.extended(reason="river's bagged adaptive trees over 50 streams of 1500 rows")
@pytest.mark.parametrize("leaf", ["nb", "mc"])
def test_the_bagged_adaptive_trees_are_rivers(leaf):
    """Without a change in the stream, river's own bagging, within three
    paired standard errors."""
    dfs = [_frame(9_000 + s, flip=False) for s in range(SEEDS)]
    ours = [_ours(leaf, s, df) for s, df in enumerate(dfs)]
    rivers = [_rivers(ensemble.BaggingClassifier, leaf, s, df) for s, df in enumerate(dfs)]
    diff, se = _paired(ours, rivers)
    assert abs(diff) < 3.0 * se, (diff, se)


@pytest.mark.extended(reason="river's bagged adaptive trees over 50 streams of 1500 rows")
@pytest.mark.parametrize("leaf", ["nb", "mc"])
def test_the_bagged_adaptive_trees_follow_a_change_as_rivers_do(leaf):
    """After the classes swap, no worse than river's adaptive trees learning a
    resampled row in one call, as ours do."""
    dfs = [_frame(9_100 + s) for s in range(SEEDS)]
    ours = [_ours(leaf, s, df) for s, df in enumerate(dfs)]
    rivers = [_rivers(OneCall, leaf, s, df) for s, df in enumerate(dfs)]
    diff, se = _paired(ours, rivers)
    assert diff < 3.0 * se, (diff, se)
