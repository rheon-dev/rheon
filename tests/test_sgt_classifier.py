"""``sgt_classifier``: the stochastic gradient tree classifier through the
bank.

The arithmetic is held in the core (``crates/rheon-core/tests/sgt_oracle.rs``
and the modules' own tests: the gradient and Hessian statistics and their
merge against two-pass sample moments, the loss change and its F-test
against the definitions longhand, the softmax trees of three classes;
``sgt_units.rs``: the units of the weights, and both sides of each
threshold). Here:

- two classes take one tree of logits, more take one a class under a
  softmax, and the probabilities sum to 1;
- a factor on the weights changes no output, alone, under bagging and under
  boosting;
- the stream contracts: chunk invariance, null labels, zero-weight rows
  (hard rule 9), save and resume to the bit;
- refusals;
- a second opinion against river's ``SGTClassifier``, which passes the
  sigmoid's output through the sigmoid again before it takes the
  log-loss's gradient, so it is no oracle; ours is far the better;
- a 50-seed grid in the oracle ledger against the simulation's own rule: the
  per-seed gap between the tail accuracy of that rule, which the label
  noise caps at about 0.95, and ours.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river.tree import SGTClassifier
from river.tree.splitter import DynamicQuantizer
from scipy import stats

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 2_000
TAIL = slice(500, None)
FEATURES = ["x0", "x1", "x2", "x3"]


def _rule(seed: int, n: int = N) -> pl.DataFrame:
    """A two-level rule over three of four features, 5% of labels flipped;
    ``clean`` is the rule's own class."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 4))
    clean = ((x[:, 0] > 0.0) & (x[:, 1] > -0.3)) | ((x[:, 0] <= 0.0) & (x[:, 2] > 0.3))
    noisy = clean ^ (rng.uniform(size=n) < 0.05)
    return pl.DataFrame(
        {
            **{f: x[:, j] for j, f in enumerate(FEATURES)},
            "lab": np.where(noisy, "yes", "no"),
            "clean": np.where(clean, "yes", "no"),
            "w": rng.uniform(0.5, 2.0, n),
        }
    )


def _clf(**kw) -> dict:
    return rp.spec.sgt_classifier(
        "m",
        features=FEATURES,
        label="lab",
        classes=kw.pop("classes", ["no", "yes"]),
        delta=kw.pop("delta", 0.01),
        grace_period=kw.pop("grace_period", 50.0),
        **kw,
    )


def _accuracy(out: pl.Series, df: pl.DataFrame) -> float:
    hit = out.struct.field("class").cast(pl.String)[TAIL] == df["lab"][TAIL]
    return float(hit.mean())  # type: ignore[arg-type]


def test_two_classes_take_one_tree_and_three_a_softmax():
    df = _rule(1)
    out = rp.ModelBank([_clf()]).fit_predict(df)["m"]
    p = out.struct.field("p_no") + out.struct.field("p_yes")
    np.testing.assert_allclose(p.drop_nulls().to_numpy(), 1.0, atol=1e-12)
    assert out.struct.field("class")[0] is None
    # Measured: 0.915 against the rule's 0.95.
    assert _accuracy(out, df) > 0.9
    x = df["x0"].to_numpy()
    three = df.with_columns(lab=pl.Series(np.where(x < -0.3, "a", np.where(x < 0.3, "b", "c"))))
    got = rp.ModelBank([_clf(classes=["a", "b", "c"])]).fit_predict(three)["m"]
    p3 = sum(got.struct.field(f"p_{c}") for c in "abc")
    np.testing.assert_allclose(p3.drop_nulls().to_numpy(), 1.0, atol=1e-12)  # type: ignore[union-attr]
    assert _accuracy(got, three) > 0.9


@pytest.mark.parametrize("wrapper", [None, "bagging", "boosting"])
def test_a_factor_on_the_weights_changes_nothing(wrapper: str | None):
    df = _rule(7, n=1_500)

    def probs(df: pl.DataFrame) -> np.ndarray:
        if wrapper is None:
            spec = _clf(weight="w")
        else:
            build = getattr(rp.spec, f"online_{wrapper}_classifier")
            spec = build(
                "m",
                features=FEATURES,
                label="lab",
                classes=["no", "yes"],
                weight="w",
                base={"type": "sgt_classifier", "delta": 0.01, "grace_period": 50.0},
                n_models=3,
                seed=5,
            )
        return rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("p_yes").to_numpy()

    one = probs(df)
    assert np.nanstd(one) > 0.1  # it learned: the probabilities differ by row
    for c in (1e-6, 1e-3, 0.3, 7.0, 1e3, 1e6):
        got = probs(df.with_columns(pl.col("w") * c))
        np.testing.assert_allclose(got, one, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("side", [1.0 - 1e-6, 1.0 + 1e-6])
@pytest.mark.parametrize(("few", "many"), [(1, 7), (8, 3)])
def test_a_leaf_splits_where_both_of_scipys_t_tests_pass(few: int, many: int, side: float):
    # A side of 20 rows, `few` of them 1, and one of 100, `many` in 20. At a
    # logit f, p its rate, a row has g = p - label and h = p (1 - p). The
    # leaf's own step is u, a side's v, and the slope of a row's loss from the
    # one to the other d = (v - u)(g + u h). One test is scipy's that d averages
    # 0; the other scipy's of two samples of one variance, on the sides' g,
    # the harder where the fewer rows are nearly all of one class. A level a
    # millionth above the larger p splits the leaf, a millionth below leaves it.
    x = np.repeat([0.0, 1.0], [20, 100])
    label = np.append(np.arange(20) < few, np.arange(100) % 20 < many).astype(int)
    f, lam = np.log(label.mean() / (1.0 - label.mean())) + 0.1, 0.25
    p = 1.0 / (1.0 + np.exp(-f))
    g, h = p - label, p * (1.0 - p)
    u = -g.mean() / (h + lam)
    step = {v: -g[x == v].mean() / (h + lam) for v in (0.0, 1.0)}
    d = (np.where(x == 1.0, step[1.0], step[0.0]) - u) * (g + u * h)
    rows = stats.ttest_1samp(d, 0.0).pvalue
    one_law = stats.ttest_ind(g[x == 0.0], g[x == 1.0]).pvalue
    assert (one_law > 1.5 * rows) if few < many else (rows > 1.5 * one_law)
    # The leaf's own test fails at either level, so what is left stays at f.
    level = max(rows, one_law)
    assert d.mean() < 0.0 and stats.ttest_1samp(g, 0.0).pvalue > 1.1 * level
    names = np.where(np.append(label, 0) == 1, "yes", "no")
    df = pl.DataFrame({"x0": np.append(x, 1.0), "lab": names})
    spec = rp.spec.sgt_classifier(
        "m",
        features=["x0"],
        label="lab",
        classes=["no", "yes"],
        delta=level * side,
        grace_period=120.0,
        init_pred=f,
        lambda_value=lam,
        gamma=0.0,
    )
    got = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("p_yes")[120]
    logit = f + (step[1.0] if side > 1.0 else 0.0)
    assert got == pytest.approx(1.0 / (1.0 + np.exp(-logit)), rel=1e-12)


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _rule(3, n=1_200)
    spec = _clf(weight="w", grace_period=30.0)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["lab"].to_list())]
    df = df.with_columns(pl.Series("lab", values))
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    # Rows of weight 0, far outside every bin, are predicted and move
    # nothing: no statistic, bin or feature spread.
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df = _rule(4)
    spec = _clf()
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "sgt.state")
    rest = rp.ModelBank.load(tmp_path / "sgt.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_refusals():
    with pytest.raises(TypeError, match="label"):
        rp.spec.sgt_classifier(
            "m",
            features=["x0"],
            label="lab",
            classes=["a", "b"],
            targets=["y"],  # type: ignore[call-arg]
        )
    with pytest.raises(ValueError, match="half_life"):
        _clf(half_life=50.0)
    with pytest.raises(ValueError, match="classes"):
        rp.spec.sgt_classifier("m", features=["x0"], label="lab", classes=["only"])
    with pytest.raises(ValueError, match="gamma"):
        _clf(gamma=-1.0)
    with pytest.raises(ValueError, match="max_state_bytes"):
        _clf(max_state_bytes=100)
    df = _rule(6, n=20).with_columns(lab=pl.lit("other"))
    with pytest.raises(ValueError, match="other"):
        rp.ModelBank([_clf()]).fit_predict(df)


def _rivers(df: pl.DataFrame) -> float:
    model = SGTClassifier(
        delta=0.01,
        grace_period=50,
        feature_quantizer=DynamicQuantizer(radius=0.25, std_prop=0.25),
    )
    hits = []
    for i, row in enumerate(df.select(*FEATURES, "lab").iter_rows()):
        x = dict(zip(FEATURES, row[:4], strict=True))
        y = row[4] == "yes"
        if i >= TAIL.start:
            hits.append(model.predict_one(x) == y)
        model.learn_one(x, y)
    return float(np.mean(hits))


def test_it_beats_rivers_on_the_same_rows():
    ours, theirs = [], []
    for seed in range(6):
        df = _rule(100 + seed)
        ours.append(_accuracy(rp.ModelBank([_clf(radius=0.25)]).fit_predict(df)["m"], df))
        theirs.append(_rivers(df))
    # Measured: 0.91 against river's 0.73, whose gradient is of the
    # sigmoid taken twice.
    assert np.mean(ours) > np.mean(theirs) + 0.1, (ours, theirs)


GRID_SEEDS = tuple(range(50))


def _gap(seed: int) -> float:
    df = _rule(4_000 + seed)
    out = rp.ModelBank([_clf()]).fit_predict(df)["m"]
    rule = float((df["clean"][TAIL] == df["lab"][TAIL]).mean())  # type: ignore[arg-type]
    return rule - _accuracy(out, df)


ledger.guard(
    "rule",
    lambda: [rp.ModelBank([_clf()]).fit_predict(_rule(4_000 + s))["m"] for s in GRID_SEEDS],
)


@pytest.mark.oracle_grid(reason="50-seed grid against the simulation's own rule")
def test_the_rule_50_seed_grid():
    gaps = [_gap(s) for s in GRID_SEEDS]
    ledger.record("rule", "tail_accuracy_below_the_rules", gaps, ideal=0.0)
    assert float(np.mean(gaps)) < 0.05, np.mean(gaps)
