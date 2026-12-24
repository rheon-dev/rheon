"""``sgt_regressor``: the stochastic gradient tree regressor through the bank.

The arithmetic is held in the core (``crates/rheon-core/tests/sgt_oracle.rs``
and the modules' own tests: the gradient and Hessian statistics and their
merge against two-pass sample moments, the loss change and its F-test
against the definitions longhand, river 0.26.1's ``SGTRegressor`` on
piecewise and smooth targets; ``sgt_units.rs``: the units of the weights and
the target, and both sides of each threshold). Here:

- on a piecewise-constant target the tree reaches the noise floor;
- each target is its own tree: a null on one leaves the other alone;
- a factor on the weights changes no output, a factor on the target or a
  shift of it carries to the predictions, alone and under bagging;
- a leaf steps its value exactly where ``scipy``'s one-sample ``t`` test of
  its errors passes at ``delta``;
- a stream with nothing to find is left at its mean, and a linear signal is
  followed closer than ``scikit-learn``'s mean does and within a stated
  factor of its cross-validated tree;
- the stream contracts: chunk invariance, null targets, zero-weight rows
  (hard rule 9), save and resume to the bit;
- refusals;
- a 50-seed grid against river's ``SGTRegressor`` in the oracle ledger, on
  the same piecewise rows with the same quantizer: the per-seed relative
  difference of the tail MAE. River tests a split against leaving the leaf
  as it is, ours against the leaf's own step, so the trees differ; river
  also keeps its last attempt's count across a step of the leaf's value, so
  its tests come further apart each time, and it mostly lags.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river.tree import SGTRegressor
from river.tree.splitter import DynamicQuantizer
from scipy import stats
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 2_000
TAIL = slice(500, None)
FEATURES = ["x0", "x1", "x2"]


def _regions(seed: int, n: int = N) -> pl.DataFrame:
    """Four regions of constant level, with uniform noise of MAE 0.05."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 3))
    base = np.where(
        x[:, 0] > 0.0, np.where(x[:, 1] > 0.0, 3.0, 1.0), np.where(x[:, 2] > 0.0, -1.0, -3.0)
    )
    y = base + 0.2 * (rng.uniform(size=n) - 0.5)
    z = np.sin(2.0 * x[:, 0]) + 0.1 * rng.standard_normal(n)
    return pl.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y, "z": z, "w": rng.uniform(0.5, 2.0, n)}
    )


def _reg(**kw) -> dict:
    return rp.spec.sgt_regressor(
        "m",
        targets=kw.pop("targets", ["y"]),
        features=FEATURES,
        delta=kw.pop("delta", 0.01),
        grace_period=kw.pop("grace_period", 50.0),
        gamma=kw.pop("gamma", 0.5),
        **kw,
    )


def _tail_mae(out: pl.Series, target: str = "y") -> float:
    return float(out.struct.field(f"resid_{target}")[TAIL].abs().mean())  # type: ignore[arg-type]


def test_a_piecewise_target_reaches_the_noise_floor():
    maes = [_tail_mae(rp.ModelBank([_reg()]).fit_predict(_regions(s))["m"]) for s in range(5)]
    # The noise's own MAE is 0.05; measured 0.050 to 0.051.
    assert max(maes) < 0.06, maes


def test_each_target_is_its_own_tree():
    df = _regions(1)
    both = rp.ModelBank([_reg(targets=["y", "z"])]).fit_predict(df)["m"]
    alone = rp.ModelBank([_reg(targets=["y"])]).fit_predict(df)["m"]
    assert both.struct.field("pred_y").equals(alone.struct.field("pred_y"), null_equal=True)
    holed = df.with_columns(z=pl.when(pl.int_range(pl.len()) % 7 == 3).then(None).otherwise("z"))
    got = rp.ModelBank([_reg(targets=["y", "z"])]).fit_predict(holed)["m"]
    assert got.struct.field("pred_y").equals(both.struct.field("pred_y"), null_equal=True)
    assert not got.struct.field("pred_z").equals(both.struct.field("pred_z"), null_equal=True)


#: Factors no power of two divides out, from 1e-6 to 1e6.
FACTORS = (1e-6, 1e-3, 0.3, 7.0, 1e3, 1e6)


def _pred(df: pl.DataFrame, spec: dict) -> np.ndarray:
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()


@pytest.mark.parametrize("bagged", [False, True])
def test_the_units_of_the_weights_and_the_target_change_nothing(bagged: bool):
    df = _regions(7, n=1_500)

    def spec() -> dict:
        kw = dict(targets=["y"], features=FEATURES, weight="w")
        tree = dict(delta=0.01, grace_period=50.0)
        if not bagged:
            return rp.spec.sgt_regressor("m", **kw, **tree)
        base = rp.spec.sgt_regressor("b", targets=["y"], features=FEATURES, **tree)
        return rp.spec.online_bagging_regressor("m", **kw, base=base["model"], n_models=3, seed=5)

    one = _pred(df, spec())
    assert np.nanstd(one[TAIL]) > 1.5  # it split: the levels are 2 apart
    for c in FACTORS:
        weights = _pred(df.with_columns(pl.col("w") * c), spec())
        np.testing.assert_allclose(weights, one, rtol=0.0, atol=1e-12)
        target = _pred(df.with_columns(pl.col("y") * c), spec())
        np.testing.assert_allclose(target / c, one, rtol=0.0, atol=1e-12)
        # The shift's own rounding, 2^-53 of it, reaches each target.
        shifted = _pred(df.with_columns(pl.col("y") + c), spec())
        np.testing.assert_allclose(shifted - c, one, rtol=0.0, atol=1e-12 + 1e-14 * c)


@pytest.mark.parametrize("side", [1.0 - 1e-6, 1.0 + 1e-6])
def test_a_leaf_steps_where_scipys_t_test_of_its_errors_passes(side: float):
    # One leaf (its feature is constant, so no cut parts it) that starts at 0:
    # at its 40th row it tests that its mean error is 0. A level a millionth
    # above that test's p steps it, a millionth below leaves it.
    y = np.random.default_rng(8).normal(0.6, 1.0, 41)
    p = stats.ttest_1samp(y[:40], 0.0).pvalue
    assert 1e-3 < p < 0.2
    df = pl.DataFrame({"x0": np.ones(41), "y": y})
    spec = rp.spec.sgt_regressor(
        "m",
        targets=["y"],
        features=["x0"],
        delta=p * side,
        grace_period=40.0,
        init_pred=0.0,
        lambda_value=0.25,
    )
    got = _pred(df, spec)[40]
    want = y[:40].mean() / 1.25 if side > 1.0 else 0.0
    assert got == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("side", [1.0 - 1e-6, 1.0 + 1e-6])
@pytest.mark.parametrize("fewer", ["quieter", "noisier"])
def test_a_leaf_splits_where_both_of_scipys_t_tests_pass(fewer: str, side: float):
    # A feature of two values has one cut. A row's slope is the change of its
    # side's step times its own error, d = v g with g = mean - y and v the
    # side's step -mean(g) / 1.25. One test is scipy's that d averages 0; the
    # other scipy's of two samples of one variance, on the sides' errors. The
    # second is the harder where the fewer rows are the quieter, the first
    # where they are the noisier. A level a millionth above the larger p
    # splits the leaf, a millionth below leaves it.
    r = np.random.default_rng(1)
    x = np.tile([0.0, 1.0, 1.0, 1.0, 1.0, 1.0], 20)
    sd = np.where(x == 0.0, 0.3, 1.5) if fewer == "quieter" else np.where(x == 0.0, 1.5, 0.3)
    y = 3.0 + 0.7 * x + sd * r.standard_normal(120)
    g = y.mean() - y
    step = {v: -g[x == v].mean() / 1.25 for v in (0.0, 1.0)}
    d = np.where(x == 1.0, step[1.0], step[0.0]) * g
    rows = stats.ttest_1samp(d, 0.0).pvalue
    one_law = stats.ttest_ind(g[x == 0.0], g[x == 1.0]).pvalue
    assert (one_law > 5.0 * rows) if fewer == "quieter" else (rows > 5.0 * one_law)
    df = pl.DataFrame({"x0": np.append(x, 1.0), "y": np.append(y, 0.0)})
    spec = rp.spec.sgt_regressor(
        "m",
        targets=["y"],
        features=["x0"],
        delta=max(rows, one_law) * side,
        grace_period=120.0,
        lambda_value=0.25,
        gamma=0.0,
    )
    got = _pred(df, spec)[120]
    want = y.mean() + (step[1.0] if side > 1.0 else 0.0)
    assert d.mean() < 0.0
    assert got == pytest.approx(want, rel=1e-12)


def test_a_stream_with_nothing_to_find_is_left_at_its_mean():
    for seed in range(5):
        rng = np.random.default_rng(900 + seed)
        x = rng.uniform(-1.0, 1.0, (4_000, 3))
        df = pl.DataFrame({f: x[:, j] for j, f in enumerate(FEATURES)}).with_columns(
            y=pl.Series(5.0 + rng.standard_normal(4_000))
        )
        got = _pred(df, rp.spec.sgt_regressor("m", targets=["y"], features=FEATURES))
        before = df["y"].cum_sum() / pl.int_range(1, 4_001, eager=True)
        np.testing.assert_allclose(got[1:], before[:-1].to_numpy(), rtol=1e-12)


def test_beside_scikit_learns_tree_on_a_linear_signal():
    """The root mean squared error against the truth on the second half, the
    batch tree fitted on the first with its size cross-validated."""
    n, ours, trees, means = 20_000, [], [], []
    for seed in range(4):
        rng = np.random.default_rng(60 + seed)
        x = rng.uniform(-1.0, 1.0, (n, 3))
        truth = x @ np.array([1.0, -0.5, 0.25])
        y = truth + rng.standard_normal(n)
        df = pl.DataFrame({f: x[:, j] for j, f in enumerate(FEATURES)}).with_columns(y=pl.Series(y))
        half = slice(n // 2, None)
        got = _pred(df, rp.spec.sgt_regressor("m", targets=["y"], features=FEATURES))
        ours.append(np.sqrt(np.mean((got[half] - truth[half]) ** 2)))
        search = GridSearchCV(
            DecisionTreeRegressor(random_state=0), {"min_samples_leaf": [50, 100, 200, 400]}, cv=4
        ).fit(x[: n // 2], y[: n // 2])
        trees.append(np.sqrt(np.mean((search.predict(x[half]) - truth[half]) ** 2)))
        means.append(np.std(truth))
    # Measured: 0.24, the batch tree 0.19, predicting the mean 0.66.
    assert np.mean(ours) < 0.5 * np.mean(means), (ours, means)
    assert np.mean(ours) < 1.4 * np.mean(trees), (ours, trees)


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _regions(3, n=1_200)
    spec = _reg(weight="w", grace_period=30.0)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["y"].to_list())]
    df = df.with_columns(pl.Series("y", values))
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
    df = _regions(4)
    spec = _reg(targets=["y", "z"])
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "sgt.state")
    rest = rp.ModelBank.load(tmp_path / "sgt.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_refusals():
    with pytest.raises(ValueError, match="half_life"):
        _reg(half_life=50.0)
    with pytest.raises(ValueError, match="delta"):
        _reg(delta=1.0)
    with pytest.raises(ValueError, match="lambda_value"):
        _reg(lambda_value=-1.0)
    with pytest.raises(ValueError, match="max_bins"):
        _reg(max_bins=1)
    with pytest.raises(ValueError, match="radius"):
        _reg(radius=0.0)
    with pytest.raises(ValueError, match="max_state_bytes"):
        _reg(max_state_bytes=100)


GRID_SEEDS = tuple(range(50))


def _ours(seed: int) -> float:
    spec = _reg(lambda_value=0.1, radius=0.25, std_prop=0.25)
    return _tail_mae(rp.ModelBank([spec]).fit_predict(_regions(3_000 + seed))["m"])


def _rivers(seed: int) -> float:
    df = _regions(3_000 + seed)
    model = SGTRegressor(
        delta=0.01,
        grace_period=50,
        lambda_value=0.1,
        gamma=0.5,
        feature_quantizer=DynamicQuantizer(radius=0.25, std_prop=0.25),
    )
    errs = []
    for i, row in enumerate(df.select(*FEATURES, "y").iter_rows()):
        x = dict(zip(FEATURES, row[:3], strict=True))
        p = model.predict_one(x)
        if i >= TAIL.start:
            errs.append(abs(row[3] - p))
        model.learn_one(x, row[3])
    return float(np.mean(errs))


ledger.guard("river_parity", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid against river SGTRegressor")
def test_river_parity_50_seed_grid():
    gaps = [_ours(s) / _rivers(s) - 1.0 for s in GRID_SEEDS]
    ledger.record("river_parity", "tail_mae_relative_to_rivers", gaps, ideal=0.0)
    # Measured: ours the lower by 6% on average and by up to 49%, where
    # river's tests drift apart, and the higher by at most 1%.
    assert float(np.mean(gaps)) < 0.0, np.mean(gaps)
    assert max(gaps) < 0.02, max(gaps)
