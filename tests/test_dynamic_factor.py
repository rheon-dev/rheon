"""``dynamic_factor`` through the bank: what the bank owes every model --
predictions before the row, chunk invariance, a save mid-stream, its wait
named while its start is withheld, its ``coef`` names and its refusals --
and the start's test against independent series.

The filter and smoother at given parameters are held to statsmodels'
``DynamicFactor(...).filter`` and ``.smooth``, and the estimate to
``DynamicFactorMQ.fit``, in ``tests/test_second_opinion_dynamic_factor.py``;
two grids in the oracle ledger hold the estimate's one-step error against the
filter at the true parameters, statsmodels' ``DynamicFactor.filter``: 50
seeds of a fast panel, and persistent factors up to a random walk.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor

import ledger
from rheon import polars as rp

TIER = "mixed"


def _sim(n: int, r: int, rows: int, seed: int, loading: float = 0.8) -> pl.DataFrame:
    """``rows`` rows of ``n`` series on ``r`` factors of a VAR(1) with
    coefficient 0.6, each series a mean and an idiosyncratic variance of its
    own; ``loading = 0`` is independent series."""
    rng = np.random.default_rng(seed)
    lam = rng.normal(0.0, loading, (n, r))
    mu = rng.normal(0.0, 1.0, n)
    sd = np.sqrt(0.3 + 0.1 * np.arange(n))
    f = np.zeros(r)
    ys = np.empty((rows, n))
    for t in range(rows):
        f = 0.6 * f + rng.standard_normal(r)
        ys[t] = mu + lam @ f + sd * rng.standard_normal(n)
    return pl.DataFrame({f"y{i}": ys[:, i] for i in range(n)})


def _spec(df: pl.DataFrame, **kw) -> dict:
    return rp.spec.dynamic_factor("d", targets=df.columns, **{"n_factors": 2, **kw})


def _out(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec], threads=1).fit_predict(df).unnest("d")


def test_predictions_are_out_of_sample():
    """Hard rule 2: changing row ``t``'s value moves no prediction up to
    and including row ``t``, before the start and after it."""
    df = _sim(6, 2, 600, 1)
    spec = _spec(df)
    base = _out(spec, df)["pred_y0"].to_numpy()
    for t in (5, 400):
        y0 = df["y0"].to_numpy().copy()
        y0[t] += 50.0
        moved = df.with_columns(pl.Series("y0", y0))
        pred = _out(spec, moved)["pred_y0"].to_numpy()
        np.testing.assert_array_equal(pred[: t + 1], base[: t + 1])


def test_chunks_and_a_save_mid_stream_change_nothing():
    """Hard rule 3: one chunk or many, and a save and load between two
    chunks, give the same rows to the bit, before the start and after it,
    the smoother's ring and the EM statistics included."""
    df = _sim(6, 2, 900, 2)
    spec = _spec(df, smooth_lag=4, half_life=300.0, coef_every=0)
    whole = rp.ModelBank([spec]).fit_predict(df)
    bank = rp.ModelBank([spec])
    parts = [bank.fit_predict(df[i : min(i + 7, 21)]) for i in range(0, 21, 7)]
    parts += [bank.fit_predict(df[i : min(i + 97, 500)]) for i in range(21, 500, 97)]
    buf = io.BytesIO()
    bank.save(buf)
    loaded = rp.ModelBank.load_bytes(buf.getvalue(), specs=[spec])
    parts.append(loaded.fit_predict(df[500:]))
    assert pl.concat(parts).equals(whole, null_equal=True)


def test_chunks_and_a_save_during_the_trial_change_nothing():
    """The same while a fit is on trial: a weak persistent factor, whose
    trial lasts, in one chunk, a row at a time, and saved and loaded after
    every row."""
    rng = np.random.default_rng(961)
    lam = 0.3 * rng.uniform(0.5, 1.5, 6)
    f, ys = 0.0, np.empty((140, 6))
    for t in range(140):
        f = 0.95 * f + rng.standard_normal()
        ys[t] = lam * f + rng.standard_normal(6)
    df = pl.DataFrame({f"y{i}": ys[:, i] for i in range(6)})
    spec = _spec(df, n_factors=1, smooth_lag=2, half_life=200.0, coef_every=0)
    whole = rp.ModelBank([spec]).fit_predict(df)
    opened = int(np.argmax(whole.unnest("d")["pred_y0"].is_not_null().to_numpy()))
    assert opened > 16, opened
    bank = rp.ModelBank([spec])
    rows = [bank.fit_predict(df[t : t + 1]) for t in range(140)]
    assert pl.concat(rows).equals(whole, null_equal=True)
    bank, rows = rp.ModelBank([spec]), []
    for t in range(140):
        rows.append(bank.fit_predict(df[t : t + 1]))
        buf = io.BytesIO()
        bank.save(buf)
        bank = rp.ModelBank.load_bytes(buf.getvalue(), specs=[spec])
    assert pl.concat(rows).equals(whole, null_equal=True)


def test_the_start_names_its_wait_and_independent_series_never_start():
    """Until the start is accepted nothing is reported and the row says
    why: ``below_warm_rows`` before its first try, then ``not_identified``
    or ``not_converged``. Independent series never beat their own means
    on the rows after a fit; series with factors start, and report from then on."""
    out = _out(_spec(_sim(8, 2, 1500, 3, loading=0.0)), _sim(8, 2, 1500, 3, loading=0.0))
    assert out["pred_y0"].is_null().all()
    reasons = out["withheld_reason"].cast(pl.String)
    assert reasons[0] == "below_warm_rows"
    assert reasons[-1] == "not_identified"
    df = _sim(8, 2, 1500, 3)
    out = _out(_spec(df), df)
    opened = int(np.argmax(out["pred_y0"].is_not_null().to_numpy()))
    assert 0 < opened < 200
    before = set(out["withheld_reason"][:opened].cast(pl.String).to_list())
    assert before <= {
        "below_warm_rows",
        "not_identified",
        "series_fitted_exactly",
        "not_converged",
    }
    assert out["withheld_reason"][opened:].is_null().all()
    assert out["factor0"][opened:].is_not_null().all()


@pytest.mark.parametrize("extra", ["total", "copy"])
def test_a_total_beside_its_parts_is_named_and_leaving_it_out_starts(extra):
    """A series that is the sum of the others, or a copy of one, is fitted
    exactly by the factors: the panel never starts and every row past the
    first tries says so. Without that series it starts."""
    df = _sim(5, 1, 600, 7)
    parts = df.columns
    line = pl.sum_horizontal(parts) if extra == "total" else pl.col(parts[0])
    both = df.with_columns(line.alias("extra"))
    out = _out(_spec(both, n_factors=1), both)
    assert out["pred_y0"].is_null().all()
    reasons = out["withheld_reason"].cast(pl.String)
    assert reasons[0] == "below_warm_rows"
    assert set(reasons[100:]) == {"series_fitted_exactly"}
    assert _out(_spec(df, n_factors=1), df)["pred_y0"][100:].is_not_null().all()


def test_coef_is_named_by_series():
    """``coef`` per series is its intercept, its loading on each factor,
    then its idiosyncratic variance: statsmodels' names without the series."""
    spec = rp.spec.dynamic_factor("m", targets=["a", "b", "c"], n_factors=2)
    index = rp.spec.coef_index(spec)
    assert index["target"].to_list() == [t for t in "abc" for _ in range(4)]
    assert index["term"].to_list()[:4] == ["intercept", "loading.f0", "loading.f1", "sigma2"]
    spec = rp.spec.dynamic_factor("m", targets=["a", "b", "c"], n_factors=1, fit_intercept=False)
    assert rp.spec.coef_index(spec)["term"].to_list()[:2] == ["loading.f0", "sigma2"]


def test_the_output_fields_are_the_factors_after_the_predictions():
    """Per series ``pred`` and ``resid``; the filtered factors; with a
    smoother the smoothed ones and the row they describe."""
    spec = rp.spec.dynamic_factor("m", targets=["a", "b", "c"], n_factors=2, smooth_lag=3)
    names = rp.spec.output_fields(spec)
    for f in ("pred_a", "resid_c", "factor0", "factor1", "smoothed_factor1", "smoothed_for"):
        assert f in names, (f, names)
    plain = rp.spec.output_fields(rp.spec.dynamic_factor("m", targets=["a", "b"], n_factors=1))
    assert "smoothed_factor0" not in plain and "smoothed_for" not in plain


def test_params_are_read_in_statsmodels_order():
    """``params`` is ``DynamicFactor(...).param_names``' order: the given
    model's coefficients are each series' slice of it."""
    rng = np.random.default_rng(4)
    y = rng.standard_normal((40, 3))
    model = DynamicFactor(y, k_factors=1, factor_order=2, exog=np.ones((40, 1)))
    names = model.param_names
    params = np.arange(1.0, len(names) + 1) / 10
    params[-2:] = [0.3, 0.2]
    df = pl.DataFrame({"a": y[:, 0], "b": y[:, 1], "c": y[:, 2]})
    spec = rp.spec.dynamic_factor(
        "d", targets=["a", "b", "c"], n_factors=1, factor_order=2, params=list(params)
    )
    coef = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("d")["coef"][-1].to_list()
    # loading.f1.y<i>, beta.const.y<i>, sigma2.y<i>, per series.
    assert names[:3] == ["loading.f1.y1", "loading.f1.y2", "loading.f1.y3"]
    want = [[params[3 + i], params[i], params[6 + i]] for i in range(3)]
    np.testing.assert_array_equal(np.array(coef), np.array(want).ravel())


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        ({"n_factors": 3}, "fewer than the series"),
        ({"factor_order": 0}, "factor_order must be at least 1"),
        ({"smooth_lag": 0}, "smooth_lag must be at least 1"),
        (
            {"half_life": 50.0, "params": [0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5]},
            "Leave out half_life and lam, or leave out params",
        ),
        ({"params": [0.5]}, "params must hold 10 values"),
        (
            {"params": [0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]},
            "must be stationary",
        ),
        ({"embargo": 2.0, "clock": "t", "gap_cap": 10.0}, "embargo does not apply"),
        ({"max_state_bytes": 300}, "raise max_state_bytes to at least"),
    ],
)
def test_refusals_name_the_setting(kw, words):
    """A setting the model cannot take is refused when the bank is built,
    naming it."""
    args = {"targets": ["a", "b", "c"], "n_factors": 1, **kw}
    with pytest.raises(ValueError, match=words):
        rp.ModelBank([rp.spec.dynamic_factor("m", **args)])


def test_factors_is_an_unknown_parameter():
    """The number of factors is ``n_factors``: ``factors`` is refused as any
    word the model does not know, by the builder and in a spec's own table."""
    with pytest.raises(TypeError, match='takes no parameter "factors"'):
        rp.spec.dynamic_factor("m", targets=["a", "b"], factors=1)
    spec = rp.spec.dynamic_factor("m", targets=["a", "b"], n_factors=1)
    spec["model"]["factors"] = spec["model"].pop("n_factors")
    with pytest.raises(ValueError, match="unknown field `factors`, expected .*`n_factors`"):
        rp.ModelBank([spec])


def test_features_are_refused():
    """The targets are the series; a feature has no place in the model."""
    spec = rp.spec.dynamic_factor("m", targets=["a", "b"], n_factors=1)
    spec["features"] = ["x"]
    with pytest.raises(ValueError, match="dynamic_factor takes no features"):
        rp.ModelBank([spec])


def test_a_null_series_is_left_out_of_its_row():
    """A null target leaves its series out of the row's update and keeps
    the row's place: the other series' predictions on the next row are the
    filter's without it, and the series is predicted on its null row."""
    df = _sim(5, 1, 400, 6)
    spec = _spec(df, n_factors=1)
    holed = df.with_columns(
        pl.when(pl.int_range(pl.len()) % 7 == 3).then(None).otherwise(pl.col("y0")).alias("y0")
    )
    out = _out(spec, holed)
    opened = int(np.argmax(out["pred_y1"].is_not_null().to_numpy()))
    tail = out[opened:]
    assert tail["pred_y0"].is_not_null().all()
    assert tail.filter(pl.col("resid_y0").is_null()).height == holed[opened:]["y0"].null_count()


#: The grid: ten series on two factors, 2,000 rows, the error read over the
#: last 1,000.
GRID_SEEDS = tuple(range(50))
GRID_N, GRID_R, GRID_ROWS, GRID_TAIL = 10, 2, 2000, 1000


def _grid_panel(seed: int) -> tuple[pl.DataFrame, np.ndarray]:
    """``_sim``'s panel and its true parameters in statsmodels' order:
    loadings a series at a time, the means, the variances, the VAR."""
    rng = np.random.default_rng(seed)
    lam = rng.normal(0.0, 0.8, (GRID_N, GRID_R))
    mu = rng.normal(0.0, 1.0, GRID_N)
    params = np.concatenate(
        [lam.ravel(), mu, 0.3 + 0.1 * np.arange(GRID_N), (0.6 * np.eye(GRID_R)).ravel()]
    )
    return _sim(GRID_N, GRID_R, GRID_ROWS, seed), params


def _grid_ours(seed: int) -> np.ndarray:
    df, _ = _grid_panel(seed)
    out = _out(_spec(df), df)
    return out.select(f"pred_{c}" for c in df.columns).to_numpy()


ledger.guard(
    "panel", lambda: [_grid_ours(s)[-GRID_TAIL:] for s in GRID_SEEDS], oracles=["statsmodels"]
)


@pytest.mark.oracle_grid(reason="50-seed grid: one-step error against the filter at the truth")
def test_panel_50_seed_grid():
    """The estimate's one-step mean squared error over the last 1,000 rows,
    relative to the filter's at the true parameters, less one: what learning
    the parameters online costs. Measured: a 95th percentile of
    0.0049 and a worst of 0.0060. A start that left a series between two and
    four residual degrees of freedom, before the floor was four, was slow to
    leave: seed 40 read 0.0168."""
    excess = []
    for seed in GRID_SEEDS:
        df, params = _grid_panel(seed)
        ys = df.to_numpy()
        truth = DynamicFactor(
            ys, k_factors=GRID_R, factor_order=1, exog=np.ones((GRID_ROWS, 1))
        ).filter(params)
        tail = ys[-GRID_TAIL:]
        ours = float(np.nanmean((tail - _grid_ours(seed)[-GRID_TAIL:]) ** 2))
        best = float(np.nanmean((tail - truth.forecasts.T[-GRID_TAIL:]) ** 2))
        excess.append(ours / best - 1.0)
    ledger.record("panel", "excess_mse_over_the_truth", excess, ideal=0.0)
    assert np.mean(excess) < 0.01, np.mean(excess)


#: The persistent grid's cells: the factors' VAR(1) coefficients, one a
#: factor, by the case's name.
PERSISTENT = {
    "phi_60": (0.6,),
    "phi_98": (0.98,),
    "phi_99": (0.99,),
    "random_walk": (1.0,),
    "random_walk_and_phi_50": (1.0, 0.5),
    "phi_98_and_phi_50": (0.98, 0.5),
}
PERSISTENT_MEANS = (0.0, 5.0)
PERSISTENT_SEEDS = tuple(range(8))
PERSISTENT_ROWS = 4000


def _persistent_panel(phis: tuple[float, ...], mean: float, seed: int):
    """Eight series (ten on two factors) of mean ``mean`` and idiosyncratic
    variance 1, loadings uniform on ``(0.5, 1.5)`` with a random sign on
    more than one factor, and the parameters in statsmodels' order."""
    r = len(phis)
    n = 8 if r == 1 else 10
    rng = np.random.default_rng([905, seed, r])
    lam = rng.uniform(0.5, 1.5, (n, r))
    if r > 1:
        lam *= rng.choice([-1.0, 1.0], (n, r))
    eps, noise = (
        rng.standard_normal((PERSISTENT_ROWS, r)),
        rng.standard_normal((PERSISTENT_ROWS, n)),
    )
    f, ys = np.zeros(r), np.empty((PERSISTENT_ROWS, n))
    for t in range(PERSISTENT_ROWS):
        f = np.array(phis) * f + eps[t]
        ys[t] = mean + lam @ f + noise[t]
    params = np.concatenate([lam.ravel(), np.full(n, mean), np.ones(n), np.diag(phis).ravel()])
    return pl.DataFrame({f"y{i}": ys[:, i] for i in range(n)}), params


def _persistent_ours(phis: tuple[float, ...], mean: float, seed: int) -> np.ndarray:
    df, _ = _persistent_panel(phis, mean, seed)
    out = _out(_spec(df, n_factors=len(phis)), df)
    return out.select(f"pred_{c}" for c in df.columns).to_numpy()[PERSISTENT_ROWS // 2 :]


ledger.guard(
    "persistent",
    lambda: [
        _persistent_ours(phis, mean, seed)
        for phis in PERSISTENT.values()
        for mean in PERSISTENT_MEANS
        for seed in PERSISTENT_SEEDS
    ],
    oracles=["statsmodels"],
)


@pytest.mark.oracle_grid(reason="six panels of 16 streams against the filter at the truth")
@pytest.mark.parametrize("cell", PERSISTENT)
def test_persistent_factors_grid(cell):
    """The estimate's one-step squared error over the second half of 4,000
    rows, relative to the filter's at the true parameters, less one, for
    factors up to a random walk and for series of mean 0 and 5. The filter
    starts from a diffuse state, which a random walk has no stationary one
    to replace."""
    phis = PERSISTENT[cell]
    excess = []
    for mean in PERSISTENT_MEANS:
        for seed in PERSISTENT_SEEDS:
            df, params = _persistent_panel(phis, mean, seed)
            ys = df.to_numpy()
            model = DynamicFactor(
                ys,
                k_factors=len(phis),
                factor_order=1,
                exog=np.ones((len(ys), 1)),
                enforce_stationarity=False,
            )
            model.ssm.initialize_approximate_diffuse()
            half = PERSISTENT_ROWS // 2
            best = np.mean((ys - model.filter(params).forecasts.T)[half:] ** 2)
            ours = np.mean((ys[half:] - _persistent_ours(phis, mean, seed)) ** 2)
            excess.append(float(ours / best - 1.0))
    ledger.record("persistent", cell, excess, ideal=0.0)
    print(cell, np.mean(excess), np.max(excess))
    assert np.max(excess) < 0.01, excess
