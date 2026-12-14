"""``ar`` through the bank: its coefficients against statsmodels' ``AutoReg``
on the same rows with no decay, and against weighted least squares under
decay; its predictions against ``AutoReg`` fitted on the rows before each
one; and what the bank owes every model -- chunk invariance, a save
mid-stream, zero weights and null targets, a break that empties the lags,
weights as relative evidence, its refusals and its output schema (task 486).

The oracles are statsmodels' ``AutoReg`` (``trend="c"`` or ``"n"``,
``exog=``, ``missing="drop"``) and ``WLS`` on ``lagmat``'s design with the
decay's weights written out by hand.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools.eval_measures import aic as sm_aic
from statsmodels.tools.eval_measures import aicc as sm_aicc
from statsmodels.tsa.ar_model import AutoReg, ar_select_order
from statsmodels.tsa.tsatools import lagmat

from rheon import polars as rp

TIER = "essential"


def _series(n: int, seed: int, phi=(0.55, -0.25), beta: float = 0.8) -> pl.DataFrame:
    """``y = 4 + Σ φ_i y_{t-i} + β x + e`` after 300 rows of burn-in: a
    stationary AR with an exogenous regressor, its mean far from zero."""
    rng = np.random.default_rng(seed)
    p = len(phi)
    y = np.full(n + 300, 5.0)
    x = 1.0 + rng.standard_normal(n + 300)
    e = rng.standard_normal(n + 300)
    for t in range(p, n + 300):
        y[t] = 4.0 + sum(phi[i] * y[t - 1 - i] for i in range(p)) + beta * x[t] + e[t]
    return pl.DataFrame({"t": np.arange(n, dtype=float), "x": x[300:], "y": y[300:]})


def _out(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df).unnest("a")


def _last_coef(out: pl.DataFrame) -> np.ndarray:
    """The coefficients after the last row: one target's, flat."""
    return np.asarray(out["coef"][-1].to_list())


def _rel(got, want) -> float:
    got, want = np.asarray(got), np.asarray(want)
    return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))


@pytest.mark.parametrize(
    ("lags", "exog"), [(2, False), (2, True), ([1, 3], True), (5, False), ([1, 2, 12], True)]
)
def test_no_decay_is_autoreg_on_the_same_rows(lags, exog):
    """With no decay and no ridge the coefficients are ``AutoReg``'s:
    ``(const, lags..., exog...)`` in the same order, to 1e-9 relative over
    5,000 rows."""
    df = _series(5000, 1)
    spec = rp.spec.ar(
        "a", targets=["y"], lags=lags, features=["x"] if exog else None, half_life=float("inf")
    )
    got = _last_coef(_out(spec, df))
    want = (
        AutoReg(
            df["y"].to_numpy(),
            lags=lags,
            trend="c",
            exog=df["x"].to_numpy()[:, None] if exog else None,
        )
        .fit()
        .params
    )
    assert _rel(got, want) < 1e-9, (got, want)


def test_without_an_intercept_it_is_autoreg_trend_n():
    df = _series(3000, 2)
    spec = rp.spec.ar("a", targets=["y"], lags=2, fit_intercept=False, half_life=float("inf"))
    got = _last_coef(_out(spec, df))
    want = AutoReg(df["y"].to_numpy(), lags=2, trend="n").fit().params
    assert len(got) == 2
    assert _rel(got, want) < 1e-9


def test_decay_is_weighted_least_squares_on_the_clock():
    """Under ``half_life`` on an uneven clock, with row weights, the fit is
    ``WLS`` on the lag design with each row weighted ``w 0.5^(age /
    half_life)``, its age on the clock."""
    n, h = 3000, 400.0
    df = _series(n, 3)
    rng = np.random.default_rng(30)
    df = df.with_columns(
        pl.Series("t", np.cumsum(rng.uniform(0.2, 1.8, n))),
        pl.Series("w", rng.uniform(0.5, 1.5, n)),
    )
    spec = rp.spec.ar(
        "a", targets=["y"], lags=2, features=["x"], clock="t", gap_cap=10.0, weight="w", half_life=h
    )
    got = _last_coef(_out(spec, df))
    y, x, t, w = (df[c].to_numpy() for c in ("y", "x", "t", "w"))
    lagged = lagmat(y, 2, trim="both")
    design = np.column_stack([np.ones(n - 2), lagged, x[2:]])
    weights = w[2:] * 0.5 ** ((t[-1] - t[2:]) / h)
    want = WLS(y[2:], design, weights=weights).fit().params
    assert _rel(got, want) < 1e-9, (got, want)


def test_a_prediction_is_autoreg_fitted_on_the_rows_before():
    """Hard rule 2: row ``t``'s prediction is ``AutoReg`` fitted on the rows
    before ``t``, applied to ``t``'s lags and features."""
    df = _series(600, 4)
    spec = rp.spec.ar("a", targets=["y"], lags=2, features=["x"], half_life=float("inf"))
    pred = _out(spec, df)["pred_y"].to_numpy()
    y, x = df["y"].to_numpy(), df["x"].to_numpy()
    for t in (20, 150, 599):
        c = AutoReg(y[:t], lags=2, trend="c", exog=x[:t, None]).fit().params
        want = c[0] + c[1] * y[t - 1] + c[2] * y[t - 2] + c[3] * x[t]
        assert abs(pred[t] - want) <= 1e-9 * abs(want), (t, pred[t], want)
    # Nothing before the lags and a fit of four coefficients: the ring fills
    # on rows 0 and 1, the fit is defined at four learned rows, and the noise
    # gate, ``sqrt(1 + 4 / (n - 5))``, withholds rows to ``n = 9`` learned
    # rows, where it reads ``sqrt(2)``: row 11.
    assert np.isnan(pred[:12]).all() and np.isfinite(pred[12:]).all()


def test_a_null_target_is_not_a_lag():
    """A row whose target is null is not in the series: with no decay the
    fit is ``AutoReg(missing="drop")``'s on the series with those rows
    dropped, and the row is still predicted."""
    df = _series(2000, 5)
    holes = np.arange(2000) % 23 == 7
    df = df.with_columns(pl.when(pl.Series(holes)).then(None).otherwise(pl.col("y")).alias("y"))
    spec = rp.spec.ar("a", targets=["y"], lags=3, half_life=float("inf"))
    out = _out(spec, df)
    y = df["y"].to_numpy().astype(float)
    want = AutoReg(y, lags=3, trend="c", missing="drop").fit().params
    assert _rel(_last_coef(out), want) < 1e-9
    assert out["pred_y"].filter(pl.Series(holes)).drop_nulls().len() > 70


def test_a_zero_weight_row_counts_in_no_clock():
    """Rows of weight 0 -- wild values among them -- leave every other row's
    output, to the bit, as the stream without them gives it, under decay on
    an uneven clock: they are no lag and age nothing. They are predicted."""
    n = 1500
    df = _series(n, 6)
    rng = np.random.default_rng(60)
    zero = rng.uniform(size=n) < 0.1
    zero[:2] = True
    df = df.with_columns(
        pl.Series("t", np.cumsum(rng.uniform(0.5, 1.5, n))),
        pl.Series("w", np.where(zero, 0.0, 1.0)),
        pl.when(pl.Series(zero)).then(1e6).otherwise(pl.col("y")).alias("y"),
    )
    spec = rp.spec.ar(
        "a",
        targets=["y"],
        lags=2,
        features=["x"],
        clock="t",
        gap_cap=10.0,
        weight="w",
        half_life=60.0,
        coef_every=0,
    )
    full = _out(spec, df)
    thin = _out(spec, df.filter(~pl.Series(zero)))
    keep = full.filter(~pl.Series(zero))
    for f in ("pred_y", "weight_sum", "coef"):
        assert keep[f].equals(thin[f], null_equal=True), f
    assert full["pred_y"].filter(pl.Series(zero)).drop_nulls().len() > 100


def test_a_session_change_empties_the_lags_and_keeps_the_fit():
    """On a session change the lags empty: the next two rows of an AR(2) are
    not predicted, and the fit at the end is least squares over each
    session's own rows, its first two only lags."""
    df = _series(1200, 7).with_columns(
        pl.Series("s", np.repeat(["a", "b", "c"], 400)),
        pl.Series("t", np.arange(1200, dtype=float)),
    )
    spec = rp.spec.ar(
        "a",
        targets=["y"],
        lags=2,
        features=["x"],
        clock="t",
        gap_cap=10.0,
        session="s",
        session_gap=1.0,
        half_life=float("inf"),
    )
    out = _out(spec, df)
    pred = out["pred_y"].to_numpy()
    assert np.isnan(pred[[400, 401, 800, 801]]).all()
    assert np.isfinite(pred[[402, 802, 1199]]).all()
    y, x = df["y"].to_numpy(), df["x"].to_numpy()
    rows = [
        (np.r_[1.0, y[t - 1], y[t - 2], x[t]], y[t])
        for s in (0, 400, 800)
        for t in range(s + 2, s + 400)
    ]
    design, target = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    want = np.linalg.lstsq(design, target, rcond=None)[0]
    assert _rel(_last_coef(out), want) < 1e-9


def test_each_target_is_its_own_series():
    """Two targets in one spec are two specs of one target each, to the
    bit."""
    df = _series(800, 8).with_columns(_series(800, 9)["y"].alias("z"))
    kw = dict(lags=[1, 2], features=["x"], half_life=200.0, coef_every=0)
    both = rp.ModelBank([rp.spec.ar("a", targets=["y", "z"], **kw)]).fit_predict(df).unnest("a")
    for j, t in enumerate(("y", "z")):
        one = _out(rp.spec.ar("a", targets=[t], **kw), df)
        assert both[f"pred_{t}"].equals(one[f"pred_{t}"], null_equal=True)
        # four coefficients a target: the intercept, two lags, the feature;
        # from row 10, where both targets have a fit (before it, a target
        # with none reads null inside the other's list)
        coef = both["coef"].list.slice(4 * j, 4).slice(10)
        assert coef.equals(one["coef"].slice(10), null_equal=True)


@pytest.mark.parametrize("kw", [{"half_life": float("inf")}, {"half_life": 50.0, "weight": "w"}])
def test_chunk_invariance(kw):
    df = _series(700, 10).with_columns(
        pl.Series("g", np.where(np.arange(700) % 3 == 0, "a", "b")),
        pl.Series("w", np.where(np.arange(700) % 11 == 4, 0.0, 1.5)),
    )
    s = rp.spec.ar("a", targets=["y"], lags=3, features=["x"], group="g", coef_every=0, **kw)
    one = rp.ModelBank([s]).fit_predict(df)
    for size in (1, 13, 211):
        bank = rp.ModelBank([s])
        many = pl.concat([bank.fit_predict(df.slice(i, size)) for i in range(0, 700, size)])
        assert one.equals(many, null_equal=True), size


def test_a_save_goes_on_to_the_bit():
    """Saved at every depth of the lags -- none, part, full -- and later, a
    bank goes on as the one it was saved from, to the bit."""
    df = _series(500, 11).with_columns(pl.Series("g", np.where(np.arange(500) % 2 == 0, "a", "b")))
    s = rp.spec.ar("a", targets=["y"], lags=[1, 4], features=["x"], group="g", half_life=40.0)
    for cut in (1, 3, 6, 9, 250, 499):
        a = rp.ModelBank([s])
        a.fit_predict(df.slice(0, cut))
        buf = io.BytesIO()
        a.save(buf)
        b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
        rest = df.slice(cut)
        assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut


def test_a_weight_scales_nothing_but_the_weight():
    """Every weight doubled leaves the predictions and the fit where they
    were, to rounding; ``weight_sum`` doubles."""
    df = _series(800, 12).with_columns(pl.Series("w", np.linspace(0.5, 2.0, 800)))
    s = rp.spec.ar("a", targets=["y"], lags=2, weight="w", half_life=100.0, min_weight=0)
    a = _out(s, df)
    b = _out(s, df.with_columns(pl.col("w") * 2.0))
    np.testing.assert_allclose(a["pred_y"].to_numpy(), b["pred_y"].to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(b["weight_sum"].to_numpy(), 2 * a["weight_sum"].to_numpy())


def test_names_match_the_realized_struct():
    df = _series(200, 13).with_columns(pl.col("y").alias("z"))
    for kw in ({}, {"features": ["x"]}, {"fit_intercept": False}):
        spec = rp.spec.ar("a", targets=["y", "z"], lags=[1, 3], half_life=50.0, **kw)
        out = rp.ModelBank([spec]).fit_predict(df)
        assert [f.name for f in out.schema["a"].fields] == rp.spec.output_fields(spec)
    terms = rp.spec.coef_index(
        rp.spec.ar("a", targets=["y"], lags=[1, 3], features=["x"], half_life=50.0)
    )
    assert terms["term"].to_list() == ["intercept", "lag1", "lag3", "x"]


def test_the_state_cap_on_both_sides():
    """An AR(3) of one target and no features holds at most
    ``8·3 + 8(4·4² + 17·4 + 64)`` = 1,592 bytes: taken at that cap, refused
    a byte under it."""
    kw = dict(targets=["y"], lags=3, half_life=50.0)
    rp.ModelBank([rp.spec.ar("a", max_state_bytes=1592, **kw)])
    with pytest.raises(ValueError, match="past max_state_bytes of 1591"):
        rp.spec.ar("a", max_state_bytes=1591, **kw)


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"lags": []}, "at least one lag"),
        ({"lags": [0, 1]}, "at least 1"),
        ({"lags": [2, 1]}, "strictly increasing"),
        ({"lags": [1, 2**20 + 1]}, "at most"),
        ({"lags": 2, "ridge": -1.0}, "ridge must be finite and at least 0"),
        ({"lags": 2, "max_state_bytes": 0}, "above 0"),
        ({"lags": [1, 2**20]}, "past max_state_bytes"),
    ],
)
def test_refusals(kw, says):
    with pytest.raises(ValueError, match=says):
        rp.spec.ar("a", targets=["y"], half_life=50.0, **kw)


def test_se_coef_is_ewridges_least_squares_covariance():
    """``emit_se_coef`` is ``ewridge``'s standard error of the same fit: with
    no decay and unit weights, ``se² / sigma²`` is the diagonal of
    ``(XᵀX)⁻¹`` on the lag design, statsmodels' ``normalized_cov_params``,
    the intercept's included."""
    df = _series(3000, 14)
    spec = rp.spec.ar(
        "a",
        targets=["y"],
        lags=2,
        features=["x"],
        half_life=float("inf"),
        emit_se_coef=True,
        emit_sigma=True,
    )
    out = _out(spec, df)
    se = np.asarray(out["se_coef"][-1].to_list())
    sigma = out["sigma_y"][-1]
    y, x = df["y"].to_numpy(), df["x"].to_numpy()
    design = np.column_stack([np.ones(len(y) - 2), lagmat(y, 2, trim="both"), x[2:]])
    want = np.diag(OLS(y[2:], design).fit().normalized_cov_params)
    # Under the default bound warm-up, `sigma = eps * sqrt(S)` carries the
    # next-row predictive factor while `se_coef` reads `sqrt(S)` (RDG-03).
    n_before = len(y) - 2 - 1
    p = design.shape[1]
    eps = np.sqrt(1.0 + p / (n_before - p - 1.0))
    noise_sd = sigma / eps
    np.testing.assert_allclose(se**2 / noise_sd**2, want, rtol=1e-6)


def _chosen(out: pl.DataFrame, p: int, exog: int) -> int:
    """The order the last row's ``coef`` reports: its last nonzero lag."""
    c = _last_coef(out)
    lags = c[1 : 1 + p]
    nz = np.flatnonzero(lags)
    return int(nz[-1]) + 1 if nz.size else 0


@pytest.mark.parametrize("ic", ["aic", "bic", "hqic"])
@pytest.mark.parametrize("exog", [False, True])
def test_select_is_ar_select_order_with_no_decay(ic, exog):
    """With no decay ``select`` chooses ``ar_select_order``'s order, every
    order fitted on the rows after the first ``maxlag``, on each of twelve
    series whose true orders run 1 to 4; and the fit is ``AutoReg`` at that
    order on the same rows."""
    agree = 0
    for seed in range(12):
        phi = [(0.6,), (0.5, -0.3), (0.4, 0.2, -0.25), (0.3, 0.2, 0.1, -0.2)][seed % 4]
        df = _series(1500, 100 + seed, phi=phi)
        kw = dict(features=["x"]) if exog else {}
        spec = rp.spec.ar("a", targets=["y"], lags=8, select=ic, half_life=float("inf"), **kw)
        out = _out(spec, df)
        y = df["y"].to_numpy()
        x = df["x"].to_numpy()[:, None] if exog else None
        lib = ar_select_order(y, 8, ic=ic, trend="c", exog=x)
        want = max(lib.ar_lags) if lib.ar_lags else 0
        got = _chosen(out, 8, int(exog))
        agree += got == want
        if got == want and want:
            # AutoReg at that order, on the rows after the first 8.
            fit = AutoReg(y, lags=want, trend="c", exog=x, hold_back=8).fit().params
            c = _last_coef(out)
            ours = np.r_[c[: 1 + want], c[9:]]
            assert _rel(ours, fit) < 1e-8, (seed, ours, fit)
    assert agree == 12, f"{ic}: {agree} of 12 orders agree"


@pytest.mark.parametrize("ic", ["aic", "bic", "hqic"])
def test_select_passes_over_an_order_that_passes_through_every_row(ic):
    """On the first rows of white noise fitted up to order 5, the order is
    ``ar_select_order``'s criterion's minimum over the orders that leave a
    residual degree of freedom: at as many rows as order 5 has
    coefficients its fit passes through every row on any data, and its
    criterion, rounding's logarithm, says nothing of the series. The
    library scores that order too (and chose it on every stream);
    ``vector_ar`` takes no such order either."""
    p = 5
    for seed in range(20):
        y = np.random.default_rng(6430 + seed).standard_normal(16)
        for n in range(p + 6, len(y) + 1):
            spec = rp.spec.ar("a", targets=["y"], lags=p, select=ic, half_life=float("inf"))
            got = _chosen(_out(spec, pl.DataFrame({"y": y[:n]})), p, 0)
            crit = getattr(ar_select_order(y[:n], p, ic=ic, trend="c"), ic)
            rows = n - p
            free = {
                (max(k) if k else 0): v for k, v in crit.items() if rows - 1 - len(k or ()) >= 1
            }
            want = min(free, key=free.__getitem__)
            assert got == want, (ic, seed, n, got, free)


@pytest.mark.parametrize("ic", ["aic", "aicc", "bic", "hqic"])
def test_select_under_decay_is_weighted_least_squares_per_order(ic):
    """Under decay and weights, the order is the argmin over WLS fits per
    order (statsmodels) of ``n ln RSS + penalty``, ``n`` Kish's count of the
    decayed weights; checked on six series."""
    h = 300.0
    for seed in range(6):
        df = _series(1200, 200 + seed, phi=(0.5, -0.3))
        rng = np.random.default_rng(seed)
        w = rng.uniform(0.5, 1.5, df.height)
        df = df.with_columns(pl.Series("w", w))
        spec = rp.spec.ar("a", targets=["y"], lags=6, select=ic, weight="w", half_life=h)
        got = _chosen(_out(spec, df), 6, 0)
        y = df["y"].to_numpy()
        n = len(y)
        v = w[6:] * 0.5 ** ((n - 1 - np.arange(6, n)) / h)
        kish = v.sum() ** 2 / (v**2).sum()
        lagged = lagmat(y, 6, trim="both")
        crit = []
        for q in range(7):
            design = np.column_stack([np.ones(n - 6), lagged[:, :q]])
            rss = WLS(y[6:], design, weights=v).fit().ssr
            if ic == "aicc":
                k_full = q + 2
                denom = kish - k_full - 1.0
                val = kish * np.log(rss) + 2.0 * k_full * kish / denom if denom > 0 else np.inf
            else:
                pen = {"aic": 2.0, "bic": np.log(kish), "hqic": 2.0 * np.log(np.log(kish))}[ic]
                val = kish * np.log(rss) + pen * (q + 1)
            crit.append(val)
        assert got == int(np.argmin(crit)), (seed, got, crit)


def test_select_refusals():
    with pytest.raises(ValueError, match="lags must be 1 to the largest"):
        rp.spec.ar("a", targets=["y"], lags=[1, 3], select="bic", half_life=10.0)
    with pytest.raises(ValueError, match="Set ridge to 0"):
        rp.spec.ar("a", targets=["y"], lags=3, select="bic", ridge=0.1, half_life=10.0)
    with pytest.raises(ValueError, match="select"):
        rp.spec.ar("a", targets=["y"], lags=3, select="fpe", half_life=10.0)  # type: ignore[arg-type]


def test_a_window_is_least_squares_on_its_rows():
    """Under ``window_size`` with no decay the fit is least squares on the
    rows less than ``window_size`` old on the clock, each with its lags,
    which may be older than the window: at three rows of an uneven clock."""
    n, w = 1500, 120.0
    df = _series(n, 15)
    rng = np.random.default_rng(16)
    df = df.with_columns(pl.Series("t", np.cumsum(rng.uniform(0.5, 1.5, n))))
    spec = rp.spec.ar(
        "a",
        targets=["y"],
        lags=2,
        features=["x"],
        clock="t",
        gap_cap=10.0,
        half_life=float("inf"),
        window_size=w,
        coef_every=0,
    )
    out = _out(spec, df)
    y, x, t = (df[c].to_numpy() for c in ("y", "x", "t"))
    for end in (400, 901, n - 1):
        rows = [s for s in range(2, end + 1) if t[end] - t[s] < w]
        design = np.column_stack(
            [np.ones(len(rows)), y[np.array(rows) - 1], y[np.array(rows) - 2], x[rows]]
        )
        want = np.linalg.lstsq(design, y[rows], rcond=None)[0]
        assert _rel(np.asarray(out["coef"][end].to_list()), want) < 1e-9, end


@pytest.mark.parametrize("cut", [7, 300, 777])
def test_a_window_saves_and_chunks_to_the_bit(cut):
    df = _series(900, 17).with_columns(pl.Series("g", np.where(np.arange(900) % 2 == 0, "a", "b")))
    s = rp.spec.ar(
        "a",
        targets=["y"],
        lags=3,
        features=["x"],
        group="g",
        half_life=80.0,
        window_size=50.0,
        coef_every=0,
    )
    one = rp.ModelBank([s]).fit_predict(df)
    a = rp.ModelBank([s])
    first = a.fit_predict(df.slice(0, cut))
    buf = io.BytesIO()
    a.save(buf)
    b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
    rest = df.slice(cut)
    got_a, got_b = a.fit_predict(rest), b.fit_predict(rest)
    assert got_a.equals(got_b, null_equal=True)
    assert pl.concat([first, got_a]).equals(one, null_equal=True)


def test_the_window_budget_is_one_for_the_group():
    """Two targets share one budget: a budget the one-target spec runs under
    is refused where two targets' snapshots together pass it."""
    df = _series(600, 18).with_columns(pl.col("y").alias("z"))
    kw = dict(lags=2, half_life=float("inf"), window_size=100.0)
    one = rp.spec.ar("a", targets=["y"], window_budget={"refuse": 0.04}, **kw)
    rp.ModelBank([one]).fit_predict(df)
    two = rp.spec.ar("a", targets=["y", "z"], window_budget={"refuse": 0.04}, **kw)
    with pytest.raises(Exception, match="window_budget"):
        rp.ModelBank([two]).fit_predict(df)


def test_the_first_predictions_are_withheld_by_the_noise_gate():
    """PLAN 584 M12-5: the fit's definiteness opens at as many learned rows
    as coefficients, where it passes through every row; ``ewridge``'s noise
    gate, ``sqrt(2)`` by default, withholds those predictions and the next,
    to ``2p + 1`` learned rows, and ``max_error_inflation`` is taken."""
    rng = np.random.default_rng(4)
    y = np.cumsum(rng.standard_normal(100)) * 0.1 + rng.standard_normal(100)
    df = pl.DataFrame({"y": y})
    inf = float("inf")
    spec = rp.spec.ar("a", targets=["y"], lags=2, half_life=inf)
    out = rp.ModelBank([spec]).fit_predict(df).unnest("a")
    reasons = out["withheld_reason"].cast(pl.Utf8).to_list()
    pred = out["pred_y"].to_list()
    first = next(i for i, p in enumerate(pred) if p is not None)
    # Lags 2 and the intercept: 3 coefficients, defined at 3 learned rows
    # (rows 2 to 4); ``sqrt(1 + 3 / (n - 4))`` is infinite to ``n = 4`` and
    # the gate's ``sqrt(2)`` at ``n = 7``: rows 5 to 9 are withheld, row 10
    # is not.
    assert first == 10
    assert reasons[0] == "below_warm_rows"
    assert reasons[5:10] == ["above_max_error_inflation"] * 5
    loose = rp.spec.ar("a", targets=["y"], lags=2, half_life=inf, max_error_inflation=inf)
    out = rp.ModelBank([loose]).fit_predict(df).unnest("a")
    assert out["pred_y"].to_list()[5] is not None


def test_select_on_sunspots_is_ar_select_orders_own_example():
    """PLAN 584 M12-21: a real series, the yearly sunspot numbers that ship
    with statsmodels and that ``ar_select_order``'s documentation uses.
    With no decay, ``select`` under each criterion chooses the library's
    order from lags 1 to 13 on the same rows, and the fit is ``AutoReg``'s
    at that order."""
    import statsmodels.api as sm

    y = np.asarray(sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"], dtype=float)
    df = pl.DataFrame({"y": y})
    for ic in ("aic", "bic", "hqic"):
        spec = rp.spec.ar("a", targets=["y"], lags=13, select=ic, half_life=float("inf"))
        out = _out(spec, df)
        lib = ar_select_order(y, 13, ic=ic, trend="c")
        want = max(lib.ar_lags) if lib.ar_lags else 0
        assert _chosen(out, 13, 0) == want, ic
        fit = AutoReg(y, lags=want, trend="c", hold_back=13).fit().params
        assert _rel(_last_coef(out)[: 1 + want], fit) < 1e-8, ic


def test_with_spacing_a_lag_is_slots_of_the_clock():
    """PLAN 584 M12-18: with ``spacing`` a lag counts slots of the clock. On
    an hourly clock with one null target and one skipped hour, ``lags=[1, 2,
    24]`` never reads lag 24 from 25 hours back: a row whose lag is a hole
    predicts nothing, and with no decay the fit is least squares on the rows
    whose lags are all values at their true slots (``OLS`` on the lag matrix
    of the series on its hourly grid, holes as NaN, rows with one dropped);
    without ``spacing`` the rows after the hole splice over it and are
    learned so (``AutoReg(missing="drop")``)."""
    import datetime

    n = 1500
    df = _series(n, 11, phi=(0.5, -0.2))
    y = df["y"].to_numpy().astype(float)
    y[400] = np.nan
    t0 = datetime.datetime(2026, 1, 1)
    hours = np.arange(n)
    keep = hours != 900  # the hour the clock skips
    ts = [t0 + datetime.timedelta(hours=int(h)) for h in hours[keep]]
    frame = pl.DataFrame({"t": ts, "y": y[keep]})
    spec = rp.spec.ar(
        "a",
        targets=["y"],
        lags=[1, 2, 24],
        spacing="1h",
        half_life=float("inf"),
        clock="t",
        gap_cap="10h",
    )
    out = _out(spec, frame)
    grid = y.copy()
    grid[900] = np.nan
    lags = np.column_stack([np.r_[np.full(k, np.nan), grid[:-k]] for k in (1, 2, 24)])
    ok = np.isfinite(grid) & np.all(np.isfinite(lags), axis=1)
    ok[:24] = False
    fit = OLS(grid[ok], np.column_stack([np.ones(ok.sum()), lags[ok]])).fit().params
    assert _rel(_last_coef(out), fit) < 1e-8
    # The rows that read a hole predict nothing.
    reads_hole = ~np.all(np.isfinite(lags), axis=1)
    pred = out["pred_y"].to_numpy()
    assert np.all(np.isnan(pred[reads_hole[keep] & (hours[keep] > 30)]))


@pytest.mark.parametrize("exog", [False, True])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_select_aicc_matches_statsmodels_eval_measures(exog, fit_intercept):
    """At unit weights ``select="aicc"`` picks the argmin of
    ``statsmodels.tools.eval_measures.aicc`` (Hurvich & Tsai 1989, counting the
    mean parameters plus the innovation variance) across orders ``0..=p``, with
    and without exogenous features and intercept, and matches ``AutoReg`` at
    the chosen order."""
    pmax = 6
    trend = "c" if fit_intercept else "n"
    smaller_than_aic = 0
    for n_rows, seed_base, count in ((28, 700, 12), (250, 800, 6)):
        for offset in range(count):
            seed = seed_base + offset
            phi = [(0.5,), (0.5, -0.3), (0.3, 0.2, -0.2)][seed % 3]
            df = _series(n_rows, seed, phi=phi)
            kw: dict = dict(features=["x"]) if exog else {}
            spec_aicc = rp.spec.ar(
                "a",
                targets=["y"],
                lags=pmax,
                select="aicc",
                fit_intercept=fit_intercept,
                half_life=float("inf"),
                **kw,
            )
            out_aicc = _out(spec_aicc, df)
            y = df["y"].to_numpy()
            x = df["x"].to_numpy()[:, None] if exog else None
            vals = []
            fits = []
            for q in range(pmax + 1):
                fit = AutoReg(y, lags=q, trend=trend, exog=x, hold_back=pmax).fit()
                k_full = len(fit.params) + 1
                val = float(sm_aicc(fit.llf, fit.nobs, k_full))
                if np.isfinite(val):
                    assert abs(fit.aicc - val) < 1e-11
                    expected_gap = 2.0 * k_full * (k_full + 1.0) / (fit.nobs - k_full - 1.0)
                    got_gap = val - float(sm_aic(fit.llf, fit.nobs, k_full))
                    assert abs(got_gap - expected_gap) < 1e-11
                vals.append(val)
                fits.append(fit)
            want = int(np.argmin(vals))
            c = _last_coef(out_aicc)
            i0 = int(fit_intercept)
            nz = np.flatnonzero(c[i0 : i0 + pmax])
            got = int(nz[-1]) + 1 if nz.size else 0
            assert got == want, (seed, n_rows, got, want, vals)
            if want or exog or fit_intercept:
                ours = np.r_[c[: i0 + want], c[i0 + pmax :]]
                assert _rel(ours, fits[want].params) < 1e-8
            if n_rows == 28:
                spec_aic = rp.spec.ar(
                    "a",
                    targets=["y"],
                    lags=pmax,
                    select="aic",
                    fit_intercept=fit_intercept,
                    half_life=float("inf"),
                    **kw,
                )
                c_aic = _last_coef(_out(spec_aic, df))
                nz_aic = np.flatnonzero(c_aic[i0 : i0 + pmax])
                got_aic = int(nz_aic[-1]) + 1 if nz_aic.size else 0
                if got < got_aic:
                    smaller_than_aic += 1
    assert smaller_than_aic >= 1, "AICc should penalize higher orders more than AIC on small n"


def test_select_aicc_guard_excludes_ineligible_orders():
    """Candidates with ``n - K - 1 <= 0`` (``K = regressors + intercept + 1``)
    are never chosen by ``ar(select="aicc")``, both at small unit-weight sample
    sizes and under short half-lives; when no order is eligible the row stays
    withheld as ``not_identified``."""
    p = 5
    for seed in range(15):
        y = np.random.default_rng(9100 + seed).standard_normal(18)
        for n in range(p + 3, len(y) + 1):
            spec = rp.spec.ar(
                "a",
                targets=["y"],
                lags=p,
                select="aicc",
                half_life=float("inf"),
                max_error_inflation=float("inf"),
            )
            out = _out(spec, pl.DataFrame({"y": y[:n]}))
            rows = n - p
            vals = {}
            for q in range(p + 1):
                k_full = q + 2
                if rows - k_full - 1 > 0:
                    fit = AutoReg(y[:n], lags=q, trend="c", hold_back=p).fit()
                    vals[q] = float(sm_aicc(fit.llf, fit.nobs, k_full))
            last_coef = out["coef"][-1]
            if last_coef is None:
                # System not yet definite or no eligible order.
                continue
            got = _chosen(out, p, 0)
            assert rows - (got + 2) - 1 > 0, (seed, n, got)
            if vals:
                assert got == min(vals, key=vals.__getitem__), (seed, n, got, vals)

    # Short half-life (h=2 => steady-state Kish n ~ 6.3): orders 4..6 have
    # n - (q + 2) - 1 <= 0 and must never be chosen.
    df = _series(200, 9201, phi=(0.4,))
    spec_short = rp.spec.ar(
        "a",
        targets=["y"],
        lags=6,
        select="aicc",
        half_life=2.0,
        coef_every=0,
        max_error_inflation=float("inf"),
    )
    out_short = _out(spec_short, df)
    chosen_orders = []
    for row in out_short["coef"].to_list():
        if row is None:
            continue
        nz = np.flatnonzero(row[1:7])
        q = int(nz[-1]) + 1 if nz.size else 0
        chosen_orders.append(q)
        assert q <= 3, f"ineligible order {q} chosen at half_life=2.0"
    assert chosen_orders, "expected eligible orders 0..3 to be selected at half_life=2.0"

    # Very short half-life (h=0.4 => Kish n < 2.2 < 3): even order 0 fails
    # n - 2 - 1 > 0, so predictions stay withheld as not_identified.
    spec_tiny = rp.spec.ar(
        "a",
        targets=["y"],
        lags=2,
        select="aicc",
        half_life=0.4,
        max_error_inflation=float("inf"),
    )
    out_tiny = _out(spec_tiny, df)
    assert out_tiny["pred_y"].null_count() == df.height
    reasons = out_tiny["withheld_reason"].cast(pl.Utf8).to_list()
    assert "not_identified" in reasons


def test_select_aicc_holdout_beats_aic_at_short_half_life():
    """FABLE-B F4 holdout check on AR(1): excess one-step squared error over
    the unit noise variance is strictly below AIC's at half-lives 10 and 20,
    and within standard error of AIC's at half-life 200."""
    pmax = 10
    n_rows = 4000
    seeds = range(1000, 1004)
    results: dict[float, dict[str, list[float]]] = {}
    for hl in (10.0, 20.0, 200.0):
        burn = int(6 * hl) + 60
        results[hl] = {"aic": [], "aicc": []}
        for seed in seeds:
            rng = np.random.default_rng(seed)
            e = rng.standard_normal(n_rows + 200)
            y = np.zeros(n_rows + 200)
            for t in range(1, n_rows + 200):
                y[t] = 0.5 * y[t - 1] + e[t]
            df = pl.DataFrame({"y": y[200:]})
            specs = [
                rp.spec.ar(
                    ic,
                    targets=["y"],
                    lags=pmax,
                    select=ic,
                    half_life=hl,
                    max_error_inflation=float("inf"),
                )
                for ic in ("aic", "aicc")
            ]
            out = rp.ModelBank(specs).fit_predict(df)
            for ic in ("aic", "aicc"):
                resid = out[ic].struct.field("resid_y").slice(burn).to_numpy()
                assert np.all(np.isfinite(resid)), (hl, seed, ic)
                results[hl][ic].append(float(np.mean(resid**2) - 1.0))

    for hl in (10.0, 20.0):
        mean_aic = float(np.mean(results[hl]["aic"]))
        mean_aicc = float(np.mean(results[hl]["aicc"]))
        assert mean_aicc < mean_aic, (hl, mean_aicc, mean_aic)

    diffs_200 = np.asarray(results[200.0]["aicc"]) - np.asarray(results[200.0]["aic"])
    se_200 = float(np.std(diffs_200, ddof=1) / np.sqrt(len(diffs_200)))
    mean_diff_200 = float(np.mean(diffs_200))
    assert abs(mean_diff_200) <= max(2.0 * se_200, 0.003), (mean_diff_200, se_200)


def test_select_aicc_state_roundtrip_and_chunk_invariance():
    """``ar(select="aicc")`` continues identically across a mid-stream
    save/load and across chunk boundaries."""
    df = _series(300, 9301, phi=(0.5, -0.25))
    spec = rp.spec.ar(
        "a", targets=["y"], features=["x"], lags=5, select="aicc", half_life=25.0, coef_every=0
    )
    one = rp.ModelBank([spec]).fit_predict(df).unnest("a")

    # Chunk invariance
    bank_chunked = rp.ModelBank([spec])
    parts = [bank_chunked.fit_predict(df.slice(i, 17)).unnest("a") for i in range(0, df.height, 17)]
    chunked = pl.concat(parts)
    assert one.equals(chunked)

    # Mid-stream save/load
    cut = 140
    b1 = rp.ModelBank([spec])
    p1 = b1.fit_predict(df.head(cut)).unnest("a")
    buf = io.BytesIO()
    b1.save(buf)
    buf.seek(0)
    b2 = rp.ModelBank.load(buf)
    p2 = b2.fit_predict(df.slice(cut)).unnest("a")
    assert one.equals(pl.concat([p1, p2]))
