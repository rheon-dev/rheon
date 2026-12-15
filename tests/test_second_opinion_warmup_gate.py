"""``ewridge``'s warm-up: the noise gate, the floor of its first solve, and
``sigma``, held to their definitions and to libraries.

**The gate.** The noise gate promises a served row an estimation variance no
larger than the noise. That is a statement about a row the fit has not seen:
for Gaussian features at equal weights its variance over the noise is
``1 + k / (n - k - 1)``, ``k`` the coefficients and ``n`` the rows (the mean
of an inverse Wishart matrix, which scipy computes), and over any weights it
is at most ``1 + p / (n_kish - p - 1)`` at Kish's size ``n_kish = (Σw)² /
Σw²``. The gate reads ``sqrt(1 + edf / (n_kish - edf - 1))``, infinite where
the denominator is not positive. It read ``sqrt(1 + edf / n_kish)``, the
mean leverage of rows already in the fit, which served the first row at
which the fit passes through every row it has seen: with ten features and
an intercept, rows whose error was 28 times the noise.

**The floor.** The first solve waits for a row per unknown of Kish's size,
not of weight: a stream of weights ``1e-3`` never served, and one of weights
100 served from its second row.

**sigma.** Each residual is folded divided by the inflation its row had,
``e² / eps²`` with ``eps² = 1 + p / (n_kish - p - 1)``, ``p`` the
coefficients the solve determines; ``sigma`` is read at the row's own
inflation, ``eps_t · sqrt(S_t)``. In warm-up the raw fold read the early,
inflated errors at face value: ``zscore``'s spread was 0.61 at the 30th row
with ten features. In a steady state the deflator cancels, and ``sigma`` is
what it was.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from scipy import stats

from rheon import polars as rp

TIER = "mixed"

pytestmark = pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")


def _frame(groups: int, rows: int, k: int, seed: int, weight: np.ndarray | float = 1.0):
    """``groups`` independent streams of ``rows`` rows: ``k`` standard normal
    features, ``y = 0.5 + x b + N(0, 1)``, one group after another."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((groups * rows, k))
    y = 0.5 + x @ np.linspace(1.0, -1.0, k) + rng.standard_normal(groups * rows)
    data = {f"x{i}": x[:, i] for i in range(k)}
    w = np.broadcast_to(np.asarray(weight, dtype=float), (groups * rows,))
    data.update(y=y, g=np.repeat(np.arange(groups), rows), w=np.array(w))
    return pl.DataFrame(data)


def _fit(df: pl.DataFrame, k: int, **kw) -> pl.DataFrame:
    kw.setdefault("half_life", float("inf"))
    spec = rp.spec.ewridge(
        "m", targets=["y"], features=[f"x{i}" for i in range(k)], weight="w", group="g", **kw
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    out = out.with_columns(g=df["g"])
    return out.with_columns(row=pl.int_range(pl.len()).over("g"))


def _kish_before(w: np.ndarray, lam: float) -> np.ndarray:
    """Kish's size of the rows before each row, decayed by ``lam`` a row."""
    big_w, q = 0.0, 0.0
    out = np.full(len(w), np.nan)
    for t, wt in enumerate(w):
        out[t] = big_w * big_w / q if q > 0 else np.nan
        big_w = lam * big_w + wt
        q = lam * lam * q + wt * wt
    return out


def _eps(p: float, n: np.ndarray) -> np.ndarray:
    d = n - p - 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, np.sqrt(1.0 + p / d), np.inf)


def test_the_gate_reads_a_fresh_rows_variance_at_equal_weights():
    """Through the origin, ``k`` Gaussian features and ``n`` rows: the mean
    variance of a fresh row's prediction over the noise is ``tr E[(X'X)⁻¹]
    = k / (n - k - 1)``, the inverse Wishart mean scipy computes, and the
    gate's statistic after ``n`` rows (the summary's ``error_inflation``) is
    ``sqrt`` of one plus it."""
    k = 4
    df = _frame(1, 40, k, seed=3)
    checked = 0
    for n in range(k + 1, 40):
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=[f"x{i}" for i in range(k)],
            fit_intercept=False,
            ridge=1e-12,
            half_life=float("inf"),
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df.head(n))
        got = float(bank.summary()["error_inflation"][0])
        if n == k + 1:
            # The fit passes through every row it has seen: the ratio is
            # unbounded but for the ridge's hair, and the gate withholds.
            assert got > 1e3, got
            continue
        mean = stats.invwishart(df=n, scale=np.eye(k)).mean()
        want = np.sqrt(1.0 + np.trace(mean))
        assert abs(got - want) <= 1e-9 * want, (n, got, want)
        checked += 1
    assert checked == 40 - k - 2


def test_the_first_served_row_is_past_twice_the_coefficients():
    """At the default ``sqrt 2`` the gate opens where ``edf / (n - edf - 1) <
    1``: at ``n = 2p + 1`` rows before the row, where the ridge keeps
    ``edf`` a hair under ``p`` and a fresh row's estimation variance is the
    noise's, as the limit allows. Never on the row where the fit is exactly
    determined, whatever the ridge (RUN-01); 2.1.0 served the ten-feature
    stream at its eleventh row."""
    k = 10
    p = k + 1
    df = _frame(1, 60, k, seed=4)
    for ridge in (1e-12, 1e-6):
        out = _fit(df, k, ridge=ridge)
        first = out["pred_y"].is_not_null().arg_max()
        assert first == 2 * p + 1, (ridge, first)


def test_sigma_is_the_row_scale_of_the_deflated_fold():
    """With the gate off, every fitted row is served, so the fold's every
    residual is emitted: ``sigma_t = eps_t · sqrt(S_t)``, ``S_t`` the EW mean
    of ``resid² / eps²`` over the rows before ``t`` from the first whose
    ``eps`` is finite, ``eps`` read at Kish's size of the decayed weights and
    the eleven coefficients. The predictions are weighted least squares of
    the rows before each, at their decayed weights (statsmodels ``WLS``)."""
    k = 3
    p = k + 1
    rows = 120
    rng = np.random.default_rng(8)
    w = rng.uniform(0.25, 4.0, rows)
    df = _frame(1, rows, k, seed=9, weight=w)
    z = np.column_stack([np.ones(rows), df.select([f"x{i}" for i in range(k)]).to_numpy()])
    y = df["y"].to_numpy()
    for h in (float("inf"), 30.0):
        lam = 1.0 if np.isinf(h) else 2.0 ** (-1.0 / h)
        out = _fit(
            df,
            k,
            half_life=h,
            ridge=1e-12,
            max_error_inflation=float("inf"),
            # A solve on every row, so each row reads the fit of every row
            # before it, which the oracle solves.
            max_rows_between_solves=1,
            emit_sigma=True,
            emit_zscore=True,
            emit_error_inflation=True,
        )
        pred = out["pred_y"].fill_null(np.nan).to_numpy()
        resid = out["resid_y"].fill_null(np.nan).to_numpy()
        sigma = out["sigma_y"].fill_null(np.nan).to_numpy()
        zscore = out["zscore_y"].fill_null(np.nan).to_numpy()
        kish = _kish_before(w, lam)
        eps = _eps(p, kish)
        s_sum, s_w = 0.0, 0.0
        checked = 0
        for t in range(rows):
            # The first solve waits for Kish's size of a row per coefficient:
            # at uneven weights, past the fourth row.
            if not kish[t] >= p:
                assert np.isnan(pred[t]), (h, t, "a prediction before the first solve")
            if t >= p + 1 and s_w > 0:
                want = eps[t] * np.sqrt(s_sum / s_w)
                assert abs(sigma[t] - want) <= 1e-9 * want, (h, t, sigma[t], want)
                assert abs(zscore[t] - resid[t] / want) <= 1e-9 * (1 + abs(zscore[t])), (h, t)
                checked += 1
            if kish[t] >= p:
                ages = lam ** np.arange(t - 1, -1, -1)
                b = sm.WLS(y[:t], z[:t], weights=w[:t] * ages).fit().params
                assert abs(pred[t] - z[t] @ b) <= 1e-7 * (1 + abs(z[t] @ b)), (h, t)
            s_sum *= lam
            s_w *= lam
            if np.isfinite(eps[t]) and np.isfinite(resid[t]):
                s_sum += w[t] * resid[t] ** 2 / eps[t] ** 2
                s_w += w[t]
        assert checked > rows - 2 * p - 4


def test_a_weights_scale_moves_no_output_but_weight_sum():
    """A row weight scales evidence, not counts: Kish's size is the same at
    any scale, so the first served row, the predictions, the reasons and
    ``sigma`` are too (EWR-04: at weights ``1e-3`` no row was served in 200,
    at 100 the second row was)."""
    k = 2
    base = None
    for c in (1e-3, 1e-2, 1.0, 100.0):
        df = _frame(1, 200, k, seed=5, weight=c)
        out = _fit(df, k, emit_sigma=True, emit_error_inflation=True).drop("weight_sum")
        if base is None:
            base = out
            assert out["pred_y"].is_not_null().arg_max() == 2 * (k + 1) + 1
            continue
        assert out["withheld_reason"].to_list() == base["withheld_reason"].to_list(), c
        for col in ("pred_y", "sigma_y", "error_inflation_y"):
            a = out[col].fill_null(np.nan).to_numpy()
            b = base[col].fill_null(np.nan).to_numpy()
            assert (np.isnan(a) == np.isnan(b)).all(), (c, col)
            ok = np.isfinite(a)
            assert np.allclose(a[ok], b[ok], rtol=1e-12, atol=0), (c, col)


def test_sigma_does_not_move_with_the_gates():
    """A gate withholds output only (task 278): ``sigma`` is the same under
    the default gate, the gate off, and a ``min_weight`` of 40."""
    k = 4
    df = _frame(1, 150, k, seed=6)
    runs = [
        _fit(df, k, emit_sigma=True)["sigma_y"],
        _fit(df, k, emit_sigma=True, max_error_inflation=float("inf"))["sigma_y"],
        _fit(df, k, emit_sigma=True, min_weight=40.0)["sigma_y"],
    ]
    for other in runs[1:]:
        assert other.fill_null(np.nan).to_numpy().tobytes() == (
            runs[0].fill_null(np.nan).to_numpy().tobytes()
        )


def test_ar_reads_the_same_gate():
    """``ar``'s fit is ``ewridge``'s, and so is its gate: with three lags and
    an intercept the first served row is the tenth past the lags."""
    rng = np.random.default_rng(12)
    n = 80
    y = np.zeros(n)
    for t in range(3, n):
        y[t] = 0.5 * y[t - 1] - 0.2 * y[t - 3] + rng.standard_normal()
    spec = rp.spec.ar("m", targets=["y"], lags=3, half_life=float("inf"))
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"y": y}))["m"].struct.unnest()
    first = out["pred_y"].is_not_null().arg_max()
    # Rows with a full ring: from the fourth on. The fit has four
    # coefficients, so it serves once ten such rows are behind it.
    assert first == 3 + 2 * 4 + 2, first


def _first_served(out: pl.DataFrame) -> pl.DataFrame:
    return (
        out.filter(pl.col("pred_y").is_not_null())
        .group_by("g")
        .agg(pl.col("row").min(), pl.col("resid_y").first())
    )


@pytest.mark.extended(reason="1,500 simulated streams a cell through the bank")
@pytest.mark.parametrize("k", [3, 10, 30])
@pytest.mark.parametrize("half_life", [float("inf"), 500.0])
def test_the_first_served_row_errs_no_more_than_the_gate_allows(k, half_life):
    """Monte Carlo: the realised rms error over the noise at the first served
    row is at most ``sqrt 2``, the gate's promise (EWR-01). 2.1.0 served the
    ten-feature stream at 28 times the noise."""
    groups = 1500
    df = _frame(groups, 3 * (k + 1) + 10, k, seed=20 + k)
    first = _first_served(_fit(df, k, half_life=half_life))
    assert first.height == groups
    rms = float(np.sqrt((first["resid_y"].to_numpy() ** 2).mean()))
    # The mean of 1,500 squares of a variance-`1 + V` normal is within 4%.
    assert rms <= np.sqrt(2.0) * 1.04, (k, half_life, rms)


@pytest.mark.extended(reason="1,500 simulated streams a cell through the bank")
@pytest.mark.parametrize("k", [3, 10, 30])
@pytest.mark.parametrize("half_life", [float("inf"), 200.0])
def test_sigma_and_zscore_are_on_scale_in_warm_up(k, half_life):
    """Monte Carlo over 1,500 streams: ``sigma²``'s mean over the mean squared
    error of the rows it is shown on is within 10% of 1 (as a root) from the
    first served row and 5% from one and a half times that row on (RUN-02:
    ``sigma²`` unbiased from the first row emitted). ``zscore`` is then a
    Student t with as many degrees of freedom as rows folded, ``r - p - 2``
    on row ``r`` (scipy's ``t``), and its spread is within 10% of that t's
    from one and a half times the first served row (the worst measured,
    7.3%, at four coefficients and nine rows folded, where a t's sample
    spread over 1,500 rows is itself 2.3% noisy and the deflator, a bound,
    errs high). The raw fold read
    ``sigma`` 1.70 times the error, and ``zscore``'s spread 0.61, at the
    30th row of the ten-feature stream."""
    groups = 1500
    p = k + 1
    rows = 6 * p + 20
    out = _fit(
        _frame(groups, rows, k, seed=40 + k),
        k,
        half_life=half_life,
        emit_sigma=True,
        emit_zscore=True,
    )
    first = 2 * p + 1
    checked = 0
    for r in range(first, rows, max(1, p // 2)):
        at = out.filter((pl.col("row") == r) & pl.col("resid_y").is_not_null())
        # Under decay Kish's size runs a little behind the rows, and the
        # gate opens a row or two later.
        if at.height < 0.9 * groups:
            continue
        mse = float((at["resid_y"].to_numpy() ** 2).mean())
        ratio = float(np.sqrt((at["sigma_y"].to_numpy() ** 2).mean() / mse))
        tol = 0.10 if r < 1.5 * first else 0.05
        assert abs(ratio - 1.0) <= tol, (k, half_life, r, ratio)
        if r >= 1.5 * first:
            sd = float(at["zscore_y"].std())
            want = float(stats.t(df=r - p - 2).std())
            assert abs(sd / want - 1.0) <= 0.10, (k, half_life, r, sd, want)
        checked += 1
    assert checked >= 8, checked


def test_hawkes_decayed_bound_gate_matches_steady_state_kish_threshold():
    """Steady-state decayed Hawkes/Poisson Monte Carlo: two nodes with two
    kernels each have ``p = 1 + 2 * 2 = 5`` parameters per node, so at the
    default ``max_error_inflation = sqrt(2)`` the bound gate needs
    ``n_i > 2p + 1 = 11`` effective events. For stationary event rate
    ``lambda = 0.55`` per node, steady-state Kish size is
    ``2 * lambda * h / ln(2)`` (crossing 11 at ``h* = 6.93``): ``h = 4`` and
    ``h = 6`` are held, while ``h = 8`` and ``h = 12`` open (the old
    ``b_0^2 / Q`` factor-of-2 undercount kept even ``h = 12`` held)."""
    rng = np.random.default_rng(101)
    horizon = 600.0
    rate = 0.55
    t0 = np.cumsum(rng.exponential(1.0 / rate, int(horizon * rate * 1.6)))
    t0 = t0[t0 < horizon]
    t1 = np.cumsum(rng.exponential(1.0 / rate, int(horizon * rate * 1.6)))
    t1 = t1[t1 < horizon]
    ts = np.concatenate([t0, t1])
    order = np.argsort(ts)
    e0 = np.concatenate([np.ones(len(t0)), np.zeros(len(t1))])[order]
    e1 = np.concatenate([np.zeros(len(t0)), np.ones(len(t1))])[order]
    df = pl.DataFrame({"t": ts[order], "e0": e0, "e1": e1})

    served: dict[float, tuple[float, float]] = {}
    for h in (4.0, 6.0, 8.0, 12.0):
        spec = rp.spec.hawkes(
            "h",
            targets=["e0", "e1"],
            kernel_decays=[0.5, 2.0],
            clock="t",
            half_life=h,
            gap_cap=100.0,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["h"].struct.unnest()
        ss = out.filter(df["t"] > 6.0 * h)
        assert ss.height > 400
        served[h] = (
            float(ss["intensity_e0"].is_not_null().mean()),
            float(ss["intensity_e1"].is_not_null().mean()),
        )

    # h = 4, 6 below the steady-state threshold (n_inf = 6.35, 9.52 < 11): held
    assert max(served[4.0]) < 0.05, served
    assert max(served[6.0]) < 0.30, served
    # h = 8, 12 above the steady-state threshold (n_inf = 12.70, 19.04 > 11): open
    assert min(served[8.0]) > 0.50, served
    assert min(served[12.0]) > 0.95, served


def test_vector_ar_select_bic_uses_bound_gate_and_selected_order_sigma_deflator():
    """``vector_ar`` under ``select="bic"`` must apply the bound gate
    ``sqrt(1 + edf(q) / (n - edf(q) - 1))`` and fold ``sigma`` over the
    selected order ``q``'s deflator, not the in-sample formula and not the
    full max-lag order ``p``."""
    rng = np.random.default_rng(42)
    n_rows = 120
    k = 2
    max_lags = 4
    y = np.zeros((n_rows, k))
    a1 = np.array([[0.55, 0.15], [-0.1, 0.45]])
    for t in range(1, n_rows):
        y[t] = a1 @ y[t - 1] + rng.standard_normal(k)
    df = pl.DataFrame({"y0": y[:, 0], "y1": y[:, 1]})

    common = dict(
        targets=["y0", "y1"],
        lags=max_lags,
        select="bic",
        half_life=float("inf"),
        max_rows_between_solves=1,
        emit_sigma=True,
    )
    bound_out = (
        rp.ModelBank([rp.spec.vector_ar("v", **common)]).fit_predict(df)["v"].struct.unnest()
    )
    ins_out = (
        rp.ModelBank([rp.spec.vector_ar("v", error_inflation_form="in_sample", **common)])
        .fit_predict(df)["v"]
        .struct.unnest()
    )
    open_out = (
        rp.ModelBank([rp.spec.vector_ar("v", max_error_inflation=float("inf"), **common)])
        .fit_predict(df)["v"]
        .struct.unnest()
    )

    # Confirm BIC picks q < max_lags (q = 1 on this VAR(1) process) early on.
    first_bound = int(bound_out["pred_y0"].is_not_null().arg_max())
    first_ins = int(ins_out["pred_y0"].is_not_null().arg_max())
    q_at_open = int(bound_out["order"][first_bound])
    assert q_at_open < max_lags, q_at_open
    edf_q = k * q_at_open + 1
    edf_full = k * max_lags + 1
    # Learned rows before row t is t - max_lags:
    n_bound = first_bound - max_lags
    n_ins = first_ins - max_lags
    # Bound gate opens once n > 2 * edf(q) + 1 (not in_sample's edf(q), and
    # earlier than full-lag 2 * edf_full + 1).
    assert n_bound > 2 * edf_q + 1, (n_bound, edf_q)
    assert n_bound < 2 * edf_full + 1, (n_bound, edf_full)
    assert first_bound > first_ins, (first_bound, first_ins, n_ins)

    # Exact verification of sigma's deflated fold using selected order q on every row.
    orders = open_out["order"].fill_null(-1).to_numpy()
    resid0 = open_out["resid_y0"].fill_null(np.nan).to_numpy()
    sigma0 = open_out["sigma_y0"].fill_null(np.nan).to_numpy()
    s_sum, s_w = 0.0, 0.0
    checked = 0
    for t in range(n_rows):
        q = int(orders[t])
        n_before = float(t - max_lags)
        eps_t = float(_eps(float(k * q + 1), np.array([n_before]))[0]) if q >= 0 else np.inf
        if np.isfinite(eps_t) and s_w > 0:
            want = eps_t * np.sqrt(s_sum / s_w)
            assert abs(sigma0[t] - want) <= 1e-9 * want, (t, q, sigma0[t], want)
            checked += 1
        if np.isfinite(eps_t) and np.isfinite(resid0[t]):
            s_sum += resid0[t] ** 2 / (eps_t**2)
            s_w += 1.0
    assert checked >= n_rows - 20, checked


def test_readiness_warning_reports_true_parameter_count_for_ar_var_hawkes():
    """``ReadinessWarning`` must report each model's true per-equation
    parameter count: ``k + len(lags) + fit_intercept`` for ``ar``,
    ``k + m * lags + fit_intercept`` for ``vector_ar``, and
    ``1 + m * len(kernel_decays)`` for ``hawkes`` (never ``1 coefficients``)."""
    rng = np.random.default_rng(7)
    n = 120
    df = pl.DataFrame(
        {
            "t": np.arange(n, dtype=float),
            "x0": rng.standard_normal(n),
            "y": rng.standard_normal(n),
            "z": rng.standard_normal(n),
            "e0": np.ones(n),
            "e1": np.ones(n),
        }
    )
    cases = [
        # ar: 1 feature + 3 lags + intercept = 5 coefficients
        (
            rp.spec.ar("a", targets=["y"], features=["x0"], lags=[1, 2, 4], half_life=1.5),
            "5 coefficients",
        ),
        # vector_ar: 1 feature + 2 targets * 2 lags + intercept = 6 coefficients
        (
            rp.spec.vector_ar("v", targets=["y", "z"], features=["x0"], lags=2, half_life=3.0),
            "6 coefficients",
        ),
        # hawkes: base rate + 2 nodes * 2 decays = 5 coefficients
        (
            rp.spec.hawkes(
                "h",
                targets=["e0", "e1"],
                kernel_decays=[0.5, 2.0],
                clock="t",
                half_life=1.0,
                gap_cap=100.0,
            ),
            "5 coefficients",
        ),
    ]
    for spec, want_phrase in cases:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", rp.ReadinessWarning)
            rp.ModelBank([spec]).fit_predict(df)
        msgs = [str(w.message) for w in seen if issubclass(w.category, rp.ReadinessWarning)]
        # Without a clock column the settings alone keep the gate shut, which
        # the first learning call says before any row: two notices, each
        # counting the same coefficients.
        assert len(msgs) == (2 if spec.get("clock") is None else 1), (spec["name"], msgs)
        for msg in msgs:
            assert want_phrase in msg, (spec["name"], want_phrase, msg)
            assert "1 coefficients" not in msg, (spec["name"], msg)
