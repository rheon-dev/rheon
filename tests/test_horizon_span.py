"""The horizon on a clock (PLAN 538/536): a look-ahead target whose
look-ahead is a span of the clock, ``horizon_span``, which defaults to
``embargo`` on a clocked spec, and ``robust_se_span`` beside
``robust_se_lags``.

Each reader of the horizon either takes the Bartlett kernel in time,
``K((p_t - p_s) / B) = max(0, 1 - |p_t - p_s| / B)``, at ``B = 2 *
horizon_span``, or is refused or withheld: ARCH LM, White and Spiegelhalter
read their residuals as independent in scoring order, and Ljung-Box's skip
of the lags inside the overlap has no row form when the overlap is a span.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "mixed"


def _run(df: pl.DataFrame, spec, chunk: int | None = None) -> pl.DataFrame:
    bank = rp.ModelBank([spec])
    if chunk is None:
        return bank.fit_predict(df).unnest("m")
    parts = [bank.fit_predict(df.slice(i, chunk)) for i in range(0, df.height, chunk)]
    return pl.concat(parts).unnest("m")


def _look_ahead_clocked(n: int, h: int, seed: int) -> pl.DataFrame:
    """A target that sums the next `h` rows' shocks on a unit clock, beside a
    persistent feature: residuals that overlap by construction."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n + 200)
    e = rng.standard_normal(n + 200)
    for t in range(1, n + 200):
        x[t] = 0.9 * x[t - 1] + np.sqrt(1 - 0.81) * e[t]
    x = x[200:]
    u = rng.standard_normal(n + h)
    fwd = np.convolve(u, np.ones(h), "valid")[1 : n + 1] / np.sqrt(h)
    return pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x, "y": 0.5 + x + fwd})


_CLOCKED = dict(
    targets=["y"], features=["x0"], half_life=200.0, clock="t", gap_cap=10.0, embargo=5.0
)


# --- the defect: a clocked embargo read as a horizon of 0 ---------------------


@pytest.mark.parametrize("key", ["emit_arch_lm", "emit_white"])
def test_a_clocked_embargo_refuses_the_tests_that_read_residuals_as_independent(key):
    """ARCH LM and White read their residuals as independent in the order
    scored. Under a clocked ``embargo`` the horizon read 0 and they slipped
    past the refusal that holds them under a horizon of rows: ``het_arch``
    rejected all 300 of 300 clean five-row look-ahead streams. A new bank
    refuses them; the builder does not, since a 2.1.0 file of such a spec
    loads under it."""
    spec = rp.spec.ewridge("m", **_CLOCKED, **{key: True})
    with pytest.raises(ValueError, match=f"{key} reads its residuals as independent"):
        rp.ModelBank([spec])
    # A horizon of 0 on the clock, said outright, takes them.
    rp.ModelBank([rp.spec.ewridge("m", **_CLOCKED, horizon_span=0.0, **{key: True})])


def test_a_clocked_embargo_refuses_spiegelhalter():
    kw = dict(_CLOCKED)
    spec = rp.spec.ftrl("m", **kw, emit_spiegelhalter=True)
    with pytest.raises(ValueError, match="emit_spiegelhalter reads its residuals as independent"):
        rp.ModelBank([spec])
    rp.ModelBank([rp.spec.ftrl("m", **kw, horizon_span=0.0, emit_spiegelhalter=True)])


def test_a_clocked_embargo_corrects_the_readers_it_left_at_a_horizon_of_0():
    """``emit_breaks``, ``emit_specification`` and ``emit_robust_se`` ran at a
    horizon of 0 under a clocked ``embargo``, with a warning. They now take
    the kernel in time at ``B = 2 * embargo``: every corrected field moves
    off the uncorrected one, ``se_coef_hac`` is written, Ljung-Box is
    withheld, and no warning says the horizon is 0."""
    df = _look_ahead_clocked(1_500, 5, 3)
    spec = rp.spec.ewridge(
        "m", **_CLOCKED, emit_breaks=True, emit_specification=True, emit_robust_se=True
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _run(df, spec)
    zero = [str(w.message) for w in caught if "so it is 0" in str(w.message)]
    assert not zero, zero
    plain = _run(
        df,
        rp.spec.ewridge(
            "m",
            **_CLOCKED,
            horizon_rows=0,
            emit_breaks=True,
            emit_specification=True,
            emit_robust_se=True,
        ),
    )
    for f in ["cusum_y", "cusum_sq_y", "break_wald_y", "breusch_pagan_y", "ramsey_reset_y"]:
        assert out[f].drop_nulls().len() > 500, f
        assert not out[f].equals(plain[f], null_equal=True), f"{f} did not move"
    assert "se_coef_hac" in out.columns
    assert out["ljung_box_y"].null_count() == out.height


# --- the exact ring: the definition's double sum on an irregular clock --------


def _irregular(n: int, seed: int) -> pl.DataFrame:
    """Steps on the clock with ties and long gaps, none past the gap cap."""
    rng = np.random.default_rng(seed)
    steps = rng.choice([0.0, 0.3, 0.7, 1.0, 2.5], size=n, p=[0.15, 0.3, 0.25, 0.2, 0.1])
    steps[0] = 0.0
    x = rng.normal(size=(n, 2))
    y = 0.3 + x @ np.array([0.8, -0.4]) + rng.normal(size=n) * (1.0 + 0.4 * (x[:, 0] > 0))
    return pl.DataFrame({"t": np.cumsum(steps), "x0": x[:, 0], "x1": x[:, 1], "y": y})


def _kernel(t: np.ndarray, bandwidth: float) -> np.ndarray:
    """Bartlett's triangle in time between every two rows, 0 on the diagonal."""
    d = np.abs(t[:, None] - t[None, :])
    k = np.where(d < bandwidth, 1.0 - d / bandwidth, 0.0)
    np.fill_diagonal(k, 0.0)
    return k


def test_the_cusums_ring_is_the_double_sum_over_stamps():
    """Run once with unit weights, the CUSUM is ``Σ z / sqrt(n f)`` read
    through Student's t at ``ν``, ``f`` the long-run factor of the terms
    less their mean (their projection on the CUSUM's unit weights), ``e =
    z − mean(z)``: ``f = (1 + e'Ke / e'e) / φ``, ``K`` the kernel in time
    ``K((p_t − p_s)/B)`` off the diagonal, ``φ = 1 − 1'K1 / (n² − n)`` its
    exact mean on independent terms and ``ν = φ n² / (1'K∘K1)``, the Kish
    size of the kernel's pairs. The CUSUM of squares is the same of ``u =
    z² − 1`` over ``(β* − 1) n``, ``β*`` the scale-free kurtosis
    ``mean(z⁴) / mean(z²)²`` corrected by ``(n + 2) / n`` and shrunk to 3
    at ``δ = min(1, V / (β̂ − 3)²)``, ``V = 24 (n − 1) / ((n + 4)(n + 6))``,
    every row scored before the one read: no library computes a kernel in
    time on raw stamps, so the definition's double sum, in numpy, is the
    oracle, and scipy reads ``t`` onto the normal's scale."""
    from scipy import stats

    df = _irregular(700, 5)
    h = 1.5
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=float("inf"),
        clock="t",
        gap_cap=10.0,
        horizon_span=h,
        hac_kernel="bartlett",
        emit_breaks=True,
        breaks_half_life=float("inf"),
    )
    out = _run(df, spec)
    t, z = df["t"].to_numpy(), out["studentized_y"].to_numpy()

    def through_t(x: float, nu: float) -> float:
        return float(np.sign(x) * stats.norm.isf(stats.t.sf(abs(x), nu)))

    for r in (200, 450, 699):
        keep = np.isfinite(z[:r])
        zz, k = z[:r][keep], _kernel(t[:r][keep], 2 * h)
        n = len(zz)
        phi = 1.0 - k.sum() / (n * n - n)
        nu = phi * n * n / (k * k).sum()

        def factor(x: np.ndarray, k: np.ndarray = k, phi: float = phi) -> float:
            e = x - x.mean()
            return float((1.0 + e @ k @ e / (e @ e)) / phi)

        cusum = through_t(zz.sum() / np.sqrt(n * factor(zz)), nu)
        u = zz**2 - 1
        beta = np.mean(zz**4) / np.mean(zz**2) ** 2 * (n + 2) / n
        v = 24.0 * (n - 1) / ((n + 4) * (n + 6))
        excess = 2.0 + (1.0 - min(1.0, v / (beta - 3.0) ** 2)) * (beta - 3.0)
        k_eff = 2.0 * n / (excess * factor(u))
        x_chi2 = k_eff * float(np.mean(zz**2))
        p_lo = float(stats.chi2.cdf(x_chi2, df=k_eff))
        z_sq = (
            float(stats.norm.ppf(p_lo))
            if p_lo <= 0.5
            else float(stats.norm.isf(stats.chi2.sf(x_chi2, df=k_eff)))
        )
        cusum_sq = through_t(z_sq, nu)
        np.testing.assert_allclose(out["cusum_y"][r], cusum, rtol=1e-9)
        np.testing.assert_allclose(out["cusum_sq_y"][r], cusum_sq, rtol=1e-9)


# --- the buckets: statsmodels' Newey-West over the per-bucket sums -------------


def test_se_coef_hac_is_statsmodels_newey_west_over_the_bucket_sums():
    """``se_coef_hac`` on the clock keeps the scores summed in 64 buckets
    of ``B / 64`` from the first scored row, empty ones 0: it is Newey and
    West's estimator at 63 lags over the per-bucket sums, which
    statsmodels' ``S_hac_simple`` computes."""
    import statsmodels.api as sm
    from statsmodels.stats.sandwich_covariance import S_hac_simple

    df = _irregular(800, 9)
    h, m = 2.0, 64
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=float("inf"),
        clock="t",
        gap_cap=10.0,
        horizon_span=h,
        hac_kernel="bartlett",
        emit_robust_se=True,
        coef_every=0,
    )
    out = _run(df, spec)
    resid = out["resid_y"].to_numpy()
    t = df["t"].to_numpy()
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    first = int(np.argmax(np.isfinite(resid)))
    bucket = np.floor((t - t[first]) * m / (2 * h)).astype(np.int64)
    for r in (500, 650, 799):
        keep = np.isfinite(resid[: r + 1])
        scores = X[: r + 1][keep] * resid[: r + 1][keep][:, None]
        sums = np.zeros((bucket[r] + 1, 3))
        np.add.at(sums, bucket[: r + 1][keep], scores)
        # The bread is every learned row's, beside the default variance-relative
        # ridge of 1e-6 * var(x_j) on the means times its rows; the meat, of the
        # rows with a residual, is read over its share of them.
        pen = np.diag([0.0, *X[: r + 1, 1:].var(axis=0)]) * 1e-6 * (r + 1)
        bi = np.linalg.inv(X[: r + 1].T @ X[: r + 1] + pen)
        meat = S_hac_simple(sums, nlags=m - 1) * (r + 1) / keep.sum()
        want = np.sqrt(np.diag(bi @ meat @ bi))
        # Measured 2026-12-11: 2e-15 relative at most.
        np.testing.assert_allclose(out["se_coef_hac"][r].to_numpy(), want, rtol=1e-10)


def test_on_a_unit_clock_the_kernel_in_time_is_newey_west_at_2h_minus_1_lags():
    """On a unit clock ``horizon_span = H`` reads ``B = 2H``, and lag ``l``
    weighs ``1 − l / (2H)``: Newey and West's weight at ``2H − 1`` lags, one
    fewer than the ``2H`` that ``horizon_rows = H`` reads, since the
    triangle in time reaches 0 at ``B`` itself. At ``H = 4`` each row's
    bucket is 8 buckets on from the last, so the buckets weigh each lag
    exactly so too. The two forms keep their sums in different orders (one
    lag sum folded row by row, against one per lag weighed at the read), so
    they agree to rounding, not to the bit."""
    df = _irregular(600, 3).with_columns(pl.int_range(pl.len()).cast(pl.Float64).alias("t"))
    kw = dict(
        targets=["y"],
        features=["x0", "x1"],
        half_life=float("inf"),
        clock="t",
        gap_cap=10.0,
        emit_robust_se=True,
        coef_every=0,
    )
    clock = _run(df, rp.spec.ewridge("m", horizon_span=4.0, hac_kernel="bartlett", **kw))
    rows = _run(df, rp.spec.ewridge("m", horizon_span=0.0, robust_se_lags=7, **kw))
    a = np.array(clock["se_coef_hac"].drop_nulls().to_list())
    b = np.array(rows["se_coef_hac"].drop_nulls().to_list())
    assert a.shape == b.shape and len(a) > 400
    # Measured 2026-12-11: 4e-15 relative at most.
    np.testing.assert_allclose(a, b, rtol=1e-12)
    # `robust_se_span = B` is the same bandwidth given outright.
    span = _run(df, rp.spec.ewridge("m", horizon_span=0.0, robust_se_span=8.0, **kw))
    assert span["se_coef_hac"].equals(clock["se_coef_hac"])


def test_ljung_box_on_an_irregular_clock_without_a_horizon_is_the_rows():
    """The autocorrelation lags stay rows on any clock: with no decay, no
    gap cap reached and no horizon, an irregular clock gives the same
    Ljung-Box as the same rows without a clock column."""
    df = _irregular(500, 21)
    kw = dict(targets=["y"], features=["x0", "x1"], half_life=float("inf"), emit_specification=True)
    kw["specification_half_life"] = float("inf")
    a = _run(df, rp.spec.ewridge("m", clock="t", gap_cap=10.0, horizon_span=0.0, **kw))
    b = _run(df.drop("t"), rp.spec.ewridge("m", **kw))
    assert a["ljung_box_y"].drop_nulls().len() > 300
    assert a["ljung_box_y"].equals(b["ljung_box_y"], null_equal=True)


# --- the contract --------------------------------------------------------------

_FIELDS = [
    "cusum_y",
    "cusum_sq_y",
    "break_wald_y",
    "breusch_pagan_y",
    "ramsey_reset_y",
    "calibration_wald_y",
    "se_coef_hac",
]


def _contract_frame() -> pl.DataFrame:
    """An irregular clock, weights with zeros among them -- the first two
    rows included -- and a target that looks ahead."""
    df = _irregular(900, 538)
    rng = np.random.default_rng(1)
    w = rng.uniform(0.5, 1.5, size=df.height)
    w[[0, 1]] = 0.0
    w[rng.random(df.height) < 0.05] = 0.0
    return df.with_columns(pl.Series("w", w))


def _contract_spec(**kw):
    base = dict(
        targets=["y"],
        features=["x0", "x1"],
        half_life=60.0,
        weight="w",
        min_weight=10.0,
        clock="t",
        gap_cap=10.0,
        embargo=1.5,
        emit_breaks=True,
        emit_specification=True,
        emit_calibration=True,
        emit_robust_se=True,
        coef_every=0,
    )
    return rp.spec.ewridge("m", **(base | kw))


@pytest.mark.filterwarnings("ignore:.*ljung_box is null")
def test_the_clock_forms_keep_the_hard_rules():
    """Rules 3 and 9 for the clock forms: one chunk or 1, 7 or 64 give the
    same fields, the state goes on across a save inside the span, and rows
    of weight 0 move no clock: dropping them changes nothing after them."""
    df = _contract_frame()
    whole = _run(df, _contract_spec())
    for f in _FIELDS:
        assert whole[f].drop_nulls().len() > 300, f
    for chunk in (1, 7, 64):
        assert (
            _run(df, _contract_spec(), chunk)
            .select(_FIELDS)
            .equals(whole.select(_FIELDS), null_equal=True)
        ), chunk
    # A save between two rows 0.3 apart, inside the span of 3.
    for at in (401, 402, 655):
        bank = rp.ModelBank([_contract_spec()])
        first = bank.fit_predict(df.slice(0, at))
        rest = rp.ModelBank.load_bytes(bank.save_bytes()).fit_predict(df.slice(at))
        both = pl.concat([first, rest]).unnest("m").select(_FIELDS)
        assert both.equals(whole.select(_FIELDS), null_equal=True), at
    # Rows of weight 0 learn nothing and move no clock.
    kept = df.filter(pl.col("w") > 0)
    without = _run(kept, _contract_spec())
    on_kept = whole.filter(df["w"] > 0)
    for f in _FIELDS:
        a, b = on_kept[f], without[f]
        if a.dtype.is_nested():
            a, b = a.explode(), b.explode()
        np.testing.assert_allclose(
            a.cast(pl.Float64).to_numpy(),
            b.cast(pl.Float64).to_numpy(),
            rtol=1e-12,
            equal_nan=True,
            err_msg=f,
        )


def test_a_ring_past_half_its_cap_warns_and_one_past_it_refuses():
    """The CUSUMs' ring holds the rows inside ``B``: under
    ``max_state_bytes`` a bank warns once it holds half, and refuses the
    chunk whose row would pass it, naming the diagnostics' clock rings."""
    rng = np.random.default_rng(4)
    n = 400
    df = pl.DataFrame({"t": np.arange(n) * 0.01, "x0": rng.normal(size=n), "y": rng.normal(size=n)})
    kw = dict(
        targets=["y"],
        features=["x0"],
        half_life=float("inf"),
        clock="t",
        gap_cap=10.0,
        horizon_span=50.0,
        emit_breaks=True,
    )
    # 56 bytes a row of breaks' three channels: half of 8000 in the first 100.
    bank = rp.ModelBank([rp.spec.ewridge("m", max_state_bytes=8_000, **kw)])
    with pytest.warns(rp.ReadinessWarning, match="clock rings hold"):
        bank.fit_predict(df.slice(0, 100))
    with pytest.raises(ValueError, match="clock") as e:
        bank.fit_predict(df.slice(100))
    assert "max_state_bytes" in str(e.value) and "learned none of it" in str(e.value)
    assert bank.rows_fed == 100
    bank.save_bytes()
    # Room enough: it runs, quietly.
    with warnings.catch_warnings():
        warnings.simplefilter("error", rp.ReadinessWarning)
        rp.ModelBank([rp.spec.ewridge("m", max_state_bytes=60_000, **kw)]).fit_predict(df)


# --- refusals and notices -----------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(horizon_span=-1.0), "horizon_span must be finite and at least 0"),
        (dict(horizon_span=2.0, horizon_rows=2), "horizon_span and horizon_rows both"),
        (dict(robust_se_span=0.0), "robust_se_span must be finite and above 0"),
        (dict(robust_se_span=3.0, robust_se_lags=2), "robust_se_span and robust_se_lags both"),
        (dict(clock=None, gap_cap=None, horizon_span=2.0), "has no clock column"),
        (dict(emit_breaks=False, horizon_span=2.0), "horizon_span applies only when"),
        (dict(emit_breaks=False, robust_se_span=2.0), "robust_se_span applies only with"),
    ],
)
def test_the_spans_are_refused_where_they_mean_nothing(kw, match):
    base = dict(
        targets=["y"], features=["x0"], half_life=20.0, clock="t", gap_cap=5.0, emit_breaks=True
    )
    if "robust_se" in match or "robust_se_span" in kw:
        base["emit_robust_se"] = "robust_se_span applies only" not in match
    with pytest.raises(ValueError, match=match):
        rp.spec.ewridge("m", **(base | kw))


def test_ljung_box_withheld_and_label_clock_without_embargo_say_so():
    df = _irregular(60, 2).with_columns((pl.col("t") + 1.0).alias("lt"))
    kw = dict(targets=["y"], features=["x0"], half_life=20.0, clock="t", gap_cap=5.0)
    with pytest.warns(rp.ReadinessWarning, match="ljung_box is null under a horizon of 2"):
        rp.ModelBank(
            [rp.spec.ewridge("m", embargo=2.0, emit_specification=True, **kw)]
        ).fit_predict(df)
    with pytest.warns(rp.ReadinessWarning, match="label_clock without embargo"):
        rp.ModelBank([rp.spec.ewridge("m", label_clock="lt", emit_breaks=True, **kw)]).fit_predict(
            df
        )
    # `horizon_span` given is the look-ahead, and quiet.
    with warnings.catch_warnings():
        warnings.simplefilter("error", rp.ReadinessWarning)
        rp.ModelBank(
            [rp.spec.ewridge("m", label_clock="lt", horizon_span=1.0, emit_breaks=True, **kw)]
        ).fit_predict(df)


# --- size: an arrival rate that changes tenfold --------------------------------


def _tenfold(g: int, span: float, h: float, seed: int) -> pl.DataFrame:
    """Clean streams whose target looks ``h`` of the clock ahead: an
    Ornstein-Uhlenbeck feature on the clock (time constant 20) and a target
    of ``0.5 + x`` plus the Brownian increment over ``[p, p + h]`` over
    ``sqrt(h)``, so two rows' noises correlate by ``1 - |dt| / h`` whatever
    the rows between them. Rows arrive at rate 1 for ``span``, then at
    rate 10 for ``span``."""
    rng = np.random.default_rng(seed)
    frames = []
    for gi in range(g):
        t1 = np.cumsum(rng.exponential(1.0, size=int(span * 1.3)))
        t2 = span + np.cumsum(rng.exponential(0.1, size=int(span * 13)))
        t = np.concatenate([t1[t1 < span], t2[t2 < 2 * span]])
        x = np.empty(len(t))
        x[0] = rng.normal()
        a = np.exp(-np.diff(t) / 20.0)
        z = rng.normal(size=len(t))
        for i in range(1, len(t)):
            x[i] = a[i - 1] * x[i - 1] + np.sqrt(1 - a[i - 1] ** 2) * z[i]
        pts = np.concatenate([t, t + h])
        order = np.argsort(pts, kind="stable")
        dw = rng.normal(size=len(pts)) * np.sqrt(np.diff(np.concatenate([[0.0], pts[order]])))
        w = np.empty(len(pts))
        w[order] = np.cumsum(dw)
        fwd = (w[len(t) :] - w[: len(t)]) / np.sqrt(h)
        frames.append(
            pl.DataFrame(
                {
                    "g": gi,
                    "t": t,
                    "x0": x,
                    "y": 0.5 + x + fwd,
                    "regime": (t >= span).astype(np.int8),
                }
            )
        )
    return pl.concat(frames)


def _rejections(out: pl.DataFrame) -> dict[tuple[str, int], float]:
    """Each test's rejection rate at 5%, read at each stream's last row of
    each regime."""
    last = out.group_by("g", "regime", maintain_order=True).last()
    rates = {}
    for r in (0, 1):
        at = last.filter(pl.col("regime") == r)
        slope = np.array([c[1] for c in at["coef"].to_list()])
        se = np.array([c[1] for c in at["se_coef_hac"].to_list()])
        rates[("t", r)] = float(np.mean(np.abs((slope - 1.0) / se) > 1.96))
        rates[("cusum", r)] = float(np.mean(np.abs(at["cusum_y"].to_numpy()) > 1.96))
        rates[("cusum_sq", r)] = float(np.mean(np.abs(at["cusum_sq_y"].to_numpy()) > 1.96))
        rates[("breusch_pagan", r)] = float(np.mean(at["breusch_pagan_y"].to_numpy() > 3.841))
        rates[("ramsey_reset", r)] = float(np.mean(at["ramsey_reset_y"].to_numpy() > 5.991))
    return rates


@pytest.mark.extended(reason="1,600 streams of 4,400 rows each, twice, 22 s at a load of 5")
def test_the_kernel_in_time_holds_its_size_when_the_arrival_rate_changes_tenfold():
    """A horizon of 5 on the clock is 5 rows at the first rate and 50 at
    the second: ``horizon_rows`` at the mean count (28) reads too long a
    reach in the first regime and too short a one in the second, so the
    CUSUMs reject under 5% before and over it after. The kernel in time
    reads the same span in both, and its rates move by no more than their
    noise across the change. Every rate stays inside 2-13%: a reach of 100
    at 10 blocks of 2 * horizon per half-life leaves the HAC with few
    effective blocks, which over-rejects a little in both regimes alike.
    Measured 2026-12-12 on this seed under the default truncated window,
    Bartlett's as its floor: the kernel in time 5.2% / 6.4% (`cusum`) and
    6.2% / 5.8% (`cusum_sq`), `horizon_rows` 3.4% / 6.5% and 3.5% / 6.4%.
    The window reads the lags inside the overlap whole, so the rows form's
    misreach costs it less than under Bartlett's triangle alone (3.6% /
    11.9% and 3.7% / 8.9%), whose shortfall adds to it; on 1,600 streams
    a difference of two rates has noise of about 0.8 points, so the rows
    form's 3 points are its misreach."""
    h, hl = 5.0, 50.0
    df = _tenfold(1600, 400.0, h, 538)
    kw = dict(
        targets=["y"],
        features=["x0"],
        half_life=hl,
        clock="t",
        gap_cap=1000.0,
        embargo=h,
        group="g",
        coef_every=0,
        emit_breaks=True,
        emit_specification=True,
        emit_robust_se=True,
        breaks_half_life=hl,
        specification_half_life=hl,
        robust_se_half_life=hl,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        clock = _rejections(_run(df, rp.spec.ewridge("m", **kw)))
        rows = _rejections(_run(df, rp.spec.ewridge("m", horizon_rows=28, **kw)))
    for (name, r), rate in clock.items():
        assert 0.02 <= rate <= 0.13, (name, r, rate)
    for name in ("cusum", "cusum_sq"):
        assert abs(clock[(name, 1)] - clock[(name, 0)]) < 0.02, (name, clock)
        assert rows[(name, 1)] - rows[(name, 0)] > 0.025, (name, rows)
