"""Discount form for ``kalman`` ``coef_half_life``, additive ``q * D``,
exact Ornstein-Uhlenbeck reversion, clock-only ageing across null targets,
``withheld_reason`` under tiny ``revert_half_life``, and cross-model
information retention against ``rls``.
"""

from __future__ import annotations

import io
import math

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter as SmKalmanFilter

from rheon import polars as rp

TIER = "essential"


def _irregular_frame(n: int = 160, seed: int = 1211) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    pattern = np.array([0.2, 1.0, 3.0, 25.0])
    dt = np.zeros(n)
    dt[1:] = pattern[(np.arange(n - 1)) % len(pattern)]
    t = np.cumsum(dt)
    x0 = rng.normal(0.3, 1.2, n)
    x1 = rng.normal(-0.4, 0.8, n)
    drift = 0.5 * np.sin(t / 400.0)
    y = 1.2 + (2.0 + drift) * x0 - (1.0 - drift) * x1 + rng.normal(0.0, 0.3, n)
    w = rng.uniform(0.5, 2.0, n)
    return pl.DataFrame({"t": t, "x0": x0, "x1": x1, "y": y, "w": w})


def test_irregular_clock_matches_statsmodels_wls_and_rls():
    """On irregular steps `[0.2, 1, 3, 25]`, `kalman(coef_half_life=h)` under a
    wide prior matches `statsmodels.WLS` with weights `w * 2^(-(T-t)/h)` to
    `1e-9` and matches `rls(half_life=h)` to rounding."""
    h = 50.0
    p0 = 1e6
    df = _irregular_frame()
    t = df["t"].to_numpy()
    Z = np.column_stack([np.ones(len(df)), df["x0"].to_numpy(), df["x1"].to_numpy()])
    y = df["y"].to_numpy()
    w = df["w"].to_numpy()

    weights = w * np.exp2(-(t[-1] - t) / h)
    want_wls = sm.WLS(y, Z, weights=weights).fit().params

    k_spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=100.0,
        weight="w",
        half_life=200.0,
        coef_half_life=h,
        p0=p0,
        obs_var=1.0,
        standardize=False,
        min_weight=0.0,
        max_error_inflation=float("inf"),
    )
    r_spec = rp.spec.rls(
        "r",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=100.0,
        weight="w",
        half_life=h,
        delta=1.0 / p0,
        min_weight=0.0,
        max_error_inflation=float("inf"),
    )
    bank = rp.ModelBank([k_spec, r_spec], threads=1)
    bank.fit(df)
    got_k = bank.coef("k")["coef"].to_numpy()
    got_r = bank.coef("r")["coef"].to_numpy()

    np.testing.assert_allclose(got_k, want_wls, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got_k, got_r, rtol=1e-8, atol=1e-8)


def _eigen_discount(P: np.ndarray, d: float, h: float, cap: float) -> np.ndarray:
    """Eigen-direction capped discount step over clock span `d`."""
    if d <= 0.0:
        return P
    evals, evecs = np.linalg.eigh(0.5 * (P + P.T))
    f2 = float(np.exp2(d / h))
    lam_new = np.where(
        evals >= cap,
        evals,
        cap if not math.isfinite(f2) else np.minimum(np.maximum(evals, 0.0) * f2, cap),
    )
    out = (evecs * lam_new) @ evecs.T
    return 0.5 * (out + out.T)


def test_information_kept_across_gap_and_fifty_half_lives_cap():
    """Information kept across a gap `D` in `[0.1h, 5h]` is `2^(-D/h)` before
    `p0` binds, caps eigenvalues cleanly at `p0` once bound, and after 50
    half-lives of silence `P` equals `p0 * I` and never exceeds it."""
    h = 50.0
    rng = np.random.default_rng(17)
    n = 400
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + 0.5 * rng.normal(size=n)
    base_df = pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y})
    Z = np.column_stack([np.ones(n), x])

    for p0 in (100.0, 0.05):
        spec = rp.spec.kalman(
            "k",
            targets=["y"],
            features=["x"],
            clock="t",
            gap_cap=1e6,
            half_life=500.0,
            coef_half_life=h,
            obs_var=1.0,
            p0=p0,
            standardize=False,
            min_weight=0.0,
            max_error_inflation=float("inf"),
            emit_se_coef=True,
        )
        bank = rp.ModelBank([spec], threads=1)
        out_before = bank.fit_predict(base_df)["k"].struct.unnest()
        var_before = out_before["se_coef"][-1].to_numpy() ** 2

        P_ref = p0 * np.eye(2)
        for i in range(n):
            if i > 0:
                P_ref = _eigen_discount(P_ref, 1.0, h, p0)
            z = Z[i]
            pz = P_ref @ z
            P_ref = P_ref - np.outer(pz, pz) / (float(z @ pz) + 1.0)
        np.testing.assert_allclose(var_before, np.diag(P_ref), rtol=1e-9, atol=1e-12)

        buf = io.BytesIO()
        bank.save(buf)
        saved_bytes = buf.getvalue()

        for frac in (0.1, 0.5, 1.0, 2.0, 5.0, 50.0):
            gap = frac * h
            b2 = rp.ModelBank.load_bytes(saved_bytes, specs=[spec])
            out_after = b2.fit_predict(
                pl.DataFrame(
                    {"t": [float(n - 1) + gap], "x": [0.0], "y": [None]},
                    schema={"t": pl.Float64, "x": pl.Float64, "y": pl.Float64},
                )
            )["k"].struct.unnest()
            var_after = out_after["se_coef"][-1].to_numpy() ** 2
            expected = np.diag(_eigen_discount(P_ref, gap, h, p0))
            np.testing.assert_allclose(var_after, expected, rtol=1e-9, atol=1e-12)
            if p0 == 100.0 and frac <= 5.0:
                np.testing.assert_allclose(
                    var_after, var_before * np.exp2(gap / h), rtol=1e-9, atol=1e-12
                )
            assert (var_after <= p0 * (1.0 + 1e-11)).all()
            if frac == 50.0:
                np.testing.assert_allclose(var_after, p0, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("n_nulls", [25, 50])
def test_null_target_run_equals_clock_gap_and_split_gap_invariance(n_nulls):
    """A run of 25 or 50 null targets ages `P` identically to a clock gap of the
    same length, and splitting a gap with a zero-weight row produces the exact
    same post-gap prediction and coefficients."""
    rng = np.random.default_rng(29)
    n = 120
    x = rng.normal(size=(n, 2))
    y = 0.5 + 1.5 * x[:, 0] - 0.8 * x[:, 1] + 0.3 * rng.normal(size=n)
    base_df = pl.DataFrame(
        {
            "t": np.arange(n, dtype=float),
            "x0": x[:, 0],
            "x1": x[:, 1],
            "y": y,
            "w": np.ones(n),
        }
    )
    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=500.0,
        weight="w",
        half_life=500.0,
        coef_half_life=50.0,
        obs_var=1.0,
        p0=5.0,
        standardize=False,
        min_weight=0.0,
        max_error_inflation=float("inf"),
    )
    after_row = pl.DataFrame(
        {
            "t": [float(n - 1 + n_nulls + 1)],
            "x0": [0.7],
            "x1": [-0.4],
            "y": [2.2],
            "w": [1.0],
        }
    )
    null_rows = pl.DataFrame(
        {
            "t": np.arange(n, n + n_nulls, dtype=float),
            "x0": np.zeros(n_nulls),
            "x1": np.zeros(n_nulls),
            "y": pl.Series([None] * n_nulls, dtype=pl.Float64),
            "w": np.ones(n_nulls),
        }
    )
    zero_w = pl.DataFrame(
        {
            "t": [float(n - 1 + n_nulls / 2)],
            "x0": [5.0],
            "x1": [-5.0],
            "y": [1e4],
            "w": [0.0],
        }
    )

    out_gap = rp.ModelBank([spec], threads=1).fit_predict(pl.concat([base_df, after_row]))
    b_gap = rp.ModelBank([spec], threads=1)
    b_gap.fit(pl.concat([base_df, after_row]))

    out_nulls = rp.ModelBank([spec], threads=1).fit_predict(
        pl.concat([base_df, null_rows, after_row])
    )
    b_nulls = rp.ModelBank([spec], threads=1)
    b_nulls.fit(pl.concat([base_df, null_rows, after_row]))

    out_split = rp.ModelBank([spec], threads=1).fit_predict(pl.concat([base_df, zero_w, after_row]))
    b_split = rp.ModelBank([spec], threads=1)
    b_split.fit(pl.concat([base_df, zero_w, after_row]))

    p_gap = out_gap["k"].struct.field("pred_y")[-1]
    p_nulls = out_nulls["k"].struct.field("pred_y")[-1]
    p_split = out_split["k"].struct.field("pred_y")[-1]
    assert p_nulls == pytest.approx(p_gap, rel=1e-11, abs=1e-11)
    assert p_split == pytest.approx(p_gap, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(
        b_nulls.coef("k")["coef"].to_numpy(), b_gap.coef("k")["coef"].to_numpy(), rtol=1e-11
    )
    np.testing.assert_allclose(
        b_split.coef("k")["coef"].to_numpy(), b_gap.coef("k")["coef"].to_numpy(), rtol=1e-11
    )

    # Also verify RUN-10 information kept across 25 / 50 null targets is
    # `2^(-n_nulls / h)` (0.707 / 0.500), NOT `q * n_nulls^2`'s ~0.097 collapse.
    info_spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=10.0,
        weight="w",
        half_life=500.0,
        coef_half_life=50.0,
        obs_var=1.0,
        p0=100.0,
        standardize=False,
        min_weight=0.0,
        max_error_inflation=float("inf"),
        emit_se_coef=True,
    )
    b_before = rp.ModelBank([info_spec], threads=1)
    v_before = b_before.fit_predict(base_df)["k"].struct.unnest()["se_coef"][-1].to_numpy() ** 2
    buf = io.BytesIO()
    b_before.save(buf)
    b_after = rp.ModelBank.load_bytes(buf.getvalue(), specs=[info_spec])
    v_after = b_after.fit_predict(null_rows)["k"].struct.unnest()["se_coef"][-1].to_numpy() ** 2
    info_kept = v_before / v_after
    np.testing.assert_allclose(info_kept, 2.0 ** (-n_nulls / 50.0), rtol=1e-9)


@pytest.mark.parametrize(
    "revert",
    [[math.inf, math.inf, math.inf], [math.inf, 20.0, 50.0]],
    ids=["walk", "ou_revert"],
)
def test_explicit_q_matches_statsmodels_kalman_filter(revert):
    """Explicit `q` uses `q * D` for random walks and exact OU variance
    `q * (1 - phi^(2D)) / (1 - phi^2)` for reverting slots, matching
    statsmodels' `KalmanFilter` with time-varying `transition` and `state_cov`."""
    df = _irregular_frame(n=90, seed=404).with_columns(pl.lit(1.0).alias("w"))
    t = df["t"].to_numpy()
    dt = np.zeros(len(df))
    dt[1:] = np.diff(t)
    Z = np.column_stack([np.ones(len(df)), df["x0"].to_numpy(), df["x1"].to_numpy()])
    y = df["y"].to_numpy()
    q = np.array([1e-3, 3e-3, 2e-3])
    r_obs = 0.25
    p0 = 2.0
    n, k = Z.shape

    T_arr = np.zeros((k, k, n))
    Q_arr = np.zeros((k, k, n))
    for i in range(n):
        d = dt[i + 1] if i + 1 < n else 0.0
        for s in range(k):
            rh = revert[s]
            if math.isinf(rh):
                T_arr[s, s, i] = 1.0
                Q_arr[s, s, i] = q[s] * d
            else:
                T_arr[s, s, i] = 2.0 ** (-d / rh)
                a = 2.0 * math.log(2.0) / rh
                Q_arr[s, s, i] = q[s] * (-math.expm1(-a * d)) / (-math.expm1(-a))

    kf = SmKalmanFilter(k_endog=1, k_states=k)
    kf.bind(y[:, None])
    kf["design"] = Z.T[None, :, :]
    kf["obs_cov"] = np.full((1, 1, n), r_obs)
    kf["transition"] = T_arr
    kf["selection"] = np.eye(k)
    kf["state_cov"] = Q_arr
    init = Initialization(k)
    init.set(None, "known", constant=np.zeros(k), stationary_cov=p0 * r_obs * np.eye(k))
    kf.initialization = init
    res = kf.filter()
    want_pred = res.forecasts[0]

    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=100.0,
        weight="w",
        half_life=200.0,
        q=q.tolist(),
        obs_var=r_obs,
        p0=p0,
        revert_half_life=revert,
        standardize=False,
        min_weight=0.0,
        max_error_inflation=float("inf"),
    )
    out = rp.ModelBank([spec], threads=1).fit_predict(df)["k"].struct.unnest()
    got_pred = out["pred_y"].to_numpy()
    np.testing.assert_allclose(got_pred[1:], want_pred[1:], rtol=1e-10, atol=1e-10)


def test_smoother_and_horizons_match_numpy_discount_rts_and_correlated_per_slot():
    """`smooth_lag`, `smooth_span`, and `forecast_spans` follow the discount
    transition against an independent numpy RTS smoother and forecast variance;
    correlated features with per-slot `coef_half_life=[inf, 30, inf]` never emit
    null or NaN `smoothed_se_coef`."""
    df = _irregular_frame(n=90, seed=717).with_columns(pl.lit(1.0).alias("w"))
    t = df["t"].to_numpy()
    dt = np.zeros(len(df))
    dt[1:] = np.diff(t)
    Z = np.column_stack([np.ones(len(df)), df["x0"].to_numpy(), df["x1"].to_numpy()])
    y = df["y"].to_numpy()
    h = 40.0
    r_obs = 0.25
    p0 = 10.0
    lag = 12
    spans = [0.0, 2.5, 15.0]
    n, k = Z.shape

    # Independent numpy forward filter + forecast variances + fixed-lag RTS.
    b = np.zeros(k)
    P = p0 * r_obs * np.eye(k)
    bs, Ps, Pms = [], [], []
    want_fvar = np.zeros((n, len(spans)))
    for i in range(n):
        d = dt[i]
        Pm = _eigen_discount(P, d, h, p0 * r_obs)
        Pms.append(Pm)
        z = Z[i]
        for hi, sp in enumerate(spans):
            Pf = _eigen_discount(Pm, sp, h, p0 * r_obs)
            want_fvar[i, hi] = float(z @ Pf @ z) + r_obs
        pz = Pm @ z
        inn = float(z @ pz) + r_obs
        b = b + pz * ((y[i] - float(z @ b)) / inn)
        P = Pm - np.outer(pz, pz) / inn
        bs.append(b.copy())
        Ps.append(P.copy())

    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=100.0,
        weight="w",
        half_life=200.0,
        coef_half_life=h,
        obs_var=r_obs,
        p0=p0,
        standardize=False,
        min_weight=0.0,
        max_error_inflation=float("inf"),
        smooth_lag=lag,
        emit_smoothed_se=True,
        forecast_spans=spans,
    )
    out = rp.ModelBank([spec], threads=1).fit_predict(df)["k"].struct.unnest()
    for hi, sp in enumerate(spans):
        col = f"forecast_var_h{sp:g}_y"
        got_v = out[col].to_numpy()
        np.testing.assert_allclose(got_v[1:], want_fvar[1:, hi], rtol=1e-10, atol=1e-10)

    # Check RTS smoothed coef & SE on emitted rows.
    sm_coef = out["smoothed_coef"].to_list()
    sm_se = out["smoothed_se_coef"].to_list()
    for end in range(lag, n):
        m = bs[end].copy()
        V = Ps[end].copy()
        for idx in range(end - 1, end - lag - 1, -1):
            G = Ps[idx] @ np.linalg.inv(Pms[idx + 1])
            m = bs[idx] + G @ (m - bs[idx])
            V = Ps[idx] + G @ (V - Pms[idx + 1]) @ G.T
        np.testing.assert_allclose(sm_coef[end], m, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(sm_se[end], np.sqrt(np.diag(V)), rtol=1e-10, atol=1e-10)

    # Correlated features with per-slot coef_half_life=[inf, 30, inf]: zero NaN SEs.
    rng = np.random.default_rng(42)
    m_rows = 240
    x0 = rng.normal(size=m_rows)
    x1 = 0.9 * x0 + math.sqrt(1.0 - 0.81) * rng.normal(size=m_rows)
    yc = (
        1.0
        + (2.0 + np.sin(np.linspace(0, 5, m_rows))) * x0
        - 1.5 * x1
        + 0.5 * rng.normal(size=m_rows)
    )
    dfc = pl.DataFrame({"t": np.arange(m_rows, dtype=float), "x0": x0, "x1": x1, "y": yc})
    spec_c = rp.spec.kalman(
        "kc",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=10.0,
        half_life=200.0,
        coef_half_life=[math.inf, 30.0, math.inf],
        obs_var=0.25,
        standardize=False,
        smooth_lag=20,
        emit_smoothed_se=True,
    )
    outc = rp.ModelBank([spec_c], threads=1).fit_predict(dfc)["kc"].struct.unnest()
    coefs = outc["smoothed_coef"].to_list()
    ses = outc["smoothed_se_coef"].to_list()
    emitted = [
        se
        for c, se in zip(coefs, ses, strict=True)
        if c is not None and any(v is not None for v in c)
    ]
    assert len(emitted) > 150
    for row in emitted:
        assert row is not None
        assert all(v is not None and math.isfinite(v) and v >= 0.0 for v in row), row


@pytest.mark.parametrize(
    "kw",
    [
        {"coef_half_life": 50.0, "revert_half_life": 1e-3},
        {"coef_half_life": math.inf, "revert_half_life": 1e-3},
        {"q": [1e-3, 1e-3], "revert_half_life": 1e-3},
        {"q": [0.0, 0.0], "revert_half_life": 1e-3},
        {"coef_half_life": math.inf, "revert_half_life": 1e-4},
    ],
    ids=["hl50_r1e-3", "hlinf_r1e-3", "qpos_r1e-3", "q0_r1e-3", "hlinf_r1e-4"],
)
def test_gap2_05_tiny_revert_half_life_never_emits_unexplained_null_prediction(kw):
    """Every null prediction emitted by `kalman` carries a non-null `withheld_reason`."""
    rng = np.random.default_rng(5)
    n = 100
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + 0.5 * rng.normal(size=n)
    df = pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y})
    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x"],
        clock="t",
        gap_cap=10.0,
        half_life=50.0,
        **kw,
    )
    with pytest.warns(rp.ReadinessWarning, match="revert_half_life"):
        out = rp.ModelBank([spec], threads=1).fit_predict(df)["k"].struct.unnest()
    pred_null = out["pred_y"].is_null()
    has_reason = out["withheld_reason"].is_not_null()
    unexplained = int((pred_null & ~has_reason).sum())
    assert unexplained == 0, f"kw={kw}: {unexplained} null predictions had null withheld_reason"


def test_correlated_features_retain_half_life_silence_and_split_gap():
    """Under strongly correlated features (rho = 0.995 / 0.999), eigen-direction
    capping keeps discounting the observed sum direction at `coef_half_life`
    (matching `rls`), satisfies split-gap invariance across the binding cap, and
    returns an uncorrelated prior `p0 * I` after long silence."""
    h = 20.0
    for rho in (0.995, 0.999):
        recs_k, recs_r, recs_5h = [], [], []
        for seed in range(20):
            rng = np.random.default_rng(7 + seed)
            n = 340
            z = rng.normal(size=n)
            x1 = z + math.sqrt(1.0 - rho * rho) * rng.normal(size=n)
            x2 = z + math.sqrt(1.0 - rho * rho) * rng.normal(size=n)
            b = np.where(np.arange(n) < 200, 1.0, 2.0)
            y = b * (x1 + x2) + 0.2 * rng.normal(size=n)
            df = pl.DataFrame({"t": np.arange(n, dtype=float), "x1": x1, "x2": x2, "y": y})
            specs = [
                rp.spec.kalman(
                    "k",
                    targets=["y"],
                    features=["x1", "x2"],
                    fit_intercept=False,
                    clock="t",
                    gap_cap=1e6,
                    half_life=500.0,
                    coef_half_life=h,
                    p0=1.0,
                    standardize=False,
                    min_weight=0.0,
                    max_error_inflation=float("inf"),
                    coef_every=1,
                ),
                rp.spec.rls(
                    "r",
                    targets=["y"],
                    features=["x1", "x2"],
                    fit_intercept=False,
                    clock="t",
                    gap_cap=1e6,
                    half_life=h,
                    delta=1.0,
                    min_weight=0.0,
                    max_error_inflation=float("inf"),
                    coef_every=1,
                ),
            ]
            out = rp.ModelBank(specs, threads=1).fit_predict(df)
            idx_h = 200 + int(h)
            idx_5h = 200 + int(5 * h)
            ck_h = out["k"].struct.field("coef")[idx_h].to_numpy()
            cr_h = out["r"].struct.field("coef")[idx_h].to_numpy()
            ck_5h = out["k"].struct.field("coef")[idx_5h].to_numpy()
            # True sum of slopes `b1 + b2` steps from 2.0 to 4.0 at row 200.
            rec_k_h = (ck_h[0] + ck_h[1]) / 2.0 - 1.0
            rec_r_h = (cr_h[0] + cr_h[1]) / 2.0 - 1.0
            rec_k_5h = (ck_5h[0] + ck_5h[1]) / 2.0 - 1.0
            assert abs(rec_k_h - rec_r_h) < 0.06, (rho, seed, rec_k_h, rec_r_h)
            recs_k.append(rec_k_h)
            recs_r.append(rec_r_h)
            recs_5h.append(rec_k_5h)
        assert abs(float(np.mean(recs_k)) - float(np.mean(recs_r))) < 0.03, (
            rho,
            np.mean(recs_k),
            np.mean(recs_r),
        )
        assert 0.45 <= float(np.mean(recs_k)) <= 0.55, (rho, np.mean(recs_k), np.mean(recs_r))
        assert float(np.mean(recs_5h)) > 0.93, (rho, np.mean(recs_5h))

    # Split-gap invariance and long-silence uncorrelated prior `p0 * I`.
    rng = np.random.default_rng(11)
    n = 150
    z = rng.normal(size=n)
    x1 = z + 0.05 * rng.normal(size=n)
    x2 = z + 0.05 * rng.normal(size=n)
    y = x1 + x2 + 0.2 * rng.normal(size=n)
    base = pl.DataFrame(
        {"t": np.arange(n, dtype=float), "x1": x1, "x2": x2, "y": y, "w": np.ones(n)}
    )
    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x1", "x2"],
        fit_intercept=False,
        clock="t",
        gap_cap=1e6,
        weight="w",
        half_life=500.0,
        coef_half_life=h,
        obs_var=1.0,
        p0=1.0,
        standardize=False,
        min_weight=0.0,
        max_error_inflation=float("inf"),
        forecast_spans=[0.0],
    )
    t_end = float(n - 1)
    d1, d2 = 17.0, 23.0
    probe = pl.DataFrame(
        {"t": [t_end + d1 + d2], "x1": [1.0], "x2": [-1.0], "y": [0.5], "w": [1.0]}
    )
    mid = pl.DataFrame({"t": [t_end + d1], "x1": [0.0], "x2": [0.0], "y": [0.0], "w": [0.0]})
    b_one = rp.ModelBank([spec], threads=1)
    o_one = b_one.fit_predict(pl.concat([base, probe]))["k"].struct.unnest()
    b_two = rp.ModelBank([spec], threads=1)
    o_two = b_two.fit_predict(pl.concat([base, mid, probe]))["k"].struct.unnest()
    assert o_two["pred_y"][-1] == pytest.approx(o_one["pred_y"][-1], rel=1e-11, abs=1e-11)
    assert o_two["forecast_var_h0_y"][-1] == pytest.approx(
        o_one["forecast_var_h0_y"][-1], rel=1e-11, abs=1e-11
    )
    np.testing.assert_allclose(
        b_two.coef("k")["coef"].to_numpy(), b_one.coef("k")["coef"].to_numpy(), rtol=1e-11
    )

    # After 50 * h of silence, P = p0 * I so forecast_var_h0_y along [1, 1] and
    # [1, -1] both equal 2 * p0 + obs_var = 3.0 (zero stale correlation).
    b_sil = rp.ModelBank([spec], threads=1)
    b_sil.fit(base)
    buf = io.BytesIO()
    b_sil.save(buf)
    saved = buf.getvalue()
    for qx1, qx2 in ((1.0, 1.0), (1.0, -1.0)):
        b_q = rp.ModelBank.load_bytes(saved, specs=[spec])
        out_q = b_q.fit_predict(
            pl.DataFrame(
                {"t": [t_end + 50.0 * h], "x1": [qx1], "x2": [qx2], "y": [None], "w": [1.0]},
                schema={
                    "t": pl.Float64,
                    "x1": pl.Float64,
                    "x2": pl.Float64,
                    "y": pl.Float64,
                    "w": pl.Float64,
                },
            )
        )["k"].struct.unnest()
        assert out_q["forecast_var_h0_y"][0] == pytest.approx(3.0, rel=1e-9, abs=1e-9)


def test_tiny_revert_half_life_warnings_and_withheld_reason_contracts():
    """Underflowing `revert_half_life` warns at spec time on row clock and at
    fit time on explicit clocks; row 0 under `min_weight=0.0` emits
    `below_warm_rows` while skipped null-feature rows stay all-null."""
    # Row clock: warns immediately when 2^(-2 / r) underflows to 0.
    with pytest.warns(rp.RheonWarning, match="revert_half_life"):
        rp.spec.kalman(
            "row_tiny",
            targets=["y"],
            features=["x"],
            half_life=50.0,
            coef_half_life=20.0,
            revert_half_life=1e-3,
        )

    # Explicit clock: does not warn at spec construction (step size unknown),
    # warns once at fit_predict when a clock step underflows 2^(-2*d/r).
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        spec_clk = rp.spec.kalman(
            "clk_tiny",
            targets=["y"],
            features=["x"],
            clock="t",
            gap_cap=10.0,
            half_life=50.0,
            q=[1e-3, 1e-3],
            revert_half_life=1e-3,
        )
    assert not [w for w in rec if issubclass(w.category, rp.RheonWarning)]
    df = pl.DataFrame(
        {"t": [0.0, 1.0, 2.0, 3.0], "x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0]}
    )
    with pytest.warns(rp.ReadinessWarning, match="revert_half_life"):
        rp.ModelBank([spec_clk], threads=1).fit_predict(df)

    # Row 0 under min_weight=0.0 carries withheld_reason="below_warm_rows",
    # while a skipped null-feature row leaves both pred_y and withheld_reason null.
    spec_mw0 = rp.spec.kalman(
        "mw0",
        targets=["y"],
        features=["x"],
        half_life=50.0,
        coef_half_life=20.0,
        min_weight=0.0,
        max_error_inflation=float("inf"),
    )
    df_null = pl.DataFrame(
        {"x": [1.0, 2.0, None, 3.0], "y": [1.0, 2.0, 3.0, 4.0]},
        schema={"x": pl.Float64, "y": pl.Float64},
    )
    out = rp.ModelBank([spec_mw0], threads=1).fit_predict(df_null)["mw0"].struct.unnest()
    assert out["pred_y"][0] is None
    assert out["withheld_reason"][0] == "below_warm_rows"
    assert out["pred_y"][1] is not None
    assert out["withheld_reason"][1] is None
    assert out["pred_y"][2] is None
    assert out["withheld_reason"][2] is None
    assert out["pred_y"][3] is not None


@pytest.mark.parametrize("gap", [5.0, 25.0, 50.0, 100.0])
def test_pattern_c_information_kept_across_gap_matches_rls(gap):
    """Cross-model contract: across a clock gap `D` after a dense stream, the
    fraction of prior information kept by `kalman`, `ewridge`, and `rls` at the
    same half-life `h` is `2^(-D/h)`, with `rls` as reference."""
    h = 50.0
    n = 500
    # Orthogonal unit-norm design: x = +-1 alternating -> exact closed-form info.
    x = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    y = np.zeros(n)
    base = pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y})
    # One probe row at `t = n` (step 1) vs `t = n + gap` (step 1 + gap):
    # post-probe slope = 1 / (I_kept + 1), so `I_kept(1 + D) / I_kept(1) = 2^(-D/h)`.
    probe_0 = pl.DataFrame({"t": [float(n)], "x": [1.0], "y": [1.0]})
    probe_d = pl.DataFrame({"t": [float(n) + gap], "x": [1.0], "y": [1.0]})

    specs = [
        rp.spec.rls(
            "rls",
            targets=["y"],
            features=["x"],
            fit_intercept=False,
            clock="t",
            gap_cap=500.0,
            half_life=h,
            delta=1e-9,
            min_weight=0.0,
            max_error_inflation=float("inf"),
        ),
        rp.spec.ewridge(
            "ewridge",
            targets=["y"],
            features=["x"],
            fit_intercept=False,
            clock="t",
            gap_cap=500.0,
            half_life=h,
            ridge=1e-9,
            solve_every=1,
            min_weight=0.0,
        ),
        rp.spec.kalman(
            "kalman",
            targets=["y"],
            features=["x"],
            fit_intercept=False,
            clock="t",
            gap_cap=500.0,
            half_life=500.0,
            coef_half_life=h,
            obs_var=1.0,
            p0=1e6,
            standardize=False,
            min_weight=0.0,
            max_error_inflation=float("inf"),
        ),
    ]

    info = {}
    for label, probe in (("0", probe_0), ("d", probe_d)):
        bank = rp.ModelBank(specs, threads=1)
        bank.fit(pl.concat([base, probe]))
        info[label] = {
            name: (1.0 / float(bank.coef(name)["coef"][0]) - 1.0)
            for name in ("rls", "ewridge", "kalman")
        }

    want = 2.0 ** (-gap / h)
    ref_ratio = info["d"]["rls"] / info["0"]["rls"]
    assert ref_ratio == pytest.approx(want, rel=1e-9)
    for name in ("ewridge", "kalman"):
        ratio = info["d"][name] / info["0"][name]
        assert ratio == pytest.approx(ref_ratio, rel=1e-6), (
            f"{name} gap={gap}: ratio={ratio} vs rls={ref_ratio} (want {want})"
        )
