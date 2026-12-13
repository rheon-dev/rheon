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
    )
    bank = rp.ModelBank([k_spec, r_spec], threads=1)
    bank.fit(df)
    got_k = bank.coef("k")["coef"].to_numpy()
    got_r = bank.coef("r")["coef"].to_numpy()

    np.testing.assert_allclose(got_k, want_wls, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got_k, got_r, rtol=1e-8, atol=1e-8)


def test_information_kept_across_gap_and_fifty_half_lives_cap():
    """Information kept across a gap `D` in `[0.1h, 5h]` is `2^(-D/h)` before
    `p0` binds, caps cleanly at `p0` once bound, and after 50 half-lives of
    silence `P` equals `p0` and never exceeds it."""
    h = 50.0
    rng = np.random.default_rng(17)
    n = 400
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + 0.5 * rng.normal(size=n)
    base_df = pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y})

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
            emit_se_coef=True,
        )
        bank = rp.ModelBank([spec], threads=1)
        out_before = bank.fit_predict(base_df)["k"].struct.unnest()
        var_before = out_before["se_coef"][-1].to_numpy() ** 2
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
            expected = np.minimum(var_before * np.exp2(gap / h), p0)
            np.testing.assert_allclose(var_after, expected, rtol=1e-9, atol=1e-12)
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
        s = (
            np.minimum(np.exp2(d / (2.0 * h)), np.sqrt((p0 * r_obs) / np.diag(P)))
            if d > 0
            else np.ones(k)
        )
        s = np.where(np.diag(P) >= p0 * r_obs, 1.0, s)
        Pm = (P * s[:, None]) * s[None, :]
        Pms.append(Pm)
        z = Z[i]
        for hi, sp in enumerate(spans):
            sf = (
                np.minimum(np.exp2(sp / (2.0 * h)), np.sqrt((p0 * r_obs) / np.diag(Pm)))
                if sp > 0
                else np.ones(k)
            )
            sf = np.where(np.diag(Pm) >= p0 * r_obs, 1.0, sf)
            Pf = (Pm * sf[:, None]) * sf[None, :]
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
    out = rp.ModelBank([spec], threads=1).fit_predict(df)["k"].struct.unnest()
    pred_null = out["pred_y"].is_null()
    has_reason = out["withheld_reason"].is_not_null()
    unexplained = int((pred_null & ~has_reason).sum())
    assert unexplained == 0, f"kw={kw}: {unexplained} null predictions had null withheld_reason"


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
