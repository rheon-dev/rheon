"""E25: Holt's linear trend method — the no-features forecasting baseline."""

import math

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


def _spec(**kw):
    d = dict(targets=["y0"], clock="t", gap_cap=100.0, half_life=5.0, min_weight=3.0)
    d.update(kw)
    return rp.spec.holt("m", **d)


def _run(df, **kw):
    return rp.ModelBank([_spec(coef_every=0, **kw)]).fit_predict(df)


def _trending(n=500, slope=2.0, noise=0.5, step=1.0, seed=0):
    t = np.arange(float(n)) * step
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"t": t, "y0": 3.0 + slope * t + noise * rng.standard_normal(n)})


def test_needs_no_features():
    spec = _spec()
    assert spec["features"] == []
    assert rp.spec.output_fields(spec) == [
        "pred_y0",
        "resid_y0",
        "weight_sum",
        "settled_frac",
        "withheld_reason",
        "coef",
    ]


def test_recovers_a_linear_trend():
    out = _run(_trending())
    level, trend = out["m"].struct.field("coef").to_list()[-1]
    assert trend == pytest.approx(2.0, abs=0.1)
    assert level == pytest.approx(3.0 + 2.0 * 499, rel=0.01)


def test_predicts_the_next_value():
    df = _trending()
    out = _run(df)
    pred = out["m"].struct.field("pred_y0").to_list()[-1]
    # 0.343 off measured; a forecast one step stale is the slope, 2.0, off,
    # so a bound of 2.0 let that through.
    assert pred == pytest.approx(df["y0"].to_list()[-1], abs=1.0)


def test_an_infinite_trend_halflife_learns_the_whole_history_drift():
    """``trend_half_life=inf`` forgets no slope, as ``inf`` means everywhere
    else here. It used to pin the trend at zero, so the fit lagged a trending
    series (review 2026-09-12, S30)."""
    out = _run(_trending(), trend_half_life=float("inf"))
    _, trend = out["m"].struct.field("coef").to_list()[-1]
    assert trend == pytest.approx(2.0, abs=0.1)


def test_lam_one_is_an_infinite_halflife():
    """``lam=1`` is no forgetting, as for every other model: the same fit as
    ``half_life=inf``. It became ``-inf`` on its way to a half-life and was
    refused in ``level_half_life``'s name (review 2026-09-12, S30)."""
    df = _trending(n=200)
    kw = dict(targets=["y0"], clock="t", gap_cap=100.0, min_weight=3.0)
    kw["trend_half_life"] = float("inf")
    by_lam = rp.ModelBank([rp.spec.holt("m", lam=1.0, **kw)]).fit_predict(df)
    by_inf = rp.ModelBank([rp.spec.holt("m", half_life=float("inf"), **kw)]).fit_predict(df)
    assert by_lam.equals(by_inf, null_equal=True)


def test_the_level_halflife_has_one_name():
    """``half_life`` is holt's level half-life, ``inf`` included, under one
    name: ``level_half_life``, a second name for the same knob that built a
    second dict shape (review 2026-10-06, TA6), is refused naming it
    (docs/PLAN.md task 196, N16). Under two names, the builder had taken
    ``inf`` under one and refused it under the other (review 2026-09-12,
    S27)."""
    kw = dict(targets=["y0"], clock="t", gap_cap=100.0, min_weight=3.0)
    with pytest.raises(TypeError, match="level_half_life was renamed half_life"):
        rp.spec.holt("m", level_half_life=float("inf"), **kw)
    spec = rp.spec.holt("m", half_life=float("inf"), **kw)
    assert "level_half_life" not in spec["model"]
    out = rp.ModelBank([spec]).fit_predict(_trending(n=200))
    assert out["m"].struct.field("weight_sum")[-1] == 199.0, "no forgetting"


def test_irregular_clock_extrapolates_the_right_distance():
    # The trend is per clock unit, so a 5-unit gap must forecast 5 units ahead.
    df = _trending(n=400, step=5.0, noise=0.0)
    out = _run(df, half_life=20.0)
    pred = out["m"].struct.field("pred_y0").to_list()[-1]
    assert pred == pytest.approx(df["y0"].to_list()[-1], rel=0.01)


def test_flat_series_has_no_trend():
    df = pl.DataFrame({"t": np.arange(200.0), "y0": np.full(200, 7.0)})
    level, trend = _run(df)["m"].struct.field("coef").to_list()[-1]
    assert level == pytest.approx(7.0, abs=1e-6)
    assert abs(trend) < 1e-6


def test_is_a_baseline_a_regression_should_beat():
    # On data with a real feature relationship, ewridge must beat Holt; on a
    # pure trend with no informative feature, Holt should win.
    rng = np.random.default_rng(3)
    n = 2000
    t = np.arange(float(n))
    x = rng.standard_normal(n)
    df = pl.DataFrame({"t": t, "x0": x, "y0": 0.05 * t + 3.0 * x + 0.1 * rng.standard_normal(n)})

    holt_out = _run(df, half_life=20.0)
    ridge_out = rp.ModelBank(
        [
            rp.spec.ewridge(
                "m",
                targets=["y0"],
                features=["x0"],
                clock="t",
                gap_cap=100.0,
                half_life=20.0,
                min_weight=3.0,
                max_rows_between_solves=1,
            )
        ]
    ).fit_predict(df)

    def mse(out):
        p = out["m"].struct.field("pred_y0").to_numpy().astype(float)
        y = df["y0"].to_numpy()
        m = np.isfinite(p)
        return float(np.mean((p[m] - y[m]) ** 2))

    assert mse(ridge_out) < mse(holt_out), "a real feature should beat the baseline"


def test_chunk_invariance_and_save_load(tmp_path):
    df = _trending(n=300, seed=4)
    spec = _spec()
    one = rp.ModelBank([spec]).fit_predict(df).select("m").unnest("m")
    bank = rp.ModelBank([spec])
    many = (
        pl.concat([bank.fit_predict(df.slice(i, 31)) for i in range(0, df.height, 31)])
        .select("m")
        .unnest("m")
    )
    keep = [c for c in one.columns if not c.startswith("coef")]
    assert one.select(keep).equals(many.select(keep), null_equal=True)

    a = rp.ModelBank([spec])
    a.fit_predict(df.slice(0, 150))
    p = tmp_path / "h.state"
    a.save(p)
    b = rp.ModelBank.load(p, specs=[spec])
    rest = df.slice(150, 150)
    assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True)


def test_the_spec_halflife_alone_is_enough(tmp_path):
    """The level's half-life is the spec's ``half_life``, which satisfies the
    "one of half-life/lam is required" rule alone. The README's Holt
    example gave a second name for it, and used to be refused (IMPROVEMENTS
    U6); the second name is gone (docs/PLAN.md task 196)."""
    df = _trending(n=200)
    d = dict(targets=["y0"], clock="t", gap_cap=100.0, min_weight=3.0, trend_half_life=80.0)
    by_halflife = rp.spec.holt("m", half_life=20.0, **d)
    a = rp.ModelBank([by_halflife]).fit_predict(df)
    assert a["m"].struct.field("pred_y0").drop_nulls().len() > 150
    # And the field names stay ungridded -- no `@h` suffix from a phantom grid.
    assert [f.name for f in a.schema["m"].fields] == rp.spec.output_fields(by_halflife)


def test_a_holt_spec_still_needs_one_of_them():
    with pytest.raises(ValueError, match="this model needs a half_life, and none is given"):
        rp.spec.holt("m", targets=["y0"], trend_half_life=100.0)
    with pytest.raises(ValueError, match="half_life must be above 0"):
        rp.spec.holt("m", targets=["y0"], half_life=-1.0)


def test_other_models_do_not_get_the_exemption():
    with pytest.raises(ValueError, match="this model needs a half_life, and none is given"):
        rp.spec.kalman("m", targets=["y0"], features=["x0"], coef_half_life=50.0)


def test_bad_config_rejected():
    with pytest.raises(ValueError, match="half_life"):
        _spec(half_life=0.0)
    with pytest.raises(ValueError, match="trend_half_life"):
        _spec(trend_half_life=0.0)


def test_other_models_still_require_features():
    with pytest.raises(ValueError, match="features must name at least one column, but it is empty"):
        rp.spec.ewridge("m", targets=["y0"], features=[], half_life=10.0)


@pytest.mark.parametrize("half_life", [5.0, 50.0, 1e9])
def test_the_default_trend_half_life_is_four_level_half_lives(half_life):
    """Unset, the trend forgets at four times the level's half-life: the
    same model as ``trend_half_life = 4 * half_life`` given, to the bit, on
    an irregular clock with uneven weights; a trend memory a part in a
    thousand longer is another model (task 278, batch 27), where the stream
    outlives it: while next to nothing is forgotten every row takes the line
    fit's slope, which reads no half-life."""
    rng = np.random.default_rng(3)
    n = 2000
    t = np.cumsum(rng.uniform(0.2, 2.0, n))
    y = 3.0 + 0.5 * t + 0.3 * np.cumsum(rng.standard_normal(n))
    df = pl.DataFrame({"t": t, "y0": y, "w": rng.uniform(0.5, 1.5, n)})
    kw = dict(weight="w", half_life=half_life)
    default = _run(df, **kw)
    given = _run(df, trend_half_life=4.0 * half_life, **kw)
    assert default.equals(given, null_equal=True)
    longer = _run(df, trend_half_life=4.004 * half_life, **kw)
    same = longer["m"].struct.field("pred_y0").equals(default["m"].struct.field("pred_y0"))
    assert same == (half_life > t[-1])


def test_the_default_trend_half_life_follows_lam_and_inf():
    """Under ``lam`` the level's half-life is ``-ln 2 / ln lam`` rows, and
    the trend's default is four of them; under ``half_life=inf`` it is
    ``inf``. Each is the spelled-out model, to the bit."""
    df = _trending(n=600, step=1.0)
    lam = 0.98
    kw = dict(targets=["y0"], min_weight=3.0, coef_every=0)
    by_lam = rp.ModelBank([rp.spec.holt("m", lam=lam, **kw)]).fit_predict(df)
    spelled = rp.ModelBank(
        [rp.spec.holt("m", lam=lam, trend_half_life=4.0 * -math.log(2) / math.log(lam), **kw)]
    ).fit_predict(df)
    assert by_lam.equals(spelled, null_equal=True)
    inf = float("inf")
    by_inf = _run(df, half_life=inf)
    assert by_inf.equals(_run(df, half_life=inf, trend_half_life=inf), null_equal=True)


# ---- PLAN 908 (FLT-01): clock-weighted trend cap, tied stamps, start weights ----


def _trend_cap(h_trend: float) -> float:
    """Maximum clock one slope counts: ``sqrt(3) * trend_half_life / ln(2)``."""
    return math.sqrt(3.0) * h_trend / math.log(2.0)


def _exact_nonseasonal_known(
    t: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    h_level: float,
    h_trend: float | None,
    h_damp: float | None,
    initial_level: float,
    initial_trend: float = 0.0,
    gap_cap: float = 1e9,
) -> np.ndarray:
    """Non-seasonal known-start recursion from its definitions: level weight
    ``W = A / u``, trend clock ``V' = lam_b * V + c`` with ``c = min(s, cap)``
    and tied-stamp update ``b' = b + (l' - l) * units / V``."""
    n = len(t)
    preds = np.full(n, np.nan)
    level = initial_level
    slope = initial_trend if h_trend is not None else 0.0
    since = 1.0  # start stands one clock unit before the first row
    rows_w = 0.0
    unfilled = 1.0
    v_trend: float | None = None
    last_t: float | None = None

    def decay(s: float, h: float) -> float:
        return 0.5 ** (s / h) if math.isfinite(h) else 1.0

    for i in range(n):
        wi = float(w[i])
        yi = None if np.isnan(y[i]) else float(y[i])
        d = 0.0 if last_t is None else min(float(t[i] - last_t), gap_cap)
        s = since + d
        if h_trend is not None:
            if h_damp is not None:
                phi = decay(1.0, h_damp)
                phi_s = phi * (1.0 - phi**s) / (1.0 - phi)
            else:
                phi_s = s
            big = level + phi_s * slope
        else:
            phi_s = s
            big = level
        preds[i] = big
        if wi <= 0.0:
            continue
        last_t = float(t[i])
        if yi is None:
            since = s
            continue
        lam_l = decay(s, h_level)
        rows_w = lam_l * rows_w + wi
        unfilled = lam_l * unfilled
        gain = wi * (1.0 - unfilled) / rows_w
        new_level = big + gain * (yi - big)
        if h_trend is not None:
            if h_damp is not None:
                phi_pow = decay(s, h_damp)
                carried = slope * phi_pow
                r = math.log(2.0) / h_damp
                units = math.expm1(r) / r if s == 0.0 else phi_pow * s / phi_s
            else:
                carried = slope
                units = 1.0
            lam_b = decay(s, h_trend)
            c = min(s, _trend_cap(h_trend))
            if s == 0.0:
                if v_trend is not None and v_trend > 0.0:
                    slope = carried + (new_level - level) * units / v_trend
            else:
                held = c / (1.0 - lam_b) if v_trend is None else v_trend
                v_trend = lam_b * held + c
                slope = (lam_b * held * carried + (c / s) * (new_level - level) * units) / v_trend
        level = new_level
        since = 0.0
    return preds


@pytest.mark.parametrize("kind", ["warm", "known", "known_damped", "seasonal_add", "seasonal_mul"])
def test_trend_slope_clock_cap_holds_on_both_sides_across_starts(kind):
    """A slope over a step ``s`` counts at most ``cap = sqrt(3) * h_trend / ln 2``
    clock units (``V' = lam_b * V + c``, ``c = min(s, cap)``). Tested on both
    sides of ``cap`` across warm, known, damped, and seasonal starts on the jump
    row and the following unit-step row (where ``V_after`` is directly observed),
    plus ``forecast_spans``, chunk invariance, and mid-stream save/load
    (PLAN 908, FLT-01)."""
    h_level, h_trend = 10.0, 40.0
    cap = _trend_cap(h_trend)
    rng = np.random.default_rng(9081)
    n0 = 200
    t0 = np.arange(float(n0))
    y0 = 20.0 + 0.1 * t0 + rng.normal(0.0, 0.5, n0)
    y_jump = 20.0 + 0.1 * n0 + 8.0
    y_after = 20.0 + 0.1 * n0 + 2.0

    for factor in (0.5, 0.99, 1.01, 2.0, 20.0):
        s = factor * cap
        t = np.concatenate([t0, [t0[-1] + s, t0[-1] + s + 1.0]])
        y = np.concatenate([y0, [y_jump, y_after]])
        kw: dict[str, object] = dict(
            targets=["y"],
            clock="t",
            gap_cap=1e6,
            half_life=h_level,
            trend_half_life=h_trend,
            min_weight=0.0,
            coef_every=0,
        )
        if kind == "known":
            kw.update(start="known", initial_level=20.0, initial_trend=0.1, forecast_spans=[5.0])
        elif kind == "warm":
            kw["forecast_spans"] = [5.0]
        elif kind == "known_damped":
            kw.update(start="known", initial_level=20.0, initial_trend=0.1, damping_half_life=120.0)
        elif kind == "seasonal_add":
            kw.update(
                start="known",
                initial_level=20.0,
                initial_trend=0.1,
                seasonal="add",
                seasonal_periods=4,
                period=4.0,
                seasonal_half_life=60.0,
                initial_seasonal=[0.5, -0.5, 0.2, -0.2],
            )
        else:
            kw.update(
                start="known",
                initial_level=20.0,
                initial_trend=0.1,
                seasonal="mul",
                seasonal_periods=4,
                period=4.0,
                seasonal_half_life=60.0,
                initial_seasonal=[1.02, 0.98, 1.01, 0.99],
            )
        spec = rp.spec.holt("h", **kw)
        df = pl.DataFrame({"t": t, "y": y})
        out = rp.ModelBank([spec]).fit_predict(df)["h"].struct.unnest()
        l_before, b_before = out["coef"][n0 - 1][:2]
        l_jump, b_jump = out["coef"][n0][:2]
        l_next, b_next = out["coef"][n0 + 1][:2]

        v_before = (
            (1.0 - 0.5 ** ((n0 - 1) / h_trend)) / (1.0 - 0.5 ** (1.0 / h_trend))
            if kind == "warm"
            else 1.0 / (1.0 - 0.5 ** (1.0 / h_trend))
        )
        lam_b = 0.5 ** (s / h_trend)
        held = lam_b * v_before
        if kind == "known_damped":
            phi = 0.5 ** (1.0 / 120.0)
            kept = phi**s
            phi_s = phi * (1.0 - kept) / (1.0 - phi)
            slope_jump = (l_jump - l_before) * kept / phi_s
        else:
            kept = 1.0
            slope_jump = (l_jump - l_before) / s

        c_used = min(s, cap)
        v_jump_capped = held + c_used
        want_jump_capped = (held * kept * b_before + c_used * slope_jump) / v_jump_capped
        assert b_jump == pytest.approx(want_jump_capped, rel=1e-12, abs=1e-12), (kind, factor)

        # Row n0 + 1 (unit step after the jump) directly exposes V_after (capped vs uncapped).
        lam1 = 0.5 ** (1.0 / h_trend)
        kept1 = 0.5 ** (1.0 / 120.0) if kind == "known_damped" else 1.0
        slope_next = l_next - l_jump
        want_next_capped = (lam1 * v_jump_capped * kept1 * b_jump + slope_next) / (
            lam1 * v_jump_capped + 1.0
        )
        assert b_next == pytest.approx(want_next_capped, rel=1e-12, abs=1e-12), (kind, factor)

        v_jump_uncapped = held + s
        want_jump_uncapped = (held * kept * b_before + s * slope_jump) / v_jump_uncapped
        want_next_uncapped = (lam1 * v_jump_uncapped * kept1 * want_jump_uncapped + slope_next) / (
            lam1 * v_jump_uncapped + 1.0
        )
        if factor < 1.0:
            assert b_jump == pytest.approx(want_jump_uncapped, rel=1e-12, abs=1e-12)
            assert b_next == pytest.approx(want_next_uncapped, rel=1e-12, abs=1e-12)
        else:
            assert (
                abs(b_jump - want_jump_uncapped) > 1e-8 or abs(b_next - want_next_uncapped) > 1e-5
            ), (kind, factor)

        if kind in ("warm", "known"):
            assert out["forecast_h5_y"][n0 + 1] == pytest.approx(
                l_jump + b_jump * (1.0 + 5.0), rel=1e-12, abs=1e-12
            )

        # Chunk invariance and save/load right before the long gap.
        if factor == 2.0:
            a = rp.ModelBank([spec])
            a.fit_predict(df[:n0])
            b = rp.ModelBank.load_bytes(a.save_bytes())
            tail = df[n0:]
            ta = a.fit_predict(tail)["h"]
            tb = b.fit_predict(tail)["h"]
            assert ta.equals(tb, null_equal=True)
            assert out[n0:].drop("coef").equals(ta.struct.unnest().drop("coef"), null_equal=True)


def test_trend_slope_clock_cap_interacts_with_gap_cap_and_session_gap():
    """``gap_cap`` and ``session_gap`` determine the effective step ``s`` before
    the trend slope cap ``c = min(s, cap)`` applies (PLAN 908, FLT-01)."""
    h_level, h_trend = 10.0, 40.0
    cap = _trend_cap(h_trend)
    rng = np.random.default_rng(9082)
    n0 = 200
    t0 = np.arange(float(n0))
    y0 = 20.0 + 0.1 * t0 + rng.normal(0.0, 0.5, n0)
    t_big = np.concatenate([t0, [t0[-1] + 5000.0, t0[-1] + 5001.0]])
    y_big = np.concatenate([y0, [20.0 + 0.1 * n0 + 8.0, 20.0 + 0.1 * n0 + 2.0]])
    v_b = 1.0 / (1.0 - 0.5 ** (1.0 / h_trend))
    lam1 = 0.5 ** (1.0 / h_trend)

    # (a) gap_cap below vs above cap
    df_big = pl.DataFrame({"t": t_big, "y": y_big})
    for gc_factor in (0.5, 5.0):
        s_eff = gc_factor * cap
        spec = rp.spec.holt(
            "h",
            targets=["y"],
            clock="t",
            gap_cap=s_eff,
            half_life=h_level,
            trend_half_life=h_trend,
            start="known",
            initial_level=20.0,
            initial_trend=0.1,
            min_weight=0.0,
            coef_every=0,
        )
        out = rp.ModelBank([spec]).fit_predict(df_big)["h"].struct.unnest()
        l_b, b_b = out["coef"][n0 - 1]
        l_j, b_j = out["coef"][n0]
        l_n, b_n = out["coef"][n0 + 1]
        c_eff = min(s_eff, cap)
        held = (0.5 ** (s_eff / h_trend)) * v_b
        want_j = (held * b_b + c_eff * (l_j - l_b) / s_eff) / (held + c_eff)
        v_j = held + c_eff
        want_n = (lam1 * v_j * b_j + (l_n - l_j)) / (lam1 * v_j + 1.0)
        assert b_j == pytest.approx(want_j, rel=1e-12, abs=1e-12), gc_factor
        assert b_n == pytest.approx(want_n, rel=1e-12, abs=1e-12), gc_factor

    # (b) session_gap below vs above cap
    df_sess = pl.DataFrame({"t": t_big, "s": ["d1"] * n0 + ["d2", "d2"], "y": y_big})
    for sg_factor in (0.5, 3.0):
        s_eff = sg_factor * cap
        spec = rp.spec.holt(
            "h",
            targets=["y"],
            clock="t",
            gap_cap=1e6,
            session="s",
            session_gap=s_eff,
            half_life=h_level,
            trend_half_life=h_trend,
            start="known",
            initial_level=20.0,
            initial_trend=0.1,
            min_weight=0.0,
            coef_every=0,
        )
        out = rp.ModelBank([spec]).fit_predict(df_sess)["h"].struct.unnest()
        l_b, b_b = out["coef"][n0 - 1]
        l_j, b_j = out["coef"][n0]
        l_n, b_n = out["coef"][n0 + 1]
        c_eff = min(s_eff, cap)
        held = (0.5 ** (s_eff / h_trend)) * v_b
        want_j = (held * b_b + c_eff * (l_j - l_b) / s_eff) / (held + c_eff)
        v_j = held + c_eff
        want_n = (lam1 * v_j * b_j + (l_n - l_j)) / (lam1 * v_j + 1.0)
        assert b_j == pytest.approx(want_j, rel=1e-12, abs=1e-12), sg_factor
        assert b_n == pytest.approx(want_n, rel=1e-12, abs=1e-12), sg_factor


def test_same_timestamp_rows_update_trend_only_after_clock_advances():
    """Rows sharing the initial timestamp keep ``trend == 0`` (no elapsed clock),
    whereas once positive clock has accumulated, subsequent same-timestamp rows
    (``dt = 0``) add ``(l' - l) * units / V`` to the trend without increasing
    ``V`` (PLAN 908, FLT-01)."""
    h_level, h_trend, h_damp = 10.0, 40.0, 50.0
    # Side 1: every row at t = 0 -> no slope yet under warm start.
    df_zero = pl.DataFrame({"t": [0.0] * 6, "y": [10.0, 12.0, 15.0, 11.0, 14.0, 16.0]})
    spec_warm = rp.spec.holt(
        "h",
        targets=["y"],
        clock="t",
        gap_cap=100.0,
        half_life=h_level,
        trend_half_life=h_trend,
        min_weight=0.0,
        coef_every=0,
    )
    out_z = rp.ModelBank([spec_warm]).fit_predict(df_zero)["h"].struct.unnest()
    assert [c[1] for c in out_z["coef"].to_list()] == [0.0] * 6

    # Side 2: 350 unit steps (past warm-up line fit) followed by three tied rows at t = 349.
    n0 = 350
    t = np.concatenate([np.arange(float(n0)), [float(n0 - 1)] * 3])
    y = np.concatenate([5.0 + 0.5 * np.arange(float(n0)), [200.0, 210.0, 150.0]])
    df = pl.DataFrame({"t": t, "y": y})
    for label, extra in (
        ("warm", {}),
        ("known", {"start": "known", "initial_level": 5.0, "initial_trend": 0.5}),
        (
            "damped",
            {
                "start": "known",
                "initial_level": 5.0,
                "initial_trend": 0.5,
                "damping_half_life": h_damp,
            },
        ),
    ):
        spec = rp.spec.holt(
            "h",
            targets=["y"],
            clock="t",
            gap_cap=100.0,
            half_life=h_level,
            trend_half_life=h_trend,
            min_weight=0.0,
            coef_every=0,
            **extra,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["h"].struct.unnest()
        coefs = out["coef"].to_list()
        v = (
            1.0 / (1.0 - 0.5 ** (1.0 / h_trend))
            if extra
            else (1.0 - 0.5 ** ((n0 - 1) / h_trend)) / (1.0 - 0.5 ** (1.0 / h_trend))
        )
        r = math.log(2.0) / h_damp
        units = math.expm1(r) / r if label == "damped" else 1.0
        for idx in (n0, n0 + 1, n0 + 2):
            l_prev, b_prev = coefs[idx - 1]
            l_cur, b_cur = coefs[idx]
            want_b = b_prev + (l_cur - l_prev) * units / v
            assert abs(b_cur - b_prev) > 1e-3, (label, idx)
            assert b_cur == pytest.approx(want_b, rel=1e-12, abs=1e-12), (label, idx)
        # Chunk split and save/load between tied timestamps.
        a = rp.ModelBank([spec])
        first = a.fit_predict(df[: n0 + 1])["h"]
        b = rp.ModelBank.load_bytes(a.save_bytes())
        rest = b.fit_predict(df[n0 + 1 :])["h"]
        both = pl.concat([first, rest]).struct.unnest().drop("coef")
        assert both.equals(out.drop("coef"), null_equal=True), label


@pytest.mark.parametrize("start", ["known", "heuristic"])
@pytest.mark.parametrize(("trend", "damped"), [(False, False), (True, False), (True, True)])
def test_non_seasonal_known_and_heuristic_starts_are_invariant_to_weight_scale(
    start, trend, damped
):
    """Scaling every row's weight by a constant moves no forecast under
    non-seasonal ``known`` or ``heuristic`` starts, with uneven steps and zero
    weights (PLAN 908, FLT-01)."""
    rng = np.random.default_rng(9083)
    n = 200
    s = rng.exponential(1.0, n)
    s[0] = 0.0
    t = np.cumsum(s)
    y = 10.0 + 0.2 * t + rng.normal(0.0, 0.8, n)
    w = rng.lognormal(0.0, 0.5, n)
    w[15::31] = 0.0
    kw: dict[str, object] = dict(
        targets=["y"],
        clock="t",
        weight="w",
        gap_cap=100.0,
        half_life=15.0,
        min_weight=0.0,
        start=start,
    )
    if not trend:
        kw["trend"] = False
    else:
        kw["trend_half_life"] = 60.0
    if damped:
        kw["damping_half_life"] = 80.0
    if start == "known":
        kw["initial_level"] = 10.0
        if trend:
            kw["initial_trend"] = 0.2
    spec = rp.spec.holt("h", **kw)
    one, *scaled = (
        rp.ModelBank([spec])
        .fit_predict(pl.DataFrame({"t": t, "y": y, "w": by * w}))["h"]
        .struct.field("pred_y")
        .to_numpy()
        for by in (1.0, 1e3, 1e-3)
    )
    assert np.isfinite(one[20:]).all()
    for got in scaled:
        np.testing.assert_allclose(got, one, rtol=1e-9, equal_nan=True)


def test_non_seasonal_known_start_matches_exact_a_over_u_and_datetime_handover():
    """(1) On irregular Poisson steps with uneven and zero weights, non-seasonal
    ``start="known"`` matches the exact ``W = A / u`` and capped trend clock
    recursion to 1e-12; (2) handing a settled hourly ``Datetime`` fit over to
    ``start="known"`` tracks the uninterrupted fit closely instead of reading
    3,600 seconds/row as 3,600x evidence (PLAN 908, FLT-01)."""
    from datetime import datetime, timedelta

    rng = np.random.default_rng(9083)
    n = 250
    s = rng.exponential(1.0, n)
    s[0] = 0.0
    t = np.cumsum(s)
    y = 10.0 + 0.2 * t + rng.normal(0.0, 0.8, n)
    w = rng.lognormal(0.0, 0.5, n)
    w[15::31] = 0.0
    df = pl.DataFrame({"t": t, "y": y, "w": w})
    for trend, damped in ((False, False), (True, False), (True, True)):
        kw: dict[str, object] = dict(
            targets=["y"],
            clock="t",
            weight="w",
            gap_cap=100.0,
            half_life=15.0,
            min_weight=0.0,
            start="known",
            initial_level=10.0,
        )
        if not trend:
            kw["trend"] = False
        else:
            kw["trend_half_life"] = 60.0
            kw["initial_trend"] = 0.2
        if damped:
            kw["damping_half_life"] = 80.0
        got = rp.ModelBank([rp.spec.holt("h", **kw)]).fit_predict(df)["h"].struct.field("pred_y")
        want = _exact_nonseasonal_known(
            t,
            y,
            w,
            h_level=15.0,
            h_trend=60.0 if trend else None,
            h_damp=80.0 if damped else None,
            initial_level=10.0,
            initial_trend=0.2,
            gap_cap=100.0,
        )
        np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-12, atol=1e-12)

    # Hourly Datetime clock handover (3,600 clock seconds per row).
    rng_h = np.random.default_rng(9084)
    n_fit, n_eval = 400, 120
    start_dt = datetime(2026, 1, 1)
    dts = [start_dt + timedelta(hours=i) for i in range(n_fit + n_eval)]
    y_h = 50.0 + 0.05 * np.arange(n_fit + n_eval) + rng_h.normal(0.0, 1.0, n_fit + n_eval)
    df_fit = pl.DataFrame({"t": dts[:n_fit], "y": y_h[:n_fit]})
    df_eval = pl.DataFrame({"t": dts[n_fit:], "y": y_h[n_fit:]})
    spec_warm = rp.spec.holt(
        "h",
        targets=["y"],
        clock="t",
        gap_cap="1d",
        half_life="20h",
        trend_half_life="80h",
        min_weight=0.0,
    )
    fit = rp.ModelBank([spec_warm])
    fit.fit(df_fit)
    st = {r["term"]: r["coef"] for r in fit.coef().iter_rows(named=True)}
    spec_known = rp.spec.holt(
        "h",
        targets=["y"],
        clock="t",
        gap_cap="1d",
        half_life="20h",
        trend_half_life="80h",
        start="known",
        initial_level=st["level"] + st["trend"] * (3600.0 - 1.0),
        initial_trend=st["trend"],
        min_weight=0.0,
    )
    p_cont = fit.fit_predict(df_eval)["h"].struct.field("pred_y").to_numpy()
    p_hand = rp.ModelBank([spec_known]).fit_predict(df_eval)["h"].struct.field("pred_y").to_numpy()
    assert float(np.max(np.abs(p_cont[10:] - p_hand[10:]))) < 0.15


def test_non_seasonal_heuristic_start_beats_statsmodels_after_first_forecast():
    """On a noisy trending series, ``start="heuristic"`` matches statsmodels'
    ``ExponentialSmoothing`` on the first served forecast (row 10) and forgets
    the noisy 10-row starting slope far faster afterwards because the start
    weighs its 10 rows rather than a settled history (PLAN 908, FLT-01)."""
    import warnings

    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    h_level, h_trend = 20.0, 80.0
    alpha = 1.0 - 0.5 ** (1.0 / h_level)
    beta = 1.0 - 0.5 ** (1.0 / h_trend)
    n = 250
    err_rheon, err_sm = [], []
    for seed in range(20):
        rng = np.random.default_rng(9085 + seed)
        truth = 10.0 + 0.05 * np.arange(n) + np.cumsum(rng.normal(0.0, 0.05, n))
        y = truth + rng.normal(0.0, 1.0, n)
        spec = rp.spec.holt(
            "h",
            targets=["y"],
            half_life=h_level,
            trend_half_life=h_trend,
            start="heuristic",
            min_weight=0.0,
        )
        got = (
            rp.ModelBank([spec])
            .fit_predict(pl.DataFrame({"y": y}))["h"]
            .struct.field("pred_y")
            .to_numpy()
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = np.asarray(
                ExponentialSmoothing(y, trend="add", initialization_method="heuristic")
                .fit(smoothing_level=alpha, smoothing_trend=beta, optimized=False)
                .fittedvalues
            )
        assert np.isnan(got[:10]).all()
        assert abs(got[10] - theirs[10]) <= 16.0 * np.spacing(max(abs(got[10]), abs(theirs[10])))
        err_rheon.append(float(np.mean((got[11:] - truth[11:]) ** 2)))
        err_sm.append(float(np.mean((theirs[11:] - truth[11:]) ** 2)))
    assert math.sqrt(float(np.mean(err_rheon))) < 0.5 * math.sqrt(float(np.mean(err_sm)))


def test_known_start_multi_target_leading_nulls_isolates_each_targets_clock():
    """With two targets under ``start="known"`` where ``y1`` has leading nulls
    while ``y0`` learns, ``y1`` matches both a single-target bank on ``y1``
    alone to the bit and the exact ``W = A / u`` recursion to 1e-12, across
    chunks and mid-stream save/load (PLAN 908, FLT-01)."""
    rng = np.random.default_rng(9086)
    n, lead = 150, 35
    s = rng.exponential(1.0, n)
    s[0] = 0.0
    t = np.cumsum(s)
    y0 = 10.0 + 0.1 * t + rng.normal(0.0, 0.5, n)
    y1 = 30.0 - 0.05 * t + rng.normal(0.0, 0.5, n)
    y1_arr = np.where(np.arange(n) < lead, np.nan, y1)
    y1_col = pl.Series("y1", [None if np.isnan(v) else float(v) for v in y1_arr], dtype=pl.Float64)

    df_both = pl.DataFrame({"t": t, "y0": y0, "y1": y1_col})
    df_one = pl.DataFrame({"t": t, "y1": y1_col})
    spec_both = rp.spec.holt(
        "h",
        targets=["y0", "y1"],
        clock="t",
        gap_cap=100.0,
        half_life=15.0,
        trend_half_life=60.0,
        start="known",
        initial_level=[10.0, 30.0],
        initial_trend=[0.1, -0.05],
        min_weight=0.0,
    )
    spec_one = rp.spec.holt(
        "h",
        targets=["y1"],
        clock="t",
        gap_cap=100.0,
        half_life=15.0,
        trend_half_life=60.0,
        start="known",
        initial_level=30.0,
        initial_trend=-0.05,
        min_weight=0.0,
    )
    out_both = rp.ModelBank([spec_both]).fit_predict(df_both)["h"].struct.field("pred_y1")
    out_one = rp.ModelBank([spec_one]).fit_predict(df_one)["h"].struct.field("pred_y1")
    assert out_both.equals(out_one, null_equal=True)
    want = _exact_nonseasonal_known(
        t,
        y1_arr,
        np.ones(n),
        h_level=15.0,
        h_trend=60.0,
        h_damp=None,
        initial_level=30.0,
        initial_trend=-0.05,
        gap_cap=100.0,
    )
    np.testing.assert_allclose(out_both.to_numpy(), want, rtol=1e-12, atol=1e-12)

    # Chunk invariance and save/load during the leading-null stretch and after y1 arrives.
    bank = rp.ModelBank([spec_both])
    parts = []
    for at in range(0, n, 17):
        if at in (17, 51):
            bank = rp.ModelBank.load_bytes(bank.save_bytes())
        parts.append(bank.fit_predict(df_both[at : at + 17])["h"].struct.field("pred_y1"))
    assert pl.concat(parts).equals(out_both, null_equal=True)
