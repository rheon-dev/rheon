"""End-to-end Python regression tests for caps, memory accounting, clock shadow,
pin spellings, and Mondrian cap messaging.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import rheon
from rheon import polars as rp

TIER = "essential"

_REFUSAL = (pl.exceptions.ComputeError, ValueError)


def test_bank_new_and_load_check_caps_before_allocating() -> None:
    """Spec caps past max_total_bytes are refused upfront before allocating models."""
    big_hst = rp.spec.half_space_trees(
        "h",
        features=["x0"],
        n_trees=1,
        height=22,
        window_rows=10,
        max_state_bytes=129 << 20,
    )
    with pytest.raises(ValueError, match=r"max_state_bytes.*max_total_bytes"):
        rp.ModelBank([big_hst], max_total_bytes=64 << 20)

    small = rp.spec.ewridge(
        "r",
        targets=["y"],
        features=["x0"],
        half_life=20.0,
        emit_robust_se=True,
        max_state_bytes=512 << 10,
    )
    saved = rp.ModelBank([small]).save_bytes()
    with pytest.raises(ValueError, match=r"max_state_bytes.*max_total_bytes"):
        rp.ModelBank.load_bytes(saved, [small], max_total_bytes=256 << 10)


def test_giacomini_white_unallocatable_lags_and_docstring() -> None:
    """Huge lag counts under a large cap return ValueError cleanly, and the
    docstring states per-target enforcement accurately."""
    doc = rp.eval.giacomini_white.__doc__ or ""
    assert "one target's state may hold per group" in doc

    df = pl.DataFrame(
        {
            "m1": [{"resid_y": 1.0}, {"resid_y": 2.0}, {"resid_y": 3.0}],
            "m2": [{"resid_y": 1.5}, {"resid_y": 1.5}, {"resid_y": 2.5}],
        }
    )
    with pytest.raises(ValueError, match=r"cannot allocate|byte range|max_state_bytes"):
        rp.eval.giacomini_white(
            df,
            a="m1",
            b="m2",
            lags=1 << 40,
            max_state_bytes=(1 << 63) - 1,
        )


def test_vector_ar_and_hmm_and_corrchange_cap_refusals() -> None:
    """VAR checked byte arithmetic, HMM over-1-GiB total clause, and corrchange
    row-window raisable cap."""
    with pytest.raises(ValueError, match=r"max_state_bytes|byte range|lags"):
        rp.spec.vector_ar("v", targets=["y"], lags=(1 << 31) - 2, max_state_bytes=16 << 30)

    with pytest.raises(ValueError, match=r"35184741190960.*max_total_bytes"):
        rp.spec.vector_ar("v", targets=["y"], lags=(1 << 20) + 1, max_state_bytes=1 << 20)

    with pytest.raises(ValueError, match=r"max_state_bytes.*max_total_bytes"):
        rp.spec.hmm(
            "h",
            features=["x0"],
            n_components=12_000,
            warm_rows=12_000,
            precision_prior=1e-2,
            half_life=float("inf"),
            max_state_bytes=1 << 20,
        )

    # corrchange row window past 64 MiB can be raised via max_state_bytes.
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.ModelBank([rp.spec.corrchange("cc", features=["x0", "x1"], window_rows=4_194_305)])
    raised = rp.spec.corrchange(
        "cc", features=["x0", "x1"], window_rows=4_194_305, max_state_bytes=67_108_880
    )
    assert raised["max_state_bytes"] == 67_108_880
    with pytest.raises(ValueError, match="window_rows"):
        spec = rp.spec.corrchange(
            "cc", features=["x0", "x1"], window_rows=50, max_state_bytes=10_000
        )
        rp.ModelBank([spec])


def test_kmeans_respects_sub_256mib_cap_and_warms_linearly() -> None:
    """Written max_state_bytes below 256 MiB bounds warm-up, and large warm_rows
    warms up in linear time."""
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.spec.kmeans(
            "k",
            features=["x0", "x1", "x2", "x3"],
            n_clusters=3,
            warm_rows=100_000,
            half_life=float("inf"),
            max_state_bytes=1 << 20,
        )

    n = 4_000
    rng = np.random.default_rng(7)
    df = pl.DataFrame({"x0": rng.standard_normal(n), "x1": rng.standard_normal(n)})
    spec = rp.spec.kmeans(
        "k", features=["x0", "x1"], n_clusters=3, warm_rows=3_500, lam=0.999, init="first"
    )
    out = rp.ModelBank([spec]).fit_predict(df)
    assert out["k"].struct.field("cluster").tail(100).null_count() == 0


def test_row_counted_conformal_p_rings_counted_in_total_bytes() -> None:
    """20 groups with row-counted conformal_p_window_rows are counted in
    total_bytes() and enforced by max_total_bytes."""
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        group="g",
        half_life=50.0,
        emit_conformal_p=True,
        conformal_p_window_rows=4000,
    )
    n_groups = 20
    per_group = 400
    n = n_groups * per_group
    xs = np.sin(np.arange(n) * 0.23)
    df = pl.DataFrame(
        {
            "g": [f"g{i % n_groups}" for i in range(n)],
            "x0": xs,
            "y": 1.5 * xs + (np.arange(n) % 7) * 0.1,
        }
    )

    bank = rp.ModelBank([spec], max_total_bytes=100_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rheon.ReadinessWarning)
        bank.fit_predict(df)
    assert bank.total_bytes() > 150_000
    saved = bank.save_bytes()
    with pytest.raises(_REFUSAL, match=r"max_total_bytes.*100000"):
        bank.fit_predict(df.head(40))
    assert bank.save_bytes() == saved


def test_kalman_smooth_span_eq_gap_cap_refuses_whole_without_breaking_bank() -> None:
    """Kalman smooth_span == gap_cap refuses bursting chunk whole via pre-pass
    without breaking the bank."""
    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0"],
        clock="t",
        gap_cap=0.1,
        q=[1e-4, 1e-4],
        smooth_span=0.1,
        half_life=float("inf"),
        max_state_bytes=40_000,
    )
    bank = rp.ModelBank([spec])
    warm = pl.DataFrame(
        {
            "t": [0.0, 1.0, 2.0, 3.0, 4.0],
            "x0": [0.1, 0.2, 0.3, 0.4, 0.5],
            "y": [1.0, 1.1, 1.2, 1.3, 1.4],
        }
    )
    bank.fit_predict(warm)
    before = bank.save_bytes()

    burst_t = [10.0 + float(i // 100) for i in range(500)]
    burst_x = [float(np.sin(i * 0.13)) for i in range(500)]
    burst_y = [1.0 + 0.5 * x for x in burst_x]
    burst = pl.DataFrame({"t": burst_t, "x0": burst_x, "y": burst_y})
    with pytest.raises(_REFUSAL, match=r"40000.*refused the chunk"):
        bank.fit_predict(burst)
    assert not bank.is_broken
    assert bank.save_bytes() == before


def test_counter_refusal_omits_calibration_when_not_enabled() -> None:
    """Counter refusal for emit_breaks + emit_specification without
    emit_calibration says diagnostics' clock rings, not calibration's."""
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        clock="t",
        gap_cap=100.0,
        half_life=float("inf"),
        horizon_span=10.0,
        emit_breaks=True,
        emit_specification=True,
        max_state_bytes=6000,
    )
    n = 400
    xs = np.sin(np.arange(n) * 0.17)
    df = pl.DataFrame({"t": np.arange(n) * 0.01, "x0": xs, "y": 2.0 * xs + 0.1})
    with pytest.raises(_REFUSAL, match="the diagnostics' clock rings") as exc:
        rp.ModelBank([spec]).fit_predict(df)
    assert "the calibration's clock rings" not in str(exc.value)


def test_pin_spellings_limits_learned_and_radius_auto() -> None:
    """half_space_trees(limits='learned') and hoeffding_tree_regressor(radius='auto')
    resolve identically to None and refuse invalid spellings cleanly."""
    df = pl.DataFrame(
        {
            "x0": [i * 0.1 for i in range(40)],
            "x1": [-i * 0.2 for i in range(40)],
            "y": [i * 0.3 + 1.0 for i in range(40)],
        }
    )

    h_none = rp.spec.half_space_trees(
        "h", features=["x0", "x1"], n_trees=4, height=3, window_rows=10, seed=7
    )
    h_str = rp.spec.half_space_trees(
        "h", features=["x0", "x1"], n_trees=4, height=3, window_rows=10, limits="learned", seed=7
    )
    h_map = rp.spec.half_space_trees(
        "h",
        features=["x0", "x1"],
        n_trees=4,
        height=3,
        window_rows=10,
        limits={"x0": "learned", "x1": "learned"},
        seed=7,
    )
    assert h_str == h_none
    assert h_map == h_none
    o_none = rp.ModelBank([h_none]).fit_predict(df)
    o_str = rp.ModelBank([h_str]).fit_predict(df)
    assert o_none.equals(o_str)

    # Mixed explicit + learned per feature.
    h_mix_explicit = rp.spec.half_space_trees(
        "h",
        features=["x0", "x1"],
        n_trees=4,
        height=3,
        window_rows=10,
        limits={"x0": (0.0, 4.0)},
        seed=7,
    )
    h_mix_learned = rp.spec.half_space_trees(
        "h",
        features=["x0", "x1"],
        n_trees=4,
        height=3,
        window_rows=10,
        limits={"x0": (0.0, 4.0), "x1": "learned"},
        seed=7,
    )
    assert h_mix_learned == h_mix_explicit

    with pytest.raises(ValueError, match="not in features"):
        rp.spec.half_space_trees("h", features=["x0"], limits={"bogus": "learned"})
    with pytest.raises(ValueError, match=r'limits must be "learned"'):
        rp.spec.half_space_trees("h", features=["x0"], limits="bogus")  # type: ignore[arg-type]

    t_none = rp.spec.hoeffding_tree_regressor(
        "t", targets=["y"], features=["x0"], grace_period=20.0
    )
    t_auto = rp.spec.hoeffding_tree_regressor(
        "t", targets=["y"], features=["x0"], grace_period=20.0, radius="auto"
    )
    assert t_auto == t_none
    assert rp.ModelBank([t_none]).fit_predict(df).equals(rp.ModelBank([t_auto]).fit_predict(df))
    with pytest.raises(ValueError, match=r'number.*"auto"'):
        rp.spec.hoeffding_tree_regressor(
            "t",
            targets=["y"],
            features=["x0"],
            radius="bogus",  # type: ignore[arg-type]
        )


def test_amf_honest_cap_notice_and_load_refusal() -> None:
    """Mondrian cap warning and load refusal state honestly that raising the cap
    after saturation only splits newly reached regions outside existing boxes."""
    spec = rp.spec.amf_regressor(
        "f", targets=["y"], features=["x0", "x1"], n_estimators=2, seed=7, max_state_bytes=1024
    )
    n = 40
    x0 = [i * 0.31 for i in range(n)]
    x1 = [float(np.sin(i * 0.73)) for i in range(n)]
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": [a + b for a, b in zip(x0, x1, strict=True)]})
    bank = rp.ModelBank([spec])
    with pytest.warns(
        rheon.ReadinessWarning, match=r"newly reached regions outside already-stretched"
    ):
        bank.fit_predict(df)

    saved = bank.save_bytes()
    tighter = rp.spec.amf_regressor(
        "f", targets=["y"], features=["x0", "x1"], n_estimators=2, seed=7, max_state_bytes=384
    )
    with pytest.raises(
        ValueError,
        match=r"already-stretched leaf boxes.*rebuild|rebuild.*already-stretched leaf boxes",
    ):
        rp.ModelBank.load_bytes(saved, [tighter])
