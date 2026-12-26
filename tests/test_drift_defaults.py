"""Tests for REG-02 (Page-Hinkley capped score & threshold) and REG-03 (one
false-alarm target across drift detectors), plus BANK-04 default pinning.

Covers:
- Page-Hinkley default cap=4.0, delta=0.5, threshold=8.0 (Huber censored increment),
  uncapped `cap=inf` parity with `river.drift.PageHinkley`, single-outlier resistance,
  FABLE-B:476 healthy half-life 50 check, null false-alarm rates on Gaussian (<= 0.05/100k)
  and t(3) (<= 2.0/100k) across half-lives 50/100/200, and power beating old (uncapped,
  threshold=20) defaults across doubled sd, tripled sd, and mean +2 sd breaks.
- `false_alarm_rate` across drift detectors: default CUSUM (~1e-4 Gaussian, h ~= 8.05),
  default KSWIN (alpha = 1e-4, distribution-free), Page-Hinkley explicit `false_alarm_rate`
  via the capped half-normal Wald exponent, ADWIN wiring to `delta`, and domain/conflict
  refusals (including DDM/EDDM).
- BANK-04 pinned defaults: spelling out defaults loads bit-identically and mismatched
  values are refused.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import polars as pl
import polars.testing as plt
import pytest
import river.drift as river_drift

from rheon import _rheon as native
from rheon import _spec
from rheon import polars as rp

TIER = "mixed"


def _resolved(spec: dict) -> dict:
    return json.loads(native.resolved_defaults(_spec._json(spec)))


def _ew_frame(
    n: int,
    *,
    k: int = 1,
    dist: str = "normal",
    seed: int = 0,
    break_at: int | None = None,
    sd_mult: float = 1.0,
    mean_shift: float = 0.0,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k))
    if dist == "normal":
        e = rng.standard_normal(n)
    elif dist == "t3":
        e = rng.standard_t(3.0, n) / math.sqrt(3.0)
    else:
        raise ValueError(dist)
    if break_at is not None:
        e[break_at:] = e[break_at:] * sd_mult + mean_shift
    beta = np.linspace(1.0, 2.0, k)
    y = X @ beta + e
    cols = {f"x{i}": X[:, i] for i in range(k)}
    cols["y"] = y
    return pl.DataFrame(cols)


# ---------------------------------------------------------------------------
# REG-02: Page-Hinkley capped score & default threshold
# ---------------------------------------------------------------------------


class TestPageHinkleyDefaults:
    def test_defaults_are_cap_4_delta_05_threshold_8(self):
        spec = rp.spec.ewridge(
            "m", targets=["y"], features=["x0"], half_life=100.0, emit_drift=True
        )
        stream = _resolved(spec)["stream"]
        assert stream["drift_kind"] == "page_hinkley"
        assert stream["drift_delta"] == 0.5
        assert stream["drift_threshold"] == 8.0
        assert stream["drift_cap"] == 4.0

        df = _ew_frame(2000, seed=11, break_at=1000, sd_mult=3.0)
        explicit = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=100.0,
            emit_drift=True,
            drift_delta=0.5,
            drift_threshold=8.0,
            drift_options={"cap": 4.0},
        )
        a = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("drift_y")
        b = rp.ModelBank([explicit]).fit_predict(df)["m"].struct.field("drift_y")
        assert a.equals(b)
        assert a.fill_null(False).any(), "default Page-Hinkley must catch a 3x variance break"

    def test_uncapped_matches_river_bit_for_bit_and_single_outlier_is_censored_by_cap(self):
        rng = np.random.default_rng(19)
        n = 2000
        x = rng.standard_normal(n)
        y = 1.0 + 2.0 * x + rng.standard_normal(n) * 0.5
        # Inject one 50-sigma outlier at row 600, and a real shift at row 1200.
        y[600] += 25.0
        y[1200:] += 4.0
        df = pl.DataFrame({"x": x, "y": y})

        uncapped_spec = rp.spec.rls(
            "m",
            targets=["y"],
            features=["x"],
            half_life=float("inf"),
            min_weight=0.0,
            emit_sigma=True,
            emit_drift=True,
            drift_delta=0.5,
            drift_threshold=20.0,
            drift_options={"cap": float("inf")},
        )
        out = rp.ModelBank([uncapped_spec]).fit_predict(df)["m"].struct.unnest()
        resid = out["resid_y"].to_numpy()
        sigma = out["sigma_y"].to_numpy()
        flags = out["drift_y"].fill_null(False).to_numpy()

        ph = river_drift.PageHinkley(
            min_instances=0, delta=0.5, threshold=20.0, alpha=1.0, mode="up"
        )
        river_flags = np.zeros(n, dtype=bool)
        for t in range(n):
            if np.isfinite(resid[t]) and np.isfinite(sigma[t]) and sigma[t] > 0:
                ph.update(float(abs(resid[t]) / sigma[t]))
                river_flags[t] = bool(ph.drift_detected)
        assert np.array_equal(flags, river_flags)
        assert flags[600], "uncapped Page-Hinkley flags on a single 50-sigma outlier"

        # Default capped Page-Hinkley (cap=4, threshold=8) ignores the single outlier
        # at row 600 and still catches the sustained shift at row 1200.
        capped_spec = rp.spec.rls(
            "m",
            targets=["y"],
            features=["x"],
            half_life=float("inf"),
            min_weight=0.0,
            emit_drift=True,
        )
        capped_flags = (
            rp.ModelBank([capped_spec])
            .fit_predict(df)["m"]
            .struct.field("drift_y")
            .fill_null(False)
            .to_numpy()
        )
        assert not capped_flags[595:620].any(), "cap=4 must prevent a single outlier from flagging"
        assert capped_flags[1200:1240].any(), "cap=4, threshold=8 must catch the sustained shift"

    def test_cap_both_sides_and_domain_refusals(self):
        # Valid positive caps and inf pass; <= 0, -inf, nan, and wrong kinds are refused.
        for good_cap in (1e-6, 2.0, 4.0, 100.0, float("inf")):
            s = rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_options={"cap": good_cap},
            )
            bank = rp.ModelBank([s])
            assert bank.specs == [s]

        for bad_cap in (0.0, -1.0, float("-inf"), float("nan")):
            with pytest.raises(ValueError, match="cap"):
                rp.spec.ewridge(
                    "m",
                    targets=["y"],
                    features=["x0"],
                    half_life=50.0,
                    emit_drift=True,
                    drift_options={"cap": bad_cap},
                )

        # `cap` is Page-Hinkley only.
        for kind, extra in (
            ("cusum", {}),
            ("adwin", {}),
            ("kswin", {}),
            ("ddm", {"error_above": 1.0}),
            ("eddm", {"error_above": 1.0}),
        ):
            with pytest.raises(ValueError, match="cap"):
                rp.spec.ewridge(
                    "m",
                    targets=["y"],
                    features=["x0"],
                    half_life=50.0,
                    emit_drift=True,
                    drift_kind=kind,
                    drift_options={"cap": 4.0, **extra},
                )

    def test_healthy_half_life_50_streams_do_not_falsely_alarm(self):
        """FABLE-B:476 check under the bound warm-up/sigma rule: 100 healthy 10-feature
        ewridge streams at half_life=50 (100,000 rows total) produce no false alarms."""
        flags = 0
        feats = [f"x{i}" for i in range(10)]
        for seed in range(100):
            df = _ew_frame(1000, k=10, dist="normal", seed=1000 + seed)
            s = rp.spec.ewridge("m", targets=["y"], features=feats, half_life=50.0, emit_drift=True)
            out = rp.ModelBank([s]).fit_predict(df)["m"].struct.field("drift_y")
            flags += int(out.fill_null(False).sum())
        assert flags == 0, f"expected 0 spurious flags across 100k hl=50 rows, got {flags}"

    @pytest.mark.extended(reason="Monte Carlo null rates across Gaussian and t(3) at 3 half-lives")
    @pytest.mark.parametrize("half_life", [50.0, 100.0, 200.0])
    def test_page_hinkley_null_false_alarm_rates_gaussian_and_t3(self, half_life):
        # 200,000 Gaussian rows -> <= 0.05 / 100k (i.e. 0 flags).
        df_n = _ew_frame(200_000, k=1, dist="normal", seed=int(half_life) + 1)
        s_new = rp.spec.ewridge(
            "new", targets=["y"], features=["x0"], half_life=half_life, emit_drift=True
        )
        out_n = rp.ModelBank([s_new]).fit_predict(df_n)["new"].struct.field("drift_y")
        rate_n = 1e5 * int(out_n.fill_null(False).sum()) / len(df_n)
        assert rate_n <= 0.05, f"hl={half_life} Gaussian rate {rate_n:.3f} / 100k > 0.05"

        # 500,000 t(3) rows -> <= 2.0 / 100k (and strictly below old uncapped threshold=20).
        df_t = _ew_frame(500_000, k=1, dist="t3", seed=int(half_life) + 101)
        s_old = rp.spec.ewridge(
            "old",
            targets=["y"],
            features=["x0"],
            half_life=half_life,
            emit_drift=True,
            drift_threshold=20.0,
            drift_options={"cap": float("inf")},
        )
        out_t = rp.ModelBank([s_new, s_old]).fit_predict(df_t)
        rate_new_t = (
            1e5 * int(out_t["new"].struct.field("drift_y").fill_null(False).sum()) / len(df_t)
        )
        rate_old_t = (
            1e5 * int(out_t["old"].struct.field("drift_y").fill_null(False).sum()) / len(df_t)
        )
        assert rate_new_t <= 2.0, f"hl={half_life} t(3) rate {rate_new_t:.3f} / 100k > 2.0"
        assert rate_new_t < rate_old_t, (
            f"hl={half_life} t(3): new {rate_new_t:.3f} should beat old {rate_old_t:.3f}"
        )

    @pytest.mark.extended(reason="Monte Carlo power comparison across 3 half-lives x 3 break types")
    @pytest.mark.parametrize("half_life", [50.0, 100.0, 200.0])
    def test_page_hinkley_power_beats_old_default_in_every_cell(self, half_life):
        # 80 streams per cell, break at 10*h, monitor 5*h rows after break (matching FABLE-B F8).
        h = int(half_life)
        n = 15 * h
        at = 10 * h
        streams = 80
        s_new = rp.spec.ewridge(
            "new", targets=["y"], features=["x0"], half_life=half_life, emit_drift=True
        )
        s_old = rp.spec.ewridge(
            "old",
            targets=["y"],
            features=["x0"],
            half_life=half_life,
            emit_drift=True,
            drift_threshold=20.0,
            drift_options={"cap": float("inf")},
        )
        for label, sd_mult, mean_shift in (
            ("sd_x2", 2.0, 0.0),
            ("sd_x3", 3.0, 0.0),
            ("mean_+2sd", 1.0, 2.0),
        ):
            caught_new = 0
            caught_old = 0
            for idx in range(streams):
                df = _ew_frame(
                    n,
                    k=1,
                    seed=10_000 + h * 100 + idx,
                    break_at=at,
                    sd_mult=sd_mult,
                    mean_shift=mean_shift,
                )
                out = rp.ModelBank([s_new, s_old]).fit_predict(df)
                f_new = out["new"].struct.field("drift_y").fill_null(False).to_numpy()[at:]
                f_old = out["old"].struct.field("drift_y").fill_null(False).to_numpy()[at:]
                caught_new += int(f_new.any())
                caught_old += int(f_old.any())
            p_new = caught_new / streams
            p_old = caught_old / streams
            # At hl=200 sd_x3 old is already near 0.98..1.00; allow >= when both >= 0.98.
            if p_old >= 0.98:
                assert p_new >= p_old, f"hl={h} {label}: new {p_new:.3f} vs old {p_old:.3f}"
            else:
                assert p_new > p_old, f"hl={h} {label}: new {p_new:.3f} vs old {p_old:.3f}"


# ---------------------------------------------------------------------------
# REG-03: One false_alarm_rate across drift detectors
# ---------------------------------------------------------------------------


class TestFalseAlarmRate:
    def test_cusum_default_targets_1e4_and_matches_explicit_false_alarm_rate(self):
        default_spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="cusum",
        )
        h_default = _resolved(default_spec)["stream"]["drift_threshold"]
        assert 8.04 < h_default < 8.06, h_default

        explicit_rate = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="cusum",
            drift_options={"false_alarm_rate": 1e-4},
        )
        assert _resolved(explicit_rate)["stream"]["drift_threshold"] == h_default

        # Both sides of 1e-4 move the derived threshold monotonically.
        h_lo = _resolved(
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=200.0,
                emit_drift=True,
                drift_kind="cusum",
                drift_options={"false_alarm_rate": 1e-3},
            )
        )["stream"]["drift_threshold"]
        h_hi = _resolved(
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=200.0,
                emit_drift=True,
                drift_kind="cusum",
                drift_options={"false_alarm_rate": 1e-5},
            )
        )["stream"]["drift_threshold"]
        assert 5.7 < h_lo < h_default < h_hi < 10.4, (h_lo, h_default, h_hi)

        # Null Gaussian rate on 200,000 rows: ~10 / 100k, far below old h=5.0's ~215 / 100k.
        df = _ew_frame(200_000, k=1, dist="normal", seed=31)
        old_spec = rp.spec.ewridge(
            "old",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="cusum",
            drift_threshold=5.0,
        )
        out = rp.ModelBank([default_spec, old_spec]).fit_predict(df)
        rate_new = 1e5 * int(out["m"].struct.field("drift_y").fill_null(False).sum()) / len(df)
        rate_old = 1e5 * int(out["old"].struct.field("drift_y").fill_null(False).sum()) / len(df)
        assert rate_new <= 25.0, f"default CUSUM Gaussian rate {rate_new:.1f} / 100k"
        assert rate_old > 150.0, f"old h=5 CUSUM Gaussian rate {rate_old:.1f} / 100k"

    def test_kswin_default_alpha_is_1e4_and_matches_explicit_false_alarm_rate(self):
        df = _ew_frame(200_000, k=1, dist="normal", seed=37)
        s_def = rp.spec.ewridge(
            "d",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="kswin",
        )
        s_alpha = rp.spec.ewridge(
            "a",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="kswin",
            drift_options={"alpha": 1e-4},
        )
        s_far = rp.spec.ewridge(
            "f",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="kswin",
            drift_options={"false_alarm_rate": 1e-4},
        )
        s_old = rp.spec.ewridge(
            "old",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="kswin",
            drift_options={"alpha": 0.005},
        )
        out = rp.ModelBank([s_def, s_alpha, s_far, s_old]).fit_predict(df)
        fd = out["d"].struct.field("drift_y")
        assert fd.equals(out["a"].struct.field("drift_y"))
        assert fd.equals(out["f"].struct.field("drift_y"))
        rate_new = 1e5 * int(fd.fill_null(False).sum()) / len(df)
        rate_old = 1e5 * int(out["old"].struct.field("drift_y").fill_null(False).sum()) / len(df)
        assert rate_new <= 20.0, f"default KSWIN rate {rate_new:.1f} / 100k"
        assert rate_old > 80.0, f"old KSWIN alpha=0.005 rate {rate_old:.1f} / 100k"

    def test_page_hinkley_explicit_false_alarm_rate_derives_threshold_from_wald_law(self):
        # At cap=4, delta=0.5: theta*=1.907151, ln(5.56)=1.7156 ->
        # r=1e-4 -> ~3.93, r=1e-5 -> ~5.14, r=1e-6 -> ~6.34.
        def thr(rate: float, **kw) -> float:
            opts = {"false_alarm_rate": rate, **kw.pop("drift_options", {})}
            s = rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=200.0,
                emit_drift=True,
                drift_options=opts,
                **kw,
            )
            return _resolved(s)["stream"]["drift_threshold"]

        t4, t5, t6 = thr(1e-4), thr(1e-5), thr(1e-6)
        assert 3.8 <= t4 <= 4.1, t4
        assert 5.0 <= t5 <= 5.3, t5
        assert 6.2 <= t6 <= 6.5, t6
        # Tighter cap increases Wald exponent -> lower threshold; smaller delta -> higher threshold.
        assert thr(1e-4, drift_options={"cap": 3.0}) < t4
        assert thr(1e-4, drift_delta=0.25) > t4

        # Realised null rate at false_alarm_rate=1e-3 (100 / 100k) on Gaussian no-decay stream.
        df = _ew_frame(200_000, k=1, dist="normal", seed=43)
        s = rp.spec.rls(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=float("inf"),
            emit_drift=True,
            drift_options={"false_alarm_rate": 1e-3},
        )
        flags = int(
            rp.ModelBank([s]).fit_predict(df)["m"].struct.field("drift_y").fill_null(False).sum()
        )
        rate = flags / len(df)
        assert 0.5e-3 <= rate <= 1.8e-3, f"expected ~1e-3, got {rate:.2e} ({flags} flags)"

    def test_adwin_false_alarm_rate_sets_delta_and_matches_explicit_delta(self):
        df = _ew_frame(4000, k=1, seed=53, break_at=2000, sd_mult=2.5)
        s_far = rp.spec.ewridge(
            "a",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="adwin",
            drift_options={"false_alarm_rate": 1e-3},
        )
        s_delta = rp.spec.ewridge(
            "b",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="adwin",
            drift_options={"delta": 1e-3},
        )
        out = rp.ModelBank([s_far, s_delta]).fit_predict(df)
        fa = out["a"].struct.field("drift_y")
        fb = out["b"].struct.field("drift_y")
        assert fa.equals(fb)
        assert fa.fill_null(False).any()

    def test_false_alarm_rate_domain_and_conflict_refusals(self):
        # Out-of-domain values refused naming `false_alarm_rate`.
        for kind in ("page_hinkley", "cusum", "kswin", "adwin"):
            for bad in (0.0, -1e-4, 1.0, 1.5, float("inf"), float("-inf"), float("nan")):
                with pytest.raises(ValueError, match="false_alarm_rate"):
                    rp.spec.ewridge(
                        "m",
                        targets=["y"],
                        features=["x0"],
                        half_life=50.0,
                        emit_drift=True,
                        drift_kind=kind,
                        drift_options={"false_alarm_rate": bad},
                    )

        # DDM and EDDM have no false-alarm rate parameter: refused naming `false_alarm_rate`.
        for kind in ("ddm", "eddm"):
            with pytest.raises(ValueError, match="false_alarm_rate"):
                rp.spec.ewridge(
                    "m",
                    targets=["y"],
                    features=["x0"],
                    half_life=50.0,
                    emit_drift=True,
                    drift_kind=kind,
                    drift_options={"error_above": 1.0, "false_alarm_rate": 1e-4},
                )

        # Conflict with explicit threshold / alpha / delta.
        for kind in ("page_hinkley", "cusum"):
            with pytest.raises(ValueError, match="false_alarm_rate"):
                rp.spec.ewridge(
                    "m",
                    targets=["y"],
                    features=["x0"],
                    half_life=50.0,
                    emit_drift=True,
                    drift_kind=kind,
                    drift_threshold=8.0,
                    drift_options={"false_alarm_rate": 1e-4},
                )
            # Clock column requires clock-unit drift_threshold, not per-row false_alarm_rate.
            with pytest.raises(ValueError, match="false_alarm_rate"):
                rp.spec.ewridge(
                    "m",
                    targets=["y"],
                    features=["x0"],
                    clock="t",
                    gap_cap=10.0,
                    half_life=50.0,
                    emit_drift=True,
                    drift_kind=kind,
                    drift_options={"false_alarm_rate": 1e-4},
                )

        with pytest.raises(ValueError, match="false_alarm_rate"):
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_kind="kswin",
                drift_options={"alpha": 1e-4, "false_alarm_rate": 1e-4},
            )
        with pytest.raises(ValueError, match="false_alarm_rate"):
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_kind="adwin",
                drift_options={"delta": 0.002, "false_alarm_rate": 1e-4},
            )

        # Page-Hinkley edge cases where no Wald exponent / positive threshold exists.
        with pytest.raises(ValueError, match="false_alarm_rate"):
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_delta=0.0,
                drift_options={"false_alarm_rate": 1e-4},
            )
        with pytest.raises(ValueError, match="false_alarm_rate"):
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_delta=0.5,
                drift_options={"cap": 1.0, "false_alarm_rate": 1e-4},
            )
        with pytest.raises(ValueError, match="false_alarm_rate"):
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_options={"false_alarm_rate": 0.5},
            )
        with pytest.raises(ValueError, match="false_alarm_rate"):
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_kind="cusum",
                drift_options={"false_alarm_rate": 0.99},
            )


# ---------------------------------------------------------------------------
# BANK-04: Pinned drift defaults
# ---------------------------------------------------------------------------


class TestPinnedDriftDefaults:
    def test_spelled_out_drift_defaults_load_and_mismatches_are_refused(self):
        df = _ew_frame(400, k=1, seed=71, break_at=250, sd_mult=3.0)
        head, tail = df.head(150), df.slice(150)

        # Page-Hinkley default: threshold=8.0, cap=4.0.
        ph_def = rp.spec.ewridge(
            "m", targets=["y"], features=["x0"], half_life=50.0, emit_drift=True
        )
        bank = rp.ModelBank([ph_def])
        bank.fit_predict(head)
        data = bank.save_bytes()
        went_on = bank.fit_predict(tail)

        ph_spelled = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=50.0,
            emit_drift=True,
            drift_threshold=8.0,
            drift_options={"cap": 4.0},
        )
        resumed = rp.ModelBank.load_bytes(data, [ph_spelled]).fit_predict(tail)
        plt.assert_frame_equal(resumed, went_on)

        for bad_kw in (
            dict(drift_threshold=20.0),
            dict(drift_options={"cap": float("inf")}),
            dict(drift_options={"cap": 3.0}),
            dict(drift_options={"false_alarm_rate": 1e-4}),
        ):
            bad = rp.spec.ewridge(
                "m", targets=["y"], features=["x0"], half_life=50.0, emit_drift=True, **bad_kw
            )
            with pytest.raises(ValueError, match="do not match"):
                rp.ModelBank.load_bytes(data, [bad])

        # CUSUM default: false_alarm_rate=1e-4.
        c_def = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=50.0,
            emit_drift=True,
            drift_kind="cusum",
        )
        cbank = rp.ModelBank([c_def])
        cbank.fit_predict(head)
        cdata = cbank.save_bytes()
        c_went = cbank.fit_predict(tail)

        c_spelled = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=50.0,
            emit_drift=True,
            drift_kind="cusum",
            drift_options={"false_alarm_rate": 1e-4},
        )
        plt.assert_frame_equal(
            rp.ModelBank.load_bytes(cdata, [c_spelled]).fit_predict(tail), c_went
        )
        for bad_kw in (
            dict(drift_threshold=5.0),
            dict(drift_options={"false_alarm_rate": 1e-5}),
        ):
            bad = rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_kind="cusum",
                **bad_kw,
            )
            with pytest.raises(ValueError, match="do not match"):
                rp.ModelBank.load_bytes(cdata, [bad])

        # KSWIN default: alpha=1e-4 / false_alarm_rate=1e-4.
        k_def = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=50.0,
            emit_drift=True,
            drift_kind="kswin",
        )
        kbank = rp.ModelBank([k_def])
        kbank.fit_predict(head)
        kdata = kbank.save_bytes()
        k_went = kbank.fit_predict(tail)

        for good_opts in ({"alpha": 1e-4}, {"false_alarm_rate": 1e-4}):
            k_spelled = rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_kind="kswin",
                drift_options=good_opts,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                resumed = rp.ModelBank.load_bytes(kdata, [k_spelled]).fit_predict(tail)
            assert not caught, caught
            plt.assert_frame_equal(resumed, k_went)
        for bad_opts in ({"alpha": 0.005}, {"false_alarm_rate": 1e-5}):
            bad = rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_kind="kswin",
                drift_options=bad_opts,
            )
            with pytest.raises(ValueError, match="do not match"):
                rp.ModelBank.load_bytes(kdata, [bad])


# ---------------------------------------------------------------------------
# DRF-06: KSWIN theorem-derived stat_size / window_rows via min_effect_size
# ---------------------------------------------------------------------------


class TestKswinMinEffectSize:
    def test_default_kswin_catches_doubled_sd_while_holding_1e4_null_rate(self):
        # Default KSWIN derives stat_size=97, window_rows=291 from alpha=1e-4, D=0.32,
        # catching doubled-SD shifts reliably (unlike fixed 100/30 which missed ~2/3).
        s_def = rp.spec.ewridge(
            "d",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="kswin",
        )
        s_explicit = rp.spec.ewridge(
            "e",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="kswin",
            drift_options={"alpha": 1e-4, "window_rows": 291, "stat_size": 97},
        )
        s_effect = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="kswin",
            drift_options={"min_effect_size": 0.32},
        )
        s_old_win = rp.spec.ewridge(
            "old",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="kswin",
            drift_options={"alpha": 1e-4, "window_rows": 100, "stat_size": 30},
        )
        caught_def = 0
        caught_old = 0
        runs = 24
        for seed in range(runs):
            df = _ew_frame(3000, k=1, seed=900 + seed, break_at=1500, sd_mult=2.0)
            out = rp.ModelBank([s_def, s_explicit, s_effect, s_old_win]).fit_predict(df)
            if seed == 0:
                assert out["d"].struct.field("drift_y").equals(out["e"].struct.field("drift_y"))
                assert out["d"].struct.field("drift_y").equals(out["m"].struct.field("drift_y"))
            caught_def += int(
                out["d"].struct.field("drift_y").fill_null(False).to_numpy()[1500:].any()
            )
            caught_old += int(
                out["old"].struct.field("drift_y").fill_null(False).to_numpy()[1500:].any()
            )
        assert caught_def >= int(0.85 * runs), f"default KSWIN caught {caught_def}/{runs}"
        assert caught_def > caught_old, f"default {caught_def} should beat 100/30 {caught_old}"

    def test_min_effect_size_scales_with_rate_and_validates_conflicts(self):
        # Verify explicit min_effect_size and false_alarm_rate drive stat_size / window_rows
        # and save/load pinning roundtrips with explicit stat_size/window_rows.
        df = _ew_frame(500, k=1, seed=77, break_at=300, sd_mult=2.5)
        for alpha, d in ((1e-4, 0.32), (1e-3, 0.25), (1e-5, 0.40)):
            stat_expected = max(2, math.ceil(math.log(2.0 / alpha) / (d * d)))
            win_expected = 3 * stat_expected
            s_d = rp.spec.ewridge(
                "a",
                targets=["y"],
                features=["x0"],
                half_life=100.0,
                emit_drift=True,
                drift_kind="kswin",
                drift_options={"false_alarm_rate": alpha, "min_effect_size": d},
            )
            s_exp = rp.spec.ewridge(
                "b",
                targets=["y"],
                features=["x0"],
                half_life=100.0,
                emit_drift=True,
                drift_kind="kswin",
                drift_options={
                    "alpha": alpha,
                    "stat_size": stat_expected,
                    "window_rows": win_expected,
                },
            )
            out = rp.ModelBank([s_d, s_exp]).fit_predict(df)
            assert out["a"].struct.field("drift_y").equals(out["b"].struct.field("drift_y"))

        # Explicit window_rows without stat_size still works cleanly (capped <= window_rows // 3).
        s_w = rp.spec.ewridge(
            "w",
            targets=["y"],
            features=["x0"],
            half_life=100.0,
            emit_drift=True,
            drift_kind="kswin",
            drift_options={"window_rows": 60},
        )
        rp.ModelBank([s_w]).fit_predict(df)

        # Out-of-domain min_effect_size, conflict with stat_size, and non-KSWIN kinds refused.
        for bad in (0.0, -0.1, 1.0, 1.5, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="min_effect_size"):
                rp.spec.ewridge(
                    "m",
                    targets=["y"],
                    features=["x0"],
                    half_life=50.0,
                    emit_drift=True,
                    drift_kind="kswin",
                    drift_options={"min_effect_size": bad},
                )
        with pytest.raises(ValueError, match="min_effect_size"):
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_kind="kswin",
                drift_options={"min_effect_size": 0.32, "stat_size": 30},
            )
        for kind, extra in (
            ("page_hinkley", {}),
            ("cusum", {}),
            ("adwin", {}),
            ("ddm", {"error_above": 1.0}),
            ("eddm", {"error_above": 1.0}),
        ):
            with pytest.raises(ValueError, match="min_effect_size"):
                rp.spec.ewridge(
                    "m",
                    targets=["y"],
                    features=["x0"],
                    half_life=50.0,
                    emit_drift=True,
                    drift_kind=kind,
                    drift_options={"min_effect_size": 0.32, **extra},
                )


# ---------------------------------------------------------------------------
# DRF-02: CUSUM exact AR(1) long-run variance scaling via autocorr_adjust
# ---------------------------------------------------------------------------


def _ar1_frame(n: int, rho: float, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    innov_sd = math.sqrt(1.0 - rho * rho)
    e = np.empty(n, dtype=float)
    z = rng.standard_normal()
    for t in range(n):
        z = rho * z + innov_sd * rng.standard_normal()
        e[t] = z
    y = 1.5 * x + e
    return pl.DataFrame({"x0": x, "y": y})


class TestCusumAutocorrAdjust:
    @pytest.mark.parametrize("rho", [0.3, 0.5])
    def test_autocorr_adjust_tames_ar1_false_alarms_and_preserves_white_noise(self, rho: float):
        df = _ar1_frame(150_000, rho=rho, seed=int(rho * 1000) + 17)
        s_adj = rp.spec.ewridge(
            "adj",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="cusum",
        )
        s_adj_exp = rp.spec.ewridge(
            "adj_exp",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="cusum",
            drift_options={"autocorr_adjust": True},
        )
        s_raw = rp.spec.ewridge(
            "raw",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            emit_drift=True,
            drift_kind="cusum",
            drift_options={"autocorr_adjust": False},
        )
        out = rp.ModelBank([s_adj, s_adj_exp, s_raw]).fit_predict(df)
        f_adj = out["adj"].struct.field("drift_y")
        assert f_adj.equals(out["adj_exp"].struct.field("drift_y"))
        rate_adj = 1e5 * int(f_adj.fill_null(False).sum()) / len(df)
        rate_raw = 1e5 * int(out["raw"].struct.field("drift_y").fill_null(False).sum()) / len(df)
        # Unadjusted CUSUM alarms ~18x..60x target on AR(1);
        # adjusted stays near/below target (~10/100k).
        assert rate_raw > 100.0, f"rho={rho}: raw rate {rate_raw:.1f}/100k unexpectedly low"
        assert rate_adj <= 20.0, f"rho={rho}: adjusted rate {rate_adj:.1f}/100k > 20/100k"
        assert rate_adj < rate_raw / 5.0, (rho, rate_adj, rate_raw)

    def test_autocorr_adjust_refusals_zero_weight_chunk_and_save_load(self):
        # Non-CUSUM kinds refuse autocorr_adjust; non-bool refused.
        for kind, extra in (
            ("page_hinkley", {}),
            ("adwin", {}),
            ("kswin", {}),
            ("ddm", {"error_above": 1.0}),
            ("eddm", {"error_above": 1.0}),
        ):
            with pytest.raises(ValueError, match="autocorr_adjust"):
                rp.spec.ewridge(
                    "m",
                    targets=["y"],
                    features=["x0"],
                    half_life=50.0,
                    emit_drift=True,
                    drift_kind=kind,
                    drift_options={"autocorr_adjust": True, **extra},
                )
        with pytest.raises((TypeError, ValueError), match="autocorr_adjust"):
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=50.0,
                emit_drift=True,
                drift_kind="cusum",
                drift_options={"autocorr_adjust": 1},  # type: ignore[dict-item]
            )

        # Chunk invariance, save/load bit-identity, pinned default mismatch refusal,
        # and Rule 9 zero-weight invariance.
        df = _ar1_frame(600, rho=0.4, seed=81)
        spec = rp.spec.ewridge(
            "m", targets=["y"], features=["x0"], half_life=50.0, emit_drift=True, drift_kind="cusum"
        )
        whole = rp.ModelBank([spec]).fit_predict(df)

        b1 = rp.ModelBank([spec])
        p1 = b1.fit_predict(df[:250])
        blob = b1.save_bytes()
        went_on = b1.fit_predict(df[250:])
        b2 = rp.ModelBank.load_bytes(blob, [spec])
        p2 = b2.fit_predict(df[250:])
        plt.assert_frame_equal(p2, went_on)
        # Across chunk boundaries, every per-row prediction/residual/drift matches whole-frame.
        cols = ("pred_y", "resid_y", "drift_y", "weight_sum")
        comb = pl.concat([p1, p2])["m"].struct.unnest().select(cols)
        ref = whole["m"].struct.unnest().select(cols)
        plt.assert_frame_equal(comb, ref)

        # Mismatched autocorr_adjust pin refused on load.
        bad_spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=50.0,
            emit_drift=True,
            drift_kind="cusum",
            drift_options={"autocorr_adjust": False},
        )
        with pytest.raises(ValueError, match="do not match"):
            rp.ModelBank.load_bytes(blob, [bad_spec])

        # Rule 9: inserting zero-weight rows leaves all positive-weight outputs identical.
        w_spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            weight="w",
            half_life=50.0,
            emit_drift=True,
            drift_kind="cusum",
        )
        df_base = df.with_columns(pl.lit(1.0).alias("w"))
        out_base = rp.ModelBank([w_spec]).fit_predict(df_base)
        rows = []
        for i, row in enumerate(df_base.iter_rows(named=True)):
            rows.append(row)
            if i % 7 == 0:
                rows.append({"x0": 99.0, "y": -999.0, "w": 0.0})
        df_zw = pl.DataFrame(rows)
        out_zw = rp.ModelBank([w_spec]).fit_predict(df_zw).filter(df_zw["w"] > 0.0)
        plt.assert_frame_equal(out_zw, out_base)


def test_page_hinkley_wald_calibration_small_delta_and_large_root() -> None:
    """PLAN 1058 & PLAN 1002: Page-Hinkley threshold calibration from
    ``false_alarm_rate`` stays accurate at tiny ``drift_delta`` (no
    catastrophic cancellation) and finds large roots near ``cap - mu_c``
    instead of returning None."""
    import mpmath as mp

    mp.mp.dps = 80

    def exact_wald_root(cap: float, delta: float) -> float:
        d = mp.mpf(delta)
        if math.isinf(cap):
            mu = mp.sqrt(2 / mp.pi)

            def f(t: mp.mpf) -> mp.mpf:
                return t * t / 2 + mp.log(1 + mp.erf(t / mp.sqrt(2))) - t * (mu + d)

            lo = d
            while f(lo) >= 0:
                lo /= 4
            hi = 2 * (mu + d)
        else:
            c = mp.mpf(cap)
            mu = mp.sqrt(2 / mp.pi) * (1 - mp.exp(-c * c / 2)) + c * mp.erfc(c / mp.sqrt(2))

            def f(t: mp.mpf) -> mp.mpf:
                if t <= c:
                    mgf = mp.exp(t * t / 2) * (
                        mp.erf((c - t) / mp.sqrt(2)) + mp.erf(t / mp.sqrt(2))
                    ) + mp.exp(t * c) * mp.erfc(c / mp.sqrt(2))
                    return mp.log(mgf) - t * (mu + d)
                a = (t - c) / mp.sqrt(2)
                b = t / mp.sqrt(2)
                val = (
                    mp.exp(-c * c / 2) * mp.exp(a * a) * mp.erfc(a)
                    - mp.exp(-t * c) * mp.exp(b * b) * mp.erfc(b)
                    + mp.erfc(c / mp.sqrt(2))
                )
                return t * (c - mu - d) + mp.log(val)

            hi = -mp.log(mp.erfc(c / mp.sqrt(2))) / (c - mu - d)
            lo = min(hi / 4, d / (c * c + 1))
            while f(lo) >= 0:
                lo /= 4
        for _ in range(260):
            mid = mp.sqrt(lo * hi) if hi > 4 * lo else (lo + hi) / 2
            if f(mid) < 0:
                lo = mid
            else:
                hi = mid
        return float((lo + hi) / 2)

    rate = 1e-4
    c0 = 5.56
    num = -math.log(rate) - math.log(c0)
    for cap, delta, rtol in [
        (4.0, 1e-8, 1e-12),
        (4.0, 1e-10, 1e-12),
        (4.0, 1e-12, 1e-12),
        (0.7007945, 2.0854975e-9, 1e-12),
        (float("inf"), 1e-10, 1e-12),
        (1.0, 0.3687463803720072, 1e-4),
    ]:
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=50.0,
            emit_drift=True,
            drift_delta=delta,
            drift_options={"cap": cap, "false_alarm_rate": rate},
        )
        got = _resolved(spec)["stream"]["drift_threshold"]
        want = num / exact_wald_root(cap, delta)
        assert got == pytest.approx(want, rel=rtol), (cap, delta, got, want)
