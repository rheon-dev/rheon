"""Exact chi-square probability integral transform for ``cusum_sq`` (review 2026-12-11, BRK-01).

``Z2 / S1`` is a weighted mean of squared standard normals (mean 1, variance
``r * f * (beta* - 1) * S2 / S1^2``), whose Satterthwaite chi-square degrees
of freedom are ``K' = 2 * S1^2 / (r * f * (beta* - 1) * S2)``. Reading
``cusum_sq = Phi^-1(G_{K'}(K' * Z2 / S1))`` (and through Student's t at ``nu``
under a declared horizon) keeps both tails calibrated from the first row and
restores power against variance drops at short memories.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from rheon import polars as rp

TIER = "mixed"


def _shrunk_excess(m4: float, m2: float, k: float) -> float:
    b2 = m4 / (m2 * m2)
    if not (m2 > 0.0 and np.isfinite(b2)):
        return 2.0
    b2 = max(b2, 1.0)
    k = max(k, 1.0)
    beta = b2 * (k + 2.0) / k if np.isfinite(k) else b2
    d = beta - 3.0
    if d == 0.0:
        return 2.0
    var = 24.0 * (k - 1.0) / ((k + 4.0) * (k + 6.0)) if np.isfinite(k) else 0.0
    delta = min(1.0, var / (d * d))
    return 2.0 + (1.0 - delta) * d


def _chi2_pit_scipy(k_eff: float, ratio: float) -> float:
    """Oracle ``Phi^-1(G_{K'}(K' * ratio))`` via scipy's lower/upper tails."""
    x = k_eff * ratio
    p_lo = float(stats.chi2.cdf(x, df=k_eff))
    if p_lo <= 0.5:
        return float(stats.norm.ppf(p_lo))
    p_hi = float(stats.chi2.sf(x, df=k_eff))
    return float(stats.norm.isf(p_hi))


def _run_batch_streams(
    v: np.ndarray,
    h: float,
    *,
    horizon_rows: int | None = None,
    clock: np.ndarray | None = None,
    embargo: float | None = None,
    batch: int = 250,
) -> np.ndarray:
    """Run ``s`` streams of length ``n`` through an expanding ewridge with
    ``breaks_half_life=h`` and return the ``(s, n)`` ``cusum_sq`` array."""
    s, n = v.shape
    chunks: list[np.ndarray] = []
    for lo in range(0, s, batch):
        names = [f"y{i}" for i in range(lo, min(s, lo + batch))]
        cols: dict[str, np.ndarray] = {nm: v[lo + i] for i, nm in enumerate(names)}
        cols["x"] = np.random.default_rng(10_000 + lo).standard_normal(n)
        kw: dict = {}
        if clock is not None:
            cols["t"] = clock
            kw.update(clock="t", embargo=embargo, gap_cap=1e9, max_state_bytes=2**26)
        elif horizon_rows is not None:
            kw.update(horizon_rows=horizon_rows)
        spec = rp.spec.ewridge(
            "m",
            targets=names,
            features=["x"],
            half_life=float("inf"),
            breaks_half_life=h,
            min_weight=10.0,
            emit_breaks=True,
            **kw,
        )
        res = rp.ModelBank([spec]).fit_predict(pl.DataFrame(cols)).unnest("m")
        chunks.append(
            np.stack([res[f"cusum_sq_{nm}"].cast(pl.Float64).to_numpy() for nm in names]).astype(
                float
            )
        )
    return np.concatenate(chunks)


def test_cusum_sq_matches_scipy_chi2_pit_across_small_medium_large_k():
    """Oracle: ``cusum_sq`` matches ``scipy.stats.chi2.cdf`` + ``norm.ppf``
    (and ``sf`` / ``isf`` in the upper tail) from ``K' = 1`` through
    ``K' ~ 1e5`` on both tails, and converges to the linear normal form at
    very large ``K'``."""
    rng = np.random.default_rng(121101)
    n = 110_000
    x = rng.standard_normal(n)
    # Plant a sharp drop early (lower tail) and a spike later (upper tail) so
    # both tails are exercised at small, medium and large K'.
    e = rng.standard_normal(n)
    e[15:20] *= 0.08
    e[20:24] *= 3.5
    e[500:520] *= 0.25
    e[520:540] *= 3.0
    y = 0.2 + 1.1 * x + e
    df = pl.DataFrame({"x": x, "y": y})
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        half_life=float("inf"),
        breaks_half_life=float("inf"),
        min_weight=10.0,
        emit_breaks=True,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    z = out["studentized_y"].cast(pl.Float64).to_numpy()
    got = out["cusum_sq_y"].cast(pl.Float64).to_numpy()

    first = int(np.argmax(np.isfinite(z)))
    # Check exact rows hitting K' around 1, 2, 5, 20, 200, 1000, 1e5, plus the
    # planted tail rows.
    offsets = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 50, 200, 500, 510, 530, 1_000, 100_000]
    seen_lo = 0
    seen_hi = 0
    for k in offsets:
        t = first + k
        zs = z[first:t]
        assert np.isfinite(zs).all()
        s1 = float(k)
        s2 = float(k)
        z2 = float(np.sum(zs * zs))
        m4 = float(np.mean(zs**4))
        m2 = float(np.mean(zs**2))
        excess = _shrunk_excess(m4, m2, s1 * s1 / s2)
        k_eff = 2.0 * s1 * s1 / (excess * s2)
        ratio = z2 / s1
        want = _chi2_pit_scipy(k_eff, ratio)
        np.testing.assert_allclose(
            got[t], want, rtol=1e-10, atol=1e-11, err_msg=f"k={k} K'={k_eff}"
        )
        if want < -1.0:
            seen_lo += 1
        if want > 1.0:
            seen_hi += 1
        if k == 100_000:
            # At K' ~ 1e5 the transform agrees closely with the standard normal form.
            assert k_eff > 8e4
            linear = (z2 - s1) / np.sqrt(excess * s2)
            assert abs(got[t] - linear) < 0.02, (got[t], linear, k_eff)
    assert seen_lo >= 2 and seen_hi >= 2, (seen_lo, seen_hi)


def test_variance_fall_is_detected_at_short_memory():
    """A 4x drop in noise spread (``sd * 0.25``) at ``breaks_half_life = 5``
    and ``2`` crosses ``cusum_sq < -3`` reliably (unreachable under the old
    linear standardization at ``hl = 2`` and nearly undetectable at ``hl = 5``)."""
    rng = np.random.default_rng(121102)
    s, n, at = 300, 220, 120
    for hl, min_power in [(5.0, 0.70), (2.0, 0.12)]:
        v = rng.standard_normal((s, n))
        v[:, at:] *= 0.25
        sq = _run_batch_streams(v, hl)
        # Detection within 30 rows of the fall (while the scale adapts).
        window = sq[:, at + 1 : at + 35]
        detected = np.any(np.isfinite(window) & (window < -3.0), axis=1)
        rate = float(np.mean(detected))
        assert rate >= min_power, f"hl={hl}: only {rate:.3f} streams crossed cusum_sq < -3"


def test_young_three_sigma_tails_are_not_grossly_asymmetric():
    """Essential guard: on young clean Gaussian streams at ``breaks_half_life = 5``
    and ``20``, the upper ``> +3`` rate stays near 0.135% (never the old 7-14%
    explosion) and the lower ``< -3`` tail is active."""
    rng = np.random.default_rng(121103)
    s, n = 600, 120
    v = rng.standard_normal((s, n))
    for hl in (5.0, 20.0):
        sq = _run_batch_streams(v, hl)
        first = int(np.argmax(np.isfinite(sq[0])))
        # Rows 1..20 after first cusum_sq (the young regime where old linear
        # flagged > +3 on 7-14% of streams).
        young = sq[:, first : first + 20]
        ok = np.isfinite(young)
        assert ok.all()
        hi3 = float(np.mean(young > 3.0))
        lo3 = float(np.mean(young < -3.0))
        two = float(np.mean(np.abs(young) > 1.96))
        assert hi3 < 0.006, f"hl={hl} young > +3 rate {hi3:.4f}"
        assert lo3 < 0.006, f"hl={hl} young < -3 rate {lo3:.4f}"
        assert 0.03 <= two <= 0.075, f"hl={hl} young |.| > 1.96 rate {two:.4f}"
        # Across 12,000 row-reads at 0.135%, expected count is ~16; both tails
        # are reachable (old linear had 0 lower-tail crossings).
        assert np.sum(young < -3.0) >= 3, f"hl={hl} lower tail unreachable"


@pytest.mark.extended(
    reason="null Monte Carlo across 4 half-lives and 4 row bands (2,000 streams each)"
)
@pytest.mark.parametrize("hl", [2.0, 5.0, 20.0, 50.0])
def test_null_monte_carlo_both_tails_and_five_percent_across_bands(hl):
    """Null MC across ``breaks_half_life = 2, 5, 20, 50`` and row bands
    ``1-5, 5-20, 20-150, 300+``: ``> 3`` and ``< -3`` stay near 0.135% and
    ``|cusum_sq| > 1.96`` near 5% (allowing the documented conservative
    Satterthwaite residual at ``hl <= 5``)."""
    rng = np.random.default_rng(121110 + int(hl))
    s, n = 2_000, 460
    v = rng.standard_normal((s, n))
    sq = _run_batch_streams(v, hl)
    first = int(np.argmax(np.isfinite(sq[0])))
    bands = [
        ("1-5", slice(first, first + 5)),
        ("5-20", slice(first + 5, first + 20)),
        ("20-150", slice(first + 20, first + 150)),
        ("300+", slice(first + 300, n)),
    ]
    for label, sl in bands:
        vals = sq[:, sl]
        assert np.isfinite(vals).all(), (hl, label)
        hi3 = float(np.mean(vals > 3.0))
        lo3 = float(np.mean(vals < -3.0))
        two = float(np.mean(np.abs(vals) > 1.96))
        # At hl <= 5 the Satterthwaite scale under exponential weights is
        # slightly conservative (E[z^2] ~ 0.959 at hl=2, 0.991 at hl=5), which
        # shifts cusum_sq slightly left on steady rows.
        hi_cap = 0.0045
        lo_cap = 0.0065 if hl <= 2.0 else 0.0045
        two_lo = 0.032 if hl <= 2.0 else 0.038
        two_hi = 0.068
        assert hi3 <= hi_cap, (
            f"hl={hl} band={label}: >+3={hi3:.5f} <-3={lo3:.5f} |.|>1.96={two:.4f}"
        )
        assert lo3 <= lo_cap, (
            f"hl={hl} band={label}: >+3={hi3:.5f} <-3={lo3:.5f} |.|>1.96={two:.4f}"
        )
        assert two_lo <= two <= two_hi, (
            f"hl={hl} band={label}: |.|>1.96={two:.4f} >+3={hi3:.5f} <-3={lo3:.5f}"
        )


@pytest.mark.extended(reason="horizon null MC for cusum_sq under horizon_rows and horizon_span")
@pytest.mark.parametrize("mode", ["rows", "clock"])
def test_cusum_sq_under_horizon_maintains_size_and_tail_balance(mode):
    """Under ``horizon_rows`` and clocked ``embargo`` (``horizon_span``),
    ``cusum_sq`` reads through ``K' = 2 S1^2 / (r * f * (beta* - 1) * S2)``
    and Student's t at ``nu`` and maintains near-nominal 5% size and balanced
    3-sigma tails."""
    rng = np.random.default_rng(121130 if mode == "rows" else 121131)
    s, n, h = 1_000, 620, 20.0
    e = rng.standard_normal((s, n + 2))
    v = (e[:, :-2] + e[:, 1:-1]) / np.sqrt(2.0)  # MA(1) overlap of 2
    if mode == "rows":
        sq = _run_batch_streams(v, h, horizon_rows=2)
    else:
        t = np.cumsum(rng.exponential(1.0, n))
        sq = _run_batch_streams(v, h, clock=t, embargo=1.5)
    steady = sq[:, 450:]
    ok = np.isfinite(steady)
    assert ok.mean() > 0.999
    vals = steady[ok]
    two = float(np.mean(np.abs(vals) > 1.96))
    hi3 = float(np.mean(vals > 3.0))
    lo3 = float(np.mean(vals < -3.0))
    assert 0.035 <= two <= 0.075, (mode, two, hi3, lo3)
    assert hi3 <= 0.005 and lo3 <= 0.005, (mode, two, hi3, lo3)
    assert lo3 >= 0.0003, f"mode={mode}: lower tail collapsed (lo3={lo3:.5f}, hi3={hi3:.5f})"


def test_cusum_sq_edge_cases_and_invariants():
    """Zero residuals, constant stream, weight-0 rows, chunk invariance, and
    save/load continuation."""
    # 1. Constant stream: zero spread -> studentized and cusum_sq stay null, never NaN/inf.
    n = 80
    x = np.linspace(-1.0, 1.0, n)
    const_df = pl.DataFrame({"x": x, "y": np.full(n, 3.0)})
    spec = rp.spec.ewridge(
        "m", targets=["y"], features=["x"], half_life=20.0, min_weight=5.0, emit_breaks=True
    )
    out = rp.ModelBank([spec]).fit_predict(const_df).unnest("m")
    assert out["cusum_sq_y"].null_count() == n
    assert out["cusum_sq_y"].is_nan().sum() == 0

    # 2. Exact zero residuals after nonzero residuals: finite, never inf/NaN.
    rng = np.random.default_rng(121140)
    x = rng.standard_normal(120)
    y = 1.0 + 2.0 * x + rng.standard_normal(120)
    # After row 40, fit predicts almost exactly (tiny residuals) and exact 0 at row 50.
    y[50:60] = 1.0 + 2.0 * x[50:60]
    df = pl.DataFrame({"x": x, "y": y})
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    sq = out["cusum_sq_y"].drop_nulls()
    assert sq.len() > 20
    assert sq.is_finite().all()

    # 3. Weight-0 rows, chunk invariance, and save/load continuation.
    w = rng.uniform(0.5, 1.5, 200)
    w[[0, 1, 25, 99, 150]] = 0.0
    x2 = rng.standard_normal((200, 2))
    y2 = 0.5 + x2 @ np.array([1.0, -0.5]) + rng.standard_normal(200)
    wdf = pl.DataFrame({"x0": x2[:, 0], "x1": x2[:, 1], "y": y2, "w": w})
    wspec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=15.0,
        weight="w",
        min_weight=5.0,
        emit_breaks=True,
    )
    whole = rp.ModelBank([wspec]).fit_predict(wdf).unnest("m")["cusum_sq_y"]
    assert whole.drop_nulls().is_finite().all()
    assert whole.drop_nulls().len() > 100

    # Weight-0 rows leave no trace on positive-weight rows (hard rule 9).
    pos = wdf.with_row_index("i").filter(pl.col("w") > 0)
    without_zero = rp.ModelBank([wspec]).fit_predict(pos.drop("i")).unnest("m")["cusum_sq_y"]
    np.testing.assert_allclose(
        whole.to_numpy()[pos["i"].to_numpy()].astype(float),
        without_zero.to_numpy().astype(float),
        rtol=1e-12,
        atol=0.0,
        equal_nan=True,
    )

    # Chunk invariance (1, 7, 37-row chunks).
    for chunk in (1, 7, 37):
        bank = rp.ModelBank([wspec])
        parts = [bank.fit_predict(wdf.slice(i, chunk)) for i in range(0, wdf.height, chunk)]
        got = pl.concat(parts).unnest("m")["cusum_sq_y"]
        assert got.equals(whole, null_equal=True), f"chunk={chunk}"

    # Save/load continuation.
    bank = rp.ModelBank([wspec])
    first_part = bank.fit_predict(wdf.slice(0, 110))
    resumed = rp.ModelBank.load_bytes(bank.save_bytes())
    rest_part = resumed.fit_predict(wdf.slice(110))
    joined = pl.concat([first_part, rest_part]).unnest("m")["cusum_sq_y"]
    assert joined.equals(whole, null_equal=True)
