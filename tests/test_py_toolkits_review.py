"""Tests for review 2026-12-11 Python toolkits batch (`C-B6` + `C-B7`):

- `PY-02` + `RUN-07`: Kiefer-Vogelsang (2005) fixed-b reference for
  `rp.eval.diebold_mariano` and `rp.eval.clark_west` when `lags > 0`, refusal
  of `harvey_correction=True` beside fixed-b, and the `n > 4 (lags + 1)` gate.
- `PY-01`: `rp.eval.giacomini_white(horizon=h)` default `lags=None` resolving
  to `0` at `horizon=1` and `2 * horizon` above, plus warning when explicit
  `lags < horizon - 1`.
- `PY-08`: `hln_ew_factor_expr` docstring states Kish `n` of squared weights
  (`W2² / W4`).
- `PY-07`: `rheon.gram.solve(ridge=0)` returns identified coefficients matching
  `numpy`/`scipy` `lstsq` (row-order invariant) and `NaN` for unidentified
  coefficients and intercept.
- `PY-06`: `rheon.corr.nearest` returns symmetric PSD `Z = D^{-1/2} X_k D^{-1/2}`
  with exact unit diagonal, matching `statsmodels` `corr_nearest` in distance.
- `PY-10`: `rp.sim.regimes` documents `truth_blocks["corr"]` as the innovation
  correlation matrix.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.linalg as sp_linalg
import scipy.special as sp_special
import scipy.stats as sp_stats
from statsmodels.stats.correlation_tools import corr_nearest as sm_corr_nearest
from statsmodels.stats.sandwich_covariance import S_hac_simple, weights_bartlett

from rheon import corr, gram
from rheon import polars as rp
from rheon.polars import _eval_compare

TIER = "mixed"

REPO = Path(__file__).resolve().parents[1]


def _two_spec_df(ra: np.ndarray, rb: np.ndarray, g: np.ndarray | None = None) -> pl.DataFrame:
    df = pl.DataFrame(
        {
            "a": pl.DataFrame({"resid_y": ra}).to_struct("a"),
            "b": pl.DataFrame({"resid_y": rb}).to_struct("b"),
        }
    )
    return df if g is None else df.with_columns(pl.Series("g", g))


def _ma_overlap_frame(rng: np.random.Generator, streams: int, n: int, h: int) -> pl.DataFrame:
    """Build ``streams`` independent exact-null MA(``h - 1``) loss-differential
    series encoded via ``resid_b = d``, ``resid_a = 0`` under identity loss."""
    e = rng.standard_normal((streams, n + h - 1))
    if h == 1:
        d = e
    else:
        cs = np.concatenate([np.zeros((streams, 1)), np.cumsum(e, axis=1)], axis=1)
        d = (cs[:, h:] - cs[:, :-h]) / math.sqrt(h)
    return pl.DataFrame(
        {
            "g": np.repeat(np.arange(streams, dtype=np.int32), n),
            "a": pl.DataFrame({"resid_y": np.zeros(streams * n)}).to_struct("a"),
            "b": pl.DataFrame({"resid_y": d.ravel()}).to_struct("b"),
        }
    )


def _advised_lags(n: int, h: int) -> int:
    if h == 1:
        return 0
    return min(max(2 * h, math.ceil(1.3 * math.sqrt(n))), (n - 1) // 4 - 1)


# ---------------------------------------------------------------------------
# PY-02 + RUN-07: fixed-b reference for diebold_mariano and clark_west
# ---------------------------------------------------------------------------


def test_diebold_mariano_fixed_b_default_at_positive_lags_and_normal_at_zero():
    """At ``lags=0`` default ``reference`` matches ``"normal"`` to the bit; at
    ``lags > 0`` default resolves to ``"fixed-b"``, keeping ``dm`` unchanged
    (matching statsmodels ``S_hac_simple``) and widening ``p_value`` relative
    to ``"normal"`` on both DataFrame and LazyFrame."""
    rng = np.random.default_rng(202601)
    n = 300
    ra = rng.standard_normal(n)
    rb = rng.standard_normal(n) * 1.12
    df = _two_spec_df(ra, rb)
    d = rb * rb - ra * ra

    # lags=0: default is bit-identical to reference="normal" and scipy norm
    dm0_def = rp.eval.diebold_mariano(df, a="a", b="b", lags=0)
    dm0_nrm = rp.eval.diebold_mariano(df, a="a", b="b", lags=0, reference="normal")
    assert dm0_def.equals(dm0_nrm)
    s0 = float(
        np.asarray(S_hac_simple(d - d.mean(), nlags=0, weights_func=weights_bartlett)).ravel()[0]
    )
    want_dm0 = float(d.mean() * n / math.sqrt(s0))
    assert np.isclose(dm0_def["dm"][0], want_dm0, rtol=1e-12)
    assert np.isclose(dm0_def["p_value"][0], 2.0 * sp_stats.norm.sf(abs(want_dm0)), rtol=1e-12)

    # lags > 0: default resolves to fixed-b; stat matches statsmodels, p > normal p
    lags = 20
    dm_def = rp.eval.diebold_mariano(df, a="a", b="b", lags=lags)
    dm_fb = rp.eval.diebold_mariano(df, a="a", b="b", lags=lags, reference="fixed-b")
    dm_nrm = rp.eval.diebold_mariano(df, a="a", b="b", lags=lags, reference="normal")
    dm_lazy = rp.eval.diebold_mariano(df.lazy(), a="a", b="b", lags=lags)
    assert dm_def.equals(dm_fb)
    assert np.isclose(dm_def["dm"][0], dm_nrm["dm"][0], rtol=1e-15, atol=0.0)
    assert np.isclose(dm_lazy["dm"][0], dm_def["dm"][0], rtol=1e-11)
    assert np.isclose(dm_lazy["p_value"][0], dm_def["p_value"][0], rtol=1e-11)
    s_hac = float(
        np.asarray(S_hac_simple(d - d.mean(), nlags=lags, weights_func=weights_bartlett)).ravel()[0]
    )
    want_dm = float(d.mean() * n / math.sqrt(s_hac))
    assert np.isclose(dm_def["dm"][0], want_dm, rtol=1e-12)
    # Fixed-b has strictly heavier tails than N(0, 1) at b = 21/300 = 0.07
    assert dm_def["p_value"][0] > dm_nrm["p_value"][0] * 1.05

    # One-sided symmetry under fixed-b
    dm_gt = rp.eval.diebold_mariano(df, a="a", b="b", lags=lags, alternative="greater")
    dm_lt = rp.eval.diebold_mariano(df, a="a", b="b", lags=lags, alternative="less")
    assert np.isclose(dm_gt["p_value"][0] + dm_lt["p_value"][0], 1.0, atol=1e-12)
    assert np.isclose(
        2.0 * min(dm_gt["p_value"][0], dm_lt["p_value"][0]), dm_def["p_value"][0], rtol=1e-12
    )


def test_clark_west_fixed_b_default_at_positive_lags_and_normal_at_zero():
    """``clark_west`` uses ``"normal"`` at ``lags=0`` (bit-identical) and
    ``"fixed-b"`` by default at ``lags > 0``, with one-sided symmetry on both
    signs of ``cw``."""
    rng = np.random.default_rng(202602)
    n = 300
    groups = 8
    ra = rng.standard_normal(groups * n)
    rb = ra + rng.normal(0.0, 0.35, size=groups * n)
    g = np.repeat(np.arange(groups, dtype=np.int32), n)
    df = _two_spec_df(ra, rb, g=g)

    # lags=0: bit-identical to reference="normal"
    cw0_def = rp.eval.clark_west(df, big="a", small="b", lags=0, group="g")
    cw0_nrm = rp.eval.clark_west(df, big="a", small="b", lags=0, group="g", reference="normal")
    assert cw0_def.equals(cw0_nrm)

    # lags > 0: default matches explicit fixed-b, stat matches statsmodels S_hac_simple
    lags = 20
    cw_def = rp.eval.clark_west(df, big="a", small="b", lags=lags, group="g")
    cw_fb = rp.eval.clark_west(df, big="a", small="b", lags=lags, group="g", reference="fixed-b")
    cw_nrm = rp.eval.clark_west(df, big="a", small="b", lags=lags, group="g", reference="normal")
    assert cw_def.equals(cw_fb)
    assert cw_def["cw"].equals(cw_nrm["cw"])

    stats = cw_def["cw"].to_numpy()
    p_fb = cw_def["p_value"].to_numpy()
    p_nrm = cw_nrm["p_value"].to_numpy()
    # Both positive and negative stats check one-sided symmetry:
    # For cw > 0 fixed-b tail is heavier (p_fb > p_nrm); for cw < 0 it is 1 - tail < p_nrm.
    pos = stats > 0.2
    assert pos.any(), stats
    assert np.all(p_fb[pos] > p_nrm[pos])

    # Explicit negative-stat symmetry check: swap sign via direct construction
    ra_neg = rng.standard_normal(n)
    rb_neg = ra_neg * 0.5 + 0.1
    df_neg = _two_spec_df(ra_neg, rb_neg)
    cw_neg = rp.eval.clark_west(df_neg, big="a", small="b", lags=lags)
    cw_neg_nrm = rp.eval.clark_west(df_neg, big="a", small="b", lags=lags, reference="normal")
    assert cw_neg["cw"][0] < 0.0
    assert 0.5 < cw_neg["p_value"][0] < cw_neg_nrm["p_value"][0]


def test_diebold_mariano_and_clark_west_refuse_harvey_beside_fixed_b_and_bad_reference():
    """``harvey_correction=True`` is refused beside ``reference="fixed-b"``
    (both explicit and resolved default at ``lags > 0``), naming both
    ``harvey_correction`` and ``reference``; invalid ``reference`` is refused
    naming ``reference``."""
    rng = np.random.default_rng(202603)
    df = _two_spec_df(rng.standard_normal(200), rng.standard_normal(200))

    # Explicit fixed-b + harvey_correction -> refused naming both
    with pytest.raises(ValueError, match=r"(?s)(?=.*harvey_correction)(?=.*reference)"):
        rp.eval.diebold_mariano(
            df, a="a", b="b", lags=0, harvey_correction=True, reference="fixed-b"
        )
    with pytest.raises(ValueError, match=r"(?s)(?=.*harvey_correction)(?=.*reference)"):
        rp.eval.diebold_mariano(
            df, a="a", b="b", lags=5, harvey_correction=True, reference="fixed-b"
        )
    # Default reference at lags > 0 resolves to fixed-b -> also refused beside harvey_correction
    with pytest.raises(ValueError, match=r"(?s)(?=.*harvey_correction)(?=.*reference)"):
        rp.eval.diebold_mariano(df, a="a", b="b", lags=5, harvey_correction=True)

    # Allowed pairings: lags=0 default (normal) + harvey, or lags > 0 with explicit "t"/"normal"
    assert rp.eval.diebold_mariano(df, a="a", b="b", lags=0, harvey_correction=True).height == 1
    assert (
        rp.eval.diebold_mariano(
            df, a="a", b="b", lags=5, harvey_correction=True, reference="t"
        ).height
        == 1
    )
    assert (
        rp.eval.diebold_mariano(
            df, a="a", b="b", lags=5, harvey_correction=True, reference="normal"
        ).height
        == 1
    )

    # Unknown reference refused naming reference on both DM and CW
    for bad in ("bogus", "chi2", 1):
        with pytest.raises((ValueError, TypeError), match="reference"):
            rp.eval.diebold_mariano(df, a="a", b="b", reference=bad)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError), match="reference"):
            rp.eval.clark_west(df, big="a", small="b", reference=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reference"):
        rp.eval.clark_west(df, big="a", small="b", reference="t")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reference"):
        rp.eval.clark_west(df, big="a", small="b", half_life=30.0, reference="fixed-b")
    with pytest.raises(ValueError, match="reference"):
        rp.eval.diebold_mariano(df, a="a", b="b", half_life=30.0, reference="fixed-b")


def test_fixed_b_table_matches_kiefer_vogelsang_2005_and_mc_limit_functional():
    """Verify the fixed-b Bartlett p-value lookup against:
    (1) Kiefer & Vogelsang (2005, Econometric Theory 21:1130-1164) Table 1
        cubic response-surface critical values across all four published
        quantiles (90%, 95%, 97.5%, 99%),
    (2) Kiefer & Vogelsang (2002b) / Abadir & Paruolo (2002) exact ``b = 1``
        97.5% critical value (4.771), and
    (3) an independent in-test Monte Carlo simulation of the Brownian bridge
        limit functional ``T(b) = Z / sqrt(Q(b))``."""
    fn = _eval_compare.fixed_b_two_sided_pvalue

    # (1) Kiefer & Vogelsang (2005) Table 1 Bartlett polynomials:
    # (one-sided quantile, a0, a1, a2, a3)
    kv_2005_table1 = [
        (0.900, 1.2816, 1.3040, 0.5135, -0.3386),
        (0.950, 1.6449, 2.1859, 0.3142, -0.3427),
        (0.975, 1.9600, 2.9694, 0.4160, -0.5324),
        (0.990, 2.3263, 4.1618, 0.5368, -0.9060),
    ]
    for q, a0, a1, a2, a3 in kv_2005_table1:
        tail = 2.0 * (1.0 - q)
        for b in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00):
            cv_poly = a0 + a1 * b + a2 * b**2 + a3 * b**3
            # KV's cubic polynomial fit over [0.02, 1] has up to ~0.045 residual
            # in cv, which is <= 0.005 in tail probability.
            p_at_poly = fn(cv_poly, b)
            assert abs(p_at_poly - tail) < 0.006, (q, b, cv_poly, p_at_poly, tail)

    # (2) Exact b = 1.0 printed value 4.771 (two-sided 5%):
    assert abs(fn(4.771, 1.0) - 0.05) < 5e-4

    # (3) Independent in-test MC of the Brownian bridge limit functional Q(b):
    # Q(b) = (2/b) * (int_0^1 B(r)^2 dr - int_0^{1-b} B(r) B(r+b) dr),
    # with Rao-Blackwellized survival P(|T(b)| >= x) = E[erfc(x sqrt(Q(b)) / sqrt(2))].
    rng = np.random.default_rng(20261213)
    grid_m = 500
    n_sim = 8_000
    dt = 1.0 / grid_m
    t = np.linspace(0.0, 1.0, grid_m + 1)
    dw = rng.standard_normal((n_sim, grid_m)) * math.sqrt(dt)
    w = np.empty((n_sim, grid_m + 1))
    w[:, 0] = 0.0
    np.cumsum(dw, axis=1, out=w[:, 1:])
    bridge = w - w[:, -1:] * t[None, :]
    int_b2 = np.sum(bridge[:, 1:-1] ** 2, axis=1) * dt

    for b, x in (
        (0.02, 2.012),
        (0.05, 2.093),
        (0.10, 2.234),
        (0.20, 2.537),
        (0.50, 3.474),
        (1.00, 4.771),
    ):
        step = int(round(b * grid_m))
        if step >= grid_m:
            int_cross = np.zeros(n_sim)
        else:
            int_cross = (
                np.sum(bridge[:, 1 : grid_m - step] * bridge[:, 1 + step : grid_m], axis=1) * dt
            )
        q_sim = (2.0 / b) * (int_b2 - int_cross)
        samples = sp_special.erfc(x * np.sqrt(np.maximum(q_sim, 1e-30)) / math.sqrt(2.0))
        p_mc = float(samples.mean())
        se_mc = float(samples.std(ddof=1) / math.sqrt(n_sim))
        p_got = fn(x, b)
        assert abs(p_got - p_mc) < 4.0 * se_mc + 0.002, (b, x, p_got, p_mc, se_mc)

    # Structural invariants: b=0 exact normal, monotone in |t| and b, valid in far tail
    assert fn(1.96, 0.0) == math.erfc(1.96 / math.sqrt(2.0))
    assert fn(0.0, 0.2) == 1.0
    for b in (0.01, 0.1, 0.25, 0.7):
        vals = [fn(x, b) for x in (0.5, 1.5, 2.5, 4.0, 8.0, 20.0, 60.0)]
        assert all(vals[i] > vals[i + 1] >= 0.0 for i in range(len(vals) - 1)), (b, vals)
    for x in (1.0, 2.0, 3.5):
        vals = [fn(x, b) for b in (0.0, 0.02, 0.10, 0.25, 0.50, 1.0)]
        assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)), (x, vals)


def test_diebold_mariano_fixed_b_holds_null_size_across_n_and_horizon():
    """FABLE-C Q4: size at ``n`` = 250, 500, 2,000 and ``h`` = 1, 5, 20 using
    the advised bandwidth ``min(max(2h, ceil(1.3*sqrt(n))), (n - 1) // 4 - 1)``."""
    rng = np.random.default_rng(202604)
    for n, streams in ((250, 400), (500, 400), (2000, 250)):
        for h in (1, 5, 20):
            lags = _advised_lags(n, h)
            df = _ma_overlap_frame(rng, streams, n, h)
            dm_def = rp.eval.diebold_mariano(
                df, a="a", b="b", loss=lambda e: e, lags=lags, group="g"
            )
            rej_def = float((dm_def["p_value"] < 0.05).mean())
            assert 0.02 <= rej_def <= 0.095, (n, h, lags, rej_def)
            if lags > 0:
                dm_nrm = rp.eval.diebold_mariano(
                    df,
                    a="a",
                    b="b",
                    loss=lambda e: e,
                    lags=lags,
                    group="g",
                    reference="normal",
                )
                rej_nrm = float((dm_nrm["p_value"] < 0.05).mean())
                # Fixed-b never rejects more than normal and cuts over-rejection at large b
                assert rej_def <= rej_nrm
                if (lags + 1) / n >= 0.10:
                    assert rej_nrm > rej_def + 0.02, (n, h, lags, rej_def, rej_nrm)


def test_run07_gate_withholds_at_4_times_lags_plus_1_and_reports_above():
    """RUN-07: at ``lags=120``, ``diebold_mariano`` and ``clark_west`` return
    null at ``n=484`` (``4 * 121``) and a finite value at ``n=485``."""
    rng = np.random.default_rng(202605)
    ra_full = rng.standard_normal(485)
    rb_full = rng.standard_normal(485) * 1.15
    df_484 = _two_spec_df(ra_full[:484], rb_full[:484])
    df_485 = _two_spec_df(ra_full, rb_full)

    for fn, kw, col in (
        (rp.eval.diebold_mariano, {"a": "a", "b": "b"}, "dm"),
        (rp.eval.clark_west, {"big": "a", "small": "b"}, "cw"),
    ):
        for lazy in (False, True):
            r484 = fn(df_484.lazy() if lazy else df_484, lags=120, **kw)
            r485 = fn(df_485.lazy() if lazy else df_485, lags=120, **kw)
            assert r484[col][0] is None and r484["p_value"][0] is None
            assert r485[col][0] is not None and math.isfinite(r485[col][0])
            assert r485["p_value"][0] is not None and 0.0 <= r485["p_value"][0] <= 1.0


def test_py02_docstrings_and_howto_update_advice_and_drop_refuted_claim():
    """The refuted ``no number of lags holds 5%`` claim is removed; the
    bandwidth rule and normal-reference notes for GW/half_life are present."""
    dm_doc = " ".join((rp.eval.diebold_mariano.__doc__ or "").split())
    gw_doc = " ".join((rp.eval.giacomini_white.__doc__ or "").split())
    howto = (REPO / "docs" / "how-to" / "compare-two-models.md").read_text(encoding="utf-8")

    assert "no number of lags holds 5%" not in dm_doc
    assert "no number of lags holds 5%" not in howto
    assert "fixed-b" in dm_doc
    assert "1.3" in dm_doc and "1.3" in howto
    assert "about its mean" in gw_doc and "F(q, K)" in gw_doc


# ---------------------------------------------------------------------------
# PY-01: giacomini_white(horizon=h) default lags + warning
# ---------------------------------------------------------------------------


def _gw_by_definition(z: np.ndarray, lags: int, horizon: int) -> tuple[float, float]:
    """The centred Wald form over statsmodels' Bartlett sums, and its upper
    tail: the statistic times the share the weights keep of the long-run
    variance of a sum over ``horizon`` rows (both variances read off that
    sum's autocovariance matrix), against Sun's (2014) scaled ``F``."""
    n, q = z.shape
    total = z.sum(axis=0)
    s_mat = S_hac_simple(z - total / n, nlags=lags, weights_func=weights_bartlett)
    gw = float(total @ np.linalg.solve(s_mat, total))
    apart = np.abs(np.arange(-horizon, horizon + 1))
    rho = 1.0 - apart / horizon
    k = np.maximum(0.0, 1.0 - apart / (lags + 1))
    b = (lags + 1) / n
    a = b * (1 + (q - 1) * 2 / 3)
    kappa = (math.exp(a) + 1 + a) / 2
    dof = max(math.ceil(1 / (b * 2 / 3)), q) - q + 1
    share = float(k @ rho / rho.sum())
    return gw, float(sp_stats.f.sf(share * gw / (q * kappa), q, dof))


def test_giacomini_white_horizon_default_lags_and_statsmodels_oracle():
    """``lags=None`` defaults to ``0`` at ``horizon=1`` (bit-identical) and
    ``2 * horizon`` when ``horizon > 1``, matching statsmodels ``S_hac_simple``
    of the demeaned scores and ``scipy.stats.f.sf`` to 1e-12 on both DataFrame
    and LazyFrame."""
    rng = np.random.default_rng(202606)
    n = 320
    ra = rng.standard_normal(n)
    rb = rng.standard_normal(n) * 1.1
    df = _two_spec_df(ra, rb)

    # horizon=1: lags=None bit-identical to lags=0
    gw1_def = rp.eval.giacomini_white(df, a="a", b="b", horizon=1)
    gw1_zero = rp.eval.giacomini_white(df, a="a", b="b", horizon=1, lags=0)
    assert gw1_def.equals(gw1_zero)

    # horizon=5: lags=None bit-identical to lags=10 (2 * horizon), and matches statsmodels
    gw5_def = rp.eval.giacomini_white(df, a="a", b="b", horizon=5)
    gw5_exp = rp.eval.giacomini_white(df, a="a", b="b", horizon=5, lags=10)
    gw5_lazy = rp.eval.giacomini_white(df.lazy(), a="a", b="b", horizon=5)
    assert gw5_def.equals(gw5_exp)
    assert gw5_def.equals(gw5_lazy)

    d = rb * rb - ra * ra
    h = 5
    y = d[h:]
    h_mat = np.column_stack([np.ones(len(y)), d[: len(d) - h]])
    z_mat = h_mat * y[:, None]
    want_gw, want_p = _gw_by_definition(z_mat, 2 * h, h)
    assert np.isclose(gw5_def["gw"][0], want_gw, rtol=1e-12)
    assert np.isclose(gw5_def["p_value"][0], want_p, rtol=1e-12)


def test_giacomini_white_default_lags_holds_null_size_at_h5_and_h20():
    """On base, ``giacomini_white(horizon=5/20)`` kept ``lags=0`` and rejected
    ~51% / ~86% of exact-null streams. Defaulting ``lags`` to ``2 * horizon``
    brings rejection below ~11% (with ``h=1`` unchanged near 5%)."""
    rng = np.random.default_rng(202607)
    n, streams = 500, 350
    for h, hi in ((1, 0.09), (5, 0.12), (20, 0.12)):
        df = _ma_overlap_frame(rng, streams, n, h)
        res = rp.eval.giacomini_white(df, a="a", b="b", loss=lambda e: e, horizon=h, group="g")
        rej = float((res["p_value"] < 0.05).mean())
        assert rej <= hi, (h, rej)


def _squared_loss_frame(
    rng: np.random.Generator, streams: int, n: int, h: int, gap: float
) -> pl.DataFrame:
    """``streams`` pairs of forecasters of an ``h``-row sum: independent
    MA(``h - 1``) errors of unit variance, the second's variance ``1 + gap``."""

    def errors() -> np.ndarray:
        cs = np.cumsum(np.pad(rng.standard_normal((streams, n + h - 1)), ((0, 0), (1, 0))), 1)
        return ((cs[:, h:] - cs[:, :-h]) / math.sqrt(h)).ravel()

    return pl.DataFrame(
        {
            "g": np.repeat(np.arange(streams, dtype=np.int32), n),
            "a": pl.DataFrame({"resid_y": errors()}).to_struct("a"),
            "b": pl.DataFrame({"resid_y": errors() * math.sqrt(1.0 + gap)}).to_struct("b"),
        }
    )


@pytest.mark.parametrize(("n", "h"), [(100, 5), (250, 12), (250, 20)])
def test_giacomini_white_rejects_a_large_gap_on_a_short_sample(n, h):
    """A second forecaster whose squared loss is 51 times the first's. With
    the variance about zero the statistic stopped near ``n / (2 h + 1)``: at
    250 rows and ``h = 20``, 5.6, under ``χ²(2)``'s 5% value, so no stream
    was rejected at 5%, and at each of these none at 1%. The same frame's
    true null is held."""
    rng = np.random.default_rng(90801)
    kw = dict(a="a", b="b", horizon=h, group="g")
    far = rp.eval.giacomini_white(_squared_loss_frame(rng, 200, n, h, 50.0), **kw)
    assert (far["p_value"] < 0.05).mean() > 0.6
    assert (far["p_value"] < 0.01).mean() > 0.15
    assert far["gw"].max() > 3 * n / (2 * h + 1)
    null = rp.eval.giacomini_white(_squared_loss_frame(rng, 200, n, h, 0.0), **kw)
    assert (null["p_value"] < 0.05).mean() <= 0.08


@pytest.mark.parametrize("instrument_lags", [0, 1])
@pytest.mark.parametrize("lags", [0, 2])
def test_giacomini_white_has_no_evidence_in_a_differential_that_never_varies(lags, instrument_lags):
    """The second spec's loss is above the first's by the same 0.1 on every
    row: 0/0 at every ``lags``. At ``lags=0`` the variance about zero is the
    differential's own square, which gave ``gw = 300`` over 300 rows, a
    p-value of 3e-67. A differential that moves by a hundred-thousandth of
    itself is read."""
    rng = np.random.default_rng(90803)
    n = 300
    for moves, read in ((0.0, False), (1e-6, True)):
        a = np.full(n, 0.5)
        df = _two_spec_df(a, a + 0.1 + moves * rng.standard_normal(n))
        got = rp.eval.giacomini_white(
            df, a="a", b="b", loss=lambda e: e, lags=lags, instrument_lags=instrument_lags
        )
        assert got["n"][0] == n - instrument_lags
        assert (got["gw"][0] is not None, got["p_value"][0] is not None) == (read, read)


#: The largest share of true nulls rejected at 5%, over the rows and lags of
#: the test below, by horizon: a differential itself a sum over ``h`` rows, and
#: squared losses. Of 10,000 streams a cell: a standard error of 0.003 at most.
_GW_NULL_RATES = {
    1: {"widest": 0.0532, "squared": 0.0471},
    2: {"widest": 0.0728, "squared": 0.0423},
    5: {"widest": 0.0948, "squared": 0.0387},
    12: {"widest": 0.1066, "squared": 0.0343},
    20: {"widest": 0.1005, "squared": 0.0324},
}


@pytest.mark.extended(reason="a size simulation of 75,000 streams")
@pytest.mark.parametrize("h", sorted(_GW_NULL_RATES))
def test_giacomini_white_holds_its_size_at_every_horizon_and_lag(h):
    """A true null at 5%, over the widest overlap ``h``-row errors have (the
    differential itself a sum over ``h`` rows) and over squared losses, at the
    least lags the horizon allows, the default and three horizons, wherever
    the sample is long enough to be read: at most the rate measured there and
    three standard errors of this simulation's own. The variance about zero
    against ``χ²`` rejected up to 13% of these, at ``lags = h - 1``."""
    rng = np.random.default_rng(90802 + h)
    streams = 2500
    for n in (100, 250, 500):
        frames = {
            "widest": (_ma_overlap_frame(rng, streams, n, h), lambda e: e),
            "squared": (_squared_loss_frame(rng, streams, n, h, 0.0), "squared"),
        }
        for what, (df, loss) in frames.items():
            for lags in sorted({max(h - 1, 1), 2 * h, 3 * h}):
                res = rp.eval.giacomini_white(
                    df, a="a", b="b", loss=loss, horizon=h, lags=lags, group="g"
                )
                if (n - h) / (lags + 1) < 4:
                    assert res["p_value"].null_count() == streams
                    continue
                rej = float((res["p_value"] < 0.05).mean())
                rate = _GW_NULL_RATES[h][what]
                most = rate + 3 * math.sqrt(rate * (1 - rate) / streams)
                assert rej <= most, (what, n, h, lags, rej, most)


@pytest.mark.parametrize("q", [1, 2, 3])
def test_giacomini_white_p_value_holds_the_fixed_b_limit(q):
    """The scaled ``F`` against the limit it stands for, simulated from its
    definition (independent normal scores, statsmodels' weights): a 5% tail
    is 5% or less, by no more than the approximation gives at wide lags."""
    rng = np.random.default_rng(90810 + q)
    n, reps = 200, 3000
    for lags in (3, 19, 39):
        x = rng.standard_normal((reps, n, q))
        total = x.sum(axis=1)
        x -= total[:, None, :] / n
        w = weights_bartlett(lags)
        v = w[0] * np.einsum("rti,rtj->rij", x, x)
        for lag in range(1, lags + 1):
            g = np.einsum("rti,rtj->rij", x[:, lag:], x[:, :-lag])
            v += w[lag] * (g + g.transpose(0, 2, 1))
        wald = np.einsum("ri,ri->r", total, np.linalg.solve(v, total[..., None])[..., 0])
        p = np.array([_eval_compare._gw_pvalue(float(s), q, n, lags, 1) for s in wald])
        assert 0.025 <= (p < 0.05).mean() <= 0.065, (q, lags)


def test_giacomini_white_warns_when_explicit_lags_below_horizon_minus_1():
    """Both sides of the ``lags = horizon - 1`` edge: explicit ``lags < h - 1``
    warns naming ``lags`` and ``horizon``; ``lags == h - 1``, ``lags > h - 1``,
    and ``lags=None`` stay silent."""
    rng = np.random.default_rng(202608)
    df = _two_spec_df(rng.standard_normal(200), rng.standard_normal(200))

    # Warns at lags=0 and lags=3 when horizon=5
    for bad_lags in (0, 3):
        with pytest.warns(Warning, match=r"(?s)(?=.*lags)(?=.*horizon)"):
            rp.eval.giacomini_white(df, a="a", b="b", horizon=5, lags=bad_lags)

    # Silent at lags=4 (horizon - 1), lags=10, and lags=None (default), and at horizon=1, lags=0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rp.eval.giacomini_white(df, a="a", b="b", horizon=5, lags=4)
        rp.eval.giacomini_white(df, a="a", b="b", horizon=5, lags=10)
        rp.eval.giacomini_white(df, a="a", b="b", horizon=5)
        rp.eval.giacomini_white(df, a="a", b="b", horizon=1, lags=0)
    assert not caught, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# PY-08: hln_ew_factor_expr docstring
# ---------------------------------------------------------------------------


def test_py08_hln_ew_factor_docstring_states_squared_weights_kish_n():
    """``hln_ew_factor_expr`` is called with ``(w2, w4, lags)`` and must
    document Kish ``n`` of the squared weights (``W2² / W4``), not ``w1² / w2``."""
    doc = " ".join((_eval_compare.hln_ew_factor_expr.__doc__ or "").split())
    assert "squared weights" in doc.lower()
    assert "w1² / w2" not in doc and "w1^2 / w2" not in doc


# ---------------------------------------------------------------------------
# PY-07: gram.solve(ridge=0) on singular systems (FABLE-C Q5)
# ---------------------------------------------------------------------------


def _fit_gram(df: pl.DataFrame, features: list[str], *, fit_intercept: bool = True) -> dict:
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=features,
        half_life=float("inf"),
        ridge=0.0,
        fit_intercept=fit_intercept,
        standardize=False,
    )
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    return bank.gram("m")[0]


@pytest.mark.parametrize("standardize", [False, True])
def test_gram_solve_collinear_returns_identified_matching_lstsq_and_nan_unidentified(standardize):
    """FABLE-C Q5: at ``ridge=0`` on singular systems, identified coordinates
    match ``numpy.linalg.lstsq`` and ``scipy.linalg.lstsq`` and do not change
    with row order; unidentified coordinates are ``NaN``; the intercept is
    ``NaN`` iff feature means load on a null direction."""
    rng = np.random.default_rng(202609)
    n = 1500
    x0 = rng.normal(2.0, 1.0, size=n)
    x1 = rng.normal(-1.5, 1.2, size=n)
    x3 = rng.normal(0.5, 0.8, size=n)
    noise = rng.normal(0.0, 0.2, size=n)

    # Case 1: x2 = x0 + x1 (linear dependency with zero offset -> intercept IS identified;
    # x0, x1, x2 are NaN; x3 is identified)
    x2_sum = x0 + x1
    y1 = 1.25 + 0.4 * x0 - 0.2 * x1 + 0.6 * x2_sum + 0.75 * x3 + noise
    df1 = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2_sum, "x3": x3, "y": y1})
    perm = rng.permutation(n)
    df1_shuf = df1[perm]

    g1 = _fit_gram(df1, ["x0", "x1", "x2", "x3"])
    g1_shuf = _fit_gram(df1_shuf, ["x0", "x1", "x2", "x3"])
    b1 = gram.solve(g1, ridge=0.0, standardize=standardize)
    b1_shuf = gram.solve(g1_shuf, ridge=0.0, standardize=standardize)

    X1 = np.column_stack([np.ones(n), x0, x1, x2_sum, x3])
    # Both libraries make numpy's rank decision: drop every singular value at
    # or below ``eps * max(n, k)`` of the largest. SciPy's own default cutoff
    # is ``eps`` alone, and ``fl(x0 + x1)`` leaves X1's smallest singular
    # value at about ``0.5 eps`` of its largest (1.06e-16, Accelerate on
    # arm64): the SVD's own rounding, so which side of ``eps`` it lands on
    # depends on the BLAS, and kept, it is divided into the residual and
    # moves the intercept by 2e-3 (1.23012 under OpenBLAS's Prescott and
    # SandyBridge kernels on Windows). Exact rational least squares on these
    # doubles gives the intercept 1.2274789458449833 on [1, x0, x1, x3], the
    # identified fit, and 1.22904 on all five columns with no rank decision:
    # the kept direction is rounding, not the data.
    rcond = np.finfo(float).eps * max(X1.shape)
    lstsq_np = np.linalg.lstsq(X1, y1, rcond=None)[0]
    lstsq_sp = sp_linalg.lstsq(X1, y1, cond=rcond)[0]

    # Columns order: [intercept, x0, x1, x2, x3]
    assert np.isfinite(b1[0]) and np.isfinite(b1[4]), b1
    assert np.all(np.isnan(b1[[1, 2, 3]])), b1
    assert np.isclose(b1[0], lstsq_np[0], rtol=1e-10, atol=1e-10)
    assert np.isclose(b1[0], lstsq_sp[0], rtol=1e-10, atol=1e-10)
    assert np.isclose(b1[4], lstsq_np[4], rtol=1e-10, atol=1e-10)
    assert np.isclose(b1[4], lstsq_sp[4], rtol=1e-10, atol=1e-10)
    # Row-order invariance
    assert np.all(np.isnan(b1_shuf[[1, 2, 3]]))
    assert np.isclose(b1[0], b1_shuf[0], rtol=1e-11, atol=1e-11)
    assert np.isclose(b1[4], b1_shuf[4], rtol=1e-11, atol=1e-11)

    # Case 2 (FABLE-C Q5 counterexample): x2 = 100 * x0 + 3 (nonzero offset ->
    # means load on null direction, so intercept IS NaN; x0, x2 NaN; x1, x3 identified!)
    x2_aff = 100.0 * x0 + 3.0
    y2 = 0.8 + 0.01 * x2_aff + 0.5 * x1 + 0.25 * x3 + noise
    df2 = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2_aff, "x3": x3, "y": y2})
    g2 = _fit_gram(df2, ["x0", "x1", "x2", "x3"])
    g2_shuf = _fit_gram(df2[perm], ["x0", "x1", "x2", "x3"])
    b2 = gram.solve(g2, ridge=0.0, standardize=standardize)
    b2_shuf = gram.solve(g2_shuf, ridge=0.0, standardize=standardize)

    X2 = np.column_stack([np.ones(n), x0, x1, x2_aff, x3])
    lstsq2_np = np.linalg.lstsq(X2, y2, rcond=None)[0]
    lstsq2_sp = sp_linalg.lstsq(X2, y2, cond=rcond)[0]

    assert np.isnan(b2[0]) and np.isnan(b2[1]) and np.isnan(b2[3]), b2
    assert np.isfinite(b2[2]) and np.isfinite(b2[4]), b2
    assert np.isclose(b2[2], lstsq2_np[2], rtol=1e-10, atol=1e-10)
    assert np.isclose(b2[2], lstsq2_sp[2], rtol=1e-10, atol=1e-10)
    assert np.isclose(b2[4], lstsq2_np[4], rtol=1e-10, atol=1e-10)
    assert np.isclose(b2[4], lstsq2_sp[4], rtol=1e-10, atol=1e-10)
    assert np.all(np.isnan(b2_shuf[[0, 1, 3]]))
    assert np.isclose(b2[2], b2_shuf[2], rtol=1e-11, atol=1e-11)
    assert np.isclose(b2[4], b2_shuf[4], rtol=1e-11, atol=1e-11)

    # Ridge grid: ridge=0 returns NaN on unidentified coords, ridge > 0 stays finite
    grid = gram.solve(g2, ridge=[0.0, 1e-6, 0.1], standardize=standardize)
    assert np.all(np.isnan(grid[0, [0, 1, 3]]))
    assert np.all(np.isfinite(grid[1:]))


def test_gram_solve_rank_tolerance_threshold_both_sides_and_no_intercept():
    """Both sides of ``gram.solve``'s equilibrated rank tolerance
    ``d_max * max(k, sqrt(n_eff)) * eps``: just above is unchanged to the bit;
    just below marks the collinear coords ``NaN``. Also checks no-intercept
    singular Gram and docstring note."""
    eps = np.finfo(float).eps

    # Build a synthetic Gram with correlation eigenvalues [1 + 1, 1, lam_min]
    # where x0 and x1 share the small eigenvalue and x2 is orthogonal.
    def make_gram(lam_min: float) -> dict:
        c01 = 1.0 - lam_min
        como = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, c01, 0.0],
                [0.0, c01, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        means = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        # True slopes [0.5, 0.5, -0.7], intercept 2.0
        cross = np.array([[2.0, 0.5 * (1.0 + c01), 0.5 * (1.0 + c01), -0.7]], dtype=float)
        return {
            "columns": [gram.INTERCEPT, "x0", "x1", "x2"],
            "targets": ["y"],
            "means": means,
            "comoments": como,
            "cross_moments": cross,
            "weight_sum": 1000.0,
        }

    # d_max = 2 - lam_min ≈ 2.0, tol = d_max * max(3, sqrt(1000)) * eps ≈ 63.2 * eps
    g_above = make_gram(100.0 * eps)
    b_above = gram.solve(g_above, ridge=0.0)
    # Must match raw eigh solve to the bit (well-conditioned spread == 1.0 <= 4.0)
    a = g_above["comoments"][1:, 1:]
    rhs = g_above["cross_moments"][0, 1:]
    d, v = np.linalg.eigh(a)
    want_slopes = v @ ((v.T @ rhs) / d)
    assert np.array_equal(b_above[1:], want_slopes)
    assert np.isfinite(b_above[0])

    # Below tolerance: x0, x1 are NaN, x2 and intercept are exact
    g_below = make_gram(1.0 * eps)
    b_below = gram.solve(g_below, ridge=0.0)
    assert np.isnan(b_below[1]) and np.isnan(b_below[2])
    assert np.isclose(b_below[3], -0.7, rtol=1e-12)
    assert np.isclose(b_below[0], 2.0, rtol=1e-12)

    # Without intercept: x0 == x1 singular, x2 identified
    rng = np.random.default_rng(202610)
    n = 500
    x0 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 0.8 * x0 - 0.6 * x2 + 0.1 * rng.standard_normal(n)
    df = pl.DataFrame({"x0": x0, "x1": x0, "x2": x2, "y": y})
    g_no = _fit_gram(df, ["x0", "x1", "x2"], fit_intercept=False)
    b_no = gram.solve(g_no, ridge=0.0)
    want_no = np.linalg.lstsq(np.column_stack([x0, x0, x2]), y, rcond=None)[0]
    assert np.isnan(b_no[0]) and np.isnan(b_no[1])
    assert np.isclose(b_no[2], want_no[2], rtol=1e-10)

    # Constant column with standardize=False: x_const=5.0 makes both x_const
    # and intercept NaN; x_const=0.0 keeps intercept identified while x_const is NaN.
    eps_y = 0.1 * rng.standard_normal(n)
    df_c5 = pl.DataFrame({"x0": x0, "c": np.full(n, 5.0), "y": 1.0 + 0.5 * x0 + eps_y})
    g_c5 = _fit_gram(df_c5, ["x0", "c"])
    b_c5 = gram.solve(g_c5, ridge=0.0, standardize=False)
    want_c5 = np.linalg.lstsq(
        np.column_stack([np.ones(n), x0, np.full(n, 5.0)]), df_c5["y"].to_numpy(), rcond=None
    )[0]
    assert np.isnan(b_c5[0]) and np.isnan(b_c5[2]) and np.isclose(b_c5[1], want_c5[1], rtol=1e-10)

    df_c0 = pl.DataFrame({"x0": x0, "c": np.zeros(n), "y": 1.0 + 0.5 * x0 + eps_y})
    g_c0 = _fit_gram(df_c0, ["x0", "c"])
    b_c0 = gram.solve(g_c0, ridge=0.0, standardize=False)
    want_c0 = np.linalg.lstsq(
        np.column_stack([np.ones(n), x0, np.zeros(n)]), df_c0["y"].to_numpy(), rcond=None
    )[0]
    assert np.isnan(b_c0[2])
    assert np.isclose(b_c0[0], want_c0[0], rtol=1e-10) and np.isclose(
        b_c0[1], want_c0[1], rtol=1e-10
    )

    # Docstring notes that ewridge at ridge=0 differs on collinear columns
    doc = " ".join((gram.solve.__doc__ or "").split()).lower()
    assert "collinear" in doc and "nan" in doc


# ---------------------------------------------------------------------------
# PY-06: corr.nearest returns PSD rescaled iterate Z = D^{-1/2} X_k D^{-1/2}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tol", [1e-8, 1e-4])
def test_corr_nearest_returns_psd_unit_diagonal_matching_statsmodels(tol):
    """``corr.nearest`` returns symmetric PSD ``Z = D^{-1/2} X_k D^{-1/2}``
    with exact unit diagonal, minimum eigenvalue >= -1e-14, Cholesky success
    with 1e-12 jitter on every input, and distance matching statsmodels
    ``corr_nearest`` within ``tol``."""
    rng = np.random.default_rng(202611)
    for k in (5, 20):
        for trial in range(15):
            raw = rng.standard_normal((k, k))
            a = 0.5 * (raw + raw.T)
            np.fill_diagonal(a, 1.0)
            z, dist, _ = corr.nearest(a, tol=tol)
            assert np.array_equal(np.diag(z), np.ones(k))
            assert np.array_equal(z, z.T)
            min_eig = float(np.linalg.eigvalsh(z).min())
            assert min_eig >= -1e-14, (tol, k, trial, min_eig)
            # Singular PSD: 1e-12 jitter makes Cholesky succeed on every input
            np.linalg.cholesky(z + 1e-12 * np.eye(k))
            if trial < 3:
                sm_z = sm_corr_nearest(a, threshold=1e-12, n_fact=1000)
                sm_dist = float(np.linalg.norm(a - sm_z, "fro"))
                assert abs(dist - sm_dist) <= max(10.0 * tol, 1e-6) * max(1.0, sm_dist), (
                    tol,
                    k,
                    dist,
                    sm_dist,
                )

    # Weighted matrix also returns PSD exact unit diagonal
    a_small = np.array([[1.0, 0.9, 0.7], [0.9, 1.0, 0.3], [0.7, 0.3, 1.0]])
    zw, _, _ = corr.nearest(a_small, w=[10.0, 1.0, 1.0], tol=tol)
    assert np.array_equal(np.diag(zw), np.ones(3))
    assert float(np.linalg.eigvalsh(zw).min()) >= -1e-14

    # Negative-definite input stopped at iter 1 (xk == 0) produces valid PSD I
    neg = -5.0 * np.eye(3)
    z_neg, _, _ = corr.nearest(neg, max_iter=1)
    assert np.array_equal(z_neg, np.eye(3))

    # Docstring reflects PSD singular output (not "PSD only to tol")
    doc = " ".join((corr.nearest.__doc__ or "").split()).lower()
    assert "only to ``tol``" not in doc and "only to tol" not in doc
    assert "singular" in doc


# ---------------------------------------------------------------------------
# PY-10: sim.regimes truth_blocks["corr"] docstring
# ---------------------------------------------------------------------------


def test_sim_regimes_docstring_describes_truth_blocks_corr_as_innovation_correlation():
    """``sim.regimes`` documents ``truth_blocks["corr"]`` as the block's
    innovation correlation matrix, not its true return correlation matrix."""
    doc = " ".join((rp.sim.regimes.__doc__ or "").split())
    assert "innovation correlation matrix" in doc
    assert "the block's true correlation matrix" not in doc


# ---------------------------------------------------------------------------
# TKT-01: gram.solve singular test scales rounding tolerance by sqrt(n_eff)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [300, 3_000, 30_000])
@pytest.mark.parametrize("standardize", [False, True])
def test_tkt01_gram_solve_flags_exact_collinearity_at_large_n(n, standardize):
    """TKT-01 (closes PY-07): accumulated Gram rounding grows as O(sqrt(n)),
    so ``gram.solve(..., ridge=0.0)`` must flag exact collinearity as ``NaN``
    reliably across seeds up to ``n = 30_000`` while keeping genuinely
    well-posed near-collinear systems finite."""
    for seed in range(6):
        rng = np.random.default_rng(202620 + seed + n)
        x0 = rng.standard_normal(n)
        x1 = rng.standard_normal(n)
        x2_lin = 100.0 * x0 + 3.0
        y = 1.0 + 0.5 * x0 - 0.8 * x1 + 0.2 * rng.standard_normal(n)
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2_lin, "y": y})
        g = _fit_gram(df, ["x0", "x1", "x2"])
        b = gram.solve(g, ridge=0.0, standardize=standardize)
        # x0 and x2 are collinear -> both slopes NaN; x1 stays identified
        assert np.isnan(b[1]) and np.isnan(b[3]), (n, standardize, seed, b)
        assert np.isfinite(b[2]), (n, standardize, seed, b)
        assert abs(b[2] - (-0.8)) < 0.08, (n, standardize, seed, b)

        # Three-way exact collinearity: x2 = x0 + x1 -> all 3 slopes NaN
        df3 = pl.DataFrame({"x0": x0, "x1": x1, "x2": x0 + x1, "y": y})
        g3 = _fit_gram(df3, ["x0", "x1", "x2"])
        b3 = gram.solve(g3, ridge=0.0, standardize=standardize)
        assert np.all(np.isnan(b3[1:])), (n, standardize, seed, b3)

    # Nearly collinear but well-posed (eigenvalue ~ 1e-12 >> sqrt(n) * eps ~ 4e-14)
    rng = np.random.default_rng(202699 + n)
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    x2 = x0 + x1 + 1e-6 * rng.standard_normal(n)
    y = 1.0 + 0.5 * x0 - 0.8 * x1 + 0.2 * rng.standard_normal(n)
    df_near = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "y": y})
    g_near = _fit_gram(df_near, ["x0", "x1", "x2"])
    b_near = gram.solve(g_near, ridge=0.0, standardize=standardize)
    assert np.all(np.isfinite(b_near)), (n, standardize, b_near)


# ---------------------------------------------------------------------------
# TKT-02: advised DM/CW bandwidth cap (n - 1) // 4 - 1 stays finite when 4 | n
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("n", "h"), [(160, 20), (240, 30), (60, 8), (100, 13)])
def test_tkt02_advised_bandwidth_cap_returns_finite_stat_when_n_is_multiple_of_4(n, h):
    """TKT-02: at ``n`` divisible by 4, ``n // 4 - 1`` hits ``n <= 4 * (lags + 1)``
    and yields null, whereas the documented cap ``(n - 1) // 4 - 1`` stays
    strictly below ``n / 4 - 1`` and returns finite statistics."""
    rng = np.random.default_rng(202630 + n)
    ra = rng.standard_normal(n)
    rb = rng.standard_normal(n) * 1.1
    df = _two_spec_df(ra, rb)

    old_lags = min(max(2 * h, math.ceil(1.3 * math.sqrt(n))), n // 4 - 1)
    new_lags = _advised_lags(n, h)
    assert new_lags == (n - 1) // 4 - 1
    assert old_lags == n // 4 - 1

    for fn, kw, col in (
        (rp.eval.diebold_mariano, {"a": "a", "b": "b"}, "dm"),
        (rp.eval.clark_west, {"big": "a", "small": "b"}, "cw"),
    ):
        r_old = fn(df, lags=old_lags, **kw)
        r_new = fn(df, lags=new_lags, **kw)
        assert r_old[col][0] is None and r_old["p_value"][0] is None
        assert r_new[col][0] is not None and math.isfinite(r_new[col][0])
        assert r_new["p_value"][0] is not None and 0.0 <= r_new["p_value"][0] <= 1.0
