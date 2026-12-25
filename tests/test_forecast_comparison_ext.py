"""Tests for pure-Rust special functions, extended ``rp.eval.diebold_mariano``,
``rp.eval.giacomini_white``, and ``rp.eval.mean_seqtest``."""

from __future__ import annotations

import math

import mpmath
import numpy as np
import polars as pl
import pytest
from dieboldmariano import dm_test
from mapie.exchangeability_testing.bounds import (
    GammaExponentialMixtureBound,
    conjugate_mixture_empirical_bernstein_bound,
)
from scipy import special as sp_special
from scipy import stats as sp_stats
from statsmodels.stats.sandwich_covariance import S_hac_simple, weights_bartlett

from rheon import _rheon as _native
from rheon import polars as rp

TIER = "mixed"


def _two_spec_frame(seed: int = 13, n: int = 240) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    ra = 0.85 * rng.normal(size=n)
    rb = 1.05 * rng.normal(size=n) + 0.08
    z_inst = rng.normal(size=n)
    return pl.DataFrame(
        {
            "g": ["g0" if i < n // 2 else "g1" for i in range(n)],
            "z_inst": z_inst,
            "a": pl.DataFrame({"resid_y": ra}).select(pl.struct(pl.all()).alias("a"))["a"],
            "b": pl.DataFrame({"resid_y": rb}).select(pl.struct(pl.all()).alias("b"))["b"],
            "y": y,
        }
    )


def test_special_functions_match_mpmath_and_scipy():
    """``betainc``, ``gammainc``, ``gammaincc``, ``student_t_sf``, ``chi2_sf``,
    and ``cm_eb_bound`` match 50-digit ``mpmath``, ``scipy.special``, and
    ``mapie`` to tight tolerances across small, moderate, and extreme arguments."""
    mpmath.mp.dps = 50
    for a, b, x in [
        (0.5, 0.5, 0.25),
        (1.5, 3.5, 0.7),
        (15.0, 0.5, 0.92),
        (500.0, 0.5, 0.995),
        (50.0, 12.0, 0.85),
    ]:
        want = float(mpmath.betainc(a, b, 0, x, regularized=True))
        got = _native.special_betainc(a, b, x)
        assert abs(got - want) <= 1e-13 * max(1.0, abs(want)), (a, b, x, got, want)

    for a, x in [
        (0.5, 0.05),
        (0.5, 10.0),
        (2.5, 1.0),
        (2.5, 15.0),
        (50.0, 48.0),
        (50.0, 70.0),
        (1000.0, 1000.0),
        (1000.0, 1050.0),
        (1e5, 1e5 + 200.0),
    ]:
        want_p = float(sp_special.gammainc(a, x))
        want_q = float(sp_special.gammaincc(a, x))
        got_p = _native.special_gammainc(a, x)
        got_q = _native.special_gammaincc(a, x)
        assert abs(got_p - want_p) <= 1e-12 * max(1e-15, want_p), (a, x, got_p, want_p)
        assert abs(got_q - want_q) <= 1e-12 * max(1e-15, want_q), (a, x, got_q, want_q)

    for df in (1.0, 2.0, 10.0, 100.0, 1e4, 1e5, 1e7):
        for t in (-8.0, -2.0, -0.5, 0.0, 0.5, 2.0, 6.0):
            want = float(sp_stats.t.sf(t, df))
            got = _native.special_student_t_sf(t, df)
            assert abs(got - want) <= 1e-11 * max(1e-15, want), (df, t, got, want)

    for df in (1.0, 2.0, 5.0, 20.0, 100.0):
        for x in (0.1, 1.0, 5.0, 25.0, 80.0):
            want = float(sp_stats.chi2.sf(x, df))
            got = _native.special_chi2_sf(x, df)
            assert abs(got - want) <= 1e-12 * max(1e-15, want), (df, x, got, want)

    # CM-EB boundary vs MAPIE GammaExponentialMixtureBound
    for v_opt in (1.0, 25.0, 100.0):
        for alpha in (0.01, 0.05, 0.1):
            bnd = GammaExponentialMixtureBound(v_opt=v_opt, c=1.0, alpha_opt=alpha / 2.0)
            for v in (0.0, 0.5, 5.0, 50.0, 500.0):
                want = float(bnd(v=v, alpha=alpha / 2.0))
                got = _native.special_cm_eb_bound(v, v_opt, alpha)
                assert abs(got - want) <= 1e-10 * max(1.0, want), (v_opt, alpha, v, got, want)


@pytest.mark.parametrize(
    "loss_kw",
    [
        {"loss": "squared"},
        {"loss": "absolute"},
        {"loss": "pinball", "quantile": 0.8},
        {"loss": "linex", "linex_a": 0.5},
    ],
)
@pytest.mark.parametrize("lags", [0, 3])
@pytest.mark.parametrize("harvey_correction", [False, True])
def test_diebold_mariano_matches_oracle_across_losses_hln_t_and_alternatives(
    loss_kw, lags, harvey_correction
):
    """Extended ``diebold_mariano`` matches ``dieboldmariano.dm_test`` across
    squared, absolute, pinball, and linex losses, HLN correction, t reference,
    and one-sided alternatives."""
    df = _two_spec_frame(seed=37, n=220)
    ra = df["a"].struct.field("resid_y").to_numpy()
    rb = df["b"].struct.field("resid_y").to_numpy()
    y = np.zeros_like(ra)
    # dm_test computes loss(y, f_a) - loss(y, f_b); pass y=0, f=-r so y - f = r.
    fa, fb = -ra, -rb
    kind = loss_kw["loss"]

    def lf(u: float, v: float) -> float:
        e = u - v
        if kind == "squared":
            return e * e
        if kind == "absolute":
            return abs(e)
        if kind == "pinball":
            q = float(loss_kw["quantile"])
            return q * e if e >= 0.0 else (q - 1.0) * e
        a = float(loss_kw["linex_a"])
        return math.exp(a * e) - a * e - 1.0

    got_two = rp.eval.diebold_mariano(
        df,
        a="a",
        b="b",
        lags=lags,
        harvey_correction=harvey_correction,
        reference="t",
        alternative="two-sided",
        **loss_kw,
    )
    got_gt = rp.eval.diebold_mariano(
        df,
        a="a",
        b="b",
        lags=lags,
        harvey_correction=harvey_correction,
        reference="t",
        alternative="greater",
        **loss_kw,
    )
    got_lt = rp.eval.diebold_mariano(
        df,
        a="a",
        b="b",
        lags=lags,
        harvey_correction=harvey_correction,
        reference="t",
        alternative="less",
        **loss_kw,
    )
    # Note: dm_test sign is loss_a - loss_b, opposite to Rheon's loss_b - loss_a.
    want_stat, want_p2 = dm_test(
        y,
        fa,
        fb,
        loss=lf,
        h=lags + 1,
        harvey_correction=harvey_correction,
        variance_estimator="bartlett",
    )
    _, want_p_gt = dm_test(
        y,
        fa,
        fb,
        loss=lf,
        h=lags + 1,
        harvey_correction=harvey_correction,
        one_sided=True,
        variance_estimator="bartlett",
    )
    assert np.isclose(got_two["dm"][0], -want_stat, rtol=1e-11, atol=1e-11)
    # dieboldmariano's own pure-Python incomplete beta holds ~1e-10; scipy.stats.t
    # holds 1e-12.
    want_p2_scipy = float(2.0 * sp_stats.t.sf(abs(want_stat), df=len(ra) - 1))
    assert np.isclose(got_two["p_value"][0], want_p2_scipy, rtol=1e-12, atol=1e-12)
    assert np.isclose(got_two["p_value"][0], want_p2, rtol=1e-8, atol=1e-10)
    assert np.isclose(got_gt["p_value"][0], want_p_gt, rtol=1e-8, atol=1e-10)
    assert np.isclose(got_gt["p_value"][0] + got_lt["p_value"][0], 1.0, atol=1e-12)

    # Streaming LazyFrame matches DataFrame
    lazy_two = rp.eval.diebold_mariano(
        df.lazy(),
        a="a",
        b="b",
        lags=lags,
        harvey_correction=harvey_correction,
        reference="t",
        **loss_kw,
    )
    assert np.isclose(lazy_two["dm"][0], got_two["dm"][0], rtol=1e-11)
    assert np.isclose(lazy_two["p_value"][0], got_two["p_value"][0], rtol=1e-11)


def test_diebold_mariano_callable_loss_half_life_hln_and_refusals():
    """Callable loss works; ``harvey_correction=True`` works beside ``half_life``; illegal
    option combinations are refused."""
    df = _two_spec_frame(seed=51, n=200)
    built_in = rp.eval.diebold_mariano(df, a="a", b="b", loss="absolute")
    custom = rp.eval.diebold_mariano(df, a="a", b="b", loss=lambda e: e.abs())
    assert built_in.equals(custom)

    # half_life + harvey_correction=True works on both DataFrame and LazyFrame
    ew_df = rp.eval.diebold_mariano(
        df, a="a", b="b", lags=2, half_life=30.0, harvey_correction=True
    )
    ew_lf = rp.eval.diebold_mariano(
        df.lazy(), a="a", b="b", lags=2, half_life=30.0, harvey_correction=True
    ).collect()
    assert np.allclose(
        ew_df["diebold_mariano"].struct.field("dm_y").drop_nulls().to_numpy(),
        ew_lf["diebold_mariano"].struct.field("dm_y").drop_nulls().to_numpy(),
        rtol=1e-11,
    )

    with pytest.raises(ValueError, match="reference"):
        rp.eval.diebold_mariano(df, a="a", b="b", half_life=30.0, reference="t")
    with pytest.raises(ValueError, match="alternative"):
        rp.eval.diebold_mariano(df, a="a", b="b", half_life=30.0, alternative="greater")
    with pytest.raises(ValueError, match="quantile"):
        rp.eval.diebold_mariano(df, a="a", b="b", loss="pinball")
    with pytest.raises(ValueError, match="linex_a"):
        rp.eval.diebold_mariano(df, a="a", b="b", loss="linex")


@pytest.mark.parametrize("instrument_lags,lags", [(0, 0), (1, 3), (2, 5)])
def test_giacomini_white_matches_statsmodels_and_streams(instrument_lags, lags):
    """``rp.eval.giacomini_white`` matches ``statsmodels`` ``S_hac_simple`` to
    1e-12 in both DataFrame and streaming LazyFrame modes, supports extra
    instruments and ``half_life``, and enforces the 256 KiB cap."""
    df = _two_spec_frame(seed=67, n=260)
    got_df = rp.eval.giacomini_white(df, a="a", b="b", lags=lags, instrument_lags=instrument_lags)
    got_lf = rp.eval.giacomini_white(
        df.lazy(), a="a", b="b", lags=lags, instrument_lags=instrument_lags
    )
    assert got_df.equals(got_lf)

    ra = df["a"].struct.field("resid_y").to_numpy()
    rb = df["b"].struct.field("resid_y").to_numpy()
    d = rb * rb - ra * ra
    y = d[instrument_lags:]
    cols = [np.ones(len(y))] + [
        d[instrument_lags - j - 1 : len(d) - j - 1] for j in range(instrument_lags)
    ]
    H = np.column_stack(cols)
    Z = H * y[:, None]
    # At positive lags about the mean score, against Sun's scaled F.
    S = S_hac_simple(
        Z - (Z.mean(axis=0) if lags else 0.0), nlags=lags, weights_func=weights_bartlett
    )
    zs = Z.sum(axis=0)
    want_gw = float(zs @ np.linalg.solve(S, zs))
    q = H.shape[1]
    if lags:
        ratio = (lags + 1) / len(y)
        a = ratio * (1 + (q - 1) * 2 / 3)
        dof = max(math.ceil(1.5 / ratio), q) - q + 1
        want_p = float(sp_stats.f.sf(want_gw / (q * (math.exp(a) + 1 + a) / 2), q, dof))
    else:
        want_p = float(sp_stats.chi2.sf(want_gw, df=q))

    assert got_df["n"][0] == len(y)
    assert got_df["df"][0] == H.shape[1]
    assert np.isclose(got_df["gw"][0], want_gw, rtol=1e-12, atol=1e-12)
    assert np.isclose(got_df["p_value"][0], want_p, rtol=1e-12, atol=1e-12)

    # Extra instruments + half_life streaming
    ew_df = rp.eval.giacomini_white(
        df,
        a="a",
        b="b",
        lags=2,
        instrument_lags=1,
        instruments=["z_inst"],
        half_life=40.0,
        group="g",
    )
    ew_lf = rp.eval.giacomini_white(
        df.lazy(),
        a="a",
        b="b",
        lags=2,
        instrument_lags=1,
        instruments=["z_inst"],
        half_life=40.0,
        group="g",
    ).collect()
    assert ew_df.equals(ew_lf)

    # Cap refusal (256 KiB): q = 30, lags = 40 -> 8 * (41 * 900 + ...) > 262_144
    with pytest.raises(ValueError, match="262144.*set max_state_bytes to at least"):
        rp.eval.giacomini_white(df, a="a", b="b", lags=40, instrument_lags=29)
    # A written max_state_bytes holding the state takes it, one byte under
    # refuses naming the cap to raise (PLAN 700).
    from rheon.polars._eval_compare import _gw_state_bytes

    need = _gw_state_bytes(30, 40, 29, 1)
    kw = dict(a="a", b="b", lags=40, instrument_lags=29)
    assert rp.eval.giacomini_white(df, **kw, max_state_bytes=need).height > 0
    with pytest.raises(ValueError, match=f"raise max_state_bytes to at least {need}"):
        rp.eval.giacomini_white(df, **kw, max_state_bytes=need - 1)
    with pytest.raises(ValueError, match="max_state_bytes must be above 0"):
        rp.eval.giacomini_white(df, **kw, max_state_bytes=0)


def test_mean_seqtest_cm_eb_matches_mapie_and_betting_and_clip_refusal():
    """``rp.eval.mean_seqtest`` matches MAPIE's ``conjugate_mixture_empirical_bernstein_bound``
    to 1e-10 (with and without ``running_intersection``), supports ``method='betting'``,
    streams chunk-invariantly, and refuses out-of-bound values unless ``clip=True``."""
    rng = np.random.default_rng(89)
    n = 150
    bound = 2.0
    d = np.clip(0.25 + 0.4 * rng.normal(size=n), -bound, bound)
    r = (d / bound + 1.0) * 0.5
    df = pl.DataFrame({"d": d})

    for ri in (False, True):
        got_df = rp.eval.mean_seqtest(
            df,
            targets=["d"],
            bound=bound,
            method="cm_eb",
            alpha=0.05,
            v_opt=1.0,
            running_intersection=ri,
        )
        got_lf = rp.eval.mean_seqtest(
            df.lazy(),
            targets=["d"],
            bound=bound,
            method="cm_eb",
            alpha=0.05,
            v_opt=1.0,
            running_intersection=ri,
        ).collect()
        assert got_df.equals(got_lf)

        st = got_df["mean_seqtest"].struct.unnest()
        want_lo_r = conjugate_mixture_empirical_bernstein_bound(
            r, v_opt=1.0, alpha=0.05, bound_side="lower", running_intersection=ri
        )
        want_hi_r = conjugate_mixture_empirical_bernstein_bound(
            r, v_opt=1.0, alpha=0.05, bound_side="upper", running_intersection=ri
        )
        want_lo = bound * (2.0 * want_lo_r - 1.0)
        want_hi = bound * (2.0 * want_hi_r - 1.0)
        assert np.allclose(st["lower_d"].to_numpy(), want_lo, rtol=1e-10, atol=1e-10)
        assert np.allclose(st["upper_d"].to_numpy(), want_hi, rtol=1e-10, atol=1e-10)

    # Betting e-process in compare mode + LazyFrame invariance
    cmp_df = _two_spec_frame(seed=93, n=120)
    b_df = rp.eval.mean_seqtest(
        cmp_df, a="a", b="b", bound=10.0, method="betting", clip=True, group="g"
    )
    b_lf = rp.eval.mean_seqtest(
        cmp_df.lazy(), a="a", b="b", bound=10.0, method="betting", clip=True, group="g"
    ).collect()
    assert b_df.equals(b_lf)
    assert set(b_df["mean_seqtest"].struct.fields) == {
        "log_e_a_y",
        "log_e_b_y",
        "mean_y",
        "reject_y",
        "n_y",
    }

    # Out-of-bound refusal when clip=False
    bad = pl.DataFrame({"d": [0.1, 2.5, -0.2]})
    with pytest.raises(rp.RefusedValueError, match="bound"):
        rp.eval.mean_seqtest(bad, targets=["d"], bound=2.0, clip=False)
    clipped = rp.eval.mean_seqtest(bad, targets=["d"], bound=2.0, clip=True)
    assert clipped["mean_seqtest"].struct.field("n_d").to_list() == [1, 2, 3]


def test_giacomini_white_gates_on_its_variances_size_and_refuses_an_unreachable_one():
    """With ``half_life`` the gates read the size of the variance's sum,
    ``(Σw²)² / Σw⁴``, whose supremum is ``(1 + λ²) / (1 - λ²)``: ``n_var >=
    min_samples``, ``n_var >= q`` and ``n_var / (lags + 1) >= max(q + 1,
    4)``. A ``half_life`` whose supremum never reaches them is refused at the
    call, as ``diebold_mariano``'s is, where the statistic was null on every
    row."""
    df = _two_spec_frame(seed=101, n=300)
    # half_life=3.0 -> supremum ~ 4.33: with q=2, read at lags=0 & min_samples=1.
    ok = rp.eval.giacomini_white(
        df, a="a", b="b", lags=0, instrument_lags=1, half_life=3.0, min_samples=1
    )
    assert ok["giacomini_white"].struct.field("gw_y").drop_nulls().len() > 0
    # Each of the three gates out of reach: 1.67 rows at half_life=1 below
    # 4; lags=2 asks 12 of 4.33; min_samples=15 asks 15.
    for kw in (
        {"lags": 0, "instrument_lags": 0, "half_life": 1.0, "min_samples": 1},
        {"lags": 2, "instrument_lags": 1, "half_life": 3.0, "min_samples": 1},
        {"lags": 0, "instrument_lags": 1, "half_life": 3.0, "min_samples": 15},
    ):
        with pytest.raises(ValueError, match="can never be read") as err:
            rp.eval.giacomini_white(df, a="a", b="b", **kw)
        least = float(str(err.value).split("half_life to at least ")[1].split(",")[0])
        # The half-life it names is read.
        named = rp.eval.giacomini_white(
            _two_spec_frame(seed=101, n=600), a="a", b="b", **{**kw, "half_life": least}
        )
        assert named["giacomini_white"].struct.field("gw_y").drop_nulls().len() > 0, kw
    # The default min_samples=30 asks a half-life of about 20.8 rows.
    with pytest.raises(ValueError, match="at least 20.8"):
        rp.eval.giacomini_white(df, a="a", b="b", instrument_lags=0, half_life=5.0)

    # Unweighted with q=5 (instrument_lags=4), lags=2 -> requires df_NW = n/3 >= 6 -> n >= 18.
    short = _two_spec_frame(seed=102, n=19)  # 19 - 4 = 15 complete observations (< 18)
    gw_short = rp.eval.giacomini_white(
        short, a="a", b="b", lags=2, instrument_lags=4, min_samples=1
    )
    assert gw_short["n"][0] == 15 and gw_short["gw"][0] is None
    long_df = _two_spec_frame(seed=102, n=25)  # 25 - 4 = 21 complete observations (>= 18)
    gw_long = rp.eval.giacomini_white(
        long_df, a="a", b="b", lags=2, instrument_lags=4, min_samples=1
    )
    assert gw_long["n"][0] == 21 and gw_long["gw"][0] is not None


def _gw_longhand(z: np.ndarray, lam: float, lags: int, min_samples: int) -> list[float | None]:
    """Giacomini and White's statistic under weights ``ω_t = λ^age``, from
    its definition: the weighted sum ``S = Σ ω_t z_t`` has variance ``V =
    Σ_l k_l Σ_t ω_t ω_{t-l} (z_t z_{t-l}' + z_{t-l} z_t')`` (``k_0 = 1/2``,
    Bartlett's ``k_l = 1 - l/(L+1)``), and the statistic is ``S' V⁻¹ S``,
    read where the variance's own size ``(Σω²)² / Σω⁴`` passes the gates.
    Solved by numpy's LU, not a Cholesky."""
    n, q = z.shape
    out: list[float | None] = []
    for m in range(1, n + 1):
        w = lam ** np.arange(m - 1, -1, -1.0)
        zm = z[:m]
        s = w @ zm
        v = (zm * (w * w)[:, None]).T @ zm
        for lag in range(1, lags + 1):
            if m <= lag:
                break
            ww = w[lag:] * w[:-lag]
            g = (zm[lag:] * ww[:, None]).T @ zm[:-lag]
            v += (1.0 - lag / (lags + 1.0)) * (g + g.T)
        n_var = (w * w).sum() ** 2 / (w**4).sum()
        live = n_var >= min_samples and n_var >= q and n_var / (lags + 1) >= max(q + 1, 4)
        out.append(float(s @ np.linalg.solve(v, s)) if live else None)
    return out


def test_giacomini_white_under_half_life_is_its_definition_written_out():
    """Under ``half_life`` the statistic is the weighted sum's Wald form,
    its variance summed at ``ω_t ω_{t-l}`` -- the variance of a weighted sum
    is ``Σ ω² Var`` -- and gated on that variance's size, as
    ``diebold_mariano``'s is (review 2026-12-05, THY-24). The form before
    averaged ``z z'`` at ``ω``, which holds only where the variance is the
    same across the kernel."""
    df = _two_spec_frame(seed=71, n=300)
    hl, lags, il = 30.0, 2, 1
    res = rp.eval.giacomini_white(
        df,
        a="a",
        b="b",
        lags=lags,
        instrument_lags=il,
        instruments=["z_inst"],
        half_life=hl,
        min_samples=5,
    )
    got = res["giacomini_white"].struct.field("gw_y").to_list()
    ra = df["a"].struct.field("resid_y").to_numpy()
    rb = df["b"].struct.field("resid_y").to_numpy()
    d = rb * rb - ra * ra
    zi = df["z_inst"].to_numpy()
    z = np.column_stack([d[il:], d[:-il] * d[il:], zi[il:] * d[il:]])
    want = _gw_longhand(z, 0.5 ** (1.0 / hl), lags, 5)
    assert got[:il] == [None] * il
    read = 0
    for t, (g, w) in enumerate(zip(got[il:], want, strict=True)):
        assert (g is None) == (w is None), (t, g, w)
        if w is not None:
            assert g is not None and math.isclose(g, w, rel_tol=1e-9), (t, g, w)
            read += 1
    assert read > 200


@pytest.mark.extended(reason="a size simulation of 12,000 streams, several seconds")
def test_giacomini_white_holds_its_size_around_a_variance_break():
    """A true null, ``E[d] = 0``, whose spread triples over the last half of
    a half-life: at a nominal 5% the form that averaged ``z z'`` at ``ω``
    rejected 10.7% of 20,000 streams (11.1% with a lagged instrument), as
    it reads the recent rows' variance at the kernel's average. Summed at
    ``ω²`` the same 20,000 reject 4.4% (2.0%), and 4.9% and 3.9% at a
    constant spread. Here 2,000 streams a case: none over-rejects, and with
    no lagged instrument each is at 5% within its sampling error; a lagged
    instrument's product of two differentials leans conservative."""
    rng = np.random.default_rng(642)
    hl, streams = 20.0, 2000
    n = int(20 * hl)

    def rate(sd: np.ndarray, il: int) -> float:
        d = (rng.standard_normal((streams, n)) * sd[None, :]).ravel()
        df = pl.DataFrame(
            {
                "g": np.repeat(np.arange(streams), n),
                "a": pl.DataFrame({"resid_y": np.sqrt(np.maximum(-d, 0.0))}).to_struct("a"),
                "b": pl.DataFrame({"resid_y": np.sqrt(np.maximum(d, 0.0))}).to_struct("b"),
            }
        )
        out = rp.eval.giacomini_white(
            df, a="a", b="b", group="g", instrument_lags=il, half_life=hl, min_samples=5
        )
        last = (
            out.group_by("g")
            .agg(pl.col("giacomini_white").struct.field("gw_y").last())["gw_y"]
            .to_numpy()
        )
        return float(np.mean(last > sp_stats.chi2.ppf(0.95, 1 + il)))

    edge = np.arange(n) >= n - int(hl / 2)
    for il in (0, 1):
        for sd in (np.ones(n), np.where(edge, 3.0, 1.0), np.where(edge, 1.0 / 3.0, 1.0)):
            got = rate(sd, il)
            assert got <= 0.075, (il, sd[-1], got)
            assert il == 1 or got >= 0.03, (il, sd[-1], got)


def test_giacomini_white_lags_its_instruments_by_the_horizon():
    """Review 584, P7-2: under a target that looks ``h`` rows ahead the newest
    differential known at a row is ``d_{t-h}``; lagged from 1 the default
    instrument rejected an exact null on every stream at ``h = 5``. With
    ``horizon=h`` the test holds its level (two sides: ``h = 1`` and 5)."""
    rng = np.random.default_rng(584)
    n, streams, delta = 600, 120, 0.3

    def reject_rate(h: int, horizon: int, lags: int) -> float:
        hits = 0
        for _ in range(streams):
            e = rng.standard_normal(n + h)
            y = np.convolve(e, np.ones(h), mode="valid")[1 : n + 1]
            df = pl.DataFrame(
                {
                    "y": y,
                    "a": pl.DataFrame({"resid_y": y - delta}).to_struct("a"),
                    "b": pl.DataFrame({"resid_y": y + delta}).to_struct("b"),
                }
            )
            res = rp.eval.giacomini_white(df, a="a", b="b", lags=lags, horizon=horizon)
            hits += int(res["p_value"][0] < 0.05)
        return hits / streams

    assert reject_rate(1, 1, 0) < 0.15
    assert reject_rate(5, 1, 4) > 0.8
    assert reject_rate(5, 5, 4) < 0.2
    with pytest.raises(ValueError, match="horizon must be at least 1"):
        rp.eval.giacomini_white(
            pl.DataFrame(
                {
                    "a": pl.DataFrame({"resid_y": [0.0]}).to_struct("a"),
                    "b": pl.DataFrame({"resid_y": [0.0]}).to_struct("b"),
                }
            ),
            a="a",
            b="b",
            horizon=0,
        )


def test_a_nan_group_key_is_one_key_across_batches():
    """Review 584, P7-13: a NaN key is one key, as Polars' ``group_by``
    reads it: ``giacomini_white`` read one state a NaN row, so its rows'
    statistic stayed null."""
    rng = np.random.default_rng(13)
    n = 400
    d = rng.standard_normal(n)
    df = pl.DataFrame(
        {
            "g": [float("nan")] * n,
            "a": pl.DataFrame({"resid_y": d}).to_struct("a"),
            "b": pl.DataFrame({"resid_y": d + 0.1 * rng.standard_normal(n)}).to_struct("b"),
        }
    )
    res = rp.eval.giacomini_white(df, a="a", b="b", group="g", half_life=50.0)
    assert res["giacomini_white"].struct.field("gw_y").drop_nulls().len() > 0
    summary = rp.eval.giacomini_white(df.lazy(), a="a", b="b", group="g")
    assert summary.height == 1, summary


def test_giacomini_white_grouped_streaming_chunk_invariance_and_edge_cases(monkeypatch):
    """Multi-group streaming ``giacomini_white`` is bit-exact across arbitrary chunk
    sizes in both per-row and summary modes, handles late-arriving groups, null/NaN
    residuals and instruments, singular constant groups, multiple targets, and
    composite/null/Categorical/Enum keys."""
    rng = np.random.default_rng(664)
    n = 360
    ra_y = 0.8 * rng.standard_normal(n)
    rb_y = 1.1 * rng.standard_normal(n) + 0.1
    ra_z = np.full(n, np.nan)
    rb_z = rng.standard_normal(n)
    z0 = rng.standard_normal(n)
    z1 = rng.standard_normal(n)
    # Groups: g0 and None throughout, g_late only in second half, const zero diff, all_nan group
    g = np.array(["g0"] * n, dtype=object)
    g[1::3] = None
    g[n // 2 :: 4] = "g_late"
    g[:45:5] = "all_nan"
    g[-60::2] = "const"

    # Inject NaNs in residuals & instruments, all-NaN for "all_nan", constant 0 diff for "const"
    ra_y[g == "all_nan"] = np.nan
    ra_y[g == "const"] = 1.0
    rb_y[g == "const"] = 1.0
    z0[7::29] = np.nan
    z1[11::37] = np.inf

    df = pl.DataFrame(
        {
            "g": pl.Series("g", g.tolist(), dtype=pl.String),
            "g2": pl.Series("g2", [i % 2 for i in range(n)], dtype=pl.Int64),
            "z0": z0,
            "z1": z1,
            "a": pl.DataFrame({"resid_y": ra_y, "resid_z": ra_z}).to_struct("a"),
            "b": pl.DataFrame({"resid_y": rb_y, "resid_z": rb_z}).to_struct("b"),
        }
    )

    kw = dict(
        a="a",
        b="b",
        lags=3,
        instrument_lags=2,
        horizon=2,
        instruments=["z0", "z1"],
        group=["g", "g2"],
        min_samples=8,
    )
    whole_pr = rp.eval.giacomini_white(df, half_life=60.0, **kw)
    whole_sum = rp.eval.giacomini_white(df, **kw)

    # all_nan group must not appear in summary; const group appears with gw=None; resid_z absent
    assert "all_nan" not in whole_sum["g"].to_list()
    assert set(whole_sum["target"].to_list()) == {"y"}
    const_rows = whole_sum.filter(pl.col("g") == "const")
    assert const_rows.height > 0 and const_rows["gw"].null_count() == const_rows.height

    # Exact bit-identity across chunk sizes 1, 7, 37, 1000
    for chunk_sz in (1, 7, 37, 1000):
        monkeypatch.setattr(rp.eval, "_chunk_rows", lambda cs=chunk_sz: cs)
        got_pr = rp.eval.giacomini_white(df.lazy(), half_life=60.0, **kw).collect()
        got_sum = rp.eval.giacomini_white(df.lazy(), **kw)
        assert got_pr.equals(whole_pr), f"per-row chunk_sz={chunk_sz}"
        assert got_sum.equals(whole_sum), f"summary chunk_sz={chunk_sz}"

    # Verify Categorical, Enum, and Float64 (-0.0 / +0.0 / NaN) group keys across chunks
    monkeypatch.setattr(rp.eval, "_chunk_rows", lambda: 23)
    for dt in (pl.Categorical, pl.Enum(["g0", "g_late", "all_nan", "const"])):
        df_dt = df.with_columns(pl.col("g").cast(dt))
        pr_df = rp.eval.giacomini_white(
            df_dt, a="a", b="b", group="g", half_life=50.0, min_samples=8
        )
        pr_lf = rp.eval.giacomini_white(
            df_dt.lazy(), a="a", b="b", group="g", half_life=50.0, min_samples=8
        ).collect()
        assert pr_df.equals(pr_lf), dt
        sm_df = rp.eval.giacomini_white(df_dt, a="a", b="b", group="g", min_samples=8)
        sm_lf = rp.eval.giacomini_white(df_dt.lazy(), a="a", b="b", group="g", min_samples=8)
        assert sm_df.schema["g"] == dt and sm_df.equals(sm_lf), dt

    # -0.0 and +0.0 float keys coalesce across chunks into a single group
    df_zero = pl.DataFrame(
        {
            "g": pl.Series([-0.0] * 60 + [0.0] * 60, dtype=pl.Float64),
            "a": pl.DataFrame({"resid_y": rng.standard_normal(120)}).to_struct("a"),
            "b": pl.DataFrame({"resid_y": rng.standard_normal(120)}).to_struct("b"),
        }
    )
    z_sum = rp.eval.giacomini_white(df_zero.lazy(), a="a", b="b", group="g", min_samples=5)
    assert z_sum.height == 1 and z_sum["n"][0] == 119

    # Empty DataFrame and LazyFrame preserve schema cleanly in both modes
    empty = df.head(0)
    assert rp.eval.giacomini_white(empty, half_life=50.0, **kw).height == 0
    assert rp.eval.giacomini_white(empty.lazy(), half_life=50.0, **kw).collect().height == 0
    assert rp.eval.giacomini_white(empty, **kw).height == 0
    assert rp.eval.giacomini_white(empty.lazy(), **kw).height == 0
    empty_nogrp = rp.eval.giacomini_white(empty, a="a", b="b")
    assert empty_nogrp["n"].to_list() == [0, 0] and empty_nogrp["gw"].null_count() == 2
