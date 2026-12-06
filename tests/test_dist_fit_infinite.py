"""``dist_fit``'s ``infinite`` reason, through the bank: a value of a fit
that reports but is past the float range is null, the row's other values
report, and ``withheld_reason_<t>`` is ``infinite`` exactly then, so such a
value is told from a fit withheld. Each way a family reaches it is held on
both sides: the t's shortfall at ``df`` 1 (where the tail has no mean, so
``E[y | y <= q]`` is minus infinity) and just above 1, on a stream whose own
maximum holds the tail at that bound and which the fit has converged on; a quantile at a level
so near 0 that it overflows, and one nearer the middle; the normal's and the
GED's log score so far out that ``z**2`` or ``|z|**nu`` passes the largest
double, and nearer. Then what the bank owes every model: chunk invariance, a
save mid-stream, and rows of weight 0.
"""

from __future__ import annotations

import io
import math

import numpy as np
import polars as pl
from scipy import integrate, optimize, stats

from rheon import polars as rp

TIER = "essential"

NAMES = ("loc", "scale", "df", "q0.05", "es0.05", "pit", "log_score")
CHI2_95_2 = 5.991464547107979  # scipy.stats.chi2.ppf(0.95, 2)


def _past_cauchy(n: int, seed: int) -> np.ndarray:
    """A symmetric tail far heavier than Cauchy's (``|y|`` Pareto of index
    1/2): the t's fit holds its tail at its bound, ``df = 1``. So far past
    the family, its scale converges slowly from the moment start, which the
    data's variance throws far out: without decay the fit is not converged
    on 3,000 rows (scipy's likelihood ratio, 33 against a bound of 6), so a
    stream of it is read under a half-life, which forgets the start."""
    u = np.random.default_rng(seed).uniform(size=n)
    lo = 2.0 * np.minimum(u, 1.0 - u)
    return np.sign(u - 0.5) * (1.0 / lo**2 - 1.0)


def _t(n: int, seed: int, df: float, scale: float = 1.0) -> np.ndarray:
    return scale * np.random.default_rng(seed).standard_t(df, n)


def _past_cauchy_near(n: int, seed: int) -> np.ndarray:
    """Student's t of 0.9 degrees of freedom: a tail just past Cauchy's, so
    the likelihood's maximum holds the fit's tail at its bound, ``df = 1``,
    and near enough the family that the fit converges there without decay."""
    return _t(n, seed, 0.9)


def _t_gain_at_the_tails_bound(y: np.ndarray, loc: float, scale: float) -> tuple[float, float]:
    """scipy's maximum of the t's likelihood of ``y`` over ``(loc, ln scale,
    η = 1/df)`` with ``df >= 1``, the fit's reach, from the fit ``(loc,
    scale, df = 1)``: its ``η``, and twice the log likelihood it gains."""

    def neg(p: np.ndarray) -> float:
        return -float(np.sum(stats.t.logpdf(y, 1.0 / p[2], loc=p[0], scale=math.exp(p[1]))))

    start = np.array([loc, math.log(scale), 1.0])
    bounds = [(None, None), (None, None), (1e-6, 1.0)]
    res = optimize.minimize(neg, start, method="L-BFGS-B", bounds=bounds)
    res = optimize.minimize(
        neg, res.x, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-15, "gtol": 1e-12}
    )
    return float(res.x[2]), 2.0 * (neg(start) - float(res.fun))


def _spec(family: str = "t", **kw) -> dict:
    return rp.spec.dist_fit(
        "m",
        targets=["y"],
        family=family,  # type: ignore[arg-type]
        quantiles=kw.pop("quantiles", [0.05]),
        es_levels=kw.pop("es_levels", [0.05]),
        half_life=kw.pop("half_life", float("inf")),
        **kw,
    )


def _out(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df).unnest("m")


def _reported_but_null(out: pl.DataFrame, field: str) -> pl.Series:
    """Rows whose fit reports with its shape (``df_y`` is a number, which no
    reason but ``infinite`` leaves) and whose ``field`` is null."""
    return out["df_y"].is_not_null() & out[field].is_null()


def test_the_t_shortfall_is_infinite_at_df_1_and_a_number_above_it():
    y = _past_cauchy_near(6000, 1)
    out = _out(_spec(), pl.DataFrame({"y": y}))
    reason = out["withheld_reason_y"].cast(pl.String)
    named = (reason == "infinite").fill_null(False)
    assert named.sum() > 100
    # The stream is one the fit has converged on with its tail at the
    # bound: at the last row named, scipy's maximum of the rows before it
    # holds the tail at df 1 too, and gains under the noise bound of the
    # two coordinates left free.
    i = int(np.flatnonzero(named.to_numpy())[-1])
    last = out.row(i, named=True)
    eta, gain = _t_gain_at_the_tails_bound(y[:i], last["loc_y"], last["scale_y"])
    assert eta == 1.0, eta
    assert gain < CHI2_95_2, gain
    # Exactly the rows whose fit reports and whose shortfall is null.
    assert named.equals(_reported_but_null(out, "es0.05_y"))
    rows = out.filter(named)
    assert (rows["df_y"] == 1.0).all()
    for f in ("loc_y", "scale_y", "df_y", "q0.05_y", "pit_y", "log_score_y"):
        assert rows[f].is_not_null().all(), f
    # The shortfall at df 1 diverges: scipy's density integrated from -m to
    # the quantile, on a log scale of |y|, falls by ln(1000)/pi with each
    # thousandfold of m, without bound.
    q = stats.t.ppf(0.05, 1.0)
    part = [
        integrate.quad(
            lambda u: -np.exp(2.0 * u) * stats.t.pdf(-np.exp(u), 1.0),
            np.log(-q),
            np.log(m),
            limit=200,
        )[0]
        for m in (1e3, 1e6, 1e9, 1e12)
    ]
    np.testing.assert_allclose(np.diff(part), -np.log(1e3) / np.pi, rtol=1e-6)

    out = _out(_spec(), pl.DataFrame({"y": _t(3000, 2, 1.25)}))
    reason = out["withheld_reason_y"].cast(pl.String)
    assert not (reason == "infinite").any()
    rows = out.filter(reason.is_null())
    assert rows.height > 100
    assert (rows["df_y"] > 1.0).all()
    assert 1.0 < rows["df_y"][-1] < 1.5
    for f in [f"{n}_y" for n in NAMES]:
        assert rows[f].is_not_null().all(), f


def test_a_quantile_past_the_float_range_is_infinite_and_one_inside_it_is_not():
    df = pl.DataFrame({"y": _t(3000, 2, 1.25)})
    for level, named in ((1e-300, True), (1e-100, False)):
        spec = _spec(quantiles=[level, 0.5], es_levels=[])
        out = _out(spec, df)
        q = next(f for f in rp.spec.output_fields(spec) if f.startswith("q") and "0.5" not in f)
        reason = out["withheld_reason_y"].cast(pl.String)
        named_rows = (reason == "infinite").fill_null(False)
        assert named_rows.equals(_reported_but_null(out, q)), level
        assert ((reason == "infinite").sum() > 100) == named, level
        assert out.filter(out["df_y"].is_not_null())["q0.5_y"].is_not_null().all()


def test_the_normals_and_the_geds_log_score_far_out_are_infinite_and_nearer_are_not():
    rng = np.random.default_rng(3)
    cases = {
        "normal": 1e-60 * rng.standard_normal(500),
        "ged": 1e-60 * stats.gennorm.rvs(4.0, size=4000, random_state=rng),
    }
    for family, y in cases.items():
        probe = [1e100, -1e100, 1e-35, 0.0]
        spec = _spec(family, half_life=float("inf"))
        # Every probe row is read from the fit before it; a far row learned
        # moves the next row's fit, so each probe is read on its own.
        last = []
        for p in probe:
            out = _out(spec, pl.DataFrame({"y": np.append(y, p)}))
            last.append(out.row(-1, named=True))
        reasons = [r["withheld_reason_y"] for r in last]
        assert reasons == ["infinite", "infinite", None, None], (family, reasons)
        for r in last:
            assert r["loc_y"] is not None and r["pit_y"] is not None, family
            assert (r["log_score_y"] is None) == (r["withheld_reason_y"] == "infinite"), family


def test_chunk_invariance_and_a_save_to_the_bit():
    # Under a half-life of 500 on the clock each group sees a few hundred
    # rows a half-life, and its fit converges only once the decay has
    # forgotten the moment start (see `_past_cauchy`): at half this length
    # neither group's fit had, and nothing was named.
    rng = np.random.default_rng(4)
    n = 3000
    df = pl.DataFrame(
        {
            "t": np.cumsum(rng.exponential(1.0, n)),
            "g": np.where(np.arange(n) % 3 == 0, "a", "b"),
            "y": _past_cauchy(n, 5),
            "w": np.where(rng.uniform(size=n) < 0.1, 0.0, rng.uniform(0.5, 2.0, n)),
        }
    )
    s = _spec(group="g", weight="w", clock="t", gap_cap=5.0, half_life=500.0)
    one = rp.ModelBank([s]).fit_predict(df)
    reasons = one.unnest("m")["withheld_reason_y"].cast(pl.String)
    assert (reasons == "infinite").sum() > 30
    for size in (1, 37, 500):
        bank = rp.ModelBank([s])
        many = pl.concat([bank.fit_predict(df.slice(i, size)) for i in range(0, n, size)])
        assert one.equals(many, null_equal=True), size
    for cut in (1, 40, 700):
        a = rp.ModelBank([s])
        a.fit_predict(df.slice(0, cut))
        buf = io.BytesIO()
        a.save(buf)
        b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
        rest = df.slice(cut)
        assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut


def test_a_zero_weight_row_names_infinite_and_learns_nothing():
    rng = np.random.default_rng(6)
    n = 4000
    df = pl.DataFrame(
        {
            "y": _past_cauchy_near(n, 7),
            "w": np.where(rng.uniform(size=n) < 0.1, 0.0, rng.uniform(0.5, 2.0, n)),
        }
    )
    s = _spec(weight="w")
    full = _out(s, df)
    keep = pl.Series((df["w"] > 0).to_numpy())
    thin = _out(s, df.filter(keep))
    for f in [*(f"{n}_y" for n in NAMES), "withheld_reason_y"]:
        assert full[f].filter(keep).equals(thin[f], null_equal=True), f
    zero = full.filter(~keep)["withheld_reason_y"].cast(pl.String)
    assert (zero == "infinite").sum() > 0, "such a row is still read and named"


def test_every_family_names_only_its_own_reasons():
    """A target's reason is a ``Categorical``, as every reason column is: one
    dtype whatever names a family's list holds. Each family names only
    reasons of its own list: the normal's four, the others' seven, ``infinite``
    among them."""
    df = pl.DataFrame({"y": _t(200, 8, 5.0)})
    shared = {"no_weight", "min_weight", "degenerate_variance", "infinite"}
    for family in ("normal", "t", "skewt", "ged", "johnsonsu", "nig"):
        out = rp.ModelBank([_spec(family)]).fit_predict(df)
        reasons = out["m"].struct.field("withheld_reason_y")
        assert reasons.dtype == pl.Categorical, family
        allowed = (
            shared
            if family == "normal"
            else shared | {"not_converged", "shape_unidentified", "level_not_converged"}
        )
        seen = set(reasons.drop_nulls().cast(pl.String).to_list())
        assert seen <= allowed, (family, seen)
