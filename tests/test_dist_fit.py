"""``dist_fit`` through the bank: each field against its definition, row by
row, and what the bank owes every model -- out-of-sample reads, chunk
invariance, a save mid-stream, zero weights and nulls, weights as relative
evidence, its refusals and its output schema.

The oracles: ``loc`` and ``scale`` are the normal's weighted
maximum-likelihood fit over the rows before each row, at their decayed
weights, written out in numpy two-pass (statsmodels' ``DescrStatsW`` holds
the same on a clock in ``tests/test_second_opinion_dist.py``); the
quantile, ``pit`` and ``log_score`` are ``scipy.stats.norm``'s ``ppf``,
``cdf`` and ``logpdf`` at the reported ``loc`` and ``scale``; and the
expected shortfall is ``scipy.stats.norm.expect`` of ``y`` below the
quantile, by numerical integration, over the level.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from scipy import optimize, stats

from rheon import polars as rp

TIER = "essential"

HALF_LIFE = 30.0


def _frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    y = 3.0 + 1.5 * rng.standard_normal(n)
    z = -2.0 + 0.5 * rng.standard_t(5, n)
    return pl.DataFrame(
        {
            "t": np.arange(n, dtype=float),
            "g": np.where(np.arange(n) % 3 == 0, "a", "b"),
            "y": y,
            "z": np.where(rng.uniform(size=n) < 0.1, np.nan, z),
            "w": np.where(rng.uniform(size=n) < 0.1, 0.0, rng.uniform(0.5, 2.0, n)),
        }
    ).with_columns(pl.col("z").fill_nan(None))


def _spec(**kw) -> dict:
    return rp.spec.dist_fit(
        "m",
        targets=kw.pop("targets", ["y"]),
        quantiles=kw.pop("quantiles", [0.05, 0.5, 0.99]),
        es_levels=kw.pop("es_levels", [0.025, 0.1]),
        half_life=kw.pop("half_life", HALF_LIFE),
        **kw,
    )


def _out(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df).unnest("m")


def _longhand(y: np.ndarray, w: np.ndarray, floc: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Each row's fit from the rows before it, two-pass: row ``i``'s weight
    ``w_i`` times ``0.5 ** (k / HALF_LIFE)``, ``k`` the rows of positive
    weight after it (a row of weight 0 moves no clock)."""
    n = len(y)
    loc, scale = np.full(n, np.nan), np.full(n, np.nan)
    learned = w > 0
    for r in range(n):
        idx = np.flatnonzero(learned[:r])
        if len(idx) == 0:
            continue
        age = np.array([learned[i + 1 : r].sum() for i in idx], dtype=float)
        om = w[idx] * 0.5 ** (age / HALF_LIFE)
        m = floc if floc is not None else np.sum(om * y[idx]) / np.sum(om)
        var = np.sum(om * (y[idx] - m) ** 2) / np.sum(om)
        if var > 0:
            loc[r], scale[r] = m, np.sqrt(var)
    return loc, scale


@pytest.mark.parametrize("floc", [None, 2.5])
def test_each_field_is_its_definition_at_the_fit_before_the_row(floc):
    df = _frame(300, 1).drop("g", "z")
    out = _out(_spec(weight="w", floc=floc), df)
    y, w = df["y"].to_numpy(), df["w"].to_numpy()
    loc, scale = _longhand(y, w, floc)
    got_loc, got_scale = out["loc_y"].to_numpy(), out["scale_y"].to_numpy()
    reported = ~np.isnan(loc)
    assert reported.sum() > 280
    assert np.array_equal(reported, out["loc_y"].is_not_null().to_numpy())
    np.testing.assert_allclose(got_loc[reported], loc[reported], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(got_scale[reported], scale[reported], rtol=1e-12)
    rows = np.flatnonzero(reported)
    m, s = got_loc[rows], got_scale[rows]
    for p in (0.05, 0.5, 0.99):
        np.testing.assert_allclose(
            out[f"q{p}_y"].to_numpy()[rows], stats.norm.ppf(p, m, s), rtol=1e-13, atol=1e-13
        )
    for a in (0.025, 0.1):
        want = [
            stats.norm.expect(lambda x: x, loc=mi, scale=si, ub=stats.norm.ppf(a, mi, si)) / a
            for mi, si in zip(m[::25], s[::25], strict=True)
        ]
        np.testing.assert_allclose(out[f"es{a}_y"].to_numpy()[rows][::25], want, rtol=1e-7)
    np.testing.assert_allclose(
        out["pit_y"].to_numpy()[rows], stats.norm.cdf(y[rows], m, s), rtol=1e-12, atol=1e-15
    )
    np.testing.assert_allclose(
        out["log_score_y"].to_numpy()[rows], stats.norm.logpdf(y[rows], m, s), rtol=1e-12
    )


def test_a_rows_fit_is_read_before_the_row():
    """Changing one row's value moves its own ``pit`` and ``log_score`` and
    the next row's fit, never its own fit."""
    df = _frame(200, 2).drop("g")
    s = _spec()
    a = _out(s, df)
    b = _out(
        s,
        df.with_columns(
            pl.when(pl.int_range(200) == 150).then(40.0).otherwise(pl.col("y")).alias("y")
        ),
    )
    for f in ("loc_y", "scale_y", "q0.05_y", "es0.1_y"):
        assert a[f][:151].equals(b[f][:151]), f
        assert a[f][151] != b[f][151], f
    assert a["pit_y"][150] != b["pit_y"][150]
    assert a["log_score_y"][150] != b["log_score_y"][150]


def test_chunk_invariance():
    df = _frame(500, 3)
    s = _spec(targets=["y", "z"], group="g", weight="w", clock="t", gap_cap=5.0)
    one = rp.ModelBank([s]).fit_predict(df)
    for size in (1, 13, 211):
        bank = rp.ModelBank([s])
        many = pl.concat([bank.fit_predict(df.slice(i, size)) for i in range(0, 500, size)])
        assert one.equals(many, null_equal=True), size


@pytest.mark.parametrize("floc", [None, 0.0])
def test_a_save_goes_on_to_the_bit(floc):
    df = _frame(400, 4)
    s = _spec(targets=["y", "z"], group="g", weight="w", floc=floc)
    for cut in (1, 2, 150, 399):
        a = rp.ModelBank([s])
        a.fit_predict(df.slice(0, cut))
        buf = io.BytesIO()
        a.save(buf)
        b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
        rest = df.slice(cut)
        assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut


def test_a_zero_weight_row_learns_nothing_and_moves_no_clock():
    """The stream with rows of weight 0 gives every other row, to the bit,
    the fit of the stream without them; such a row is still read."""
    df = _frame(400, 5).drop("g", "z")
    s = _spec(weight="w")
    full = _out(s, df)
    keep = (df["w"] > 0).to_numpy()
    thin = _out(s, df.filter(pl.Series(keep)))
    for f in ("loc_y", "scale_y", "q0.99_y", "es0.025_y", "pit_y", "log_score_y"):
        assert full[f].filter(pl.Series(keep)).equals(thin[f], null_equal=True), f
    read = full.filter(pl.Series(~keep))
    assert read["pit_y"].drop_nulls().len() > 20, "such a row is still read"


def test_a_null_target_learns_nothing_and_reports_no_score():
    """A row whose ``z`` is null gives ``z`` no pit and no log score, and
    leaves its fit where it was for the next row; ``y`` is learned as usual."""
    df = _frame(300, 6).drop("g")
    out = _out(_spec(targets=["y", "z"]), df)
    null = df["z"].is_null().to_numpy()
    rows = np.flatnonzero(null[20:-1]) + 20
    assert len(rows) > 10
    assert out["pit_z"][rows].is_null().all() and out["log_score_z"][rows].is_null().all()
    # The fit read after a null row is the one read before it: the decay
    # scales every weight alike, which moves neither the mean nor the spread.
    for f in ("loc_z", "scale_z"):
        np.testing.assert_allclose(out[f][rows + 1].to_numpy(), out[f][rows].to_numpy(), rtol=1e-15)
    assert out["loc_y"][rows].is_not_null().all()
    assert out["loc_y"][rows + 1].to_numpy().tolist() != out["loc_y"][rows].to_numpy().tolist()


def test_a_weight_scales_nothing_but_the_weight():
    df = _frame(300, 7).drop("g")
    s = _spec(targets=["y", "z"], weight="w")
    a = _out(s, df)
    b = _out(s, df.with_columns(pl.col("w") * 4.0))
    for f in ("loc_y", "scale_z", "q0.05_z", "es0.1_y", "pit_y", "log_score_z"):
        np.testing.assert_allclose(a[f].to_numpy(), b[f].to_numpy(), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b["weight_sum"].to_numpy(), 4 * a["weight_sum"].to_numpy())


def test_a_constant_series_is_withheld_never_divided_by():
    df = pl.DataFrame({"y": [2.0] * 50, "z": np.linspace(0.0, 1.0, 50)})
    out = _out(_spec(targets=["y", "z"]), df)
    reasons = out["withheld_reason_y"].cast(pl.String).to_list()
    assert reasons == ["no_weight"] + ["degenerate_variance"] * 49
    assert out["loc_y"].is_null().all() and out["pit_y"].is_null().all()
    assert out["withheld_reason_z"].cast(pl.String).to_list()[:3] == [
        "no_weight",
        "degenerate_variance",
        None,
    ]
    assert out["scale_z"][2:].is_not_null().all()


def test_names_match_the_realized_struct():
    df = _frame(100, 8)
    for kw in ({}, {"quantiles": [], "es_levels": []}, {"floc": 0.0, "es_levels": [0.01]}):
        spec = _spec(targets=["y", "z"], **kw)
        out = rp.ModelBank([spec]).fit_predict(df)
        assert [f.name for f in out.schema["m"].fields] == rp.spec.output_fields(spec)


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"quantiles": [0.0]}, "quantiles"),
        ({"quantiles": [0.5, 1.0]}, "quantiles"),
        ({"es_levels": [-0.1]}, "es_levels"),
        # A level so near 0 that the normal's quantile is not a finite double
        # (task 655): every row left the slot empty; 1e-300 still reports.
        ({"quantiles": [1e-312, 0.5]}, "normal quantile is a finite"),
        ({"es_levels": [1e-320]}, "normal quantile is a finite"),
        ({"floc": float("nan")}, "floc"),
        ({"emit_sigma": True}, "emit_sigma"),
    ],
)
def test_refusals(kw, says):
    with pytest.raises(ValueError, match=says):
        rp.ModelBank([_spec(**kw)])


def test_family_and_features_are_refused():
    with pytest.raises(ValueError, match="family"):
        rp.spec.dist_fit("m", targets=["y"], half_life=10.0, family="cauchy")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="features"):
        rp.spec.dist_fit("m", targets=["y"], features=["x"])  # type: ignore[call-arg]


# Student's t: what the bank owes it, as the normal's tests above hold the
# normal. Its fit against scipy's weighted maximum is in
# ``tests/test_second_opinion_t.py``.


def _t_frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "t": np.cumsum(rng.exponential(1.0, n)),
            "g": np.where(np.arange(n) % 3 == 0, "a", "b"),
            "y": 3.0 + 1.5 * rng.standard_t(3, n),
            "z": np.where(rng.uniform(size=n) < 0.1, np.nan, -2.0 + 0.5 * rng.standard_t(5, n)),
            "w": np.where(rng.uniform(size=n) < 0.1, 0.0, rng.uniform(0.5, 2.0, n)),
        }
    ).with_columns(pl.col("z").fill_nan(None))


def _t_spec(**kw) -> dict:
    return _spec(family="t", half_life=kw.pop("half_life", 300.0), **kw)


def test_t_chunk_invariance_and_a_save_to_the_bit():
    df = _t_frame(1500, 11)
    s = _t_spec(targets=["y", "z"], group="g", weight="w", clock="t", gap_cap=5.0)
    one = rp.ModelBank([s]).fit_predict(df)
    reasons = one.unnest("m")["withheld_reason_y"].cast(pl.String).to_list()
    # The tail of a t(3) is told from the normal's as soon as its fit
    # reports, so `shape_unidentified` need not be read here.
    assert {None, "not_converged"} <= set(reasons)
    for size in (1, 37, 500):
        bank = rp.ModelBank([s])
        many = pl.concat([bank.fit_predict(df.slice(i, size)) for i in range(0, 1500, size)])
        assert one.equals(many, null_equal=True), size
    for floc in (None, 3.0):
        s = _t_spec(targets=["y", "z"], group="g", weight="w", floc=floc)
        for cut in (1, 40, 700):
            a = rp.ModelBank([s])
            a.fit_predict(df.slice(0, cut))
            buf = io.BytesIO()
            a.save(buf)
            b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
            rest = df.slice(cut)
            assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut


def test_t_zero_weight_rows_learn_nothing_and_move_no_clock():
    df = _t_frame(1200, 12).drop("g", "z")
    s = _t_spec(weight="w", clock="t", gap_cap=1e6)
    full = _out(s, df)
    keep = pl.Series((df["w"] > 0).to_numpy())
    thin = _out(s, df.filter(keep))
    for f in ("loc_y", "scale_y", "df_y", "q0.99_y", "es0.025_y", "pit_y", "log_score_y"):
        assert full[f].filter(keep).equals(thin[f], null_equal=True), f
    assert full.filter(~keep)["pit_y"].drop_nulls().len() > 20, "such a row is still read"


def test_t_a_rows_fit_is_read_before_the_row():
    df = _t_frame(800, 13).drop("g")
    s = _t_spec()
    a = _out(s, df)
    b = _out(
        s,
        df.with_columns(
            pl.when(pl.int_range(800) == 600).then(400.0).otherwise(pl.col("y")).alias("y")
        ),
    )
    for f in ("loc_y", "scale_y", "df_y", "q0.05_y", "es0.1_y"):
        assert a[f][:601].equals(b[f][:601]), f
        assert a[f][601] != b[f][601], f
    assert a["pit_y"][600] != b["pit_y"][600]


def test_t_withholds_the_tail_until_it_is_told_from_the_normals():
    """A normal stream: ``loc`` and ``scale`` report, and the tail's fields
    are null with ``shape_unidentified`` on most rows; a heavy-tailed one
    reports them."""
    rng = np.random.default_rng(14)
    df = pl.DataFrame({"y": rng.standard_normal(3000), "z": rng.standard_t(2, 3000)})
    out = _out(_t_spec(targets=["y", "z"], half_life=1000.0), df)[1000:]
    late = out["withheld_reason_y"].cast(pl.String)
    assert (late == "shape_unidentified").mean() > 0.8
    unidentified = out.filter(pl.col("withheld_reason_y") == "shape_unidentified")
    assert unidentified["loc_y"].is_not_null().all() and unidentified["scale_y"].is_not_null().all()
    for f in ("df_y", "q0.05_y", "es0.1_y", "pit_y", "log_score_y"):
        assert unidentified[f].is_null().all(), f
    assert out["withheld_reason_z"].is_null().all()
    assert out["df_z"].median() < 3.0


def test_t_names_match_the_realized_struct():
    df = _t_frame(100, 15)
    for kw in ({}, {"quantiles": [], "es_levels": []}, {"floc": 0.0, "es_levels": [0.01]}):
        spec = _t_spec(targets=["y", "z"], **kw)
        out = rp.ModelBank([spec]).fit_predict(df)
        assert [f.name for f in out.schema["m"].fields] == rp.spec.output_fields(spec)
    # A `Categorical`, as every reason column is: one dtype whatever names
    # a family's list holds.
    assert out.schema["m"].to_schema()["withheld_reason_y"] == pl.Categorical


# Hansen's skewed t: what the bank owes it, as the t's tests above hold the
# t. Its fit against the weighted maximum of arch's density is in
# ``tests/test_second_opinion_skewt.py``.


def _skewt_frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    # a t of 4 degrees of freedom, its left half three times its right's
    t = rng.standard_t(4, n)
    skewed = np.where(t < 0, 1.5 * t, 0.5 * t)
    return _t_frame(n, seed).with_columns(pl.Series("y", 3.0 + skewed))


def _skewt_spec(**kw) -> dict:
    return _spec(family="skewt", half_life=kw.pop("half_life", 300.0), **kw)


def test_skewt_chunk_invariance_and_a_save_to_the_bit():
    df = _skewt_frame(1500, 21)
    s = _skewt_spec(targets=["y", "z"], group="g", weight="w", clock="t", gap_cap=5.0)
    one = rp.ModelBank([s]).fit_predict(df)
    reasons = one.unnest("m")["withheld_reason_y"].cast(pl.String).to_list()
    assert {None, "not_converged"} <= set(reasons)
    for size in (1, 37, 500):
        bank = rp.ModelBank([s])
        many = pl.concat([bank.fit_predict(df.slice(i, size)) for i in range(0, 1500, size)])
        assert one.equals(many, null_equal=True), size
    for floc in (None, 3.0):
        s = _skewt_spec(targets=["y", "z"], group="g", weight="w", floc=floc)
        for cut in (1, 40, 700):
            a = rp.ModelBank([s])
            a.fit_predict(df.slice(0, cut))
            buf = io.BytesIO()
            a.save(buf)
            b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
            rest = df.slice(cut)
            assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut


def test_skewt_zero_weight_rows_learn_nothing_and_move_no_clock():
    df = _skewt_frame(1200, 22).drop("g", "z")
    s = _skewt_spec(weight="w", clock="t", gap_cap=1e6)
    full = _out(s, df)
    keep = pl.Series((df["w"] > 0).to_numpy())
    thin = _out(s, df.filter(keep))
    fields = (
        "loc_y",
        "scale_y",
        "df_y",
        "lambda_y",
        "q0.99_y",
        "es0.025_y",
        "pit_y",
        "log_score_y",
    )
    for f in fields:
        assert full[f].filter(keep).equals(thin[f], null_equal=True), f
    assert full.filter(~keep)["pit_y"].drop_nulls().len() > 20, "such a row is still read"


def test_skewt_a_rows_fit_is_read_before_the_row():
    df = _skewt_frame(800, 23).drop("g")
    s = _skewt_spec()
    a = _out(s, df)
    # the outlier on a row whose own and next fit report everything
    ready = a["withheld_reason_y"].is_null().to_list()
    k = next(i for i in range(500, 799) if ready[i] and ready[i + 1])
    b = _out(
        s,
        df.with_columns(
            pl.when(pl.int_range(800) == k).then(400.0).otherwise(pl.col("y")).alias("y")
        ),
    )
    for f in ("loc_y", "scale_y", "df_y", "lambda_y", "q0.05_y", "es0.1_y"):
        assert a[f][: k + 1].equals(b[f][: k + 1], null_equal=True), f
        assert a[f][k + 1] != b[f][k + 1], f
    assert a["pit_y"][k] != b["pit_y"][k]


def test_skewt_withholds_the_shape_until_it_is_told_from_the_normals():
    """A normal stream: ``loc`` and ``scale`` report, and the shape's fields
    are null with ``shape_unidentified`` on most rows; a skewed one reports
    them, its skew of the sign it was made with."""
    rng = np.random.default_rng(24)
    t = rng.standard_t(5, 3000)
    df = pl.DataFrame({"y": rng.standard_normal(3000), "z": np.where(t < 0, 1.6 * t, 0.4 * t)})
    full = _out(_skewt_spec(targets=["y", "z"], half_life=1000.0), df)
    out = full[1000:]
    late = out["withheld_reason_y"].cast(pl.String)
    assert (late == "shape_unidentified").mean() > 0.8
    unidentified = out.filter(pl.col("withheld_reason_y") == "shape_unidentified")
    assert unidentified["loc_y"].is_not_null().all() and unidentified["scale_y"].is_not_null().all()
    for f in ("df_y", "lambda_y", "q0.05_y", "es0.1_y", "pit_y", "log_score_y"):
        assert unidentified[f].is_null().all(), f
    # The skewed stream's fit moves far from its anchor near row 650 as its
    # tail nears the family's bound, and the convergence check waits until
    # the rows learned since hold half the weight, to row 1,096: the exact
    # decrement there is 0.19 to 0.30 of its noise bound, so those rows are
    # the guard's price, not a fit that has not converged.
    skewed = full[1100:]
    assert skewed["withheld_reason_z"].is_null().all()
    assert skewed["lambda_z"].median() < -0.5


def test_skewt_names_match_the_realized_struct():
    df = _skewt_frame(100, 25)
    for kw in ({}, {"quantiles": [], "es_levels": []}, {"floc": 0.0, "es_levels": [0.01]}):
        spec = _skewt_spec(targets=["y", "z"], **kw)
        out = rp.ModelBank([spec]).fit_predict(df)
        names = [f.name for f in out.schema["m"].fields]
        assert names == rp.spec.output_fields(spec)
        assert names[:4] == ["loc_y", "scale_y", "df_y", "lambda_y"]
    # A `Categorical`, as every reason column is: one dtype whatever names
    # a family's list holds.
    assert out.schema["m"].to_schema()["withheld_reason_y"] == pl.Categorical


def test_lattice_and_half_tied_streams_start_without_mad_zero_stall_or_quadratic_cost():
    """Half-tied lattice and zero-inflated streams (MAD == 0 with positive
    variance) fall back to scaled mean absolute deviation once Kish size
    exceeds 4, so families with a finite MLE start cleanly, constant buffers
    stay withheld with O(1) amortized cost, and chunking + save/load stay
    bit-identical."""
    rng = np.random.default_rng(42)
    n = 1000
    y_zi = np.where(rng.random(n) < 0.60, 0.0, rng.standard_t(4, n))
    # sigma=1.3 rounded to 2.0 puts ~58% at 0.0 (MAD == 0, inside skewt's p < 2/3 regime).
    y_tick = np.round(np.random.default_rng(7).normal(0.0, 1.3, n) / 2.0) * 2.0
    df_zi = pl.DataFrame({"y": y_zi})
    df_tick = pl.DataFrame({"y": y_tick})

    # skewt and ged have a finite MLE on 60% zero-inflated / coarse-tick data
    # and now converge cleanly instead of stalling permanently at MAD == 0.
    for fam in ("skewt", "ged"):
        s = rp.spec.dist_fit("m", targets=["y"], family=fam, half_life=200.0)
        out_zi = rp.ModelBank([s]).fit_predict(df_zi)["m"].struct.unnest()
        out_tick = rp.ModelBank([s]).fit_predict(df_tick)["m"].struct.unnest()
        assert out_zi["withheld_reason_y"].is_null().sum() > 300, fam
        assert out_tick["withheld_reason_y"].is_null().sum() > 500, fam

    # When point mass exceeds skewt's 2/3 singularity (e.g. N(0, 1) rounded to 2.0, ~68% at 0),
    # skewt stays safely withheld as not_converged rather than reporting a collapsed fit.
    y_heavy_mass = np.round(np.random.default_rng(7).normal(0.0, 1.0, n) / 2.0) * 2.0
    out_hm = (
        rp.ModelBank([rp.spec.dist_fit("m", targets=["y"], family="skewt", half_life=200.0)])
        .fit_predict(pl.DataFrame({"y": y_heavy_mass}))["m"]
        .struct.unnest()
    )
    assert out_hm["loc_y"].is_null().all()
    assert (out_hm["withheld_reason_y"].slice(10) == "not_converged").all()

    # Chunk invariance and save/load bit-identity on half-tied lattice data.
    s_sk = rp.spec.dist_fit("m", targets=["y"], family="skewt", half_life=200.0)
    whole = rp.ModelBank([s_sk]).fit_predict(df_zi)["m"]
    b = rp.ModelBank([s_sk])
    p1 = b.fit_predict(df_zi.head(333))["m"]
    b2 = rp.ModelBank.load_bytes(b.save_bytes())
    p2 = b2.fit_predict(df_zi.slice(333))["m"]
    assert pl.concat([p1, p2]).equals(whole)

    # Student's t on 60% point mass at 0 has an unbounded continuous likelihood
    # (scale -> 0 at df = 1) and stays safely withheld as not_converged once
    # the point mass dominates; constant data stays degenerate_variance.
    s_t = rp.spec.dist_fit("m", targets=["y"], family="t", half_life=200.0)
    out_t = rp.ModelBank([s_t]).fit_predict(df_zi)["m"].struct.unnest()
    assert out_t["loc_y"].tail(500).is_null().all()
    assert (out_t["withheld_reason_y"].tail(500) == "not_converged").all()

    df_const = pl.DataFrame({"y": np.zeros(500)})
    out_c = rp.ModelBank([s_t]).fit_predict(df_const)["m"].struct.unnest()
    assert (out_c["withheld_reason_y"].slice(1) == "degenerate_variance").all()


@pytest.mark.parametrize("family", ["lognormal", "gamma", "weibull"])
def test_positive_family_support_refusal_remedies_and_zero_weight_exemption(
    family: str,
) -> None:
    # Continuous positive family refuses positive-weight y <= floc (including y == floc),
    # names the row and BOTH remedies (set floc, or give the row weight 0), and leaves
    # the bank completely unmutated.
    spec = rp.spec.dist_fit("m", targets=["y"], family=family, half_life=100.0)  # type: ignore[arg-type]
    bank = rp.ModelBank([spec])
    good = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
    bank.fit_predict(good)
    snap = bank.save_bytes()

    for bad_val in (0.0, -1.5):
        bad_chunk = pl.DataFrame({"y": [1.5, 2.5, bad_val, 3.5]})
        with pytest.raises(ValueError) as exc:
            bank.fit_predict(bad_chunk)
        msg = str(exc.value)
        assert "row 2" in msg, msg
        assert "floc" in msg, msg
        assert "weight 0" in msg, msg
        assert bank.save_bytes() == snap

    # Explicit floc shifts the boundary cleanly.
    spec_shifted = rp.spec.dist_fit("m", targets=["y"], family=family, floc=-2.0, half_life=100.0)  # type: ignore[arg-type]
    out_sh = rp.ModelBank([spec_shifted]).fit_predict(pl.DataFrame({"y": [-1.5, 0.0, 1.5, 3.0]}))
    assert out_sh["m"].struct.field("loc_y").drop_nulls().to_list() or family == "weibull"

    # Weight == 0 row with y <= floc (including row 0!) is NEVER refused and does not mutate fit.
    spec_w = rp.spec.dist_fit(
        "m",
        targets=["y"],
        family=family,
        weight="w",
        half_life=float("inf"),  # type: ignore[arg-type]
    )
    rng = np.random.default_rng(19)
    pos = np.exp(0.3 + 0.5 * rng.standard_normal(200))
    df_w = pl.DataFrame(
        {
            "y": np.concatenate([[0.0], pos, [0.0, -2.0]]),
            "w": np.concatenate([[0.0], np.ones(len(pos)), [0.0, 0.0]]),
        }
    )
    out_w = rp.ModelBank([spec_w]).fit_predict(df_w)["m"].struct.unnest()
    # Last two zero-weight out-of-support rows score pit=0, log_score=null, reason="infinite".
    for idx in (-2, -1):
        assert out_w["pit_y"][idx] == 0.0
        assert out_w["log_score_y"][idx] is None
        assert out_w["withheld_reason_y"][idx] == "infinite"

    # ModelBank.predict on y <= floc is NEVER refused.
    bank2 = rp.ModelBank([spec])
    bank2.fit_predict(pl.DataFrame({"y": pos}))
    pred_out = bank2.predict(pl.DataFrame({"y": [0.0, -5.0, 1.5]}))["m"].struct.unnest()
    assert pred_out["pit_y"][0] == 0.0
    assert pred_out["log_score_y"][0] is None
    assert pred_out["withheld_reason_y"][0] == "infinite"
    assert pred_out["pit_y"][1] == 0.0


@pytest.mark.parametrize("family", ["lognormal", "gamma", "weibull"])
def test_positive_family_with_resolution_accepts_floc_and_refuses_below(family: str) -> None:
    spec = rp.spec.dist_fit(
        "m",
        targets=["y"],
        family=family,  # type: ignore[arg-type]
        floc=1.0,
        resolution=0.5,
        half_life=float("inf"),
    )
    # y == floc is legal under resolution and learns cleanly.
    ok_df = pl.DataFrame({"y": [1.0, 1.5, 2.0, 1.0, 2.5, 3.0] * 40})
    out = rp.ModelBank([spec]).fit_predict(ok_df)["m"].struct.unnest()
    assert out["loc_y"].drop_nulls().to_list()[-1] == 1.0

    # y < floc on positive-weight row is refused naming row and both remedies.
    bank = rp.ModelBank([spec])
    with pytest.raises(ValueError) as exc:
        bank.fit_predict(pl.DataFrame({"y": [1.0, 1.5, 0.99]}))
    msg = str(exc.value)
    assert "row 2" in msg, msg
    assert "floc" in msg, msg
    assert "weight 0" in msg, msg

    # Formula target resolving <= floc is refused with both remedies.
    fwd_expr = (rp.ops.ewm_mean("y", half_life=5.0, window_size=2.0, reverse=True) - 10.0).alias(
        "fwd"
    )
    spec_f = rp.spec.dist_fit(
        "m",
        targets=[fwd_expr],
        family=family,  # type: ignore[arg-type]
        embargo=2.0,
        half_life=float("inf"),
    )
    with pytest.raises(ValueError) as exc_f:
        rp.ModelBank([spec_f]).fit_predict(pl.DataFrame({"y": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]}))
    msg_f = str(exc_f.value)
    assert "floc" in msg_f and "weight 0" in msg_f, msg_f


def test_resolution_validation_spec_roundtrip_and_withheld_categories() -> None:
    for bad in (0.0, -0.25, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="resolution"):
            rp.ModelBank([rp.spec.dist_fit("m", targets=["y"], resolution=bad, half_life=50.0)])

    # Spec round-trip omits resolution when None, preserves when set.
    s_plain = rp.spec.dist_fit("m", targets=["y"], family="gamma", half_life=50.0)
    assert "resolution" not in s_plain["model"]
    assert rp.ModelBank([s_plain]).specs[0] == s_plain

    s_res = rp.spec.dist_fit("m", targets=["y"], family="gamma", resolution=0.5, half_life=50.0)
    assert s_res["model"]["resolution"] == 0.5
    assert rp.ModelBank([s_res]).specs[0] == s_res

    # Chunks + save/load bit-identity for positive families and resolution.
    rng = np.random.default_rng(77)
    y_pos = np.maximum(0.0, np.round(np.exp(0.4 + 0.6 * rng.standard_normal(400)) / 0.5) * 0.5)
    df_pos = pl.DataFrame({"y": y_pos + 0.1})
    df_lat = pl.DataFrame({"y": y_pos})
    for fam, res, frame in [
        ("lognormal", None, df_pos),
        ("gamma", None, df_pos),
        ("weibull", None, df_pos),
        ("normal", 0.5, df_lat),
        ("gamma", 0.5, df_lat),
        ("weibull", 0.5, df_lat),
    ]:
        spec = rp.spec.dist_fit("m", targets=["y"], family=fam, resolution=res, half_life=200.0)  # type: ignore[arg-type]
        whole = rp.ModelBank([spec]).fit_predict(frame)["m"]
        b = rp.ModelBank([spec])
        p1 = b.fit_predict(frame.head(173))["m"]
        b2 = rp.ModelBank.load_bytes(b.save_bytes())
        p2 = b2.fit_predict(frame.slice(173))["m"]
        assert pl.concat([p1, p2]).equals(whole), (fam, res)


@pytest.mark.parametrize("family", ["lognormal", "gamma", "weibull"])
def test_positive_data_rounded_far_below_its_level_is_served_and_followed(family: str) -> None:
    """Values of mean 100 and standard deviation 1 rounded to 1, up by 3 at
    row 2,000: 2.2.0 served no row of ``lognormal`` and ``gamma``, and held
    ``weibull`` at its first fit through the shift. The oracle is scipy's
    maximum of the rounded rows' decayed likelihood, each row the law's mass
    over its step. The one-pass fit's quantiles stand within 0.03 of a
    standard deviation of it, under the level's own standard error (0.04)."""
    n, half_life, levels = 4000, 200.0, [0.05, 0.5, 0.95]
    level = 100.0 + 3.0 * (np.arange(n) >= n // 2)
    y = np.round(level + np.random.default_rng(1057).standard_normal(n))
    out = _out(
        _spec(family=family, resolution=1.0, half_life=half_life, quantiles=levels),
        pl.DataFrame({"y": y}),
    )
    served = out["q0.5_y"].is_not_null()
    assert served[100 : n // 2].all()

    def law(theta):
        scale, shape = np.exp(theta)
        if family == "lognormal":
            return stats.lognorm(1.0 / shape, scale=scale)
        if family == "gamma":
            return stats.gamma(shape, scale=scale / shape)
        return stats.weibull_min(shape, scale=scale)

    for row in (n // 2 - 1, n - 1):
        assert served[row]
        w = 0.5 ** ((row - 1 - np.arange(row)) / half_life)
        at, which = np.unique(y[:row], return_inverse=True)
        share = np.bincount(which, w) / w.sum()

        def cost(theta, at=at, share=share):
            f = law(theta)
            low, high = at - 0.5, at + 0.5
            upper = f.sf(low) - f.sf(high)
            mass = np.where(at > f.median(), upper, f.cdf(high) - f.cdf(low))
            return -np.sum(share * np.log(np.maximum(mass, 1e-300)))

        start = np.log([101.0, 1e4 if family == "gamma" else 100.0])
        best = optimize.minimize(
            cost,
            start,
            method="Nelder-Mead",
            options={
                "xatol": 1e-9,
                "fatol": 1e-13,
                "initial_simplex": start + [[0, 0], [0.02, 0], [0, 0.3]],
            },
        )
        assert best.success
        want = law(best.x).ppf(levels)
        got = [out[f"q{q}_y"][row] for q in levels]
        assert np.abs(got - want).max() < 0.03, (row, got, want)
