"""`label_clock`: each row's label time as a column (task 341).

A row is scored where it sits, held until the first row whose clock reaches
its label time, and learned at that label time, with the prediction and
interval it was served scored against its label. The Rust tests
(`crates/rheon-polars/tests/label_clock.rs`) hold it to the doubled stream
and to `embargo`; here the oracle is a fold, written out in numpy, of each
served residual `y - pred` in release order: the residual spread `sigma`,
the conformal interval and its coverage, and `hit_rate`. The spec reads
`error_inflation_form="in_sample"`, whose spread folds each residual raw, as
the oracle does; the deflated fold of the default is held against its
definition under every delay in `tests/test_times_contract.py`.
"""

import math
import subprocess

import numpy as np
import polars as pl
import pytest

from conftest import run_online
from rheon import polars as rp
from test_conformal import norm_ppf

TIER = "essential"

GAP_CAP = 25.0
HALF_LIFE = 40.0


def frame(n=600, seed=0):
    """An integer clock of whole steps; a label time 0 to 30 units after its
    row, so a short delay often overtakes a long one, null on every
    seventeenth row; a weight of 0 on every nineteenth; `x` null on every
    twenty-third, which skips the row."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.integers(0, 4, n))
    delay = rng.integers(0, 31, n)
    avail = [None if i % 17 == 5 else int(t[i] + delay[i]) for i in range(n)]
    x = [None if i % 23 == 7 else float(v) for i, v in enumerate(rng.standard_normal(n))]
    y = np.array([2.0 * (v or 0.0) for v in x]) + rng.standard_normal(n) * (
        1 + (np.arange(n) > n // 2)
    )
    w = np.where(np.arange(n) % 19 == 3, 0.0, rng.uniform(0.5, 1.5, n))
    return pl.DataFrame(
        {"t": t, "avail": avail, "x": x, "y": y, "w": w},
        schema_overrides={"avail": pl.Int64},
    )


def spec(**kw):
    kw.setdefault("label_clock", "avail")
    return rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        clock="t",
        gap_cap=GAP_CAP,
        half_life=HALF_LIFE,
        weight="w",
        min_weight=0.0,
        max_error_inflation=float("inf"),
        error_inflation_form="in_sample",
        conformal=0.9,
        emit_sigma=True,
        emit_metrics=True,
        **kw,
    )


def exp_neg(x):
    """`e^{-x}` as `rheon_core::conformal::exp_neg` computes it, in basic
    arithmetic: `x = k ln 2 + r`, the Taylor series of `e^{-r}`, times
    `2^{-k}`. The gain is held to scipy's normal density separately
    (`test_the_gain_is_the_normal_density`)."""
    if x <= 0.0:
        return 1.0
    ln2_hi, ln2_lo = 0.6931471803691238, 1.9082149292705877e-10
    k = math.floor(x / 0.6931471805599453)
    r = (x - k * ln2_hi) - k * ln2_lo
    term = total = 1.0
    for i in range(1, 21):
        term *= -r / float(i)
        total += term
    return total * 2.0 ** (-k)


def gain(alpha):
    """`g(α) = 2φ(Φ⁻¹(1 − α/2))`, the step's loop gain per unit of rate."""
    z = norm_ppf(1.0 - 0.5 * alpha)
    return 2.0 * 0.3989422804014327 * exp_neg(0.5 * z * z)


def fold(df, pred, coverage=0.9, rate=0.05, auto=False):
    """The served residuals folded in release order: at each accepted row,
    the held rows whose label time the row's clock has reached are released
    in order of label time and then arrival, each dated by its arrival: a
    row newer than the newest one learned decays the folds by the clock of
    arrivals between the two and becomes the newest, an older one decays
    nothing and folds `y - pred` at its weight times `2^(-age/half_life)`,
    `age` how much older it is, its interval scored against the radius it
    was shown; then the row reads `sigma`, its interval `pred ± m·sigma` and the
    coverage, and is held, unless its label time is null. A row of weight 0
    releases nothing and is held for nothing. The multiplier `m` starts at `Φ⁻¹(1 − α/2)` on the
    first release with a residual, unscored, and steps by
    `rate · (w/w̄) · (err − α)`, `w` the row's own weight, whatever its age;
    an older row counts in `w̄` at its `2^(-age/half_life)`.

    `auto`, `conformal_rate="auto"`: each release with a residual also
    folds the count of rows still waiting, itself aside, into `n̄`, an EW
    mean on the count `w̄` is taken over; the step is divided by `1 + rate
    · g(α) · n̄ / (1/2)`, and the start waits until the releases with a
    residual, counted without decay, reach `1 + n̄`."""
    t = df["t"].to_list()
    avail = df["avail"].to_list()
    x = df["x"].to_list()
    y = df["y"].to_list()
    w = df["w"].to_list()
    n = df.height
    alpha = 1.0 - coverage
    var = rw = 0.0
    m, cov, cov_w, w_mean, w_rows, nbar, given = math.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    g = gain(alpha)
    hits = hit_w = 0.0
    newest = None  # the arrival clock of the newest row learned
    held = []  # (label, arrival, shown radius)
    sigma, lo, hi, cover, hit_rate = (np.full(n, np.nan) for _ in range(5))
    for i in range(n):
        if x[i] is None:
            continue
        # A row of weight 0 releases nothing: it is scored as `predict`
        # scores it, from the folds as they stand (the user, 2026-11-23:
        # "Score as predict"; review 2026-11-23, STRM-1).
        due = sorted(h for h in held if h[0] <= t[i]) if w[i] > 0.0 else []
        held = [h for h in held if h[0] > t[i]] if w[i] > 0.0 else held
        if newest is None and w[i] > 0.0:
            # Before any row is learned, the place the stream began.
            newest = t[i]
        for k, (_label, j, shown) in enumerate(due):
            # Dated by its arrival (review 584, P4a-11): only the
            # differences in delay discount, not the delay every row shares.
            if t[j] >= newest:
                d, f = float(t[j] - newest), 1.0
                newest = t[j]
            else:
                d, f = 0.0, math.exp2(-(float(newest - t[j]) / HALF_LIFE))
            lam = math.exp2(-(d / HALF_LIFE))
            wj = w[j] * f
            r = y[j] - pred[j]
            if not math.isfinite(r):
                # Served no prediction: no residual, and every fold ages.
                cov_w *= lam
                w_rows *= lam
                rw *= lam
                hits *= lam
                hit_w *= lam
                continue
            # The conformal step, against the radius the row was shown. A
            # row of weight 0 is no evidence: it ages the coverage and the
            # count, and takes no step.
            if wj <= 0.0:
                cov_w *= lam
                w_rows *= lam
            else:
                # The mean weight at the old mean's and the row's shares: an
                # older row is `f` of a row in the count, its own weight `w`.
                prev = lam * w_rows
                w_rows = prev + f
                if w[j] != w_mean:
                    w_mean = (prev / w_rows) * w_mean + wj / w_rows
                if auto:
                    waiting = len(held) + len(due) - k - 1
                    nbar += f * (waiting - nbar) / w_rows
                if not math.isfinite(m):
                    given += 1.0
                    if given >= 1.0 + nbar:
                        m, given = norm_ppf(1.0 - 0.5 * alpha), 0.0
                    cov_w *= lam
                elif not math.isfinite(shown):
                    cov_w *= lam
                else:
                    miss = abs(r) > shown
                    cw = lam * cov_w + wj
                    cov = (lam * cov_w * cov + wj * (0.0 if miss else 1.0)) / cw
                    cov_w = cw
                    eta = rate
                    if nbar > 0.0:
                        eta /= 1.0 + rate * g * nbar / 0.5
                    step = eta * (w[j] / w_mean) * ((1.0 if miss else 0.0) - alpha)
                    m = max(m + step, 0.0)
            # The spread.
            w_new = lam * rw + wj
            var = (lam * rw * var + wj * r * r) / w_new
            rw = w_new
            # The hit rate, by sign.
            hit_w = lam * hit_w + wj
            hits = lam * hits + wj * float(np.sign(pred[j]) == np.sign(y[j]))
        if rw > 0.0:
            sigma[i] = math.sqrt(max(var, 0.0))
        q = m * sigma[i] if sigma[i] > 0.0 else math.nan
        lo[i], hi[i] = pred[i] - q, pred[i] + q
        if cov_w > 0.0:
            cover[i] = cov
        if hit_w > 0.0:
            hit_rate[i] = hits / hit_w
        # A row of weight 0 is held for nothing: it counts in no clock, the
        # clock of the labels learned included (hard rule 9).
        if avail[i] is not None and w[i] > 0.0:
            held.append((avail[i], i, q))
    return {"sigma_y": sigma, "lo_y": lo, "hi_y": hi, "coverage_y": cover, "hit_rate_y": hit_rate}


def field(out, name):
    return out["m"].struct.field(name).to_numpy().astype(float)


class TestTheServedResidualsInReleaseOrder:
    def test_sigma_the_interval_and_the_coverage_are_the_fold(self):
        """The fold's fixed step: the spec says 0.05, the default being
        `"auto"`, whose fold is below."""
        df = frame()
        out = rp.ModelBank([spec(conformal_rate=0.05)]).fit_predict(df)
        pred = field(out, "pred_y")
        want = fold(df, pred)
        for key, exp in want.items():
            got = field(out, key)
            assert (np.isnan(got) == np.isnan(exp)).all(), key
            fin = np.isfinite(exp)
            assert fin.sum() > 300, key
            if key == "hit_rate_y":
                # The bank keeps the rate as a running mean; the fold as a
                # ratio of two sums, which rounds apart in the last bits.
                np.testing.assert_allclose(got[fin], exp[fin], rtol=1e-12, atol=0, err_msg=key)
            else:
                # The same operations in the same order: to the bit.
                np.testing.assert_array_equal(got[fin], exp[fin], err_msg=key)

    def test_the_residual_on_a_row_is_its_served_one(self):
        df = frame()
        out = rp.ModelBank([spec()]).fit_predict(df)
        resid, pred = field(out, "resid_y"), field(out, "pred_y")
        fin = np.isfinite(pred)
        np.testing.assert_array_equal(resid[fin], df["y"].to_numpy()[fin] - pred[fin])

    def test_without_the_release_order_the_coverage_would_differ(self):
        """The fold is not one any order passes: in arrival order (each label
        learned at its row's own clock plus the longest delay) the coverage
        reads other numbers."""
        df = frame()
        out = rp.ModelBank([spec()]).fit_predict(df)
        pred = field(out, "pred_y")
        shifted = df.with_columns(avail=pl.col("t") + 30)
        other = fold(shifted, pred)["coverage_y"]
        got = field(out, "coverage_y")
        fin = np.isfinite(got) & np.isfinite(other)
        assert not np.array_equal(got[fin], other[fin])


class TestTheAutoStep:
    """`conformal_rate="auto"`: the step divided by `1 + 0.05 · g(α) · n̄ / c`,
    `n̄` the EW mean of the rows waiting at each release (task 342b)."""

    def test_the_interval_and_the_coverage_are_the_fold_to_the_bit(self):
        df = frame(n=2000, seed=1)
        out = rp.ModelBank([spec(conformal_rate="auto")]).fit_predict(df)
        pred = field(out, "pred_y")
        want = fold(df, pred, auto=True)
        fixed = fold(df, pred)
        for key in ("sigma_y", "lo_y", "hi_y", "coverage_y"):
            got, exp = field(out, key), want[key]
            assert (np.isnan(got) == np.isnan(exp)).all(), key
            fin = np.isfinite(exp)
            assert fin.sum() > 1500, key
            np.testing.assert_array_equal(got[fin], exp[fin], err_msg=key)
        # The rows held move the step: the fixed fold is another interval.
        fin = np.isfinite(want["lo_y"])
        assert not np.array_equal(want["lo_y"][fin], fixed["lo_y"][fin])

    def test_the_gain_is_the_normal_density(self):
        """`g(α)` against scipy's normal: the density of `|Z|` at its `1 − α`
        quantile, within the inverse normal's own error."""
        from scipy.stats import norm

        for coverage in (0.5, 0.8, 0.9, 0.95, 0.99):
            alpha = 1.0 - coverage
            want = 2.0 * norm.pdf(norm.ppf(1.0 - alpha / 2.0))
            assert gain(alpha) == pytest.approx(want, rel=1e-8), coverage

    def test_the_builder_writes_it_and_a_spec_without_the_key_keeps_the_fixed_step(self):
        """The builders write `"auto"` beside `conformal` (it is their default),
        and a spec without the key -- the form a bank saved before has --
        is the fixed 0.05: each side to the bit, and the two apart under the
        delay."""
        assert spec()["conformal_rate"] == "auto"
        # Without a delay "auto" is 0.05 to the bit, and the key stays out,
        # so a spec a bank of an earlier release saved still matches.
        rebuilt = rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=10.0, conformal=0.9)
        assert rebuilt["conformal_rate"] is None, rebuilt
        assert (
            rp.spec.ewridge(
                "m", targets=["y"], features=["x"], half_life=10.0, conformal=0.9, embargo=3.0
            )["conformal_rate"]
            == "auto"
        )
        assert (
            rp.spec.ewridge("n", targets=["y"], features=["x"], half_life=10.0)["conformal_rate"]
            is None
        )
        df = frame()
        bare = {k: v for k, v in spec().items() if k != "conformal_rate"}
        lo = {
            label: field(rp.ModelBank([s]).fit_predict(df), "lo_y")
            for label, s in (
                ("default", spec()),
                ("auto", spec(conformal_rate="auto")),
                ("bare", bare),
                ("fixed", spec(conformal_rate=0.05)),
            )
        }
        np.testing.assert_array_equal(lo["default"], lo["auto"])
        np.testing.assert_array_equal(lo["bare"], lo["fixed"])
        fin = np.isfinite(lo["auto"]) & np.isfinite(lo["fixed"])
        assert fin.sum() > 300
        assert not np.array_equal(lo["auto"][fin], lo["fixed"][fin])

    def test_the_spec_writes_it_and_refuses_another_word(self):
        assert spec(conformal_rate="auto")["conformal_rate"] == "auto"
        with pytest.raises(
            ValueError,
            match=r'^spec "m": conformal_rate must be a number or "auto", but it is "fast"\. '
            r"Use one of those\.$",
        ):
            spec(conformal_rate="fast")
        hand = {**spec(), "conformal_rate": "fast"}
        with pytest.raises(
            ValueError, match='conformal_rate must be a number or "auto", but it is "fast"'
        ):
            rp.ModelBank([hand])
        with pytest.raises(ValueError, match="conformal_rate sets how fast the interval adapts"):
            rp.spec.ewridge("m", targets=["y"], features=["x"], conformal_rate="auto")

    def test_the_cli_takes_it(self, tmp_path, rheon_cli):
        df = frame(n=300, seed=12)
        src = tmp_path / "in.parquet"
        df.write_parquet(src)
        s = spec(conformal_rate="auto")
        want = rp.ModelBank([s]).fit_predict(df).select("m").unnest("m")
        out = tmp_path / "cli.parquet"
        cfg = tmp_path / "c.toml"
        cfg.write_text(
            f"""
input = "{src.as_posix()}"
output = "{out.as_posix()}"
chunk_size = 100

[[specs]]
name = "m"
targets = ["y"]
features = ["x"]
clock = "t"
half_life = {HALF_LIFE}
gap_cap = {GAP_CAP}
weight = "w"
min_weight = 0.0
max_error_inflation = inf
error_inflation_form = "in_sample"
conformal = 0.9
conformal_rate = "auto"
emit_sigma = true
emit_metrics = true
label_clock = "avail"
[specs.model]
type = "ewridge"
""",
            encoding="utf-8",
        )
        subprocess.run([str(rheon_cli), "--config", str(cfg)], check=True, capture_output=True)
        got = pl.read_parquet(out).select("m").unnest("m")
        for key in ("lo_y", "hi_y", "coverage_y"):
            assert got[key].equals(want[key], null_equal=True), key


class TestTheSurfaces:
    def test_the_spec_writes_the_key_only_when_given(self):
        assert "label_clock" not in spec(label_clock=None)
        assert spec()["label_clock"] == "avail"
        assert spec(label_clock=("avail",))["label_clock"] == ["avail"]
        s = spec(max_held_rows=100, held_overflow="drop_oldest")
        assert (s["max_held_rows"], s["held_overflow"]) == (100, "drop_oldest")

    def test_the_lazy_plan_reads_the_label_column_and_agrees_with_the_bank(self):
        df = frame(n=300, seed=3)
        s = spec()
        bank = rp.ModelBank([s]).fit_predict(df)
        # The plan selects only the output, so the label column is read
        # because the spec names it.
        lazy = df.lazy().rheon.fit_predict([s]).select("m").collect()
        assert lazy.unnest("m").equals(bank.select("m").unnest("m"), null_equal=True)

    def test_the_summary_counts_labels_missing_and_dropped(self):
        df = frame(n=400, seed=4)
        bank = rp.ModelBank([spec(max_held_rows=3, held_overflow="drop_oldest")])
        bank.fit_predict(df)
        row = bank.summary().row(0, named=True)
        # A row of weight 0 waits for no label (hard rule 9), so it is no
        # label missing.
        accepted = df.filter(pl.col("x").is_not_null() & (pl.col("w") != 0.0))
        assert row["labels_missing"] == accepted["avail"].null_count()
        assert row["labels_dropped"] > 0

    def test_the_cli_takes_the_key(self, tmp_path, rheon_cli):
        df = frame(n=300, seed=12)
        src = tmp_path / "in.parquet"
        df.write_parquet(src)
        s = spec()
        out = tmp_path / "out.parquet"
        run_online(rheon_cli, tmp_path, [s], input=src, output=out, chunk_size=64)

        def fields(frame_):
            return frame_.select("m").unnest("m").drop("coef", "support_coef")

        want = fields(rp.ModelBank([s]).fit_predict(df))
        assert fields(pl.read_parquet(out)).equals(want, null_equal=True)
        cli_out = tmp_path / "cli.parquet"
        cfg = tmp_path / "c.toml"
        cfg.write_text(
            f"""
input = "{src.as_posix()}"
output = "{cli_out.as_posix()}"
chunk_size = 100

[[specs]]
name = "m"
targets = ["y"]
features = ["x"]
clock = "t"
half_life = {HALF_LIFE}
gap_cap = {GAP_CAP}
weight = "w"
min_weight = 0.0
max_error_inflation = inf
error_inflation_form = "in_sample"
conformal = 0.9
# The builder's default; a file without the key is the fixed 0.05.
conformal_rate = "auto"
emit_sigma = true
emit_metrics = true
label_clock = "avail"
[specs.model]
type = "ewridge"
""",
            encoding="utf-8",
        )
        subprocess.run([str(rheon_cli), "--config", str(cfg)], check=True, capture_output=True)
        assert fields(pl.read_parquet(cli_out)).equals(want, null_equal=True)


class TestRefusals:
    def test_beside_embargo(self):
        with pytest.raises(ValueError, match="label_clock does not work beside embargo"):
            spec(embargo=5.0)

    def test_a_list_whose_entries_differ(self):
        with pytest.raises(
            ValueError,
            match='label_clock lists "a" and "b", but a spec reads one time a row at which its '
            "targets become known",
        ):
            rp.spec.ewridge(
                "m",
                targets=["y", "x"],
                features=["x"],
                clock="t",
                gap_cap=5.0,
                half_life=5.0,
                label_clock=["a", "b"],
            )

    def test_holt(self):
        with pytest.raises(ValueError, match="label_clock does not work with holt"):
            rp.spec.holt(
                "m", targets=["y"], clock="t", gap_cap=5.0, half_life=5.0, label_clock="avail"
            )

    @pytest.mark.parametrize(
        ("builder", "kw", "what"),
        [
            ("realized", {"window_size": 20.0, "half_life": math.inf}, "realized"),
            (
                "power_variation",
                {"window_size": 20.0, "half_life": math.inf, "terms": {"rv": {"powers": [2]}}},
                "power_variation",
            ),
            (
                "marginal",
                {
                    "features": ["x"],
                    "window_size": 20.0,
                    "lags": [1],
                    "window_lags": True,
                    "half_life": math.inf,
                },
                "marginal and window_lags=True",
            ),
        ],
    )
    def test_a_kind_that_pairs_a_row_with_the_one_before_it(self, builder, kw, what):
        # Under `label_clock` rows are learned in the order their labels
        # come, so consecutive rows learned need not be consecutive in time
        # (PLAN 670, the user's U1); `embargo` keeps their order.
        common = dict(targets=["y"], clock="t", gap_cap=5.0)
        with pytest.raises(
            ValueError,
            match=rf"label_clock does not work with {what}, since .*Give embargo in place of "
            "label_clock",
        ):
            rp.ModelBank([getattr(rp.spec, builder)("m", **common, **kw, label_clock="avail")])
        rp.ModelBank([getattr(rp.spec, builder)("m", **common, **kw, embargo=3.0)])

    @pytest.mark.parametrize(
        ("builder", "kw", "what"),
        [
            (
                "ewm_moments",
                {"terms": {"ac": {"x": 1, "x@1": 1}}, "features": ["x"], "half_life": 10.0},
                "ewm_moments and a lagged term",
            ),
            (
                "corrchange",
                {"features": ["x", "y"], "window_rows": 20},
                'corrchange and kind="monitor"',
            ),
            (
                "corrchange",
                {"features": ["x", "y"], "window_rows": 20, "kind": "sequential"},
                'corrchange and kind="sequential"',
            ),
            (
                "spectral",
                {
                    "targets": ["y"],
                    "periods": [8.0, 3.0],
                    "window_size": 20.0,
                    "half_life": math.inf,
                },
                "spectral",
            ),
        ],
    )
    def test_a_kind_that_orders_rows_by_when_they_are_learned(self, builder, kw, what):
        # Under `label_clock` rows are learned in the order their labels
        # come: a lag pairs a row with the one learned before it, a monitor
        # tests spans of rows in that order, and `spectral` phases and blocks
        # them by the newest learned row's clock (PLAN 670's follow-up, the
        # user, 2026-12-10). `embargo` keeps their order.
        common = dict(clock="t", gap_cap=5.0)
        with pytest.raises(
            ValueError,
            match=rf"label_clock does not work with {what}, since .*Give embargo in place of "
            "label_clock",
        ):
            rp.ModelBank([getattr(rp.spec, builder)("m", **common, **kw, label_clock="avail")])
        rp.ModelBank([getattr(rp.spec, builder)("m", **common, **kw, embargo=3.0)])
        if builder == "ewm_moments":
            # Unlagged terms take it.
            plain = {**kw, "terms": {"var": {"x": 2}}}
            rp.ModelBank([rp.spec.ewm_moments("m", **common, **plain, label_clock="avail")])
        if builder == "corrchange":
            # So does its two windows' kind.
            two = {**kw, "kind": "window", "crit": 1.0}
            rp.ModelBank([rp.spec.corrchange("m", **common, **two, label_clock="avail")])

    def test_a_label_before_its_row(self):
        df = frame(n=50, seed=5).with_columns(avail=pl.col("t") - 1)
        bank = rp.ModelBank([spec()])
        with pytest.raises(ValueError, match='label_clock column "avail" is 1 before clock column'):
            bank.fit_predict(df)

    def test_a_full_buffer(self):
        df = frame(n=200, seed=6)
        with pytest.raises(ValueError, match="above max_held_rows = 2"):
            rp.ModelBank([spec(max_held_rows=2)]).fit_predict(df)

    def test_a_full_buffer_under_an_embargo(self):
        # The row bound holds under `embargo` too, by refusing the chunk; a
        # drop of the oldest row, the next to be learned there, is refused.
        df = frame(n=200, seed=6)
        under = spec(label_clock=None, embargo=20.0, max_held_rows=3)
        with pytest.raises(ValueError, match="above max_held_rows = 3"):
            rp.ModelBank([under]).fit_predict(df)
        with pytest.raises(ValueError, match='held_overflow="drop_oldest" does not work beside'):
            rp.ModelBank([{**under, "held_overflow": "drop_oldest"}])

    def test_a_label_column_of_another_kind_than_the_clock(self):
        df = frame(n=50, seed=7).with_columns(avail=pl.col("avail").cast(pl.String))
        with pytest.raises(TypeError, match='label_clock column "avail" is String'):
            rp.ModelBank([spec()]).fit_predict(df)

    def test_predict_and_lazy_predict_omit_label_clock_while_fit_predict_refuses(self):
        """Live scoring via ``bank.predict`` and ``lf.rheon.predict`` accepts
        frames that omit ``label_clock`` (and target columns) and matches
        scoring with ``label_clock`` present; ``fit_predict`` still refuses a
        missing ``label_clock`` column."""
        df = frame(n=60, seed=8)
        train = df[:50]
        score_full = df[50:]
        score_live = score_full.drop(["avail", "y"])

        bank = rp.ModelBank([spec()])
        bank.fit_predict(train)

        pred_live = bank.predict(score_live).unnest("m")
        pred_full = bank.predict(score_full).unnest("m")
        np.testing.assert_array_equal(
            pred_live["pred_y"].to_numpy(),
            pred_full["pred_y"].to_numpy(),
        )

        lazy_live = score_live.lazy().rheon.predict(bank).collect().unnest("m")
        np.testing.assert_array_equal(
            lazy_live["pred_y"].to_numpy(),
            pred_full["pred_y"].to_numpy(),
        )

        with pytest.raises(pl.exceptions.ColumnNotFoundError, match="avail"):
            bank.fit_predict(score_full.drop("avail"))
