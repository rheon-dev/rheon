"""The DDSketch against the `ddsketch` package, `crick` and exact reads.

PLAN 544, part 7. The core's sketch (``_rheon.ddsketch_buckets`` and
``_rheon.ddsketch_reads``: Masson, Rim and Lee's DDSketch with the
``ddsketch`` package's logarithmic mapping) and the ``ddsketch`` package
3.0.1 (Datadog, Apache-2.0; ``DDSketch(relative_accuracy)``, a ``LogarithmicMapping``
and two unbounded ``DenseStore``) read the same seeded streams: normal,
lognormal, Student-t(3) and Pareto(2.5).

What is held, and why each tolerance is what it is:

- **The buckets**: every key and every count the package keeps, exactly.
  Our keys come from ``log2`` summed in plain arithmetic, the package's
  from the platform's ``log``; the two differ only for a value within a few
  ulps of a bucket's edge, which no stream here has.
- **The representatives**: each bucket's value, within 2 ulps of the
  exact ``2^(k/mu) 2/(1 + gamma)`` from our own ``mu`` and ``gamma``; the
  package's within 4 of the exact value from its own, whose ``mu`` is
  the platform's ``log`` and ``log1p`` and differs from ours on Windows.
- **The quantiles**: the package reads rank ``p (n - 1)`` (the first
  bucket whose count passes it), ours the first bucket whose weight reaches
  ``p n``; at ``n = 100,001`` and ``p n`` not whole the two rules pick the
  same order statistic, so the reads agree within 2 ulps.
- **Against exact**: each quantile within ``relative_accuracy`` of numpy's
  ``inverted_cdf`` quantile, relatively (the paper's guarantee, not a
  measurement); each tail mean within ``relative_accuracy`` times the tail's mean
  magnitude of the exact tail mean, the partial-mass rule over the rows
  themselves (the pairing argument of the study's section 5).
- **crick**: its t-digest at compression 1,000, a sketch of another kind,
  reads the central quantiles of the smooth streams within ``2 relative_accuracy``
  plus its own rank error turned into value.

Below them, the ``ddsketch`` kind through the bank: the spec and its
refusals, the outputs, each row's reads against the core sketch to the bit,
a group's own sketch, the row window and the clock window against numpy on
exactly their rows, one chunk against a thousand, a save going on to the
bit, rows of weight 0, the withheld levels, and the state's cap as the
rows go in.
"""

from __future__ import annotations

import io
import math

import crick
import mpmath
import numpy as np
import polars as pl
import pytest
from ddsketch import DDSketch

from rheon import _rheon as native
from rheon import polars as rp
from rheon.spec import ddsketch as ddsketch_spec

TIER = "mixed"

ALPHA = math.tanh(1.0 / 128.0)
N = 100_001
LEVELS = (0.01, 0.05, 0.5, 0.95, 0.99)
DISTS = ("normal", "lognormal", "t3", "pareto")
SEEDS = [0] + [pytest.param(s, marks=pytest.mark.extended(reason="20 seeds")) for s in range(1, 20)]


def _stream(dist: str, seed: int, n: int = N) -> np.ndarray:
    rng = np.random.default_rng(544_700 + seed)
    return {
        "normal": lambda: rng.normal(0.0, 1.0, n),
        "lognormal": lambda: rng.lognormal(0.0, 1.0, n),
        "t3": lambda: rng.standard_t(3, n),
        "pareto": lambda: rng.pareto(2.5, n) + 1.0,
    }[dist]()


def _ulps(a: float, b: float) -> int:
    return abs(int(np.float64(a).view(np.int64)) - int(np.float64(b).view(np.int64)))


def _package(xs: np.ndarray, relative_accuracy: float) -> DDSketch:
    sk = DDSketch(relative_accuracy=relative_accuracy)
    for x in xs.tolist():
        sk.add(x)
    return sk


def _store_dict(store: object) -> dict[int, float]:
    bins, offset = store.bins, store.offset  # type: ignore[attr-defined]
    return {offset + i: c for i, c in enumerate(bins) if c > 0}


def _exact(xs: np.ndarray, ws: np.ndarray, p: float) -> tuple[float, float]:
    """numpy's ``inverted_cdf`` quantile over the weighted rows, and the
    partial-mass tail mean: the mass ``p W`` from the smallest at
    ``p < 0.5``, ``(1 - p) W`` from the largest at or above it."""
    order = np.argsort(xs, kind="stable")
    x, w = xs[order], ws[order]
    total = w.sum()
    # The library computes the quantile (review 584, M21-18); the tail mean
    # has no library form and stays by hand.
    q = float(np.quantile(xs, p, method="inverted_cdf", weights=ws))

    def tail(xv: np.ndarray, wv: np.ndarray, m: float) -> float:
        c = np.cumsum(wv)
        j = int(np.searchsorted(c, m, side="left"))
        before = c[j - 1] if j > 0 else 0.0
        return float(((xv[:j] * wv[:j]).sum() + (m - before) * xv[j]) / m)

    es = tail(x, w, p * total) if p < 0.5 else tail(x[::-1], w[::-1], (1.0 - p) * total)
    return q, es


def _tail_magnitude(xs: np.ndarray, p: float) -> float:
    s = np.sort(xs)
    k = max(1, int(len(s) * min(p, 1.0 - p)))
    part = s[:k] if p < 0.5 else s[-k:]
    return float(np.abs(part).mean())


mpmath.mp.prec = 200  # the exact values are formed to 60 digits


class TestTheBucketsAreThePackages:
    @pytest.mark.parametrize("dist", DISTS)
    @pytest.mark.parametrize("relative_accuracy", [ALPHA, 0.01, 0.05])
    def test_every_key_and_count(self, dist: str, relative_accuracy: float) -> None:
        xs = _stream(dist, 0, 20_000)
        if dist == "normal":
            xs[::97] = 0.0
        pos, neg, zero = native.ddsketch_buckets(xs.tolist(), relative_accuracy)
        sk = _package(xs, relative_accuracy)
        assert dict(pos) == _store_dict(sk._store)
        assert dict(neg) == _store_dict(sk._negative_store)
        assert zero == sk._zero_count

    @pytest.mark.parametrize("relative_accuracy", [ALPHA, 0.01, 1e-4])
    def test_each_representative_within_two_ulps(self, relative_accuracy: float) -> None:
        """Ours, a series that is the same bits on every platform, is held
        to the exact value of the representative `2^(k/mu) 2/(1 + gamma)`,
        computed by mpmath from our own two doubles (`mu`, `gamma`) and the
        two roundings the definition makes: the quotient `k/mu` and the
        factor `2/(1 + gamma)`. What is left is our `exp2` series and the
        product, within 2 ulps. The package is a second opinion, held to
        the exact value from its own doubles, which are not ours on every
        platform: its `mu` is `math.log(2) / math.log1p(...)`, the
        platform's, and on Windows Server 2022 the exact representative from
        its `mu` at key -4979 (relative_accuracy 1e-4) was 3 ulps from ours, which the
        same bits everywhere put within 2 of the exact one from our own.
        Its `math.pow` is within 1 ulp on macOS and Linux and within 3 on
        the Windows C runtime, so its bound is 4."""
        sk = DDSketch(relative_accuracy=relative_accuracy)
        keys = list(range(-5_000, 5_001, 7))
        ours = native.ddsketch_values(keys, relative_accuracy)
        gamma, mu = native.ddsketch_mapping(relative_accuracy)
        m = sk._mapping
        factor = mpmath.mpf(2.0 / (1 + gamma))
        factor_pkg = mpmath.mpf(2.0 / (1 + m.gamma))
        for k, v in zip(keys, ours, strict=True):
            exact = float(mpmath.power(2, mpmath.mpf(k / mu)) * factor)
            assert _ulps(v, exact) <= 2, (k, v, exact)
            exact_pkg = float(mpmath.power(2, mpmath.mpf(k / m._multiplier)) * factor_pkg)
            assert _ulps(m.value(k), exact_pkg) <= 4, (k, m.value(k), exact_pkg)

    @pytest.mark.parametrize("dist", DISTS)
    @pytest.mark.parametrize("seed", SEEDS)
    def test_quantiles_agree_with_the_package(self, dist: str, seed: int) -> None:
        xs = _stream(dist, seed)
        reads = native.ddsketch_reads(xs.tolist(), [1.0] * N, ALPHA, list(LEVELS))
        sk = _package(xs, ALPHA)
        for p, (q, _) in zip(LEVELS, reads, strict=True):
            assert _ulps(q, sk.get_quantile_value(p)) <= 2, (p, q, sk.get_quantile_value(p))


class TestAgainstExact:
    @pytest.mark.parametrize("dist", DISTS)
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("seed", SEEDS)
    def test_quantile_and_tail_mean_within_alpha(
        self, dist: str, weighted: bool, seed: int
    ) -> None:
        xs = _stream(dist, seed)
        rng = np.random.default_rng(seed)
        ws = rng.uniform(0.1, 3.0, N) if weighted else np.ones(N)
        reads = native.ddsketch_reads(xs.tolist(), ws.tolist(), ALPHA, list(LEVELS))
        for p, (q, es) in zip(LEVELS, reads, strict=True):
            eq, ees = _exact(xs, ws, p)
            assert abs(q - eq) <= ALPHA * abs(eq) * (1 + 1e-12), (p, q, eq)
            bound = ALPHA * _tail_magnitude(xs, p) * 1.05
            assert abs(es - ees) <= bound, (p, es, ees, bound)
            assert (es <= q) if p < 0.5 else (es >= q)

    def test_a_coarser_alpha_is_coarser(self) -> None:
        """The other side: at relative_accuracy 0.05 a quantile strays past the default's
        bound, so the bound is the sketch's own and not a loose one."""
        xs = _stream("lognormal", 0)
        ones = [1.0] * N
        coarse = native.ddsketch_reads(xs.tolist(), ones, 0.05, list(LEVELS))
        errors = [
            abs(q - _exact(xs, np.ones(N), p)[0]) / abs(_exact(xs, np.ones(N), p)[0])
            for p, (q, _) in zip(LEVELS, coarse, strict=True)
        ]
        assert max(errors) > ALPHA


class TestCrick:
    @pytest.mark.parametrize("dist", ["normal", "lognormal"])
    def test_central_quantiles_agree_with_cricks_digest(self, dist: str) -> None:
        xs = _stream(dist, 0)
        reads = native.ddsketch_reads(xs.tolist(), [1.0] * N, ALPHA, [0.25, 0.5, 0.75])
        td = crick.TDigest(compression=1_000)
        td.update(xs)
        s = np.sort(xs)
        for p, (q, _) in zip((0.25, 0.5, 0.75), reads, strict=True):
            theirs = float(td.quantile(p))
            # Crick's rank error at compression 1,000, turned into value by
            # the empirical quantile's slope, beside our relative relative_accuracy.
            lo, hi = np.quantile(s, [p - 1e-3, p + 1e-3])
            assert abs(q - theirs) <= 2 * ALPHA * abs(theirs) + (hi - lo), (p, q, theirs)


def test_ddsketch_reads_ignores_zero_weight_rows() -> None:
    """Hard rule 9: zero-weight rows teach nothing, so a sketch fed only
    zero-weight non-zero values stays empty (``None``)."""
    assert native.ddsketch_reads([1.0], [0.0], 0.01, [0.5]) == [None]
    assert native.ddsketch_reads([-1.0], [0.0], 0.01, [0.5]) == [None]


# --- The ddsketch kind through the bank. ---


def _frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "g": np.where(np.arange(n) % 3 == 0, "a", "b"),
            "t": np.cumsum(rng.integers(0, 3, n)).astype(float),
            "y": rng.standard_t(3, n),
            "z": np.where(rng.uniform(size=n) < 0.1, np.nan, rng.lognormal(0.0, 1.0, n)),
            "w": np.where(rng.uniform(size=n) < 0.1, 0.0, 1.0 + rng.integers(0, 3, n)),
        }
    ).with_columns(pl.col("z").fill_nan(None))


def _out(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df)[spec["name"]].struct.unnest()


FORMS = {
    "plain": {},
    "rows": {"window_rows": 100},
    "clock": {"window_size": 25.0, "clock": "t", "gap_cap": 10.0},
    "clock_both": {"window_size": 25.0, "clock": "t", "gap_cap": 10.0, "closed": "both"},
    "decayed": {"half_life": 30.0},
}


class TestTheSpec:
    def test_the_defaults_build(self) -> None:
        s = rp.spec.ddsketch("d", targets=["y"], quantiles=[0.4])
        assert s["model"] == {"type": "ddsketch", "quantiles": [0.4]}
        rp.ModelBank([s])

    @pytest.mark.parametrize("relative_accuracy", [1e-6, 0.01, 0.5])
    def test_alpha_builds(self, relative_accuracy: float) -> None:
        rp.ModelBank(
            [
                rp.spec.ddsketch(
                    "d", targets=["y"], quantiles=[0.4], relative_accuracy=relative_accuracy
                )
            ]
        )

    @pytest.mark.parametrize("relative_accuracy", [0.0, 9.9e-7, 1.0, -0.1])
    def test_alpha_out_of_range_is_refused(self, relative_accuracy: float) -> None:
        with pytest.raises(ValueError, match="relative_accuracy must be at least"):
            rp.spec.ddsketch(
                "d", targets=["y"], quantiles=[0.4], relative_accuracy=relative_accuracy
            )

    @pytest.mark.parametrize("level", [0.0, 1.0, 1.5, -0.1])
    def test_a_level_outside_zero_and_one_is_refused(self, level: float) -> None:
        with pytest.raises(ValueError, match="above 0 and below 1"):
            rp.spec.ddsketch("d", targets=["y"], quantiles=[0.4, level])

    def test_the_median_is_read_and_its_tail_is_the_upper(self) -> None:
        """Review 584, M21-6: 0.5 is the best identified level there is; its
        tail is the upper one by convention, as ``DdSketch::reads`` has it."""
        xs = np.arange(1.0, 11.0)
        df = pl.DataFrame({"y": np.r_[xs, 0.0]})
        out = rp.ModelBank([rp.spec.ddsketch("d", targets=["y"], quantiles=[0.5])]).fit_predict(df)
        row = out["d"].struct.unnest().row(10, named=True)
        q, es = _exact(xs, np.ones(10), 0.5)
        assert row["q0.5_y"] == pytest.approx(q, rel=0.0079)
        assert row["es0.5_y"] >= row["q0.5_y"]
        assert row["es0.5_y"] == pytest.approx(es, rel=0.0079)

    def test_a_row_window_too_short_for_a_level_is_refused(self) -> None:
        """Review 584, M21-7: Kish's size of ``N`` rows is at most ``N``, so
        under ``window_rows = 18`` the level 0.05 would be null on every row;
        19 rows identify it."""
        with pytest.raises(ValueError, match="at least 19 rows"):
            rp.ModelBank([rp.spec.ddsketch("d", targets=["y"], quantiles=[0.05], window_rows=18)])
        rp.ModelBank([rp.spec.ddsketch("d", targets=["y"], quantiles=[0.05], window_rows=19)])

    @pytest.mark.parametrize(("low", "rows"), [(0.1, 9), (0.2, 4)])
    def test_a_level_and_its_mirror_from_the_same_row(self, low: float, rows: int) -> None:
        """Review 584, M21-9: ``1 - 0.9`` rounds below 0.1, and the upper edge
        tested on it reported 0.9 a row after 0.1; both are read from the row
        after ``rows`` rows."""
        df = pl.DataFrame({"y": np.arange(1.0, 13.0)})
        spec = rp.spec.ddsketch("d", targets=["y"], quantiles=[low, 1.0 - low])
        out = rp.ModelBank([spec]).fit_predict(df)["d"].struct.unnest()
        for name in out.columns[:2]:
            assert out[name][rows - 1] is None, name
            assert out[name][rows] is not None, name

    def test_a_level_twice_is_refused(self) -> None:
        with pytest.raises(ValueError, match="twice"):
            rp.spec.ddsketch("d", targets=["y"], quantiles=[0.4, 0.4])

    @pytest.mark.parametrize("decay", [{"half_life": 50.0}, {"lam": 0.99}])
    def test_a_decay_builds_and_is_refused_beside_a_window(self, decay: dict) -> None:
        rp.ModelBank([rp.spec.ddsketch("d", targets=["y"], quantiles=[0.4], **decay)])
        with pytest.raises(ValueError, match="a window and a decay"):
            rp.spec.ddsketch("d", targets=["y"], quantiles=[0.4], window_rows=20, **decay)
        rp.ModelBank(
            [
                rp.spec.ddsketch(
                    "d", targets=["y"], quantiles=[0.4], window_rows=20, half_life=float("inf")
                )
            ]
        )

    def test_both_windows_are_refused(self) -> None:
        with pytest.raises(ValueError, match="not both"):
            rp.spec.ddsketch("d", targets=["y"], quantiles=[0.4], window_rows=5, window_size=5.0)

    def test_closed_both_without_window_size_is_refused(self) -> None:
        with pytest.raises(ValueError, match="closed"):
            rp.spec.ddsketch("d", targets=["y"], quantiles=[0.4], window_rows=5, closed="both")

    @pytest.mark.parametrize("rows, good", [(0, False), (1, True)])
    def test_window_rows_edge(self, rows: int, good: bool) -> None:
        # The median, which one row identifies.
        if good:
            rp.spec.ddsketch("d", targets=["y"], quantiles=[0.5], window_rows=rows)
        else:
            with pytest.raises(ValueError, match="at least 1"):
                rp.spec.ddsketch("d", targets=["y"], quantiles=[0.5], window_rows=rows)

    def test_a_row_window_past_the_cap_is_refused(self) -> None:
        with pytest.raises(ValueError, match="max_state_bytes"):
            rp.spec.ddsketch(
                "d", targets=["y"], quantiles=[0.4], window_rows=100_000, max_state_bytes=100_000
            )

    def test_features_are_refused(self) -> None:
        with pytest.raises(TypeError, match="features"):
            rp.spec.ddsketch("d", targets=["y"], quantiles=[0.4], features=["x"])  # type: ignore[call-arg]


class TestThroughTheBank:
    def test_the_outputs(self) -> None:
        s = ddsketch_spec("d", targets=["y", "z"], quantiles=[0.1, 0.9])
        out = _out(s, _frame(300, 2))
        assert out.columns == [
            "q0.1_y",
            "q0.9_y",
            "es0.1_y",
            "es0.9_y",
            "q0.1_z",
            "q0.9_z",
            "es0.1_z",
            "es0.9_z",
            "weight_sum",
            "settled_frac",
            "withheld_reason",
        ]
        assert rp.spec.output_fields(s) == out.columns

    def test_each_row_reads_the_rows_before_it(self) -> None:
        df = _frame(400, 3).drop("g")
        out = _out(ddsketch_spec("d", targets=["z"], quantiles=[0.2, 0.4, 0.8]), df)
        z = df["z"].to_list()
        for i in (57, 250, 399):
            before = [v for v in z[:i] if v is not None]
            want = native.ddsketch_reads(before, [1.0] * len(before), ALPHA, [0.2, 0.4, 0.8])
            got = [(out[f"q{p}_z"][i], out[f"es{p}_z"][i]) for p in ("0.2", "0.4", "0.8")]
            assert got == [tuple(r) for r in want], i

    def test_each_group_has_its_own_sketch(self) -> None:
        df = _frame(600, 4)
        out = _out(ddsketch_spec("d", targets=["y"], quantiles=[0.4], group="g"), df)
        ys, gs = df["y"].to_list(), df["g"].to_list()
        i = 599
        before = [v for v, g in zip(ys[:i], gs[:i], strict=True) if g == gs[i]]
        ((q, _),) = native.ddsketch_reads(before, [1.0] * len(before), ALPHA, [0.4])
        assert out["q0.4_y"][i] == q

    def test_a_row_window_is_its_last_rows(self) -> None:
        """Every row's reads over the last 40 rows of positive weight,
        against numpy on exactly those rows: the quantile within relative_accuracy, the
        tail mean within relative_accuracy of the tail's magnitude."""
        df = _frame(2_000, 5).drop("g")
        s = ddsketch_spec("d", targets=["y"], quantiles=[0.1, 0.4, 0.9], window_rows=40, weight="w")
        out = _out(s, df)
        y, w = df["y"].to_numpy(), df["w"].to_numpy()
        kept = np.flatnonzero(w > 0)
        for i in range(100, 2_000, 37):
            rows = kept[kept < i][-40:]
            assert out["weight_sum"][i] == w[rows].sum()
            for p in (0.1, 0.4, 0.9):
                eq, ees = _exact(y[rows], w[rows], p)
                q, es = out[f"q{p}_y"][i], out[f"es{p}_y"][i]
                assert abs(q - eq) <= ALPHA * abs(eq) * (1 + 1e-12), (i, p)
                assert abs(es - ees) <= ALPHA * np.abs(y[rows]).max() * 1.05, (i, p)

    @pytest.mark.parametrize("closed", ["right", "both"])
    def test_a_clock_window_is_its_span(self, closed: str) -> None:
        df = _frame(1_500, 6).drop("g")
        s = ddsketch_spec(
            "d",
            targets=["y"],
            quantiles=[0.4],
            window_size=25.0,
            clock="t",
            gap_cap=10.0,
            closed=closed,
        )
        out = _out(s, df)
        y, t = df["y"].to_numpy(), df["t"].to_numpy()
        for i in range(200, 1_500, 41):
            age = t[i] - t[:i]
            rows = np.flatnonzero(age < 25.0 if closed == "right" else age <= 25.0)
            eq, _ = _exact(y[rows], np.ones(len(rows)), 0.4)
            assert out["weight_sum"][i] == len(rows), i
            assert abs(out["q0.4_y"][i] - eq) <= ALPHA * abs(eq) * (1 + 1e-12), i


class TestStreaming:
    @pytest.mark.parametrize("form", FORMS)
    def test_one_chunk_and_a_thousand_give_the_same_output(self, form: str) -> None:
        df = _frame(3_000, 7)
        s = ddsketch_spec(
            "d",
            targets=["y", "z"],
            quantiles=[0.01, 0.4, 0.95],
            weight="w",
            group="g",
            **FORMS[form],
        )
        one = rp.ModelBank([s]).fit_predict(df)
        bank = rp.ModelBank([s])
        many = pl.concat([bank.fit_predict(df.slice(i, 3)) for i in range(0, 3_000, 3)])
        assert one.equals(many, null_equal=True)

    @pytest.mark.parametrize("form", FORMS)
    def test_a_save_goes_on_to_the_bit(self, form: str) -> None:
        df = _frame(2_500, 8)
        s = ddsketch_spec(
            "d",
            targets=["y", "z"],
            quantiles=[0.05, 0.4, 0.95],
            weight="w",
            group="g",
            **FORMS[form],
        )
        for cut in (1, 30, 1_234, 2_499):
            a = rp.ModelBank([s])
            a.fit_predict(df.slice(0, cut))
            buf = io.BytesIO()
            a.save(buf)
            b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
            rest = df.slice(cut)
            assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut

    @pytest.mark.parametrize("form", ["plain", "rows"])
    def test_a_zero_weight_row_counts_in_no_clock(self, form: str) -> None:
        df = _frame(800, 9).drop("g")
        s = ddsketch_spec("d", targets=["y"], quantiles=[0.05, 0.4], weight="w", **FORMS[form])
        full = _out(s, df)
        keep = (df["w"] > 0).to_numpy()
        thin = _out(s, df.filter(pl.Series(keep)))
        assert full.filter(pl.Series(keep)).equals(thin, null_equal=True)
        assert full.filter(pl.Series(~keep))["q0.4_y"].drop_nulls().len() > 20


class TestWithheld:
    def test_a_level_its_rows_do_not_identify_is_withheld_with_a_reason(self) -> None:
        df = pl.DataFrame({"y": np.arange(1, 41, dtype=float)})
        out = _out(ddsketch_spec("d", targets=["y"], quantiles=[0.05, 0.4]), df)
        assert out["q0.05_y"][:19].is_null().all()
        assert out["q0.05_y"][19:].is_not_null().all()
        assert out["es0.05_y"].is_null().equals(out["q0.05_y"].is_null())
        assert out["q0.4_y"][:2].is_null().all() and out["q0.4_y"][2:].is_not_null().all()
        reasons = out["withheld_reason"].cast(pl.String).to_list()
        assert reasons[:19] == ["level_beyond_sample"] * 19
        assert reasons[19:] == [None] * 21

    def test_a_window_that_can_never_identify_a_level_is_refused(self) -> None:
        """A row window of 18 never holds the 19 rows 0.05 needs, so it would
        be null on every row: refused at the call (review 584, M21-7); 19
        reports it from its twentieth row on."""
        with pytest.raises(ValueError, match="at least 19 rows"):
            ddsketch_spec("d", targets=["y"], quantiles=[0.05], window_rows=18)
        df = pl.DataFrame({"y": np.arange(1, 61, dtype=float)})
        out = _out(ddsketch_spec("d", targets=["y"], quantiles=[0.05], window_rows=19), df)
        assert out["q0.05_y"].slice(0, 19).is_null().all()
        assert out["q0.05_y"].slice(19).is_not_null().all()

    def test_the_rule_reads_kishs_size_not_the_weights_units(self) -> None:
        df = _frame(200, 10).drop("g")
        s = ddsketch_spec("d", targets=["y"], quantiles=[0.05, 0.4], weight="w")
        a = _out(s, df)
        b = _out(s, df.with_columns(pl.col("w") * 1_000.0))
        for f in ("q0.05_y", "es0.05_y", "q0.4_y", "withheld_reason"):
            assert a[f].is_null().equals(b[f].is_null()), f


class TestTheCap:
    def test_a_range_past_the_cap_collapses_its_smallest_magnitudes(self) -> None:
        """20,000 values spread over 300 decades are 20,000 live buckets, 20
        bytes each: under a cap of 64 KB the sketch collapses its smallest
        magnitudes rather than stop the run. Every row is learned; a low
        level read from the collapsed bucket is null as ``level_collapsed``,
        a high one read above it is the roomy sketch's own; at 1 MB nothing
        collapses."""
        x = 10.0 ** np.linspace(-150, 150, 20_000)
        df = pl.DataFrame({"y": x})
        levels = [0.05, 0.99]
        tight = _out(
            ddsketch_spec("d", targets=["y"], quantiles=levels, max_state_bytes=65_536), df
        )
        roomy = _out(
            ddsketch_spec("d", targets=["y"], quantiles=levels, max_state_bytes=1 << 20), df
        )
        assert tight["weight_sum"].equals(roomy["weight_sum"])
        collapsed = tight["withheld_reason"].cast(pl.String) == "level_collapsed"
        assert collapsed.sum() > 10_000
        # The lower tail below the 0.05 level holds the smallest values, so
        # its mean takes in the merged bucket first, before its level does.
        assert tight.filter(collapsed)["es0.05_y"].null_count() == collapsed.sum()
        assert tight.filter(collapsed)["q0.05_y"].null_count() > 10_000
        high = tight["q0.99_y"].is_not_null()
        assert high.sum() > 19_000
        assert tight.filter(high)["q0.99_y"].equals(roomy.filter(high)["q0.99_y"])
        assert roomy["withheld_reason"].cast(pl.String).ne("level_collapsed").all()
        assert roomy["q0.05_y"].drop_nulls().len() > 19_000

    def test_a_narrow_range_stays_far_under_the_cap(self) -> None:
        """The other side: 100,000 rows of one decade hold a few hundred
        buckets and say nothing."""
        rng = np.random.default_rng(1)
        df = pl.DataFrame({"y": rng.uniform(1.0, 10.0, 100_000)})
        s = ddsketch_spec("d", targets=["y"], quantiles=[0.4], max_state_bytes=65_536)
        assert _out(s, df)["q0.4_y"].drop_nulls().len() > 99_000


class TestDecayed:
    """The decayed form is rounded: each bucket against its exact decayed
    sum, worked in fractions from the same factor, within the stated bound
    ``2 k u / (1 - 2 k u)``; and its reads against numpy's on the rows at
    their decayed weights, within the sketch's relative_accuracy bounds."""

    def test_each_bucket_is_its_exact_sum_within_the_rounding_bound(self) -> None:
        from fractions import Fraction

        xs = _stream("lognormal", 4, 2_000)
        buckets, f = native.ddsketch_decayed_buckets(xs.tolist(), ALPHA, 40.0)
        sk = DDSketch(relative_accuracy=ALPHA)
        keys = [sk._mapping.key(x) for x in xs.tolist()]
        exact: dict[int, Fraction] = {}
        ff = Fraction(f)
        for k in keys:
            for b in exact:
                exact[b] *= ff
            exact[k] = exact.get(k, Fraction(0)) + 1
        u = 2.0**-53
        n = len(xs)
        bound = 2 * n * u / (1 - 2 * n * u)
        worst = 0.0
        for k, w in buckets:
            rel = abs(float((Fraction(w) - exact[k]) / exact[k]))
            worst = max(worst, rel)
            assert rel <= bound, (k, rel, bound)
        assert worst > 0.0

    @pytest.mark.parametrize("dist", DISTS)
    def test_reads_are_numpys_on_the_decayed_weights_within_alpha(self, dist: str) -> None:
        xs = _stream(dist, 5, 6_001)
        df = pl.DataFrame({"y": xs})
        levels = [0.05, 0.25, 0.75, 0.95]
        s = ddsketch_spec("d", targets=["y"], quantiles=levels, half_life=500.0)
        out = _out(s, df)
        f = 0.5 ** (1.0 / 500.0)
        hist = xs[:-1]
        ws = f ** np.arange(len(hist) - 1, -1, -1, dtype=float)
        for p in levels:
            eq, ees = _exact(hist, ws, p)
            q, es = out[f"q{p}_y"][-1], out[f"es{p}_y"][-1]
            assert abs(q - eq) <= ALPHA * abs(eq) * (1 + 1e-9), (p, q, eq)
            assert abs(es - ees) <= ALPHA * _tail_magnitude(hist, p) * 1.5, (p, es, ees)
