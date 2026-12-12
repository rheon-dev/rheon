"""HyperLogLog++ and sliding-window HyperLogLog++ distinct counts in ``audit``.

Held against ``datasketch.HyperLogLogPlusPlus`` (with ``audit``'s SplitMix64
hash handed in via ``hashfunc``) on plain streams, row windows
(``distinct_window_rows``), and clock windows (``distinct_window_size``,
``closed="right"`` and ``"both"`` across float, integer, temporal, and row
clocks), plus Polars' ``n_unique`` on usable values.
"""

from __future__ import annotations

import math
import struct
import warnings
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from datasketch import HyperLogLogPlusPlus

import ledger
from rheon import polars as rp

TIER = "mixed"

M64 = (1 << 64) - 1
INPUT_BOUND = 1e100


def _splitmix64_bytes(b: bytes) -> int:
    k = struct.unpack("<Q", b)[0]
    z = (k + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def _key_bytes(v: float) -> bytes:
    return struct.pack("<d", 0.0 if v == 0.0 else float(v))


def _usable(v: float | None) -> bool:
    return v is not None and np.isfinite(v) and abs(v) <= INPUT_BOUND


def _r(v: float) -> int:
    """An estimate as the bank writes it: rounded, half away from zero (Rust's
    ``f64::round``), an ``Int64`` as Polars' ``approx_n_unique`` is."""
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))


def _ds_count(values: list[float | None], p: int) -> float:
    h = HyperLogLogPlusPlus(p=p, hashfunc=_splitmix64_bytes)
    for v in values:
        if _usable(v):
            assert v is not None
            h.update(_key_bytes(v))
    return float(h.count())


class TestPlainHllAgainstDatasketch:
    @pytest.mark.parametrize("p", [8, 10, 12, 14, 16])
    @pytest.mark.parametrize("kind", ["random", "sequential", "grid"])
    def test_matches_datasketch_on_every_precision_and_distribution(self, p: int, kind: str):
        rng = np.random.default_rng(100 + p)
        n = 600 if p >= 14 else 1_200
        if kind == "random":
            vals = rng.normal(size=n)
        elif kind == "sequential":
            vals = np.arange(n, dtype=float)
        else:
            vals = np.round(rng.uniform(-50.0, 50.0, size=n), 2)
        df = pl.DataFrame({"x": vals})
        spec = rp.spec.audit("au", columns=["x"], distinct_precision=p)
        bank = rp.ModelBank([spec])
        raw = bank.fit_predict(df)
        assert raw["au"].struct.fields == ["approx_n_unique_x", "weight_sum"]
        out = raw.unnest("au")

        # Final estimate matches datasketch within 1e-12 relative.
        want = _ds_count(vals.tolist(), p)
        got = bank.audit().row(0, named=True)["approx_n_unique"]
        assert got == _r(want)

        # Spot-check per-row out-of-sample values against incremental datasketch.
        ds = HyperLogLogPlusPlus(p=p, hashfunc=_splitmix64_bytes)
        emitted = out["approx_n_unique_x"].to_list()
        for i, v in enumerate(vals.tolist()):
            assert emitted[i] == _r(float(ds.count())), i
            ds.update(_key_bytes(v))

    def test_past_distinct_cap_reports_approx_beside_null_exact_within_3se(self):
        rng = np.random.default_rng(7)
        n = 12_000
        x = rng.normal(size=n)
        df = pl.DataFrame({"x": x})
        spec = rp.spec.audit("au", columns=["x"], distinct_cap=256, distinct_precision=12)
        bank = rp.ModelBank([spec])
        bank.fit(df)
        row = bank.audit().row(0, named=True)
        assert row["n_unique"] is None
        truth = df["x"].n_unique()
        se = 1.04 / np.sqrt(1 << 12)
        assert abs(row["approx_n_unique"] - truth) / truth < 3.0 * se

    def test_default_off_moves_no_schema_or_output(self):
        df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 2.0]})
        bank = rp.ModelBank([rp.spec.audit("au", columns=["x"])])
        out = bank.fit_predict(df)
        assert out["au"].struct.fields == ["weight_sum"]
        assert "approx_n_unique" not in bank.audit().columns

    def test_unusable_values_and_signed_zero_match_n_unique(self):
        vals: list[float | None] = [
            0.0,
            -0.0,
            None,
            float("nan"),
            float("inf"),
            -float("inf"),
            1e200,
            -1e200,
            1.5,
            1.5,
            2.5,
        ]
        df = pl.DataFrame({"x": vals})
        spec = rp.spec.audit("au", columns=["x"], distinct_precision=10)
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df).unnest("au")
        row = bank.audit().row(0, named=True)
        assert row["n_unique"] == 3
        assert row["approx_n_unique"] == _r(_ds_count(vals, 10))
        assert out["approx_n_unique_x"][0] == 0.0
        # Row 2 (after 0.0 and -0.0) has the exact same estimate as row 1 (after 0.0).
        assert out["approx_n_unique_x"][2] == out["approx_n_unique_x"][1]


class TestSlidingWindowHllAgainstDatasketch:
    def test_distinct_window_rows_matches_datasketch_every_row(self):
        rng = np.random.default_rng(11)
        vals: list[float | None] = rng.integers(0, 60, size=140).astype(float).tolist()
        for idx in (12, 37, 81, 105):
            vals[idx] = None
        vals[50] = float("nan")
        vals[70] = float("inf")
        w = 25
        p = 8
        df = pl.DataFrame({"x": vals})
        spec = rp.spec.audit(
            "au",
            columns=["x"],
            distinct_precision=p,
            distinct_window_rows=w,
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df).unnest("au")
        emitted = out["approx_n_unique_x"].to_list()
        for i in range(len(vals)):
            want = _ds_count(vals[max(0, i - w) : i], p)
            assert emitted[i] == _r(want), f"row {i}"
        final_want = _ds_count(vals[-w:], p)
        assert bank.audit().row(0, named=True)["approx_n_unique"] == _r(final_want)

    @pytest.mark.parametrize("closed", ["right", "both"])
    def test_distinct_window_size_float_clock_matches_datasketch_every_row(self, closed: str):
        rng = np.random.default_rng(21)
        n = 110
        vals: list[float | None] = rng.integers(0, 50, size=n).astype(float).tolist()
        vals[15] = None
        # Irregular float timestamps with exact boundary multiples and duplicates.
        ts = []
        t = 0.0
        for i in range(n):
            if i == 0:
                t = 0.0
            elif i % 9 == 0:
                pass  # duplicate timestamp
            elif i % 17 == 0:
                t += 10.0  # exact window edge
            elif i % 23 == 0:
                t += 15.0  # clears window
            else:
                t += 2.0
            ts.append(t)
        w = 10.0
        p = 8
        df = pl.DataFrame({"t": ts, "x": vals})
        spec = rp.spec.audit(
            "au",
            columns=["x"],
            clock="t",
            gap_cap=50.0,
            distinct_precision=p,
            distinct_window_size=w,
            closed=closed,
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df).unnest("au")
        emitted = out["approx_n_unique_x"].to_list()

        def in_window(now: float, stamp: float) -> bool:
            return (now - stamp) < w if closed == "right" else (now - stamp) <= w

        for i in range(n):
            win_vals = [vals[j] for j in range(i) if in_window(ts[i], ts[j])]
            want = _ds_count(win_vals, p)
            assert emitted[i] == _r(want), (closed, i)
        final_vals = [vals[j] for j in range(n) if in_window(ts[-1], ts[j])]
        assert bank.audit().row(0, named=True)["approx_n_unique"] == _r(_ds_count(final_vals, p))

        # Scoring future timestamps via predict() evaluates the window at each
        # row's own stamp without mutating the bank's state.
        before_audit = bank.audit()
        future_ts = [ts[-1], ts[-1] + 5.0, ts[-1] + 10.0, ts[-1] + 25.0]
        scored = bank.predict(pl.DataFrame({"t": future_ts, "x": [0.0] * 4})).unnest("au")
        for idx, ft in enumerate(future_ts):
            f_vals = [vals[j] for j in range(n) if in_window(ft, ts[j])]
            assert scored["approx_n_unique_x"][idx] == _r(_ds_count(f_vals, p))
        assert bank.audit().equals(before_audit)

    @pytest.mark.parametrize("closed", ["right", "both"])
    def test_distinct_window_size_temporal_duration_matches_datasketch(self, closed: str):
        rng = np.random.default_rng(31)
        n = 80
        t0 = datetime(2025, 1, 1, 9, 30, 0)
        ts = [t0 + timedelta(seconds=5 * i) for i in range(n)]
        vals = rng.integers(0, 40, size=n).astype(float).tolist()
        df = pl.DataFrame({"t": ts, "x": vals}).with_columns(pl.col("t").cast(pl.Datetime("ms")))
        spec = rp.spec.audit(
            "au",
            columns=["x"],
            clock="t",
            gap_cap="5m",
            distinct_precision=8,
            distinct_window_size="30s",
            closed=closed,
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df).unnest("au")
        emitted = out["approx_n_unique_x"].to_list()
        span = timedelta(seconds=30)
        for i in range(n):
            win = [
                vals[j]
                for j in range(i)
                if ((ts[i] - ts[j]) < span if closed == "right" else (ts[i] - ts[j]) <= span)
            ]
            assert emitted[i] == _r(_ds_count(win, 8)), (closed, i)

    def test_distinct_window_size_row_clock_without_clock_column(self):
        rng = np.random.default_rng(41)
        vals = rng.integers(0, 30, size=60).astype(float).tolist()
        df = pl.DataFrame({"x": vals})
        spec = rp.spec.audit(
            "au",
            columns=["x"],
            distinct_precision=8,
            distinct_window_size=10.0,
            closed="both",
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df).unnest("au")
        emitted = out["approx_n_unique_x"].to_list()
        for i in range(len(vals)):
            # On row clock with closed="both" and span=10: j < i with i - j <= 10.
            win = [vals[j] for j in range(i) if (i - j) <= 10]
            assert emitted[i] == _r(_ds_count(win, 8)), i


class TestInvariantsMergeSaveAndCaps:
    @pytest.mark.parametrize(
        "mode",
        [
            {"distinct_precision": 8},
            {"distinct_precision": 8, "distinct_window_rows": 20},
            {"distinct_precision": 8, "distinct_window_size": 15.0, "closed": "both"},
        ],
    )
    def test_chunk_invariance_and_save_load_continuation(self, tmp_path, mode: dict):
        rng = np.random.default_rng(51)
        n = 150
        df = pl.DataFrame(
            {
                "t": np.cumsum(rng.choice([0.0, 1.0, 2.0, 4.0], size=n)),
                "g": np.where(np.arange(n) % 2 == 0, "a", "b"),
                "x": rng.integers(0, 80, size=n).astype(float),
                "y": rng.normal(size=n),
            }
        )
        spec = rp.spec.audit(
            "au",
            columns=["x", "y"],
            clock="t",
            gap_cap=50.0,
            group="g",
            **mode,
        )
        # 1 chunk
        b1 = rp.ModelBank([spec])
        out1 = b1.fit_predict(df)

        # Many chunks (size 7)
        b_many = rp.ModelBank([spec])
        parts = [b_many.fit_predict(s) for s in df.iter_slices(7)]
        out_many = pl.concat(parts)
        assert out_many.equals(out1)
        assert b_many.audit().equals(b1.audit())

        # Save at split 60, load, continue
        b_half = rp.ModelBank([spec])
        p1 = b_half.fit_predict(df.head(60))
        path = tmp_path / "audit_hll.state"
        b_half.save(path)
        loaded = rp.ModelBank.load(path)
        p2 = loaded.fit_predict(df.tail(n - 60))
        assert pl.concat([p1, p2]).equals(out1)
        assert loaded.audit().equals(b1.audit())

    def test_pooled_merge_plain_and_clock_window_and_refuses_row_window(self):
        rng = np.random.default_rng(61)
        n = 200
        df = pl.DataFrame(
            {
                "t": np.cumsum(rng.uniform(0.5, 2.0, size=n)),
                "g": np.where(np.arange(n) % 2 == 0, "a", "b"),
                "x": rng.integers(0, 120, size=n).astype(float),
            }
        )
        # Plain HLL pooled == ungrouped single stream.
        g_plain = rp.ModelBank(
            [rp.spec.audit("au", columns=["x"], group="g", distinct_precision=10)]
        )
        u_plain = rp.ModelBank([rp.spec.audit("au", columns=["x"], distinct_precision=10)])
        g_plain.fit(df)
        u_plain.fit(df)
        assert (
            g_plain.audit(pooled=True).row(0, named=True)["approx_n_unique"]
            == u_plain.audit().row(0, named=True)["approx_n_unique"]
        )

        # Clock-windowed HLL pooled == ungrouped single stream.
        g_clk = rp.ModelBank(
            [
                rp.spec.audit(
                    "au",
                    columns=["x"],
                    clock="t",
                    gap_cap=50.0,
                    group="g",
                    distinct_precision=8,
                    distinct_window_size=25.0,
                )
            ]
        )
        u_clk = rp.ModelBank(
            [
                rp.spec.audit(
                    "au",
                    columns=["x"],
                    clock="t",
                    gap_cap=50.0,
                    distinct_precision=8,
                    distinct_window_size=25.0,
                )
            ]
        )
        g_clk.fit(df)
        u_clk.fit(df)
        assert (
            g_clk.audit(pooled=True).row(0, named=True)["approx_n_unique"]
            == u_clk.audit().row(0, named=True)["approx_n_unique"]
        )

        # Row-windowed HLL refuses pooled=True cleanly.
        g_rows = rp.ModelBank(
            [
                rp.spec.audit(
                    "au",
                    columns=["x"],
                    group="g",
                    distinct_precision=8,
                    distinct_window_rows=30,
                )
            ]
        )
        g_rows.fit(df)
        # A row window counts each group's own rows: the counts pool, and
        # the pooled estimate is null (review 584 M17-8).
        pooled = g_rows.audit(pooled=True)
        assert pooled.row(0, named=True)["approx_n_unique"] is None
        assert pooled.row(0, named=True)["rows_fed"] == n

    @pytest.mark.parametrize(
        ("kw", "match"),
        [
            ({"distinct_precision": 7}, "distinct_precision must be from 8 to 16"),
            ({"distinct_precision": 17}, "distinct_precision must be from 8 to 16"),
            ({"distinct_precision": 300}, "distinct_precision must be from 8 to 16"),
            ({"distinct_precision": -1}, "distinct_precision"),
            ({"distinct_window_rows": 10}, "distinct_window_rows applies only when"),
            ({"distinct_window_size": 10.0}, "distinct_window_size applies only when"),
            (
                {"distinct_precision": 8, "distinct_window_rows": 0},
                "distinct_window_rows must be at least 1",
            ),
            (
                {"distinct_precision": 8, "distinct_window_size": 0.0},
                "distinct_window_size must be finite and above 0",
            ),
            (
                {"distinct_precision": 8, "distinct_window_rows": 10, "distinct_window_size": 10.0},
                "two windows",
            ),
            (
                {"distinct_precision": 8, "distinct_window_rows": 10, "closed": "both"},
                "distinct_window_size is not set",
            ),
            (
                {"distinct_precision": 8, "closed": "both"},
                "distinct_window_size is not set",
            ),
            (
                {"distinct_precision": 8, "distinct_window_size": "5m"},
                "no clock to measure it",
            ),
            (
                {"distinct_precision": 8, "max_state_bytes": 0},
                "max_state_bytes must be above 0",
            ),
            (
                {"distinct_precision": 12, "max_state_bytes": 10_000},
                "max_state_bytes of 10000",
            ),
            (
                {"max_state_bytes": 1_000},
                "max_state_bytes of 1000",
            ),
        ],
    )
    def test_spec_refusals(self, kw: dict, match: str):
        with pytest.raises(ValueError, match=match):
            rp.spec.audit("au", columns=["x"], **kw)

    def test_a_cap_is_held_to_the_banks_total(self):
        # Past 64 MiB a cap is taken; past the total, 1 GiB where none is
        # set, the bank refuses it in the total's words, and inf lifts it.
        rp.ModelBank([rp.spec.audit("au", columns=["x"], max_state_bytes=(64 << 20) + 1)])
        big = rp.spec.audit("au", columns=["x"], max_state_bytes=(1 << 30) + 1)
        with pytest.raises(ValueError, match="Raise max_total_bytes to at least 1073741825"):
            rp.ModelBank([big])
        rp.ModelBank([big], max_total_bytes=float("inf"))

    def test_runtime_max_state_bytes_warns_and_refuses_cleanly(self):
        # 1 col, distinct_cap=16 (base 5,760) + p=8 sliding clock (registers
        # 2,048, the heap's slack 3,072) = 10,880 B. Cap 12,080 B allows 10
        # live Pareto entries of 120 bytes.
        spec = rp.spec.audit(
            "au",
            columns=["x"],
            clock="t",
            gap_cap=1_000.0,
            distinct_cap=16,
            distinct_precision=8,
            distinct_window_size=500.0,
            max_state_bytes=12_080,
        )
        df = pl.DataFrame(
            {"t": np.arange(500, dtype=float), "x": np.arange(1000, 1500, dtype=float)}
        )
        bank = rp.ModelBank([spec])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bank.fit_predict(df.head(5))
        assert any("max_state_bytes" in str(w.message) for w in caught)
        with pytest.raises(ValueError, match="max_state_bytes of 12080"):
            bank.fit_predict(df.tail(495))


# ---------------------------------------------------------------------------
# 50-seed oracle grid + ledger guard
# ---------------------------------------------------------------------------

GRID_SEEDS = range(50)


def _grid_series(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7_000 + seed)
    n = 1_500
    x = rng.normal(size=n)
    t = np.cumsum(rng.uniform(0.5, 2.0, size=n))
    return t, x


def _grid_rheon_outputs() -> list[tuple[float, float, float, float]]:
    out = []
    for seed in GRID_SEEDS:
        t, x = _grid_series(seed)
        df = pl.DataFrame({"t": t, "x": x})
        specs = [
            rp.spec.audit("p8", columns=["x"], distinct_precision=8),
            rp.spec.audit("p12", columns=["x"], distinct_precision=12),
            rp.spec.audit("wrows", columns=["x"], distinct_precision=12, distinct_window_rows=200),
            rp.spec.audit(
                "wclk",
                columns=["x"],
                clock="t",
                gap_cap=100.0,
                distinct_precision=12,
                distinct_window_size=50.0,
            ),
        ]
        bank = rp.ModelBank(specs)
        bank.fit(df)
        out.append(
            (
                float(bank.audit("p8").row(0, named=True)["approx_n_unique"]),
                float(bank.audit("p12").row(0, named=True)["approx_n_unique"]),
                float(bank.audit("wrows").row(0, named=True)["approx_n_unique"]),
                float(bank.audit("wclk").row(0, named=True)["approx_n_unique"]),
            )
        )
    return out


ledger.guard(
    "audit_hll_oracle",
    _grid_rheon_outputs,
    oracles=["datasketch"],
    bits=52,
)


@pytest.mark.oracle_grid(reason="50 seeds of 1,500 rows against datasketch plain and sliding HLL++")
def test_audit_hll_matches_datasketch_over_50_seeds():
    rheon_vals = _grid_rheon_outputs()
    p8_gaps, p12_gaps, wrows_gaps, wclk_gaps, truth_errs = [], [], [], [], []
    for seed, (got_p8, got_p12, got_wr, got_wc) in zip(GRID_SEEDS, rheon_vals, strict=True):
        t, x = _grid_series(seed)
        xs = x.tolist()
        want_p8 = _r(_ds_count(xs, 8))
        want_p12 = _r(_ds_count(xs, 12))
        want_wr = _r(_ds_count(xs[-200:], 12))
        last_t = float(t[-1])
        win_x = [xs[j] for j in range(len(xs)) if (last_t - float(t[j])) < 50.0]
        want_wc = _r(_ds_count(win_x, 12))
        p8_gaps.append(abs(got_p8 - want_p8) / want_p8)
        p12_gaps.append(abs(got_p12 - want_p12) / want_p12)
        wrows_gaps.append(abs(got_wr - want_wr) / want_wr)
        wclk_gaps.append(abs(got_wc - want_wc) / want_wc)
        truth = pl.Series("x", x).n_unique()
        truth_errs.append(abs(got_p12 - truth) / truth)

    ledger.record("audit_hll_oracle", "plain_p8_rel_gap", p8_gaps, floor=1e-12)
    ledger.record("audit_hll_oracle", "plain_p12_rel_gap", p12_gaps, floor=1e-12)
    ledger.record("audit_hll_oracle", "sliding_rows_p12_rel_gap", wrows_gaps, floor=1e-12)
    ledger.record("audit_hll_oracle", "sliding_clock_p12_rel_gap", wclk_gaps, floor=1e-12)
    ledger.record("audit_hll_oracle", "plain_p12_truth_rel_err", truth_errs)

    assert max(p8_gaps) < 1e-12
    assert max(p12_gaps) < 1e-12
    assert max(wrows_gaps) < 1e-12
    assert max(wclk_gaps) < 1e-12
    # 50 seeds at p=12: RSE = 1.04/64 ≈ 1.625%, worst of 50 well under 4 SE.
    assert max(truth_errs) < 4.0 * 1.04 / np.sqrt(1 << 12)


class TestReview584:
    """Review 584 M17: the clock window on the clock as fed, pooling on one
    temporal clock, an integer clock, and the estimate's regimes on both
    sides of each threshold at every precision."""

    def test_a_gap_past_gap_cap_empties_a_clock_window(self):
        df = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 1000.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        spec = rp.spec.audit(
            "au",
            columns=["x"],
            clock="t",
            gap_cap=5.0,
            distinct_precision=12,
            distinct_window_size=10.0,
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df).unnest("au")
        assert out["approx_n_unique_x"].dtype == pl.Int64
        assert out["approx_n_unique_x"].to_list() == [0, 1, 2, 3, 0]
        assert bank.audit().row(0, named=True)["approx_n_unique"] == 1

    def test_groups_on_one_temporal_clock_pool_to_one_stream(self):
        t0 = datetime(2025, 1, 1, 9, 0, 0)
        a = [(t0 + timedelta(minutes=i), "a", float(i)) for i in range(61)]
        b = [(t0 + timedelta(minutes=59), "b", 1000.0), (t0 + timedelta(minutes=60), "b", 1001.0)]
        rows = sorted(a + b, key=lambda r: (r[0], r[1]))
        df = pl.DataFrame(rows, schema=["t", "g", "x"], orient="row")
        kw = {"clock": "t", "gap_cap": "1h", "distinct_precision": 8, "distinct_window_size": "5m"}
        grouped = rp.ModelBank([rp.spec.audit("au", columns=["x"], group="g", **kw)])
        grouped.fit(df)
        one = rp.ModelBank([rp.spec.audit("au", columns=["x"], **kw)])
        one.fit(df.drop("g"))
        got = grouped.audit(pooled=True).row(0, named=True)["approx_n_unique"]
        assert got == one.audit().row(0, named=True)["approx_n_unique"] == 7

    def test_an_integer_clock_windows_by_its_own_units(self):
        ts = [0, 3, 7, 10, 14, 20, 21]
        vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        df = pl.DataFrame({"t": pl.Series(ts, dtype=pl.Int64), "x": vals})
        spec = rp.spec.audit(
            "au",
            columns=["x"],
            clock="t",
            gap_cap=100,
            distinct_precision=8,
            distinct_window_size=8,
        )
        out = rp.ModelBank([spec]).fit_predict(df).unnest("au")
        for i in range(len(ts)):
            win = [vals[j] for j in range(i) if ts[i] - ts[j] < 8]
            assert out["approx_n_unique_x"][i] == _r(_ds_count(win, 8)), i

    @pytest.mark.parametrize("p", list(range(8, 17)))
    def test_each_regime_on_both_sides_of_its_threshold(self, p: int):
        from datasketch.hyperloglog_const import _thresholds

        m = 1 << p
        threshold = _thresholds[p - 4]
        rng = np.random.default_rng(900 + p)
        pool = rng.normal(size=6 * m)
        # Distinct counts just under and over the linear-counting threshold
        # and the bias-corrected range's end at 5m.
        for n in (int(threshold * 0.9), int(threshold * 1.1), int(4.6 * m), int(5.4 * m)):
            vals = pool[:n].tolist()
            spec = rp.spec.audit("au", columns=["x"], distinct_precision=p)
            bank = rp.ModelBank([spec])
            bank.fit(pl.DataFrame({"x": vals}))
            got = bank.audit().row(0, named=True)["approx_n_unique"]
            assert got == _r(_ds_count(vals, p)), (p, n)
