"""The supported range of numbers, held at the input (PLAN 657; the user's
answer to U1 of review 2026-12-05): a weight is exactly 0 or between 1e-100
and 1e100 in magnitude, and a float clock at most 1e100.

Each part the range closes is held on both sides of its bound:

- below the floor, a weight is missing as one past 1e100 is: the stream with
  some rows at ``WEIGHT_FLOOR``'s next double down (or ``-1e-200``, or the
  smallest double) is the stream with those rows at ``2e100``, outputs and
  saved state to the bit;
- at the floor, every row is a row, and the site whose sums lost the row
  below about 1e-162 reads it: the robust standard errors (THY-13 (3)), a
  windowed ``ew_cov``'s unbiased covariance (THY-15 (2)), the Gram's target
  Kish count (THY-12), ``huber``'s held median through its 2^-512
  rescales (THY-22 (2)), ``cross_std`` and ``ewm_profile``'s unbiased
  spread (THY-16 (3));
- a float clock of 1e100 runs, and the next double up is refused by every
  surface that refused a NaN clock (THY-22 (3)).

THY-29 (2), the Gamma's root past ``1.3e154``, is held in Rust
(``glm/prox_tests.rs``): inside the range it is ``None``, as documented.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest

import rheon as rh
from rheon import polars as rp
from rheon.polars import stream

TIER = "essential"

FLOOR = 1e-100
#: The next double below the floor, the smallest double, and one in the
#: range where squares are 0, with a negative one beside them.
BELOW = [math.nextafter(FLOOR, 0.0), 5e-324, 1e-170, -1e-200]
PAST = 2e100

N = 240


def frame(n: int = N, seed: int = 0, w: float | None = None) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0, x1 = rng.normal(size=n), rng.normal(size=n)
    y = 1.0 + 2.0 * x0 - x1 + 0.3 * rng.standard_t(4, size=n)
    weights = rng.uniform(0.5, 1.5, size=n) if w is None else np.full(n, w)
    return pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": y, "w": weights})


def spec(name: str) -> Any:
    # No readiness gate: at the floor `weight_sum` is about 1e-98.
    base: dict[str, Any] = {"weight": "w", "min_weight": 0.0}
    if name == "robust_se":
        return rh.spec.ewridge(
            name,
            targets=["y"],
            features=["x0", "x1"],
            half_life=60.0,
            emit_robust_se=True,
            **base,
        )
    if name == "windowed_cov":
        return rh.spec.ew_cov(
            name,
            features=["x0", "x1"],
            half_life=float("inf"),
            window_size=40.0,
            clock="t",
            gap_cap=10.0,
            bias=False,
            **base,
        )
    if name == "gram":
        return rh.spec.ewridge(name, targets=["y"], features=["x0", "x1"], half_life=60.0, **base)
    if name == "huber":
        # A half-life of one row: 240 rows run past 512 half-lives, so the
        # held median rescales its weights by 2^-512 inside the stream.
        return rh.spec.huber(name, targets=["y"], features=["x0", "x1"], half_life=0.4, **base)
    raise AssertionError(name)


SPECS = ["robust_se", "windowed_cov", "gram", "huber"]


def fit(name: str, df: pl.DataFrame) -> tuple[pl.DataFrame, bytes, rp.ModelBank]:
    bank = rp.ModelBank([spec(name)])
    out = bank.fit_predict(df)[name].struct.unnest()
    return out, bank.save_bytes(), bank


def weighted_at(df: pl.DataFrame, rows: list[int], w: float) -> pl.DataFrame:
    at = pl.int_range(pl.len()).is_in(rows)
    return df.with_columns(w=pl.when(at).then(pl.lit(w)).otherwise(pl.col("w")))


ROWS = [0, 7, 8, 9, 50, 131, 239]


@pytest.mark.parametrize("name", SPECS)
@pytest.mark.parametrize("tiny", BELOW)
def test_a_weight_below_the_floor_is_one_past_the_bound(name: str, tiny: float) -> None:
    df = frame()
    got, got_state, _ = fit(name, weighted_at(df, ROWS, tiny))
    sign = math.copysign(1.0, tiny)
    want, want_state, _ = fit(name, weighted_at(df, ROWS, sign * PAST))
    assert got.equals(want, null_equal=True)
    assert got_state == want_state
    # Skipped: the rows' own outputs are null, where at the floor they are a
    # row's.
    at_floor, _, _ = fit(name, weighted_at(df, ROWS, FLOOR))
    first = got.columns[0]
    assert got[first].gather(ROWS[1:]).null_count() == len(ROWS) - 1
    assert at_floor["weight_sum"].gather(ROWS[2:]).null_count() == 0
    assert not at_floor.equals(got, null_equal=True)


def test_a_negative_weight_in_the_range_is_still_refused() -> None:
    with pytest.raises(Exception, match="a weight must be at least 0"):
        fit("gram", weighted_at(frame(), [5], -FLOOR))


def close(a: pl.Series, b: pl.Series, rtol: float) -> None:
    x, y = a.to_numpy(), b.to_numpy()
    ok = ~np.isnan(y)
    assert ok.sum() > 0
    assert np.array_equal(np.isnan(x), np.isnan(y)), (np.isnan(x).sum(), np.isnan(y).sum())
    np.testing.assert_allclose(x[ok], y[ok], rtol=rtol, atol=0.0)


def last_list(out: pl.DataFrame, field: str) -> pl.Series:
    """A list field on the last row, where a chunk writes it."""
    return pl.Series(out[field][-1], dtype=pl.Float64)


def at_floor_and_one(name: str, n: int = N) -> tuple[Any, Any]:
    """Every row at the floor and every row at 1: a weight scale every one
    of these sites reads only as ratios, so the two agree to rounding. (The
    readiness gates count weight, so the predictions themselves are
    withheld at the floor; each site is read where no gate stands.)"""
    return fit(name, frame(n, w=FLOOR)), fit(name, frame(n, w=1.0))


def test_the_robust_standard_errors_read_rows_at_the_floor() -> None:
    """THY-13 (3): the sandwich's ``w2 += w*w`` is 1e-200 a row at the
    floor, not 0, so the errors are the unit-weight stream's. (The
    sandwich reports once its residuals have settled: 2,000 rows.)"""
    (tiny, _, _), (one, _, _) = at_floor_and_one("robust_se", 2000)
    se = last_list(tiny, "se_coef_hc0")
    assert se.len() == 3 and se.null_count() == 0
    close(se, last_list(one, "se_coef_hc0"), 1e-9)


def test_a_windowed_covariance_reads_rows_at_the_floor() -> None:
    """THY-15 (2): the window's snapshots keep ``q_sum`` plain; at the floor
    it is 1e-200 a row, not 0, so the window's Kish count is the unit
    stream's (40 rows)."""
    (_, _, tiny), (_, _, one) = at_floor_and_one("windowed_cov")
    n = tiny.gram("windowed_cov")[0]["n_kish"]
    assert n == pytest.approx(one.gram("windowed_cov")[0]["n_kish"], rel=1e-12)
    assert n == pytest.approx(40.0, rel=1e-12)


def test_the_grams_target_count_reads_rows_at_the_floor() -> None:
    """THY-12 (the bank's side): a target's Kish count at the floor is the
    Gram's. Its sum of squared weights is kept at a power-of-4 scale below
    a weight of about 2^-128, which the count read before left out: 2e-198
    rows at the floor, 0 below 1e-162."""
    counts = []
    for w in (FLOOR, 1.0):
        bank = fit("gram", frame(w=w))[2]
        g = bank.gram("gram")[0]
        n, per_target = g["n_kish"], g["target_n_kish"]
        assert per_target is not None and per_target[0] == pytest.approx(n, rel=1e-12), (w, n)
        counts.append(n)
    assert counts[0] == pytest.approx(counts[1], rel=1e-12) and counts[1] > 10.0


def test_huber_keeps_rows_at_the_floor_through_its_rescales() -> None:
    """THY-22 (2): the held median's weights, rescaled by 2^-512 every 512
    half-lives (600 half-lives here), stay normal from a raw weight of
    1e-100; the fit is that of 2^332 times the weight, near 1, to the bit.

    A power of two, and not the weight 1: at a half-life of 0.4 rows the last
    row is most of the weight and the fit passes through it, so the scale is a
    residual at the rounding, and any other factor rounds it anew. Three times
    the weight moves a prediction mid-stream by more than 1."""
    tiny, _, _ = fit("huber", frame(w=FLOOR))
    one, _, _ = fit("huber", frame(w=math.ldexp(FLOOR, 332)))
    coef = last_list(tiny, "coef")
    assert coef.len() == 3 and coef.null_count() == 0
    close(coef, last_list(one, "coef"), 0.0)


# --- the window operators that read a weight --------------------------------


def stamps(w: float | list[float], n: int = 60, groups: int = 4) -> pl.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for t in range(n):
        for g in range(groups):
            rows.append((float(t), f"g{g}", 100.0 + rng.normal() * (1 + g % 3)))
    df = pl.DataFrame(rows, schema=["t", "g", "x"], orient="row")
    if isinstance(w, list):
        return df.with_columns(w=pl.Series(w * (df.height // len(w))))
    return df.with_columns(w=pl.lit(w, dtype=pl.Float64))


def windows(df: pl.DataFrame) -> pl.DataFrame:
    """The two operators' outputs alone, not the frame's own columns."""
    return (
        rp.stream.with_windows(
            df.lazy(),
            s=rp.ops.cross_std("x", weight="w"),
            p=rp.ops.ewm_profile("x", stat="var", period=4.0, bins=4, half_life=20.0, weight="w"),
            clock="t",
            gap_cap=1e9,
            group="g",
        )
        .collect()
        .select("s", "p")
    )


def test_cross_std_and_ewm_profile_read_weights_at_the_floor() -> None:
    """THY-16 (3): an unbiased spread's ``Σw²`` is 1e-200 a row at the
    floor, not 0, so both read the unit-weight frame's values."""
    tiny, one = windows(stamps(FLOOR)), windows(stamps(1.0))
    for c in ("s", "p"):
        assert tiny[c].tail(40).null_count() == 0, c
        close(tiny[c], one[c], 1e-9)


@pytest.mark.parametrize("tiny", BELOW)
def test_a_window_weight_below_the_floor_is_one_past_the_bound(tiny: float) -> None:
    pattern = [1.0, 0.5, 2.0, 1.0, 1.5, tiny, 1.0, 0.75]
    got = windows(stamps(pattern))
    sign = math.copysign(1.0, tiny)
    past = [sign * PAST if v == tiny else v for v in pattern]
    assert got.equals(windows(stamps(past)), null_equal=True)
    at_floor = [FLOOR if v == tiny else v for v in pattern]
    assert not got.equals(windows(stamps(at_floor)), null_equal=True)


def test_eval_leaves_out_a_row_weighted_below_the_floor() -> None:
    """The weighted scores mirror the bank: a row it skips is left out."""
    df = frame()
    out = rp.ModelBank([spec("gram")]).fit_predict(df)
    scored = df.with_columns(out)

    def score(w: float) -> pl.DataFrame:
        return rp.eval.sums(weighted_at(scored, ROWS, w), "gram", weight="w")

    assert score(BELOW[0]).equals(score(PAST))
    assert not score(FLOOR).equals(score(PAST))


# --- a float clock ------------------------------------------------------------

EDGE = 1e100
OVER = math.nextafter(EDGE, math.inf)


def clocked(last: float, first: float = -EDGE) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "t": [first, -1.0, 0.0, 1.0, last],
            "x0": [0.1, 0.2, -0.3, 0.4, 0.5],
            "y": [1.0, 2.0, 0.5, 1.5, 1.0],
            "g": ["a"] * 5,
            "series": ["a", "b", "a", "b", "a"],
        }
    )


def clock_spec(**kw: Any) -> Any:
    return rh.spec.ewridge(
        "c", targets=["y"], features=["x0"], half_life=1.0, clock="t", gap_cap=1e300, **kw
    )


def test_a_float_clock_of_1e100_runs_and_the_next_double_is_refused_by_the_bank() -> None:
    """THY-22 (3): two clocks within 1e100 are at most 2e100 apart, so a
    span is a double; past it, ``1e308 - (-1e308)`` was infinite and evicted
    rows inside a window."""
    out = rp.ModelBank([clock_spec()]).fit_predict(clocked(EDGE))
    assert out.height == 5
    with pytest.raises(Exception, match=r"past 1e100 in magnitude, the largest a float clock"):
        rp.ModelBank([clock_spec()]).fit_predict(clocked(OVER))
    with pytest.raises(Exception, match=r"past 1e100 in magnitude"):
        rp.ModelBank([clock_spec()]).fit_predict(clocked(EDGE, first=-OVER))


def test_a_label_time_past_1e100_never_arrives() -> None:
    """Row 1's label time at 1e100 arrives at the last row, whose clock is
    1e100, and is learned there; one past it never arrives, as a NaN one
    does, outputs and state to the bit."""
    df = clocked(EDGE).with_columns(lt=pl.Series([-EDGE, 1.0, 1.0, 2.0, EDGE]))
    spec_ = clock_spec(label_clock="lt")

    def at(v: float) -> tuple[pl.DataFrame, bytes]:
        bank = rp.ModelBank([spec_])
        lt = pl.when(pl.int_range(pl.len()) == 1).then(v).otherwise("lt")
        out = bank.fit_predict(df.with_columns(lt=lt))["c"].struct.unnest()
        return out, bank.save_bytes()

    never = at(float("nan"))
    past = at(OVER)
    assert past[0].equals(never[0], null_equal=True) and past[1] == never[1]
    assert at(EDGE)[1] != never[1]


@pytest.mark.parametrize(
    "surface",
    ["with_windows", "bars", "refresh_time", "merge"],
)
def test_every_stream_function_refuses_a_float_clock_past_1e100(surface: str) -> None:
    def run(last: float, first: float = -EDGE) -> object:
        df = clocked(last, first)
        if surface == "with_windows":
            return rp.stream.with_windows(
                df.lazy(), m=rp.ops.cross_mean("x0"), clock="t", gap_cap=1e9, group="g"
            ).collect()
        if surface == "bars":
            return rp.stream.bars(df.lazy(), kind="count", threshold=2, clock="t").collect()
        if surface == "refresh_time":
            return stream.refresh_time(df, series="series", names=["a", "b"], clock="t", value="y")
        return rp.stream.merge(df, clock="t")

    run(EDGE)
    with pytest.raises(Exception, match="past 1e100 in magnitude"):
        run(OVER)
    with pytest.raises(Exception, match="past 1e100 in magnitude"):
        run(EDGE, first=-OVER)


def test_eval_windows_leave_out_a_float_clock_past_1e100() -> None:
    df = frame(n=40)
    scored = df.with_columns(rp.ModelBank([spec("gram")]).fit_predict(df))

    def windows_at(v: float) -> pl.DataFrame:
        t = pl.when(pl.int_range(pl.len()) == 39).then(v).otherwise("t")
        return rp.eval.window_metrics(scored.with_columns(t=t), "gram", clock="t", every=10.0)

    assert windows_at(OVER).equals(windows_at(float("inf")))
    assert not windows_at(EDGE).equals(windows_at(float("inf")))
