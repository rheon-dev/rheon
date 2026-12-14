"""``rp.ops.ewm_quantile``: the exponentially weighted quantile of a column over
a window of the stream's clock (docs/PLAN.md task 272 (d)).

The operator reads each value as the bucket it falls in, each bucket
spanning a ratio of ``e**(1/64)``, so it is held to numpy's weighted
quantile (``np.quantile(..., weights=, method="inverted_cdf")``: the
smallest value whose share of the weight at or below it reaches the level)
within the sketch's relative accuracy, ``tanh(1/128)``, over the window the
other operators hold, each row weighing ``lam**|t_j - t|``. The EW-MAD
recipe is held to statsmodels' MAD over an evenly weighted window, and the
rest is the stream's own rules: chunk invariance, a save and a load, nulls,
``min_samples``, and a scale of a target that leaves the row's own label
out.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm
from statsmodels.robust.scale import mad

from rheon import polars as rp

TIER = "mixed"

#: The sketch's relative accuracy: ``tanh(1 / 128)``.
ALPHA = math.tanh(1 / 128)

#: ``Φ⁻¹(3/4)``, the MAD of a standard normal.
Z75 = 0.6744897501960817


def stream(n: int, seed: int, *, repeats: bool = True, shift_at: int | None = None) -> pl.DataFrame:
    """Irregular stamps (repeated ones too, with ``repeats``), signed values
    over several decades with nulls and an exact zero or two, and a level
    shift of +50 from row ``shift_at``."""
    rng = np.random.default_rng(seed)
    steps = rng.choice([0.0, 0.5, 1.0, 1.0, 2.0, 3.5], n) if repeats else rng.uniform(0.2, 2.0, n)
    t = np.cumsum(steps)
    x = rng.standard_normal(n) * 10.0 ** rng.integers(-3, 3, n)
    if shift_at is not None:
        x[shift_at:] += 50.0
    x[rng.random(n) < 0.1] = np.nan
    x[rng.random(n) < 0.01] = 0.0
    return pl.DataFrame({"t": t, "x": x}).with_columns(pl.col("x").fill_nan(None))


def members(
    t: np.ndarray, i: int, *, window: float | None, closed: str, forward: bool
) -> np.ndarray:
    """The rows in row ``i``'s window, as Polars' rolling windows hold them:
    a set of timestamps, ``closed`` saying which ends are in."""
    near = closed in (("left", "both") if forward else ("right", "both"))
    far = closed in (("right", "both") if forward else ("left", "both"))
    d = t - t[i] if forward else t[i] - t
    keep = d >= 0 if near else d > 0
    if window is not None:
        keep &= d <= window if far else d < window
    return np.flatnonzero(keep)


def oracle(
    df: pl.DataFrame,
    q: float,
    *,
    half_life: float,
    window: float | None = None,
    closed: str = "right",
    forward: bool = False,
) -> list[float | None]:
    """Row by row, numpy's weighted quantile at ``q`` over the window's
    values, each weighing ``2 ** (-|t_j - t| / half_life)``. A forward window
    no later row has closed is unresolved: null, unless its far edge is the
    last row, under ``"right"`` or ``"both"``."""
    t = df["t"].to_numpy()
    x = df["x"].to_numpy(allow_copy=True).astype(float)
    out: list[float | None] = []
    for i in range(len(t)):
        if forward:
            past = t > t[i] + window if closed in ("right", "both") else t >= t[i] + window
            # Whole too when, under "right" or "both", its far edge is the last row.
            edge = closed in ("right", "both") and t[-1] == t[i] + window
            if not past.any() and not edge:
                out.append(None)
                continue
        m = members(t, i, window=window, closed=closed, forward=forward)
        m = m[~np.isnan(x[m])]
        if len(m) == 0:
            out.append(None)
            continue
        w = 2.0 ** (-np.abs(t[m] - t[i]) / half_life)
        out.append(float(np.quantile(x[m], q, weights=w, method="inverted_cdf")))
    return out


def within(got: list[float | None], want: list[float | None]) -> list[tuple[int, Any, Any]]:
    """The rows where the operator is not within the sketch's accuracy of the
    oracle, a null where the other has a value included. A magnitude below
    the smallest normal double reads 0."""
    bad = []
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if (g is None) != (w is None):
            bad.append((i, g, w))
        elif w is not None and g is not None:
            if abs(w) < 2.2250738585072014e-308:
                ok = g == 0.0
            else:
                ok = abs(g - w) <= ALPHA * abs(w) * (1 + 1e-12)
            if not ok:
                bad.append((i, g, w))
    return bad


CLOCK = {"clock": "t", "gap_cap": 1e9}


def _first_anchor(df: pl.DataFrame, col: str = "x") -> float:
    vals = df[col].drop_nulls().to_numpy()
    for v in vals:
        if math.isfinite(float(v)):
            return float(v)
    return 0.0


@pytest.mark.parametrize("q", [0.02, 0.25, 0.5, 0.8, 0.99])
def test_the_running_quantile_is_numpys_weighted_quantile(q: float) -> None:
    """With no window every row since the start counts, decayed: through a
    level shift, nulls, zeros and repeated stamps, every row is within the
    sketch's accuracy of numpy's weighted quantile under both the default
    ``center="first"`` and explicit ``center=0.0``, and the level shift
    shows (the median crosses to the new level within a few half-lives)."""
    df = stream(600, 1, shift_at=300)
    res = rp.stream.with_windows(
        df,
        y=rp.ops.ewm_quantile("x", quantile=q, half_life=4.0),
        y0=rp.ops.ewm_quantile("x", quantile=q, half_life=4.0, center=0.0),
        **CLOCK,
    )
    want = oracle(df, q, half_life=4.0)
    out = res["y"].to_list()
    assert _within_centered(out, want, _first_anchor(df)) == []
    assert within(res["y0"].to_list(), want) == []
    if q == 0.5:
        assert out[290] < 10 and out[-1] > 40, (out[290], out[-1])


@pytest.mark.parametrize("closed", ["right", "left", "both", "none"])
@pytest.mark.parametrize("q", [0.1, 0.5, 0.9])
def test_a_windowed_quantile_is_numpys_over_the_rows_a_window_holds(closed: str, q: float) -> None:
    """A hard window holds the rows the other operators' windows hold, per
    ``closed``, each weighed by its decay: rows leaving it take their weight
    with them, so the quantile after the shift is the new level's alone."""
    df = stream(500, 2, shift_at=250)
    res = rp.stream.with_windows(
        df,
        y=rp.ops.ewm_quantile("x", quantile=q, half_life=6.0, window_size=15.0, closed=closed),
        y0=rp.ops.ewm_quantile(
            "x", quantile=q, half_life=6.0, window_size=15.0, closed=closed, center=0.0
        ),
        **CLOCK,
    )
    want = oracle(df, q, half_life=6.0, window=15.0, closed=closed)
    out = res["y"].to_list()
    assert _within_centered(out, want, _first_anchor(df)) == []
    assert within(res["y0"].to_list(), want) == []
    # Once the window holds only rows after the shift, the median is the new
    # level's.
    if q == 0.5:
        shift = df["t"][250]
        rows = list(zip(out, df["t"], strict=True))
        before = [v for v, ti in rows if ti < shift and v is not None]
        after = [v for v, ti in rows if ti > shift + 15.0 and v is not None]
        assert abs(np.median(before)) < 5 and 45 < np.median(after) < 55


@pytest.mark.parametrize("closed", ["right", "left", "both", "none"])
def test_a_quantile_looking_ahead_is_numpys_over_the_rows_after(closed: str) -> None:
    """``reverse=True``: the rows after each row, at most ``window_size``
    later, each weighing ``lam**(t_j - t)``."""
    df = stream(400, 3, shift_at=200)
    res = rp.stream.with_windows(
        df,
        y=rp.ops.ewm_quantile(
            "x", quantile=0.3, half_life=3.0, window_size=8.0, closed=closed, reverse=True
        ),
        y0=rp.ops.ewm_quantile(
            "x",
            quantile=0.3,
            half_life=3.0,
            window_size=8.0,
            closed=closed,
            reverse=True,
            center=0.0,
        ),
        **CLOCK,
    )
    want = oracle(df, 0.3, half_life=3.0, window=8.0, closed=closed, forward=True)
    out = res["y"].to_list()
    assert _within_centered(out, want, _first_anchor(df)) == []
    assert within(res["y0"].to_list(), want) == []
    assert sum(v is not None for v in out) > 300


def test_an_even_window_is_the_rolling_quantile_and_the_ew_mad_is_statsmodels_mad() -> None:
    """``half_life=inf`` weighs the window evenly. On a unit clock a window
    of 101 holds the last 101 rows, and the recipe -- the median of ``|r|``
    over ``Φ⁻¹(3/4)`` with ``center=0.0`` -- is statsmodels' MAD about 0 of
    those rows, within the sketch's relative accuracy; the constant is scipy's
    ``norm.ppf(0.75)``."""
    assert abs(norm.ppf(0.75) - Z75) <= 1e-15
    rng = np.random.default_rng(4)
    r = rng.standard_normal(1500) * 2.0
    r[rng.random(1500) < 0.05] = 40.0  # wild rows, a twentieth of them
    df = pl.DataFrame({"t": np.arange(1500.0), "r": r})
    out = rp.stream.with_windows(
        df,
        scale=rp.ops.ewm_quantile(
            pl.col("r").abs(), quantile=0.5, half_life=math.inf, window_size=101.0, center=0.0
        )
        / Z75,
        **CLOCK,
    )["scale"].to_numpy()
    for i in range(100, 1500, 7):
        want = mad(r[i - 100 : i + 1], c=Z75, center=0.0)
        assert abs(out[i] - want) <= ALPHA * want * (1 + 1e-12), (i, out[i], want)
    # The wild rows barely move it: about 2.1, against a root mean square
    # of about 9.
    assert 1.8 < np.median(out[100:]) < 2.4
    assert np.sqrt(np.mean(r**2)) > 8


def test_a_scale_of_a_target_leaves_the_rows_own_label_out_under_closed_left() -> None:
    """Under ``closed="left"`` the row's own value is outside its window, so
    a weight from a target's scale never reads the label it weighs: a wild
    label does not move its own row's scale, and moves the next row's. (A
    row weighs ``1 - lam``, 0.067 of a window at a half-life of 10, so the
    0.95 quantile reaches one wild row.)"""
    t = np.arange(60.0)
    y = np.sin(t)
    y[40] = 1e6
    df = pl.DataFrame({"t": t, "y": y})
    kw = {"quantile": 0.95, "half_life": 10.0}
    out = rp.stream.with_windows(
        df,
        left=rp.ops.ewm_quantile(pl.col("y").abs(), **kw, closed="left"),
        right=rp.ops.ewm_quantile(pl.col("y").abs(), **kw),
        **CLOCK,
    )
    left, right = out["left"].to_list(), out["right"].to_list()
    assert left[0] is None and left[40] < 2 and left[41] > 1e5
    assert right[40] > 1e5
    # The left window at row i is the right window at row i - 1.
    assert left[1:] == right[:-1]


def test_nulls_count_for_nothing_and_min_samples_counts_values() -> None:
    """A null row gives the window as it stands; ``min_samples`` nulls a
    window with fewer values."""
    df = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "x": [5.0, None, 1.0, None, 3.0]})
    out = rp.stream.with_windows(
        df,
        a=rp.ops.ewm_quantile("x", quantile=0.5, half_life=math.inf),
        b=rp.ops.ewm_quantile("x", quantile=0.5, half_life=math.inf, min_samples=2),
        **CLOCK,
    )
    a, b = out["a"].to_list(), out["b"].to_list()
    assert _within_centered(a, [5.0, 5.0, 1.0, 1.0, 3.0], 5.0) == []
    assert b[:2] == [None, None] and _within_centered(b[2:], [1.0, 1.0, 3.0], 5.0) == []


def mixed() -> dict[str, pl.Expr]:
    h = {"half_life": 2.0}
    return {
        "run": rp.ops.ewm_quantile("x", quantile=0.5, **h),
        "win": rp.ops.ewm_quantile(pl.col("x").abs(), quantile=0.9, **h, window_size=5.0),
        "left": rp.ops.ewm_quantile("x", quantile=0.2, **h, window_size=4.0, closed="left"),
        "ahead": rp.ops.ewm_quantile("x", quantile=0.7, **h, window_size=4.0, reverse=True),
    }


def frame(n: int, seed: int) -> pl.DataFrame:
    df = stream(n, seed, shift_at=n // 2)
    g = np.random.default_rng(seed).integers(0, 3, n)
    return df.with_columns(g=pl.Series([f"g{k}" for k in g]))


@pytest.mark.parametrize("rows", [1, 7, 600])
def test_chunking_changes_no_bit(rows: int) -> None:
    df = frame(1500, 5)
    kw: dict[str, Any] = {"clock": "t", "gap_cap": 20.0, "group": "g"}
    one = rp.stream.with_windows(df, **mixed(), **kw, chunk_size=100_000)
    out = rp.stream.with_windows(df, **mixed(), **kw, chunk_size=rows)
    assert out.equals(one)
    # Each operator is valued on most rows: a window of 4 within one of three
    # groups is empty on many.
    assert all(one[c].null_count() < 0.6 * len(one) for c in mixed())


def test_a_save_and_load_at_any_row_is_one_run(tmp_path: Any) -> None:
    df = frame(300, 6)
    kw: dict[str, Any] = {"clock": "t", "gap_cap": 20.0, "group": "g"}
    one = rp.stream.with_windows(df, **mixed(), **kw)
    for at in (1, 2, 37, 151, 299):
        state = tmp_path / f"q{at}.state"
        first = rp.stream.with_windows(df[:at], **mixed(), **kw, save_state=state)
        second = rp.stream.with_windows(df[at:], **mixed(), **kw, load_state=state)
        assert pl.concat([first, second]).equals(one), at


def test_a_quantiles_parameters_are_checked_by_name() -> None:
    for bad, err, says in [
        ({"quantile": 0.0}, ValueError, "quantile must be above 0 and below 1, but it is 0.0"),
        ({"quantile": 1}, ValueError, "but it is 1"),
        ({"quantile": math.nan}, ValueError, "but it is nan"),
        ({"quantile": True}, TypeError, "quantile must be a number, but it is of type bool"),
        ({"quantile": "0.5"}, TypeError, "but it is of type str"),
    ]:
        with pytest.raises(err, match=says):
            rp.ops.ewm_quantile("x", half_life=1.0, **bad)
    with pytest.raises(ValueError, match="rp.ops.ewm_quantile: reverse=True needs window_size"):
        rp.ops.ewm_quantile("x", quantile=0.5, half_life=1.0, reverse=True)
    with pytest.raises(ValueError, match="the input holds another window operator"):
        rp.ops.ewm_quantile(rp.ops.ewm_mean("x", half_life=1.0), quantile=0.5, half_life=1.0)
    with pytest.raises(TypeError):
        rp.ops.ewm_quantile("x", half_life=1.0)  # type: ignore[call-arg]


def test_two_levels_are_two_columns_and_one_asked_twice_is_one() -> None:
    a = rp.ops.ewm_quantile("x", quantile=0.5, half_life=1.0)
    b = rp.ops.ewm_quantile("x", quantile=0.5, half_life=1.0)
    c = rp.ops.ewm_quantile("x", quantile=0.6, half_life=1.0)
    assert a.meta.output_name() == b.meta.output_name() != c.meta.output_name()


def test_a_quantile_looking_ahead_is_a_target_the_bank_learns_as_its_column() -> None:
    """``reverse=True`` makes a target: the bank resolves it in its own
    window core, and learns each row once the window and the embargo have
    passed, giving what the same target as a column (``like=``) gives."""
    rng = np.random.default_rng(8)
    n = 400
    x0 = rng.standard_normal(n)
    df = pl.DataFrame(
        {"t": np.cumsum(rng.uniform(0.5, 1.5, n)), "x0": x0, "y": 2 * x0 + rng.standard_normal(n)}
    )
    fwd = rp.ops.ewm_quantile("y", quantile=0.5, half_life=3.0, window_size=6.0, reverse=True)
    kw: dict[str, Any] = {"clock": "t", "gap_cap": 50.0, "half_life": 40.0, "embargo": 8.0}
    spec = rp.spec.ewridge("m", targets=[fwd.alias("fwd_med")], features=["x0"], **kw)
    by_expr = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_fwd_med")
    column = rp.stream.with_windows(df, fwd.alias("fwd_med"), like=spec)
    by_col = rp.spec.ewridge("c", targets=["fwd_med"], features=["x0"], **kw)
    by_column = rp.ModelBank([by_col]).fit_predict(column)["c"].struct.field("pred_fwd_med")
    assert by_expr.drop_nulls().len() > 300
    assert by_expr.equals(by_column)


# --------------------------------------------------------------------------
# The level and the input's scale and sign (task 278, batch 24): relations
# no oracle is needed for, each exact because of how the buckets are laid.

#: ``(closed, seed)``: ``("right", 7)`` in the essentials, the rest extended.
_GRID = [
    pytest.param(
        closed,
        seed,
        marks=()
        if (closed, seed) == ("right", 7)
        else pytest.mark.extended(reason="a grid: every closed on three seeds"),
    )
    for closed in ("right", "left", "both", "none")
    for seed in (7, 8, 9)
]

#: The levels, ``1/pi`` among them, and their mirrors ``1 - q``.
LEVELS = (0.01, 0.1, 0.25, 1 / math.pi, 0.5, 0.75, 0.9, 0.99)


def _levels(
    df: pl.DataFrame,
    input: Any,
    qs: Any,
    *,
    closed: str,
    ahead: bool,
    center: float | str = "first",
) -> list[list[Any]]:
    """Each level's column, one call, looking back or ahead."""
    kw: dict[str, Any] = {"half_life": 4.0, "window_size": 9.0, "closed": closed, "center": center}
    out = rp.stream.with_windows(
        df,
        **{
            f"q{j}": rp.ops.ewm_quantile(input, quantile=q, **kw, reverse=ahead)
            for j, q in enumerate(qs)
        },
        **CLOCK,
    )
    return [out[f"q{j}"].to_list() for j in range(len(qs))]


@pytest.mark.parametrize(("closed", "seed"), _GRID)
def test_the_quantile_is_monotone_in_its_level(closed: str, seed: int) -> None:
    """A higher level never gives a lower value, on any row, looking back or
    ahead, with no allowance for the sketch: every level reads the same
    window's buckets, and the bucket a higher level lands in is at or above
    a lower one's. The same rows are null at every level."""
    df = stream(400, seed)
    for ahead in (False, True):
        cols = _levels(df, "x", LEVELS, closed=closed, ahead=ahead)
        for lo, hi, a, b in zip(LEVELS, LEVELS[1:], cols, cols[1:], strict=False):
            assert [v is None for v in a] == [v is None for v in b], (ahead, lo, hi)
            assert all(u is None or u <= v for u, v in zip(a, b, strict=True)), (ahead, lo, hi)
        # The levels do spread: the 0.01 and the 0.99 differ on most rows.
        spread = sum(u != v for u, v in zip(cols[0], cols[-1], strict=True) if u is not None)
        assert spread > 250, (ahead, spread)


@pytest.mark.parametrize(("closed", "seed"), _GRID)
def test_the_quantile_scales_with_its_input_and_mirrors_with_its_sign(
    closed: str, seed: int
) -> None:
    """``Q_q(c x) = c Q_q(x)`` for ``c > 0`` and ``Q_q(-x) = -Q_{1-q}(x)``.

    A bucket is ``floor(64 (e + m - 1))`` of ``|x| = m 2^e``, and a negative
    value goes by its magnitude's bucket, so a power of 2 moves every value
    a whole number of octaves and a sign flip mirrors the buckets: both to
    the bit. Any other ``c`` re-buckets the values, each answer within
    ``ALPHA`` of the exact quantile, which scales exactly, so the two
    within ``2 ALPHA`` of each other (measured 2026-10-25: 0.0128 at worst
    against 0.0156). The sign holds to the bit only where no cumulative
    weight is exactly ``(1 - q) W``: at such a tie the inverted cdf takes
    the lower value either way, so at ``q = 0.5`` a window ahead holding two
    rows of one stamp, each half the weight, gives ``a`` for ``[a, b]`` and
    ``-b`` for ``[-b, -a]`` (seed 7, row 178, as numpy's ``inverted_cdf``
    gives too). On these steps, multiples of 0.5, every weight is a power
    of ``2 ** (1/8)``, so a level such as ``1 / sqrt(2)`` is a share of
    them as well (seed 8, ``closed="left"``, row 116: the two sides took
    the two neighbours of the tie). The levels here are from ``pi`` and
    ``e``, which no such share meets."""
    df = stream(400, seed)
    qs = (1 / (3 * math.pi), 1 / math.pi, 1 / math.e, 2 / math.e)
    anchor = _first_anchor(df)
    for ahead in (False, True):
        kw = {"closed": closed, "ahead": ahead}
        base = _levels(df, "x", qs, **kw)
        base0 = _levels(df, "x", qs, **kw, center=0.0)
        assert sum(v is not None for v in base[0]) > 300
        for c in (2.0, 0.25, 2.0**40, 2.0**-30, 3.0, 1e-6, 1e6):
            for q, a, b in zip(qs, base, _levels(df, pl.col("x") * c, qs, **kw), strict=True):
                assert [v is None for v in a] == [v is None for v in b], (ahead, c, q)
                pairs = [(u, v) for u, v in zip(a, b, strict=True) if u is not None]
                if math.log2(c).is_integer():
                    assert all(v == c * u for u, v in pairs), (ahead, c, q)
                else:
                    assert all(
                        abs(v - c * u) <= 2 * ALPHA * abs(c * (u - anchor)) + 1e-12 * abs(c * u)
                        for u, v in pairs
                    ), (ahead, c, q)
            if not math.log2(c).is_integer():
                for q, a, b in zip(
                    qs, base0, _levels(df, pl.col("x") * c, qs, **kw, center=0.0), strict=True
                ):
                    pairs = [(u, v) for u, v in zip(a, b, strict=True) if u is not None]
                    assert all(abs(v - c * u) <= 2 * ALPHA * abs(c * u) for u, v in pairs), (
                        ahead,
                        c,
                        q,
                    )
        mirrored = _levels(df, -pl.col("x"), [1 - q for q in qs], **kw)
        for q, a, b in zip(qs, base, mirrored, strict=True):
            assert [None if v is None else -v for v in b] == a, (ahead, q)


# --------------------------------------------------------------------------
# Value-scale anchoring (`center=`): WIN-01 / FABLE-B F14.


def _within_centered(
    got: list[float | None], want: list[float | None], anchor: float
) -> list[tuple[int, Any, Any]]:
    """Rows where ``got`` misses ``want`` by more than ``ALPHA * |want - anchor|``."""
    bad = []
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if (g is None) != (w is None):
            bad.append((i, g, w))
        elif w is not None and g is not None:
            d = abs(w - anchor)
            if d < 2.2250738585072014e-308:
                ok = abs(g - anchor) <= 1e-15 * max(1.0, abs(anchor))
            else:
                ok = abs(g - w) <= ALPHA * d * (1 + 1e-12) + 1e-12 * max(1.0, abs(w))
            if not ok:
                bad.append((i, g, w))
    return bad


def test_center_repairs_offset_price_series_and_random_walk() -> None:
    """On an interval-scale series far from zero (price 100, sd 0.05), explicit
    ``center=0.0`` quantizes in ~1% of the level (6–10 sd error), whereas the
    default ``center="first"`` and explicit ``center=100.0`` keep median error
    <= 0.01 sd against ``numpy.quantile(..., method="inverted_cdf", weights=...)``.
    On a random walk from 100 (step 0.01), the default cuts median error below
    0.02 sd while respecting the exact ``ALPHA * |x - c|`` bound on every read.
    Zero-mean returns stay accurate under both default and ``center=0.0``, and
    default matches explicit ``center="first"`` to the bit."""
    rng = np.random.default_rng(3)
    n = 4_000
    w_len = 1_000
    price = 100.0 + 0.05 * rng.standard_normal(n)
    rw = 100.0 + np.cumsum(0.01 * rng.standard_normal(n))
    ret = 1e-3 * rng.standard_normal(n)
    t = np.arange(float(n))

    # 1. Stationary offset price series: running + windowed (unweighted & decayed)
    df_p = pl.DataFrame({"t": t, "x": price})
    out_p = rp.stream.with_windows(
        df_p,
        q50_zero=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=math.inf, window_size=float(w_len), center=0.0
        ),
        q05_fixed=rp.ops.ewm_quantile(
            "x", quantile=0.05, half_life=math.inf, window_size=float(w_len), center=100.0
        ),
        q50_fixed=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=math.inf, window_size=float(w_len), center=100.0
        ),
        q95_fixed=rp.ops.ewm_quantile(
            "x", quantile=0.95, half_life=math.inf, window_size=float(w_len), center=100.0
        ),
        q05_first=rp.ops.ewm_quantile(
            "x", quantile=0.05, half_life=math.inf, window_size=float(w_len)
        ),
        q50_first=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=math.inf, window_size=float(w_len)
        ),
        q95_first=rp.ops.ewm_quantile(
            "x", quantile=0.95, half_life=math.inf, window_size=float(w_len)
        ),
        q50_decayed=rp.ops.ewm_quantile("x", quantile=0.5, half_life=200.0),
        **CLOCK,
    )
    err_zero, err_fixed, err_first, err_decayed = [], [], [], []
    first_anchor = float(price[0])
    for i in range(w_len, n, 100):
        win = price[i - w_len + 1 : i + 1]
        sd = float(win.std())
        ex50 = float(np.quantile(win, 0.5, method="inverted_cdf"))
        err_zero.append(abs(out_p["q50_zero"][i] - ex50) / sd)
        for q, cf, cr in (
            (0.05, "q05_fixed", "q05_first"),
            (0.5, "q50_fixed", "q50_first"),
            (0.95, "q95_fixed", "q95_first"),
        ):
            ex = float(np.quantile(win, q, method="inverted_cdf"))
            gf, gr = out_p[cf][i], out_p[cr][i]
            err_fixed.append(abs(gf - ex) / sd)
            err_first.append(abs(gr - ex) / sd)
            assert abs(gf - ex) <= ALPHA * abs(ex - 100.0) * (1 + 1e-12) + 1e-12 * abs(ex)
            assert abs(gr - ex) <= ALPHA * abs(ex - first_anchor) * (1 + 1e-12) + 1e-12 * abs(ex)
        # Running decayed oracle at i
        w_dec = 2.0 ** (-(i - np.arange(i + 1)) / 200.0)
        ex_dec = float(np.quantile(price[: i + 1], 0.5, weights=w_dec, method="inverted_cdf"))
        err_decayed.append(abs(out_p["q50_decayed"][i] - ex_dec) / sd)
        assert abs(out_p["q50_decayed"][i] - ex_dec) <= ALPHA * abs(ex_dec - first_anchor) * (
            1 + 1e-12
        ) + 1e-12 * abs(ex_dec)

    assert float(np.median(err_zero)) > 5.0
    assert float(np.median(err_fixed)) <= 0.01
    assert float(np.median(err_first)) <= 0.01
    assert float(np.median(err_decayed)) <= 0.01

    # 2. Price random walk
    df_rw = pl.DataFrame({"t": t, "x": rw})
    out_rw = rp.stream.with_windows(
        df_rw,
        q50_zero=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=math.inf, window_size=float(w_len), center=0.0
        ),
        q50_first=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=math.inf, window_size=float(w_len)
        ),
        **CLOCK,
    )
    rw_zero, rw_first = [], []
    rw_anchor = float(rw[0])
    for i in range(w_len, n, 100):
        win = rw[i - w_len + 1 : i + 1]
        sd = float(win.std())
        ex = float(np.quantile(win, 0.5, method="inverted_cdf"))
        rw_zero.append(abs(out_rw["q50_zero"][i] - ex) / sd)
        g = out_rw["q50_first"][i]
        rw_first.append(abs(g - ex) / sd)
        assert abs(g - ex) <= ALPHA * abs(ex - rw_anchor) * (1 + 1e-12) + 1e-12 * abs(ex)
    assert float(np.median(rw_zero)) > 1.0
    assert float(np.median(rw_first)) < 0.02

    # 3. Default matches explicit center="first" to the bit; shift x + 1e4 stays within <= 0.01 sd
    df_r = pl.DataFrame({"t": t, "x": ret, "x_shift": ret + 1e4})
    out_r = rp.stream.with_windows(
        df_r,
        dflt=rp.ops.ewm_quantile("x", quantile=0.5, half_life=200.0, window_size=float(w_len)),
        first=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=200.0, window_size=float(w_len), center="first"
        ),
        shifted=rp.ops.ewm_quantile(
            "x_shift", quantile=0.5, half_life=200.0, window_size=float(w_len)
        ),
        shifted_zero=rp.ops.ewm_quantile(
            "x_shift", quantile=0.5, half_life=200.0, window_size=float(w_len), center=0.0
        ),
        **CLOCK,
    )
    assert out_r["dflt"].equals(out_r["first"])
    shift_err = [
        abs((out_r["shifted"][i] - 1e4) - out_r["dflt"][i]) / 1e-3 for i in range(w_len, n, 100)
    ]
    zero_err = [
        abs((out_r["shifted_zero"][i] - 1e4) - out_r["dflt"][i]) / 1e-3
        for i in range(w_len, n, 100)
    ]
    assert max(shift_err) <= 0.01, max(shift_err)
    assert float(np.median(zero_err)) > 1000.0, float(np.median(zero_err))


@pytest.mark.parametrize("closed", ["right", "left", "both", "none"])
@pytest.mark.parametrize("center", [100.0, "first"])
def test_center_exact_bound_across_closed_and_directions(closed: str, center: float | str) -> None:
    """Every read of running, windowed, and forward ``ewm_quantile`` with
    ``center=100.0`` or ``center="first"`` stays within ``ALPHA * |exact - c|``
    of numpy's weighted ``inverted_cdf`` quantile."""
    rng = np.random.default_rng(11)
    n = 300
    t = np.cumsum(rng.choice([0.0, 0.5, 1.0, 2.0], n))
    x = 100.0 + 0.05 * rng.standard_normal(n)
    x[0] = np.nan  # leading null must not anchor "first"
    x[1] = np.nan
    x[rng.random(n) < 0.1] = np.nan
    df = pl.DataFrame({"t": t, "x": x}).with_columns(pl.col("x").fill_nan(None))
    anchor = 100.0 if center == 100.0 else float(x[np.flatnonzero(~np.isnan(x))[0]])

    out = rp.stream.with_windows(
        df,
        run=rp.ops.ewm_quantile("x", quantile=0.5, half_life=5.0, closed=closed, center=center),
        win=rp.ops.ewm_quantile(
            "x", quantile=0.3, half_life=5.0, window_size=12.0, closed=closed, center=center
        ),
        fwd=rp.ops.ewm_quantile(
            "x",
            quantile=0.7,
            half_life=5.0,
            window_size=12.0,
            closed=closed,
            reverse=True,
            center=center,
        ),
        **CLOCK,
    )
    assert (
        _within_centered(
            out["run"].to_list(), oracle(df, 0.5, half_life=5.0, closed=closed), anchor
        )
        == []
    )
    assert (
        _within_centered(
            out["win"].to_list(),
            oracle(df, 0.3, half_life=5.0, window=12.0, closed=closed),
            anchor,
        )
        == []
    )
    assert (
        _within_centered(
            out["fwd"].to_list(),
            oracle(df, 0.7, half_life=5.0, window=12.0, closed=closed, forward=True),
            anchor,
        )
        == []
    )


def test_center_first_is_shift_invariant_and_matches_manual_shift() -> None:
    """Shifting every value by a constant shifts every ``center="first"``
    quantile by that constant to 1e-12 relative, and ``center=c`` matches
    ``c + ewm_quantile(x - c)``."""
    rng = np.random.default_rng(19)
    n = 400
    t = np.cumsum(rng.uniform(0.5, 1.5, n))
    x = rng.standard_normal(n) * 0.25
    shift = 1024.0  # exact power of two avoids float subtraction drift across bucket edges
    df = pl.DataFrame({"t": t, "x": x, "xs": x + shift})
    out = rp.stream.with_windows(
        df,
        a=rp.ops.ewm_quantile("x", quantile=0.5, half_life=10.0, window_size=25.0, center="first"),
        b=rp.ops.ewm_quantile("xs", quantile=0.5, half_life=10.0, window_size=25.0, center="first"),
        fwd_a=rp.ops.ewm_quantile(
            "x", quantile=0.7, half_life=10.0, window_size=20.0, reverse=True, center="first"
        ),
        fwd_b=rp.ops.ewm_quantile(
            "xs", quantile=0.7, half_life=10.0, window_size=20.0, reverse=True, center="first"
        ),
        fixed=rp.ops.ewm_quantile(
            "xs", quantile=0.5, half_life=10.0, window_size=25.0, center=shift
        ),
        manual=shift
        + rp.ops.ewm_quantile(
            pl.col("xs") - shift, quantile=0.5, half_life=10.0, window_size=25.0, center=0.0
        ),
        **CLOCK,
    )
    for ca, cb in (("a", "b"), ("fwd_a", "fwd_b")):
        for u, v in zip(out[ca].to_list(), out[cb].to_list(), strict=True):
            assert (u is None) == (v is None)
            if u is not None and v is not None:
                assert abs((v - u) - shift) <= 1e-12 * max(1.0, abs(v))
    assert out["fixed"].equals(out["manual"])


def test_center_first_ignores_leading_nulls_and_zero_weight_rows_and_keeps_zero_anchor() -> None:
    """Leading nulls and leading zero-weight rows (hard rule 9) never set the
    ``"first"`` anchor; a genuine positive-weight ``0.0`` first row sets the
    anchor to ``0.0`` and is not overwritten by subsequent rows."""
    rng = np.random.default_rng(23)
    n = 120
    vals = 500.0 + 0.05 * rng.standard_normal(n)
    # Prepend leading nulls and leading zero-weight poison rows
    t = np.arange(float(n + 4))
    x = np.concatenate([[np.nan, np.nan, 1e6, -1e6], vals])
    w = np.concatenate([[1.0, 1.0, 0.0, 0.0], np.ones(n)])
    y = np.arange(float(n + 4))
    df = pl.DataFrame({"t": t, "x": x, "w": w, "y": y}).with_columns(pl.col("x").fill_nan(None))
    spec = rp.spec.ewridge(
        "m", targets=["y"], features=["x"], weight="w", half_life=10.0, clock="t", gap_cap=1e9
    )
    formulas = {
        "run": rp.ops.ewm_quantile("x", quantile=0.5, half_life=20.0, center="first"),
        "win": rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=20.0, window_size=30.0, center="first"
        ),
    }
    with_zw = rp.stream.with_windows(df, **formulas, like=spec)
    pos_only = rp.stream.with_windows(df.filter(pl.col("w") > 0.0), **formulas, like=spec)
    # Positive-weight rows must be bit-identical to the stripped stream
    for col in formulas:
        assert with_zw.filter(pl.col("w") > 0.0)[col].equals(pos_only[col])
    # First 4 rows (2 nulls + 2 zero-weight before any valid value) must be null
    assert with_zw["run"][:4].null_count() == 4
    # Row 4 is the first valid positive-weight value: exact match (0 error)
    assert with_zw["run"][4] == float(vals[0])
    # Trailing reads are accurate to spread units (would be ~4000 sd off if anchored at 1e6)
    ex_last = float(
        np.quantile(
            vals[-30:], 0.5, weights=2.0 ** (-np.arange(29, -1, -1) / 20.0), method="inverted_cdf"
        )
    )
    assert abs(with_zw["win"][-1] - ex_last) < 0.01 * float(vals[-30:].std())

    # First valid positive-weight value == 0.0 (and -0.0) anchors at 0.0 and stays at 0.0
    for z in (0.0, -0.0):
        df0 = pl.DataFrame({"t": [0.0, 1.0, 2.0], "x": [z, 100.0, 100.0]})
        out0 = rp.stream.with_windows(
            df0,
            f=rp.ops.ewm_quantile(
                "x", quantile=0.9, half_life=math.inf, window_size=5.0, center="first"
            ),
            z=rp.ops.ewm_quantile(
                "x", quantile=0.9, half_life=math.inf, window_size=5.0, center=0.0
            ),
            **CLOCK,
        )
        assert out0["f"].equals(out0["z"])


@pytest.mark.parametrize("reset_kind", ["session", "gap", "step_back"])
def test_center_first_reanchors_after_session_gap_and_step_back_resets(reset_kind: str) -> None:
    """Every stretch boundary (session change, gap past ``gap_cap``, or clock
    step-back past ``restart_after_step_back``) clears the ``"first"`` anchor
    so the new stretch at a completely different level re-anchors cleanly."""
    rng = np.random.default_rng(31)
    m = 120
    s1 = 100.0 + 0.05 * rng.standard_normal(m)
    s2 = 5000.0 + 0.05 * rng.standard_normal(m)
    x = np.concatenate([s1, s2])
    t1 = np.arange(float(m))
    if reset_kind == "session":
        t = np.concatenate([t1, t1 + m])
        sess = ["a"] * m + ["b"] * m
        kw: dict[str, Any] = {"clock": "t", "gap_cap": 1e9, "session": "s"}
        df = pl.DataFrame({"t": t, "s": sess, "x": x})
    elif reset_kind == "gap":
        t = np.concatenate([t1, t1 + m + 1000.0])
        kw = {"clock": "t", "gap_cap": 50.0}
        df = pl.DataFrame({"t": t, "x": x})
    else:
        t = np.concatenate([t1, t1])  # steps back from 119 to 0 (> restart_after_step_back=10)
        kw = {"clock": "t", "gap_cap": 1e9, "restart_after_step_back": 10.0}
        df = pl.DataFrame({"t": t, "x": x})

    out = rp.stream.with_windows(
        df,
        run=rp.ops.ewm_quantile("x", quantile=0.5, half_life=20.0, center="first"),
        win=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=math.inf, window_size=40.0, center="first"
        ),
        fwd=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=math.inf, window_size=20.0, reverse=True, center="first"
        ),
        **kw,
    )
    # First row of stretch 2 must anchor exactly at s2[0]
    assert out["run"][m] == float(s2[0])
    assert out["win"][m] == float(s2[0])
    # Inside stretch 2 (where old anchor 100 would cause ~38 = 760 sd error), error <= 0.01 sd
    ex2 = float(np.quantile(s2[-40:], 0.5, method="inverted_cdf"))
    assert abs(out["win"][-1] - ex2) < 0.02 * float(s2[-40:].std())
    ex_fwd = float(np.quantile(s2[11:31], 0.5, method="inverted_cdf"))
    assert abs(out["fwd"][m + 10] - ex_fwd) < 0.02 * float(s2[11:31].std())


def test_center_first_is_independent_across_groups() -> None:
    """Each group maintains its own ``"first"`` anchor independently."""
    rng = np.random.default_rng(41)
    levels = {"a": 100.0, "b": 5000.0, "c": -250.0}
    n_per = 150
    rows_t, rows_g, rows_x = [], [], []
    per_group: dict[str, list[float]] = {g: [] for g in levels}
    for i in range(n_per):
        for g, lvl in levels.items():
            v = float(lvl + 0.05 * rng.standard_normal())
            rows_t.append(float(i))
            rows_g.append(g)
            rows_x.append(v)
            per_group[g].append(v)
    df = pl.DataFrame({"t": rows_t, "g": rows_g, "x": rows_x})
    out = rp.stream.with_windows(
        df,
        med=rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=math.inf, window_size=50.0, center="first"
        ),
        clock="t",
        gap_cap=1e9,
        group="g",
    )
    for g in levels:
        sub = out.filter(pl.col("g") == g)["med"].to_list()
        xs = np.array(per_group[g])
        assert sub[0] == xs[0]
        ex = float(np.quantile(xs[-50:], 0.5, method="inverted_cdf"))
        assert abs(sub[-1] - ex) < 0.02 * float(xs[-50:].std())


@pytest.mark.parametrize("rows", [1, 7, 137])
def test_center_chunk_and_save_load_invariance_and_formula_target(rows: int, tmp_path: Any) -> None:
    """Chunking and save/load across leading nulls, anchors, resets, groups,
    and forward ``rewm_quantile`` (including as a ``ModelBank`` formula target)
    change no bit."""
    rng = np.random.default_rng(53)
    n = 300
    t = np.cumsum(rng.choice([0.0, 0.5, 1.0, 2.0], n))
    g = [f"g{k}" for k in rng.integers(0, 3, n)]
    sess = ["s1" if i < 150 else "s2" for i in range(n)]
    base = np.where(np.arange(n) < 150, 100.0, 4000.0)
    x = base + 0.05 * rng.standard_normal(n)
    x[:5] = np.nan
    x[150:153] = np.nan
    df = pl.DataFrame(
        {"t": t, "g": g, "s": sess, "x": x, "f0": rng.standard_normal(n)}
    ).with_columns(pl.col("x").fill_nan(None))
    ops_dict = {
        "run_first": rp.ops.ewm_quantile("x", quantile=0.5, half_life=5.0, center="first"),
        "win_first": rp.ops.ewm_quantile(
            "x", quantile=0.9, half_life=5.0, window_size=12.0, center="first"
        ),
        "win_fixed": rp.ops.ewm_quantile(
            "x", quantile=0.25, half_life=5.0, window_size=12.0, closed="left", center=100.0
        ),
        "ahead_first": rp.ops.ewm_quantile(
            "x", quantile=0.7, half_life=5.0, window_size=8.0, reverse=True, center="first"
        ),
    }
    kw: dict[str, Any] = {"clock": "t", "gap_cap": 50.0, "group": "g", "session": "s"}
    one = rp.stream.with_windows(df, **ops_dict, **kw, chunk_size=10_000)
    chunked = rp.stream.with_windows(df, **ops_dict, **kw, chunk_size=rows)
    assert chunked.equals(one)

    if rows == 7:
        for at in (3, 12, 148, 152, 220):
            st = tmp_path / f"qc_{at}.state"
            p1 = rp.stream.with_windows(df[:at], **ops_dict, **kw, save_state=st)
            p2 = rp.stream.with_windows(df[at:], **ops_dict, **kw, load_state=st)
            assert pl.concat([p1, p2]).equals(one), at

        # Forward centered quantile as a ModelBank formula target (with save/load)
        fwd = rp.ops.ewm_quantile(
            "x", quantile=0.5, half_life=4.0, window_size=6.0, reverse=True, center="first"
        )
        spec = rp.spec.ewridge(
            "m",
            targets=[fwd.alias("fq")],
            features=["f0"],
            clock="t",
            gap_cap=50.0,
            group="g",
            session="s",
            session_gap="reset",
            half_life=30.0,
            embargo=8.0,
        )
        whole = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_fq")
        col_df = rp.stream.with_windows(df, fwd.alias("fq"), like=spec)
        by_col = (
            rp.ModelBank(
                [
                    rp.spec.ewridge(
                        "c",
                        targets=["fq"],
                        features=["f0"],
                        clock="t",
                        gap_cap=50.0,
                        group="g",
                        session="s",
                        session_gap="reset",
                        half_life=30.0,
                        embargo=8.0,
                    )
                ]
            )
            .fit_predict(col_df)["c"]
            .struct.field("pred_fq")
        )
        assert whole.equals(by_col)
        b1 = rp.ModelBank([spec])
        out1 = b1.fit_predict(df[:140])["m"].struct.field("pred_fq")
        bst = tmp_path / "bank_qc.state"
        b1.save(bst)
        b2 = rp.ModelBank.load(bst)
        out2 = b2.fit_predict(df[140:])["m"].struct.field("pred_fq")
        assert pl.concat([out1, out2]).equals(whole)


def test_center_default_equals_first_and_domain_refusals() -> None:
    """Default matches explicit ``center="first"``; ``center=0.0``, ``0``, and
    ``-0.0`` share the same zero-centered expression key; non-finite numbers,
    booleans, unrecognized strings, and other types are refused naming
    ``center``."""
    e_default = rp.ops.ewm_quantile("x", quantile=0.5, half_life=4.0)
    e_zero = rp.ops.ewm_quantile("x", quantile=0.5, half_life=4.0, center=0.0)
    e_int0 = rp.ops.ewm_quantile("x", quantile=0.5, half_life=4.0, center=0)
    e_neg0 = rp.ops.ewm_quantile("x", quantile=0.5, half_life=4.0, center=-0.0)
    e_fixed = rp.ops.ewm_quantile("x", quantile=0.5, half_life=4.0, center=100.0)
    e_first = rp.ops.ewm_quantile("x", quantile=0.5, half_life=4.0, center="first")
    assert e_default.meta.output_name() == e_first.meta.output_name()
    assert e_zero.meta.output_name() == e_int0.meta.output_name() == e_neg0.meta.output_name()
    assert (
        len({e_default.meta.output_name(), e_fixed.meta.output_name(), e_zero.meta.output_name()})
        == 3
    )

    for rev_kw in ({}, {"window_size": 5.0, "reverse": True}):
        for bad, err in [
            (math.nan, ValueError),
            (math.inf, ValueError),
            (-math.inf, ValueError),
            ("mean", ValueError),
            ("0", ValueError),
            ("", ValueError),
            ("FIRST", ValueError),
            (True, TypeError),
            (False, TypeError),
            (None, TypeError),
            ([100.0], TypeError),
            ({"c": 1.0}, TypeError),
        ]:
            with pytest.raises(err, match="center"):
                rp.ops.ewm_quantile("x", quantile=0.5, half_life=1.0, center=bad, **rev_kw)  # type: ignore[arg-type]
