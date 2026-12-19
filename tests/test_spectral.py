"""``spectral`` through the bank: its power against scipy's ``periodogram``
of the same rows with the decay's amplitudes as the window, on an even
clock; against the definition written out with numpy on an uneven one; and
what the bank owes every model -- out-of-sample reads, chunk invariance, a
save mid-stream, zero weights and nulls, a break, its refusals and its
output schema (task 491).
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from scipy.signal import lombscargle, periodogram

from rheon import polars as rp

TIER = "essential"


def _signal(n: int, seed: int, step: float = 1.0) -> pl.DataFrame:
    """A level, cycles of period 8 and 3.2 clock units and noise, a row
    every ``step`` clock units."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * step
    y = 3.0 + np.sin(2 * np.pi * t / 8) + 0.5 * np.sin(2 * np.pi * t / 3.2 + 1) + rng.normal(size=n)
    return pl.DataFrame({"t": t, "y": y})


def _out(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df).unnest("s")


@pytest.mark.parametrize("scaling", ["density", "spectrum"])
@pytest.mark.parametrize("h", [float("inf"), 120.0])
def test_the_power_is_scipys_periodogram_with_the_decay_as_window(scaling, h):
    """On an even clock of spacing 0.5 (fs = 2), the power before row ``n``
    is ``periodogram(x - m, fs, window=a, detrend=False, scaling=...)`` of
    the rows before it, ``a`` the decay's amplitudes and ``m`` their
    weighted mean, at frequencies on its grid: the zero frequency, two
    others and the Nyquist."""
    n, step = 1001, 0.5
    df = _signal(n, 1, step)
    rows = n - 1
    grid = np.fft.rfftfreq(rows, d=step)
    ks = [0, 37, 250, rows // 2]
    periods = [float("inf") if k == 0 else 1.0 / grid[k] for k in ks]
    periods = [p for p in periods if np.isfinite(p)]
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=periods, spacing=step, scaling=scaling,
        clock="t", gap_cap=10.0, half_life=h,
    )  # fmt: skip
    last = _out(spec, df)[-1]
    x = df["y"].to_numpy()[:rows]
    age = (rows - 1 - np.arange(rows)) * step
    a = 0.5 ** (age / h)
    m = np.sum(a * x) / np.sum(a)
    f, p = periodogram(x - m, fs=1 / step, window=a, detrend=False, scaling=scaling)
    for j, k in enumerate(ks[1:]):
        got = last[f"power_p{j}_y"][0]
        assert got == pytest.approx(p[k], rel=1e-9), (k, got, p[k])


def test_on_an_uneven_clock_it_is_the_definition():
    """With uneven steps and weights, the power is the definition written out
    with numpy: ``c |Σ a (x - m) e^{-2πi f τ}|² spacing / Σ a²``."""
    n, h = 800, 60.0
    rng = np.random.default_rng(2)
    t = np.cumsum(rng.uniform(0.5, 1.5, n))
    w = rng.uniform(0.5, 1.5, n)
    y = np.sin(2 * np.pi * t / 8) + rng.normal(size=n)
    df = pl.DataFrame({"t": t, "y": y, "w": w})
    periods = [8.0, 3.0]
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=periods, clock="t", gap_cap=10.0, weight="w", half_life=h
    )
    out = _out(spec, df)
    for end in (300, n - 1):
        got = [out[f"power_p{j}_y"][end] for j in range(2)]
        tau, x, ww = t[:end], y[:end], w[:end]
        a = ww * 0.5 ** ((tau[-1] - tau) / h)
        m = np.sum(a * x) / np.sum(a)
        for g, p in zip(got, periods, strict=True):
            z = np.sum(a * (x - m) * np.exp(-2j * np.pi * tau / p))
            assert g == pytest.approx(2 * abs(z) ** 2 / np.sum(a * a), rel=1e-9), end


@pytest.mark.parametrize("detrend", [True, False])
@pytest.mark.parametrize("h", [float("inf"), 90.0])
def test_lomb_scargle_is_scipys_with_the_decay_as_weights(detrend, h):
    """On an uneven clock with weights, the ``"lomb_scargle"`` power before
    row ``end`` is scipy's ``lombscargle(τ, x, 2π/period, normalize=True,
    weights=a, floating_mean=detrend)`` of the rows before it, ``a`` each
    row's weight times its decay; at the clock's cycle, off it, and at a
    period below twice the mean step, which an uneven clock can see."""
    n = 900
    rng = np.random.default_rng(7)
    t = np.cumsum(rng.uniform(0.2, 1.8, n))
    w = rng.uniform(0.5, 1.5, n)
    y = 1.5 + np.sin(2 * np.pi * t / 8) + rng.normal(size=n)
    df = pl.DataFrame({"t": t, "y": y, "w": w})
    periods = [8.0, 21.0, 1.3]
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=periods, method="lomb_scargle", detrend=detrend,
        clock="t", gap_cap=10.0, weight="w", half_life=h,
    )  # fmt: skip
    out = _out(spec, df)
    for end in (200, n - 1):
        tau, x = t[:end], y[:end]
        a = w[:end] * 0.5 ** ((tau[-1] - tau) / h)
        want = lombscargle(
            tau, x, 2 * np.pi / np.array(periods), normalize=True, weights=a,
            floating_mean=detrend,
        )  # fmt: skip
        got = [out[f"power_p{j}_y"][end] for j in range(len(periods))]
        assert got == pytest.approx(list(want), rel=1e-9), end
        assert all(0.0 <= g <= 1.0 for g in got)
    if detrend:
        assert out["power_p0_y"][-1] > 10 * out["power_p1_y"][-1]


@pytest.mark.parametrize("window", [None, 150.0])
@pytest.mark.parametrize("h", [float("inf"), 90.0])
@pytest.mark.parametrize("level", [1e5, 1e8])
def test_lomb_scargle_at_a_level_is_scipys(level, h, window):
    """A series at a level of ``1e5`` or ``1e8`` (a cycle of amplitude 1 and
    noise of 1 on it) reads the power of its spread: scipy's
    ``lombscargle(τ, x - x̄, 2π/period, normalize=True, weights=a,
    floating_mean=True)`` of the rows before each read (inside the window
    under one, cut at the row read's own clock), centred first as
    ``precenter=True`` did, which the floating mean does not see. It was
    withheld on every row from ``1e5``."""
    n = 1200
    rng = np.random.default_rng(13)
    t = np.cumsum(rng.uniform(0.2, 1.8, n))
    w = rng.uniform(0.5, 1.5, n)
    y = level + np.sin(2 * np.pi * t / 8) + rng.normal(size=n)
    df = pl.DataFrame({"t": t, "y": y, "w": w})
    periods = [8.0, 21.0, 1.3]
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=periods, method="lomb_scargle", window_size=window,
        clock="t", gap_cap=10.0, weight="w", half_life=h,
    )  # fmt: skip
    out = _out(spec, df)
    reads = 0
    for end in (60, 700, n - 1):
        # The window is cut at the row read, `t[end]` (PLAN 688).
        keep = np.arange(end) if window is None else np.flatnonzero(t[end] - t[:end] < window)
        tau, x = t[keep], y[keep]
        a = w[keep] * 0.5 ** ((tau[-1] - tau) / h)
        want = lombscargle(
            tau, x - x.mean(), 2 * np.pi / np.array(periods), normalize=True, weights=a,
            floating_mean=True,
        )  # fmt: skip
        got = [out[f"power_p{j}_y"][end] for j in range(len(periods))]
        assert got == pytest.approx(list(want), rel=1e-9), end
        reads += 1
    assert reads == 3


def _jump(n: int, at: int, level: float, seed: int) -> np.ndarray:
    """A cycle of period 5 rows (amplitude 2) and noise of spread 1, about
    0 before row ``at`` and about ``level`` from it."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    return np.where(i < at, 0.0, level) + 2.0 * np.sin(2 * np.pi * i / 5) + rng.normal(size=n)


@pytest.mark.parametrize("window", [15.0, None])
def test_a_jump_to_a_level_is_scipys(window):
    """A series that jumps from 0 to ``1e6`` spreads away reads scipy's
    ``lombscargle`` of the rows before each read, centred first (the
    floating mean does not see a constant): under a window of 15 rows
    once the rows before the jump have left it, and without one across a
    gap of 40 half-lives, which leaves the rows before it ``2^-40`` of
    their weight. In both the sums at the level hold the spread to about
    ``1e-4`` of itself while the guard against a series with no spread no
    longer sees it. They were read as rows that each held their mean: the
    read at the window's cut was withheld and the next 14 off by 13% to
    700%; across the gap the reads were up to 3.7 times the definition's."""
    n, at, h = 110, 40, 10.0
    y = _jump(n, at, 1e6, 17)
    step = np.ones(n)
    if window is None:
        step[at] = 40 * h
    t = np.cumsum(step) - 1.0
    df = pl.DataFrame({"t": t, "y": y})
    periods = [5.0, 1 / 0.45]
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=periods, method="lomb_scargle", window_size=window,
        clock="t", gap_cap=1000.0, half_life=h,
    )  # fmt: skip
    out = _out(spec, df)
    reads = 0
    for end in range(at + 3, n):
        keep = np.arange(end) if window is None else np.flatnonzero(t[end] - t[:end] < window)
        tau, x = t[keep], y[keep]
        a = 0.5 ** ((tau[-1] - tau) / h)
        want = lombscargle(
            tau, x - x.mean(), 2 * np.pi / np.array(periods), normalize=True, weights=a,
            floating_mean=True,
        )  # fmt: skip
        got = [out[f"power_p{j}_y"][end] for j in range(len(periods))]
        assert got == pytest.approx(list(want), rel=1e-3, abs=1e-6), end
        reads += 1
    assert reads == n - at - 3


@pytest.mark.parametrize("level", [1e8, 1e12])
def test_a_jump_past_the_sums_is_scipys(level):
    """A window of 15 rows that jumps to a level of ``1e8`` or ``1e12``,
    past where its sum of squares keeps the spread (``1/sqrt(8 eps n)``,
    ``6e6`` at 14 rows): each block holds its one row to an ulp, so the
    window is rebuilt about its mean where the rows before the jump leave
    it, and every read from the first full window is scipy's
    ``lombscargle`` of the window's rows, centred first. They were set to
    rows of one value, 25 times the definition (PLAN 798)."""
    n, at, h = 110, 40, 10.0
    y = _jump(n, at, level, 17)
    t = np.arange(n, dtype=float)
    df = pl.DataFrame({"t": t, "y": y})
    periods = [5.0, 1 / 0.45]
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=periods, method="lomb_scargle", window_size=15.0,
        clock="t", gap_cap=10.0, half_life=h,
    )  # fmt: skip
    out = _out(spec, df)
    for end in range(16, n):
        keep = np.flatnonzero(t[end] - t[:end] < 15.0)
        tau, x = t[keep], y[keep]
        a = 0.5 ** ((tau[-1] - tau) / h)
        want = lombscargle(
            tau, x - x.mean(), 2 * np.pi / np.array(periods), normalize=True, weights=a,
            floating_mean=True,
        )  # fmt: skip
        got = [out[f"power_p{j}_y"][end] for j in range(len(periods))]
        assert None not in got, end
        assert got == pytest.approx(list(want), rel=1e-9, abs=1e-12), end


def test_blocks_of_several_rows_restart_past_the_sums():
    """The same jump to ``1e8`` under blocks of 3 rows, whose own sums of
    squares hold their rows' spread: no rebuild is exact, so the target
    restarts where its sums certify a spread they cannot give, as at a
    break. Its reads are withheld as ``not_identified`` until three rows
    from the restart identify the fit, and from then they are scipy's
    ``lombscargle`` of the rows since the restart that the window holds."""
    n, at, h, every = 110, 40, 10.0, 3
    y = _jump(n, at, 1e8, 17)
    t = np.arange(n, dtype=float)
    df = pl.DataFrame({"t": t, "y": y})
    periods = [5.0, 1 / 0.45]
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=periods, method="lomb_scargle", window_size=15.0,
        max_rows_between_snapshots=every, clock="t", gap_cap=10.0, half_life=h,
    )  # fmt: skip
    out = _out(spec, df)
    power = out["power_p0_y"]
    r0 = next(i for i in range(16, n) if power[i] is None)
    assert at < r0 < at + 20, r0
    for i in range(r0, r0 + 3):
        assert power[i] is None and out["withheld_reason"][i] == "not_identified", i
    for end in range(r0 + 3, n):
        # The oldest block the window holds at the row read: blocks begin
        # every `every` rows from the first.
        lo = next(j for j in range(end) if t[end] - t[j // every * every] < 15.0)
        keep = np.arange(max(r0, lo), end)
        tau, x = t[keep], y[keep]
        a = 0.5 ** ((tau[-1] - tau) / h)
        want = lombscargle(
            tau, x - x.mean(), 2 * np.pi / np.array(periods), normalize=True, weights=a,
            floating_mean=True,
        )  # fmt: skip
        got = [out[f"power_p{j}_y"][end] for j in range(len(periods))]
        assert got == pytest.approx(list(want), rel=1e-9, abs=1e-12), end


@pytest.mark.parametrize("heavy", [1e4, 1e6, 1e8])
def test_a_constant_with_one_heavy_row_reads_no_power_without_a_window(heavy):
    """A series of one value (five values) with one row of weight ``heavy``
    times the rest, without a window at a half-life of 20 rows: no power,
    every read withheld, as a series with no spread has none to read. The
    sums count their roundings at that row's size from then on. Before, at
    a half-life of 20, 46 of 60 such series read a power at ``1e6`` and 22
    at ``1e8``; these read one at both."""
    for at, c in zip((30, 60, 100, 140, 200), (0.1, 1 / 3, 7.3, 1e3 / 7, 1e6 * np.pi), strict=True):
        w = np.ones(260)
        w[at] = heavy
        df = pl.DataFrame({"t": np.arange(260, dtype=float), "y": np.full(260, c), "w": w})
        spec = rp.spec.spectral(
            "s", targets=["y"], periods=[5.0, 1 / 0.45], method="lomb_scargle", clock="t",
            gap_cap=10.0, weight="w", half_life=20.0,
        )  # fmt: skip
        out = _out(spec, df)
        for col in ("power_p0_y", "power_p1_y"):
            assert out[col].drop_nulls().drop_nans().len() == 0, (heavy, at, c, col)


def test_null_rows_without_a_decay_leave_the_sums_unturned():
    """One row at ``1e6 π``, 10,000 rows whose target is null, then a cycle
    with noise about the value, without a decay: every read is scipy's
    ``lombscargle`` of the rows learned before it, centred, within
    ``1e-9``, and only the read of two rows is withheld (a floating mean
    and a sinusoid are not identified by two). Turned at every null row,
    the sums took roundings the tests of a level did not count: the first
    departure restarted the target and the reads were of the rows since the
    gap, up to 0.999 off."""
    n, after = 10_000, 80
    rng = np.random.default_rng(0)
    c = 1e6 * np.pi
    cycle = c + 2 * np.sin(2 * np.pi * 0.2 * np.arange(after)) + rng.normal(size=after)
    y = np.concatenate([[c], np.full(n, np.nan), cycle])
    t = np.arange(len(y), dtype=float)
    df = pl.DataFrame({"t": t, "y": y}).with_columns(pl.col("y").fill_nan(None))
    freqs = np.array([0.2, 0.45])
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=list(1 / freqs), method="lomb_scargle", clock="t",
        gap_cap=1e9, half_life=float("inf"),
    )  # fmt: skip
    out = _out(spec, df)
    reads = 0
    for end in range(n + 2, len(y)):
        keep = np.flatnonzero(~np.isnan(y[:end]))
        x = y[keep]
        got = [out[f"power_p{j}_y"][end] for j in range(2)]
        if len(keep) == 2:
            assert got == [None, None], end
            continue
        want = lombscargle(
            t[keep], x - x.mean(), 2 * np.pi * freqs, normalize=True, floating_mean=True
        )
        assert got == pytest.approx(list(want), rel=1e-9, abs=1e-9), end
        reads += 1
    assert reads == after - 2


def test_lomb_scargle_takes_a_period_past_the_even_clocks_limit():
    """A period below twice ``spacing`` is refused for a periodogram and
    taken for Lomb-Scargle; an infinite one is refused, by the spec for
    every method and by the model under Lomb-Scargle."""
    df = _signal(50, 5)
    with pytest.raises(ValueError, match="Nyquist"):
        _out(rp.spec.spectral("s", targets=["y"], periods=[1.5], half_life=50.0), df)
    ls = rp.spec.spectral("s", targets=["y"], periods=[1.5], method="lomb_scargle", half_life=50.0)
    assert _out(ls, df)["power_p0_y"][-1] >= 0.0
    with pytest.raises(ValueError, match="finite"):
        _out(
            rp.spec.spectral(
                "s", targets=["y"], periods=[float("inf")], method="lomb_scargle", half_life=50.0
            ),
            df,
        )
    with pytest.raises(ValueError, match="scaling"):
        rp.spec.spectral(
            "s",
            targets=["y"],
            periods=[8.0],
            method="lomb_scargle",
            scaling="density",
            half_life=50.0,
        )
    with pytest.raises(ValueError, match="scaling"):
        rp.spec.spectral(
            "s",
            targets=["y"],
            periods=[8.0],
            scaling="lomb_scargle",  # type: ignore[arg-type]
            half_life=50.0,
        )


@pytest.mark.parametrize("method", ["dft", "lomb_scargle"])
@pytest.mark.parametrize("h", [float("inf"), 80.0])
def test_a_window_is_scipys_over_its_rows(method, h):
    """Under ``window_size`` the power before row ``end`` is scipy's
    ``periodogram`` (or ``lombscargle``) of the rows before it that are
    less than ``window_size`` old at row ``end``'s own clock (PLAN 688: the
    window is cut at the row read), the decay's amplitudes as the window
    (or the weights), many windows into the stream. On the even clock that
    is ``window_size / step - 1`` rows: the row read is one step past the
    newest learned row."""
    n, step, size = 1500, 0.5, 60.0
    df = _signal(n, 9, step)
    rows = int(size / step) - 1
    grid = np.fft.rfftfreq(rows, d=step)
    ks = [7, 30, 51]
    periods = [1.0 / grid[k] for k in ks]
    spec = rp.spec.spectral(
        "s", targets=["y"], periods=periods, spacing=step, method=method,
        clock="t", gap_cap=10.0, half_life=h, window_size=size,
    )  # fmt: skip
    out = _out(spec, df)
    for end in (400, n - 1):
        x = df["y"].to_numpy()[end - rows : end]
        tau = df["t"].to_numpy()[end - rows : end]
        a = 0.5 ** ((tau[-1] - tau) / h)
        got = [out[f"power_p{j}_y"][end] for j in range(len(ks))]
        if method == "dft":
            m = np.sum(a * x) / np.sum(a)
            _, p = periodogram(x - m, fs=1 / step, window=a, detrend=False)
            want = [p[k] for k in ks]
        else:
            want = list(
                lombscargle(tau, x, 2 * np.pi / np.array(periods), normalize=True, weights=a,
                            floating_mean=True)
            )  # fmt: skip
        assert got == pytest.approx(want, rel=1e-9), end
        assert out["weight_sum"][end] == pytest.approx(np.sum(a), rel=1e-12)


def test_a_cycle_stands_out():
    df = _signal(3000, 3)
    spec = rp.spec.spectral("s", targets=["y"], periods=[8.0, 5.0, 3.2], half_life=500.0)
    last = _out(spec, df)[-1]
    p8, p5, p32 = (last[f"power_p{j}_y"][0] for j in range(3))
    assert p8 > 20 * p5 and p32 > 5 * p5


@pytest.mark.parametrize("method", ["dft", "lomb_scargle"])
@pytest.mark.parametrize("cut", [1, 333, 998])
def test_chunks_and_a_save_go_on_to_the_bit(cut, method):
    df = _signal(1000, 4).with_columns(
        pl.Series("g", np.where(np.arange(1000) % 3 == 0, "a", "b")),
        pl.Series("w", np.where(np.arange(1000) % 11 == 4, 0.0, 1.5)),
    )
    s = rp.spec.spectral(
        "s", targets=["y"], periods=[8.0, 3.2], group="g", weight="w", half_life=40.0,
        method=method,
    )  # fmt: skip
    one = rp.ModelBank([s]).fit_predict(df)
    a = rp.ModelBank([s])
    first = a.fit_predict(df.slice(0, cut))
    buf = io.BytesIO()
    a.save(buf)
    b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
    rest = df.slice(cut)
    got = a.fit_predict(rest)
    assert got.equals(b.fit_predict(rest), null_equal=True)
    assert pl.concat([first, got]).equals(one, null_equal=True)


def test_a_zero_weight_row_counts_in_no_clock():
    """Rows of weight 0, wild values among them, leave every other row's
    output as the stream without them gives it, to the bit, under decay on
    an uneven clock; they are read."""
    n = 900
    rng = np.random.default_rng(5)
    zero = rng.uniform(size=n) < 0.1
    zero[0] = True
    df = _signal(n, 6).with_columns(
        pl.Series("t", np.cumsum(rng.uniform(0.5, 1.5, n))),
        pl.Series("w", np.where(zero, 0.0, 1.0)),
        pl.when(pl.Series(zero)).then(1e6).otherwise(pl.col("y")).alias("y"),
    )
    s = rp.spec.spectral(
        "s", targets=["y"], periods=[8.0, 3.0], clock="t", gap_cap=10.0, weight="w",
        half_life=50.0,
    )  # fmt: skip
    full, thin = _out(s, df), _out(s, df.filter(~pl.Series(zero)))
    keep = full.filter(~pl.Series(zero))
    for f in ("power_p0_y", "power_p1_y", "weight_sum"):
        assert keep[f].equals(thin[f], null_equal=True), f
    assert full["power_p0_y"].filter(pl.Series(zero)).drop_nulls().len() > 50


def test_a_session_change_empties_the_transform():
    df = _signal(600, 7).with_columns(pl.Series("ses", np.repeat(["a", "b"], 300)))
    s = rp.spec.spectral(
        "s", targets=["y"], periods=[8.0], clock="t", gap_cap=10.0, session="ses",
        session_gap=1.0, half_life=float("inf"),
    )  # fmt: skip
    out = _out(s, df)
    assert out["power_p0_y"][300] is None and out["power_p0_y"][301] is not None
    second = _out(
        rp.spec.spectral("s", targets=["y"], periods=[8.0], half_life=float("inf")),
        df.slice(300),
    )
    np.testing.assert_allclose(
        out["power_p0_y"][305:].to_numpy(), second["power_p0_y"][5:].to_numpy(), rtol=1e-9
    )


def test_names_match_the_realized_struct():
    df = _signal(100, 8).with_columns(pl.col("y").alias("z"))
    spec = rp.spec.spectral("s", targets=["y", "z"], periods=[8.0, 4.0], half_life=50.0)
    out = rp.ModelBank([spec]).fit_predict(df)
    assert [f.name for f in out.schema["s"].fields] == rp.spec.output_fields(spec)
    assert rp.spec.coef_index(spec).height == 0


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"periods": []}, "at least one"),
        ({"periods": [1.9]}, "Nyquist"),
        ({"periods": [8.0], "spacing": 0.0}, "spacing"),
        ({"periods": [-8.0]}, "above 0"),
        ({"periods": [8.0], "max_state_bytes": 0}, "above 0"),
    ],
)
def test_refusals(kw, says):
    with pytest.raises(ValueError, match=says):
        rp.spec.spectral("s", targets=["y"], half_life=10.0, **kw)


def test_the_nyquist_itself_is_taken_and_features_are_refused():
    rp.spec.spectral("s", targets=["y"], periods=[2.0], half_life=10.0)
    with pytest.raises(TypeError, match="features"):
        rp.spec.spectral("s", targets=["y"], periods=[8.0], features=["x"])  # type: ignore[call-arg]
