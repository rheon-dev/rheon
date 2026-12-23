"""``rcov``'s covariance at every row, under ``spot_bandwidth``.

The reading is held to pandas' exponentially weighted means, which compute
it in one pass of their own; to the covariance that simulated prices were
drawn with, fixed and moving, with and without noise; and to the same
model's block estimate of the same returns. Then the rules of a stream: what
a null, a break, a tie, a weight of 0 and a chunk's edge do to it.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

COLS = ["x0", "x1"]
FIELDS = ["spot_cov_x0_x0", "spot_cov_x0_x1", "spot_cov_x1_x1"]
H = 40.0


def returns(n=1500, seed=0, noise=0.0, regular=False, rho=0.6, vol=None):
    """Returns of two correlated prices, each observed with an error of
    standard deviation ``noise``, on a regular clock or a Poisson one of the
    same mean step. ``vol`` is the variance per unit of clock at each row."""
    rng = np.random.default_rng(seed)
    dt = np.ones(n) if regular else rng.exponential(size=n)
    t = 1000.0 + np.cumsum(dt)
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + math.sqrt(1 - rho**2) * z[:, 1]
    scale = np.ones(n) if vol is None else np.sqrt(vol(t - t[0]))
    r = z * (np.sqrt(dt) * scale)[:, None]
    e = noise * rng.standard_normal((n + 1, 2))
    r = r + e[1:] - e[:-1]
    return pl.DataFrame({"t": t, "x0": r[:, 0], "x1": r[:, 1]})


def spec(name="r", **kw):
    d = {"features": COLS, "clock": "t", "gap_cap": 1e6, "spot_bandwidth": H}
    d.update(kw)
    return rp.spec.rcov(name, **d)


def run(df, **kw):
    return rp.ModelBank([spec(**kw)]).fit_predict(df)["r"].struct.unnest()


def matrix(out, prefix="spot_cov"):
    return out.select(pl.col(f"^{prefix}_.*$")).to_numpy()


# --- pandas ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["plain", "lag1"])
@pytest.mark.parametrize("regular", [True, False])
def test_each_row_is_pandas_ewm(kind, regular):
    """``S / D`` is a ratio of two exponentially weighted means over the same
    times, the products' and the steps', and pandas computes each. The lagged
    products enter at ``(1 + lam) / 2``, which is a factor on the row's own
    value, so both kinds are one ``ewm``."""
    df = returns(regular=regular, noise=0.3)
    out = run(df, spot_kind=kind, psd=False)
    # The first return covers an unknown step: pandas starts at the second.
    t, x = df["t"].to_numpy(), df.select(COLS).to_numpy()
    dt = np.diff(t)
    r, p = x[1:], np.vstack([np.zeros(2), x[1:-1]])
    times = pd.to_datetime(np.round((t[1:] - t[0]) * 1e9).astype("int64"))
    ew = {"halflife": pd.Timedelta(seconds=H * math.log(2)), "times": times}
    c = 0.0 if kind == "plain" else (1 + np.exp(-dt / H)) / 2
    clock = pd.Series(dt).ewm(**ew).mean().to_numpy()
    for j, (a, b) in enumerate([(0, 0), (0, 1), (1, 1)]):
        z = r[:, a] * r[:, b] + c * (r[:, a] * p[:, b] + p[:, a] * r[:, b])
        want = pd.Series(z).ewm(**ew).mean().to_numpy() / clock
        # Row i reads the returns before it, so through row i - 1.
        got = out[FIELDS[j]].to_numpy()[2:]
        ok = ~np.isnan(got)
        assert ok.sum() > 1485
        # The stamps go to pandas in nanoseconds.
        np.testing.assert_allclose(got[ok], want[:-1][ok], rtol=1e-6, atol=1e-7)
    lam = np.exp(-dt / H)
    w = np.zeros(len(r))
    for i in range(len(r)):
        w[i] = 1 + (w[i - 1] * lam[i] if i else 0.0)
    np.testing.assert_allclose(out["weight_sum"].to_numpy()[2:], w[:-1], rtol=1e-12)


def test_the_kind_follows_the_blocks():
    df = returns(n=200)
    plain, lag1 = run(df, spot_kind="plain"), run(df, spot_kind="lag1")
    assert run(df).equals(lag1) and run(df, kind="preavg").equals(lag1)
    assert run(df, kind="plain").equals(plain)
    assert matrix(plain)[-1].tolist() != matrix(lag1)[-1].tolist()
    assert "spot_psd_repaired" in lag1.columns
    assert "spot_psd_repaired" not in plain.columns
    assert "spot_psd_repaired" not in run(df, psd=False).columns


# --- the truth ---------------------------------------------------------------


def _paths(seeds, **kw):
    """Every tenth bandwidth's reading, over ``seeds`` paths, stacked."""
    kw = dict(kw)
    data = {k: kw.pop(k) for k in ("noise", "regular", "vol") if k in kw}
    got = []
    for s in seeds:
        out = matrix(run(returns(n=4000, seed=s, **data), **kw))
        got.append(out[800::400])
    return np.vstack(got)


def test_the_covariance_is_recovered_per_unit_of_clock():
    """On clean returns both kinds are unbiased for the covariance per unit
    of clock, on a clock of any spacing, and their variances are the ones the
    docstring states: ``q / h`` and ``(q + 2 m) / h`` of a squared variance."""
    truth = np.array([1.0, 0.6, 1.0])
    for regular in (True, False):
        q = 1.0 if regular else 2.0
        for kind, rel in (("plain", q / H), ("lag1", (q + 2) / H)):
            got = _paths(range(40), regular=regular, spot_kind=kind, psd=False)
            assert len(got) == 320
            se = got.std(axis=0, ddof=1) / math.sqrt(len(got))
            assert np.all(np.abs(got.mean(axis=0) - truth) < 4 * se), (regular, kind)
            ratio = got[:, [0, 2]].var(ddof=1) / rel
            assert 0.75 < ratio < 1.3, (regular, kind, ratio)


def test_lag1_takes_out_the_noise_plain_reads():
    """An error of variance 0.25 on each price adds ``2 * 0.25`` per step to
    ``plain``'s variances, and to ``lag1``'s the newest error alone, about
    ``0.25 / h``. The errors are independent, so neither moves the
    covariance."""
    plain = _paths(range(40), regular=True, noise=0.5, spot_kind="plain")
    lag1 = _paths(range(40), regular=True, noise=0.5, spot_kind="lag1", psd=False)
    for got, bias in ((plain, 0.5), (lag1, 0.25 / H)):
        se = got.std(axis=0, ddof=1) / math.sqrt(len(got))
        want = np.array([1 + bias, 0.6, 1 + bias])
        assert np.all(np.abs(got.mean(axis=0) - want) < 4 * se), bias


def test_a_moving_variance_is_followed():
    """A variance that swings fourfold with a period of 1,500 rows: the
    reading follows it, where one a hundred times slower does not."""

    def vol(s):
        return np.exp(0.7 * np.sin(2 * np.pi * s / 1500))

    fast, slow = [], []
    for s in range(6):
        df = returns(n=6000, seed=s, vol=vol)
        truth = vol(df["t"].to_numpy() - df["t"][0])
        for h, into in ((H, fast), (100 * H, slow)):
            got = run(df, spot_kind="plain", spot_bandwidth=h)["spot_cov_x0_x0"].to_numpy()
            err = (got / truth - 1)[1000:]
            into.append(np.sqrt(np.mean(err**2)))
    # q / h = 0.05, so 0.22 is what sampling alone gives.
    assert max(fast) < 0.33 and min(slow) > 0.45, (fast, slow)


# --- the block, beside it ----------------------------------------------------


def _blocks(df, n):
    return df.with_columns(b=pl.int_range(pl.len()) // n)


BLOCK = {"group": "b", "group_close": "monotone"}


@pytest.mark.parametrize(
    "kind", [{"kind": "plain"}, {"block_rows": 500}, {"kind": "preavg", "block_rows": 500}]
)
def test_the_block_is_the_same_with_and_without_a_reading(kind):
    df = _blocks(returns(noise=0.3), 500)
    both = rp.ModelBank([spec(**BLOCK, **kind)])
    alone = rp.ModelBank([spec(**BLOCK, **kind, spot_bandwidth=None)])
    rows = both.fit_predict(df)["r"].struct.unnest()
    assert alone.fit_predict(df)["r"].struct.unnest().columns == ["weight_sum"]
    assert both.closed_groups().equals(alone.closed_groups())
    # Each block's rows are read as a stream of their own.
    per = [
        run(g, spot_kind="plain" if kind.get("kind") == "plain" else "lag1")
        for _, g in df.group_by("b", maintain_order=True)
    ]
    assert rows.equals(pl.concat(per))


def test_the_reading_agrees_with_the_blocks_estimate():
    """A second opinion on one constant covariance: the block's realized
    kernel over the clock it covers, and the mean of ``lag1``'s readings at
    a fifth of the block, on the same noisy returns."""
    spot, kernel = [], []
    for s in range(20):
        df = _blocks(returns(n=6000, seed=s, noise=0.5, regular=True), 3000)
        bank = rp.ModelBank([spec(**BLOCK, block_rows=3000, spot_bandwidth=600.0)])
        out = bank.fit_predict(df)["r"].struct.unnest()
        spot.append(matrix(out)[2999])
        kernel.append(np.asarray(bank.closed_groups()["rcov"][0]) / 3000)
    d = np.array(spot) - np.array(kernel)
    se = d.std(axis=0, ddof=1) / math.sqrt(len(d))
    assert np.all(np.abs(d.mean(axis=0)) < 4 * se + 0.25 / 600)
    assert np.all(np.abs(np.mean(spot, axis=0) - [1, 0.6, 1]) < 0.06)


def test_a_bandwidth_without_end_is_the_blocks_plain_sum():
    """At a bandwidth far past the block nothing decays, so the reading is
    the plain sum over the clock: the block's own ``plain`` estimate, less
    the first return, whose step nobody knows."""
    df = _blocks(returns(n=1001), 1000)
    bank = rp.ModelBank([spec(**BLOCK, kind="plain", spot_bandwidth=1e13)])
    out = bank.fit_predict(df)["r"].struct.unnest()
    x = df.select(COLS).to_numpy()
    first, last = x[0], x[999]
    sums = np.asarray(bank.closed_groups()["rcov"][0])
    pairs = [(0, 0), (0, 1), (1, 1)]
    want = sums - [first[a] * first[b] + last[a] * last[b] for a, b in pairs]
    t = df["t"].to_numpy()
    np.testing.assert_allclose(matrix(out)[999] * (t[998] - t[0]), want, rtol=1e-9)


# --- the rules of a stream ---------------------------------------------------


@pytest.mark.parametrize("kind", ["plain", "lag1"])
def test_chunks_and_saves_change_nothing(kind, tmp_path):
    df = returns(n=160, noise=0.3).with_columns(
        x0=pl.when(pl.int_range(pl.len()).is_in([20, 21, 90])).then(None).otherwise("x0"),
        w=pl.when(pl.int_range(pl.len()) % 31 == 7).then(0.0).otherwise(1.0),
        s=pl.int_range(pl.len()) // 70,
    )
    s = spec(spot_kind=kind, weight="w", session="s", session_gap=5.0, spot_bandwidth=9.0)
    want = rp.ModelBank([s]).fit_predict(df)["r"]
    bank = rp.ModelBank([s])
    path = tmp_path / "r.state"
    got = []
    for i in range(df.height):
        got.append(bank.fit_predict(df[i : i + 1])["r"])
        bank.save(path)
        bank = rp.ModelBank.load(path, [s])
    assert pl.concat(got).equals(want)
    assert want.struct.field("spot_cov_x0_x0").count() > 120


def test_a_rows_own_return_is_not_in_its_reading():
    df = returns(n=100)
    moved = df.with_columns(x0=pl.when(pl.int_range(pl.len()) == 60).then(1e3).otherwise("x0"))
    a, b = run(df), run(moved)
    assert a[:61].equals(b[:61])
    assert b["spot_cov_x0_x0"][61] > 1e3 * a["spot_cov_x0_x0"][61]


@pytest.mark.parametrize("clock", [{}, {"clock": None, "gap_cap": None}])
def test_a_null_return_dates_the_next_one_and_pairs_with_nothing(clock):
    """Nulls at random leave the reading unbiased: the clock of a missing
    return is not given to the next. Beside the row after, ``lag1`` pairs
    nothing across it."""
    kw = {"spot_kind": "plain", **clock}
    df = returns(n=6000, regular=True)
    hole = pl.Series(np.random.default_rng(1).random(6000) < 0.4)
    got = run(df.with_columns(x1=pl.when(hole).then(None).otherwise("x1")), **kw)
    # As pandas over the returns that are there: each covers one step.
    x = df["x0"].to_numpy()
    keep = ~hole.to_numpy()
    keep[0] = False
    lam = math.exp(-1 / H)
    y = pd.Series(np.where(keep, x**2, np.nan)).ewm(alpha=1 - lam, ignore_na=False).mean()
    at = np.flatnonzero(keep)[200:]
    np.testing.assert_allclose(
        got["spot_cov_x0_x0"].to_numpy()[at], y.to_numpy()[at - 1], rtol=1e-9
    )
    # And three returns around a hole: no product across it.
    d = pl.DataFrame({"t": [0.0, 1, 2, 3, 4], "x0": [1.0, 2, None, 5, 7], "x1": 1.0})
    long = {**clock, "spot_kind": "lag1", "spot_bandwidth": 1e12, "psd": False}
    fed = pl.concat([d, pl.DataFrame({"t": [5.0], "x0": [0.0], "x1": [1.0]})])
    out = run(fed, **long)
    # 2, then 5 and 7 beside each other: 4 + 25 + 49 + 2 * 35 over 3 steps.
    assert out["spot_cov_x0_x0"][5] is None  # not identified by three returns
    fed = pl.concat([fed, pl.DataFrame({"t": [6.0, 7, 8, 9], "x0": 0.0, "x1": 1.0})])
    out = run(fed, **long)
    assert out["spot_cov_x0_x0"][9] == pytest.approx(148 / 7, rel=1e-9)


@pytest.mark.parametrize("how", ["gap_cap", "session"])
def test_a_break_leaves_out_the_return_across_it(how):
    """The return over a break covers a time that is not the clock's: a
    price that jumps overnight moves no reading. A stream whose first return
    of each session is already null loses nothing more."""
    df = returns(n=300, regular=True).with_columns(s=pl.int_range(pl.len()) // 100)
    kw = {"spot_kind": "lag1"}
    if how == "session":
        kw |= {"session": "s", "session_gap": 1.0}
    else:
        df = df.with_columns(t=pl.col("t") + 500.0 * pl.col("s"))
        kw |= {"gap_cap": 50.0}
    jump = df.with_columns(
        x0=pl.when(pl.int_range(pl.len()).is_in([100, 200])).then(80.0).otherwise("x0")
    )
    a = run(df, **kw)
    assert a.equals(run(jump, **kw))
    assert a["spot_cov_x0_x0"][250] < 5
    # Differenced within each session, the first return is null: the row
    # still dates the second, so the readings hold every return that is one.
    null = jump.with_columns(
        x0=pl.when(pl.int_range(pl.len()).is_in([0, 100, 200])).then(None).otherwise("x0")
    )
    out = run(null, **kw)
    if how == "session":
        assert out["weight_sum"][299] == pytest.approx(a["weight_sum"][299], rel=0.05)
    np.testing.assert_allclose(
        out["spot_cov_x0_x0"][280:].to_numpy(), a["spot_cov_x0_x0"][280:].to_numpy(), rtol=0.05
    )


@pytest.mark.parametrize("value", [1e9, None])
def test_a_weight_of_zero_is_a_row_that_is_not_there(value):
    """With a return or without one: a null row of weight 0 breaks no pair."""
    df = returns(n=120).with_columns(w=pl.lit(1.0))
    odd = df[:1].with_columns(
        t=pl.lit(df["t"][60]) + 1e-3, x0=pl.lit(value, pl.Float64), w=pl.lit(0.0)
    )
    at_first = df[:1].with_columns(t=pl.col("t") - 3, x0=pl.lit(1e9), w=pl.lit(0.0))
    want = run(df, weight="w")
    got = run(pl.concat([at_first, df[:61], odd, df[61:]]), weight="w")
    assert pl.concat([got[1:62], got[63:]]).equals(want)
    # It is scored, by the state the row before it left, unless it is null.
    assert got["spot_cov_x0_x0"][62] == (want["spot_cov_x0_x0"][61] if value else None)
    assert got["withheld_reason"][0] == "not_identified"


def test_ties_add_their_products_and_no_clock():
    """Each return twice at one stamp: twice the products over the same clock."""
    df = returns(n=400, regular=True)
    halves = pl.concat([df, df]).sort("t", maintain_order=True)
    one = run(df, spot_kind="plain")["spot_cov_x0_x0"][399]
    two = run(halves, spot_kind="plain")["spot_cov_x0_x0"][798]
    assert two == pytest.approx(2 * one, rel=1e-3)
    still = run(df.with_columns(t=pl.lit(5.0)))
    assert still["spot_cov_x0_x0"].null_count() == 400
    assert set(still["withheld_reason"]) == {"not_identified"}


def test_a_late_row_skipped_breaks_the_pair():
    df = returns(n=200)
    late = df[:1].with_columns(t=pl.lit(df["t"][99]) - 1e-3, x0=pl.lit(1e9))
    fed = pl.concat([df[:100], late, df[100:]])
    got = run(fed, on_step_back="skip", restart_after_step_back=50.0)
    assert got["spot_cov_x0_x0"].drop_nulls().max() < 50
    # The return after it is left out: its price stands on the late row's.
    moved = fed.with_columns(x0=pl.when(pl.int_range(pl.len()) == 101).then(1e6).otherwise("x0"))
    assert run(moved, on_step_back="skip", restart_after_step_back=50.0).equals(got)


def test_a_long_gap_withholds_until_the_returns_identify_it_again():
    df = returns(n=300, regular=True).with_columns(
        t=pl.col("t") + pl.when(pl.int_range(pl.len()) >= 200).then(20 * H).otherwise(0.0)
    )
    out = run(df, spot_kind="plain")
    nulls = np.flatnonzero(out["spot_cov_x0_x0"].is_null().to_numpy())
    # The first rows, and none of the gap's own row, which reads what came
    # before it; then the rows that one long return outweighs.
    assert nulls[0] == 0 and 200 not in nulls and 201 in nulls
    assert set(out["withheld_reason"].drop_nulls()) == {"not_identified"}


def test_a_temporal_clock_takes_a_duration():
    df = returns(n=300)
    start = datetime(2026, 1, 5)
    ms = df["t"].to_numpy().round(3)
    num = df.with_columns(t=pl.Series(ms))
    when = df.with_columns(t=pl.Series([start + timedelta(seconds=float(s)) for s in ms]))
    a = run(num, gap_cap=60.0)
    b = run(when, gap_cap="1m", spot_bandwidth="40s")
    c = run(when, gap_cap=timedelta(minutes=1), spot_bandwidth=timedelta(seconds=40))
    assert b.equals(c)
    np.testing.assert_allclose(matrix(a), matrix(b), rtol=1e-9)
    # A row clock counts rows.
    d = run(returns(n=300, regular=True), clock=None, gap_cap=None)
    np.testing.assert_allclose(matrix(d), matrix(run(returns(n=300, regular=True))), rtol=1e-9)


def test_min_weight_and_settled_frac_read_the_kernel():
    df = returns(n=300, regular=True)
    free = run(df)
    held = run(df, min_weight=20.0)
    below = free["weight_sum"].to_numpy() < 20
    assert below[:15].all() and not below[60:].any()
    assert held["spot_cov_x0_x0"].is_null().to_numpy()[below].all()
    assert held.filter(~pl.Series(below)).equals(free.filter(~pl.Series(below)))
    # The clock from the first row to the last one learned, on the kernel.
    want = 1 - np.exp(-np.maximum(np.arange(300) - 1, 0) / H)
    np.testing.assert_allclose(free["settled_frac"].to_numpy(), want, atol=1e-9)


def test_a_repaired_row_is_positive_semidefinite():
    rng = np.random.default_rng(4)
    k, n = 6, 600
    e = rng.standard_normal((n + 1, k))
    # Noise in the first half alone.
    e[n // 2 :] = 0
    x = rng.standard_normal((n, k)) + 2 * (e[1:] - e[:-1])
    names = [f"x{i}" for i in range(k)]
    df = pl.DataFrame(x, schema=names).with_columns(t=pl.int_range(pl.len()).cast(pl.Float64))
    raw = run(df, features=names, spot_bandwidth=15.0, psd=False)
    out = run(df, features=names, spot_bandwidth=15.0)
    fired = out["spot_psd_repaired"]
    assert fired.dtype == pl.Boolean
    assert fired.sum() > 50 and (~fired).sum() > 0
    for a, b, did in zip(matrix(raw), matrix(out), fired, strict=True):
        if did is None:
            assert np.isnan(b).all()
            continue
        m, w = np.zeros((k, k)), np.zeros((k, k))
        m[np.triu_indices(k)], w[np.triu_indices(k)] = a, b
        m, w = m + np.triu(m, 1).T, w + np.triu(w, 1).T
        vals, vecs = np.linalg.eigh(m)
        assert did == (vals[0] < 0)
        want = (vecs * np.clip(vals, 0, None)) @ vecs.T if did else m
        np.testing.assert_allclose(w, want, atol=1e-12 * np.abs(vals).max())


# --- refusals ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"spot_bandwidth": 0.0}, "spot_bandwidth"),
        ({"spot_bandwidth": -1.0}, "spot_bandwidth"),
        ({"spot_bandwidth": math.inf}, "spot_bandwidth"),
        ({"spot_kind": "lag2"}, "spot_kind"),
        ({"spot_bandwidth": None, "spot_kind": "lag1", **BLOCK, "kind": "plain"}, "spot_kind"),
        ({"spot_bandwidth": None}, "or set spot_bandwidth"),
        ({"group_close": "monotone", "block_rows": 9}, "group is"),
        ({"half_life": 5.0}, "decays by spot_bandwidth"),
        ({"lam": 0.9}, "decays by spot_bandwidth"),
        ({"embargo": 1.0}, "embargo does not apply to rcov"),
        ({"label_clock": "l"}, "label_clock does not apply to rcov"),
        *[
            ({key: value}, f"{key} is a setting of the block's estimate")
            for key, value in {
                "bandwidth": 3,
                "jitter": 2,
                "theta": 1.0,
                "block_rows": 100,
                "max_bandwidth": 9,
                "preavg_rows": 5,
                "noise_stride": 1,
                "iv_stride": 20,
                "iv_floor": 0.5,
            }.items()
        ],
    ],
)
def test_what_is_refused(kw, says):
    with pytest.raises(ValueError, match=says):
        rp.ModelBank([spec(**kw)])


def test_a_weight_between_zero_and_one_is_refused():
    df = returns(n=20).with_columns(w=pl.lit(0.5))
    with pytest.raises(ValueError, match="weight of 0 or 1 only"):
        run(df, weight="w")
