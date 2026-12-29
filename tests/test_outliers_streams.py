"""``outlier_threshold`` over the shapes a stream takes: several targets, weights
of any size, rows of weight 0, nulls, gaps, groups, chunks and saved states.

Streams are ``outlier_sim``'s line (noise spread 0.5) from the seeds given.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from outlier_sim import BETA, NOISE, capped, coefficients, frame, line, preds, rms, run, spec
from rheon import polars as rp

TIER = "mixed"


# ---------------------------------------------------------------------------
# Several targets


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_wild_target_takes_its_row_from_the_others_and_no_more(seed):
    """A second target wild on 30 rows: the row is learned at next to no weight,
    for ``y`` too (``weight_sum`` moves by under 1e-9 there and by 1 elsewhere),
    and ``y``'s fit is as accurate as without the second target, within 15%."""
    x, y, mu = line(seed, after=10**9)
    z = 0.5 * y + np.random.default_rng(seed + 50).normal(size=len(y))
    wild = np.arange(1000, 4000, 100)
    z[wild] += 1e6
    out, bank = run(spec(5.0, targets=["y", "z"]), frame(x, y, z=z))
    moved = np.diff(out["weight_sum"].to_numpy())
    assert moved[wild].max() < 1e-9
    assert np.delete(moved, wild)[1000:].min() > 1 - 1e-9
    assert capped(bank) == len(wild)
    alone = preds(spec(5.0), frame(x, y))
    got = out["pred_y"].to_numpy()
    assert rms(got[1000:] - mu[1000:]) < 1.15 * rms(alone[1000:] - mu[1000:])


@pytest.mark.extended(reason="eight targets over five streams")
def test_eight_heavy_tailed_targets_fit_as_well_as_without_the_option():
    """Each target's noise is Student's t3, so about 3% of rows are capped by
    one of the eight and lose weight for all of them. The median target's error
    is below the plain fit's, and the worst is under 1.4 times it."""
    ratios = []
    for seed in range(5):
        r = np.random.default_rng(seed)
        x = r.normal(size=(4000, 2))
        mu = BETA[0] + x @ BETA[1:]
        names = [f"y{i}" for i in range(8)]
        ys = {n: mu + NOISE * r.standard_t(3, 4000) / math.sqrt(3) for n in names}
        df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], **ys})
        plain, _ = run(spec(None, targets=names), df)
        option, bank = run(spec(5.0, targets=names), df)
        assert capped(bank) > 40
        for n in names:
            a, b = (o[f"pred_{n}"].to_numpy()[500:] - mu[500:] for o in (plain, option))
            ratios.append(rms(b) / rms(a))
    assert np.median(ratios) < 1.0 and max(ratios) < 1.4, ratios


# ---------------------------------------------------------------------------
# Weights


def spiked(seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """The line with a wild target every 97 rows and a wild ``x0`` every 131."""
    x, y, _ = line(seed, after=10**9)
    x, y = x.copy(), y.copy()
    y[500::97] += 100 * NOISE
    x[700::131, 0] += 80.0
    return x, y


@pytest.mark.parametrize("scale", [2.0**-30, 2.0**30, 1e-60, 1e-8, 1e8, 1e60])
def test_weights_count_only_against_each_other(scale):
    """Every weight times ``scale``: the same rows are capped and the
    predictions are the same, to the bit for a power of two and to 1e-11 else
    (measured 6e-14)."""
    x, y = spiked()
    w = np.where(np.arange(len(y)) % 3 == 0, 0.25, 1.0)
    s = spec(3.0, weight="w")
    one, one_bank = run(s, frame(x, y, w=w))
    got, bank = run(s, frame(x, y, w=w * scale))
    for part in ("target", "feature"):
        assert capped(one_bank, part) > 0
        assert capped(bank, part) == capped(one_bank, part)
        total = bank.summary()[f"outlier_weight_{part}"].sum() / scale
        assert total == pytest.approx(one_bank.summary()[f"outlier_weight_{part}"].sum())
    exact = math.frexp(scale)[0] == 0.5
    np.testing.assert_allclose(
        got["pred_y"].to_numpy(), one["pred_y"].to_numpy(), rtol=0 if exact else 1e-11
    )


@pytest.mark.parametrize(("kx", "ky"), [(20, -30), (-40, 60), (100, 100), (-200, -200)])
def test_the_units_of_the_columns_do_not_matter(kx, ky):
    """Features times ``2**kx`` and the target times ``2**ky``: the same rows
    are capped, and the predictions are those in the new units, to the bit. No
    ridge, so that the fit has no scale of its own."""
    x, y = spiked()
    s = spec(3.0, ridge=0.0)
    one, one_bank = run(s, frame(x, y))
    got, bank = run(s, frame(x * 2.0**kx, y * 2.0**ky))
    assert capped(one_bank) > 0 and capped(one_bank, "feature") > 0
    assert capped(bank) == capped(one_bank)
    assert capped(bank, "feature") == capped(one_bank, "feature")
    np.testing.assert_array_equal(got["pred_y"].to_numpy() / 2.0**ky, one["pred_y"].to_numpy())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uneven_weights_are_not_outliers_and_a_heavy_wild_row_is(seed):
    """Weights log-normal with a spread of 2: no row of a clean stream is
    capped. A wild target on a row of weight 1e4, which would outweigh the
    stream, leaves the error where the clean stream's is (the plain fit's is a
    million times that)."""
    x, y, mu = line(seed, after=10**9)
    w = np.exp(2 * np.random.default_rng(seed + 7).normal(size=len(y)))
    s = spec(5.0, weight="w")
    out, bank = run(s, frame(x, y, w=w))
    assert capped(bank) == capped(bank, "feature") == 0
    wild, heavy = y.copy(), w.copy()
    wild[2000] += 1e6 * NOISE
    heavy[2000] = 1e4
    df = frame(x, wild, w=heavy)
    clean = rms(out["pred_y"].to_numpy()[2001:] - mu[2001:])
    assert rms(preds(s, df)[2001:] - mu[2001:]) < 1.05 * clean
    assert rms(preds(spec(None, weight="w"), df)[2001:] - mu[2001:]) > 1e4 * clean


def test_a_wild_row_of_weight_zero_is_no_row_at_all():
    """Rows of weight 0 with a wild target, or a wild feature: every other row's
    outputs are those of the stream without them, as are the counts."""
    x, y, _ = line(4, after=10**9)
    x, y = x.copy(), y.copy()
    y[500::97] += 100 * NOISE
    zero = np.zeros(len(y), bool)
    zero[50::61] = True
    y[zero] += 1e9
    x[zero] *= -1e9
    w = np.where(zero, 0.0, 1.0)
    s = spec(3.0, 200.0, weight="w")
    out, bank = run(s, frame(x, y, w=w))
    without, other = run(s, frame(x[~zero], y[~zero], w=w[~zero]))
    keep = np.flatnonzero(~zero)
    for column in ("pred_y", "weight_sum"):
        assert out[column].gather(keep).equals(without[column], null_equal=True), column
    assert capped(bank) == capped(other) > 0
    assert capped(bank, "feature") == capped(other, "feature")


# ---------------------------------------------------------------------------
# Nulls


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_contaminated_stream_with_nulls_still_recovers(seed):
    """A fifth of the targets and of ``x0`` null as well as 2% of each far
    (100 spreads): the coefficients are within 4 standard errors of the truth,
    and the plain fit's error is 10 times that or more."""
    x, y, _ = line(seed, targets=0.02, features=0.02)
    r = np.random.default_rng(seed + 9)
    df = frame(x, y).with_columns(
        pl.when(pl.Series(r.random(len(y)) < 0.2)).then(None).otherwise(c).alias(c)
        for c in ("x0", "y")
    )
    used = 4000 * 0.8 * 0.8
    off = {c: np.abs(coefficients(spec(c), df) - BETA).max() for c in (None, 5.0)}
    assert off[5.0] < 4 * NOISE / math.sqrt(used), off
    assert off[None] > 10 * off[5.0], off


# ---------------------------------------------------------------------------
# Gaps, groups, chunks and saved states, together


def busy(seed: int, n: int = 1500) -> pl.DataFrame:
    """Three groups on an uneven clock with gaps of 5 half-lives, two targets,
    nulls in all but the group and the clock, weights of 0 and over eight
    decades, and wild targets and features."""
    r = np.random.default_rng(seed)
    t = np.cumsum(np.where(r.random(n) < 0.01, 1000.0, r.exponential(1.0, n)))
    x = r.normal(size=(n, 2))
    y = BETA[0] + x @ BETA[1:] + NOISE * r.normal(size=n)
    z = x[:, 0] + r.normal(size=n)
    y[r.random(n) < 0.03] += 1e4
    z[r.random(n) < 0.02] -= 1e6
    x[r.random(n) < 0.02, 0] += 1e5
    w = r.choice([0.0, 1e-4, 1.0, 1.0, 1e4], n)
    df = pl.DataFrame(
        {"t": t, "g": r.choice(["a", "b", "c"], n), "x0": x[:, 0], "x1": x[:, 1]}
        | {"y": y, "z": z, "w": w}
    )
    holes = {c: pl.Series(r.random(n) < 0.04) for c in ("x0", "x1", "y", "z")}
    return df.with_columns(pl.when(holes[c]).then(None).otherwise(c).alias(c) for c in holes)


KINDS = {"ewridge": {"ridge": 1e-9}, "rls": {}, "kalman": {"coef_half_life": 500.0}}


@pytest.mark.parametrize(
    "kind",
    [
        "ewridge",
        *(
            pytest.param(k, marks=pytest.mark.extended(reason="300 banks loaded"))
            for k in ("rls", "kalman")
        ),
    ],
)
def test_chunks_with_a_save_and_load_between_give_one_chunks_output(kind):
    """1, 2, 3, ... rows at a time, the bank saved and loaded again between
    every two chunks: every field and count is that of one chunk, to the bit."""
    df = busy(5)
    s = getattr(rp.spec, kind)(
        "m",
        targets=["y", "z"],
        features=["x0", "x1"],
        clock="t",
        half_life=200.0,
        gap_cap=500.0,
        group="g",
        weight="w",
        min_weight=0.0,
        max_error_inflation=math.inf,
        coef_every=7,
        outlier_threshold=4.0,
        **KINDS[kind],
    )
    whole = rp.ModelBank([s], threads=1)
    want = whole.fit_predict(df)
    assert capped(whole) > 0 and capped(whole, "feature") > 0
    bank = rp.ModelBank([s], threads=1)
    sizes = np.random.default_rng(1).integers(1, 12, size=len(df))
    at, got = 0, []
    for size in sizes:
        got.append(bank.fit_predict(df.slice(at, int(size))))
        at += int(size)
        if at >= len(df):
            break
        bank = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[s])
    assert pl.concat(got).equals(want)
    assert bank.summary().equals(whole.summary())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_contaminated_stream_in_groups_over_gaps_recovers_in_each(seed):
    """Three groups interleaved on a clock with gaps of five half-lives, 2% of
    targets 100 spreads away: each group's last coefficients with the option
    are within 0.15 of the plain fit's of the stream without the far values
    (0.07 at worst), where the plain fit of the contaminated stream is over 1
    away."""
    r = np.random.default_rng(seed + 3)
    t = np.cumsum(np.where(r.random(6000) < 0.005, 2500.0, r.exponential(1.0, 6000)))
    g = r.choice(["a", "b", "c"], 6000)
    last = {}
    for name, c, share in (("clean", None, 0.0), ("plain", None, 0.02), ("option", 5.0, 0.02)):
        x, y, _ = line(seed, 6000, targets=share)
        s = spec(c, 500.0, clock="t", gap_cap=1e9, group="g", coef_every=0.0)
        # A group's rows between two gaps are few for the noise gate.
        s["max_error_inflation"] = math.inf
        out, _ = run(s, frame(x, y, t=t, g=g))
        held = out.with_columns(g=pl.Series(g)).drop_nulls("coef").group_by("g")
        rows = held.agg(pl.col("coef").last()).sort("g")
        last[name] = np.array(rows["coef"].to_list())
    off = {k: np.abs(last[k] - last["clean"]).max() for k in ("plain", "option")}
    assert off["option"] < 0.15 and off["plain"] > 1.0, off
