"""``rls`` across a long gap against statsmodels' weighted least squares.

A step of the clock that would leave the fit fewer rows than its
coefficients need stops there. The reference takes the rule from its
definition, writes down each past row's weight, and has ``WLS`` fit them.
"""

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "essential"

K, HALF_LIFE = 5, 20.0
FEATURES = [f"x{i}" for i in range(K)]
#: The row each long step comes onto, and its length in half-lives: before
#: there are many rows, on a settled fit, two running, one onto a row that
#: teaches nothing, and one whose full decay is 0 in doubles.
GAPS = {4: 20.0, 60: 20.0, 100: 3.0, 101: 20.0, 130: 20.0, 131: 20.0, 160: 2_000.0}


def stream(spread, seed=923):
    rng = np.random.default_rng(seed)
    n = 200
    x = rng.normal(size=(n, K))
    y = 0.3 + x.sum(axis=1) + rng.normal(size=n)
    step = np.ones(n)
    step[0] = 0.0
    for row, half_lives in GAPS.items():
        step[row] = half_lives * HALF_LIFE
    null = np.zeros(n, bool)
    null[[30, 31, 130]] = True
    w = np.exp(spread * rng.normal(size=n))
    df = pl.DataFrame(
        {
            **{f: x[:, i] for i, f in enumerate(FEATURES)},
            "y": pl.Series(np.where(null, np.nan, y)).fill_nan(None),
            "t": np.cumsum(step),
            "w": w,
        }
    )
    return df, x, y, step, null, w


def spec(**kw):
    args = dict(targets=["y"], features=FEATURES, clock="t", half_life=HALF_LIFE, gap_cap=1e9)
    return rp.spec.rls("m", **{**args, **kw})


def weights_before(step, null, w):
    """Each row's view of the rows before it: their decays, the prior's, and
    ``weight_sum``, by the rule's definition."""
    quarter = (K + 1) / 4
    decay, prior, total, stops = np.zeros(len(w)), 1.0, 0.0, 0
    for t in range(len(w)):
        yield decay.copy(), prior, total, stops
        lam = plain = 0.5 ** (step[t] / HALF_LIFE)
        held = decay * w
        if held.any():
            count = decay.sum()
            line = min(quarter, (held.sum() ** 2 / (held**2).sum() - 1) / 2)
            if lam * count < line * (1 - 1e-9):
                lam, stops = line / count, stops + 1
        decay, prior = decay * lam, prior * lam
        # Every row's weight by the clock, and the fit's own at the least.
        total = max(total * plain, (decay * w).sum()) + w[t]
        if not null[t]:
            decay[t] = 1.0


@pytest.mark.parametrize(("spread", "delta"), [(0.0, 1.0), (1.0, 1e-9)])
def test_every_prediction_is_the_weighted_fit_of_the_rows_it_kept(spread, delta):
    """At equal weights with a prior, and at weights spread over two decades
    with next to none: at uneven weights the prior is re-sized only when the
    difference could show."""
    df, x, y, step, null, w = stream(spread)
    out = rp.ModelBank([spec(weight="w", delta=delta, min_weight=0.0, max_error_inflation=np.inf)])
    got = out.fit_predict(df)["m"].struct
    pred, total = got.field("pred_y").to_numpy(), got.field("weight_sum").to_numpy()
    z = np.column_stack([np.ones(len(y)), x])
    compared = stopped = 0
    for t, (decay, prior, weight_sum, stops) in enumerate(weights_before(step, null, w)):
        assert total[t] == pytest.approx(weight_sum, rel=1e-10)
        held = decay > 0
        if held.sum() < 2 * (K + 1):
            continue
        mean = (decay * w).sum() / decay.sum()
        # The prior is ``K + 1`` rows of its own, one a coefficient.
        rows = np.vstack([z[held], np.eye(K + 1)])
        target = np.append(y[held], np.zeros(K + 1))
        weight = np.append((decay * w)[held], np.full(K + 1, delta * prior * mean))
        fit = sm.WLS(target, rows, weights=weight).fit(method="qr")
        assert pred[t] == pytest.approx(z[t] @ fit.params, rel=1e-7, abs=1e-7)
        compared, stopped = compared + 1, stops
    assert compared > 180
    assert stopped >= len(GAPS) - 2


def test_the_rows_after_a_gap_are_near_the_truth():
    """Ten features, 20 half-lives after their last row, over 200 groups:
    the squared error of each row after the gap against the truth, in the
    noise's variance. Decayed in full, the worst row read hundreds."""
    k, groups, before, after = 10, 200, 120, 40
    rng = np.random.default_rng(7)
    shape = (groups, before + after)
    x = rng.normal(size=(*shape, k))
    truth = 0.5 + np.einsum("gtk,gk->gt", x, rng.normal(size=(groups, k)))
    t = np.arange(before + after, dtype=float) + np.where(
        np.arange(before + after) < before, 0, 400
    )
    df = pl.DataFrame(
        {
            **{f"x{i}": x[:, :, i].ravel() for i in range(k)},
            "y": (truth + rng.normal(size=shape)).ravel(),
            "t": np.tile(t, groups),
            "g": np.repeat(np.arange(groups), before + after),
        }
    )
    common = dict(
        targets=["y"], features=[f"x{i}" for i in range(k)], clock="t", group="g", gap_cap=1e9
    )
    every = rp.spec.rls("every", half_life=20.0, min_weight=0.0, **common)
    default = rp.spec.rls("default", half_life=20.0, **common)
    out = rp.ModelBank([every, default]).fit_predict(df)

    def error(name):
        pred = out[name].struct.field("pred_y").fill_null(np.nan).to_numpy().reshape(shape)
        return ((pred - truth) ** 2)[:, before:]

    assert error("every").mean(axis=0).max() < 1.3
    # The default floor, a row a coefficient of Kish's size, holds a few of
    # the first rows back and serves the rest as near.
    served = error("default")
    held = np.isnan(served).all(axis=0)
    assert held[1:10].any() and not held[10:].any()
    assert served[:, ~held].mean(axis=0).max() < 1.3


def test_chunks_and_a_saved_state_cross_the_gap_to_the_bit(tmp_path):
    df, *_ = stream(1.0)
    every = dict(weight="w", coef_every=0, emit_se_coef=True)
    whole = rp.ModelBank([spec(**every)]).fit_predict(df)["m"]
    for size in (1, 7):
        bank = rp.ModelBank([spec(**every)])
        parts = [bank.fit_predict(df[i : i + size])["m"] for i in range(0, len(df), size)]
        assert pl.concat(parts).equals(whole, null_equal=True)
    for cut in (60, 61, 131):
        bank = rp.ModelBank([spec(**every)])
        head = bank.fit_predict(df[:cut])["m"]
        bank.save(tmp_path / "bank")
        tail = rp.ModelBank.load(tmp_path / "bank").fit_predict(df[cut:])["m"]
        assert pl.concat([head, tail]).equals(whole, null_equal=True)
