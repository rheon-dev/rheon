"""What ``outlier_threshold`` does to a fit, against a simulated truth.

Every stream is ``outlier_sim``'s line (noise spread 0.5) or one stated in the
test, from the seeds given. The bounds are measured ones with room for another
platform's ``expm1``; each test's docstring says what it saw. The claims:

- a contaminated stream recovers the clean stream's coefficients;
- a clean one is left nearly alone, and a heavy tail costs nothing;
- a lasting change of level is believed after about ``N 2 ln(D/c) / (c² - 1)``
  rows of a memory of ``N`` rows, ``D`` the change in scales;
- an indicator, a still spell and a mostly-constant column are left alone, and
  an event a feature announces is learned as it is without the option;
- what recurs in under ``1/c²`` of the memory and no feature announces is
  taken out of the mean, which is what the option means.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from outlier_sim import BETA, NOISE, capped, coefficients, frame, line, preds, rms, run, spec
from rheon import polars as rp

TIER = "mixed"

LEAST_SQUARES: dict[str, dict] = {
    "ewridge": {},
    "rls": {},
    "lasso": {"penalties": [1e-6]},
    "kalman": {"coef_half_life": 1000.0},
}


def fit_of(kind: str, c: float | None, half_life: float) -> dict:
    """The line's spec of ``kind``; ``ridge`` is ``ewridge``'s alone."""
    args: dict = {"targets": ["y"], "features": ["x0", "x1"], "half_life": half_life}
    args |= LEAST_SQUARES.get(kind, {"learning_rate": 0.02})
    args["min_weight"] = 0.0
    if kind == "ewridge":
        args["ridge"] = 1e-9
    if c is not None:
        args["outlier_threshold"] = c
    return getattr(rp.spec, kind)("m", **args)


#: 1% of rows: a far target either side; far targets on one side; a far ``x0``;
#: a half of each.
CONTAMINATION = {
    "targets": {"targets": 0.01},
    "one-sided targets": {"targets": 0.01, "sided": True},
    "features": {"features": 0.01},
    "both": {"targets": 0.005, "features": 0.005},
}

SEEDS = range(10)


@pytest.mark.parametrize(
    ("kind", "half_life"),
    [
        ("ewridge", math.inf),
        *(
            pytest.param(k, h, marks=pytest.mark.extended(reason="ten seeds of 4000 rows per case"))
            for k in LEAST_SQUARES
            for h in (math.inf, 500.0)
            if (k, h) != ("ewridge", math.inf)
        ),
    ],
)
@pytest.mark.parametrize("contamination", CONTAMINATION)
def test_a_contaminated_stream_recovers_the_clean_streams_coefficients(
    kind, half_life, contamination
):
    """1% of the rows 100 spreads out. The option's coefficients are within one
    standard error of the plain fit of the same stream without them (0.53 at
    worst), and the plain fit of the contaminated stream is off the truth by 7
    times or more of the clean one's error."""
    kw = CONTAMINATION[contamination]
    n = 4000 if math.isinf(half_life) else 2 * half_life / math.log(2.0)
    se = NOISE / math.sqrt(n)
    errors = {"clean": [], "plain": []}
    for seed in SEEDS:
        x, y, _ = line(seed)
        clean = coefficients(fit_of(kind, None, half_life), frame(x, y))
        x, y, _ = line(seed, **kw)
        plain = coefficients(fit_of(kind, None, half_life), frame(x, y))
        errors["clean"].append(np.abs(clean - BETA).max())
        errors["plain"].append(np.abs(plain - BETA).max())
        for c in (3.0, 5.0):
            option = coefficients(fit_of(kind, c, half_life), frame(x, y))
            assert np.abs(option - clean).max() < se, (seed, c, option, clean)
    assert rms(errors["plain"]) > 5 * rms(errors["clean"])


@pytest.mark.extended(reason="sgd's path is noisy, so the error is read over ten seeds")
@pytest.mark.parametrize("half_life", [math.inf, 500.0])
@pytest.mark.parametrize("contamination", CONTAMINATION)
def test_sgd_on_a_contaminated_stream_errs_as_on_the_clean_one(half_life, contamination):
    """``sgd``'s coefficients are not a least-squares fit, so its distance from
    the truth is held: the option's to 1.15 times the clean stream's (1.02 at
    worst), the plain one's at 5 times it or more (6 to 19)."""
    errors = {k: [] for k in ("clean", "plain", "option")}
    for seed in SEEDS:
        x, y, _ = line(seed)
        errors["clean"].append(
            np.linalg.norm(coefficients(fit_of("sgd", None, half_life), frame(x, y)) - BETA)
        )
        x, y, _ = line(seed, **CONTAMINATION[contamination])
        for name, c in (("plain", None), ("option", 5.0)):
            got = coefficients(fit_of("sgd", c, half_life), frame(x, y))
            errors[name].append(np.linalg.norm(got - BETA))
    assert rms(errors["option"]) < 1.15 * rms(errors["clean"])
    assert rms(errors["plain"]) > 5 * rms(errors["clean"])


def test_far_values_past_the_share_one_over_c_squared_are_part_of_the_column():
    """+100 noise spreads on rows with ``x0 > 0``, which tilts the slope. At 1%
    of rows both thresholds cap them and the slope is the clean 2. At 8%, past
    the 4% that ``c = 5`` can cap, they widen the range until they are inside
    it and the fit is nearly the plain one (slope 3.7 to 4.9 against plain's
    4.8 to 5.3); ``c = 3``, which can cap 11%, still holds the slope at 2."""
    slopes: dict[tuple[float, float | None], list[float]] = {}
    for share in (0.01, 0.08):
        for seed in range(3):
            x, y, _ = line(seed, 6000, after=10**9)
            r = np.random.default_rng(seed + 7)
            bad = (r.random(6000) < 2 * share) & (x[:, 0] > 0) & (np.arange(6000) >= 100)
            y = y + 100 * NOISE * bad
            for c in (None, 3.0, 5.0):
                slopes.setdefault((share, c), []).append(coefficients(spec(c), frame(x, y))[1])
    for c in (3.0, 5.0):
        assert np.abs(np.array(slopes[0.01, c]) - 2.0).max() < 0.06, slopes[0.01, c]
    assert min(slopes[0.01, None]) > 2.2
    assert np.abs(np.array(slopes[0.08, 3.0]) - 2.0).max() < 0.06, slopes[0.08, 3.0]
    assert min(slopes[0.08, 5.0]) > 3.5 and min(slopes[0.08, None]) > 4.5


@pytest.mark.extended(reason="thirty-two streams of 4000 rows")
def test_a_clean_stream_is_left_nearly_alone():
    """Normal noise. At ``c = 5`` no row is capped and every prediction is the
    plain fit's to the bit. At ``c = 3`` the target and the features are each
    capped on 0.27% of rows, what a normal passes three spreads on (measured
    0.28% to 0.31%), and the coefficients stay within half a standard error."""
    rows = {"target": 0, "feature": 0}
    for seed in range(8):
        for half_life in (math.inf, 500.0):
            x, y, _ = line(seed)
            df = frame(x, y)
            plain, _ = run(spec(None, half_life), df)
            five, bank = run(spec(5.0, half_life), df)
            assert capped(bank) == capped(bank, "feature") == 0
            assert five["pred_y"].equals(plain["pred_y"], null_equal=True)
            _, bank = run(spec(3.0, half_life), df)
            rows["target"] += capped(bank)
            rows["feature"] += capped(bank, "feature")
            n = 4000 if math.isinf(half_life) else 2 * half_life / math.log(2.0)
            gap = coefficients(spec(3.0, half_life), df) - coefficients(spec(None, half_life), df)
            assert np.abs(gap).max() < 0.5 * NOISE / math.sqrt(n)
    total = 16 * 4000
    assert 1.7e-3 < rows["target"] / total < 3.9e-3
    # Two features, so a row is capped by one or the other twice as often.
    assert 3.4e-3 < rows["feature"] / total < 7.8e-3


@pytest.mark.extended(reason="twenty streams of 4000 rows a noise law")
@pytest.mark.parametrize("nu", [5.0, 3.0])
def test_a_heavy_tail_costs_nothing(nu):
    """Student's t noise of the same variance: the error about the noiseless
    line over rows 500 on is at most 1.15 times the plain fit's on every seed
    (1.11 at worst), and below it on the median."""
    ratios = []
    for seed in range(10):
        x, y, mu = line(seed, nu=nu)
        for c in (3.0, 5.0):
            plain = rms(preds(spec(None), frame(x, y))[500:] - mu[500:])
            option = rms(preds(spec(c), frame(x, y))[500:] - mu[500:])
            ratios.append(option / plain)
    assert max(ratios) < 1.15, ratios
    assert np.median(ratios) < 1.0


@pytest.mark.extended(reason="300 streams")
def test_a_stream_of_200_rows_is_not_touched():
    """300 clean streams of 200 rows and three features, without decay: the cut
    is widened for the few rows behind it, so at ``c = 5`` no row of any stream
    is capped, and at ``c = 3`` under 1.6% of rows are (0.95%, the nominal
    rate of four values a row being 1.08%)."""
    rows = {3.0: 0, 5.0: 0}
    for seed in range(300):
        r = np.random.default_rng(seed)
        x = r.normal(size=(200, 3))
        y = x @ [1.0, -1.0, 0.5] + NOISE * r.normal(size=200)
        df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y})
        for c in rows:
            _, bank = run(spec(c, features=["x0", "x1", "x2"]), df)
            rows[c] += capped(bank) + capped(bank, "feature")
    assert rows[5.0] == 0
    assert rows[3.0] < 0.016 * 300 * 200


# ---------------------------------------------------------------------------
# A lasting change


def release(c: float, half_life: float, scales: float, seed: int) -> float:
    """Memories from a step of ``scales`` noise spreads in the level to the
    first row learned at its full weight again.

    A row's factor is read from ``weight_sum``, the decayed sum of the weights
    learned: before row ``i + 1`` it is ``lam`` times what it was before row
    ``i``, plus the weight that row was learned at."""
    memory = half_life / math.log(2.0)
    warm = int(8 * memory)
    x, y, _ = line(seed, warm + int(12 * memory), after=10**9)
    y = y + np.where(np.arange(len(y)) >= warm, scales * NOISE, 0.0)
    out, _ = run(spec(c, half_life), frame(x, y))
    ws = out["weight_sum"].to_numpy()
    learned = ws[1:] - 0.5 ** (1.0 / half_life) * ws[:-1]
    full = learned[warm:] > 1 - 1e-6
    assert full.any(), "the new level was never believed"
    # The rows of the old level were learned at full weight, so it is not that.
    assert (learned[warm - 100 : warm] > 1 - 1e-6).mean() > 0.9
    return float(np.argmax(full)) / memory


@pytest.mark.parametrize(
    ("c", "half_life", "scales"),
    [
        (3.0, 50.0, 40.0),
        *(
            pytest.param(
                c, h, s, marks=pytest.mark.extended(reason="three seeds of 20 memories a case")
            )
            for c in (3.0, 5.0)
            for h in (50.0, 200.0)
            for s in (40.0, 1e4, 1e6)
            if (c, h, s) != (3.0, 50.0, 40.0)
        ),
    ],
)
def test_a_lasting_change_of_level_is_believed_in_the_predicted_time(c, half_life, scales):
    """Each capped row multiplies the scale squared by about ``1 + (c² - 1)/N``
    for a memory of ``N`` rows, so a change of ``D`` scales is inside ``c``
    scales after ``2 ln(D/c) / (c² - 1)`` memories. Measured 0.92 to 1.06 times
    that, at three half-lives and changes of 40 to 1e6 scales."""
    predicted = 2 * math.log(scales / c) / (c * c - 1)
    waited = np.median([release(c, half_life, scales, seed) for seed in range(3)])
    assert 0.75 * predicted < waited < 1.25 * predicted


@pytest.mark.extended(reason="five seeds of 4000 rows")
@pytest.mark.parametrize(("jump", "later"), [(20.0, 30), (1e6, 400)])
def test_a_feature_that_jumps_and_stays_is_taken_up(jump, later):
    """``x0`` moves ``jump`` of its spreads and stays, the line unchanged. A
    jump of 20 costs a few rows' accuracy at first (twice the plain fit's error
    over 30 rows) and nothing after; one of 1e6 is capped until the range has
    regrown, a few memories at a half-life of 100, after which the fit is as
    accurate as the plain one."""
    errors = {"early": [], "late": []}
    for seed in range(5):
        x, _, _ = line(seed, after=10**9)
        x = x.copy()
        x[2000:, 0] += jump
        mu = BETA[0] + x @ BETA[1:]
        y = mu + NOISE * np.random.default_rng(seed + 100).normal(size=len(mu))
        plain = preds(spec(None, 100.0), frame(x, y))
        option = preds(spec(5.0, 100.0), frame(x, y))
        errors["late"].append(
            rms(option[2000 + later :] - mu[2000 + later :])
            / rms(plain[2000 + later :] - mu[2000 + later :])
        )
        errors["early"].append(rms(option[2000:2030] - mu[2000:2030]))
        if jump == 20.0:
            assert errors["early"][-1] < 3 * rms(plain[2000:2030] - mu[2000:2030])
    assert np.median(errors["late"]) < 1.1, errors


# ---------------------------------------------------------------------------
# What the option leaves alone, and what it takes out


@pytest.mark.extended(reason="four long streams")
@pytest.mark.parametrize("share", [0.1, 0.03, 0.01, 0.001])
def test_an_indicator_is_left_alone(share):
    """A one-hot of ``share`` of the rows that shifts the target: not a row of
    30,000 is capped, on either part, so the fit is the plain one's to the
    bit."""
    r = np.random.default_rng(3)
    n = 30_000
    hot = (r.random(n) < share).astype(float)
    x = r.normal(size=n)
    y = 1.0 + x + 2.0 * hot + NOISE * r.normal(size=n)
    df = frame(np.column_stack([x, hot]), y)
    out, bank = run(spec(5.0), df)
    assert capped(bank) == capped(bank, "feature") == 0
    assert out["pred_y"].equals(run(spec(None), df)[0]["pred_y"], null_equal=True)


@pytest.mark.extended(reason="sixty streams of 3000 rows")
@pytest.mark.parametrize("half_life", [math.inf, 100.0])
@pytest.mark.parametrize("share", [0.02, 0.005])
def test_an_announced_event_is_learned_as_without_the_option(share, half_life):
    """A one-hot on ``share`` of rows with the target 30 spreads up on them: the
    error on the event rows, pooled over 30 seeds, is within 1.2 times the plain
    fit's in the last third (1.05 at worst). The first event is a far residual
    and learns at a reduced weight, and nothing else identifies the one-hot's
    coefficient, so it is learned from it at any weight."""
    sums = np.zeros(2)
    for seed in range(30):
        r = np.random.default_rng(seed)
        x = r.normal(size=3000)
        hot = (r.random(3000) < share).astype(float)
        mu = 1.0 + 2.0 * x + 15.0 * hot
        df = frame(np.column_stack([x, hot]), mu + NOISE * r.normal(size=3000))
        event = np.flatnonzero(hot[2000:]) + 2000
        for i, c in enumerate((None, 5.0)):
            sums[i] += np.sum((preds(spec(c, half_life), df)[event] - mu[event]) ** 2)
    assert math.sqrt(sums[1] / sums[0]) < 1.2


@pytest.mark.extended(reason="ten streams of 20,000 rows")
def test_an_unannounced_rare_value_is_taken_out_of_the_mean():
    """A target 30 spreads up on a share of rows that no feature announces: what
    recurs in under ``1/c²`` of the memory is not part of the mean, so the fit
    reads 0 and not ``share * 15``; past it the values are part of the column
    again. At ``c = 5`` 1% and 3% are taken out (from 0.15 and 0.45 to under a
    fifth of it) and 5% is kept; at ``c = 3`` 3% and 5% are taken out."""
    means: dict[tuple[float, float | None], list[float]] = {}
    for share in (0.01, 0.03, 0.05):
        for seed in range(5):
            r = np.random.default_rng(seed)
            y = NOISE * r.normal(size=20_000) + np.where(r.random(20_000) < share, 15.0, 0.0)
            x = r.normal(size=(20_000, 2))
            for c in (None, 3.0, 5.0):
                got = np.nanmean(preds(spec(c), frame(x, y))[5000:])
                means.setdefault((share, c), []).append(got)
    mean = {k: float(np.median(v)) for k, v in means.items()}
    for share in (0.01, 0.03, 0.05):
        assert mean[share, None] == pytest.approx(share * 15, rel=0.1)
    for share, c in [(0.01, 5.0), (0.03, 5.0), (0.03, 3.0), (0.05, 3.0)]:
        assert mean[share, c] < 0.2 * share * 15, (share, c, mean[share, c])
    assert mean[0.05, 5.0] == pytest.approx(mean[0.05, None], rel=0.05)


@pytest.mark.extended(reason="four streams of 4000 rows")
@pytest.mark.parametrize("share", [0.02, 0.05, 0.1, 0.3])
def test_a_target_that_is_mostly_one_value(share):
    """Zero on most rows, ``exp(1)`` on ``share`` of them. While one value holds
    over half the memory the target has no limit, so the fit is the plain one;
    at 30% it is past ``1/c²`` too, and the mean prediction stays within 5%."""
    r = np.random.default_rng(1)
    y = np.where(r.random(4000) < share, r.exponential(1.0, 4000), 0.0)
    df = frame(r.normal(size=(4000, 2)), y)
    plain, _ = run(spec(None), df)
    option, bank = run(spec(5.0), df)
    if share <= 0.1:
        assert capped(bank) == 0
        assert option["pred_y"].equals(plain["pred_y"], null_equal=True)
    else:
        got, want = (np.nanmean(o["pred_y"].to_numpy()[1000:]) for o in (option, plain))
        assert got == pytest.approx(want, rel=0.05)


@pytest.mark.extended(reason="two streams of 6000 rows")
@pytest.mark.parametrize("half_life", [math.inf, 500.0])
def test_a_target_that_stands_still_for_a_while_is_learned_again(half_life):
    """The target constant for 4000 rows, then live again: the 270 rows after
    are predicted as by the plain fit, to 10%."""
    x, y, mu = line(2, 6000, after=10**9)
    y = y.copy()
    y[1000:5000] = 3.0
    plain = preds(spec(None, half_life), frame(x, y))[5030:5300] - mu[5030:5300]
    option = preds(spec(5.0, half_life), frame(x, y))[5030:5300] - mu[5030:5300]
    assert rms(option) < 1.1 * rms(plain)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_noise_scale_survives_a_wild_target(seed):
    """``sigma_y`` after one target 1e6 spreads away stays within 10% of the
    noise's 0.5 at rows 1, 100, 400 and 1200 past it; without the option it is
    thousands. A wild row adds at most ``w L²`` to the sum of squares."""
    x, y, _ = line(seed, 2000, after=10**9)
    y = y.copy()
    y[800] += 1e6 * NOISE
    rows = [799, 801, 900, 1200, 1999]
    s = spec(5.0, 500.0, emit_sigma=True)
    sigma = run(s, frame(x, y))[0]["sigma_y"].to_numpy()[rows]
    np.testing.assert_allclose(sigma, NOISE, rtol=0.1)
    assert run(spec(None, 500.0, emit_sigma=True), frame(x, y))[0]["sigma_y"][801] > 1e4
