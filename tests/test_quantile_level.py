"""What ``quantile`` serves, through the bank: the fit plus the level its
residuals say it is off by, under every option that moves when a row is learned
or what is kept of it.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy.stats import norm

from reference import _band_enters, quantile_band
from rheon import ReadinessWarning
from rheon import polars as rp

TIER = "essential"
K = 4
FEATURES = [f"x{i}" for i in range(K)]


def _frame(n: int = 400, seed: int = 3) -> pl.DataFrame:
    """Rows on an uneven clock with one gap, a second target null on a third of
    them, weights over a factor of three and one row in thirteen of weight 0."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, K))
    y = 1.0 + x @ np.array([1.0, -0.5, 0.0, 0.25]) + rng.standard_exponential(n)
    w = 0.5 + rng.random(n)
    w[::13] = 0.0
    t = np.cumsum(0.5 + rng.random(n)) + np.where(np.arange(n) >= n // 2, 9.0, 0.0)
    y1 = [None if i % 3 == 1 else float(v) for i, v in enumerate(-y + x[:, 1])]
    cols = {f: x[:, i] for i, f in enumerate(FEATURES)}
    return pl.DataFrame(cols | {"y": y, "y1": y1, "w": w, "t": t, "known": t + 1.5 * rng.random(n)})


def _spec(**kw) -> dict:
    base = {
        "targets": ["y"],
        "features": FEATURES,
        "quantile": 0.85,
        "half_life": 6.0,
        "clock": "t",
        "gap_cap": 100.0,
        "weight": "w",
        "max_rows_between_coefs": 1,
    }
    return rp.spec.quantile("m", **(base | kw))


OPTIONS = {
    "plain": {},
    "targets": {"targets": ["y", "y1"]},
    "no refit": {"quantile_refit_rows": 0},
    "refit rows": {"quantile_refit_rows": 60},
    "a long refit, past the rows read exactly": {"quantile_refit_rows": 700, "half_life": 60.0},
    "a tail": {"quantile": 0.01, "half_life": 40.0, "quantile_refit_rows": 60},
    "no decay": {"quantile": 0.99, "half_life": float("inf"), "quantile_refit_rows": 60},
    "refit span": {"quantile_refit_span": 70.0},
    "standardize": {"standardize": True},
    "origin": {"fit_intercept": False, "half_life": 4.0},
    "embargo": {"embargo": 3.0},
    "label clock": {"label_clock": "known"},
    "gap cap": {"gap_cap": 2.0},
    "either side of the edge": {"half_life": 9.0},
}


@pytest.mark.parametrize("name", OPTIONS)
def test_chunks_and_saves_change_nothing(name):
    df = _frame(800 if "long" in name else 400)
    spec = _spec(**OPTIONS[name])
    whole = rp.ModelBank([spec]).fit_predict(df)
    bank, parts = rp.ModelBank([spec]), []
    for i in range(0, df.height, 7):
        parts.append(bank.fit_predict(df[i : i + 7]))
        if i % 5 == 0:
            bank = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec])
    assert_frame_equal(pl.concat(parts), whole, check_exact=True)
    out = whole["m"].struct.unnest()
    assert out["pred_y"].is_not_null().sum() > 200


@pytest.mark.parametrize("name", ["plain", "no refit", "standardize", "gap cap"])
def test_coef_is_what_the_next_row_is_served_with(name):
    """The level is in the intercept, so a row's prediction is the coefficients
    of the row before applied to it, on either side of the edge and across it."""
    df = _frame()
    out = rp.ModelBank([_spec(**OPTIONS[name])]).fit_predict(df)["m"].struct.unnest()
    pred, coef = out["pred_y"].to_list(), out["coef"].to_list()
    x = df.select(FEATURES).to_numpy()
    checked, last = 0, None
    for t in range(1, df.height):
        # Null on a row of weight 0, which moves nothing.
        last = coef[t - 1] or last
        if pred[t] is None:
            continue
        want = last[0] + float(x[t] @ np.array(last[1:]))
        assert pred[t] == pytest.approx(want, abs=1e-9), t
        checked += 1
    assert checked > 200


def test_a_row_of_weight_zero_is_served_and_teaches_nothing():
    df = _frame()
    spec = _spec()
    whole = rp.ModelBank([spec]).fit_predict(df).with_columns(w=df["w"])
    kept = df.filter(pl.col("w") > 0)
    # On the rows' own clock a row left out leaves its time to the next step,
    # as a row of weight 0 does.
    without = rp.ModelBank([spec]).fit_predict(kept)["m"].struct.field("pred_y")
    served = whole.filter(pl.col("w") > 0)["m"].struct.field("pred_y")
    assert served.is_not_null().sum() > 200
    assert served.is_null().equals(without.is_null())
    np.testing.assert_allclose(served.fill_null(0.0), without.fill_null(0.0), rtol=1e-9)
    zero = whole.filter(pl.col("w") == 0)["m"].struct.field("pred_y")
    # But for the first rows and those just after the clock's gap, where the
    # new rows outweigh the old and are few.
    assert zero.is_not_null().sum() >= zero.len() - 5


@pytest.mark.parametrize("delay", [{"embargo": 3.0}, {"label_clock": "known"}])
def test_a_held_target_is_in_no_level_until_it_is_known(delay):
    """A target moved to 1e6 moves no prediction of a row whose clock is before
    the time it is known, and moves the ones after it."""
    df = _frame()
    row = 250
    p = df["t"].to_numpy()
    known = p[row] + 3.0 if "embargo" in delay else df["known"][row]
    wild = df.with_columns(
        y=pl.when(pl.int_range(pl.len()) == row).then(1e6).otherwise(pl.col("y"))
    )
    a, b = (
        rp.ModelBank([_spec(**delay)]).fit_predict(d)["m"].struct.field("pred_y").to_list()
        for d in (df, wild)
    )
    apart = [t for t in range(df.height) if a[t] != b[t]]
    first = int(np.argmax(p >= known))
    assert apart and apart[0] >= first
    assert apart[0] <= first + 2


def test_a_child_shrinks_toward_the_quantile_its_parent_serves():
    """``ewridge`` with ``prior_from`` a quantile spec reads the parent's
    ``coef``: under a prior that outweighs its rows it predicts what the parent
    does, level included."""
    df = _frame().with_columns(w=1.0)
    parent = _spec(max_rows_between_solves=1)
    child = rp.spec.ewridge(
        "c",
        targets=["y"],
        features=FEATURES,
        half_life=6.0,
        clock="t",
        gap_cap=100.0,
        weight="w",
        prior_from="m",
        prior_weight=1e9,
        prior_include_intercept=True,
        max_rows_between_solves=1,
    )
    out = rp.ModelBank([parent, child]).fit_predict(df)
    m = out["m"].struct.field("pred_y").to_numpy()
    c = out["c"].struct.field("pred_y").to_numpy()
    both = np.isfinite(m) & np.isfinite(c)
    assert both.sum() > 350
    np.testing.assert_allclose(c[both], m[both], rtol=0, atol=1e-3)


def test_a_half_life_that_never_serves_says_so_and_names_the_one_that_does():
    """Kish's size of ``k`` coefficients' rows tops out near ``2.9`` half-lives:
    five need 10.4, which a half-life of 3.6 rows holds short of and 3.7 past.
    Taking the half-life the warning names ends the warning and the nulls."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200, K))
    df = pl.DataFrame({f: x[:, i] for i, f in enumerate(FEATURES)} | {"y": x.sum(axis=1)})

    def run(half_life: float, rows: int = 200) -> tuple[pl.DataFrame, list[str], list[str]]:
        spec = rp.spec.quantile(
            "m", targets=["y"], features=FEATURES, quantile=0.9, half_life=half_life, min_weight=1.0
        )
        bank = rp.ModelBank([spec])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = bank.fit_predict(df[:rows])["m"].struct.unnest()
        said = [str(w.message) for w in caught if issubclass(w.category, ReadinessWarning)]
        details = bank.check().filter(pl.col("code") == "withheld")["message"].to_list()
        return out, said, details

    short, said, details = run(3.0)
    assert short["pred_y"].null_count() == df.height
    assert len(said) == 1 and "not_identified" in said[0]
    assert len(details) == 1 and "where the half-life holds fewer, lengthen it" in details[0]
    named = float(re.search(r"Increase half_life above ([\d.]+)", said[0]).group(1))
    assert 3.0 < named < 4.5
    long, said, details = run(named * 1.01)
    assert not said and not details
    assert long["pred_y"][-100:].null_count() == 0
    # A young stream under a long half-life wants rows, and is told so.
    _, _, details = run(1e4, rows=8)
    assert len(details) == 1 and "feed it more, and where" in details[0]


@pytest.mark.parametrize("tau", [0.9, 0.05])
def test_nothing_jumps_where_the_first_band_is_drawn(tau):
    """A row of weight 0 after every row reads the fit at one point, over 400
    streams without decay. The median of what they are served moves by little
    from each row to the next, through the one on which a band is first drawn
    (the 15th at 0.9 and the 23rd at 0.05, by the band's definition), where a
    level dropped at once moved it by most of a noise standard deviation. (The
    median, as the first residuals, of fits on a row or two more than their
    coefficients, have no mean to speak of.)"""
    streams, n = 400, 40
    rng = np.random.default_rng(6)
    x = rng.standard_normal((streams, n, K))
    y = 1.0 + x[:, :, 0] + rng.standard_normal((streams, n))
    learned = pl.DataFrame(
        {f: x[:, :, i].ravel() for i, f in enumerate(FEATURES)}
        | {"y": y.ravel(), "w": 1.0, "g": np.repeat(np.arange(streams), n)}
        | {"i": np.tile(np.arange(n) * 2, streams)}
    )
    probes = learned.with_columns(
        *[pl.lit(0.0).alias(f) for f in FEATURES], w=pl.lit(0.0), i=pl.col("i") + 1
    )
    df = pl.concat([learned, probes]).sort("g", "i")
    spec = rp.spec.quantile(
        "m",
        targets=["y"],
        features=FEATURES,
        quantile=tau,
        half_life=float("inf"),
        weight="w",
        group="g",
        quantile_refit_rows=0,
    )
    out = rp.ModelBank([spec]).fit_predict(df)
    at = (
        out.filter(pl.col("w") == 0.0)
        .group_by("i")
        .agg(pl.col("m").struct.field("pred_y").median())
    )
    served = at.sort("i")["pred_y"].to_numpy()
    enters = _band_enters(tau, K + 1, True, 1e-6)[1]
    edge = math.ceil(enters)
    assert 12 < edge < 24
    steps = np.abs(np.diff(served))
    # served[r] has r + 1 rows learned, so the step a band's first row makes
    # ends on served[edge].
    around = steps[edge - 1 : edge + 6]
    assert around.max() < 0.2, steps[edge - 4 : edge + 8]


def test_a_floor_either_side_of_the_width_the_rows_call_for():
    """``quantile_eps`` is a floor: under the width the band would have it moves
    nothing, to the bit, and over it the band is as wide as it says."""
    df = _frame()
    long = {"half_life": 60.0, "quantile_refit_rows": 0}
    size = 120.0  # Kish's size stays under three half-lives' rows and this.
    width = quantile_band(0.85, K + 1, True, 1e-6, size)[0]

    def served(**kw):
        return rp.ModelBank([_spec(**(long | kw))]).fit_predict(df)["m"].struct.field("pred_y")

    plain = served()
    assert served(quantile_eps=0.5 * width).equals(plain)
    assert not served(quantile_eps=1.2).equals(plain)


FADES = {
    "plain": {},
    "embargo": {"embargo": 3.0},
    "label clock": {"label_clock": "known"},
    "every fifth row": {"max_rows_between_solves": 5, "solve_every": 1e9},
    "no decay": {"half_life": float("inf")},
    "origin": {"fit_intercept": False},
}


@pytest.mark.parametrize("name", FADES)
def test_a_fade_is_the_same_in_chunks_and_through_a_save_at_every_row(name):
    """The target drops by 20 at row 300, so that the fit goes one way for as
    long as it follows and the rows its level is read from fade, with rows of
    weight 0, late ones and a gap among them."""
    df = _frame(700).with_columns(
        y=pl.col("y") - pl.when(pl.int_range(pl.len()) >= 300).then(20.0).otherwise(0.0)
    )
    spec = _spec(**({"half_life": 80.0, "quantile_refit_rows": 60} | FADES[name]))
    whole = rp.ModelBank([spec]).fit_predict(df)
    chunks = rp.ModelBank([spec])
    parts = [chunks.fit_predict(df[i : i + 7]) for i in range(0, df.height, 7)]
    assert_frame_equal(pl.concat(parts), whole, check_exact=True)
    bank, parts = rp.ModelBank([spec]), []
    for i in range(df.height):
        parts.append(bank.fit_predict(df[i : i + 1]))
        bank = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec])
    assert_frame_equal(pl.concat(parts), whole, check_exact=True)
    assert bank.save_bytes() == chunks.save_bytes()


def test_the_features_level_moves_no_prediction():
    """Every feature moved by 1e9, where its doubles are 1.2e-7 apart: the
    level is read after the same fades, over a drop of the target. The rounding
    is carried furthest while the level crosses from the old rows to the new.

    What is left is rounding, and its size is the stream's: over 31 seeds the
    median is 2e-6 and 2.4e-5 at most (macOS on arm64), and this seed's is 8e-7
    there and 1.2e-6 on Linux. So the median is held under a thousandth of the
    prediction's standard error, `sqrt(tau (1 - tau) / n) / f` = 0.06 at the 720
    rows a half-life of 500 weighs and the normal density `f` at its 0.9
    quantile."""
    rng = np.random.default_rng(41)
    n = 4_000
    x = rng.integers(-(2**20), 2**20, (n, 3)) / 2.0**18
    y = 1.0 + x @ np.array([1.0, 0.0, -1.0]) + rng.standard_normal(n)
    y[1_500:] -= 20.0
    spec = rp.spec.quantile(
        "m", targets=["y"], features=FEATURES[:3], quantile=0.9, half_life=500.0
    )
    served = []
    for by in (0.0, 1e9):
        cols = {f: x[:, i] + by for i, f in enumerate(FEATURES) if i < 3}
        out = rp.ModelBank([spec]).fit_predict(pl.DataFrame(cols | {"y": y}))
        served.append(out["m"].struct.field("pred_y").to_numpy().astype(float))
    a, b = served
    assert (np.isnan(a) == np.isnan(b)).all()
    off = np.abs(a - b)
    print(f"features at 1e9: {np.nanmedian(off):.1e}, at most {np.nanmax(off):.1e}")
    assert np.nanmedian(off) < 6e-5
    assert np.nanmax(off) < 5e-4


@pytest.mark.parametrize(("tau", "sign"), [(0.9, 1.0), (0.1, -1.0)])
def test_a_short_memory_covers_nearly_what_it_is_asked(tau, sign):
    """Settled, at a half-life of 20 rows: the mean share of targets at or
    under the prediction over 16 streams is within a point of ``quantile``."""
    n, shares = 3_000, []
    for k in (1, 4, 10, 20):
        for noise in ("normal", "t4", "exponential", "uneven"):
            rng = np.random.default_rng([889, k, len(noise)])
            x = rng.standard_normal((n, k))
            e = {
                "normal": rng.standard_normal,
                "t4": lambda n, rng=rng: rng.standard_t(4, n),
                "exponential": lambda n, rng=rng: rng.standard_exponential(n) - 1.0,
                "uneven": lambda n, rng=rng, x=x: rng.standard_normal(n) * np.exp(0.5 * x[:, 0]),
            }[noise](n)
            y = 1.0 + x @ np.linspace(1.0, -1.0, k) + e
            names = [f"x{i}" for i in range(k)]
            spec = rp.spec.quantile("m", targets=["y"], features=names, quantile=tau, half_life=20)
            df = pl.DataFrame({f: x[:, i] for i, f in enumerate(names)} | {"y": y})
            pred = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()
            shares.append(np.mean(y[600:] <= pred[600:]))
    print(f"tau {tau}: {np.mean(shares):.4f}, {np.min(shares):.3f} to {np.max(shares):.3f}")
    assert sign * (np.mean(shares) - tau) >= -0.01


@pytest.mark.parametrize("refit_rows", [None, 0])
@pytest.mark.parametrize("half_life", [50.0, 1_000.0, float("inf")])
@pytest.mark.parametrize("tau", [0.5, 0.9])
def test_a_wild_feature_value_leaves_the_level_where_the_rows_are(tau, half_life, refit_rows):
    """One value of 1e6 among standard normal ones, twice. The fit answers it by
    a change of that feature's coefficient, which moves the prediction of no row
    like the others: the predictions after it are as near to the true quantile
    as those of the stream without it. Its mean is 1e6 over the rows held, and
    a level that followed the fit there was 8 to 1,000 deviations off."""
    n, at = 5_000, (2_500, 3_200)
    names, beta = FEATURES[:3], np.array([1.0, 0.0, -1.0])
    spec = rp.spec.quantile(
        "m",
        targets=["y"],
        features=names,
        quantile=tau,
        half_life=half_life,
        quantile_refit_rows=refit_rows,
    )
    off = []
    for seed in range(4):
        rng = np.random.default_rng([890, seed])
        x = rng.standard_normal((n, 3))
        y = 1.0 + x @ beta + rng.standard_normal(n)
        true = 1.0 + x @ beta + norm.ppf(tau)
        for wild in (False, True):
            if wild:
                x[list(at), 1] = 1e6
            df = pl.DataFrame({f: x[:, i] for i, f in enumerate(names)} | {"y": y})
            pred = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()
            after = [np.arange(t + 10, t + 600) for t in at]
            off.append([np.mean(np.abs(pred[r] - true[r])) for r in after])
    without, given = np.array(off)[::2].mean(axis=0), np.array(off)[1::2].mean(axis=0)
    print(f"tau {tau}, half-life {half_life:g}: {given.round(3)}, without {without.round(3)}")
    assert (given < without + 0.05).all(), (given, without)
