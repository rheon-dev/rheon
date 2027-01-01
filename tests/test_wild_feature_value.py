"""``quantile`` and ``huber`` after a wild feature value, under the default
ridge (docs/PLAN.md tasks 1088 and 1089): the slopes stay, as a batch fit's do.

The ridge was relative to the features' variance over every row at its full
weight. A row with a feature at 1e6 is outside the quantile band, or far down
``huber``'s weight, so the Gram did not hold what the variance counted, and the
feature's slope went to 0 for as long as the row was remembered."""

from __future__ import annotations

import json
from statistics import NormalDist

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import HuberRegressor, QuantileRegressor

from rheon import polars as rp

TIER = "essential"

INF = float("inf")
SLOPES = np.array([0.7, -1.3, 2.1, 0.0, 0.4])
FEATURES = [f"x{j}" for j in range(5)]
#: The column of the wild values.
WILD = 2


def _correlated(rng: np.random.Generator, n: int) -> np.ndarray:
    z = rng.standard_normal((n, 5))
    x = z.copy()
    for j in range(1, 5):
        x[:, j] = 0.6 * x[:, j - 1] + 0.8 * z[:, j]
    return x


def _frame(x: np.ndarray, y: np.ndarray, **more: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({f: x[:, j] for j, f in enumerate(FEATURES)} | {"y": y} | more)


def _floats(out: pl.DataFrame, name: str, field: str = "pred_y") -> np.ndarray:
    return out[name].struct.field(field).cast(pl.Float64).fill_null(np.nan).to_numpy()


def _rare(seed: int, size: float, per_thousand: int, n: int = 3000):
    """One feature at plus or minus `size` on some rows, which the target
    follows."""
    rng = np.random.default_rng([20261231, 7, seed])
    x = _correlated(rng, n)
    noise = rng.standard_normal(n)
    far = rng.random(n) < per_thousand / 1000
    x[far, WILD] = size * rng.choice([-1.0, 1.0], far.sum())
    return x, -3.0 + x @ SLOPES, noise, far


@pytest.mark.parametrize(
    ("seed", "tau"),
    [(22, 0.98), *((s, t) for s in (0, 1) for t in (0.05, 0.25, 0.5, 0.9, 0.98))],
)
def test_wild_rows_the_target_follows_leave_the_slopes(seed, tau):
    """One row in a hundred at 1e6, the target following it. Seed 22 at level
    0.98 has four among the 500 rows of the refit. A form of this fix whose
    refit held those rows as steps alone, and their curvature in its scales,
    left the wild feature's slope at 0.0013: 396 rows followed at an error over
    5."""
    x, line, noise, far = _rare(seed, 1e6, 10)
    truth = line + NormalDist().inv_cdf(tau)
    for half_life in (INF, 300.0):
        spec = rp.spec.quantile(
            "m", targets=["y"], features=FEATURES, quantile=tau, half_life=half_life
        )
        out = rp.ModelBank([spec]).fit_predict(_frame(x, line + noise))
        off = np.abs(_floats(out, "m") - truth)
        for rows in (slice(500, 900), slice(900, 3000)):
            # A wild row's own prediction moves by 1 for a millionth in the slope.
            judged = off[rows][~far[rows]]
            assert np.isfinite(judged).all()
            assert np.quantile(judged, 0.95) < 2.0, (half_life, rows)
            assert np.median(judged) < 0.5, (half_life, rows)


@pytest.mark.parametrize("tau", [0.5, 0.9])
@pytest.mark.parametrize("size", [1e4, 1e6])
def test_after_one_wild_value_a_quantile_is_the_batch_fit(tau, size):
    """scikit-learn's ``QuantileRegressor``, the exact linear program without a
    penalty, on the same rows, one of which holds a wild value 1,000 rows back.
    The two predict the next 200 rows within 0.1 of a standard deviation of the
    noise of each other. 2.4.0 was 1.1 to 1.4 away."""
    apart = []
    for seed in range(3):
        rng = np.random.default_rng([1089, seed])
        n = 2200
        x = _correlated(rng, n)
        x[1000, WILD] = size
        y = -3.0 + x @ SLOPES + rng.standard_normal(n)
        spec = rp.spec.quantile("m", targets=["y"], features=FEATURES, quantile=tau, half_life=INF)
        pred = _floats(rp.ModelBank([spec]).fit_predict(_frame(x, y)), "m")[2000:]
        unit = np.abs(x[:2000]).max(axis=0)
        batch = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs")
        batch.fit(x[:2000] / unit, y[:2000])
        apart.append(float(np.abs(pred - batch.predict(x[2000:] / unit)).mean()))
    print(tau, size, [round(a, 4) for a in apart])
    assert max(apart) < 0.1, apart


@pytest.mark.parametrize("event", ["followed", "misleading", "shift"])
@pytest.mark.parametrize("norm", ["huber", "tukey"])
def test_after_a_wild_value_huber_is_the_batch_fit(norm, event):
    """scikit-learn's ``HuberRegressor`` on the same rows, for a row at 1e6 the
    target follows, one it does not, and a feature that moves by 1e5 for good.
    A batch Huber fit gives a far feature value its leverage, so both lose the
    slope to the misleading row; a norm that rejects the row is held to the batch
    fit without it. After the shift 2.4.0 was 0.12 away, and with ``tukey`` it
    lost the slope to the one row it had rejected, 1.1 away. (A shift is a jump of
    the target ``tukey`` rejects for good, whatever the ridge, and is left out.)"""
    if (norm, event) == ("tukey", "shift"):
        pytest.skip("rejected by the norm, not the ridge")
    apart = []
    for seed in range(3):
        rng = np.random.default_rng([1088, seed])
        n = 2200
        x = _correlated(rng, n)
        noise = rng.standard_normal(n)
        y = -3.0 + x @ SLOPES + noise
        if event == "shift":
            x[1000:, WILD] += 1e5
        else:
            x[1000, WILD] = 1e6
        if event != "misleading":
            y = -3.0 + x @ SLOPES + noise
        spec = rp.spec.huber("m", targets=["y"], features=FEATURES, half_life=INF, norm=norm)
        pred = _floats(rp.ModelBank([spec]).fit_predict(_frame(x, y)), "m")[2000:]
        kept = (np.arange(n) < 2000) & ((norm == "huber") | (np.arange(n) != 1000))
        middle, unit = x[kept].mean(axis=0), x[kept].std(axis=0)
        batch = HuberRegressor(alpha=0.0, tol=1e-10, max_iter=10_000)
        batch.fit((x[kept] - middle) / unit, y[kept])
        apart.append(float(np.abs(pred - batch.predict((x[2000:] - middle) / unit)).mean()))
    print(norm, event, [round(a, 4) for a in apart])
    assert max(apart) < 0.06, apart


#: What a spec of either model takes beside its targets and features.
OPTIONS: dict[str, dict] = {
    "plain": {},
    "origin": {"fit_intercept": False},
    "weights": {"weight": "w"},
    "groups": {"group": "g"},
    "embargo": {"clock": "t", "gap_cap": 20.0, "embargo": 5.0},
    "labels": {"clock": "t", "gap_cap": 20.0, "label_clock": "known"},
    "two targets": {"targets": ["y", "z"]},
    "rare solves": {"solve_every": 50.0},
    "no refit": {"refit": 0},
}


def _model(kind: str, name: str, half_life: float, options: dict):
    options = {"targets": ["y"], **options}
    refit = {} if "refit" not in options else {"refit_rows": options.pop("refit")}
    if kind == "bagged":
        base = {"type": "quantile", "quantile": 0.75}
        if refit:
            base["quantile_refit_rows"] = 0
        if "solve_every" in options:
            base["solve_every"] = options.pop("solve_every")
        return rp.spec.online_bagging_regressor(
            name, base=base, features=FEATURES, half_life=half_life, n_models=3, seed=1, **options
        )
    options["max_rows_between_coefs"] = 50
    if kind == "quantile":
        options |= {"quantile": 0.75} | {f"quantile_{k}": v for k, v in refit.items()}
    else:
        options |= {"huber_scale": kind.removeprefix("huber_")}
        options |= {f"huber_{k}": v for k, v in refit.items()}
    builder = rp.spec.quantile if kind == "quantile" else rp.spec.huber
    return builder(name, features=FEATURES, half_life=half_life, **options)


@pytest.mark.parametrize("option", list(OPTIONS))
@pytest.mark.parametrize("kind", ["quantile", "huber_mad", "huber_rms", "bagged"])
def test_the_slopes_stay_under_every_option_whatever_the_chunks(kind, option):
    """Wild rows in a stream with nulls and rows of weight 0, by every way a row
    reaches the fit: the error on ordinary rows stays within the noise, and the
    output is the same to the bit in one chunk, in chunks of 97 rows, and saved
    and loaded at a row past the refit, before it, and on a wild row."""
    options = dict(OPTIONS[option])
    if (kind, option) == ("bagged", "two targets"):
        pytest.skip("an ensemble takes one target")
    x, line, noise, far = _rare(5, 1e6, 6, n=2400)
    if "fit_intercept" in options:
        line = line + 3.0
    rng = np.random.default_rng(3)
    n = len(line)
    y = line + noise
    t = np.cumsum(rng.exponential(1.0, n))
    null = rng.random(n) < 0.03
    weight = np.where(rng.random(n) < 0.05, 0.0, rng.uniform(0.5, 2.0, n))
    df = _frame(
        x, y, z=2.0 * line - noise, g=np.arange(n) % 2, t=t, w=weight,
        known=t + rng.uniform(0.5, 6.0, n),
    ).with_columns(y=pl.when(pl.Series(null)).then(None).otherwise(pl.col("y")))  # fmt: skip
    specs = [
        _model(kind, "forever", INF, options),
        _model(kind, "decays", 400.0, options),
    ]
    whole = rp.ModelBank(specs).fit_predict(df)
    bank = rp.ModelBank(specs)
    parts = [bank.fit_predict(df.slice(i, 97)) for i in range(0, n, 97)]
    assert pl.concat(parts).equals(whole, null_equal=True)
    for cut in (200, int(np.flatnonzero(far)[2]) + 1, 1500):
        bank = rp.ModelBank(specs)
        head = bank.fit_predict(df.slice(0, cut))
        loaded = rp.ModelBank.load_bytes(bank.save_bytes(), specs=specs)
        again = pl.concat([head, loaded.fit_predict(df.slice(cut))])
        assert again.equals(whole, null_equal=True), cut
    level = 0.0 if kind.startswith("huber") else NormalDist().inv_cdf(0.75)
    rows = (np.arange(n) >= 1400) & ~far
    for name in ("forever", "decays"):
        off = np.abs(_floats(whole, name) - (line + level))[rows]
        print(kind, option, name, round(float(np.median(off)), 3))
        assert np.isfinite(off).all()
        assert np.median(off) < 0.5, (name, np.median(off))


def _mostly_zero(seed: int, n: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Four features as a trade stream has them and a target that is 0 on four
    rows of five: two of the features are constant over most of those."""
    r = np.random.default_rng(seed)
    side = np.where(r.random(n) < 0.5, 1.0, -1.0)
    side = np.sign(np.convolve(side, np.ones(7), "same"))
    size = np.exp(r.normal(0.0, 1.5, n)).round(2)
    gap = side * np.exp(r.normal(0.0, 0.5, n)).round(1)
    y = np.where(r.random(n) < 0.8, 0.0, (r.normal(0.0, 1.0, n) + 0.5 * side).round(1))
    return np.stack([size, side, np.r_[0.0, y[:-1]], gap], 1), y


def test_a_target_that_is_mostly_one_value_leaves_huber_learning() -> None:
    """The median residual is 0 while the fit holds the repeated value, and the
    rows off it have next to no weight, so the first residuals above 0 are of
    the size of ``1e-287``. Read as the scale once the fit moves off the value,
    they leave a fit with next to none of its rows' weight, and every row after
    with none. This passes on 2.4.0 too, whose slopes the penalty had taken to
    exactly 0 on these streams, and the residuals with them. It fails on a build
    with the curvature's scales and the scale's histogram as it was: 6 of these
    24 fits ended with under a thousandth of their rows' weight."""
    share = []
    for seed in range(24):
        x, y = _mostly_zero(seed)
        names = [f"x{i}" for i in range(4)]
        df = pl.DataFrame({c: x[:, i] for i, c in enumerate(names)} | {"y": y})
        spec = rp.spec.huber("m", targets=["y"], features=names, half_life=60.0)
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        state = json.loads(bank.write_json())["states"][0][0][1]["models"][0]["model"]
        share.append(state["Robust"]["wj"][0] / state["Robust"]["wobs"][0])
    assert min(share) > 0.5, share
