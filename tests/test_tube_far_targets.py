"""The tube of ``pa`` and of ``sgd`` under ``epsilon_insensitive`` on streams
with far targets, through the bank. Nothing is learned from a residual inside
the tube, which is ``eps`` of the target's own standard deviation wide, so a far
target that widens it stops the fit. The models hold a few by themselves, and
``outlier_threshold`` is for a stream where they keep coming.

The truth moves after the last far target in each stream: a fit that a wide
tube has stopped looks right until then."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp

TIER = "essential"

INF = float("inf")
FAR = 1e6
MODELS = {
    "sgd": lambda **kw: rp.spec.sgd("m", loss="epsilon_insensitive", learning_rate=0.01, **kw),
    "pa": lambda **kw: rp.spec.pa("m", c=0.03, **kw),
}


def _spec(model: str, **kw: Any) -> dict:
    kw = {"targets": ["y"], "features": ["x0", "x1"], "half_life": INF, "eps": 0.1} | kw
    return MODELS[model](**kw)


def _stream(n: int, turn: int, far: list[int], seed: int = 0) -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2))
    line = np.where(np.arange(n) < turn, 2 + 2 * x[:, 0] - x[:, 1], 1 - x[:, 0] + x[:, 1])
    y = line + rng.standard_normal(n)
    y[far] += FAR * rng.choice([-1.0, 1.0], len(far))
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y}), line


def _late_error(spec: dict, df: pl.DataFrame, line: np.ndarray) -> float:
    p = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()
    return float(np.sqrt(np.mean((p - line)[-1000:] ** 2)))


@pytest.mark.parametrize("half_life", [INF, 1000.0])
@pytest.mark.parametrize("model", MODELS)
def test_a_few_far_targets_do_not_stop_the_fit(model, half_life):
    spec = _spec(model, half_life=half_life)
    clean = _late_error(spec, *_stream(8000, 4000, []))
    assert clean < 0.4
    for far in ([4], [15], [1500], [2, 700, 1400, 2100, 2800, 3500]):
        assert _late_error(spec, *_stream(8000, 4000, far)) < clean + 0.15, far


@pytest.mark.parametrize("half_life", [INF, 1000.0])
@pytest.mark.parametrize("model", MODELS)
def test_outlier_threshold_holds_a_stream_of_them(model, half_life):
    """A far target every 100 rows is past what the tube holds by itself; with
    the option the fit is the clean stream's, judged by its targets alone too."""
    df, line = _stream(8000, 4000, list(range(50, 4000, 100)))
    clean = _late_error(_spec(model, half_life=half_life), *_stream(8000, 4000, []))
    assert _late_error(_spec(model, half_life=half_life), df, line) > 1.0
    for kw in ({}, {"outlier_features": False}):
        spec = _spec(model, half_life=half_life, outlier_threshold=5.0, **kw)
        assert _late_error(spec, df, line) < clean + 0.1, kw


#: ``eps_outlier_threshold``'s default, ``sqrt(1 + 2 / 0.3**2)``.
USUAL = 4.818944098266987


def _sd(y: np.ndarray, w: np.ndarray, lam: float, threshold: float = USUAL) -> np.ndarray:
    """The target's standard deviation before each row, from the docstring's
    equations: rows as they come until Kish's count is known to 0.3, or until
    24 are held where the count ends short of that, those rows again from
    their weighted median outward, and the clamp from there. Neither the clamp
    nor the second reading while rows that repeat the value before them have
    more than half the weight."""
    out, m, v, total = [], 0.0, 0.0, 0.0
    repeats, last = 0.0, np.nan  # the weight of the rows that repeat, and the last value
    rows: list[tuple[float, float]] = []
    squares = left = 0.0

    def step(m, v, total, yi, wi, clamp):
        b = wi / (total + wi)
        d = yi - m
        if clamp and v > 0:
            most = np.sqrt(v * max(1 / b, threshold**2))
            d = np.clip(d, -most, most)
        return m + b * d, (1 - b) * v + b * (1 - b) * d * d, total + wi

    for yi, wi in zip(y, w, strict=True):
        out.append(np.sqrt(v))
        if wi == 0:  # moves no clock
            continue
        total *= lam
        repeats *= lam
        rows, squares, left = [(a, c * lam) for a, c in rows], squares * lam * lam, left * lam
        if np.isnan(yi):
            continue
        heavy = wi * (1 + 1e-9) >= total  # one row outweighs the memory: the rows start over
        # At ``inf`` nothing is held, so no row is kept to be read again.
        young = (bool(rows) or heavy) and threshold < INF
        mostly = repeats > total / 2 * (1 + 1e-9)
        m, v, total = step(m, v, total, yi, wi, clamp=not young and not mostly)
        repeats, last = repeats + wi * (yi == last), yi
        if not young:
            continue
        if heavy:
            rows, squares = [], 0.0
        if not rows:
            left = 1.0
        # By value alone: a row goes after those of its own value.
        rows, squares = sorted([*rows, (yi, wi)], key=lambda r: r[0]), squares + wi * wi
        c = np.array([r[1] for r in rows])
        count, ends = c.sum() ** 2 / squares, left * lam
        ends = np.inf if ends == 1 else (1 + ends) / (1 - ends) * count
        known = (count - 1) * 0.09 >= 2
        full = len(rows) >= 24 and max(c) < c.sum() / 2
        if known or (full and (ends - 1) * 0.09 < 2):
            mid = np.interp(c.sum() / 2, np.cumsum(c) - c / 2, [r[0] for r in rows])
            m2 = v2 = t2 = 0.0
            # Walking out from the median: the one below first on a tie, and
            # of one value the last come first.
            outward = sorted(reversed(rows), key=lambda r: (abs(r[0] - mid), r[0] > mid))
            for a, ww in outward:
                m2, v2, t2 = step(m2, v2, t2, a, ww, clamp=t2 >= c.sum() / 2)
            if v > 2 * v2 > 0 and not mostly:
                m, v = m2, v2
            rows = []
        elif len(rows) > 24:  # the lightest joins its nearer neighbor
            i = int(np.argmin(c))
            a, c = rows.pop(i)
            # Of the two beside it, the one below on a tie.
            near = min({max(i - 1, 0), min(i, 23)}, key=lambda k: (abs(rows[k][0] - a), k))
            rows[near] = (rows[near][0], rows[near][1] + c)
    return np.array(out)


WEIGHTS = {
    "equal": lambda z: np.ones(len(z)),
    "spread 1": lambda z: np.exp(z),
    "spread 3": lambda z: np.exp(3 * z),
    "100 and 1 in turn": lambda z: np.where(np.arange(len(z)) % 2 == 1, 100.0, 1.0),
    "60 every tenth": lambda z: np.where(np.arange(len(z)) % 10 == 3, 60.0, 1.0),
    # The others grow by a thousandth a row, so that they are again as heavy as
    # their mean, and take whole steps, some 140 rows after the heavy one.
    "one of 40, wild": lambda z: np.where(np.arange(len(z)) == 9, 40.0, 1.001 ** np.arange(len(z))),
}


@pytest.mark.parametrize("held", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("threshold", [USUAL, 1.0, 12.0, INF])
@pytest.mark.parametrize(
    ("half_life", "weights"),
    [
        (200.0, "equal"),
        (200.0, "spread 1"),
        (200.0, "spread 3"),
        (30.0, "100 and 1 in turn"),
        (30.0, "60 every tenth"),
        (30.0, "one of 40, wild"),
        (5.0, "equal"),
        (1.2, "equal"),
    ],
)
def test_the_tube_is_the_docstrings_equations(half_life, weights, threshold, held):
    """``pa`` through the origin with one feature of 1 and no cap steps a row
    outside the tube onto its edge, so ``|y - p|`` after the step is the tube's
    half-width: ``eps`` of the standard deviation the equations give. Over
    decay, null targets, uneven weights, rows of weight 0 and far targets,
    young and not, where a share ``held`` of the rows is at one value, and at
    other thresholds, ``inf`` the plain standard deviation."""
    rng = np.random.default_rng(4)
    n, lam = 800, 0.5 ** (1 / half_life)
    y = 5 + rng.standard_normal(n)
    y = np.where(np.random.default_rng(5).random(n) < held, 2.0, y)
    y[[3, 9, 60, 200]] = [1e5, -1e4, 1e6, -1e6]
    y[::17] = np.nan
    w = WEIGHTS[weights](rng.standard_normal(n))
    w = np.where(np.arange(n) % 13 == 6, 0.0, w)
    df = pl.DataFrame({"x": np.ones(n), "y": y, "w": w}).with_columns(pl.col("y").fill_nan(None))
    spec = rp.spec.pa(
        "m", targets=["y"], features=["x"], half_life=half_life, eps=0.1, mode="pa",
        fit_intercept=False, standardize=False, weight="w", coef_every=0.0, min_weight=0.0,
        eps_outlier_threshold=threshold,
    )  # fmt: skip
    coef = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("coef").list.get(0)
    b = coef.forward_fill().fill_null(0.0).to_numpy()  # none on a row that teaches nothing
    before = np.concatenate([[0.0], b[:-1]])
    tube = 0.1 * _sd(y, w, lam, threshold)
    stepped = ~np.isnan(y) & (w > 0) & (np.abs(y - before) > tube)
    # A row lighter than the rows' decayed mean weight takes a share of its step.
    learned, whole, num, den = ~np.isnan(y) & (w > 0), np.zeros(n, bool), 0.0, 0.0
    for i in np.flatnonzero(w > 0):
        num, den = lam * num + learned[i] * w[i], lam * den + learned[i]
        whole[i] = learned[i] and w[i] * den >= num * (1 - 1e-12)
    onto = stepped & whole
    assert onto.sum() > 40
    np.testing.assert_allclose(np.abs(y - b)[onto], tube[onto], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(b[~stepped], before[~stepped])


@pytest.mark.parametrize(
    ("repeats", "threshold"), [(False, USUAL), (True, USUAL), (True, 12.0), (True, INF)]
)
@pytest.mark.parametrize("model", MODELS)
def test_chunks_and_a_save_among_the_first_rows_change_nothing(model, repeats, threshold):
    """One chunk, single rows, and a save and load after every row up to the
    100th, two groups with late labels, uneven weights, rows of weight 0, null
    targets and far ones: the same bits, and the same file at the end. Again
    with a target that is 0 on five rows in six beside one that joins late and
    repeats on about half, at other thresholds too."""
    rng = np.random.default_rng(3)
    n = 120
    i = np.arange(n)
    df = pl.DataFrame(
        {
            "t": (i // 2).astype(float),
            "known": (i // 2) + 5.0,
            "g": np.tile(["a", "b"], n // 2),
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "y": rng.normal(size=n) * np.where(np.isin(i, [6, 21, 90]), 1e7, 1.0),
            "w": np.where(i % 9 == 5, 0.0, 1.0 + i % 3),
        }
    ).with_columns(y=pl.when(pl.int_range(n) % 7 != 4).then("y"))
    if repeats:
        held = np.repeat(rng.normal(size=n), rng.integers(1, 4, n))[: n // 2].repeat(2)
        df = df.with_columns(
            y=pl.when(pl.Series(i // 2 % 6 != 0) & pl.col("y").is_not_null())
            .then(0.0)
            .otherwise("y"),
            z=pl.when(pl.Series((i > 60) & (i % 11 != 0))).then(pl.Series(held)),
        )
    spec = _spec(
        model, targets=["y", "z"] if repeats else ["y"], group="g", weight="w", clock="t",
        label_clock="known", half_life=60.0, gap_cap=50.0, coef_every=1.0,
        eps_outlier_threshold=threshold,
    )  # fmt: skip
    whole = rp.ModelBank([spec]).fit_predict(df)
    rows, saved = rp.ModelBank([spec]), rp.ModelBank([spec])
    a, b = [], []
    for k in range(n):
        a.append(rows.fit_predict(df[k : k + 1]))
        if k < 100:
            saved = rp.ModelBank.load_bytes(saved.save_bytes())
        b.append(saved.fit_predict(df[k : k + 1]))
    assert pl.concat(a).equals(whole)
    assert pl.concat(b).equals(whole)
    assert rows.save_bytes() == saved.save_bytes()


@pytest.mark.parametrize("model", MODELS)
def test_the_weights_unit_is_free(model):
    """Weights times a power of two are the same fit to the bit, far targets
    young and old among them."""
    df, _ = _stream(600, 300, [5, 90, 200])
    w = np.random.default_rng(1).uniform(0.2, 3.0, 600)
    got = [
        rp.ModelBank([_spec(model, weight="w", half_life=80.0, min_weight=0.0)])
        .fit_predict(df.with_columns(w=pl.Series(w * unit)))["m"]
        .struct.field("pred_y")
        for unit in (1.0, 2.0**-40, 2.0**40)
    ]
    assert got[0].equals(got[1]) and got[0].equals(got[2])


@pytest.mark.parametrize("model", MODELS)
def test_a_target_near_one_value_loses_its_tube_and_one_at_it_does_not(model):
    """What the tube does not cover. At exactly 0 on 19 rows in 20 a target's
    spread follows its other rows, and one that is within 1e-6 of 0 there, and
    so never repeats, loses it: its tube is a fraction as wide and the fit
    follows noise that the other's passes over. The two differ by less than
    any fit could tell but for that."""
    rng = np.random.default_rng(12)
    n = 40_000
    x = rng.standard_normal((n, 2))
    line = 2 + 2 * x[:, 0] - x[:, 1]
    off = rng.random(n) < 0.05
    y = np.where(off, line + rng.standard_normal(n), 0.0)
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})
    near = df.with_columns(y=pl.Series(y + np.where(off, 0.0, 1e-6 * rng.standard_normal(n))))
    spec = _spec(model, half_life=10.0, eps=0.1)
    errors = []
    for d in (df, near):
        p = rp.ModelBank([spec]).fit_predict(d)["m"].struct.field("pred_y").to_numpy()
        errors.append(np.sqrt(np.mean((p - 0.05 * line)[1000:] ** 2)))
    assert 1.05 < errors[1] / errors[0] < 1.25


def test_a_wider_threshold_keeps_the_tube_of_a_target_near_one_value():
    """Both sides of the setting. Near 0 on 19 rows in 20 and never at it, a
    target keeps its tube at a threshold of 30, whose fit is the unheld one,
    where the default's errs more. A far target then costs the wider one some
    rows, and the unheld one a fit stopped for hundreds."""
    rng = np.random.default_rng(12)
    n = 40_000
    x = rng.standard_normal((n, 2))
    line = 2 + 2 * x[:, 0] - x[:, 1]
    off = rng.random(n) < 0.05
    y = np.where(off, line + rng.standard_normal(n), 1e-6 * rng.standard_normal(n))
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})

    def error(d, truth, threshold, half_life):
        spec = _spec("pa", half_life=half_life, eps_outlier_threshold=threshold)
        p = rp.ModelBank([spec]).fit_predict(d)["m"].struct.field("pred_y").to_numpy()
        return float(np.sqrt(np.mean((p - truth)[1000:] ** 2)))

    usual, wide, none = (error(df, 0.05 * line, t, 10.0) for t in (USUAL, 30.0, INF))
    assert usual > 1.05 * none
    assert abs(wide / none - 1) < 0.01
    far, truth = _stream(3000, 1100, [1000])
    usual, wide, none = (error(far, truth, t, 200.0) for t in (USUAL, 30.0, INF))
    assert usual < 1.5 and wide < 1.5 < none


#: What 2.4.0 predicts on rows 30, 199 and 399 of the stream below.
IN_2_4_0 = {
    ("pa", 1.0): ("0x1.56cd58fec883ep-2", "0x1.0133e3547f98fp+0", "0x1.040350c729cebp+0"),
    ("pa", 0.9): ("0x1.418195d4130bep-2", "0x1.2b3f89986c474p+0", "0x1.9e58341474e62p-1"),
    ("pa", 0.5): ("0x1.1bad603d3b6ddp-2", "0x1.45e2fd39c6f1bp+1", "0x1.59d027013c8c8p-1"),
    ("sgd", 1.0): ("0x1.2d0b8b4069156p-7", "0x1.f4e68f0eb368cp-5", "0x1.20b641d0efaa8p-3"),
    ("sgd", 0.9): ("0x1.ba8f6a446a8d4p-7", "0x1.701ce2b031c01p-4", "0x1.cd1c84a87e4f0p-4"),
    ("sgd", 0.5): ("0x1.0e2ac8a965188p-4", "0x1.8df573d292234p-1", "0x1.b59908d39b934p-2"),
}


def _exact_stream(n: int = 400) -> pl.DataFrame:
    """Dyadic features, targets and weights, with null targets, rows of weight
    0 and four far targets, young ones among them: no draw that a platform's
    math library rounds."""
    state, draws = 7, []
    for _ in range(4 * n):
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        draws.append((state >> 53) - 1023.5)
    rows = []
    for i in range(n):
        x0, x1, e, d = np.array(draws[4 * i : 4 * i + 4]) / [512, 512, 1024, 1024]
        y = (2 + 2 * x0 - x1 if i < 200 else 1 - x0 + x1) + e
        y += {1: FAR, 9: -FAR / 10, 60: FAR, 150: FAR}.get(i, 0.0)
        rows.append((x0, x1, None if i % 17 == 5 else y, 0.0 if i % 13 == 6 else 0.5 + abs(d)))
    return pl.DataFrame(rows, schema=["x0", "x1", "y", "w"], orient="row")


@pytest.mark.parametrize(("model", "lam"), IN_2_4_0)
def test_an_infinite_threshold_is_2_4_0_to_the_bit(model, lam):
    """Nothing is held, and nothing is kept for it. ``sgd`` is without its
    intercept, which starts elsewhere than in 2.4.0."""
    kw = dict(targets=["y"], features=["x0", "x1"], weight="w", lam=lam, eps=0.1, min_weight=0.0)
    kw["eps_outlier_threshold"] = INF
    if model == "pa":
        spec = rp.spec.pa("m", c=0.25, **kw)
    else:
        spec = rp.spec.sgd(
            "m", loss="epsilon_insensitive", learning_rate=0.0625, schedule="constant",
            fit_intercept=False, **kw,
        )  # fmt: skip
    bank = rp.ModelBank([spec])
    p = bank.fit_predict(_exact_stream())["m"].struct.field("pred_y")
    assert tuple(float(p[i]).hex() for i in (30, 199, 399)) == IN_2_4_0[model, lam]
    saved = bank.save_bytes()
    assert b"young_spread" not in saved and b"repeats" not in saved


@pytest.mark.parametrize("model", MODELS)
def test_the_threshold_is_refused_where_it_does_nothing_and_where_it_is_none(model):
    """Above 0 or ``inf``; no null, which might be read as off; and on ``sgd``
    only under the loss that draws a tube."""
    for bad in (0, -1.0):
        with pytest.raises(ValueError, match=r"eps_outlier_threshold must be above 0, but it is"):
            _spec(model, eps_outlier_threshold=bad)
    with pytest.raises(ValueError, match=r"eps_outlier_threshold must be a number.*NaN"):
        _spec(model, eps_outlier_threshold=float("nan"))
    with pytest.raises(TypeError, match=r"eps_outlier_threshold must be a number.*None"):
        _spec(model, eps_outlier_threshold=None)
    # A spec written by hand, as a TOML file or a dict, is held to the same.
    spec = _spec(model, eps_outlier_threshold=10.0)
    for bad, said in ((None, "invalid type: null"), (0.0, "must be above 0")):
        spec["model"]["eps_outlier_threshold"] = bad
        with pytest.raises(ValueError, match=said):
            rp.ModelBank([spec])
    if model == "sgd":
        for loss in ("squared", "huber", "poisson", "logistic"):
            for t in (10.0, INF):
                with pytest.raises(
                    ValueError, match=r'applies only under loss="epsilon_insensitive"'
                ):
                    rp.spec.sgd(
                        "m", targets=["y"], features=["x"], half_life=9.0, loss=loss,
                        eps_outlier_threshold=t,
                    )  # fmt: skip


@pytest.mark.parametrize("model", MODELS)
def test_the_default_threshold_is_a_known_variances_and_is_left_out_of_the_spec(model):
    """One number, the Rust side's, which the spec does not repeat: a spec that
    names the default is the spec that leaves it out, and a bank reports the
    dict it was given."""
    assert USUAL == (1 + 2 / 0.3**2) ** 0.5
    plain = _spec(model)
    assert "eps_outlier_threshold" not in plain["model"]
    assert _spec(model, eps_outlier_threshold=USUAL) == plain
    for t in (10.0, INF):
        spec = _spec(model, eps_outlier_threshold=t)
        assert spec["model"]["eps_outlier_threshold"] == t
        assert rp.ModelBank([spec]).specs[0] == spec
