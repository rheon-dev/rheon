"""`glm`'s offset and exposure (docs/PLAN.md task 803).

A column added to each row's linear predictor, ``eta = x'b + o``, or a
column of exposures whose log is added. The oracle is statsmodels'
``GLM(offset=, exposure=, var_weights=)``, the rows at their decayed weights
``w * 0.5 ** (age / half_life)``: a refit of every row lands on its fit to
the rounding, at no decay and under decay, and the one-pass fit after the
default refit lands within the tolerance `tests/test_second_opinion_glm.py`
holds the fit without an offset to. The rest is the bank's side: the row's
own offset in its prediction, a null that skips the row, an exposure not
above 0 refused naming its row, chunking, a saved state, and the refusals.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "essential"

POWER = 1.5


def stream(
    family: str, link: str, n: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An intercept and two standard normal features, an offset, and a
    target of ``family`` whose mean is ``g^-1(x'b + o)``. Under the log
    link the offset is the log of an exposure from 0.2 to 5; under the
    inverse and power links it keeps ``eta`` above 0."""
    rng = np.random.default_rng([803, seed, n, len(family), len(link)])
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    if link == "log":
        o = np.log(rng.uniform(0.2, 5.0, n))
        eta = X @ np.array([0.3, 0.4, -0.2]) + o
        mu = np.exp(eta)
    elif link == "logit":
        o = rng.uniform(-1.0, 1.0, n)
        eta = X @ np.array([0.3, 0.8, -0.5]) + o
        mu = 1.0 / (1.0 + np.exp(-eta))
    else:
        o = rng.uniform(0.0, 0.5, n)
        eta = X @ np.array([1.0, 0.1, -0.05]) + o
        mu = 1.0 / eta if link == "inverse" else eta ** (1.0 / (1.0 - POWER))
    if family == "poisson":
        y = rng.poisson(mu).astype(float)
    elif family == "binomial":
        y = (rng.uniform(size=n) < mu).astype(float)
    elif family == "gamma":
        y = rng.gamma(2.0, mu / 2.0)
    else:
        # A Tweedie amount: exact zeros, and a Gamma amount past them, of
        # mean `mu`.
        keep = rng.uniform(size=n) < 0.7
        y = np.where(keep, rng.gamma(2.0, mu / 2.0) / 0.7, 0.0)
    return X, y, o


def sm_family(family: str, link: str) -> sm.families.Family:
    links = sm.families.links
    lk = {
        "log": links.Log(),
        "logit": links.Logit(),
        "inverse": links.InversePower(),
        "power": links.Power(1.0 - POWER),
    }[link]
    if family == "poisson":
        return sm.families.Poisson(lk)
    if family == "binomial":
        return sm.families.Binomial(lk)
    if family == "gamma":
        return sm.families.Gamma(lk)
    return sm.families.Tweedie(lk, var_power=POWER)


def frame(X: np.ndarray, y: np.ndarray, o: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y, "o": o, "u": np.exp(o)})


def spec(family: str, link: str, **kw: object) -> dict:
    args: dict = dict(
        targets=["y"],
        features=["x1", "x2"],
        family=family,
        link=link,
        half_life=float("inf"),
        # The penalty the oracle leaves out at a ridge of 1e-10: each
        # feature's mean square, the first release's form.
        standardize=None,
    )
    if family == "tweedie":
        args["var_power"] = POWER
    args.update(kw)
    return rp.spec.glm("m", **args)


def coef(bank: rp.ModelBank) -> np.ndarray:
    return np.array([r["coef"] for r in bank.coef().iter_rows(named=True)], dtype=float)


def oracle(
    family: str, link: str, X: np.ndarray, y: np.ndarray, o: np.ndarray, half_life: float, use: str
) -> sm.genmod.generalized_linear_model.GLMResults:
    """statsmodels' fit at the decayed weights, the offset or the exposure
    given to it as the bank was given it."""
    n = len(y)
    v = np.ones(n) if np.isinf(half_life) else 0.5 ** ((n - 1 - np.arange(n)) / half_life)
    given = {"offset": o} if use == "offset" else {"exposure": np.exp(o)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.GLM(y, X, family=sm_family(family, link), var_weights=v, **given).fit(
            tol=1e-12, maxiter=200
        )


CASES = [
    ("poisson", "log"),
    ("gamma", "log"),
    ("tweedie", "log"),
    ("binomial", "logit"),
    ("gamma", "inverse"),
    ("tweedie", "power"),
]


@pytest.mark.parametrize("half_life", [float("inf"), 500.0])
@pytest.mark.parametrize(("family", "link"), CASES)
def test_a_refit_of_every_row_is_statsmodels_fit_with_the_offset(family, link, half_life):
    """At a negligible ridge a refit of every row is the batch maximum
    likelihood: within 1e-8 of statsmodels' standard errors (measured:
    at most 9e-12), the offset given as an offset, and under the log link
    as an exposure too."""
    n = 2000
    X, y, o = stream(family, link, n)
    uses = ["offset", "exposure"] if link == "log" else ["offset"]
    for use in uses:
        col = "o" if use == "offset" else "u"
        s = spec(family, link, half_life=half_life, ridge=1e-10, refit_rows=n, **{use: col})
        bank = rp.ModelBank([s])
        bank.fit(frame(X, y, o))
        f = oracle(family, link, X, y, o, half_life, use)
        gap = float(np.max(np.abs(coef(bank) - f.params) / f.bse))
        assert gap < 1e-8, (use, gap, coef(bank), f.params)


@pytest.mark.parametrize("half_life", [float("inf"), 500.0])
@pytest.mark.parametrize(("family", "link"), CASES)
def test_the_one_pass_fit_lands_on_statsmodels_fit_with_the_offset(family, link, half_life):
    """At the defaults (the first rows' refit, then one Newton step a
    row), within 0.25 of statsmodels' standard errors, the tolerance the
    fit without an offset is held to at this size (measured: at most
    0.15, the power link under decay; 0.07 under the log link)."""
    n = 3000
    X, y, o = stream(family, link, n)
    bank = rp.ModelBank([spec(family, link, half_life=half_life, offset="o")])
    bank.fit(frame(X, y, o))
    f = oracle(family, link, X, y, o, half_life, "offset")
    gap = float(np.max(np.abs(coef(bank) - f.params) / f.bse))
    assert gap <= 0.25, (gap, coef(bank), f.params)


def test_an_exposure_is_the_offset_of_its_log():
    """``exposure=u`` and ``offset=ln u`` are one model: every output to a
    few ulps (the log is taken once in each, by a different library)."""
    X, y, o = stream("poisson", "log", 1500)
    df = frame(X, y, o)
    a = rp.ModelBank([spec("poisson", "log", half_life=300.0, exposure="u")]).fit_predict(df)
    b = rp.ModelBank([spec("poisson", "log", half_life=300.0, offset="o")]).fit_predict(df)
    pa = a["m"].struct.field("pred_y").to_numpy()
    pb = b["m"].struct.field("pred_y").to_numpy()
    assert np.array_equal(np.isnan(pa), np.isnan(pb))
    assert np.allclose(pa, pb, rtol=1e-9, atol=0, equal_nan=True)


def test_the_prediction_holds_the_rows_own_offset():
    """The offset is known before the target: a row's prediction is the
    mean at the fit before it, with its own offset, ``g^-1(x'b + o)``."""
    X, y, o = stream("poisson", "log", 1500)
    bank = rp.ModelBank([spec("poisson", "log", offset="o")])
    bank.fit(frame(X, y, o))
    b = coef(bank)
    rng = np.random.default_rng(1)
    Xn = np.column_stack([np.ones(5), rng.standard_normal((5, 2))])
    on = np.array([-2.0, -0.5, 0.0, 1.0, 3.0])
    got = bank.predict(frame(Xn, np.zeros(5), on))["m"].struct.field("pred_y").to_numpy()
    assert got == pytest.approx(np.exp(Xn @ b + on), rel=1e-12)


def test_the_prediction_is_made_before_the_row_is_learned():
    """Hard rule 2 with an offset: a row's target moves no prediction up
    to it, its offset moves its own."""
    X, y, o = stream("poisson", "log", 600)
    s = spec("poisson", "log", offset="o")
    base = rp.ModelBank([s]).fit_predict(frame(X, y, o))["m"].struct.field("pred_y")
    y2 = y.copy()
    y2[300] += 40.0
    moved = rp.ModelBank([s]).fit_predict(frame(X, y2, o))["m"].struct.field("pred_y")
    assert base[:301].equals(moved[:301], null_equal=True)
    o2 = o.copy()
    o2[300] += 1.0
    shifted = rp.ModelBank([s]).fit_predict(frame(X, y, o2))["m"].struct.field("pred_y")
    assert base[:300].equals(shifted[:300], null_equal=True)
    assert shifted[300] == pytest.approx(base[300] * np.e, rel=1e-12)


@pytest.mark.parametrize("use", ["offset", "exposure"])
def test_a_null_offset_skips_the_row_as_a_null_feature_does(use):
    """A row whose offset or exposure is null reports nothing, learns
    nothing and moves no clock: the other rows' outputs are those of the
    stream without it, and it is counted in ``rows_skipped``."""
    X, y, o = stream("poisson", "log", 800)
    df = frame(X, y, o).with_columns(t=pl.int_range(pl.len()).cast(pl.Float64))
    col = "o" if use == "offset" else "u"
    holed = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 400).then(None).otherwise(pl.col(col)).alias(col)
    )
    s = spec("poisson", "log", half_life=100.0, clock="t", gap_cap=5.0, **{use: col})
    full = rp.ModelBank([s])
    out = full.fit_predict(holed)
    alone = rp.ModelBank([s]).fit_predict(df.filter(pl.int_range(pl.len()) != 400))
    fields = out.select(pl.col("m").struct.unnest()).drop("coef")
    assert fields.row(400) == tuple(None for _ in fields.columns)
    kept = fields.filter(pl.int_range(pl.len()) != 400)
    assert kept.equals(alone.select(pl.col("m").struct.unnest()).drop("coef"), null_equal=True)
    assert full.summary()["rows_skipped"].to_list() == [1]


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_an_exposure_not_above_0_is_refused_naming_the_row(bad):
    X, y, o = stream("poisson", "log", 60)
    df = frame(X, y, o)
    u = df["u"].to_list()
    u[23] = bad
    bank = rp.ModelBank([spec("poisson", "log", exposure="u")])
    with pytest.raises((pl.exceptions.ComputeError, ValueError)) as e:
        bank.fit(df.with_columns(u=pl.Series(u)))
    msg = str(e.value)
    assert "at row 23" in msg and "an exposure must be above 0" in msg, msg


@pytest.mark.parametrize("chunks", [7, 300])
def test_chunking_moves_nothing(chunks):
    X, y, o = stream("gamma", "log", 1200)
    df = frame(X, y, o)
    s = spec("gamma", "log", half_life=200.0, offset="o", refit_rows=100)
    whole = rp.ModelBank([s]).fit_predict(df)
    bank = rp.ModelBank([s])
    step = -(-len(df) // chunks)
    parts = [bank.fit_predict(df[i : i + step]) for i in range(0, len(df), step)]
    drop = ["coef"]
    a = whole.select(pl.col("m").struct.unnest()).drop(drop)
    b = pl.concat(parts).select(pl.col("m").struct.unnest()).drop(drop)
    assert a.equals(b, null_equal=True)


@pytest.mark.parametrize("cut", [50, 150, 599])
def test_a_saved_state_goes_on_to_the_bit(cut, tmp_path):
    """Saved with the refit's buffer part full, its rows holding their
    exposures, and after it ran."""
    X, y, o = stream("poisson", "log", 600)
    df = frame(X, y, o)
    s = spec("poisson", "log", half_life=100.0, exposure="u", offset="o", refit_rows=120)
    whole = rp.ModelBank([s]).fit_predict(df)
    first = rp.ModelBank([s])
    head = first.fit_predict(df[:cut])
    first.save(tmp_path / "glm.state")
    tail = rp.ModelBank.load(tmp_path / "glm.state").fit_predict(df[cut:])
    a = whole.select(pl.col("m").struct.unnest()).drop("coef")
    b = pl.concat([head, tail]).select(pl.col("m").struct.unnest()).drop("coef")
    assert a.equals(b, null_equal=True)


def test_an_offset_that_is_the_target_is_refused():
    with pytest.raises(ValueError) as e:
        rp.ModelBank([spec("poisson", "log", offset="y")])
    assert "is both a target and an offset or exposure" in str(e.value), str(e.value)


def _pieces(df: pl.DataFrame, rows: int) -> pl.DataFrame:
    """``df`` as one frame of Polars chunks of ``rows`` rows each, not
    rechunked: what a concatenation, a sort or a sample hands the bank."""
    parts = [df.slice(i, rows) for i in range(0, df.height, rows)]
    return pl.concat(parts, rechunk=False)


@pytest.mark.parametrize("rows", [1, 7, 300])
@pytest.mark.parametrize(
    "kw",
    [dict(offset="o"), dict(exposure="u"), dict(offset="o", exposure="u")],
    ids=["offset", "exposure", "both"],
)
def test_a_frame_of_many_chunks_moves_nothing(kw, rows, tmp_path):
    """An offset and an exposure in a frame of several Polars chunks: the
    eager call, the IO plugin over a query and the bank fed the chunks one
    at a time each give the one-chunk frame's numbers. An exposure in more
    than one chunk was refused as a column of the wrong type: the bank reads
    it as a feature, in parts, and its check read one whole array."""
    X, y, o = stream("poisson", "log", 600)
    df = frame(X, y, o)
    s = spec("poisson", "log", half_life=100.0, refit_rows=60, **kw)
    whole = rp.ModelBank([s]).fit_predict(df).select(pl.col("m").struct.unnest()).drop("coef")
    many = _pieces(df, rows)
    assert many.n_chunks() == -(-df.height // rows)
    eager = rp.ModelBank([s]).fit_predict(many).select(pl.col("m").struct.unnest()).drop("coef")
    assert whole.equals(eager, null_equal=True)
    framed = many.rheon.fit_predict([s]).select(pl.col("m").struct.unnest()).drop("coef")
    assert whole.equals(framed, null_equal=True)
    path = tmp_path / "many.parquet"
    many.write_parquet(path, row_group_size=rows)
    plugin = (
        pl.scan_parquet(path)
        .rheon.fit_predict([s], chunk_size=rows)
        .collect()
        .select(pl.col("m").struct.unnest())
        .drop("coef")
    )
    assert whole.equals(plugin, null_equal=True)
    bank = rp.ModelBank([s])
    fed = pl.concat(list(bank.fit_predict_batches(many.lazy(), chunk_size=rows)))
    assert whole.equals(fed.select(pl.col("m").struct.unnest()).drop("coef"), null_equal=True)


def test_an_exposure_of_integers_is_read_as_a_number():
    """An exposure column of integers, as a count of days at risk is, reads
    as its values in `Float64`: the same fit as the column cast."""
    X, y, o = stream("poisson", "log", 300)
    days = np.random.default_rng(5).integers(1, 30, 300)
    df = frame(X, y, o).with_columns(d=pl.Series(days, dtype=pl.Int64))
    s = spec("poisson", "log", half_life=100.0, exposure="d")
    a = rp.ModelBank([s]).fit_predict(df)
    b = rp.ModelBank([s]).fit_predict(df.with_columns(pl.col("d").cast(pl.Float64)))
    assert a.select("m").equals(b.select("m"), null_equal=True)
    many = _pieces(df, 7)
    c = rp.ModelBank([s]).fit_predict(many)
    assert a.select("m").equals(c.select("m"), null_equal=True)
