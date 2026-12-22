"""``tobit``'s brackets: a target known only to lie between two columns'
values (interval regression, Stata's ``intreg``, R's ``Surv(type =
"interval2")``), through the bank (PLAN 853).

The core holds the arithmetic (``crates/rheon-core/src/tobit/bracket_tests.rs``:
a bracket's score and information against central differences of its
log-likelihood, each kind a bracket is read as once held to the limits, a
bracket of equal ends read as the plain target to the bit). Here:

- the fit against scipy's own interval-censored maximum
  (``stats.norm.fit`` of ``stats.CensoredData``), with no features;
- with features, against the interval likelihood written below from its
  definition and maximized by ``scipy.optimize``, with no limit and beside
  a fixed one, and against the simulation's true parameters;
- a bracket of equal ends is the plain target on every field, to the bit;
- the fields on a bracket's row: ``resid`` where its ends meet, ``zscore``
  only on an exact row, ``p_censored`` 0 and ``pred`` the latent mean with
  no limit;
- chunk invariance and save and resume to the bit;
- the spellings refused by name, the default limit, and ``check()``'s
  findings and roles.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from scipy import optimize, stats

from rheon import polars as rp

TIER = "essential"

BETA = (0.8, 1.0, -0.6)
SIGMA = 1.5


def _brackets(n: int, seed: int, *, width: float = 1.0, exact: float = 0.3) -> pl.DataFrame:
    """``n`` rows of a latent ``y* = x'beta + sigma eps`` on two standard
    normal features, recorded as a bracket: ``exact`` of the rows, at
    random, as the value itself (equal ends), the rest as the band of
    ``width`` holding it, the bands below -2 merged into one open below (a
    null lower end) and those from 4 up into one open above (an infinite
    upper end). The bands are fixed and a row is recorded exactly at random,
    so the coarsening says nothing of the value but its band, which is what
    the likelihood assumes; opening a row's band at random would not be."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2))
    y = BETA[0] + x @ np.array(BETA[1:]) + SIGMA * rng.standard_normal(n)
    lo = np.floor(y / width) * width
    hi = lo + width
    below, above = y < -2.0, y >= 4.0
    hi[below] = -2.0
    lo[above] = 4.0
    hi[above] = np.inf
    point = rng.random(n) < exact
    lo[point] = y[point]
    hi[point] = y[point]
    lo_col = pl.Series("lo", lo).set(pl.Series(below & ~point), None)
    return pl.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "lo": lo_col, "hi": hi, "y": y, "one": np.ones(n)}
    )


def _ends(df: pl.DataFrame, left: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Each row's set for the latent value, from the definition: the ends,
    an open end infinite, held to ``[left, inf)`` where a lower limit is
    given, an end at the limit open."""
    lo = df["lo"].fill_null(-np.inf).to_numpy().copy()
    hi = df["hi"].to_numpy().copy()
    if left is not None:
        point = lo == hi
        lo = np.maximum(lo, left)
        hi = np.maximum(hi, left)
        at = (lo == hi) & (lo == left)
        # A value recorded at or below the limit is censored there: below it.
        lo[(lo <= left)] = -np.inf
        hi[at & ~point] = left
    return lo, hi


def _nll(params: np.ndarray, x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Minus the interval-censored normal log-likelihood in ``(beta, ln
    sigma)``: the density ``phi((y - x'b)/s)/s`` where the ends meet,
    ``Phi((hi - x'b)/s) - Phi((lo - x'b)/s)`` elsewhere, an open end's
    ``Phi`` 0 or 1."""
    beta, s = params[:-1], math.exp(params[-1])
    mu = x @ beta
    point = lo == hi
    ll = np.empty(len(lo))
    ll[point] = stats.norm.logpdf((lo[point] - mu[point]) / s) - math.log(s)
    a = (lo[~point] - mu[~point]) / s
    b = (hi[~point] - mu[~point]) / s
    ll[~point] = np.log(stats.norm.cdf(b) - stats.norm.cdf(a))
    return -float(ll.sum())


def _mle(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The maximum of :func:`_nll` by scipy's BFGS, as ``(beta, sigma)``,
    and its standard errors from a central-difference Hessian."""
    mid = np.where(
        np.isfinite(lo) & np.isfinite(hi), (lo + hi) / 2, np.where(np.isfinite(lo), lo, hi)
    )
    b0, *_ = np.linalg.lstsq(x, mid, rcond=None)
    start = np.concatenate([b0, [math.log(float(np.std(mid - x @ b0)))]])
    # A trial step far out takes a band's mass to 0 and its log to -inf,
    # which BFGS steps back from.
    with np.errstate(divide="ignore", invalid="ignore"):
        res = optimize.minimize(
            _nll, start, args=(x, lo, hi), method="BFGS", options={"gtol": 1e-8}
        )
    assert res.success or np.linalg.norm(res.jac) < 1e-6 * len(lo), res.message
    p = res.x
    d, h = len(p), 1e-4
    hess = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            ei, ej = np.eye(d)[i] * h, np.eye(d)[j] * h
            hess[i, j] = (
                _nll(p + ei + ej, x, lo, hi)
                - _nll(p + ei - ej, x, lo, hi)
                - _nll(p - ei + ej, x, lo, hi)
                + _nll(p - ei - ej, x, lo, hi)
            ) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(hess)))
    fit = np.concatenate([p[:-1], [math.exp(p[-1])]])
    se[-1] *= fit[-1]
    return fit, se


def _bracket(**kw) -> dict:
    return rp.target(lower_bound="lo", upper_bound="hi", name="y", **kw)


def _spec(name: str = "m", **kw) -> dict:
    kw.setdefault("half_life", float("inf"))
    kw.setdefault("max_error_inflation", float("inf"))
    kw.setdefault("features", ["x0", "x1"])
    return rp.spec.tobit(name, targets=[_bracket()], **kw)


def _ours(df: pl.DataFrame, spec: dict) -> np.ndarray:
    out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest(spec["name"])
    return np.array(out["coef"][-1].to_list())


def test_no_features_is_scipys_interval_censored_maximum():
    """With one constant feature and no intercept, the fit after 5,000 rows
    of every kind is scipy's own maximum for interval-censored normal data
    (``stats.norm.fit`` of ``stats.CensoredData``) within 0.05 of a standard
    error in the mean and ``sigma`` (measured: 0.001 and 0.008)."""
    df = _brackets(5_000, 1)
    lo, hi = _ends(df, None)
    point = lo == hi
    below = np.isneginf(lo)
    above = np.isposinf(hi)
    band = ~point & ~below & ~above
    data = stats.CensoredData(
        uncensored=lo[point],
        left=hi[below],
        right=lo[above],
        interval=np.column_stack([lo[band], hi[band]]),
    )
    mean, sigma = stats.norm.fit(data)
    _, se = _mle(np.ones((df.height, 1)), lo, hi)
    spec = _spec(features=["one"], fit_intercept=False)
    gap = np.abs(_ours(df, spec) - [mean, sigma]) / se
    assert gap.max() < 0.05, (gap, mean, sigma)


@pytest.mark.parametrize("left", [None, 0.0], ids=["no_limit", "left_0"])
def test_with_features_is_the_maximum_of_the_interval_likelihood(left):
    """With features, the fit after 6,000 rows is the interval likelihood's
    maximum (written above from its definition, maximized by scipy's BFGS)
    within 0.05 of a standard error in every coefficient and ``sigma``, with
    no limit and beside a lower limit of 0 that clamps the brackets
    (measured: at most 0.009 and 0.013 over seeds 2 to 4)."""
    df = _brackets(6_000, 2)
    lo, hi = _ends(df, left)
    x = np.column_stack([np.ones(df.height), df["x0"].to_numpy(), df["x1"].to_numpy()])
    mle, se = _mle(x, lo, hi)
    limits = {} if left is None else {"left": left}
    gap = np.abs(_ours(df, _spec(**limits)) - mle) / se
    assert gap.max() < 0.05, (gap, mle)


def test_brackets_alone_find_the_true_parameters():
    """On 20,000 rows each known only to its band of width 2 (no value
    seen), the fit is within 3 standard errors of the simulation's
    parameters (measured: at most 1.5)."""
    df = _brackets(20_000, 3, width=2.0, exact=0.0)
    lo, hi = _ends(df, None)
    x = np.column_stack([np.ones(df.height), df["x0"].to_numpy(), df["x1"].to_numpy()])
    _, se = _mle(x, lo, hi)
    gap = np.abs(_ours(df, _spec()) - [*BETA, SIGMA]) / se
    assert gap.max() < 3.0, gap


@pytest.mark.parametrize("clamped", [True, False])
def test_a_bracket_of_equal_ends_is_the_plain_target_to_the_bit(clamped):
    """``[y, y]`` is the plain target ``y`` on every field, to the bit, as
    recorded at the limits or running past them, beside a plain target in
    the same spec."""
    df = _brackets(2_500, 4)
    y = pl.col("y").clip(0.0, 3.0) if clamped else pl.col("y")
    df = df.with_columns(a=y, b=y, y2=y)
    both = {"left": 0.0, "right": 3.0, "half_life": 300.0, "emit_zscore": True}
    plain = rp.spec.tobit("p", targets=["y2", "x0"], features=["x1"], **both)
    br = rp.spec.tobit(
        "q",
        targets=[rp.target(lower_bound="a", upper_bound="b", name="y2"), "x0"],
        features=["x1"],
        **both,
    )
    out = rp.ModelBank([plain, br]).fit_predict(df)
    p, q = out.unnest("p"), out.unnest("q")
    fields = [c for c in p.columns if c.endswith(("_y2", "_x0")) or c in ("coef", "weight_sum")]
    assert len(fields) > 8
    for c in fields:
        assert p[c].equals(q[c]), c


def test_a_brackets_fields_follow_its_kind():
    """``resid`` only where the bracket's ends meet, ``zscore`` only on such
    a row, and with no limit ``p_censored`` 0 and ``pred`` the latent
    mean."""
    df = _brackets(3_000, 5)
    out = rp.ModelBank([_spec(emit_zscore=True)]).fit_predict(df).unnest("m").slice(200)
    point = (out["lo"] == out["hi"]).fill_null(False)
    assert out.filter(point)["resid_y"].null_count() == 0
    assert out.filter(~point)["resid_y"].null_count() == out.filter(~point).height
    resid = out.filter(point).select(pl.col("y") - pl.col("pred_y"))
    assert np.allclose(out.filter(point)["resid_y"].to_numpy(), resid.to_series().to_numpy())
    assert out.filter(~point)["zscore_y"].null_count() == out.filter(~point).height
    assert out.filter(point)["zscore_y"].null_count() == 0
    assert (out["p_censored_y"] == 0.0).all()
    assert out["pred_y"].equals(out["latent_mean_y"], check_names=False)


def test_chunk_invariance_and_save_resume_are_to_the_bit(tmp_path):
    df = _brackets(2_000, 6)
    # `coef` on every row: by default it comes at each chunk's end.
    spec = _spec(half_life=200.0, left=-1.0, coef_every=0)
    whole = rp.ModelBank([spec]).fit_predict(df)
    bank = rp.ModelBank([spec])
    parts = pl.concat([bank.fit_predict(c) for c in df.iter_slices(37)])
    assert parts.equals(whole)
    first = rp.ModelBank([spec])
    first.fit_predict(df.head(900))
    path = tmp_path / "tobit.bank"
    first.save(path)
    resumed = rp.ModelBank.load(path).fit_predict(df.slice(900))
    assert resumed.equals(whole.slice(900))


def test_a_bracket_is_spelled_as_a_table_with_a_name():
    """The bracket's table is ``{name, lower_bound, upper_bound}``, ``name``
    required; a pair, one end, a column beside the ends, and a bracket on
    a model that fits a value are refused, each saying what to write."""
    assert _bracket() == {"name": "y", "lower_bound": "lo", "upper_bound": "hi"}
    refused = [
        (lambda: rp.target(lower_bound="lo", upper_bound="hi"), TypeError, "needs a name"),
        (lambda: rp.target(lower_bound="lo", name="y"), TypeError, "both lower_bound"),
        (
            lambda: rp.target("y", lower_bound="lo", upper_bound="hi"),
            TypeError,
            "column was given beside",
        ),
        (lambda: rp.target(), TypeError, "lower_bound and upper_bound"),
        (
            lambda: rp.spec.tobit("m", targets=[("lo", "hi")], features=["x0"], half_life=9.0),
            TypeError,
            "rheon.target",
        ),
        (
            lambda: rp.spec.ewridge("m", targets=[_bracket()], features=["x0"], half_life=9.0),
            ValueError,
            "only tobit reads",
        ),
        (
            lambda: rp.spec.tobit("m", targets=[_bracket()], features=["lo"], half_life=9.0),
            ValueError,
            "both a target and a feature",
        ),
    ]
    for call, error, words in refused:
        with pytest.raises(error, match=words):
            call()


def test_no_limit_is_implied_beside_a_bracket():
    """The default lower limit of 0 is for plain targets alone: a spec of
    brackets has no limit, and a plain target beside a bracket with no
    limit given is refused, as a plain target alone with no limit would be
    if 0 were not assumed."""
    assert "left" not in _spec()["model"]
    assert rp.spec.tobit("m", targets=["y"], features=["x0"], half_life=9.0)["model"]["left"] == 0
    with pytest.raises(ValueError, match="needs a limit"):
        rp.spec.tobit("m", targets=["y2", _bracket()], features=["x0"], half_life=9.0)


def test_check_reads_the_bracket_columns_and_counts_each_kind():
    """``describe()`` lists the ends under roles of their own; ``check()``
    warns of crossed brackets and of no exact row under the default gate,
    and gives each kind's share, with no ``missing`` or ``constant``
    finding on an end that is open on most rows."""
    df = _brackets(1_500, 7, exact=0.0)
    df = df.with_columns(
        lo=pl.when(pl.int_range(pl.len()) % 50 == 0).then(pl.col("hi") + 1).otherwise("lo")
    )
    spec = rp.spec.tobit("m", targets=[_bracket()], features=["x0", "x1"], half_life=500.0)
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    roles = dict(bank.describe().select("column", "role").iter_rows())
    assert roles["lo"] == "lower_bound" and roles["hi"] == "upper_bound" and roles["y"] == "target"
    found = bank.check()
    crossed = found.filter(code="crossed_bracket").row(0, named=True)
    assert crossed["severity"] == "warning" and crossed["column"] == "y"
    assert crossed["value"] == pytest.approx(30 / 1_500)
    kinds = found.filter(code="row_kinds").row(0, named=True)
    assert kinds["severity"] == "info" and kinds["value"] == 0.0
    # A bracket open below is not "at the lower limit": there is none.
    assert "between its two ends" in kinds["message"]
    assert "at or below its upper end or the lower limit" in kinds["message"]
    assert "at the lower limit" not in kinds["message"]
    assert found.filter(code="no_exact_rows").height == 1
    assert found.filter(pl.col("code").is_in(["missing", "constant"])).is_empty()
    served = rp.ModelBank([{**spec, "max_error_inflation": float("inf")}])
    served.fit_predict(df)
    assert served.check().filter(code="no_exact_rows").is_empty()


def test_eval_scores_a_bracket_where_its_ends_meet():
    """``rp.eval.metrics`` reads a bracket's value as the bank does: where
    its ends meet, once held to the limits, and nowhere else, so its count
    is the rows with a ``resid``."""
    df = _brackets(1_500, 8)
    spec = _spec(left=0.0, half_life=300.0)
    out = rp.ModelBank([spec]).fit_predict(df)
    got = rp.eval.metrics(out, spec)
    resid = out.unnest("m")["resid_y"]
    assert got["n"][0] == resid.drop_nulls().len() > 0
    mse = (resid.drop_nulls() ** 2).mean()
    assert got["mse"][0] == pytest.approx(mse, rel=1e-12)


_PROBES = [
    (5.0, 3.0),
    (-1.0, -4.0),
    (3.0, 3.0),
    (-1.0, -1.0),
    (1.0, 1.0),
    (1e101, 1e101),
    (-1e101, -1e101),
    (np.inf, np.inf),
    (None, None),
    (-3.0, None),
    (None, 2.0),
    (None, -1.0),
    (3.0, None),
    (0.0, 2.0),
    (-1.0, 3.0),
    (1.0, 1.5),
    (2.5, 3.0),
    (-2.0, -1.0),
    (np.nan, 1.0),
    (0.5, 1e101),
    (-1e101, 0.5),
    (2.0, 4.0),
    (-4.0, 0.0),
    (1.0, 2.0),
]


@pytest.mark.parametrize("limits", ["fixed", "columns", "left alone"])
def test_eval_reads_every_kind_of_bracket_as_the_bank_does(limits):
    """``rp.eval``'s value of a bracket is null exactly where the bank
    writes no ``resid``, and elsewhere is the value the bank's ``resid``
    was taken from, to the bit: crossed brackets (also past a limit),
    equal ends inside and past the limits and past 1e100 in magnitude,
    open ends, ends on and past each limit, under ``left = 0`` and ``right
    = 2`` given fixed or as columns, and under ``left = 0`` alone."""
    base = _brackets(600, 12).with_columns(lo=pl.col("lo"), hi=pl.col("hi").cast(pl.Float64))
    probe = pl.DataFrame(
        {
            "x0": np.zeros(len(_PROBES)),
            "x1": np.zeros(len(_PROBES)),
            "lo": pl.Series([p[0] for p in _PROBES], dtype=pl.Float64),
            "hi": pl.Series([p[1] for p in _PROBES], dtype=pl.Float64),
            "y": np.zeros(len(_PROBES)),
            "one": np.ones(len(_PROBES)),
        }
    )
    df = pl.concat([base, probe, base.head(5)]).with_columns(L=pl.lit(0.0), U=pl.lit(2.0))
    kw = {
        "fixed": {"left": 0.0, "right": 2.0},
        "columns": {"left_column": "L", "right_column": "U"},
        "left alone": {"left": 0.0},
    }[limits]
    spec = _spec(**kw)
    out = rp.ModelBank([spec], threads=1).fit_predict(df)
    got = out.select(
        v=rp.eval._bracket_value(pl.col("lo"), pl.col("hi"), spec["model"]),
        pred=pl.col("m").struct.field("pred_y"),
        resid=pl.col("m").struct.field("resid_y"),
    )
    rows = got.slice(600, len(_PROBES))
    assert rows["pred"].null_count() == 0
    assert rows["v"].is_null().to_list() == rows["resid"].is_null().to_list(), _PROBES
    scored = got.filter(pl.col("resid").is_not_null())
    assert (scored["v"] - scored["pred"]).to_list() == scored["resid"].to_list()


def _fit_and_failures(df: pl.DataFrame) -> tuple[np.ndarray, int]:
    """The last ``coef`` of :func:`_spec` on ``df`` and its solve failures."""
    spec = _spec(coef_every=1)
    bank = rp.ModelBank([spec], threads=1)
    out = bank.fit_predict(df).unnest(spec["name"])
    coef = out["coef"].drop_nulls()
    fit = np.array(coef[-1].to_list()) if len(coef) else np.full(4, np.nan)
    return fit, sum(n for _, n in bank._native.solve_failures()[0])


@pytest.mark.parametrize("half_width", [1e-6, 1e-9, 1e-13])
@pytest.mark.parametrize("share", ["every row", "30%", "1 in 100"])
def test_a_narrow_bracket_is_the_exact_row_at_its_midpoint(half_width, share):
    """A bracket narrow beside the noise, ``[y - h, y + h]``, is the exact
    row ``y``: its mass is ``phi(m) d (1 + O(d^2))``, ``d`` its width and
    ``m`` its midpoint in standard deviations, so its likelihood, score and
    information tend to the exact row's. Read by its two ends, its
    information is a difference of terms of order ``1/d^2`` that cancels:
    at ``h = 1e-9 sigma``, one such row in a hundred left ``sigma`` at 0.59
    against 1, served, and a stream of them alone never started. Read at
    its midpoint, the fit is the exact stream's, within 1e-3 of a standard
    error, with no more solve failures."""
    df = _brackets(4_000, 31, exact=1.0)
    y = df["y"].to_numpy()
    exact_fit, exact_failures = _fit_and_failures(df.with_columns(lo=pl.lit(y), hi=pl.lit(y)))
    rows = np.arange(len(y))
    narrow = {
        "every row": np.ones(len(y), bool),
        "30%": np.random.default_rng(32).random(len(y)) < 0.3,
        "1 in 100": rows % 100 == 50,
    }[share]
    h = np.where(narrow, half_width * SIGMA, 0.0)
    fit, failures = _fit_and_failures(df.with_columns(lo=pl.lit(y - h), hi=pl.lit(y + h)))
    x = np.column_stack([np.ones(len(y)), df["x0"].to_numpy(), df["x1"].to_numpy()])
    _, se = _mle(x, y, y)
    assert np.abs((fit - exact_fit) / se).max() < 1e-3, (fit, exact_fit)
    assert failures == exact_failures


def test_no_op_brackets_do_not_increment_rows_learned_or_last_learned():
    """Crossed brackets, brackets covering ``[L, U]``, both-null brackets, and
    crossed column limits teach ``tobit`` nothing: they must not increment
    ``summary()['rows_learned']`` or advance ``learned_clock`` (direct or
    under ``embargo`` + ``drain()``), while leaving ``describe()`` and
    ``weight_sum`` untouched."""
    df = pl.DataFrame(
        {
            "t": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "x0": [0.1 * i for i in range(10)],
            "lo": [2.0, 5.0, -1.0, None, -2.0, None, 3.0, None, 6.0, 8.0],
            "hi": [4.0, 3.0, 11.0, 12.0, None, None, 3.0, 4.0, None, 2.0],
        }
    )
    spec = rp.spec.tobit(
        "m",
        targets=[_bracket()],
        features=["x0"],
        left=0.0,
        right=10.0,
        clock="t",
        gap_cap=100.0,
        half_life=float("inf"),
        emit_clocks=True,
    )
    bank = rp.ModelBank([spec], threads=1)
    out = bank.fit_predict(df).unnest("m")
    summary = bank.summary().row(0, named=True)
    assert summary["rows_fed"] == 10
    assert summary["rows_processed"] == 10
    assert summary["rows_learned"] == 4
    assert summary["weight_sum"] == pytest.approx(10.0)
    assert out["learned_clock"].to_list() == [None, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 7.0, 8.0, 9.0]

    desc = {r["column"]: (r["role"], r["count"]) for r in bank.describe().iter_rows(named=True)}
    assert desc["lo"] == ("lower_bound", 7)
    assert desc["hi"] == ("upper_bound", 7)
    assert desc["y"] == ("target", 1)

    # Under embargo + drain_to(), delayed no-op rows also never advance learned_clock.
    emb = rp.ModelBank([{**spec, "embargo": 2.0}], threads=1)
    out_emb = emb.fit_predict(df).unnest("m")
    assert out_emb["learned_clock"].to_list() == [
        None,
        None,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        7.0,
        8.0,
    ]
    assert emb.drain_to(100.0) == 2
    probe = pl.DataFrame({"t": [11.0], "x0": [0.0], "lo": [2.0], "hi": [4.0]})
    assert emb.predict(probe).unnest("m")["learned_clock"][0] == 9.0


def test_mixed_bracket_and_formula_target_rows_learned():
    """A ``tobit`` spec combining a bracket target with a look-ahead formula
    target counts ``summary()['rows_learned']`` accurately on both release and
    ``drain_to``: rows with a crossed, ``[L, U]``-covering, or null bracket
    still count once their formula target resolves; rows with an already
    learnable bracket are never double-counted; and rows with crossed column
    limits (``left_column >= right_column``) are never counted even when the
    formula target resolves."""
    # Case 1: Fixed limits [0, 10], mixed bracket + look-ahead ewm_mean formula.
    # Rows 0..1: crossed [5, 3]; rows 2..3: covering [-1, 11]; row 4: [None, None];
    # rows 5..9: valid [2, 4] (already learnable at arrival).
    # With window_size=2.0 and embargo=4.0 on t=1..10:
    # - rows 0..6 (t=1..7) have reverse window [t, t+2] closed by t=10;
    # - rows 0..5 (t=1..6) mature during fit_predict (t + 4 <= 10);
    # - row 6 (t=7, valid bracket [2, 4]) is resolved but held by embargo=4.0,
    #   so drain_to(100.0) releases it and must NOT double-count it.
    df = pl.DataFrame(
        {
            "t": [float(i) for i in range(1, 11)],
            "x0": [0.1 * i for i in range(10)],
            "mid": [1.0 + 0.2 * i for i in range(10)],
            "lo": [5.0, 5.0, -1.0, -1.0, None, 2.0, 2.0, 2.0, 2.0, 2.0],
            "hi": [3.0, 3.0, 11.0, 11.0, None, 4.0, 4.0, 4.0, 4.0, 4.0],
        }
    )
    spec = rp.spec.tobit(
        "m",
        targets=[
            rp.target(lower_bound="lo", upper_bound="hi", name="b"),
            rp.ops.ewm_mean("mid", half_life=1.0, window_size=2.0, reverse=True).alias("f"),
        ],
        features=["x0"],
        left=0.0,
        right=10.0,
        clock="t",
        gap_cap=100.0,
        half_life=float("inf"),
        embargo=4.0,
    )
    bank = rp.ModelBank([spec], threads=1)
    bank.fit_predict(df)
    # Rows 5..9 counted at arrival (5); rows 0..4 had no-op brackets at arrival
    # and resolved formula target `f` on release -> total 10, no double-count on row 5!
    sum_after_fit = bank.summary().row(0, named=True)
    desc = {r["column"]: r["count"] for r in bank.describe().iter_rows(named=True)}
    assert desc["f"] == 6  # rows 0..5 released during fit_predict
    assert sum_after_fit["rows_fed"] == 10
    assert sum_after_fit["rows_learned"] == 10
    # Draining releases row 6 (already resolved and learnable at arrival): must not
    # double-count it in `rows_learned`, while `describe()['f']` advances to 7.
    assert bank.drain_to(100.0) == 1
    desc_after = {r["column"]: r["count"] for r in bank.describe().iter_rows(named=True)}
    assert desc_after["f"] == 7
    assert bank.summary().row(0, named=True)["rows_learned"] == 10

    # Case 2: All-crossed brackets + valid formula target (both fit_predict release
    # AND drain_to release on t=1..8 with embargo=4.0).
    df8 = df.head(8)
    df_all_crossed = df8.with_columns(lo=pl.lit(5.0), hi=pl.lit(3.0))
    bank2 = rp.ModelBank([spec], threads=1)
    bank2.fit_predict(df_all_crossed)
    # Under embargo=4.0 on t=1..8, rows 0..3 (t=1..4) mature during fit_predict (4 rows).
    assert bank2.summary().row(0, named=True)["rows_learned"] == 4
    # Row 4 (t=5) resolved its formula target at t=8 while still held by embargo=4.0,
    # so drain_to(100.0) releases 1 row and increments rows_learned from 4 to 5!
    assert bank2.drain_to(100.0) == 1
    desc2 = {r["column"]: r["count"] for r in bank2.describe().iter_rows(named=True)}
    assert bank2.summary().row(0, named=True)["rows_learned"] == desc2["f"] == 5

    # Chunk invariance for mixed bracket + formula target.
    bank_chunk = rp.ModelBank([spec], threads=1)
    for i in range(0, df_all_crossed.height, 2):
        bank_chunk.fit_predict(df_all_crossed.slice(i, 2))
    assert bank_chunk.summary().row(0, named=True)["rows_learned"] == 4
    assert bank_chunk.drain_to(100.0) == 1
    assert bank_chunk.summary().row(0, named=True)["rows_learned"] == 5

    # Case 3: Crossed column limits (`L >= U`) with `[None, None]` or valid bracket
    # and a resolved formula target must NEVER count in `rows_learned` (neither on
    # fit_predict release nor during drain_to).
    df_col = pl.DataFrame(
        {
            "t": [float(i) for i in range(1, 9)],
            "x0": [0.1 * i for i in range(8)],
            "mid": [1.0 + 0.2 * i for i in range(8)],
            "L": [0.0, 5.0, 6.0, 0.0, 5.0, 5.0, 0.0, 0.0],
            "U": [10.0, 5.0, 4.0, 10.0, 5.0, 3.0, 10.0, 10.0],
            "lo": [None, None, 2.0, 5.0, None, 2.0, None, None],
            "hi": [None, None, 4.0, 3.0, None, 4.0, None, None],
        }
    )
    spec_col = rp.spec.tobit(
        "m",
        targets=[
            rp.target(lower_bound="lo", upper_bound="hi", name="b"),
            rp.ops.ewm_mean("mid", half_life=1.0, window_size=2.0, reverse=True).alias("f"),
        ],
        features=["x0"],
        left_column="L",
        right_column="U",
        clock="t",
        gap_cap=100.0,
        half_life=float("inf"),
        embargo=4.0,
    )
    bank_col = rp.ModelBank([spec_col], threads=1)
    bank_col.fit_predict(df_col)
    # Rows 0..3 mature during fit_predict: rows 1 (L=U=5) & 2 (L=6>U=4) have crossed
    # limits so only rows 0 & 3 are learnable -> 2.
    assert bank_col.summary().row(0, named=True)["rows_learned"] == 2
    # Draining releases row 4 (resolved `f`, crossed limits L=U=5): desc['f'] advances
    # to 5, while rows_learned stays 2!
    assert bank_col.drain_to(100.0) == 1
    desc_col = {r["column"]: r["count"] for r in bank_col.describe().iter_rows(named=True)}
    assert desc_col["f"] == 5
    assert bank_col.summary().row(0, named=True)["rows_learned"] == 2
