"""``tobit``: censored regression through the bank (PLAN 812).

The core holds the arithmetic (``crates/rheon-core/src/tobit/tests.rs``:
each row's score and information against central differences of its
log-likelihood, the censored mean against quadrature, the start's
withholding reasons). Here:

- the fit against the Amemiya (1973) likelihood, written below from the
  paper and maximised by ``scipy.optimize``, with no decay and at decayed
  weights ``w * lam ** age``, in both one- and two-limit forms and with
  limit and offset columns;
- a seeded grid against the simulation's true parameters, in the oracle
  ledger;
- the stream contracts: out-of-sample predictions, chunk invariance, save
  and resume to the bit, a zero-weight row, a null target;
- the start withholding with a reason while the rows do not identify the
  fit, and refusals by name.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from scipy import optimize, stats

import ledger
from rheon import polars as rp

TIER = "essential"


def _censored(
    n: int,
    seed: int,
    *,
    beta: tuple[float, ...] = (-0.5, 1.0, -0.7),
    sigma: float = 1.0,
    left: float | None = 0.0,
    right: float | None = None,
    drift: float = 0.0,
) -> pl.DataFrame:
    """``n`` rows of ``y = max(L, min(U, x'beta + sigma eps))`` on standard
    normal features; ``drift`` moves the intercept linearly over the rows."""
    rng = np.random.default_rng(seed)
    k = len(beta) - 1
    x = rng.standard_normal((n, k))
    level = beta[0] + drift * np.linspace(0.0, 1.0, n)
    y = level + x @ np.array(beta[1:]) + sigma * rng.standard_normal(n)
    if left is not None:
        y = np.maximum(left, y)
    if right is not None:
        y = np.minimum(right, y)
    cols = {f"x{j}": x[:, j] for j in range(k)}
    return pl.DataFrame({**cols, "y": y, "t": np.arange(n, dtype=float)})


def _amemiya_nll(
    params: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    off: np.ndarray,
) -> float:
    """Minus the weighted Tobit log-likelihood (Amemiya 1973, eq. 2.2, with
    an upper limit as Rosett and Nelson 1975), in ``(beta, ln sigma)``:
    ``Phi((L - x'b)/s)`` for a row at its lower limit, ``Phi((x'b - U)/s)``
    at its upper, the normal density ``phi((y - x'b)/s)/s`` between."""
    beta, s = params[:-1], math.exp(params[-1])
    mu = x @ beta + off
    at_lo = y <= lo
    at_hi = (y >= hi) & ~at_lo
    exact = ~at_lo & ~at_hi
    ll = np.zeros_like(y)
    ll[at_lo] = stats.norm.logcdf((lo[at_lo] - mu[at_lo]) / s)
    ll[at_hi] = stats.norm.logcdf((mu[at_hi] - hi[at_hi]) / s)
    ll[exact] = stats.norm.logpdf((y[exact] - mu[exact]) / s) - math.log(s)
    return -float(np.sum(w * ll))


def _mle(df: pl.DataFrame, features: list[str], w: np.ndarray, **limits) -> np.ndarray:
    """The weighted Tobit maximum by scipy's BFGS from OLS, as ``(beta,
    sigma)``, and its standard errors from the inverse Hessian at the
    weights' own size (``(sum w)^2 / sum w^2`` rows)."""
    n = df.height
    x = np.column_stack([np.ones(n), *(df[f].to_numpy() for f in features)])
    y = df["y"].to_numpy()

    def col(key: str, fixed: float) -> np.ndarray:
        name = limits.get(f"{key}_column")
        if name is not None:
            return df[name].to_numpy()
        value = limits.get(key)
        return np.full(n, fixed if value is None else value)

    lo, hi = col("left", -np.inf), col("right", np.inf)
    off = df[limits["offset"]].to_numpy() if limits.get("offset") else np.zeros(n)
    b0, *_ = np.linalg.lstsq(x, y - off, rcond=None)
    s0 = float(np.std(y - off - x @ b0)) or 1.0
    start = np.concatenate([b0, [math.log(s0)]])
    res = optimize.minimize(
        _amemiya_nll, start, args=(x, y, w, lo, hi, off), method="BFGS", options={"gtol": 1e-9}
    )
    # BFGS's finite differences stop at the rounding of a sum of thousands
    # of terms; a gradient of 1e-7 a unit of weight leaves the maximum
    # within about 1e-7 of each parameter, a ten-thousandth of its error.
    assert res.success or np.linalg.norm(res.jac) < 1e-7 * w.sum(), res.message
    return np.concatenate([res.x[:-1], [math.exp(res.x[-1])]])


def _se(
    df: pl.DataFrame, features: list[str], fit: np.ndarray, w: np.ndarray, **limits
) -> np.ndarray:
    """Standard errors of ``(beta, sigma)`` at ``fit``: the inverse of a
    central-difference Hessian of the likelihood above, at the weights read
    as Kish's count of rows."""
    n = df.height
    x = np.column_stack([np.ones(n), *(df[f].to_numpy() for f in features)])
    y = df["y"].to_numpy()
    lo = np.full(n, -np.inf if limits.get("left") is None else limits["left"])
    hi = np.full(n, np.inf if limits.get("right") is None else limits["right"])
    off = np.zeros(n)
    kish = w.sum() ** 2 / (w**2).sum()
    scale = kish / w.sum()
    p = np.concatenate([fit[:-1], [math.log(fit[-1])]])
    d = len(p)
    h = 1e-4
    hess = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            e_i, e_j = np.eye(d)[i] * h, np.eye(d)[j] * h
            f = lambda q: _amemiya_nll(q, x, y, w * scale, lo, hi, off)  # noqa: E731
            hess[i, j] = (
                f(p + e_i + e_j) - f(p + e_i - e_j) - f(p - e_i + e_j) + f(p - e_i - e_j)
            ) / (4 * h * h)
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.diag(cov))
    se[-1] *= fit[-1]  # d sigma = sigma d ln sigma
    return se


def _ours(df: pl.DataFrame, spec: dict, name: str = "m") -> np.ndarray:
    out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest(name)
    return np.array(out["coef"][-1].to_list())


FEATURES = ["x0", "x1"]


@pytest.mark.parametrize(
    "limits",
    [
        {"left": 0.0},
        {"right": 0.5},
        {"left": -0.8, "right": 1.2},
    ],
    ids=["left", "right", "both"],
)
def test_no_decay_is_scipys_maximum_of_amemiyas_likelihood(limits):
    """Without a decay every learned row counts alike, as in a batch fit: the
    one-pass fit after 6,000 rows is the likelihood's maximum within 0.05 of
    a standard error in every coefficient and ``sigma`` (measured: left 0.004,
    right 0.009, both 0.011 standard errors)."""
    df = _censored(6_000, 1, **limits)
    w = np.ones(df.height)
    mle = _mle(df, FEATURES, w, **limits)
    se = _se(df, FEATURES, mle, w, **limits)
    spec = rp.spec.tobit("m", targets=["y"], features=FEATURES, half_life=float("inf"), **limits)
    gap = np.abs(_ours(df, spec) - mle) / se
    assert gap.max() < 0.05, (gap, mle)


@pytest.mark.parametrize("half_life", [500.0, 1_500.0, 5_000.0])
def test_decayed_weights_are_scipys_maximum_at_those_weights(half_life):
    """At a half-life, the fit after the last of 6,000 rows is the maximum of
    the likelihood at weights ``lam ** age``, within 0.05 of a standard error
    at those weights' own size (measured: at most 0.011, 0.015 and 0.019 at
    half-lives of 500, 1,500 and 5,000 rows)."""
    df = _censored(6_000, 2)
    age = df["t"].to_numpy()[-1] - df["t"].to_numpy()
    w = 0.5 ** (age / half_life)
    mle = _mle(df, FEATURES, w, left=0.0)
    se = _se(df, FEATURES, mle, w, left=0.0)
    spec = rp.spec.tobit(
        "m", targets=["y"], features=FEATURES, clock="t", gap_cap=1.0, half_life=half_life
    )
    gap = np.abs(_ours(df, spec) - mle) / se
    assert gap.max() < 0.05, (gap, mle)


def test_under_drift_the_decayed_fit_follows_with_the_one_pass_lag():
    """Where the intercept drifts by 1.5 noise deviations over 6,000 rows, a
    half-life of 1,500 rows keeps the fit near the decayed maximum and far
    from the equal-weight one. Each row's curvature is read at the fit before
    it, so a drifting fit carries a lag the batch maximum does not: measured
    0.88 of a standard error in the intercept here (0.14 at a half-life of
    500 rows, 1.43 at 5,000; ``glm``'s Poisson recursion on the analogous
    stream lags by 6.3 standard errors at 1,500). The bound holds that lag
    where it was measured."""
    df = _censored(6_000, 2, drift=1.5)
    age = df["t"].to_numpy()[-1] - df["t"].to_numpy()
    w = 0.5 ** (age / 1_500.0)
    mle = _mle(df, FEATURES, w, left=0.0)
    se = _se(df, FEATURES, mle, w, left=0.0)
    spec = rp.spec.tobit(
        "m", targets=["y"], features=FEATURES, clock="t", gap_cap=1.0, half_life=1_500.0
    )
    ours = _ours(df, spec)
    gap = np.abs(ours - mle) / se
    assert gap.max() < 1.0, (gap, mle)
    flat = _mle(df, FEATURES, np.ones(df.height), left=0.0)
    assert abs(flat[0] - mle[0]) / se[0] > 5.0, (flat, mle)
    assert abs(ours[0] - mle[0]) < abs(ours[0] - flat[0]) / 5.0, (ours, mle, flat)


def test_limit_and_offset_columns_are_the_likelihood_at_each_rows_own():
    """Each row's limits from columns and a known part of its mean from an
    offset: the fit is scipy's maximum of the same likelihood within 0.05 of
    a standard error (measured 0.006), and the offset's coefficient is held
    at 1."""
    rng = np.random.default_rng(3)
    n = 5_000
    x = rng.standard_normal(n)
    off = rng.uniform(-1.0, 1.0, n)
    lo = rng.uniform(-1.0, 0.0, n)
    hi = lo + rng.uniform(1.0, 2.5, n)
    latent = 0.2 + 0.8 * x + off + 0.9 * rng.standard_normal(n)
    y = np.clip(latent, lo, hi)
    df = pl.DataFrame({"x0": x, "o": off, "lo": lo, "hi": hi, "y": y})
    limits = {"left_column": "lo", "right_column": "hi", "offset": "o"}
    w = np.ones(n)
    mle = _mle(df, ["x0"], w, **limits)
    spec = rp.spec.tobit("m", targets=["y"], features=["x0"], half_life=float("inf"), **limits)
    ours = _ours(df, spec)
    # Standard errors from the binomial-free rule of thumb: the exact rows'
    # count, sigma / sqrt(n) per coefficient, is within a factor of two of
    # the Hessian's here and needs no per-row limits in _se.
    se = mle[-1] / math.sqrt(n)
    assert np.abs(ours - mle).max() / se < 0.05, (ours, mle)


def test_censored_mean_and_chance_are_the_models_own_at_its_fit():
    """``censored_mean`` and ``p_censored`` read off ``pred`` and ``sigma``
    before the row are scipy's ``E[max(L, min(U, mu + s Z))]`` by quadrature
    and ``Phi((L - mu)/s) + Phi((mu - U)/s)``, to 1e-12."""
    df = _censored(3_000, 4, left=-0.5, right=1.0)
    spec = rp.spec.tobit(
        "m",
        targets=["y"],
        features=FEATURES,
        left=-0.5,
        right=1.0,
        half_life=float("inf"),
        coef_every=0,
    )
    out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("m")
    coefs = out["coef"].to_list()
    for row in (1_000, 2_000, 2_999):
        sigma = coefs[row - 1][-1]
        mu = out["pred_y"][row]
        lo_z, hi_z = (-0.5 - mu) / sigma, (1.0 - mu) / sigma
        p = stats.norm.cdf(lo_z) + stats.norm.sf(hi_z)
        mean = (
            -0.5 * stats.norm.cdf(lo_z)
            + 1.0 * stats.norm.sf(hi_z)
            + mu * (stats.norm.cdf(hi_z) - stats.norm.cdf(lo_z))
            + sigma * (stats.norm.pdf(lo_z) - stats.norm.pdf(hi_z))
        )
        assert abs(out["p_censored_y"][row] - p) < 1e-12
        assert abs(out["censored_mean_y"][row] - mean) < 1e-12


# --- the grid against the simulation's truth -------------------------------

GRID_SEEDS = tuple(range(30))
GRID_ROWS = 4_000
GRID_BETA = (-0.3, 1.0, -0.6)


def _grid(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """This library's fit after the last row, and scipy's maximum, on one
    seed of a left-censored stream (about 40% at the limit)."""
    df = _censored(GRID_ROWS, 100 + seed, beta=GRID_BETA)
    spec = rp.spec.tobit("m", targets=["y"], features=FEATURES, half_life=float("inf"))
    return _ours(df, spec), df


ledger.guard("truth", lambda: [_grid(s)[0] for s in GRID_SEEDS], oracles=["scipy"])


@pytest.mark.oracle_grid(reason="30-seed grid: the fit against scipy's maximum and the truth")
def test_truth_30_seed_grid():
    """Per seed, the largest gap of any coefficient or ``sigma`` from scipy's
    maximum of the same rows' likelihood, in standard errors (what the
    one-pass recursion costs; measured: the worst seed 0.16, in ``sigma``,
    the median 0.016), and from the simulation's true parameters (the
    estimate's own error, the largest of four about-normal draws: measured
    from 0.55 to 2.40, a median of 1.4)."""
    truth = np.array([*GRID_BETA, 1.0])
    to_mle, to_truth = [], []
    for seed in GRID_SEEDS:
        ours, df = _grid(seed)
        w = np.ones(df.height)
        mle = _mle(df, FEATURES, w, left=0.0)
        se = _se(df, FEATURES, mle, w, left=0.0)
        to_mle.append(float(np.max(np.abs(ours - mle) / se)))
        to_truth.append(float(np.max(np.abs(ours - truth) / se)))
    ledger.record("truth", "gap_to_scipy_in_se", to_mle, ideal=0.0)
    ledger.record("truth", "gap_to_truth_in_se", to_truth, ideal=0.0)
    assert max(to_mle) < 0.25, to_mle
    assert max(to_truth) < 4.0, to_truth


# --- the stream contracts --------------------------------------------------


def _spec(**kw) -> dict:
    # `coef` on every row: by default it comes at each chunk's end.
    kw = {"half_life": 300.0, "clock": "t", "gap_cap": 1.0, "coef_every": 0, **kw}
    return rp.spec.tobit("m", targets=["y"], features=FEATURES, **kw)


def test_chunk_invariance_and_save_resume_are_to_the_bit(tmp_path):
    df = _censored(2_000, 5, left=-0.2, right=1.5)
    spec = _spec(left=-0.2, right=1.5)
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


def test_prediction_is_out_of_sample():
    """Changing a row's target moves no output of that row (hard rule 2)."""
    df = _censored(1_500, 6)
    spec = _spec()
    base = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    poked = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 1_200).then(50.0).otherwise(pl.col("y")).alias("y")
    )
    moved = rp.ModelBank([spec]).fit_predict(poked).unnest("m")
    cols = ["pred_y", "censored_mean_y", "p_censored_y", "weight_sum", "withheld_reason"]
    assert base.slice(1_200, 1).select(cols).equals(moved.slice(1_200, 1).select(cols))
    assert not base.slice(1_201, 1).select("pred_y").equals(moved.slice(1_201, 1).select("pred_y"))


@pytest.mark.parametrize("kind", ["zero_weight", "null_target"])
def test_zero_weight_and_null_target_rows_teach_nothing(kind):
    """A row of weight 0 and a row with a null target are predicted and
    learn nothing: the stream without them reads the same on every other
    row (hard rule 9). A zero-weight row moves no clock and adds no weight;
    a null-target row moves the clock, so the decay across it comes in two
    factors where the stream without it takes one (equal to the last bits),
    and the bank's shared ``weight_sum`` counts it: only the fit's outputs
    are compared for it, to 1e-12."""
    df = _censored(1_500, 7).with_columns(w=pl.lit(1.0))
    drop = [400, 401, 1_100]
    i = pl.int_range(pl.len())
    if kind == "zero_weight":
        marked = df.with_columns(w=pl.when(i.is_in(drop)).then(0.0).otherwise(pl.col("w")))
        cols = ["pred_y", "censored_mean_y", "p_censored_y", "weight_sum"]
    else:
        marked = df.with_columns(y=pl.when(i.is_in(drop)).then(None).otherwise(pl.col("y")))
        cols = ["pred_y", "censored_mean_y", "p_censored_y"]
    spec = _spec(weight="w", gap_cap=1e9)
    full = rp.ModelBank([spec]).fit_predict(marked).unnest("m")
    keep = i.is_in(drop).not_()
    short = rp.ModelBank([spec]).fit_predict(df.filter(keep)).unnest("m")
    if kind == "zero_weight":
        assert full.filter(keep).select(cols).equals(short.select(cols))
    else:
        a, b = full.filter(keep).select(cols), short.select(cols)
        assert a.select(pl.all().is_null()).equals(b.select(pl.all().is_null()))
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-12, atol=1e-14)
    assert full["pred_y"][400] is not None


def test_the_start_withholds_with_a_reason_until_the_rows_identify_the_fit():
    """Before the start's fit every row is withheld with a reason; a stream
    that is all at its limit never identifies one, and says so."""
    df = _censored(600, 8)
    out = rp.ModelBank([_spec()]).fit_predict(df).unnest("m")
    reasons = set(out["withheld_reason"].drop_nulls().to_list())
    assert reasons <= {"below_warm_rows", "not_identified", "not_converged"}, reasons
    assert out["withheld_reason"][0] is not None
    assert out["withheld_reason"][-1] is None
    flat = df.with_columns(y=pl.lit(0.0))
    stuck = rp.ModelBank([_spec()]).fit_predict(flat).unnest("m")
    assert stuck["pred_y"].null_count() == stuck.height
    assert stuck["withheld_reason"][-1] == "not_identified"


def test_default_left_limit_is_zero_and_absent_beside_another():
    assert rp.spec.tobit("m", targets=["y"], features=["x"], half_life=10.0)["model"]["left"] == 0.0
    spec = rp.spec.tobit("m", targets=["y"], features=["x"], right=3.0, half_life=10.0)
    assert "left" not in spec["model"]


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        ({"left": 1.0, "right": 1.0}, "left must be below right"),
        ({"left": 0.0, "left_column": "lo"}, "left_column"),
        ({"right": 1.0, "right_column": "hi"}, "right_column"),
        ({"left": float("inf")}, "left"),
    ],
)
def test_refusals_name_the_setting(kw, words):
    df = _censored(50, 9).with_columns(lo=pl.lit(-1.0), hi=pl.lit(2.0))
    with pytest.raises(ValueError, match=words):
        rp.ModelBank([rp.spec.tobit("m", targets=["y"], features=FEATURES, **kw)]).fit_predict(df)
