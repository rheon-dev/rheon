"""``tobit``: censored regression through the bank (PLAN 812).

The core holds the arithmetic (``crates/rheon-core/src/tobit/tests.rs``:
each row's score and information against central differences of its
log-likelihood, the censored mean against quadrature, the start's
withholding reasons). Here:

- the fit against the Amemiya (1973) likelihood, written below from the
  paper and maximized by ``scipy.optimize``, with no decay and at decayed
  weights ``w * lam ** age`` (half-lives 30 to 5,000 rows, across a gap,
  after a stretch all at the limit), with one row far out and on ``t(3)``
  noise, in both one- and two-limit forms and with limit and offset
  columns;
- a seeded grid against scipy's maximum and the simulation's true
  parameters, in the oracle ledger;
- ``pred`` as the censored mean, ``latent_mean``, ``p_censored``,
  ``sigma`` and ``zscore`` at the model's own fit, and the residual metrics
  and conformal interval read on ``pred``;
- the stream contracts: out-of-sample predictions, chunk invariance, save
  and resume to the bit, a zero-weight row, a null target;
- the start withholding with a reason while the rows do not identify the
  fit, the noise gate, ``max_state_bytes``, ``check()``'s ``past_limit``,
  and refusals by name.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from scipy import optimize, stats

import ledger
from rheon import polars as rp

TIER = "mixed"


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
    a standard error in every coefficient and ``sigma`` (measured: left 0.024,
    right 0.006, both 0.018 standard errors)."""
    df = _censored(6_000, 1, **limits)
    w = np.ones(df.height)
    mle = _mle(df, FEATURES, w, **limits)
    se = _se(df, FEATURES, mle, w, **limits)
    spec = rp.spec.tobit("m", targets=["y"], features=FEATURES, half_life=float("inf"), **limits)
    gap = np.abs(_ours(df, spec) - mle) / se
    assert gap.max() < 0.05, (gap, mle)


def _decayed_gap(df: pl.DataFrame, half_life: float) -> np.ndarray:
    """The fit after the last row against scipy's maximum at the weights
    ``0.5 ** (age / half_life)``, age read on the clock ``t``, in standard
    errors at those weights' own size."""
    t = df["t"].to_numpy()
    w = 0.5 ** ((t[-1] - t) / half_life)
    mle = _mle(df, FEATURES, w, left=0.0)
    se = _se(df, FEATURES, mle, w, left=0.0)
    spec = rp.spec.tobit(
        "m", targets=["y"], features=FEATURES, clock="t", gap_cap=1e12, half_life=half_life
    )
    return np.abs(_ours(df, spec) - mle) / se


@pytest.mark.parametrize(
    ("half_life", "bound"),
    [(30.0, 0.1), (100.0, 0.1), (500.0, 0.05), (1_500.0, 0.05), (5_000.0, 0.05)],
)
def test_decayed_weights_are_scipys_maximum_at_those_weights(half_life, bound):
    """At a half-life, the fit after the last of 6,000 rows is the maximum of
    the likelihood at weights ``lam ** age``, within 0.05 of a standard error
    at those weights' own size from 500 rows up (measured: at most 0.013,
    0.017 and 0.021 at half-lives of 500, 1,500 and 5,000 rows), and within
    0.1 at 30 and 100, where the weights are those of a few hundred rows
    (measured: 0.028 and 0.041 here, 0.057 at most over seeds 2 to 4)."""
    gap = _decayed_gap(_censored(6_000, 2), half_life)
    assert gap.max() < bound, gap


def _with_clock(df: pl.DataFrame, at: int, jump: float) -> pl.DataFrame:
    t = np.arange(df.height, dtype=float)
    t[at:] += jump
    return df.with_columns(t=pl.Series(t))


@pytest.mark.parametrize(("at", "bound"), [(3_000, 0.1), (5_700, 0.35)])
def test_after_a_gap_the_fit_is_the_maximum_at_the_decayed_weights(at, bound):
    """A clock gap of ten half-lives (200 rows) decays every sum alike: the
    fit is still the maximum of the decayed likelihood, the rows before the
    gap at their weights after it. 3,000 rows on, within 0.1 of a standard
    error (measured 0.03 over seeds 2 to 4); 300 rows on, within 0.35
    (measured 0.09 to 0.29), where the censored rows' expansions were read
    at the fits of the first few rows after the gap and the weights are
    those of about 600 rows."""
    df = _with_clock(_censored(6_000, 3), at, 2_000.0)
    gap = _decayed_gap(df, 200.0)
    assert gap.max() < bound, gap


def test_a_stretch_all_at_the_limit_leaves_the_maximum_in_place():
    """500 rows (five half-lives) whose mean is 12 noise deviations below
    the limit, every one censored, then 1,000 ordinary rows: the fit is the
    decayed likelihood's maximum within 0.1 of a standard error (measured
    0.05 at most over seeds 2 to 4). The exact rows' ``n_e ln theta`` is
    held exactly, so the stretch only fades it and ``sigma`` does not run."""
    rng = np.random.default_rng(3)
    n = 3_500
    x = rng.standard_normal((n, 2))
    i = np.arange(n)
    level = np.where((i >= 2_000) & (i < 2_500), -12.5, -0.5)
    y = np.maximum(0.0, level + x @ np.array([1.0, -0.7]) + rng.standard_normal(n))
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "t": i.astype(float)})
    gap = _decayed_gap(df, 100.0)
    assert gap.max() < 0.1, gap


@pytest.mark.parametrize(("z", "bound"), [(30.0, 0.1), (100.0, 0.4)])
def test_one_row_far_out_keeps_its_score(z, bound):
    """One exact row ``z`` noise deviations above its mean at row 3,000 of
    6,000, no decay: the fit at the end is scipy's maximum of the same rows
    within 0.1 of a standard error at 30 (measured 0.06) and 0.4 at 100
    (measured 0.28 to 0.33, the censored rows' expansions read while
    ``sigma`` was raised by the row). The row's whole score is kept: a fit
    that cut it was 0.8 and 20 standard errors off."""
    df = _censored(6_000, 3)
    y = df["y"].to_numpy().copy()
    y[3_000] = max(y[3_000], 0.0) + z
    df = df.with_columns(y=pl.Series(y))
    w = np.ones(df.height)
    mle = _mle(df, FEATURES, w, left=0.0)
    se = _se(df, FEATURES, mle, w, left=0.0)
    spec = rp.spec.tobit("m", targets=["y"], features=FEATURES, half_life=float("inf"))
    gap = np.abs(_ours(df, spec) - mle) / se
    assert gap.max() < bound, gap


@pytest.mark.parametrize("half_life", [float("inf"), 200.0])
def test_heavy_tailed_noise_is_still_the_maximum_of_the_same_likelihood(half_life):
    """Noise from Student's t with 3 degrees of freedom, where the normal
    likelihood is the wrong one: the one-pass fit is still that likelihood's
    maximum on the same rows within 0.1 of a standard error, with no decay
    and at a half-life of 200 rows (measured 0.034 and 0.028 at most over
    seeds 2 to 4)."""
    rng = np.random.default_rng(3)
    n = 6_000
    x = rng.standard_normal((n, 2))
    y = np.maximum(0.0, -0.5 + x @ np.array([1.0, -0.7]) + rng.standard_t(3, n))
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "t": np.arange(n, dtype=float)})
    if math.isinf(half_life):
        w = np.ones(n)
        mle = _mle(df, FEATURES, w, left=0.0)
        se = _se(df, FEATURES, mle, w, left=0.0)
        spec = rp.spec.tobit("m", targets=["y"], features=FEATURES, half_life=half_life)
        gap = np.abs(_ours(df, spec) - mle) / se
    else:
        gap = _decayed_gap(df, half_life)
    assert gap.max() < 0.1, gap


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
    a standard error (measured 0.013), and the offset's coefficient is held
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


def test_pred_is_the_censored_mean_and_its_chance_the_models_own_at_its_fit():
    """``pred`` and ``p_censored``, read off ``latent_mean`` and ``sigma``
    before the row, are ``E[max(L, min(U, mu + s Z))]`` and ``Phi((L - mu)/s)
    + Phi((mu - U)/s)`` by scipy, to 1e-12; ``sigma`` is the fit's own
    before the row, ``coef``'s last, to the bit; ``zscore`` is ``(y -
    mu)/s`` on a row whose target is between its limits and null on one at a
    limit, and its probability under the normal cut at the limits' own
    z-scores is uniform (its mean within four standard errors of 1/2,
    measured 0.09 to 2.8 of them over seeds 4 to 11, and its standard
    deviation within 0.03 of ``1/sqrt(12)``); and ``resid`` about the censored mean is centered (its
    mean over the last 2,000 rows within three of its standard errors)."""
    df = _censored(3_000, 4, left=-0.5, right=1.0)
    spec = rp.spec.tobit(
        "m",
        targets=["y"],
        features=FEATURES,
        left=-0.5,
        right=1.0,
        half_life=float("inf"),
        coef_every=0,
        emit_sigma=True,
        emit_zscore=True,
    )
    out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("m")
    coefs = out["coef"].to_list()
    y = df["y"].to_numpy()
    for row in (1_000, 2_000, 2_999):
        sigma = coefs[row - 1][-1]
        assert out["sigma_y"][row] == sigma
        mu = out["latent_mean_y"][row]
        lo_z, hi_z = (-0.5 - mu) / sigma, (1.0 - mu) / sigma
        p = stats.norm.cdf(lo_z) + stats.norm.sf(hi_z)
        mean = (
            -0.5 * stats.norm.cdf(lo_z)
            + 1.0 * stats.norm.sf(hi_z)
            + mu * (stats.norm.cdf(hi_z) - stats.norm.cdf(lo_z))
            + sigma * (stats.norm.pdf(lo_z) - stats.norm.pdf(hi_z))
        )
        assert abs(out["p_censored_y"][row] - p) < 1e-12
        assert abs(out["pred_y"][row] - mean) < 1e-12
    z = out["zscore_y"].to_numpy()
    exact = (y > -0.5) & (y < 1.0)
    rows = np.arange(len(y)) >= 1_000
    np.testing.assert_allclose(
        z[exact & rows],
        (y - out["latent_mean_y"].to_numpy())[exact & rows]
        / out["sigma_y"].to_numpy()[exact & rows],
        rtol=1e-12,
    )
    assert out["zscore_y"].filter(pl.Series(~exact)).null_count() == int((~exact).sum())
    mu = out["latent_mean_y"].to_numpy()[exact & rows]
    s = out["sigma_y"].to_numpy()[exact & rows]
    a, b = stats.norm.cdf((-0.5 - mu) / s), stats.norm.cdf((1.0 - mu) / s)
    u = (stats.norm.cdf(z[exact & rows]) - a) / (b - a)
    assert abs(u.mean() - 0.5) < 4 / math.sqrt(12 * len(u)), u.mean()
    assert abs(u.std() - 12**-0.5) < 0.03, u.std()
    r = out["resid_y"].to_numpy()[1_000:]
    assert abs(r.mean()) < 3 * r.std() / math.sqrt(len(r)), (r.mean(), r.std())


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
    one-pass recursion costs; measured: the worst seed 0.062, the median
    0.020). And against the simulation's true parameters,
    each parameter's signed gap in standard errors, which is about a
    standard normal draw a seed if the fit is unbiased and its standard
    error right: its mean over the 30 seeds is held within ``3/sqrt(30) =
    0.55`` of 0 and its root mean square within 0.7 to 1.3 of 1. A bias of
    one standard error fails the first on every draw of the seeds
    (measured: means -0.17 to -0.09, root mean squares 0.86 to 1.06). The
    ledger records the four means and the four root mean squares."""
    truth = np.array([*GRID_BETA, 1.0])
    to_mle, signed = [], []
    for seed in GRID_SEEDS:
        ours, df = _grid(seed)
        w = np.ones(df.height)
        mle = _mle(df, FEATURES, w, left=0.0)
        se = _se(df, FEATURES, mle, w, left=0.0)
        to_mle.append(float(np.max(np.abs(ours - mle) / se)))
        signed.append((ours - truth) / se)
    gaps = np.array(signed)
    mean = gaps.mean(axis=0)
    rms = np.sqrt((gaps**2).mean(axis=0))
    ledger.record("truth", "gap_to_scipy_in_se", to_mle, ideal=0.0)
    ledger.record("truth", "mean_signed_gap_to_truth_in_se", mean.tolist(), ideal=0.0)
    ledger.record("truth", "rms_gap_to_truth_in_se", rms.tolist(), ideal=1.0)
    assert max(to_mle) < 0.25, to_mle
    assert np.abs(mean).max() < 3 / math.sqrt(len(GRID_SEEDS)), mean
    assert ((rms > 0.7) & (rms < 1.3)).all(), rms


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
    cols = ["pred_y", "latent_mean_y", "p_censored_y", "weight_sum", "withheld_reason"]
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
        cols = ["pred_y", "latent_mean_y", "p_censored_y", "weight_sum"]
    else:
        marked = df.with_columns(y=pl.when(i.is_in(drop)).then(None).otherwise(pl.col("y")))
        cols = ["pred_y", "latent_mean_y", "p_censored_y"]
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
    """Before the start's fit every row is withheld with a reason, and after
    it while the noise gate reads the fit's error above the noise; a stream
    that is all at its limit never identifies one, and says so."""
    df = _censored(600, 8)
    out = rp.ModelBank([_spec()]).fit_predict(df).unnest("m")
    reasons = set(out["withheld_reason"].drop_nulls().to_list())
    assert reasons <= {
        "below_warm_rows",
        "not_identified",
        "not_converged",
        "above_max_error_inflation",
    }, reasons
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
        (
            {"left": 0.0, "left_column": "lo"},
            "left and left_column are both given.* Drop one: left .* or left_column",
        ),
        (
            {"right": 1.0, "right_column": "hi"},
            "right and right_column are both given.* Drop one: right .* or right_column",
        ),
        ({"left": float("inf")}, "left"),
    ],
)
def test_refusals_name_the_setting(kw, words):
    df = _censored(50, 9).with_columns(lo=pl.lit(-1.0), hi=pl.lit(2.0))
    with pytest.raises(ValueError, match=words):
        rp.ModelBank([rp.spec.tobit("m", targets=["y"], features=FEATURES, **kw)]).fit_predict(df)


def test_the_noise_gate_shuts_on_a_fit_of_few_rows_and_opens_by_itself():
    """The default ``max_error_inflation`` of ``sqrt(2)`` withholds the first
    fits, whose own error is above the noise, and the fit of the few rows
    after a gap of 20 half-lives; it opens again by itself, and every row
    from the 300th after the gap is served. The first row after the gap is
    served: a decay scales every sum alike and moves neither the fit nor
    its error, and the gate shuts once the new rows outweigh the old. At
    ``inf`` every fit taken is served."""
    df = _with_clock(_censored(3_000, 11), 1_500, 20 * 200.0)
    out = rp.ModelBank([_spec(half_life=200.0, gap_cap=1e12)]).fit_predict(df).unnest("m")
    reason = out["withheld_reason"]
    assert reason.slice(0, 1_500).to_list().count("above_max_error_inflation") > 0
    after = reason.slice(1_500, 300).to_list()
    assert after[0] is None and after[1] == "above_max_error_inflation", after[:5]
    assert reason.slice(1_800).null_count() == df.height - 1_800
    assert out["pred_y"].slice(1_800).null_count() == 0
    free = _spec(half_life=200.0, gap_cap=1e12, max_error_inflation=float("inf"))
    open_ = rp.ModelBank([free]).fit_predict(df).unnest("m")
    assert "above_max_error_inflation" not in open_["withheld_reason"].to_list()
    # `coef` is after the row, `pred` before it: each fit taken serves the next row.
    assert open_["coef"].shift(1).is_not_null().equals(open_["pred_y"].is_not_null())


def test_the_gate_withholds_a_group_that_stays_at_its_limit_until_exact_rows_return():
    """Under a half-life of 100 rows, a latent mean 10 noise deviations
    below the limit for 2,000 rows: rows at the fixed limit carry no
    curvature on ``sigma``, so as the old exact rows fade, the Fisher
    effective count on ``sigma`` falls below the gate's floor after about
    three half-lives (measured on seeds 2 to 7: shuts cleanly at 2.76 to
    3.21 half-lives, reopens 11 to 38 rows after exact rows return). Once
    shut, every row of the stretch is withheld as
    ``above_max_error_inflation`` until exact rows return, and every row is
    served again 100 rows after they do. With the gate off every row of the
    stretch is served."""
    rng = np.random.default_rng(3)
    n = 4_100
    x = rng.standard_normal((n, 2))
    i = np.arange(n)
    level = np.where((i >= 1_500) & (i < 3_500), -10.5, -0.5)
    y = np.maximum(0.0, level + x @ np.array([1.0, -0.7]) + rng.standard_normal(n))
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "t": i.astype(float)})
    with pytest.warns(rp.ReadinessWarning, match="max_error_inflation"):
        out = rp.ModelBank([_spec(half_life=100.0)]).fit_predict(df).unnest("m")
    served = out["pred_y"].is_not_null().to_numpy()
    assert served[1_500:1_750].all()
    first_shut = 1_500 + int(np.argmin(served[1_500:]))
    assert 1_750 <= first_shut <= 1_850, first_shut
    assert not served[1_850:3_500].any()
    reasons = set(out["withheld_reason"].slice(1_850, 1_650).to_list())
    assert reasons == {"above_max_error_inflation"}, reasons
    assert served[3_600:].all()
    free = _spec(half_life=100.0, max_error_inflation=float("inf"))
    open_ = rp.ModelBank([free]).fit_predict(df).unnest("m")
    assert open_["pred_y"].slice(1_500, 2_000).null_count() == 0


def test_emit_error_inflation_is_the_gates_row_form():
    """``emit_error_inflation`` writes the gate's row form, ``sqrt(1 + 2
    R_Tobit)`` (which reduces to ``sqrt(1 + u a'I^-1 a)`` when uncensored):
    no served row reads above the default ``sqrt(2)``, and every row that
    reads above it is withheld by the gate (whose Fisher-count bound can
    shut it besides)."""
    df = _with_clock(_censored(3_000, 11), 1_500, 20 * 200.0)
    spec = _spec(half_life=200.0, gap_cap=1e12, emit_error_inflation=True)
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    infl = out["error_inflation_y"].to_numpy().astype(float)
    served = out["pred_y"].is_not_null().to_numpy()
    assert served.sum() > 2_000
    assert (infl[served] <= math.sqrt(2.0)).all()
    over = np.nan_to_num(infl, nan=0.0) > math.sqrt(2.0)
    assert over.sum() > 0
    reason = np.array(out["withheld_reason"].to_list(), dtype=object)
    assert (reason[over] == "above_max_error_inflation").all()


def test_metrics_and_conformal_read_the_censored_mean():
    """``pred`` is the target's own mean, so the residual metrics and the
    conformal interval are taken as for any regression: the mean absolute
    error is that of ``pred``, and the 90% interval covers about 90% of the
    served rows' targets."""
    df = _censored(4_000, 12)
    spec = _spec(half_life=float("inf"), emit_metrics=["mae"], conformal=0.9)
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    served = out.filter(pl.col("pred_y").is_not_null()).slice(500)
    y = df["y"].to_numpy()[-served.height :]
    inside = (served["lo_y"].to_numpy() <= y) & (y <= served["hi_y"].to_numpy())
    assert 0.86 < inside.mean() < 0.94, inside.mean()
    err = np.abs(y - served["pred_y"].to_numpy())
    assert served["mae_y"][-1] == pytest.approx(err.mean(), rel=0.1)


def test_max_state_bytes_is_taken():
    """``max_state_bytes`` bounds the start's buffer: a cap with room for
    the fit's own state and a few rows is taken and runs, and the warning
    of a refit at its room names the remedies ``tobit`` takes (it has no
    ``refit_span``)."""
    df = _censored(800, 13)
    spec = _spec(max_state_bytes=4_096)
    with pytest.warns(rp.ReadinessWarning, match="A larger max_state_bytes") as seen:
        out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    assert out.height == df.height
    assert not any("refit_span" in str(w.message) for w in seen)


def test_check_warns_of_a_target_past_a_fixed_limit():
    """A target below its fixed ``left`` is read as censored there, its
    value lost: ``check()`` says so, with the value seen and the limit."""
    df = _censored(600, 14, left=None).with_columns(y=pl.col("y") - 0.5)
    bank = rp.ModelBank([_spec()])
    bank.fit_predict(df)
    row = bank.check().filter(code="past_limit").row(0, named=True)
    assert row["severity"] == "warning"
    assert row["column"] == "y"
    assert row["threshold"] == 0.0
    assert row["value"] == pytest.approx(float(df["y"].min()))
    clean = rp.ModelBank([_spec()])
    clean.fit_predict(_censored(600, 14))
    assert clean.check().filter(code="past_limit").is_empty()


def test_conformal_bounds_and_interval_scores_clamp_to_limits():
    """Conformal interval bounds ``lo``/``hi`` and interval scores
    (``width``/``winkler``) are clamped to each row's finite censoring limits
    ``[L, U]`` (fixed or column limits, legacy single-level and multi-level /
    asymmetric, direct and under ``embargo``, and bit-identically on
    ``predict``), preserving marginal coverage while shortening width."""
    # 1. Fixed left=0.0, single-level symmetric + width/winkler + predict parity.
    df = _censored(3_000, 855, left=0.0, right=None)
    spec = _spec(
        half_life=float("inf"),
        left=0.0,
        conformal=0.9,
        emit_metrics=["width", "winkler"],
    )
    bank = rp.ModelBank([spec], threads=1)
    out = bank.fit_predict(df.head(2_900)).unnest("m")
    served = out.filter(pl.col("lo_y").is_not_null())
    assert served.height > 2_000
    lo = served["lo_y"].to_numpy()
    hi = served["hi_y"].to_numpy()
    pred = served["pred_y"].to_numpy()
    y = served["y"].to_numpy()
    assert (lo >= 0.0).all(), lo.min()
    assert (hi >= lo).all()
    # Coverage on recorded y in [0, inf) is identical to unclamped pred +- q.
    q = hi - pred
    raw_lo = pred - q
    assert (raw_lo < 0.0).mean() > 0.5
    cov_clamped = ((lo <= y) & (y <= hi)).mean()
    cov_raw = ((raw_lo <= y) & (y <= hi)).mean()
    assert cov_clamped == cov_raw
    assert 0.86 < cov_clamped < 0.94
    assert (hi - lo).mean() < (2.0 * q).mean() - 0.3
    assert served["width_y"][-1] == pytest.approx((hi - lo).mean(), rel=0.05)
    # Streaming coverage agrees to the bit with empirical clamped hits on previous rows.
    assert served["coverage_y"][-1] == pytest.approx(
        ((lo[:-1] <= y[:-1]) & (y[:-1] <= hi[:-1])).mean(), abs=1e-12
    )

    # `predict` matches the next row of `fit_predict` bit-for-bit on clamped bounds.
    tail = df.slice(2_900, 1)
    pred_out = bank.predict(tail).unnest("m")
    step_out = bank.fit_predict(tail).unnest("m")
    assert pred_out["lo_y"].to_list() == step_out["lo_y"].to_list()
    assert pred_out["hi_y"].to_list() == step_out["hi_y"].to_list()
    assert pred_out["lo_y"][0] >= 0.0

    # 2. Fixed two-sided [0.0, 2.0] with multi-level asymmetric conformal.
    df2 = _censored(2_500, 8551, left=0.0, right=2.0)
    spec_multi = _spec(
        half_life=float("inf"),
        left=0.0,
        right=2.0,
        conformal=[0.8, 0.95],
        conformal_symmetric=False,
        emit_metrics=["coverage", "width", "winkler"],
    )
    out2 = rp.ModelBank([spec_multi], threads=1).fit_predict(df2).unnest("m")
    for lvl in ("c0.8", "c0.95"):
        s2 = out2.filter(pl.col(f"lo_{lvl}_y").is_not_null())
        assert s2.height > 1_500
        lo2 = s2[f"lo_{lvl}_y"].to_numpy()
        hi2 = s2[f"hi_{lvl}_y"].to_numpy()
        y2 = s2["y"].to_numpy()
        assert (lo2 >= 0.0).all(), (lvl, lo2.min())
        assert (hi2 <= 2.0).all(), (lvl, hi2.max())
        assert (hi2 >= lo2).all()
        assert s2[f"width_{lvl}_y"][-1] <= 2.0 + 1e-12
        assert s2[f"coverage_{lvl}_y"][-1] == pytest.approx(
            ((lo2[:-1] <= y2[:-1]) & (y2[:-1] <= hi2[:-1])).mean(), abs=1e-12
        )

    # 3. Per-row `left_column` and `right_column` with `embargo=5`.
    rng = np.random.default_rng(8552)
    n = 2_000
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    lo_col = -0.5 + 0.5 * rng.standard_normal(n)
    hi_col = lo_col + 1.5 + rng.uniform(0.5, 2.5, size=n)
    y_lat = 0.2 + 0.8 * x0 - 0.5 * x1 + 1.5 * rng.standard_normal(n)
    y_cl = np.clip(y_lat, lo_col, hi_col)
    df_col = pl.DataFrame(
        {"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "L": lo_col, "U": hi_col, "y": y_cl}
    )
    spec_col = rp.spec.tobit(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        left_column="L",
        right_column="U",
        clock="t",
        gap_cap=10.0,
        embargo=5.0,
        half_life=float("inf"),
        conformal=0.9,
        emit_metrics=["coverage", "width", "winkler"],
    )
    bank_col = rp.ModelBank([spec_col], threads=1)
    out_col = bank_col.fit_predict(df_col).unnest("m")
    sc = out_col.filter(pl.col("lo_y").is_not_null())
    assert sc.height > 1_000
    assert (sc["lo_y"].to_numpy() >= sc["L"].to_numpy()).all()
    assert (sc["hi_y"].to_numpy() <= sc["U"].to_numpy()).all()
    assert (sc["hi_y"].to_numpy() >= sc["lo_y"].to_numpy()).all()
    # Clamping actually fired on both sides.
    assert (sc["lo_y"].to_numpy() == sc["L"].to_numpy()).any()
    assert (sc["hi_y"].to_numpy() == sc["U"].to_numpy()).any()
    # Under embargo=5, final coverage matches released rows' clamped hits.
    n_rel = sc.height - 5
    lo_c = sc["lo_y"].to_numpy()[:n_rel]
    hi_c = sc["hi_y"].to_numpy()[:n_rel]
    y_c = sc["y"].to_numpy()[:n_rel]
    assert sc["coverage_y"][-1] == pytest.approx(((lo_c <= y_c) & (y_c <= hi_c)).mean(), abs=1e-12)


def test_conformal_coverage_scores_against_clamped_bounds_in_asymmetric_and_past_limit():
    """Realized ``coverage`` always equals the EW mean of ``lo <= y <= hi`` on
    the emitted clamped interval, even when (a) asymmetric conformal sends raw
    ``p + q_hi < L`` on a heavily censored clean stream (so clamped ``[L, L]``
    covers ``y = L`` while unclamped misses), or (b) raw targets include
    ``past_limit`` values ``y < L`` (where clamped ``[L, hi]`` misses while
    unclamped ``p +- q`` would hit). Chunking stays bit-identical."""
    rng = np.random.default_rng(12345)
    n = 3_000
    x0 = rng.standard_normal(n)

    # (a) Clean heavily censored Tobit stream (~90-95% at L = 0.0), asymmetric conformal.
    y_clean = np.maximum(-1.8 + 0.5 * x0 + rng.standard_normal(n), 0.0)
    assert (y_clean == 0.0).mean() > 0.85
    df_asym = pl.DataFrame({"x0": x0, "y": y_clean})
    spec_asym = rp.spec.tobit(
        "m",
        targets=["y"],
        features=["x0"],
        left=0.0,
        half_life=float("inf"),
        conformal=[0.8],
        conformal_symmetric=False,
        emit_metrics=["coverage", "width", "winkler"],
    )
    out_asym = rp.ModelBank([spec_asym], threads=1).fit_predict(df_asym).unnest("m")
    lo_a = out_asym["lo_c0.8_y"].to_numpy()
    hi_a = out_asym["hi_c0.8_y"].to_numpy()
    cov_a = out_asym["coverage_c0.8_y"].to_numpy()
    valid_a = np.flatnonzero(np.isfinite(lo_a) & np.isfinite(hi_a))
    assert valid_a.size > 1_000
    # Confirm clamping collapsed upper bounds onto L = 0.0 on some rows.
    assert (hi_a[valid_a] == 0.0).any()
    prev_a, last_a = valid_a[:-1], int(valid_a[-1])
    emp_cov_a = float(
        np.mean((lo_a[prev_a] <= y_clean[prev_a]) & (y_clean[prev_a] <= hi_a[prev_a]))
    )
    assert float(cov_a[last_a]) == pytest.approx(emp_cov_a, abs=1e-12)

    # (b) Raw targets below L = 0.0 (past_limit): both legacy symmetric and multi-level.
    y_past = -0.5 + 0.8 * x0 + rng.standard_normal(n)
    assert (y_past < 0.0).mean() > 0.5
    df_past = pl.DataFrame({"x0": x0, "y": y_past})
    for conformal_arg, symmetric, suf in [
        (0.9, True, "y"),
        ([0.8, 0.9], True, "c0.9_y"),
        ([0.8, 0.9], False, "c0.9_y"),
    ]:
        spec_past = rp.spec.tobit(
            "m",
            targets=["y"],
            features=["x0"],
            left=0.0,
            half_life=float("inf"),
            conformal=conformal_arg,
            conformal_symmetric=symmetric,
            emit_metrics=["coverage", "width", "winkler"],
        )
        out_p = rp.ModelBank([spec_past], threads=1).fit_predict(df_past).unnest("m")
        lo_p = out_p[f"lo_{suf}"].to_numpy()
        hi_p = out_p[f"hi_{suf}"].to_numpy()
        cov_p = out_p[f"coverage_{suf}"].to_numpy()
        valid_p = np.flatnonzero(np.isfinite(lo_p) & np.isfinite(hi_p))
        assert valid_p.size > 1_000
        prev_p, last_p = valid_p[:-1], int(valid_p[-1])
        emp_cov_p = float(
            np.mean((lo_p[prev_p] <= y_past[prev_p]) & (y_past[prev_p] <= hi_p[prev_p]))
        )
        assert emp_cov_p < 0.6, "past_limit rows must miss clamped [0, hi]"
        assert float(cov_p[last_p]) == pytest.approx(emp_cov_p, abs=1e-12)

    # Chunk invariance on the asymmetric high-censoring stream.
    bank_c = rp.ModelBank([spec_asym], threads=1)
    parts = [bank_c.fit_predict(df_asym.slice(i, 137)) for i in range(0, n, 137)]
    chunked = pl.concat(parts).unnest("m")
    assert chunked["coverage_c0.8_y"].equals(out_asym["coverage_c0.8_y"])


def test_the_gate_opens_on_varying_limits_with_no_exact_rows():
    """With per-row varying limits and zero exact rows, the limits' spread
    identifies ``sigma`` and the Fisher-count gate opens and serves under
    the default ``max_error_inflation``."""
    rng = np.random.default_rng(85402)
    n = 2_000
    x = rng.standard_normal((n, 2))
    y_star = 0.5 + 0.8 * x[:, 0] - 0.5 * x[:, 1] + 1.2 * rng.standard_normal(n)
    c = rng.uniform(-1.5, 2.5, n)
    lo = np.where(y_star <= c, c, c - 100.0)
    hi = np.where(y_star <= c, c + 100.0, c)
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": c, "L": lo, "U": hi})
    spec = rp.spec.tobit(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        left_column="L",
        right_column="U",
        half_life=float("inf"),
    )
    out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("m")
    served = out["pred_y"].is_not_null().to_numpy()
    assert served.mean() > 0.90 and served[-500:].all()
    got = np.array(out["coef"][-1].to_list())
    np.testing.assert_allclose(got, [0.5, 0.8, -0.5, 1.2], atol=0.15)
