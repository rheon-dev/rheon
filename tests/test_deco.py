"""E55: dynamic equicorrelation (Engle & Kelly), one number for the whole
matrix.

Three things have to be earned. The row estimate `u` is *their* eq. 20,
held against the longhand pair sum. The level `rho` is the ratio of the
exponentially weighted means of `u`'s numerator and denominator (PLAN 551),
held to that recursion written out, with the standardiser's warm-up; scipy's
weighted Gaussian likelihood and the paper's full DCC `Q` are its second
opinions (`tests/test_second_opinion_deco.py`). And `loglik` is the Gaussian
density under an equicorrelation matrix, held against a dense `numpy` one --
which is what makes the Woodbury path in the blocked case worth having.

Until PLAN 551 the level was the EW mean of `u`, which reads the truth low
by a third and more whatever the half-life;
`test_rho_reads_the_correlation_where_the_mean_of_u_does_not` holds the
difference.
"""

import json

import numpy as np
import polars as pl
import pytest
from scipy.stats import multivariate_normal

from rheon import polars as rp

TIER = "essential"

HALFLIFE = 100.0


def frame(n=800, k=4, rho=0.5, seed=0):
    """A one-factor stream: every pair has correlation `rho` by construction."""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((n, 1))
    x = np.sqrt(rho) * f + np.sqrt(1.0 - rho) * rng.standard_normal((n, k))
    return pl.DataFrame({f"x{i}": x[:, i] for i in range(k)})


def cols(k):
    return [f"x{i}" for i in range(k)]


def standardised(df, half_life=HALFLIFE):
    """The rows as the model's `EwDiag` sees them: each value against the
    means and variances *before* it. The oracle everything else is built on."""
    x = df.to_numpy()
    lam = 2.0 ** (-1.0 / half_life)
    m = np.zeros(x.shape[1])
    c = np.zeros(x.shape[1])
    w = 0.0
    out = []
    for row in x:
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(c > 0.0, (row - m) / np.sqrt(np.maximum(c, 0.0)), np.nan))
        w_new = lam * w + 1.0
        a, b = lam * w / w_new, 1.0 / w_new
        d = row - m
        c = a * c + a * b * d * d
        m = m + b * d
        w = w_new
    return np.asarray(out)


def run(spec, df):
    return rp.ModelBank([spec]).fit_predict(df)[spec["name"]].struct.unnest()


# --- the row estimate --------------------------------------------------------


def test_u_is_the_longhand_pair_sum():
    """Lemma 2.3: the mean off-diagonal product over the mean squared entry."""
    df = frame()
    out = run(rp.spec.deco("d", features=cols(4), half_life=HALFLIFE, min_weight=0.0), df)
    r = standardised(df)
    n = r.shape[1]
    off = np.einsum("ti,tj->t", r, r) - (r * r).sum(1)
    want = off / ((n - 1) * (r * r).sum(1))
    got = out["u"].to_numpy()
    live = np.isfinite(want) & np.isfinite(got)
    assert live.sum() > 700
    assert np.allclose(got[live], want[live], rtol=0, atol=1e-12)
    # And the slots the model does not report are exactly the ones the
    # standardiser cannot make.
    assert np.array_equal(np.isnan(got), ~np.isfinite(want))


def test_u_stays_inside_its_bounds():
    k = 5
    out = run(rp.spec.deco("d", features=cols(k), half_life=HALFLIFE, min_weight=0.0), frame(k=k))
    u = out["u"].drop_nulls().to_numpy()
    assert u.size > 700
    assert (u > -1.0 / (k - 1) - 1e-12).all() and (u < 1.0).all()


# --- the level ---------------------------------------------------------------


def test_rho_is_the_ratio_of_the_means_of_a_and_v():
    """`rho = EW(A) / EW(V)`, `A` the row's mean off-diagonal product and `V`
    its mean square, against the sums written out (`longhand`), learning
    from the first row whose standardiser has Kish's size above 5."""
    df = frame()
    out = run(rp.spec.deco("d", features=cols(4), half_life=HALFLIFE, min_weight=0.0), df)
    _, want, _ = longhand(df, 4, HALFLIFE)
    got = out["rho"].to_numpy()
    assert np.array_equal(np.isnan(got), np.isnan(want))
    live = np.isfinite(want)
    assert live.sum() > 780
    assert np.allclose(got[live], want[live], rtol=0, atol=1e-12)


def test_rho_reads_the_correlation_where_the_mean_of_u_does_not():
    """On a two-column stream with a true correlation of 0.6, `rho` settles
    near 0.60, beside an `ew_cov`'s `corr` of the same standardised columns,
    where the EW mean of `u` -- the level until PLAN 551 -- settles near
    0.33: `u` is a ratio over one row, and the mean of a ratio is not the
    ratio of the means (Engle and Kelly: `u_t` is "downward biased")."""
    df = frame(n=4000, k=2, rho=0.6, seed=1)
    out = run(rp.spec.deco("d", features=cols(2), half_life=200.0, min_weight=0.0), df)
    rho = out["rho"].to_numpy()
    r = standardised(df, 200.0)
    corr = run(
        rp.spec.ew_cov("c", features=["r0", "r1"], half_life=200.0, stats=["corr"], min_weight=0.0),
        pl.DataFrame({"r0": r[:, 0], "r1": r[:, 1]}),
    )["corr_r0_r1"].to_numpy()
    u = out["u"].to_numpy()
    mean_u = run(
        rp.spec.ew_cov("m", features=["u"], half_life=200.0, stats=["mean"], min_weight=0.0),
        pl.DataFrame({"u": u[np.isfinite(u)]}),
    )["mean_u"].to_numpy()
    settled = slice(1000, None)
    assert np.mean(rho[settled]) == pytest.approx(0.60, abs=0.04)
    assert np.mean(corr[settled]) == pytest.approx(0.60, abs=0.04)
    assert np.max(np.abs(rho[settled] - corr[settled])) < 0.05
    assert np.mean(mean_u[settled]) == pytest.approx(0.33, abs=0.04)


def test_the_linear_dynamics_is_the_averaged_dcc_recursion():
    """`N' = (1 - a - b) mean(A)' + a A + b N`, `D'` the same on `V`, and
    `rho = N / D`, against the recursion written out."""
    df = frame()
    alpha, beta = 0.05, 0.9
    out = run(
        rp.spec.deco(
            "d",
            features=cols(4),
            half_life=HALFLIFE,
            min_weight=0.0,
            dynamics="linear",
            alpha=alpha,
            beta=beta,
        ),
        df,
    )
    _, want, _ = longhand(df, 4, HALFLIFE, alpha=alpha, beta=beta)
    got = out["rho"].to_numpy()
    assert np.array_equal(np.isnan(got), np.isnan(want))
    live = np.isfinite(want)
    assert live.sum() > 780
    assert np.allclose(got[live], want[live], rtol=0, atol=1e-12)


def test_the_first_rows_wait_for_the_standardiser_and_say_so():
    """The level learns from a row only once its standardiser's weights have
    Kish's effective size above 5, where a standardised row's fourth moment
    exists; until the level has a value its rows say why, `below_warm_rows`,
    and after it nothing. Equal weights and no decay: Kish's size is the
    row count, so rows 0 to 6 have no `rho` (row 6, whose standardiser
    holds six rows, is the first learned) and row 7 has one. On both sides
    of it at a half-life: 1.70 rows holds 4.97 effective rows in steady
    state, and never learns; 1.72 holds 5.03, and does."""
    df = frame(n=40)
    out = run(rp.spec.deco("d", features=cols(4), half_life=float("inf"), min_weight=0.0), df)
    rho = out["rho"].to_numpy()
    assert np.isnan(rho[:7]).all() and np.isfinite(rho[7:]).all(), rho[:9]
    assert np.isfinite(out["u"].to_numpy()[2:]).all(), "u once a variance exists"
    reason = out["withheld_reason"].to_list()
    assert reason[:7] == ["below_warm_rows"] * 7
    assert reason[7:] == [None] * 33
    for half_life, learns in ((1.70, False), (1.72, True)):
        late = run(
            rp.spec.deco("d", features=cols(4), half_life=half_life, min_weight=0.0),
            frame(n=300),
        )[200:]
        assert late["rho"].is_not_null().all() == learns, half_life
        reason = late["withheld_reason"]
        assert reason.is_null().all() == learns, half_life
        assert (reason.drop_nulls() == "below_warm_rows").all() and reason.len() == 100


# --- the density -------------------------------------------------------------


def dense_loglik(r, rho, blocks):
    """`-0.5 * (n ln 2pi + ln det R + r'R^-1 r)` on the dense matrix, scipy's
    ``multivariate_normal.logpdf``, and how far rounding can move it.

    The bound (task 273): LAPACK's `slogdet` and `solve` are backward
    stable, so each of `ln det R` and `r'R^-1 r` carries a few `n 2^-53`
    times the condition number `cond(R)` of its own size; the model's
    factorization (Woodbury under blocks) does the same; and `r` and `rho`
    carry the decay factors' rounding, the platform's `exp2` on one side
    and Python's `pow` in `standardised` on the other. So
    `|got - want| <= 64 * 2^-53 * cond(R) * (n ln 2pi + |ln det R| +
    |r'R^-1 r|) / 2`. Measured (one block of 4 and the 3 + 2 blocks, every
    row): at most 2.6 and 1.4 times `2^-53 cond(R)` of that scale on macOS,
    9.2 and 6.3 with every `exp`, `exp2`, `ln` and `powf` the wheel calls
    moved by 1 or 2 ulp (a scratch build), where `cond(R)` is at most 6.4.
    The 1e-8 and 1e-9 relative bounds this replaced allowed a millionfold
    of that; and with the libm moved, one row of the blocked stream whose
    matrix is singular to rounding (smallest eigenvalue 1.5e-16) came out
    positive definite to `slogdet`, and was compared: 0.88 apart, relative,
    which the condition number of 2e16 says is no density at all. The
    model reads no density there either since task 278 (`past_the_edge`)."""
    n = len(r)
    of = {i: bi for bi, b in enumerate(blocks) for i in b}
    k = len(blocks)
    pairs = {}
    p = k
    for i in range(k):
        for j in range(i + 1, k):
            pairs[(i, j)] = pairs[(j, i)] = rho[p]
            p += 1
    m = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i != j:
                m[i, j] = rho[of[i]] if of[i] == of[j] else pairs[(of[i], of[j])]
    sign, logdet = np.linalg.slogdet(m)
    assert sign > 0
    q = r @ np.linalg.solve(m, r)
    scale = 0.5 * (n * np.log(2 * np.pi) + abs(logdet) + abs(q))
    # The density itself is scipy's (task 320), from its own eigendecomposition
    # of `R`; `slogdet` and `solve` above only size the bound.
    want = float(multivariate_normal(mean=np.zeros(n), cov=m).logpdf(r))
    return want, 64 * 2.0**-53 * np.linalg.cond(m) * scale


def past_the_edge(rho, sizes):
    """Whether block levels `rho` (within, then each pair) are past the edge
    at which `deco` gives no density: the block-mean matrix `T` (`T_AA = 1 +
    (n_A - 1) rho_AA`, `T_AB = sqrt(n_A n_B) rho_AB`, whose eigenvalues are
    the dense `R`'s other than its `1 - rho_AA`) equilibrated to `H`, read
    by numpy's `eigvalsh`. The model refuses where its factorization of
    `H`'s scaling needs jitter, or where `3 K gamma_{3K+1} ||H^-1||_1 >= 1`
    by an estimate that is never above `||H^-1||_1 <= sqrt(K) / lambda_min`.
    So a refused row has `lambda_min(H) <= sqrt(K) / limit`, up to the
    rounding of forming `H` and of `eigvalsh` (a few `K 2^-53`; 64 of them
    allowed)."""
    k = len(sizes)
    t = np.eye(k)
    p = k
    for i in range(k):
        t[i, i] = 1.0 + (sizes[i] - 1) * rho[i]
    for i in range(k):
        for j in range(i + 1, k):
            t[i, j] = t[j, i] = np.sqrt(sizes[i] * sizes[j]) * rho[p]
            p += 1
    d = np.sqrt(np.diag(t))
    h = t / np.outer(d, d)
    u = 2.0**-53
    m = (3 * k + 1) * u
    limit = (1 - m) / (3 * k * m)
    return np.linalg.eigvalsh(h).min() <= np.sqrt(k) / limit + 64 * k * u


def test_loglik_is_the_dense_gaussian_density():
    df = frame(k=4)
    spec = rp.spec.deco("d", features=cols(4), half_life=HALFLIFE, min_weight=0.0)
    out = run(spec, df)
    r = standardised(df)
    rho = out["rho"].to_numpy()
    got = out["loglik"].to_numpy()
    checked = 0
    for i in range(len(rho)):
        if not (np.isfinite(rho[i]) and np.isfinite(r[i]).all()):
            continue
        want, bound = dense_loglik(r[i], [rho[i]], [[0, 1, 2, 3]])
        assert abs(got[i] - want) <= bound, (i, got[i], want, bound)
        checked += 1
    assert checked > 700


def test_the_blocked_loglik_is_the_dense_gaussian_density():
    """The Woodbury path: a `K x K` factorization where the dense form needs
    `n x n`. Same number."""
    df = frame(k=5)
    spec = rp.spec.deco(
        "d",
        features=cols(5),
        half_life=HALFLIFE,
        min_weight=0.0,
        blocks={"a": ["x0", "x1", "x2"], "b": ["x3", "x4"]},
    )
    out = run(spec, df)
    r = standardised(df)
    rho = np.column_stack([out["rho_a"], out["rho_b"], out["rho_a_b"]])
    got = out["loglik"].to_numpy()
    checked = 0
    past = []
    for i in range(len(got)):
        if not (np.isfinite(rho[i]).all() and np.isfinite(r[i]).all()):
            continue
        # A level matrix past the edge has no density (task 278): the model
        # reads NaN there, and only there.
        if np.isnan(got[i]):
            assert past_the_edge(rho[i], [3, 2]), (i, rho[i])
            past.append(i)
            continue
        want, bound = dense_loglik(r[i], rho[i], [[0, 1, 2], [3, 4]])
        assert abs(got[i] - want) <= bound, (i, got[i], want, bound)
        checked += 1
    assert checked > 500
    # Row 7, the first with a level, is the one past the edge on this
    # stream: the level is the one row 6 read, which no correlation matrix
    # holds. It was row 3 until PLAN 551 put off learning to the standardiser's
    # warm-up (its density read -6.2e12 before task 278).
    assert past == [7], past


def test_one_block_of_everything_reproduces_the_unblocked_model():
    df = frame(k=4)
    plain = run(rp.spec.deco("d", features=cols(4), half_life=HALFLIFE, min_weight=0.0), df)
    blocked = run(
        rp.spec.deco(
            "d",
            features=cols(4),
            half_life=HALFLIFE,
            min_weight=0.0,
            blocks={"all": cols(4)},
        ),
        df,
    )
    assert plain["u"].to_list() == blocked["u_all"].to_list()
    assert plain["rho"].to_list() == blocked["rho_all"].to_list()
    assert plain["loglik"].to_list() == blocked["loglik"].to_list()


def test_the_blocked_within_and_between_values_are_their_closed_forms():
    df = frame(k=5)
    spec = rp.spec.deco(
        "d",
        features=cols(5),
        half_life=HALFLIFE,
        min_weight=0.0,
        blocks={"a": ["x0", "x1", "x2"], "b": ["x3", "x4"]},
    )
    out = run(spec, df)
    r = standardised(df)
    for name, idx in (("a", [0, 1, 2]), ("b", [3, 4])):
        s1 = r[:, idx].sum(1)
        s2 = (r[:, idx] ** 2).sum(1)
        want = (s1**2 - s2) / ((len(idx) - 1) * s2)
        got = out[f"u_{name}"].to_numpy()
        live = np.isfinite(want) & np.isfinite(got)
        assert np.allclose(got[live], want[live], rtol=0, atol=1e-12)
    sa, sb = r[:, [0, 1, 2]].sum(1), r[:, [3, 4]].sum(1)
    qa, qb = (r[:, [0, 1, 2]] ** 2).sum(1), (r[:, [3, 4]] ** 2).sum(1)
    want = sa * sb / np.sqrt(3 * 2 * qa * qb)
    got = out["u_a_b"].to_numpy()
    live = np.isfinite(want) & np.isfinite(got)
    assert np.allclose(got[live], want[live], rtol=0, atol=1e-12)


# --- the shared contract -----------------------------------------------------


@pytest.mark.parametrize("size", [1, 7, 250, 800])
def test_chunk_invariance(size):
    df = frame()
    spec = rp.spec.deco("d", features=cols(4), half_life=HALFLIFE, min_weight=0.0)
    want = run(spec, df)
    bank = rp.ModelBank([spec])
    parts = [bank.fit_predict(df[i : i + size]) for i in range(0, df.height, size)]
    got = pl.concat(parts)["d"].struct.unnest()
    # `coef` is reported on each chunk's last row, so its *cadence* is the
    # one thing chunking moves; the values are not.
    assert want.drop("coef", "support_coef", strict=False).equals(
        got.drop("coef", "support_coef", strict=False)
    )
    assert want["coef"][-1].to_list() == got["coef"][-1].to_list()


def test_save_load_mid_stream():
    df = frame()
    spec = rp.spec.deco("d", features=cols(4), half_life=HALFLIFE, min_weight=0.0)
    want = run(spec, df)
    bank = rp.ModelBank([spec])
    bank.fit_predict(df[:400])
    again = rp.ModelBank.load_bytes(bank.save_bytes(), [spec])
    got = pl.concat([bank.fit_predict(df[:0]), again.fit_predict(df[400:])])
    assert want[400:].equals(got["d"].struct.unnest())


def test_a_null_feature_skips_the_row_and_a_zero_weight_learns_nothing():
    df = frame(n=200).with_columns(w=pl.lit(1.0))
    spec = rp.spec.deco("d", features=cols(4), half_life=HALFLIFE, min_weight=0.0, weight="w")
    want = run(spec, df)
    # A null feature on row 100: that row is skipped, and so is every output.
    nulled = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 100).then(None).otherwise(pl.col("x0")).alias("x0")
    )
    out = run(spec, nulled)
    assert out["u"][100] is None and out["rho"][100] is None and out["weight_sum"][100] is None
    # A zero weight on the same row: the row is scored but teaches nothing,
    # so every later `rho` matches the stream with that row's weight at zero.
    zeroed = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 100).then(0.0).otherwise(pl.col("w")).alias("w")
    )
    z = run(spec, zeroed)
    assert z["u"][100] is not None, "a zero-weight row is still scored"
    assert z["rho"][100] == want["rho"][100]


def test_a_zero_weight_row_is_the_row_deleted_on_the_clock():
    """Rule 9: a zero-weight row counts in no clock and learns nothing, so
    every row after it is the stream with the row deleted, on a clock that
    keeps the gap (review S16: the test above compares `rho` on the row
    itself, read before the row is learned, so it held for a zero-weight
    row that learned too), to the bit: the next row steps over the gap in
    one, as the deleted stream's does."""
    n, at = 200, 100
    df = frame(n=n).with_columns(w=pl.lit(1.0), t=pl.int_range(n).cast(pl.Float64))
    kw = dict(features=cols(4), half_life=HALFLIFE, min_weight=0.0, weight="w")
    spec = rp.spec.deco("d", clock="t", gap_cap=1e9, **kw)
    zeroed = df.with_columns(
        pl.when(pl.int_range(pl.len()) == at).then(0.0).otherwise(pl.col("w")).alias("w")
    )
    z = run(spec, zeroed)[at + 1 :]
    deleted = run(spec, pl.concat([df[:at], df[at + 1 :]]))[at:]
    learned = run(spec, df)[at + 1 :]
    for field in ("u", "rho", "loglik", "weight_sum"):
        got, want = z[field].to_numpy(), deleted[field].to_numpy()
        assert np.isfinite(got).all(), field
        np.testing.assert_array_equal(got, want, err_msg=field)
    assert not np.allclose(learned["rho"].to_numpy(), deleted["rho"].to_numpy(), rtol=1e-9), (
        "the row, learned, moves what follows"
    )


def test_a_constant_column_is_left_out_and_every_other_value_learns():
    """A column without spread has no standardized value, and is left out of
    its block's sums (docs/PLAN.md task 115 (h), decided 2026-09-29). While
    ``x3`` is constant -- from the first row, the only way its variance is
    exactly zero -- block ``a`` learns as a ``deco`` over its own columns
    does, to the bit; the pair learns from ``x2``; block ``b``, left with one
    column that has a spread, has no ``rho``; and ``loglik``, which needs
    every column, is null. Until the decision no value learned on such a
    row. What held before holds still: ``weight_sum`` advances, nothing NaN
    reaches the state, and once the column moves every value learns (task
    112)."""
    df = frame(n=900)
    i = pl.int_range(pl.len())
    df = df.with_columns(x3=pl.when(i < 300).then(pl.lit(2.0)).otherwise(pl.col("x3")))
    spec = rp.spec.deco(
        "d",
        features=cols(4),
        half_life=HALFLIFE,
        min_weight=0.0,
        blocks={"a": ["x0", "x1"], "b": ["x2", "x3"]},
    )
    out = run(spec, df)
    weight_sum = out["weight_sum"].to_numpy()
    assert (np.diff(weight_sum) > 0).all(), "the clock and the weight move on"
    alone = run(rp.spec.deco("d", features=["x0", "x1"], half_life=HALFLIFE, min_weight=0.0), df)
    np.testing.assert_array_equal(out["rho_a"].to_numpy(), alone["rho"].to_numpy())
    flat = out[10:300]
    assert flat["rho_b"].null_count() == flat.height, "b has one column with a spread"
    assert flat["rho_a_b"].null_count() == 0
    assert np.ptp(flat["rho_a_b"].to_numpy()) > 1e-3, "the pair learns from x2"
    assert flat["loglik"].null_count() == flat.height, "no density without every column"
    for col in ("rho_a", "rho_b", "rho_a_b"):
        late = out[col][400:].to_numpy()
        assert np.isfinite(late).all(), col
        assert np.ptp(late) > 1e-3, f"{col} learns once the column moves"
    assert out["loglik"][400:].is_finite().all()


def test_a_zero_weight_first_row_is_legal():
    df = frame(n=100).with_columns(w=pl.when(pl.int_range(pl.len()) == 0).then(0.0).otherwise(1.0))
    spec = rp.spec.deco("d", features=cols(4), half_life=HALFLIFE, min_weight=0.0, weight="w")
    out = run(spec, df)
    assert out["weight_sum"][0] == 0.0
    assert out["rho"].drop_nulls().len() > 90, "and it keeps learning after"
    assert out["rho"].drop_nulls().is_finite().all()


@pytest.mark.parametrize("c", [2.0, 8.0, 3.0])
def test_the_clock_is_a_number(c):
    """Scaling the clock column and the half-life by the same factor leaves
    `d_clock / half-life` -- and so every output -- where it was; bit for bit
    at a power of two, where `exp2` is exact."""
    df = frame(n=300).with_columns(t=pl.int_range(pl.len()).cast(pl.Float64))
    base = rp.spec.deco(
        "d", features=cols(4), half_life=HALFLIFE, min_weight=0.0, clock="t", gap_cap=1e12
    )
    scaled = rp.spec.deco(
        "d",
        features=cols(4),
        half_life=HALFLIFE * c,
        min_weight=0.0,
        clock="t",
        gap_cap=1e12,
    )
    want = run(base, df)
    got = run(scaled, df.with_columns(t=pl.col("t") * c))
    if c in (2.0, 8.0):
        assert want.equals(got)
    else:
        for col in ("u", "rho", "loglik"):
            a = want[col].to_numpy()
            b = got[col].to_numpy()
            live = np.isfinite(a) & np.isfinite(b)
            assert np.allclose(a[live], b[live], rtol=1e-12, atol=1e-12)


# --- refusals ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"features": ["x0"]}, "needs at least two features"),
        ({"dynamics": "nope"}, 'dynamics must be "ew" or "linear", but it is "nope"'),
        ({"dynamics": "linear"}, "needs both alpha and beta"),
        (
            {"dynamics": "linear", "alpha": 0.5, "beta": 0.6},
            "alpha and beta must sum to less than 1",
        ),
        ({"alpha": 0.5}, 'alpha and beta apply only under dynamics="linear"'),
        ({"blocks": {"a": ["x0"], "b": ["x1", "x2", "x3"]}}, "must hold at least two features"),
        (
            {"blocks": {"a": ["x0", "x1"]}},
            'every feature must be in exactly one block, but "x2" and "x3" are in none',
        ),
        (
            {"blocks": {"a": ["x0", "x1"], "b": ["x1", "x2"]}},
            '- feature "x1" is in blocks "a" and "b", but each feature belongs to one block',
        ),
        (
            {"blocks": {"a": ["x0", "nope"], "b": ["x1", "x2"]}},
            'block "a" lists "nope", which is not one of features',
        ),
        ({"emit_sigma": True}, "does not apply to deco"),
        ({"conformal": 0.9}, "does not apply to deco"),
    ],
)
def test_a_bad_spec_is_refused_by_name(kw, message):
    opts = {"features": cols(4), "half_life": HALFLIFE}
    opts.update(kw)
    with pytest.raises(ValueError, match=message):
        rp.spec.deco("d", **opts)


def test_a_block_list_written_by_hand_is_checked_too():
    """The Python builder takes ``blocks`` as a dict, so it cannot express a
    duplicate name or an empty list -- but a TOML or JSON spec writes an
    array of pairs and can. Both are refused where the block list is read,
    saying what is wrong with the list (docs/REVIEW-E54-E64.md D1)."""
    base = rp.spec.deco(
        "d", features=cols(4), half_life=HALFLIFE, blocks={"a": ["x0", "x1"], "b": ["x2", "x3"]}
    )
    for blocks, message in (
        ([["a", ["x0", "x1"]], ["a", ["x2", "x3"]]], 'blocks names "a" more than once'),
        ([], "blocks must name at least one block, but it names none"),
    ):
        raw = json.loads(json.dumps(base))
        raw["model"]["blocks"] = blocks
        with pytest.raises(ValueError, match=message):
            rp.ModelBank([raw])


def test_label_delay_is_accepted_as_ew_cov_accepts_it():
    """`docs/PLAN.md` §11a said the new no-target models should refuse
    `embargo`, "nothing to hold back". `ew_cov` -- whose shape `deco`
    copies -- accepts it today, and it does hold something back: the
    accumulator update. Refusing it here and not there would be a surprise,
    so it is accepted, and §11a records the departure.

    What it holds back is checked, not only accepted (review 2026-10-05,
    TB12): the embargoed run differs from the plain one, and row ``i`` of it
    is what a plain bank that learned only the rows five clock units behind
    ``i`` predicts for row ``i`` -- the delay applied by hand."""
    df = frame(n=100).with_columns(t=pl.int_range(pl.len()).cast(pl.Float64))
    kw = dict(features=cols(4), half_life=HALFLIFE, clock="t", gap_cap=1e9)
    spec = rp.spec.deco("d", embargo=5.0, **kw)
    assert spec["embargo"] == 5.0
    held = run(spec, df)
    plain = rp.spec.deco("d", **kw)
    fields = ("u", "rho", "loglik", "weight_sum")
    assert not held.select(fields).equals(run(plain, df).select(fields), null_equal=True)
    assert held["weight_sum"][:5].to_list() == [0.0] * 5
    for i in range(5, df.height):
        bank = rp.ModelBank([plain])
        bank.fit_predict(df.slice(0, i - 4))
        want = bank.predict(df.slice(i, 1))["d"].struct.unnest()
        assert held.select(fields)[i].equals(want.select(fields), null_equal=True), i
    assert held["rho"].drop_nulls().len() > 50


def test_a_decay_is_required():
    with pytest.raises(ValueError, match="this model needs a half_life, and none is given"):
        rp.spec.deco("d", features=cols(4))


# --- phase-4 coverage: a wide block (the tests above are k <= 5) --------------


def test_a_wide_block_is_the_ratio_of_the_means():
    """At k = 24 the level is still its recursion written out (review
    2026-09-18, phase 4), and the wide row drives the Woodbury path in the
    density."""
    df = frame(n=1200, k=24, rho=0.4, seed=7)
    out = run(rp.spec.deco("d", features=cols(24), half_life=HALFLIFE, min_weight=0.0), df)
    _, want, _ = longhand(df, 24, HALFLIFE)
    rho = out["rho"].to_numpy()
    assert np.array_equal(np.isnan(rho), np.isnan(want))
    live = np.isfinite(want)
    assert live.sum() > 1180
    assert np.allclose(rho[live], want[live], rtol=0, atol=1e-12)
    # `loglik` is finite once the level exists (i.e. wherever `rho` is).
    loglik = out["loglik"].to_numpy()
    assert np.isfinite(loglik[np.isfinite(rho)]).all()


def test_coef_is_the_level_after_the_row():
    """Task 239: the docstring said every field is read before the row,
    ``coef`` included. ``coef`` is the level after the row, as every model's
    ``coef`` is the fit after it: ``coef`` on a row is ``rho`` on the next,
    per block and pair."""
    df = frame(k=4)
    spec = rp.spec.deco(
        "d",
        features=cols(4),
        half_life=HALFLIFE,
        min_weight=0.0,
        coef_every=0,
        blocks={"a": ["x0", "x1"], "b": ["x2", "x3"]},
    )
    out = run(spec, df)
    coef = np.array([c if c is not None else [np.nan] * 3 for c in out["coef"].to_list()])
    rho = np.column_stack([out["rho_a"], out["rho_b"], out["rho_a_b"]]).astype(float)
    live = np.isfinite(rho[1:]).all(axis=1)
    assert live.sum() > 700
    assert np.array_equal(coef[:-1][live], rho[1:][live])


# --- task 278 (b29): the linear dynamics' own parameters ---------------------


def _messy(n=1200, k=4, seed=3):
    """A one-factor stream on an irregular clock with one gap far past the
    cap, uneven row weights and a zero weight on every 23rd row."""
    rng = np.random.default_rng(seed)
    df = frame(n=n, k=k, rho=0.5, seed=seed)
    t = np.cumsum(rng.uniform(0.5, 1.5, n))
    t[n // 2 :] += 300.0
    w = rng.uniform(0.25, 2.0, n)
    w[7::23] = 0.0
    return df.with_columns(t=pl.Series(t), w=pl.Series(w))


MESSY = dict(clock="t", gap_cap=4.0, weight="w")


def longhand(df, k, half_life, *, alpha=None, beta=None, t=None, w=None, gap_cap=np.inf):
    """`deco`'s recursion written out, one block of `k` columns: the
    standardiser (`EwDiag`) and its Kish size `(sum w)^2 / sum w^2` decay on
    the clock, `lam = 2^(-min(dt, gap_cap) / half_life)` (a row a unit with
    no clock `t`), and weigh each row by
    its weight; the level keeps the EW sums of `A` and `V`, in sum form, which
    learn from a row only when its standardiser's Kish size is above 5 (a row
    before ages them and teaches nothing), and reads their ratio; under
    `"linear"` `N` and `D` take one step a learned row, `(1 - alpha - beta)
    mean' + alpha row + beta was`, and the level is `N / D`. Returns the row's
    `u`, the level before the row, as the model emits them, and after each
    row `(mean V, D)`, the denominators."""
    x = df.select(cols(k)).to_numpy()
    n = len(x)
    w = np.ones(n) if w is None else np.asarray(w, float)
    m = np.zeros(k)
    c = np.zeros(k)
    W = W2 = 0.0
    sa = sv = sw = 0.0
    nn = dd = np.nan
    level = np.nan
    us = np.full(n, np.nan)
    rhos = np.full(n, np.nan)
    after = np.full((n, 2), np.nan)
    for i in range(n):
        d = 0.0 if i == 0 else 1.0 if t is None else min(t[i] - t[i - 1], gap_cap)
        lam = 2.0 ** (-d / half_life)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(c > 0.0, (x[i] - m) / np.sqrt(np.maximum(c, 0.0)), np.nan)
        s1, s2 = r.sum(), (r * r).sum()
        u = (s1 * s1 - s2) / ((k - 1) * s2)
        us[i], rhos[i] = u, level
        warm = W2 > 0.0 and W * W > 5.0 * W2
        if np.isfinite(u):
            a_row, v_row = (s1 * s1 - s2) / (k * (k - 1)), s2 / k
            wl = w[i] if warm else 0.0
            sa, sv, sw = lam * sa + wl * a_row, lam * sv + wl * v_row, lam * sw + wl
            if wl > 0.0:
                if alpha is None:
                    level = sa / sv
                else:
                    if np.isfinite(nn):
                        cc = 1 - alpha - beta
                        nn = cc * sa / sw + alpha * a_row + beta * nn
                        dd = cc * sv / sw + alpha * v_row + beta * dd
                    else:
                        nn, dd = a_row, v_row
                    level = nn / dd
            if sw > 0.0:
                after[i] = sv / sw, dd
        W_new = lam * W + w[i]
        if W_new > 0.0:
            a, b = lam * W / W_new, w[i] / W_new
            dev = x[i] - m
            c = a * c + a * b * dev * dev
            m = m + b * dev
        W, W2 = W_new, lam * lam * W2 + w[i] * w[i]
    return us, rhos, after


@pytest.mark.parametrize("messy", [False, True], ids=["plain", "clock_gap_weights"])
def test_linear_at_alpha_and_beta_zero_is_ew_to_the_bit(messy):
    """At `alpha = beta = 0` the linear recursion is `rho' = rho_bar'`, the
    `"ew"` level itself: every field to the bit, on a plain stream and on one
    with a capped gap, uneven weights and rows of weight 0 (probed
    2026-10-25: bit-equal both ways)."""
    df = _messy() if messy else frame(n=1200)
    kw = dict(features=cols(4), half_life=50.0, min_weight=0.0, **(MESSY if messy else {}))
    ew = run(rp.spec.deco("d", **kw), df)
    lin = run(rp.spec.deco("d", dynamics="linear", alpha=0.0, beta=0.0, **kw), df)
    assert ew.equals(lin, null_equal=True)
    assert ew["rho"].drop_nulls().len() > 1100


@pytest.mark.parametrize("dynamics", ["ew", "linear"])
def test_the_recursion_with_weights_and_a_capped_gap_is_the_longhand_one(dynamics):
    """The reference above, on a clock with a gap far past `gap_cap` and
    weights with zeros: the EW sums decay across the gap by the capped step,
    `N` and `D` take one row's step, and their `alpha` terms are not
    weighted.
    The `"linear"` row is checked to read the gap: the same rows on a clock
    without it part from it after the gap."""
    df = _messy()
    t, w = df["t"].to_numpy(), df["w"].to_numpy()
    lin = dict(alpha=0.05, beta=0.9) if dynamics == "linear" else {}
    spec = rp.spec.deco(
        "d", features=cols(4), half_life=50.0, min_weight=0.0, dynamics=dynamics, **lin, **MESSY
    )
    out = run(spec, df)
    u, rho, _ = longhand(df, 4, 50.0, t=t, w=w, gap_cap=4.0, **lin)
    got_u, got_rho = out["u"].to_numpy(), out["rho"].to_numpy()
    assert np.array_equal(np.isnan(got_u), np.isnan(u))
    assert np.array_equal(np.isnan(got_rho), np.isnan(rho))
    live = np.isfinite(rho)
    assert live.sum() > 1100
    assert np.allclose(got_u[live], u[live], rtol=0, atol=1e-12)
    assert np.allclose(got_rho[live], rho[live], rtol=0, atol=1e-12)
    # The gap reaches the level: on the same clock without it the longhand
    # parts from the row after it.
    half = df.height // 2
    no_gap = t.copy()
    no_gap[half:] -= 300.0
    _, rho_no_gap, _ = longhand(df, 4, 50.0, t=no_gap, w=w, gap_cap=4.0, **lin)
    assert np.allclose(rho[: half + 1], rho_no_gap[: half + 1], rtol=0, atol=0, equal_nan=True)
    # The level sees the gap through the means: under "linear" only through
    # their `(1 - alpha - beta)` share.
    assert np.nanmax(np.abs(rho[half + 1 :] - rho_no_gap[half + 1 :])) > 1e-4


def test_a_weight_scale_moves_no_linear_level():
    """Under `"linear"` a weight reaches `rho` through `rho_bar`'s `w / W'`
    alone, a ratio a common factor cancels from: every weight times 4, a
    power of two so the ratio is exact, gives the same frame to the bit."""
    df = _messy()
    spec = rp.spec.deco(
        "d",
        features=cols(4),
        half_life=50.0,
        min_weight=0.0,
        dynamics="linear",
        alpha=0.05,
        beta=0.9,
        **MESSY,
    )
    one = run(spec, df).drop("weight_sum", "settled_frac")
    four = run(spec, df.with_columns(w=pl.col("w") * 4.0)).drop("weight_sum", "settled_frac")
    assert one.equals(four, null_equal=True)


def _rho_steps(alpha, beta, df):
    spec = rp.spec.deco(
        "d",
        features=cols(4),
        half_life=100.0,
        min_weight=0.0,
        dynamics="linear",
        alpha=alpha,
        beta=beta,
    )
    return np.nanstd(np.diff(run(spec, df)["rho"].to_numpy()))


def test_alpha_moves_the_level_more_and_beta_less():
    """`alpha` is the weight on the row's estimate and `beta` the
    persistence: the spread of `rho`'s row-to-row steps rises with `alpha`
    at each `beta` and falls with `beta` at each `alpha`. Measured
    2026-10-25 on this stream: 0.0126, 0.0226, 0.0338, 0.0511 over alpha at
    beta 0, and 0.0338 down to 0.0213 over beta at alpha 0.05."""
    df = frame(n=1200)
    for beta in (0.0, 0.5, 0.9):
        steps = [_rho_steps(a, beta, df) for a in (0.01, 0.03, 0.05, 0.08)]
        assert np.all(np.diff(steps) > 0), (beta, steps)
    for alpha in (0.0, 0.02, 0.05):
        steps = [_rho_steps(alpha, b, df) for b in (0.0, 0.3, 0.6, 0.9, 0.94)]
        assert np.all(np.diff(steps) < 0), (alpha, steps)


def test_alpha_near_one_tracks_the_last_estimate_and_beta_near_one_freezes():
    """The two corners, with bounds from the recursion rather than measured.
    At `alpha = 1 - e, beta = 0` the level after a row is `(e Abar' + (1 - e)
    A) / D'`, `D' = e Vbar' + (1 - e) V`, which is the row's `u` moved by `e
    (Vbar' / D') (Abar' / Vbar' - u)`; both ratios lie in `[-1/(k-1), 1]`, so it
    is within `e k/(k-1) Vbar'/D'` of `u`. At `alpha = 0, beta = 1 - e` a row
    moves the level by `e (Vbar' / D') (Abar' / Vbar' - rho)`, at most the
    same. Rows of weight 1; `Vbar'` and `D'` from the recursion written
    out."""
    k, e = 4, 1e-3
    df = frame(n=1200, k=k)
    scale = e * k / (k - 1) * (1 + 1e-9)
    kw = dict(features=cols(k), half_life=100.0, min_weight=0.0, dynamics="linear")
    out = run(rp.spec.deco("d", alpha=1 - e, beta=0.0, **kw), df)
    u, rho = out["u"].to_numpy(), out["rho"].to_numpy()
    _, _, after = longhand(df, k, 100.0, alpha=1 - e, beta=0.0)
    bound = scale * after[:-1, 0] / after[:-1, 1]
    live = np.isfinite(rho[1:]) & np.isfinite(u[:-1]) & np.isfinite(bound)
    assert live.sum() > 1180
    gap = np.abs(rho[1:] - u[:-1])[live]
    assert (gap <= bound[live]).all() and gap.max() > 1e-5, gap.max()
    frozen = run(rp.spec.deco("d", alpha=0.0, beta=1 - e, **kw), df)["rho"].to_numpy()
    _, _, after = longhand(df, k, 100.0, alpha=0.0, beta=1 - e)
    bound = scale * after[1:, 0] / after[1:, 1]
    step = np.abs(np.diff(frozen))
    live = np.isfinite(step) & np.isfinite(bound)
    assert live.sum() > 1180 and (step[live] <= bound[live]).all(), step[live].max()


@pytest.mark.parametrize(
    ("alpha", "beta", "message"),
    [
        (0.25, 0.75, "alpha and beta must sum to less than 1, but alpha is 0.25 and beta is 0.75"),
        (float("nan"), 0.5, "alpha must be a number, but it is NaN"),
        (0.5, float("nan"), "beta must be a number, but it is NaN"),
        (-0.1, 0.5, "alpha and beta must each be at least 0"),
        (0.5, -0.1, "alpha and beta must each be at least 0"),
    ],
)
def test_the_linear_weights_are_bounded(alpha, beta, message):
    """`alpha + beta` exactly 1 is refused (the intercept would vanish), as
    is a NaN or a negative weight; the sum one ulp under 1 is the largest
    legal one, and `alpha = beta = 0` the smallest."""
    with pytest.raises(ValueError, match=message):
        rp.spec.deco(
            "d", features=cols(4), half_life=HALFLIFE, dynamics="linear", alpha=alpha, beta=beta
        )


@pytest.mark.parametrize(("alpha", "beta"), [(0.5, 0.5 - 2.0**-53), (0.0, 0.0), (0.0, 0.999)])
def test_the_edges_of_the_linear_weights_are_accepted_and_finite(alpha, beta):
    assert alpha + beta < 1.0
    spec = rp.spec.deco(
        "d",
        features=cols(4),
        half_life=HALFLIFE,
        min_weight=0.0,
        dynamics="linear",
        alpha=alpha,
        beta=beta,
    )
    rho = run(spec, frame(n=300))["rho"].to_numpy()
    # From the row after the first one its standardiser was warm for.
    assert np.isnan(rho[:7]).all() and np.isfinite(rho[7:]).all()


LINEAR = dict(dynamics="linear", alpha=0.05, beta=0.9)
BLOCKS = dict(blocks={"p": ["x0", "x1"], "q": ["x2", "x3"]})


@pytest.mark.parametrize(
    "extra", [LINEAR, BLOCKS, {**LINEAR, **BLOCKS}], ids=["linear", "blocks", "linear_blocks"]
)
@pytest.mark.parametrize("size", [1, 7, 250, 800])
def test_chunk_invariance_under_linear_and_blocks(extra, size):
    """Hard rule 3 beyond the default spec, on the clocked, weighted stream:
    every field but `coef`, whose cadence is the chunk's last row, to the
    bit."""
    df = _messy()
    spec = rp.spec.deco("d", features=cols(4), half_life=50.0, min_weight=0.0, **MESSY, **extra)
    want = run(spec, df)
    bank = rp.ModelBank([spec])
    got = pl.concat([bank.fit_predict(df[i : i + size]) for i in range(0, df.height, size)])[
        "d"
    ].struct.unnest()
    assert want.drop("coef").equals(got.drop("coef"), null_equal=True)
    assert want["coef"][-1].to_list() == got["coef"][-1].to_list()


@pytest.mark.parametrize(
    "extra", [LINEAR, BLOCKS, {**LINEAR, **BLOCKS}], ids=["linear", "blocks", "linear_blocks"]
)
@pytest.mark.parametrize("cut", [5, 601, 1111])
def test_save_load_mid_stream_under_linear_and_blocks(extra, cut):
    """A state saved mid-stream, one cut on each side of the gap, continues
    to the bit; the rows after the cut are the whole run's, `coef` too."""
    df = _messy()
    spec = rp.spec.deco("d", features=cols(4), half_life=50.0, min_weight=0.0, **MESSY, **extra)
    want = run(spec, df)
    bank = rp.ModelBank([spec])
    bank.fit_predict(df[:cut])
    again = rp.ModelBank.load_bytes(bank.save_bytes(), [spec])
    assert want[cut:].equals(again.fit_predict(df[cut:])["d"].struct.unnest(), null_equal=True)


def test_the_order_of_the_blocks_and_of_their_columns_moves_only_the_names():
    """The blocks and the columns inside each listed in another order: each
    `u` and `rho` to the bit under its own name (a pair is named in the
    order the blocks are listed, so `rho_p_q` reads as `rho_q_p`). `loglik`
    goes through a `K x K` factorization whose rows come in the blocks'
    order, so it agrees within the conditioning bound `dense_loglik` gives
    (task 273). A row whose level matrix is past the edge has no density in
    either order (on this stream row 7, the first with a level, since PLAN
    551; before it row 3: smallest eigenvalue -1.5e-17, the two orders'
    readings -2.3e8 and -2.6e12 until task 278 made both NaN)."""
    df = frame(n=1200)
    kw = dict(features=cols(4), half_life=100.0, min_weight=0.0)
    a = run(rp.spec.deco("d", blocks={"p": ["x0", "x1"], "q": ["x2", "x3"]}, **kw), df)
    b = run(rp.spec.deco("d", blocks={"q": ["x3", "x2"], "p": ["x1", "x0"]}, **kw), df)
    renamed = b.rename({"u_q_p": "u_p_q", "rho_q_p": "rho_p_q"})
    for col in ("u_p", "u_q", "u_p_q", "rho_p", "rho_q", "rho_p_q", "weight_sum"):
        assert a[col].equals(renamed[col], null_equal=True), col
    r = standardised(df)
    rho = np.column_stack([a["rho_p"], a["rho_q"], a["rho_p_q"]])
    la, lb = a["loglik"].to_numpy(), b["loglik"].to_numpy()
    assert (np.isnan(la) == np.isnan(lb)).all(), np.flatnonzero(np.isnan(la) != np.isnan(lb))
    checked = 0
    past = []
    for i in range(df.height):
        if not (np.isfinite(rho[i]).all() and np.isfinite(r[i]).all()):
            continue
        if np.isnan(la[i]):
            assert past_the_edge(rho[i], [2, 2]), (i, rho[i])
            past.append(i)
            continue
        _, bound = dense_loglik(r[i], rho[i], [[0, 1], [2, 3]])
        assert abs(la[i] - lb[i]) <= 2 * bound, (i, la[i], lb[i], bound)
        checked += 1
    assert checked > 1100
    # Row 7 since PLAN 551, the first with a level: one row's.
    assert past == [7], past


# --- the bounded level (PLAN 584 M14-6, M14-15) ------------------------------


def _g(rho, n):
    """`g_n(rho) = E[u]` for `n` Gaussian columns at equicorrelation `rho`,
    by scipy's quadrature of the Beta(1/2, (n-1)/2) law of the mean
    direction's share: `u = (n/(n-1)) kB/(1-(1-k)B) - 1/(n-1)`, `k = (1 +
    (n-1)rho)/(1-rho)`."""
    from scipy import integrate, stats

    k = (1 + (n - 1) * rho) / (1 - rho)
    beta = stats.beta(0.5, (n - 1) / 2)
    share, _ = integrate.quad(lambda b: k * b / (1 - (1 - k) * b) * beta.pdf(b), 0, 1, limit=200)
    return (n * share - 1) / (n - 1)


def test_the_bounded_level_is_g_inverse_of_the_mean_of_u():
    """`level="bounded"` reads `g_n^-1` of the weighted mean of `u` over the
    rows whose standardiser is warm, `g_n` scipy's quadrature of the Beta
    integral: on every row the level's own `g_n` is the mean of `u` the rows
    before it report, to 1e-9."""
    df = frame(n=600, k=5, rho=0.4, seed=3)
    spec = rp.spec.deco("d", features=cols(5), half_life=HALFLIFE, level="bounded")
    out = run(spec, df)
    rho = out["rho"].to_numpy()
    assert np.isfinite(rho[-1])
    # The model's level against the bounded estimator built from its `u`.
    u = out["u"].to_numpy()
    lam = 2.0 ** (-1.0 / HALFLIFE)
    # The standardiser's Kish size, as the model reads its warm-up.
    q, w, mean, wm = 1.0, 0.0, np.nan, 0.0
    checked = 0
    for i in range(len(u)):
        # `rho` is read before the row: the mean of the rows before it.
        if np.isfinite(mean) and i % 50 == 0:
            assert _g(rho[i], 5) == pytest.approx(mean, abs=1e-9), f"row {i}"
            checked += 1
        warm = 5.0 * q < 1.0 - 4.0 * np.finfo(float).eps
        if warm and np.isfinite(u[i]):
            wm = lam * wm + 1.0
            mean = u[i] if np.isnan(mean) else mean + (u[i] - mean) / wm
        elif wm > 0.0:
            wm *= lam
        w_new = lam * w + 1.0
        a, b = lam * w / w_new, 1.0 / w_new
        q = a * a * q + b * b
        w = w_new
    assert checked > 5


@pytest.mark.parametrize("df_t", [None, 4, 3])
def test_both_levels_on_heavy_tails(df_t):
    """M14-15: `deco` on its use, returns, whose tails are heavy. Ten
    equicorrelated columns at 0.5, half-life 100, 6,000 rows, Gaussian and
    multivariate t of 4 and 3 degrees of freedom (the row over one
    `sqrt(chi2/df)`), five streams: the root mean square error of each level
    from row 1,000. The ratio is the Gaussian maximum-likelihood level and
    holds the Gaussian truth; on the heavy tails, quadratic in the row, it
    errs more than the bounded level, which reads a statistic that does not
    see the row's scale."""
    rmse = {}
    for level in ("ratio", "bounded"):
        errs = []
        for seed in range(5):
            rng = np.random.default_rng(800 + seed)
            f = rng.standard_normal((6000, 1))
            x = np.sqrt(0.5) * f + np.sqrt(0.5) * rng.standard_normal((6000, 10))
            if df_t is not None:
                x /= np.sqrt(rng.chisquare(df_t, (6000, 1)) / df_t)
            df = pl.DataFrame({f"x{i}": x[:, i] for i in range(10)})
            spec = rp.spec.deco("d", features=cols(10), half_life=100.0, level=level)
            rho = run(spec, df)["rho"].to_numpy()[1000:]
            errs.append(np.sqrt(np.mean((rho - 0.5) ** 2)))
        rmse[level] = float(np.mean(errs))
    if df_t is None:
        assert rmse["ratio"] < 0.04 and rmse["bounded"] < 0.05, rmse
    else:
        assert rmse["bounded"] < rmse["ratio"] and rmse["bounded"] < 0.05, rmse


def test_both_levels_on_a_public_return_panel():
    """M14-15: the daily log returns of four European indices, 1991 to 1998
    (R's `EuStockMarkets`, 1,859 returns): each level at the panel's end
    against the average pairwise correlation of the standardised returns
    weighted as the level weights them (half-life 250), the equicorrelation
    such a panel has. The ratio within 0.03 of it; the bounded level, which
    reads the Gaussian map of the mean of `u`, within 0.06 on returns whose
    tails are heavier than Gaussian."""
    import data

    prices = data.rdataset_or_skip("datasets", "EuStockMarkets")
    r = np.diff(np.log(prices.to_numpy()), axis=0)
    df = pl.DataFrame({f"x{i}": r[:, i] for i in range(4)})
    z = standardised(df, half_life=250.0)
    keep = np.all(np.isfinite(z), axis=1)
    lam = 2.0 ** (-1.0 / 250.0)
    w = lam ** np.arange(len(z))[::-1][keep]
    zk = z[keep]
    c = (w[:, None, None] * zk[:, :, None] * zk[:, None, :]).sum(0) / w.sum()
    d = np.sqrt(np.diag(c))
    corr = c / np.outer(d, d)
    want = corr[np.triu_indices(4, 1)].mean()
    for level, tol in (("ratio", 0.03), ("bounded", 0.06)):
        spec = rp.spec.deco("d", features=cols(4), half_life=250.0, level=level)
        got = run(spec, df)["rho"].to_numpy()[-1]
        assert got == pytest.approx(want, abs=tol), (level, got, want)
