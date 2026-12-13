"""E62: `rheon.corr` — the arithmetic that comes after a correlation matrix.

Every function is held against a longhand check: Higham's own published
examples for `nearest`, Ledoit and Wolf's formulae written out for `shrink`,
and the closed forms for the rest. Where a value came from a paper it is
named in the test, so a disagreement is a finding rather than a mystery.
"""

import numpy as np
import polars as pl
import pytest

from rheon import corr
from rheon import polars as rp

TIER = "essential"

# Higham (2002) §4's two examples.
HIGHAM_3 = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
HIGHAM_3_NEAREST = np.array([[1.0, 0.7607, 0.1573], [0.7607, 1.0, 0.7607], [0.1573, 0.7607, 1.0]])
HIGHAM_4 = np.array(
    [
        [2.0, -1.0, 0.0, 0.0],
        [-1.0, 2.0, -1.0, 0.0],
        [0.0, -1.0, 2.0, -1.0],
        [0.0, 0.0, -1.0, 2.0],
    ]
)
HIGHAM_4_NEAREST = np.array(
    [
        [1.0, -0.8084, 0.1916, 0.1068],
        [-0.8084, 1.0, -0.6562, 0.1916],
        [0.1916, -0.6562, 1.0, -0.8084],
        [0.1068, 0.1916, -0.8084, 1.0],
    ]
)


def sample(n=400, k=4, rho=0.4, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((n, 1))
    return np.sqrt(rho) * f + np.sqrt(1 - rho) * rng.standard_normal((n, k))


# --- Fisher --------------------------------------------------------------


def test_the_transform_round_trips_and_the_clip_is_finite():
    r = np.array([-0.9, -0.2, 0.0, 0.5, 0.99])
    assert np.allclose(corr.from_z(corr.to_z(r)), r)
    assert np.isfinite(corr.to_z(1.0)) and corr.to_z(1.0) == pytest.approx(7.2543, abs=1e-3)
    assert corr.to_z(-1.0) == -corr.to_z(1.0)
    assert corr.to_z(0.5) == pytest.approx(np.arctanh(0.5))


# --- nearest -------------------------------------------------------------


def test_nearest_reproduces_highams_three_by_three():
    """§4: the matrix, the distance 0.5278, and a singular result whose null
    vector is `[-.4814, .7324, -.4814]`. The obvious guess `ee'` is at
    distance sqrt(2), which is what makes the example worth quoting."""
    x, dist, iters = corr.nearest(HIGHAM_3)
    assert np.allclose(x, HIGHAM_3_NEAREST, atol=1e-4)
    assert dist == pytest.approx(0.5278, abs=1e-3)
    vals, vecs = np.linalg.eigh(x)
    assert vals.min() == pytest.approx(0.0, abs=1e-7), "singular, as the paper says"
    null = vecs[:, 0] * np.sign(vecs[1, 0])
    assert np.allclose(np.abs(null), np.abs([-0.4814, 0.7324, -0.4814]), atol=1e-3)
    assert np.linalg.norm(HIGHAM_3 - np.ones((3, 3)), "fro") == pytest.approx(np.sqrt(2))
    assert iters > 1


def test_nearest_reproduces_highams_four_by_four_and_its_iteration_count():
    """§4's tridiagonal example: the matrix, distance 2.13, rank 3 -- and the
    iteration count, which pins the algorithm rather than just its fixed
    point. The paper reports 19 at `tol = 1e-8`, under its test (4.1) in the
    infinity norm, the largest row sum. The largest entry instead, which the
    test once used, stops a step later, and this pinned 20 with a wrong
    explanation (review round 4, YB7)."""
    x, dist, iters = corr.nearest(HIGHAM_4, tol=1e-8)
    assert np.allclose(x, HIGHAM_4_NEAREST, atol=1e-4)
    assert dist == pytest.approx(2.13, abs=1e-2)
    assert np.linalg.matrix_rank(x, tol=1e-7) == 3
    assert iters == 19


def test_nearest_converges_as_its_docstring_measures():
    """Task 239: the docstring said "a factor of about 3 an iteration on his
    own examples", unmeasured. From the iterations ``tol=1e-4`` and
    ``1e-10`` take, the change falls by 2.4 an iteration on the 3 x 3 and
    2.7 on the 4 x 4."""
    doc = " ".join((corr.nearest.__doc__ or "").split())
    for a, figure in ((HIGHAM_3, "2.4"), (HIGHAM_4, "2.7")):
        first = corr.nearest(a, tol=1e-4)[2]
        last = corr.nearest(a, tol=1e-10)[2]
        assert f"{10 ** (6 / (last - first)):.1f}" == figure, (first, last)
        assert f"factor of {figure}" in doc or f"and {figure} on" in doc, figure


def test_nearest_runs_on_from_a_first_projection_of_nothing():
    """Review 2026-11-23, MATH-1: a negative definite input's first
    projection onto the cone is 0, and the stopping test read each change
    relative to the old iterate, so a change from 0 counted as none: the run
    stopped at its second iteration with the identity. (4.1) reads each
    relative to the new one. Where every off-diagonal entry is at least 1
    the answer is all ones, each entry at its nearest value a correlation
    can take, at any diagonal weight."""
    cases = [
        np.array([[-10.0, 1.0], [1.0, -10.0]]),
        -10.0 * np.eye(3) + np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]]),
    ]
    for a in cases:
        k = len(a)
        for w in (None, np.arange(1.0, k + 1.0)):
            x, dist, iters = corr.nearest(a, w, tol=1e-10, max_iter=1000)
            ww = np.ones(k) if w is None else w
            want = float(np.sqrt((np.outer(ww, ww) * (a - 1.0) ** 2).sum()))
            assert iters > 2
            np.testing.assert_allclose(x, np.ones((k, k)), rtol=0.0, atol=1e-8)
            assert dist == pytest.approx(want, rel=1e-9)


def test_nearest_obeys_highams_bounds():
    """Three consequences of his theorems, each a test."""
    # A diagonal matrix has nothing to repair but its scale.
    assert np.allclose(corr.nearest(np.diag([2.0, 3.0, 0.5]))[0], np.eye(3))
    # A PSD matrix with a diagonal at most 1 comes back with the diagonal
    # set to 1 and nothing else moved.
    a = np.array([[0.5, 0.2], [0.2, 0.4]])
    got, _, _ = corr.nearest(a)
    assert np.allclose(got, [[1.0, 0.2], [0.2, 1.0]], atol=1e-7)
    # Theorem 2.5: `t` nonpositive eigenvalues give at least `t` zero ones.
    t = int((np.linalg.eigvalsh(HIGHAM_3) <= 0).sum())
    zeros = int((np.abs(np.linalg.eigvalsh(corr.nearest(HIGHAM_3)[0])) < 1e-7).sum())
    assert t == 1 and zeros >= t


def test_nearest_is_a_correlation_matrix_on_random_inputs():
    rng = np.random.default_rng(1)
    for _ in range(30):
        k = int(rng.integers(2, 8))
        m = rng.standard_normal((k, k))
        m = (m + m.T) / 2
        np.fill_diagonal(m, 1.0)
        x, dist, _ = corr.nearest(m, tol=1e-10)
        assert np.allclose(np.diag(x), 1.0), "an exactly unit diagonal"
        assert np.linalg.eigvalsh(x).min() > -1e-8, "PSD to the tolerance"
        assert dist <= np.linalg.norm(m - np.eye(k), "fro") + 1e-9


def test_a_correlation_matrix_is_returned_in_one_iteration():
    r = np.array([[1.0, 0.3, -0.2], [0.3, 1.0, 0.1], [-0.2, 0.1, 1.0]])
    x, dist, iters = corr.nearest(r)
    assert iters == 1 and dist < 1e-12
    assert np.allclose(x, r)


def test_the_weights_change_which_entries_move():
    """`W` says whose entries matter: a heavily weighted variable's row
    moves less than an unweighted one's."""
    heavy = corr.nearest(HIGHAM_3, w=[100.0, 1.0, 1.0])[0]
    plain = corr.nearest(HIGHAM_3)[0]
    assert abs(heavy[0, 1] - 1.0) < abs(plain[0, 1] - 1.0)
    with pytest.raises(ValueError, match=r"finite and above 0, but w\[1\] is -1.0"):
        corr.nearest(HIGHAM_3, w=[1.0, -1.0, 1.0])
    with pytest.raises(ValueError, match="must hold 3 weights, one for each column"):
        corr.nearest(HIGHAM_3, w=[1.0, 1.0])


def test_nearest_refuses_a_weight_that_is_not_finite():
    """An infinite weight passed the `> 0` check, and the projection's
    scaling then read `inf * 0`: a matrix of NaNs (task 352)."""
    for bad in (np.inf, np.nan):
        with pytest.raises(ValueError, match=r"finite and above 0, but w\[0\] is (inf|nan)\."):
            corr.nearest(np.array([[1.0, 0.5], [0.5, 1.0]]), w=[bad, 1.0])


def _ridge_gram(constant: bool = False):
    rng = np.random.default_rng(352)
    n = 300
    x = rng.standard_normal((n, 3))
    x[:, 1] += 0.5 * x[:, 0]
    if constant:
        x[:, 2] = 3.0
    df = pl.DataFrame({f"x{i}": x[:, i] for i in range(3)}).with_columns(
        y=pl.Series(x.sum(axis=1) + rng.standard_normal(n))
    )
    spec = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1", "x2"], lam=1.0)
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    return bank.gram("m")[0]


def test_nearest_repairs_a_gram_over_its_columns_without_the_intercept():
    """Every ewridge Gram with an intercept was refused: the intercept is a
    constant, with nan correlations (task 352). It is left out, as
    rheon.gram.vif leaves it out, and the result is the repair of the
    correlation over the other columns."""
    g = _ridge_gram()
    assert g["columns"][0] == rp.gram.INTERCEPT
    x, dist, iters = corr.nearest(g)
    features = [c for c in g["columns"] if c != rp.gram.INTERCEPT]
    want = corr.nearest(rp.gram.correlation(rp.gram.subset(g, features)))
    assert x.shape == (3, 3)
    assert np.array_equal(x, want[0]) and dist == want[1] and iters == want[2]
    # The weights are one for each column but the intercept.
    corr.nearest(g, w=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="must hold 3 weights"):
        corr.nearest(g, w=[1.0, 2.0, 3.0, 4.0])


def test_nearest_names_a_constant_feature_of_a_gram():
    g = _ridge_gram(constant=True)
    with pytest.raises(ValueError, match=r"but 'x2' has no variance\. Pass the Gram without"):
        corr.nearest(g)
    features = [c for c in g["columns"] if c not in (rp.gram.INTERCEPT, "x2")]
    x, _, _ = corr.nearest(rp.gram.subset(g, features))
    assert x.shape == (2, 2)


def _stressed_block(k: int, seed: int = 0) -> np.ndarray:
    """A valid sample correlation matrix of rank ``max(k // 2, 20)`` with its
    leading third stressed to 0.9, then unit-diagonalized and symmetrized:
    indefinite and slow enough to exceed 100 iterations at ``k = 100``."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((max(k // 2, 20), k))
    r = np.corrcoef(x, rowvar=False)
    b = max(k // 3, 2)
    r[:b, :b] = 0.9
    np.fill_diagonal(r, 1.0)
    return 0.5 * (r + r.T)


def test_nearest_scales_default_max_iter_and_warns_at_the_cap():
    """Review 2026-12-11, CEN-03: ``max_iter=None`` resolves to ``max(100, 4*k)``
    so wide matrices converge at default ``tol=1e-8`` instead of stopping
    silently at 100 iterations, and hitting any cap emits ``RuntimeWarning``."""
    import inspect
    import warnings

    from statsmodels.stats.correlation_tools import corr_nearest
    from statsmodels.tools.sm_exceptions import IterationLimitWarning

    # Small matrix (k = 10): converges well below 100 with no warning.
    a10 = _stressed_block(10, seed=0)
    with warnings.catch_warnings(record=True) as caught10:
        warnings.simplefilter("always")
        x10, _, it10 = corr.nearest(a10)
    assert not [w for w in caught10 if issubclass(w.category, RuntimeWarning)]
    assert it10 < 100
    assert np.array_equal(np.diag(x10), np.ones(10))
    assert np.linalg.eigvalsh(x10).min() >= -1e-8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IterationLimitWarning)
        sm10 = corr_nearest(a10, threshold=1e-12, n_fact=10)
    np.testing.assert_allclose(x10, sm10, rtol=0.0, atol=1e-6)

    # Wide stressed block (k = 100): an explicit cap of 100 stops early and warns.
    a100 = _stressed_block(100, seed=0)
    with pytest.warns(
        RuntimeWarning,
        match=r"^rheon\.corr\.nearest: .*max_iter=100.*last relative change .*Raise max_iter",
    ) as record:
        x_cap, d_cap, it_cap = corr.nearest(a100, max_iter=100)
    assert it_cap == 100
    assert record[0].filename == __file__

    # Under default max_iter=None (max(100, 4*100) = 400): converges cleanly
    # with no warning and matches statsmodels' corr_nearest.
    with warnings.catch_warnings(record=True) as caught100:
        warnings.simplefilter("always")
        x100, d100, it100 = corr.nearest(a100)
    assert not [w for w in caught100 if issubclass(w.category, RuntimeWarning)]
    assert 100 < it100 < 400
    assert np.array_equal(np.diag(x100), np.ones(100))
    # PY-06 rescales the last PSD iterate X_k symmetrically to unit diagonal,
    # so both x_cap and x100 are PSD up to float64 rounding, while x_cap has
    # not yet reached the nearest correlation matrix (larger Frobenius error).
    assert np.linalg.eigvalsh(x_cap).min() >= -1e-13
    assert np.linalg.eigvalsh(x100).min() >= -1e-13
    assert d_cap > d100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IterationLimitWarning)
        sm100 = corr_nearest(a100, threshold=1e-12, n_fact=5)
    assert float(np.max(np.abs(x_cap - sm100))) > 1e-6
    np.testing.assert_allclose(x100, sm100, rtol=0.0, atol=1e-6)

    # Passing max_iter=None explicitly matches the omitted default.
    assert inspect.signature(corr.nearest).parameters["max_iter"].default is None
    x_none, d_none, it_none = corr.nearest(a100, max_iter=None)
    assert np.array_equal(x_none, x100) and d_none == d100 and it_none == it100


def test_nearest_warns_only_when_stopped_unconverged_not_on_exact_last_step():
    """Higham's 4 x 4 converges on iteration 19 at ``tol=1e-8``: ``max_iter=19``
    reaches ``tol`` on its last step with no warning, while ``max_iter=18``
    stops short and warns."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, it19 = corr.nearest(HIGHAM_4, tol=1e-8, max_iter=19)
    assert it19 == 19
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    with pytest.warns(RuntimeWarning, match=r"max_iter=18"):
        _, _, it18 = corr.nearest(HIGHAM_4, tol=1e-8, max_iter=18)
    assert it18 == 18


def test_nearest_refuses_invalid_max_iter_and_accepts_numpy_int():
    """``max_iter`` must be ``None`` or a whole number of at least 1: non-positive
    integers raise ``ValueError``, booleans and non-integers raise
    ``WrongTypeError`` (a ``TypeError``), and numpy integers are accepted."""
    a = np.array([[1.2, 0.5], [0.5, 1.0]])
    for bad_val in (0, -1, np.int64(0), np.int64(-5)):
        with pytest.raises(ValueError, match=r"^rheon\.corr\.nearest: max_iter must be at least 1"):
            corr.nearest(a, max_iter=bad_val)  # type: ignore[arg-type]
    for bad_type in (True, False, 10.0, 1.5, "100"):
        with pytest.raises(
            rp.WrongTypeError, match=r"^rheon\.corr\.nearest: max_iter must be a whole number"
        ):
            corr.nearest(a, max_iter=bad_type)  # type: ignore[arg-type]
    x_int, d_int, it_int = corr.nearest(HIGHAM_4, max_iter=50)
    x_np, d_np, it_np = corr.nearest(HIGHAM_4, max_iter=np.int64(50))  # type: ignore[arg-type]
    assert np.array_equal(x_np, x_int) and d_np == d_int and it_np == it_int


# --- shrink --------------------------------------------------------------


def lw_alpha(x):
    """Ledoit and Wolf's intensity for the constant-correlation target, their
    Appendices A-B written out. The identity target's is scikit-learn's
    ``ledoit_wolf``, in ``tests/test_second_opinion.py``."""
    t, k = x.shape
    d = x - x.mean(axis=0)
    s = d.T @ d / t
    sd = np.sqrt(np.diag(s))
    r = s / np.outer(sd, sd)
    off = ~np.eye(k, dtype=bool)
    rbar = r[off].mean()
    f = rbar * np.outer(sd, sd)
    np.fill_diagonal(f, np.diag(s))
    prod = d[:, :, None] * d[:, None, :]
    pi_ij = ((prod - s) ** 2).mean(axis=0)
    pi = pi_ij.sum()
    var = np.diagonal(prod, axis1=1, axis2=2)
    theta = ((var[:, :, None] - np.diag(s)[None, :, None]) * (prod - s)).mean(axis=0)
    rho = np.diag(pi_ij).sum()
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            rho += (rbar / 2) * (
                np.sqrt(s[j, j] / s[i, i]) * theta[i, j] + np.sqrt(s[i, i] / s[j, j]) * theta[j, i]
            )
    gamma = ((f - s) ** 2).sum()
    return max(0.0, min((pi - rho) / gamma / t, 1.0)), f, s


def two_factor(n, seed):
    """Two blocks with different within-block correlations, so the
    constant-correlation target is *wrong* and the optimal intensity lands
    strictly inside (0, 1). A one-factor sample is exactly what the target
    describes, and there the intensity correctly saturates at 1."""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((n, 2))
    e = rng.standard_normal((n, 6))
    cols = [0.9 * f[:, 0] + 0.436 * e[:, i] for i in range(3)]
    cols += [0.3 * f[:, 1] + 0.954 * e[:, i + 3] for i in range(3)]
    return np.column_stack(cols)


def test_nearest_refuses_what_it_cannot_answer():
    """A NaN used to propagate through the eigendecomposition and come back
    as a matrix of NaNs with a NaN distance -- an answer, and a wrong one.
    ``max_iter = 0`` used to return the input unprojected with a distance of
    0, which reads as "already a correlation matrix"
    (docs/REVIEW-E54-E64.md K1)."""
    with pytest.raises(ValueError, match="must be finite"):
        corr.nearest(np.array([[1.0, np.nan], [np.nan, 1.0]]))
    with pytest.raises(ValueError, match="must be finite"):
        corr.nearest(np.array([[1.0, np.inf], [np.inf, 1.0]]))
    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        corr.nearest(np.array([[1.2, 0.5], [0.5, 1.0]]), max_iter=0)


def test_shrink_needs_two_rows_to_estimate_an_intensity():
    """A fourth moment of one row is not one; it used to give `alpha = 0`
    in silence, and no rows at all a bare ZeroDivisionError
    (docs/REVIEW-E54-E64.md K2)."""
    r = np.eye(2)
    for t in (0, 1):
        with pytest.raises(ValueError, match="at least 2 rows"):
            corr.shrink(r, x=np.zeros((t, 2)))


def test_shrink_is_ledoit_and_wolfs_intensity():
    x = two_factor(120, 2)
    d = x - x.mean(axis=0)
    s = d.T @ d / len(x)
    want_alpha, want_f, _ = lw_alpha(x)
    got, alpha = corr.shrink(s, x=x)
    assert alpha == pytest.approx(want_alpha, rel=1e-12)
    assert np.allclose(got, (1 - alpha) * s + alpha * want_f)
    assert 0.0 < alpha < 1.0, f"a 120-row sample of 6 series shrinks partway, got {alpha}"


def test_shrink_saturates_where_the_target_is_right():
    """A one-factor sample *is* the constant-correlation target, so the
    optimal intensity is 1: nothing in the sample matrix is worth keeping
    over the structure."""
    x = sample(n=60, k=5, rho=0.3, seed=2)
    d = x - x.mean(axis=0)
    _, alpha = corr.shrink(d.T @ d / len(x), x=x)
    assert alpha == pytest.approx(1.0)


def test_shrink_at_the_ends_is_the_matrix_and_the_target():
    r = np.array([[1.0, 0.8, 0.1], [0.8, 1.0, 0.2], [0.1, 0.2, 1.0]])
    assert np.allclose(corr.shrink(r, alpha=0.0)[0], r)
    target, _ = corr.shrink(r, alpha=1.0)
    rbar = corr.equicorr(r)
    want = np.full((3, 3), rbar)
    np.fill_diagonal(want, 1.0)
    assert np.allclose(target, want), "the constant-correlation target"
    ident, _ = corr.shrink(r, target="identity", alpha=1.0)
    assert np.allclose(ident, np.eye(3))


def test_shrink_repairs_a_singular_sample_matrix():
    """The reason it exists: fewer rows than columns gives a singular
    sample correlation matrix, and any positive intensity fixes it."""
    x = sample(n=6, k=10, seed=3)
    d = x - x.mean(axis=0)
    s = d.T @ d / len(x)
    assert np.linalg.eigvalsh(s).min() < 1e-12, "singular, as it must be"
    got, alpha = corr.shrink(s, x=x)
    assert alpha > 0.0
    assert np.linalg.eigvalsh(got).min() > 0.0


def test_shrink_needs_the_rows_or_the_intensity():
    r = np.eye(3)
    with pytest.raises(ValueError, match="fourth moments"):
        corr.shrink(r)
    with pytest.raises(ValueError, match='target must be "constant" or "identity"'):
        corr.shrink(r, target="nope", alpha=0.5)
    with pytest.raises(ValueError, match="alpha must be"):
        corr.shrink(r, alpha=1.5)


# --- summaries -----------------------------------------------------------


def test_equicorr_row_is_decos_u():
    """The offline pin on `deco`'s per-row estimate."""
    rng = np.random.default_rng(4)
    for _ in range(20):
        r = rng.standard_normal(6)
        s1, s2 = r.sum(), (r * r).sum()
        assert corr.equicorr_row(r) == pytest.approx((s1**2 - s2) / (5 * s2))
    # And it is the mean off-diagonal product over the mean square.
    r = np.array([1.0, -0.5, 0.25])
    off = sum(r[i] * r[j] for i in range(3) for j in range(3) if i != j)
    assert corr.equicorr_row(r) == pytest.approx(off / (2 * (r * r).sum()))


def test_equicorr_loglik_is_the_dense_density():
    rng = np.random.default_rng(5)
    r = rng.standard_normal(5)
    for rho in (-0.1, 0.0, 0.4, 0.9):
        m = np.full((5, 5), rho)
        np.fill_diagonal(m, 1.0)
        sign, logdet = np.linalg.slogdet(m)
        want = -0.5 * (5 * np.log(2 * np.pi) + logdet + r @ np.linalg.solve(m, r))
        assert corr.equicorr_loglik(r, rho) == pytest.approx(want, rel=1e-10)
    assert np.isnan(corr.equicorr_loglik(r, 1.0))


def test_equicorr_is_the_mean_off_diagonal():
    r = np.array([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
    assert corr.equicorr(r) == pytest.approx((0.2 + 0.4 + 0.6) * 2 / 6)


def test_absorption_and_absorption_shift():
    x = sample(n=500, k=6, rho=0.7, seed=6)
    r = np.corrcoef(x.T)
    vals = np.linalg.eigvalsh(r)[::-1]
    assert corr.absorption(r, 1) == pytest.approx(vals[0] / vals.sum())
    assert corr.absorption(r, 6) == pytest.approx(1.0)
    assert corr.absorption(r, 1) > 0.6, "one factor, mostly one eigenvalue"
    fast = np.array([0.7, 0.8, 0.9])
    slow = np.array([0.6, 0.6, 0.7])
    assert np.allclose(corr.absorption_shift(fast, slow, scale=0.1), [1.0, 2.0, 2.0])
    assert np.allclose(corr.absorption_shift(fast, slow), (fast - slow) / np.std(slow))


def test_spectral_round_trips_through_from_spectral():
    x = sample(n=800, k=5, rho=0.5, seed=7)
    r = np.corrcoef(x.T)
    vals, vecs = corr.spectral(r, 5)
    assert np.allclose(corr.from_spectral(vals, vecs), r), "every component is the matrix"
    assert (vals[:-1] >= vals[1:]).all(), "descending"
    for row in vecs:
        assert row[np.argmax(np.abs(row))] > 0, "signed by the largest entry"
    # A truncation is still a correlation matrix.
    low = corr.from_spectral(*corr.spectral(r, 2))
    assert np.allclose(np.diag(low), 1.0)
    assert np.linalg.eigvalsh(low).min() > -1e-12


def test_spectral_is_arpacks_top_eigenpairs():
    """Task 320, rank 17: ``spectral`` runs numpy's ``eigh`` (LAPACK's
    divide and conquer), so numpy is no oracle for it; scipy's ``eigsh``
    finds the top ``k`` eigenpairs by ARPACK's implicitly restarted Lanczos
    iteration instead, a different algorithm. Values and vectors agree once
    ARPACK's are put in descending order and signed by the same rule
    (largest-magnitude entry positive). Measured 2026-11-04: 8.9e-16 in the
    values and 9.3e-15 in the vectors, over three factors of a 12-variable
    matrix whose top eigenvalues are well apart."""
    from scipy.sparse.linalg import eigsh

    rng = np.random.default_rng(17)
    n, p = 2000, 12
    f = rng.standard_normal((n, 3)) * np.array([3.0, 2.0, 1.2])
    x = f @ rng.standard_normal((3, p)) + rng.standard_normal((n, p))
    r = np.corrcoef(x.T)
    k = 4
    vals, vecs = corr.spectral(r, k)
    want_vals, want_vecs = eigsh(r, k=k, which="LA", tol=0.0, v0=np.ones(p))
    order = np.argsort(want_vals)[::-1]
    want_vals, want_vecs = want_vals[order], want_vecs[:, order].T
    for row in want_vecs:
        row *= np.sign(row[np.argmax(np.abs(row))])
    assert np.min(-np.diff(want_vals)) > 0.1, "the eigenvalues are apart"
    np.testing.assert_allclose(vals, want_vals, rtol=1e-13)
    np.testing.assert_allclose(vecs, want_vecs, rtol=0, atol=1e-12)


def test_block_means_round_trips_through_from_blocks():
    r = np.array(
        [
            [1.0, 0.8, 0.2, 0.1],
            [0.8, 1.0, 0.3, 0.2],
            [0.2, 0.3, 1.0, 0.6],
            [0.1, 0.2, 0.6, 1.0],
        ]
    )
    labels = ["a", "a", "b", "b"]
    b, counts = corr.block_means(r, labels)
    assert b[0, 0] == pytest.approx(0.8) and b[1, 1] == pytest.approx(0.6)
    assert b[0, 1] == pytest.approx((0.2 + 0.1 + 0.3 + 0.2) / 4)
    assert counts.tolist() == [[2, 4], [4, 2]], "the diagonal is excluded"
    rebuilt = corr.from_blocks(b, labels)
    again, _ = corr.block_means(rebuilt, labels)
    assert np.allclose(again, b)
    with pytest.raises(ValueError, match="labels must name a block for each of the matrix"):
        corr.block_means(r, ["a"])


# --- the noise floor ------------------------------------------------------


def test_mp_edges_and_density():
    assert corr.mp_edge(10, 10) == pytest.approx((0.0, 4.0))
    lo, hi = corr.mp_edge(400, 100, sigma2=2.0)
    q = 4.0
    assert lo == pytest.approx(2.0 * (1 - q**-0.5) ** 2)
    assert hi == pytest.approx(2.0 * (1 + q**-0.5) ** 2)
    # The density integrates to 1 between the edges.
    grid = np.linspace(lo, hi, 200_001)
    assert np.trapezoid(corr.mp_density(grid, 400, 100, 2.0), grid) == pytest.approx(1.0, abs=2e-3)
    assert corr.mp_density(np.array([hi * 1.5]), 400, 100)[0] == 0.0


def test_a_noise_spectrum_lies_inside_the_edges():
    rng = np.random.default_rng(8)
    n, m = 2000, 100
    x = rng.standard_normal((n, m))
    vals = np.linalg.eigvalsh(np.corrcoef(x.T))
    lo, hi = corr.mp_edge(n, m)
    # A finite-`n` margin: the edges are the limit, and the largest
    # eigenvalue exceeds them by O(n^-2/3).
    assert vals.max() < hi * 1.1 and vals.min() > lo * 0.5


def test_signal_share_floor_is_the_kish_size():
    """Task 148: the sampling variance of an EW correlation's Fisher-z is
    ``1 / (n - 3)`` at Kish's ``n``, not at ``weight_sum``, which is about half
    of it. Weighted correlations of independent noise, by hand: the floor at
    the Kish size explains their spread, and ``signal_share`` reads it as
    noise; the floor at ``weight_sum`` is twice the spread."""
    rng = np.random.default_rng(11)
    blocks, rows, lam = 800, 1500, 0.5 ** (1 / 50.0)
    w = lam ** np.arange(rows)[::-1]
    z = np.empty(blocks)
    for b in range(blocks):
        x, y = rng.standard_normal(rows), rng.standard_normal(rows)
        mx, my = w @ x / w.sum(), w @ y / w.sum()
        cxy = w @ ((x - mx) * (y - my))
        r = cxy / np.sqrt(w @ (x - mx) ** 2 * (w @ (y - my) ** 2))
        z[b] = np.arctanh(r)
    n_kish, weight_sum = w.sum() ** 2 / (w**2).sum(), w.sum()
    spread = z.var(ddof=1)
    assert spread * (n_kish - 3) == pytest.approx(1.0, abs=0.15)
    assert spread * (weight_sum - 3) < 0.6
    assert corr.signal_share(z, n_kish_blocks=np.full(blocks, n_kish)) < 0.15


def test_signal_share_is_zero_for_pure_noise_and_one_for_a_real_move():
    n = 200
    # Blocks whose true correlation never moves: all the variation is the
    # sampling floor.
    noise = np.array([np.arctanh(np.corrcoef(sample(n, 2, 0.5, s).T)[0, 1]) for s in range(40)])
    assert corr.signal_share(noise, np.full(40, n)) < 0.4
    # A correlation that swings from 0.1 to 0.8 is mostly signal.
    real = np.array(
        [np.arctanh(np.corrcoef(sample(n, 2, 0.1 if s % 2 else 0.8, s).T)[0, 1]) for s in range(40)]
    )
    assert corr.signal_share(real, np.full(40, n)) > 0.9
    # 2-D: one column per pair.
    both = np.column_stack([noise, real])
    got = corr.signal_share(both, np.full(40, n))
    assert got.shape == (2,) and got[1] > got[0]


# --- scoring --------------------------------------------------------------


def test_qlike_is_zero_at_the_truth_and_positive_elsewhere():
    x = sample(n=500, k=4, rho=0.5, seed=10)
    r = np.corrcoef(x.T)
    assert corr.loss(r, r, "qlike") == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(11)
    for _ in range(20):
        f = corr.nearest(r + 0.05 * rng.standard_normal((4, 4)))[0]
        assert corr.loss(f, r, "qlike") > 0.0


def test_minvar_is_minimised_at_the_truth():
    """Engle and Colacito: the realised variance of the portfolio the
    forecast would have held is smallest when the forecast is right."""
    x = sample(n=800, k=4, rho=0.4, seed=12)
    r = np.corrcoef(x.T)
    best = corr.loss(r, r, "minvar")
    rng = np.random.default_rng(13)
    for _ in range(30):
        f = corr.nearest(r + 0.1 * rng.standard_normal((4, 4)))[0]
        assert corr.loss(f, r, "minvar") >= best - 1e-12


def test_z_mse_is_the_scaled_fisher_error():
    a = np.array([[1.0, 0.5], [0.5, 1.0]])
    b = np.array([[1.0, 0.2], [0.2, 1.0]])
    want = (np.arctanh(0.5) - np.arctanh(0.2)) ** 2 * (100 - 3)
    assert corr.loss(a, b, "z_mse", n=100) == pytest.approx(want)
    with pytest.raises(ValueError, match="needs n, the sample size"):
        corr.loss(a, b, "z_mse")
    with pytest.raises(ValueError, match='kind must be "qlike"'):
        corr.loss(a, b, "nope")


def test_each_loss_reads_only_what_defines_it():
    """Review 2026-11-23, MATH-5. ``z_mse``'s variance is ``1 / (n - 3)``,
    so ``n`` is a number above 3: at 2 the loss was negative, and ``True``
    was read as 1. ``qlike`` checked only that ``det(F^-1 R)`` was above
    0, which two matrices with the same count of negative eigenvalues pass:
    ``-I`` scored -4 against ``I``, better than ``I`` itself. ``minvar``
    read any ``F`` and ``R`` and a ``mu`` of any length."""
    eye = np.eye(2)
    a = np.array([[1.0, 0.5], [0.5, 1.0]])
    for n in (True, 3, 2, 0.5, float("nan"), float("inf"), "100"):
        with pytest.raises(ValueError, match="needs n above 3"):
            corr.loss(a, eye, "z_mse", n=n)  # type: ignore[arg-type]
    assert corr.loss(a, eye, "z_mse", n=3.5) == pytest.approx(np.arctanh(0.5) ** 2 * 0.5)
    for f, r in ((-eye, eye), (eye, -eye), (-eye, -eye)):
        assert np.isnan(corr.loss(f, r, "qlike")), (f, r)
        assert np.isnan(corr.loss(f, r, "minvar")), (f, r)
    assert corr.loss(eye, eye, "qlike") == 0.0
    for mu in ([1.0, 2.0, 3.0], [1.0], [1.0, float("nan")]):
        with pytest.raises(ValueError, match="mu must hold one finite"):
            corr.loss(a, eye, "minvar", mu=mu)
    assert corr.loss(a, eye, "minvar", mu=[1.0, 2.0]) > 0.0


@pytest.mark.parametrize("kind", ["qlike", "minvar"])
def test_a_singular_forecast_has_no_loss(kind):
    """Review round 4 (YB13): a forecast with no inverse raised numpy's
    ``LinAlgError`` where the docstring promises ``nan`` for a loss that is
    undefined. ``nearest`` returns exactly singular matrices on Higham's own
    examples, so a repaired forecast reaches this."""
    assert np.isnan(corr.loss(np.ones((2, 2)), np.eye(2), kind))
    # Higham's repair of his 3x3 is singular to the tolerance: a number or
    # nan, never an exception.
    assert isinstance(corr.loss(corr.nearest(HIGHAM_3)[0], np.eye(3), kind), float)


# --- the Epps inversion ---------------------------------------------------


def test_epps_invert_recovers_a_lagged_pair():
    """`b` is `a` two rows late: the scale-1 correlation is near zero and
    the inverted one is near the truth."""
    n = 4000
    rng = np.random.default_rng(14)
    a = rng.standard_normal(n)
    b = np.concatenate([[0.0, 0.0], a[:-2]])
    df = pl.DataFrame({"x0": a, "x1": b})
    L = 8
    spec = rp.spec.ew_cov("c", features=["x0", "x1"], lam=1.0, stats=[], lags=list(range(1, L)))
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    g = bank.gram("c")[0]
    plain = rp.gram.correlation(g)[0, 1]
    assert abs(plain) < 0.1, "attenuated to nothing at scale 1"
    got = corr.epps_invert(g, lags=L)
    assert got[0, 1] > 0.7, got[0, 1]
    assert np.allclose(np.diag(got), 1.0)
    # `lags = 1` is the plain correlation.
    assert corr.epps_invert(g, lags=1)[0, 1] == pytest.approx(plain, rel=1e-12)


def test_epps_invert_has_no_correlation_where_a_long_run_variance_is_not_above_zero():
    """Review 2026-11-23, MATH-2: a long-run variance the lags make negative
    has no square root, but two of them multiply to a positive number, so
    the pair read a finite correlation (1.56 in the review's case) where
    either column has none. Each such column's row and column is ``nan``,
    as :func:`rheon.gram.correlation` reads a constant column."""
    rng = np.random.default_rng(3)
    df = pl.DataFrame({f"x{i}": rng.standard_normal(500) for i in range(3)})
    spec = rp.spec.ew_cov("c", features=["x0", "x1", "x2"], lam=1.0, stats=[], lags=[1])
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    g = dict(bank.gram("c")[0])
    c0 = rp.gram._comoments(np, g)
    # A lag-1 co-moment of -1.5 C0 on x0 and x1, +0.25 C0 elsewhere: at L = 2
    # each variance is 2 C0 + 2 C1, so x0's and x1's are -C0, x2's 2.5 C0.
    keep = [i for i, c in enumerate(g["columns"]) if c != rp.gram.INTERCEPT]
    lag = np.zeros_like(c0)
    for i, a in enumerate(keep):
        for j, b in enumerate(keep):
            lag[a, b] = (-1.5 if i < 2 and j < 2 else 0.25) * c0[a, b]
    g["lags"] = [1]
    g["lag_comoments"] = [lag]
    got = corr.epps_invert(g, lags=2)
    assert np.isnan(got[:2, :]).all() and np.isnan(got[:, :2]).all(), got
    assert got[2, 2] == 1.0


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("layout", ["full", "packed"])
def test_epps_invert_reads_every_form_of_a_gram(dtype, layout):
    """Every form ``gram()`` hands a Gram over in reads as the float64 whole
    matrix does, to float32's rounding (review 6, E-2: a packed Gram's
    co-moments were read as a matrix, and numpy refused to broadcast)."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 3))
    df = pl.DataFrame({f"x{i}": x[:, i] for i in range(3)})
    spec = rp.spec.ew_cov("c", features=["x0", "x1", "x2"], lam=1.0, lags=[1, 2])
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    want = corr.epps_invert(bank.gram("c")[0], lags=3)
    got = corr.epps_invert(bank.gram("c", dtype=dtype, layout=layout)[0], lags=3)
    assert got.shape == (3, 3)
    tol = 1e-15 if dtype == "float64" else 1e-6
    assert np.abs(got - want).max() <= tol


def test_epps_invert_at_l_one_is_the_plain_correlation():
    """The identity the docstring promises, and the boundary of the lag
    requirement: `L = 1` needs no lags at all (docs/REVIEW-E54-E64.md K3)."""
    x = sample(n=400, k=3, rho=0.4, seed=21)
    df = pl.DataFrame({f"x{i}": x[:, i] for i in range(3)})
    spec = rp.spec.ew_cov("c", features=["x0", "x1", "x2"], lam=1.0, stats=[])
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    g = bank.gram("c")[0]
    assert np.allclose(corr.epps_invert(g, lags=1), rp.gram.correlation(g))
    with pytest.raises(ValueError, match="lags must be at least 1"):
        corr.epps_invert(g, lags=0)


def test_mp_edges_at_and_below_the_square_case():
    """`Q = n/m` at 1 puts the lower edge at 0 -- the spectrum reaches the
    origin -- and below 1 the matrix is singular, so the lower edge is 0
    and the mass at it is the rank deficiency (K3)."""
    lo, hi = corr.mp_edge(n=20, m=20)
    assert lo == pytest.approx(0.0) and hi == pytest.approx(4.0)
    lo, hi = corr.mp_edge(n=5, m=20)
    assert lo >= 0.0 and hi > lo


def test_epps_invert_names_a_missing_lag():
    df = pl.DataFrame({"x0": [1.0, 2.0, 3.0], "x1": [2.0, 1.0, 4.0]})
    bank = rp.ModelBank(
        [rp.spec.ew_cov("c", features=["x0", "x1"], lam=1.0, stats=[], lags=[1, 3])]
    )
    bank.fit_predict(df)
    with pytest.raises(ValueError, match="lag 2 is not in the input"):
        corr.epps_invert(bank.gram("c")[0], lags=4)
    with pytest.raises(ValueError, match="lags must be at least 1"):
        corr.epps_invert(bank.gram("c")[0], lags=0)


# --- standard errors ------------------------------------------------------


def test_fisher_se_is_its_closed_forms():
    assert corr.fisher_se(103) == pytest.approx(0.1)
    assert corr.fisher_se(103, rho=0.5) == pytest.approx(0.1 * 0.75)
    # The AR(1) inflation is Bartlett's sum, which the partial sum reaches.
    pa, pb = 0.8, 0.6
    partial = 1.0 + 2.0 * sum((pa * pb) ** k for k in range(1, 400))
    assert corr.fisher_se(103, phi_a=pa, phi_b=pb) == pytest.approx(0.1 * partial**0.5)
    assert corr.fisher_se(3) != corr.fisher_se(3)  # nan below the floor
    # The boundary itself: `n - 3` is the divisor, so 4 is the first `n`
    # with a finite answer and 3 is the last without (K3).
    assert np.isnan(corr.fisher_se(3)) and np.isfinite(corr.fisher_se(4))
    assert corr.fisher_se(4) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="must be given together"):
        corr.fisher_se(100, phi_a=0.5)
    with pytest.raises(ValueError, match="must be above -1 and below 1"):
        corr.fisher_se(100, phi_a=1.0, phi_b=1.0)


# --- the shared entry point -----------------------------------------------


def test_matrix_reads_an_array_a_gram_and_a_closed_row():
    """Every function here reads its matrix argument through `_matrix`; its
    public name, `rheon.corr.matrix`, forwards to it with a deprecation warning,
    since a Gram's correlation is `rheon.gram.correlation` (task 244)."""
    df = pl.DataFrame({f"x{i}": v for i, v in enumerate(sample(300, 3, 0.5, 15).T)})
    df = df.with_columns(g=pl.int_range(pl.len()) // 150)
    spec = rp.spec.ew_cov(
        "c", features=["x0", "x1", "x2"], lam=1.0, stats=[], group="g", group_close="monotone"
    )
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    row = bank.closed_groups()
    from_row = corr._matrix(row)
    from_gram = corr._matrix(rp.gram.from_row(row))
    assert np.allclose(from_row, from_gram)
    assert np.allclose(corr._matrix(from_row), from_row)
    assert np.allclose(np.diag(from_row), 1.0)
    with pytest.raises(ValueError, match="must be a square matrix, a Gram or a row of"):
        corr._matrix(np.zeros((2, 3)))


# --- review S15: the numbers and the bounds no test held ---------------------


def test_nearest_reports_the_weighted_distance_by_its_definition():
    """``||W^1/2 (A - X) W^1/2||_F`` with ``W = diag(w)``, written out."""
    w = np.array([1.0, 4.0, 0.25, 2.0])
    x, dist, _ = corr.nearest(HIGHAM_4, w)
    root = np.diag(np.sqrt(w))
    want = np.linalg.norm(root @ (HIGHAM_4 - x) @ root, "fro")
    assert dist == pytest.approx(want, rel=1e-12)
    _, plain, _ = corr.nearest(HIGHAM_4)
    assert dist != pytest.approx(plain, rel=1e-3), "the weights move it"


def test_signal_share_is_its_definition():
    """``clip(1 - mean_b(1 / (n_b - 3)) / var_b(z_b), 0, 1)``, written out,
    on blocks of unequal sizes and a share inside (0, 1)."""
    z = np.array([0.10, 0.35, 0.05, 0.40, 0.22])
    n = np.array([40.0, 200.0, 25.0, 120.0, 60.0])
    want = 1.0 - np.mean(1.0 / (n - 3.0)) / np.var(z, ddof=1)
    assert 0.0 < want < 1.0
    assert corr.signal_share(z, n) == pytest.approx(want, rel=1e-12)
    two = np.column_stack([z, z[::-1] * 0.5])
    got = corr.signal_share(two, n)
    np.testing.assert_allclose(got[0], want, rtol=1e-12)


def test_signal_share_s_bounds_on_both_sides():
    """A block of 4 has a ``z`` variance and one of 3 has none; two blocks
    have a spread across them and one has none."""
    z = np.array([0.1, 0.5, 0.3])
    assert np.isfinite(corr.signal_share(z, [4.0, 4.0, 4.0]))
    assert np.isnan(corr.signal_share(z, [4.0, 3.0, 4.0]))
    assert np.isfinite(corr.signal_share(z[:2], [100.0, 100.0]))
    assert np.isnan(corr.signal_share(z[:1], [100.0]))


def test_shrink_scales_with_the_sample_below_unit_variances():
    """Constant-correlation shrinkage is the same at any scale of the
    sample: ``x`` times ``c`` shrinks ``c**2 S`` by the same intensity to
    ``c**2`` times the same matrix. At ``c = 0.1`` every variance is under
    0.5, where a floor on the variances read for the standard deviations
    would bend it; the columns' variances differ, so the ratio of standard
    deviations in the intensity's ``rho`` is not 1."""
    rng = np.random.default_rng(7)
    f = rng.standard_normal((400, 1))
    load = np.array([0.9, 0.3, -0.5])
    x = (f * load + 0.6 * rng.standard_normal((400, 3))) * np.array([1.0, 2.0, 3.0])
    s = np.cov(x, rowvar=False, bias=True)
    want, alpha = corr.shrink(s, x=x)
    assert 0.0 < alpha < 1.0
    c = 0.1
    small = np.cov(c * x, rowvar=False, bias=True)
    assert (np.diag(small) < 0.5).all()
    got, a2 = corr.shrink(small, x=c * x)
    assert a2 == pytest.approx(alpha, rel=1e-9)
    np.testing.assert_allclose(got, c * c * want, rtol=1e-9)


def test_shrink_s_constant_target_of_two_columns_is_the_matrix():
    """With two columns the mean correlation is their one correlation, so
    the constant-correlation target is the matrix itself."""
    s = np.array([[2.0, 0.9], [0.9, 1.5]])
    got, alpha = corr.shrink(s, alpha=1.0)
    assert alpha == 1.0
    np.testing.assert_allclose(got, s, rtol=1e-15)


def test_the_refusal_bounds_on_both_sides():
    """Each bound, at the value it refuses and at the nearest it takes."""
    # nearest: a weight of 0 is refused, a small positive one taken.
    with pytest.raises(ValueError, match=r"w\[1\] is 0.0"):
        corr.nearest(HIGHAM_3, [1.0, 0.0, 1.0])
    assert np.isfinite(corr.nearest(HIGHAM_3, [1.0, 1e-3, 1.0])[1])
    # shrink: one row cannot estimate the intensity, two can.
    x = np.array([[1.0, 2.0], [2.0, 1.0], [0.0, 0.5]])
    s = np.cov(x, rowvar=False, bias=True)
    with pytest.raises(ValueError, match="at least 2 rows"):
        corr.shrink(s, x=x[:1])
    assert 0.0 <= corr.shrink(s, x=x[:2])[1] <= 1.0
    # equicorr_row: one entry has no correlation, two have one.
    assert np.isnan(corr.equicorr_row([1.0]))
    assert corr.equicorr_row([1.0, 1.0]) == pytest.approx(1.0)
    # equicorr_loglik: R is positive definite on (-1/(n-1), 1) alone.
    row = [0.3, -0.2, 0.5]
    assert np.isnan(corr.equicorr_loglik([0.3], 0.0))
    assert np.isfinite(corr.equicorr_loglik(row[:2], 0.0))
    assert np.isnan(corr.equicorr_loglik(row, -0.5))
    assert np.isfinite(corr.equicorr_loglik(row, -0.5 + 1e-9))
    assert np.isnan(corr.equicorr_loglik(row, 1.0))
    assert np.isfinite(corr.equicorr_loglik(row, 1.0 - 1e-9))
    # fisher_se: an AR(1) product of +-1 is refused, one inside taken.
    for a, b in ((1.0, 1.0), (1.0, -1.0)):
        with pytest.raises(ValueError, match="above -1 and below 1"):
            corr.fisher_se(103, phi_a=a, phi_b=b)
    assert np.isfinite(corr.fisher_se(103, phi_a=0.999, phi_b=0.999))
    assert np.isfinite(corr.fisher_se(103, phi_a=0.999, phi_b=-0.999))


def test_shrink_refuses_a_sample_that_is_not_finite():
    """A NaN in ``x`` made ``gamma`` NaN, which ``gamma <= 0`` and ``min``
    both passed over: the intensity read 0 and the matrix came back
    unshrunk, with no error (review 2026-12-05, IMP-16). A value that is not
    finite, or a sample whose fourth moments are not, is refused."""
    rng = np.random.default_rng(16)
    xs = rng.normal(size=(20, 5)) + rng.normal(size=(20, 1))
    r = np.cov(xs, rowvar=False, bias=True)
    _, alpha = corr.shrink(r, x=xs)
    assert 0.0 < alpha <= 1.0
    for bad in (np.nan, np.inf):
        xn = xs.copy()
        xn[3, 2] = bad
        with pytest.raises(ValueError, match="not finite numbers"):
            corr.shrink(r, x=xn)
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match="fourth moments"),
    ):
        corr.shrink(r, x=xs * 1e160)
