"""``pca`` through the bank: the definitions of CCIPCA and Oja's rule written
out longhand in numpy (no library computes either), the gap test on both
sides of each of its conditions, and what the bank owes every model -- chunk
invariance, a save mid-stream, zero weights, the clock in rows and as a
duration, its refusals and the state's cap. The third-party oracles
(scikit-learn's ``IncrementalPCA`` and ``PCA``, scipy) are in
``tests/test_second_opinion_pca.py``.
"""

from __future__ import annotations

import io
import math

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

INF = float("inf")
CRITICAL = 9.210340371976184  # chi-squared, 2 df, 99th percentile


def stream(n: int, spectrum: list[float], seed: int, weights: bool = False) -> pl.DataFrame:
    """Gaussian rows whose covariance has eigenvalues ``spectrum`` along a
    random basis, a mean near 5, and (with ``weights``) unequal weights with
    one row in ten at 0."""
    rng = np.random.default_rng(seed)
    k = len(spectrum)
    basis = np.linalg.qr(rng.standard_normal((k, k)))[0]
    x = (rng.standard_normal((n, k)) * np.sqrt(spectrum)) @ basis.T + 5.0
    df = pl.DataFrame(x, schema=[f"x{i}" for i in range(k)])
    if weights:
        w = rng.uniform(0.5, 1.5, n)
        w[rng.uniform(size=n) < 0.1] = 0.0
        df = df.with_columns(w=pl.Series(w))
    return df


def spec(k: int, **kw):
    if "lam" not in kw:
        kw.setdefault("half_life", INF)
    return rp.spec.pca("p", features=[f"x{i}" for i in range(k)], **kw)


def run(df: pl.DataFrame, s) -> pl.DataFrame:
    return rp.ModelBank([s]).fit_predict(df).unnest("p")


# --- the definitions, longhand ----------------------------------------------


def longhand(x: np.ndarray, w: np.ndarray, lam: float, q: int, method: str, gain: float = 4.0):
    """The recursion of the module docs, written out from the papers: the
    mean form, ``a = lam W / W'``, ``b = w / W'``, ``d = x - m`` before the
    row; the directions as unit rows and their variances. Returns each row's
    directions and variances *before* the row (what the row reads)."""
    n, k = x.shape
    W = 0.0
    m = np.zeros(k)
    tr = 0.0
    E = np.zeros((q, k))
    L = np.zeros(q)
    seen = []
    for t in range(n):
        seen.append((E.copy(), L.copy()))
        wt = w[t]
        if wt == 0:
            # In no clock: the next row decays as if this one were not there.
            continue
        Wn = lam * W + wt
        if Wn <= 0:
            W = Wn
            continue
        a, b = lam * W / Wn, wt / Wn
        d = x[t] - m
        m = m + b * d
        tr = a * tr + a * b * d @ d
        W = Wn
        ab = a * b
        if a <= 0:
            E[:] = 0.0
            L[:] = 0.0
            continue
        if ab <= 0:
            continue
        old = E.copy()
        floor = (np.finfo(float).eps * k) ** 2 * (d @ d)
        if a * L.sum() <= ab * floor:
            # The history is under the row's rounding: start again from it.
            E[:] = 0.0
            L[:] = 0.0
        if method == "ccipca":
            u = d.copy()
            for i in range(q):
                if L[i] > 0:
                    v = a * L[i] * E[i] + ab * (u @ E[i]) * u
                else:
                    if not u @ u > floor:
                        continue
                    v = ab * math.sqrt(u @ u) * u
                nv = math.sqrt(v @ v)
                E[i] = v / nv
                L[i] = nv
                u = u - (u @ E[i]) * E[i]
        else:  # oja
            eta = gain * b / tr
            for i in range(q):
                if np.any(E[i] != 0):
                    p = E[i] @ d
                    E[i] = E[i] + eta * p * d
                    L[i] = a * L[i] + ab * p * p
            started = 0
            for i in range(q):
                if not np.any(E[i] != 0):
                    continue
                for j in range(i):
                    if np.any(E[j] != 0):
                        E[i] = E[i] - (E[i] @ E[j]) * E[j]
                E[i] = E[i] / math.sqrt(E[i] @ E[i])
                started = i + 1
            if started < q and not np.any(E[started] != 0):
                u = d.copy()
                for j in range(started):
                    u = u - (u @ E[j]) * E[j]
                if u @ u > floor:
                    E[started] = u / math.sqrt(u @ u)
                    L[started] = ab * (u @ u)
        for i in range(q):
            along = E[i] @ old[i]
            if along < 0 or (along == 0 and E[i][np.argmax(np.abs(E[i]))] < 0):
                E[i] = -E[i]
    return seen


@pytest.mark.parametrize("method", ["ccipca", "oja"])
@pytest.mark.parametrize("lam", [1.0, 0.99])
def test_the_stochastic_methods_are_their_definitions(method, lam):
    """Each emitted loading against the recursion written out in numpy, row
    by row, under decay and unequal weights with zeros among them: to
    rounding (largest measured 2.2e-13 over 3,000 rows)."""
    df = stream(3000, [9.0, 4.0, 1.0, 0.5], seed=7, weights=True)
    x = df.select(pl.exclude("w")).to_numpy()
    s = spec(4, method=method, n_components=2, lam=lam, weight="w")
    out = run(df, s)
    seen = longhand(x, df["w"].to_numpy(), lam, 3, method)
    worst = 0.0
    compared = 0
    for t in range(0, 3000, 7):
        E, _ = seen[t]
        for j in range(2):
            got = [out[f"pc{j}_loading_x{i}"][t] for i in range(4)]
            if got[0] is None:
                continue
            worst = max(worst, float(np.max(np.abs(np.array(got) - E[j]))))
            compared += 1
    assert compared > 500
    assert worst < 1e-10, worst


def exact_gate(x: np.ndarray):
    """What each row of ``x`` reads, by numpy: the eigenvalues and vectors of
    the covariance of the rows before it (``eigh``, largest first), and each
    vector's fourth moment ``F``, carried through the turn of the vectors as
    ``sqrt(F_j') = sum_i (e_j' . e_i)^2 sqrt(F_i)`` and then stepped by the
    row, ``F' = a F + a b (e_j' . d)^4``."""
    k = x.shape[1]
    vals, vecs, fourth = np.zeros(k), np.zeros((k, k)), np.zeros(k)
    for t in range(len(x)):
        yield t, vals, vecs, fourth
        if t == 0:
            continue
        lo_hi, columns = np.linalg.eigh(np.cov(x[: t + 1].T, bias=True))
        new = columns[:, ::-1].T
        d = x[t] - x[:t].mean(axis=0)
        root = (new @ vecs.T) ** 2 @ np.sqrt(fourth)
        b = 1.0 / (t + 1)
        fourth = (1 - b) * root**2 + (1 - b) * b * (new @ d) ** 4
        vals, vecs = lo_hi[::-1], new


@pytest.mark.parametrize("law", ["uniform", "normal", "t4"])
def test_a_direction_is_written_where_the_gap_passes_both_its_tests(law):
    """The two sides of each condition, on three columns and three components
    (every direction kept, so the incremental SVD is the covariance's own
    decomposition): a direction and its score are written exactly where, for
    each neighbor, ``(n - 1) ln(((l + m)/2)^2 / (l m))`` and the gap's ``n g^2
    / V``, ``V = F_l + F_m - (2/3) sqrt(F_l F_m) - g^2``, both pass 9.21. The
    variance and the share are written from ``n > j + 1`` whatever the gap.
    The ratio alone withholds some rows of light tails, whose gap has a small
    error, and the gap's error alone some of heavy ones."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((500, 3))
    if law == "uniform":
        x = rng.uniform(-math.sqrt(3), math.sqrt(3), (500, 3))
    elif law == "t4":
        x /= np.sqrt(rng.chisquare(4, 500) / 4)[:, None]
    x = x * [1.7, 1.3, 1.0]
    out = run(pl.DataFrame(x, schema=["x0", "x1", "x2"]), spec(3, n_components=3))
    written = ratio_alone = error_alone = 0
    for n, vals, vecs, fourth in exact_gate(x):
        if n < 5:  # three directions need four rows to have a variance each
            continue
        ratio, error = [], []
        for i in range(2):
            (la, m), (fl, fm) = vals[i : i + 2], fourth[i : i + 2]
            g = la - m
            ratio.append((n - 1) * math.log(((la + m) / 2) ** 2 / (la * m)))
            error.append(n * g**2 / (fl + fm - 2 / 3 * math.sqrt(fl * fm) - g**2))
        for j in range(3):
            assert out[f"pc{j}_var"][n] == pytest.approx(vals[j] * n / (n - 1), rel=1e-9)
            assert out[f"pc{j}_share"][n] == pytest.approx(vals[j] / vals.sum(), rel=1e-9)
            pairs = [i for i in (j - 1, j) if 0 <= i < 2]
            by_ratio = all(ratio[i] > CRITICAL for i in pairs)
            by_error = all(error[i] > CRITICAL for i in pairs)
            row = [out[f"pc{j}_loading_x{i}"][n] for i in range(3)] + [out[f"pc{j}_score"][n]]
            if by_ratio and by_error:
                assert abs(np.array(row[:3], dtype=float) @ vecs[j]) == pytest.approx(1, abs=1e-9)
                assert row[3] is not None
                written += 1
            else:
                assert row == [None] * 4, (n, j)
                ratio_alone += by_error
                error_alone += by_ratio
    assert written > 100, written
    assert ratio_alone > 0 or law != "uniform"
    assert error_alone > 0 or law != "t4"


def test_a_tie_withholds_the_directions_and_not_the_variances():
    """Two columns of one spread, independent: their directions are tied and
    are not told apart, where the third's, of a larger spread, is written.
    All three variances and shares are."""
    df = stream(3000, [9.0, 1.0, 1.0], seed=11)
    out = run(df, spec(3, n_components=3))
    late = out.slice(1000)
    for c in ("loading_x0", "loading_x2", "score"):
        assert late[f"pc0_{c}"].null_count() == 0
        assert late[f"pc1_{c}"].null_count() > 1900
        assert late[f"pc2_{c}"].null_count() > 1900
    assert (late["withheld_reason"] == "not_separated").sum() > 1900
    for j, want in enumerate([9.0, 1.0, 1.0]):
        # Six standard errors of a variance on 1,000 normal rows.
        var = late[f"pc{j}_var"]
        assert var.null_count() == 0
        assert (var - want).abs().max() < 6 * want * math.sqrt(2 / 1000), j
        assert (late[f"pc{j}_share"] - want / 11).abs().max() < 0.05, j


@pytest.mark.parametrize("method", ["svd", "ccipca", "oja"])
@pytest.mark.parametrize("size", [1e2, 1e5, 1e9, 1e15, 1e60])
def test_one_row_makes_no_direction(size, method):
    """Isotropic rows and one far row at an angle to every axis: its own
    direction, which holds nearly all the variance, is written on none of the
    1,500 rows after it, at any size. Released 2.2.0 wrote it."""
    rng = np.random.default_rng(907)
    x = rng.standard_normal((1700, 5))
    x[200] = size * np.array([0.5, -0.1, 0.7, 0.3, 0.4])
    far = x[200] / np.linalg.norm(x[200])
    out = run(
        pl.DataFrame(x, schema=[f"x{i}" for i in range(5)]),
        spec(5, n_components=2, method=method, half_life=100.0),
    ).slice(201)
    for j in range(2):
        e = out.select([f"pc{j}_loading_x{i}" for i in range(5)]).drop_nulls().to_numpy()
        assert (np.abs(e @ far) < 0.9).all(), (j, len(e))


# --- what the bank owes every model ------------------------------------------

KINDS = [
    {"method": "svd"},
    {"method": "ccipca"},
    {"method": "oja", "learning_rate": 1.5},
    {"method": "svd", "n_components": 4},
]


@pytest.mark.parametrize("kw", KINDS)
def test_chunk_invariance(kw):
    df = stream(600, [9.0, 4.0, 1.0, 0.5], seed=5, weights=True).with_columns(
        g=pl.Series([i % 2 for i in range(600)])
    )
    s = spec(4, group="g", weight="w", half_life=50.0, **kw)
    one = rp.ModelBank([s]).fit_predict(df)
    for size in (1, 7, 97):
        bank = rp.ModelBank([s])
        many = pl.concat([bank.fit_predict(df.slice(i, size)) for i in range(0, 600, size)])
        assert one.equals(many, null_equal=True), size


@pytest.mark.parametrize("kw", KINDS)
def test_a_save_goes_on_to_the_bit(kw):
    df = stream(500, [9.0, 4.0, 1.0, 0.5], seed=6, weights=True)
    s = spec(4, weight="w", half_life=40.0, **kw)
    for cut in (1, 3, 250, 499):
        a = rp.ModelBank([s])
        a.fit_predict(df.slice(0, cut))
        buf = io.BytesIO()
        a.save(buf)
        b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
        rest = df.slice(cut)
        assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut


@pytest.mark.parametrize("kw", KINDS)
def test_a_zero_weight_row_counts_in_no_clock(kw):
    """The rows of weight above 0 read the same with and without the rows
    of weight 0 between them, to the bit, on a numeric clock with gaps; the
    zero-weight rows are still read."""
    df = stream(400, [9.0, 4.0, 1.0, 0.5], seed=8, weights=True).with_columns(
        t=pl.Series(np.cumsum(np.where(np.arange(400) % 13 == 5, 4.0, 1.0)))
    )
    s = spec(4, weight="w", clock="t", gap_cap=10.0, half_life=30.0, **kw)
    full = run(df, s)
    kept = run(df.filter(pl.col("w") > 0), s)
    assert full.filter(pl.col("w") > 0).equals(kept, null_equal=True)
    zero = full.filter(pl.col("w") == 0)
    assert zero["pc0_score"].null_count() < len(zero)


def test_a_weight_scales_nothing_but_the_weight():
    """Every weight doubled moves no component, share or score: a weight
    is relative. ``weight_sum`` doubles."""
    df = stream(400, [9.0, 4.0, 1.0], seed=9, weights=True)
    s = spec(3, weight="w", half_life=30.0)
    a = run(df, s)
    b = run(df.with_columns(pl.col("w") * 2.0), s)
    for c in a.columns:
        if not c.startswith("pc"):
            continue
        if a[c].dtype == pl.Float64:
            diff = (a[c] - b[c]).abs().max()
            assert diff is None or diff <= 1e-12, c
    assert np.allclose(b["weight_sum"].to_numpy(), 2 * a["weight_sum"].to_numpy())


def test_the_half_life_is_rows_or_a_duration():
    """On a temporal clock a duration half-life reads the same components
    as the same number of units on a numeric clock of the same steps."""
    df = stream(300, [9.0, 4.0, 1.0], seed=12)
    secs = np.cumsum(np.where(np.arange(300) % 17 == 3, 5, 1)).astype(np.int64)
    num = df.with_columns(t=pl.Series(secs.astype(float)))
    tem = df.with_columns(t=pl.Series(secs * 1_000_000).cast(pl.Datetime("us")))
    a = run(num, spec(3, clock="t", gap_cap=10.0, half_life=20.0))
    b = run(tem, spec(3, clock="t", gap_cap="10s", half_life="20s"))
    for c in a.columns:
        if c.startswith("pc"):
            diff = (a[c] - b[c]).abs().max()
            assert diff is None or diff <= 1e-12, c


def test_scores_are_read_before_the_row():
    """A row's score is its deviation from the mean before it, along the
    loadings before it: the row's own value moves neither."""
    df = stream(300, [9.0, 1.0, 0.25], seed=13)
    out = run(df, spec(3))
    x = df.to_numpy()
    for t in (50, 150, 299):
        m = x[:t].mean(axis=0)
        e = np.array([out[f"pc0_loading_x{i}"][t] for i in range(3)])
        assert abs(out["pc0_score"][t] - e @ (x[t] - m)) <= 1e-9


def test_the_signs_keep_their_side():
    """A loading never flips: each row's is within 90 degrees of the row
    before's."""
    df = stream(2000, [9.0, 4.0, 1.0], seed=14)
    for method in ("svd", "ccipca", "oja"):
        out = run(df, spec(3, method=method, half_life=50.0))
        e = out.select([f"pc0_loading_x{i}" for i in range(3)]).drop_nulls().to_numpy()
        assert (np.einsum("ij,ij->i", e[1:], e[:-1]) >= 0).all(), method


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"n_components": 0}, "at least 1"),
        ({"n_components": 4}, "at most the number of features"),
        ({"method": "nope"}, "method must be"),
        ({"learning_rate": 1.0}, "takes no rate"),
        ({"method": "oja", "learning_rate": -1.0}, "above 0"),
        ({"max_state_bytes": 0}, "above 0"),
        ({"max_state_bytes": 100}, "past max_state_bytes"),
        ({"emit_sigma": True}, "emit_sigma"),
    ],
)
def test_refusals(kw, says):
    with pytest.raises(Exception, match=says):
        rp.ModelBank([spec(3, **kw)])


def test_targets_are_refused():
    with pytest.raises(TypeError, match="takes no targets"):
        rp.spec.pca("p", features=["x0"], targets=["x0"])


def test_the_state_is_held_to_its_cap_at_the_call():
    """``8 (2 + 3k + q k + 2q)`` bytes: 2,000 features and 12 components (13
    kept) fit the default 256 KB; 13 components do not, until the cap is
    raised."""
    cols = [f"c{i}" for i in range(2000)]

    def build(**kw):
        return rp.ModelBank([rp.spec.pca("p", features=cols, half_life=INF, **kw)])

    build(n_components=12)
    with pytest.raises(Exception, match="272240 bytes"):
        build(n_components=13)
    build(n_components=13, max_state_bytes=300_000)


def test_names_match_the_realized_struct():
    df = stream(50, [9.0, 4.0, 1.0], seed=1)
    s = spec(3, n_components=2)
    out = rp.ModelBank([s]).fit_predict(df)
    assert [f.name for f in out.schema["p"].fields] == rp.spec.output_fields(s)


@pytest.mark.parametrize("method", ["ccipca", "svd"])
@pytest.mark.parametrize("e", [256, 260, 328])
def test_pca_reads_rows_past_the_square_of_the_doubles(e: int, method: str):
    """Rows ``2^e`` times others, up to about ``3e99``, inside the input
    bound: the same stream in other units, so the same components with
    variances ``4^e`` times, withheld on the same rows. CCIPCA's update is a
    variance times a unit vector, whose squared norm passes the largest
    double from variances of about ``1e154``, and every component was null
    (``not_separated``). The gap test keeps its fourth moments at a power
    of two, so it reads the same here as on the plain stream."""
    rng = np.random.default_rng(0)
    x = rng.standard_t(6, size=(200, 3)) * np.array([3.0, 1.0, 0.3])

    def run(scale: float) -> pl.DataFrame:
        spec = rp.spec.pca("p", features=["a", "b", "c"], half_life=40.0, method=method)
        df = pl.DataFrame(x * scale, schema=["a", "b", "c"])
        return rp.ModelBank([spec]).fit_predict(df)["p"].struct.unnest()

    plain, far = run(1.0), run(2.0**e)
    assert plain["withheld_reason"].to_list() == far["withheld_reason"].to_list()
    read = plain["withheld_reason"].is_null().to_numpy()
    assert read.sum() > 100
    plain, far = plain.filter(read), far.filter(read)
    for c in plain.columns:
        if c.endswith("_var"):
            want, got = plain[c].to_numpy(), far[c].to_numpy() / 4.0**e
            assert np.allclose(got, want, rtol=1e-12, atol=0, equal_nan=True), c
        elif "loading" in c:
            assert np.allclose(
                far[c].to_numpy(), plain[c].to_numpy(), rtol=0, atol=1e-12, equal_nan=True
            ), c
