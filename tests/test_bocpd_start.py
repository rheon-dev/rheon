"""The prior ``bocpd``'s first rows set: which of their values count in it
(``warm_outlier_threshold``), how far the full covariance's correlations are
shrunk, and how many rows that prior counts as.

The prior is read from the saved state and held to the definition in the
docstring, with its parts from libraries: scikit-learn's Ledoit and Wolf
intensity, numpy's weighted covariance and median, scipy's Student's t. What
the model then does with that prior is held to
``bayesian_changepoint_detection`` at one feature and to the recursion on
scipy's ``multivariate_t`` at more. The rest is the plumbing: chunks, a save
inside the warm-up, groups, the clocks, weights, and a break after a wild
first row.
"""

from __future__ import annotations

import json
import math
from typing import Any

import bayesian_changepoint_detection.online_changepoint_detection as bcd
import numpy as np
import polars as pl
import pytest
from scipy.stats import kurtosis, multivariate_t, norm
from scipy.stats import t as student_t
from sklearn.covariance import ledoit_wolf_shrinkage

import data
from rheon import polars as rp

TIER = "essential"

C = 4.0


def spec(d: int, **kw: Any) -> dict[str, Any]:
    return rp.spec.bocpd("b", features=[f"x{i}" for i in range(d)], **kw)


def frame(x: np.ndarray, **extra: Any) -> pl.DataFrame:
    return pl.DataFrame({f"x{i}": x[:, i] for i in range(x.shape[1])} | extra)


def run(x: np.ndarray, *, cols: dict[str, Any] | None = None, **kw: Any) -> pl.DataFrame:
    bank = rp.ModelBank([spec(x.shape[1], **kw)])
    return bank.fit_predict(frame(x, **(cols or {})))["b"].struct.unnest()


def model_of(bank: rp.ModelBank) -> dict[str, Any]:
    return json.loads(bank.write_json())["states"][0][0][1]["models"][0]["model"]["Bocpd"]


def prior_of(x: np.ndarray, *, cols: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    """The prior the first rows set, and how many rows were held for it."""
    d = x.shape[1]
    bank = rp.ModelBank([spec(d, **kw)])
    df = frame(x, **(cols or {}))
    for t in range(len(df)):
        bank.fit_predict(df.slice(t, 1))
        prior = model_of(bank).get("data_prior")
        if prior is not None:
            return {
                "n": t + 1,
                "mean": np.array(prior["mean"]),
                "scale": np.array(prior["scale"]).reshape(d, d),
                "nu0": prior.get("nu0"),
            }
    raise AssertionError("the warm-up did not end")


# --- The definition ----------------------------------------------------------


def limit(c: float, nu: float) -> float:
    r = (8 * nu + 3) / (8 * nu + 1)
    return math.sqrt(nu * (math.exp(c * c * r * r / nu) - 1))


def kept(x: np.ndarray, w: np.ndarray, c: float = C) -> np.ndarray:
    """Which of one feature's values count, by the docstring's rule."""
    half, out = w.sum() / 2, np.ones(len(x), dtype=bool)
    if not np.isfinite(c):
        return out
    near = lambda a, b: abs(a - b) <= 2.0**-26 * max(abs(a), abs(b))  # noqa: E731
    at = np.argsort(x, kind="stable")
    held = 0.0
    for k, i in enumerate(at):
        held = held + w[i] if k and near(x[i], x[at[k - 1]]) else w[i]
        if held > half:
            return out
    low = np.quantile(x, 0.5, method="inverted_cdf", weights=w)
    even = w[x <= low].sum() == half
    middle = (low + x[x > low].min()) / 2 if even else low
    order = np.argsort(np.abs(x - middle), kind="stable")
    for k, i in enumerate(order):
        core = order[:k]
        if w[core].sum() <= half:
            continue
        m = np.average(x[core], weights=w[core])
        v = float(np.cov(x[core], aweights=w[core]))
        n = w[core].sum() ** 2 / (w[core] ** 2).sum()
        if v > 0 and abs(x[i] - m) > limit(c, n - 1) * math.sqrt(v * (1 + 1 / n)):
            out[order[k:]] = False
            break
    return out


def intensity(z: np.ndarray, w: np.ndarray) -> float:
    """Ledoit and Wolf's for a diagonal target, from scikit-learn's for a
    scaled identity. On standardised rows that one is the same quotient but
    for the diagonal's own fourth moments, which scipy's kurtosis takes out.
    Whole weights are rows repeated; the intensity goes as one over the count
    of rows, which is Kish's here. Each row stands a thousand times more, so
    that scikit-learn's own clip at 1 never hides the quotient."""
    rows = np.repeat(z, 1000 * w.astype(int), axis=0)
    n, d = rows.shape
    rows = (rows - rows.mean(0)) / rows.std(0)
    r = np.corrcoef(rows, rowvar=False)
    delta = (r[~np.eye(d, dtype=bool)] ** 2).sum() / d
    theirs = ledoit_wolf_shrinkage(rows, assume_centered=True)
    assert theirs < 1
    beta = theirs * delta - (kurtosis(rows, fisher=False) - 1).sum() / (d * n)
    kish = w.sum() ** 2 / (w**2).sum()
    return min(max(beta * n / kish, 0.0), delta) / delta


def defined(x: np.ndarray, w: np.ndarray, full: bool, c: float = C, nu0: float | None = None):
    """The prior of the rows ``x``: its mean, its scale matrix, its count."""
    d = x.shape[1]
    k = np.column_stack([kept(x[:, j], w, c) for j in range(d)])
    mean = np.array([np.average(x[k[:, j], j], weights=w[k[:, j]]) for j in range(d)])
    var = np.array([float(np.cov(x[k[:, j], j], aweights=w[k[:, j]])) for j in range(d)])
    if not full:
        return mean, np.diag(var), None, k
    nu0 = d + 1 + (d + 1) / 2 if nu0 is None else nu0
    whole = k.all(1)
    r = np.corrcoef(np.repeat(x[whole], w[whole].astype(int), axis=0), rowvar=False)
    s = (1 - intensity(x[whole], w[whole])) * r * np.sqrt(np.outer(var, var))
    np.fill_diagonal(s, var)
    return mean, (nu0 - d - 1) * s, nu0, k


def correlated(seed: int, n: int, d: int, rho: float = 0.6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return math.sqrt(rho) * rng.standard_normal((n, 1)) + math.sqrt(1 - rho) * rng.standard_normal(
        (n, d)
    )


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("d", [2, 3, 5])
def test_the_prior_is_the_definitions(d, full, weighted):
    """Over forty starts, some with far values: the means, the scale and the
    degrees of freedom, and the far values are among those left out."""
    kw: dict[str, Any] = {"covariance_type": "full"} if full else {}
    left_out = 0
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed)
        x = correlated(seed, 60, d) * 10.0 ** np.arange(d) + 3.0
        far = rng.choice(9, seed % 3, replace=False)
        x[far, rng.integers(0, d, len(far))] += 1e6
        w = rng.choice([1.0, 2.0, 3.0], 60) if weighted else np.ones(60)
        got = prior_of(x, cols={"w": w}, weight="w", **kw)
        n = got["n"]
        mean, scale, nu0, k = defined(x[:n], w[:n], full)
        np.testing.assert_allclose(got["mean"], mean, rtol=1e-11, err_msg=str(seed))
        sd = np.sqrt(np.diag(scale))
        np.testing.assert_allclose(
            got["scale"] / np.outer(sd, sd), scale / np.outer(sd, sd), atol=1e-11, err_msg=str(seed)
        )
        assert got["nu0"] == nu0
        assert not k[far].all(1).any()
        left_out += (~k).sum()
    assert left_out >= 39


def test_the_warm_up_ends_when_the_kept_values_set_the_spread():
    """Nine rows, and one more for each value a feature leaves out."""
    x = np.random.default_rng(5).standard_normal((60, 3))
    assert prior_of(x)["n"] == 9
    x[2, 0] = 1e6
    assert prior_of(x)["n"] == 10
    x[4, 1] = -1e6
    assert prior_of(x)["n"] == 10, "another feature's own"
    x[6, 0] = 1e9
    assert prior_of(x)["n"] == 11
    assert prior_of(x, warm_outlier_threshold=math.inf)["n"] == 9
    assert prior_of(x, warm_rows=9)["n"] == 9, "a count given is the count held"
    assert prior_of(x, warm_rows=9)["scale"].max() < 10


def test_the_limit_is_the_normal_quantile_by_students_t():
    """``q(c, nu)`` is passed by a Student's t as often as ``c`` is by a
    normal value, within 3% of itself from eight degrees of freedom."""
    for nu in (8, 16, 40):
        assert limit(C, nu) == pytest.approx(student_t.isf(norm.sf(C), nu), rel=0.03)


# --- What the model does with it ----------------------------------------------


def test_one_feature_is_the_packages_posterior_from_that_prior():
    """A wild value in the third row, a break at 200: the log predictives and
    the modal run are the package's, its ``StudentT`` begun at the prior the
    model saved."""
    x = np.random.default_rng(3).standard_normal(400)
    x[200:] += 3.0
    x[2] = 1e4
    kw = {"prior_level": "fixed", "mean_precision_prior": 0.5, "prune_below": 0.0}
    got = prior_of(x[:, None], **kw)
    assert got["scale"][0, 0] < 10
    out = run(x[:, None], hazard_rows=250.0, **kw)
    theirs = bcd.StudentT(1.5, got["scale"][0, 0] / 2, 0.5, got["mean"][0])
    h = 1 / 250.0
    joint, modes, score = np.array([1.0]), [], []
    for v in x:
        modes.append(int(np.argmax(joint)))
        p = theirs.pdf(v)
        score.append(math.log(joint @ p))
        joint = np.append((joint * p).sum() * h, joint * p * (1 - h))
        joint /= joint.sum()
        theirs.update_theta(v)
    n = got["n"]
    np.testing.assert_allclose(out["loglik"][n:], score[n:], atol=1e-9)
    assert out["run_mode"][n:].to_list() == modes[n:]
    assert 400 - modes[-1] in range(198, 204)


@pytest.mark.parametrize("d", [3, 8])
def test_the_full_model_is_the_recursion_on_scipys_t(d):
    x = correlated(d, 160, d)
    x[90:] *= 0.4
    x[3, 0] = 1e4
    kw = {"covariance_type": "full", "prior_level": "fixed", "prune_below": 0.0}
    got = prior_of(x, **kw)
    out = run(x, hazard_rows=100.0, mean_precision_prior=0.5, **kw)
    h, k0, nu0, mu0, psi0 = 0.01, 0.5, got["nu0"], got["mean"], got["scale"]
    runs, joint, score, modes = [(k0, nu0, mu0, psi0)], np.array([1.0]), [], []
    for row in x:
        p = np.array(
            [
                multivariate_t(m, s * (k + 1) / (k * (nu - d + 1)), nu - d + 1).pdf(row)
                for k, nu, m, s in runs
            ]
        )
        modes.append(int(np.argmax(joint)))
        score.append(math.log(joint @ p))
        joint = np.append((joint * p).sum() * h, joint * p * (1 - h))
        joint /= joint.sum()
        grown = [
            (k + 1, nu + 1, (k * m + row) / (k + 1), s + k / (k + 1) * np.outer(row - m, row - m))
            for k, nu, m, s in runs
        ]
        runs = [(k0, nu0, mu0, psi0), *grown]
    n = got["n"]
    np.testing.assert_allclose(out["loglik"][n:], score[n:], atol=1e-8)
    assert out["run_mode"][n:].to_list() == modes[n:]


def test_a_covariance_given_is_the_priors_mean_and_the_old_default_written_out_the_old_model():
    """Given alone it counts as ``(d + 1)/2`` rows; with ``d + 2`` beside it,
    it is the scale itself, as every release to 2.4.0 had it."""
    x = correlated(1, 200, 3)
    p = np.cov(x, rowvar=False)
    given = lambda s, **kw: run(  # noqa: E731
        x, covariance_type="full", covariance_prior=s.ravel().tolist(), **kw
    )
    alone = given(p)
    assert alone.equals(given(2.0 * p, degrees_of_freedom_prior=6.0))
    assert not alone.equals(given(p, degrees_of_freedom_prior=5.0))


def test_more_degrees_of_freedom_keep_the_priors_mean():
    """The first rows' covariance is the prior's mean at any count, where 2.4.0
    divided it by the count."""
    x = correlated(2, 60, 3)
    base = prior_of(x, covariance_type="full")
    for nu0 in (4.5, 6.0, 40.0):
        got = prior_of(x, covariance_type="full", degrees_of_freedom_prior=nu0)
        assert got["nu0"] == nu0
        np.testing.assert_allclose(got["scale"] / (nu0 - 4), base["scale"] / 2, rtol=1e-14)


# --- Streams ------------------------------------------------------------------


FORMS: dict[str, dict[str, Any]] = {"diag": {}, "full": {"covariance_type": "full"}}


def wild(seed: int, d: int = 3, n: int = 120) -> np.ndarray:
    x = correlated(seed, n, d)
    x[[1, 5, 6], [0, 1, 0]] = [1e3, -1e5, 1e4]
    return x


@pytest.mark.parametrize("form", FORMS)
def test_chunks_and_a_save_at_any_row_of_the_warm_up(form):
    """One chunk, a row at a time, and a bank saved and loaded after each of
    the first twenty rows, over two groups, give the same bytes."""
    a, b = wild(1), wild(2)
    df = pl.concat([frame(a, g=["a"] * 120), frame(b, g=["b"] * 120)])
    df = df[np.argsort(np.tile(np.arange(120), 2), kind="stable").tolist()]
    s = spec(3, group="g", **FORMS[form])
    want = rp.ModelBank([s]).fit_predict(df)
    bank = rp.ModelBank([s])
    assert pl.concat([bank.fit_predict(c) for c in df.iter_slices(1)]).equals(want)
    for cut in range(1, 41):
        bank = rp.ModelBank([s])
        first = bank.fit_predict(df[:cut])
        later = rp.ModelBank.load_bytes(bank.save_bytes(), [s]).fit_predict(df[cut:])
        assert pl.concat([first, later]).equals(want), cut
    for g, x in (("a", a), ("b", b)):
        alone = run(x, **FORMS[form])
        assert want.filter(df["g"] == g)["b"].struct.unnest().equals(alone), g


@pytest.mark.parametrize("form", FORMS)
def test_late_labels_and_weights_of_zero_leave_the_prior_alone(form):
    """The prior is of the learned rows: under ``embargo`` and ``label_clock``
    it is the one of the same rows in time, and a row of no weight is not
    among them, however wild."""
    x, t = wild(3), np.arange(120.0)
    base = prior_of(x, **FORMS[form])
    clocked = {"clock": "t", "gap_cap": 50.0, **FORMS[form]}
    late = prior_of(x, cols={"t": t}, embargo=4.5, **clocked)
    stamped = prior_of(x, cols={"t": t, "k": t + 4.5}, label_clock="k", **clocked)
    at = np.insert(np.arange(120), 4, [0, 0])
    w = np.insert(np.ones(120), 4, [0.0, 0.0])
    with_empty = np.where((w == 0)[:, None], 1e12, x[at])
    empty = prior_of(with_empty, cols={"w": w}, weight="w", **FORMS[form])
    assert (late["n"], stamped["n"], empty["n"]) == (base["n"] + 5, base["n"] + 5, base["n"] + 2)
    for other in (late, stamped, empty):
        assert other["mean"].tolist() == base["mean"].tolist()
        assert other["scale"].tolist() == base["scale"].tolist()


@pytest.mark.parametrize("form", FORMS)
def test_a_span_given_holds_its_rows_and_leaves_the_far_ones_out(form):
    x, t = wild(4), np.arange(120.0)
    kw = {"clock": "t", "gap_cap": 50.0, "warm_span": 14.0, **FORMS[form]}
    got = prior_of(x, cols={"t": t}, **kw)
    assert got["n"] == 15
    mean, scale, nu0, _ = defined(x[:15], np.ones(15), form == "full")
    np.testing.assert_allclose(got["mean"], mean, rtol=1e-11)
    np.testing.assert_allclose(got["scale"], scale, atol=1e-11)
    assert got["nu0"] == nu0
    everything = prior_of(x, cols={"t": t}, warm_outlier_threshold=math.inf, **kw)
    assert everything["n"] == 15 and everything["scale"][0, 0] > 1e4


def test_with_nothing_left_out_the_diagonal_model_is_the_one_without_the_threshold():
    """To the bit, over thirty streams of normal rows; the few whose start
    does leave a value out differ."""
    same = [
        run(x).equals(run(x, warm_outlier_threshold=math.inf))
        for x in (np.random.default_rng(s).standard_normal((60, 2)) for s in range(30))
    ]
    expected = [
        bool(kept(x[:9, 0], np.ones(9)).all() and kept(x[:9, 1], np.ones(9)).all())
        for x in (np.random.default_rng(s).standard_normal((60, 2)) for s in range(30))
    ]
    assert same == expected and sum(same) >= 27


@pytest.mark.parametrize("form", FORMS)
def test_a_wild_first_row_hides_no_later_break(form):
    """A level three standard deviations up at row 100, after one value a
    thousand out in the third row: dated within three rows, sixty rows on.
    With every value counted the one regime goes on."""
    for seed in range(6):
        x = np.random.default_rng(seed).standard_normal((160, 3))
        x[2, 0] = 1e3
        x[100:, 0] += 3.0
        on = run(x, **FORMS[form])["run_mode"][-1]
        off = run(x, warm_outlier_threshold=math.inf, **FORMS[form])["run_mode"][-1]
        assert abs(159 - on - 100) <= 3, (seed, on)
        assert off > 140, (seed, off)


@pytest.mark.parametrize("bad", [1.0, 0.5, 0.0, -4.0, math.nan])
def test_a_threshold_at_or_below_one_is_refused(bad):
    with pytest.raises(ValueError, match="warm_outlier_threshold"):
        rp.ModelBank([spec(2, warm_outlier_threshold=bad)])
    rp.ModelBank([spec(2, warm_outlier_threshold=1.0000001)])


@pytest.mark.parametrize("name", ["covariance_prior", "obs_var"])
def test_a_threshold_beside_a_spread_given_is_refused(name):
    kw = {name: [1.0, 1.0] if name == "obs_var" else [1.0]}
    for c in (4.0, math.inf):
        with pytest.raises(ValueError, match=f"warm_outlier_threshold cannot be used with {name}"):
            rp.ModelBank([spec(2, warm_outlier_threshold=c, **kw)])
    rp.ModelBank([spec(2, **kw)])


# --- Known outliers ------------------------------------------------------------


def test_the_planted_outliers_of_hbk_are_left_out():
    """The first 14 rows of ``robustbase``'s ``hbk`` were planted far out. In any
    order of the rows, the prior of ``X2`` and ``X3`` is the other rows' own, to
    the rounding, while fewer than half of the first nine are planted: a
    median has no more to give. ``X1``'s stand nearer, at 9 to 12 where the
    others run from 0 to 3.4, and at nine rows some are within the limit."""
    x = data.rdataset_or_skip("robustbase", "hbk").select("X2", "X3").to_numpy().astype(float)
    met = beyond = 0
    for seed in range(40):
        order = np.random.default_rng(seed).permutation(len(x))
        if (order[:9] < 14).sum() > 4:
            beyond += 1
            continue
        prior = prior_of(x[order])
        held = order[: prior["n"]]
        good = x[held[held >= 14]]
        met += len(good) < len(held)
        np.testing.assert_allclose(prior["mean"], good.mean(axis=0), rtol=1e-12)
        variance = prior["scale"].diagonal()
        np.testing.assert_allclose(variance, good.var(axis=0, ddof=1), rtol=1e-12)
    assert met >= 30, met
    assert beyond <= 3, beyond
