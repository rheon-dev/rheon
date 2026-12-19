"""`glm`'s probit and complementary log-log links, and its negative binomial
and inverse Gaussian families (docs/PLAN.md task 805).

The oracle is statsmodels' ``GLM`` with the family and link of the same
name, the rows at their decayed weights ``0.5 ** (age / half_life)`` as
``var_weights``: a refit of every row lands on its fit at no decay and under
decay (Fisher scoring converges linearly at a link that is not the
family's canonical one, so both stop a little short of the optimum, about
1e-9 of a standard error apart), and the one-pass fit after the default
refit lands within the 0.25 standard errors the canonical links are held to.
Each pair the model refuses is checked against statsmodels: every pair
statsmodels does not offer, or warns is not valid for its family (outside
its ``safe_links``), is refused, but for the Gamma's canonical ``1/mu``,
which the model takes under its domain guard.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from scipy.stats import norm

from rheon import polars as rp

TIER = "essential"

L = sm.families.links
ALPHA = 0.5


def stream(case: str, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """An intercept and two standard normal features, and a target of the
    case's family drawn at its mean ``g^-1(x'b)``."""
    rng = np.random.default_rng([805, seed, n, len(case)])
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    if case in ("probit", "cloglog"):
        eta = X @ np.array([-0.3, 0.7, -0.4])
        mu = norm.cdf(eta) if case == "probit" else 1.0 - np.exp(-np.exp(eta))
        y = (rng.uniform(size=n) < mu).astype(float)
    elif case == "negative_binomial":
        mu = np.exp(X @ np.array([0.8, 0.4, -0.3]))
        y = rng.negative_binomial(1.0 / ALPHA, 1.0 / (1.0 + ALPHA * mu)).astype(float)
    elif case == "inverse_gaussian":
        y = rng.wald(np.exp(X @ np.array([0.3, 0.2, -0.1])), 4.0)
    else:
        # The inverse Gaussian at its canonical link, `mu = eta^(-1/2)`.
        y = rng.wald((X @ np.array([1.0, 0.05, -0.05])) ** -0.5, 4.0)
    return X, y


#: Each case's spec keywords and statsmodels family.
CASES: dict[str, tuple[dict, sm.families.Family]] = {
    "probit": (dict(family="binomial", link="probit"), sm.families.Binomial(L.Probit())),
    "cloglog": (dict(family="binomial", link="cloglog"), sm.families.Binomial(L.CLogLog())),
    "negative_binomial": (
        dict(family="negative_binomial", alpha=ALPHA),
        sm.families.NegativeBinomial(alpha=ALPHA),
    ),
    "inverse_gaussian": (dict(family="inverse_gaussian"), sm.families.InverseGaussian(L.Log())),
    "inverse_gaussian_power": (
        dict(family="inverse_gaussian", link="power"),
        sm.families.InverseGaussian(L.InverseSquared()),
    ),
}


def fit(case: str, X: np.ndarray, y: np.ndarray, **kw: object) -> np.ndarray:
    words, _ = CASES[case]
    s = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x1", "x2"],
        # The penalty the oracle leaves out at a ridge of 1e-10.
        standardize=None,
        **words,
        **kw,
    )
    bank = rp.ModelBank([s])
    bank.fit(pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y}))
    return np.array([r["coef"] for r in bank.coef().iter_rows(named=True)], dtype=float)


def oracle(case: str, X: np.ndarray, y: np.ndarray, half_life: float):
    n = len(y)
    v = np.ones(n) if np.isinf(half_life) else 0.5 ** ((n - 1 - np.arange(n)) / half_life)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.GLM(y, X, family=CASES[case][1], var_weights=v).fit(tol=1e-13, maxiter=500)


@pytest.mark.parametrize("half_life", [float("inf"), 500.0])
@pytest.mark.parametrize("case", list(CASES))
def test_a_refit_of_every_row_is_statsmodels_fit(case, half_life):
    """Within 1e-7 of statsmodels' standard errors (measured: at most 4e-9,
    the probit's, and 4e-12 at the inverse Gaussian's links, where Fisher
    scoring is Newton's method)."""
    n = 2000
    X, y = stream(case, n)
    got = fit(case, X, y, half_life=half_life, ridge=1e-10, refit_rows=n)
    f = oracle(case, X, y, half_life)
    gap = float(np.max(np.abs(got - f.params) / f.bse))
    assert gap < 1e-7, (gap, got, f.params)


@pytest.mark.parametrize("half_life", [float("inf"), 500.0])
@pytest.mark.parametrize("case", list(CASES))
def test_the_one_pass_fit_lands_on_statsmodels_fit(case, half_life):
    """At the defaults, within 0.25 of statsmodels' standard errors
    (measured: at most 0.10)."""
    n = 3000
    X, y = stream(case, n)
    got = fit(case, X, y, half_life=half_life)
    f = oracle(case, X, y, half_life)
    gap = float(np.max(np.abs(got - f.params) / f.bse))
    assert gap <= 0.25, (gap, got, f.params)


def test_the_inverse_gaussian_is_the_tweedie_at_power_3():
    """The same model to the bit: `V(mu) = mu^3` and the same deviance."""
    X, y = stream("inverse_gaussian", 800)
    df = pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y})
    kw: dict = dict(targets=["y"], features=["x1", "x2"], half_life=200.0)
    a = rp.ModelBank([rp.spec.glm("m", family="inverse_gaussian", **kw)]).fit_predict(df)
    b = rp.ModelBank([rp.spec.glm("m", family="tweedie", var_power=3.0, **kw)]).fit_predict(df)
    assert a.equals(b, null_equal=True)


#: The links the model names, as statsmodels names them.
SM_LINKS = {
    "log": L.Log,
    "logit": L.Logit,
    "probit": L.Probit,
    "cloglog": L.CLogLog,
    "inverse": L.InversePower,
}

SM_FAMILIES = {
    "poisson": sm.families.Poisson,
    "gamma": sm.families.Gamma,
    "binomial": sm.families.Binomial,
    "negative_binomial": sm.families.NegativeBinomial,
    "inverse_gaussian": sm.families.InverseGaussian,
}


@pytest.mark.parametrize("family", list(SM_FAMILIES))
@pytest.mark.parametrize("link", list(SM_LINKS))
def test_a_pair_statsmodels_warns_of_is_refused(family, link):
    """Every family and link statsmodels does not offer at all (not in the
    family's ``links``), or offers with a warning that it is not valid for
    the family (not in its ``safe_links``), is refused by name: the
    binomial's log, where ``exp(eta)`` must stay below 1; a positive
    family's logit, probit or complementary log-log, whose mean is held
    below 1. The one exception is the Gamma's canonical ``1/mu``, whose
    mean leaves its domain where ``eta <= 0``: the model takes it and
    withholds every such prediction instead. A pair statsmodels takes may
    still be refused as not offered here (the binomial's log, the negative
    binomial's complementary log-log)."""
    sm_family = SM_FAMILIES[family]
    offered_by_sm = any(issubclass(SM_LINKS[link], s) for s in sm_family.links)
    safe = any(issubclass(SM_LINKS[link], s) for s in sm_family.safe_links)
    guarded = (family, link) == ("gamma", "inverse")
    words: dict = dict(family=family, link=link)
    if family == "negative_binomial":
        words["alpha"] = ALPHA
    X, y = stream("probit", 40)
    df = pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y + 0.5 * (family != "binomial")})
    try:
        s = rp.spec.glm("m", targets=["y"], features=["x1", "x2"], half_life=100.0, **words)
        rp.ModelBank([s]).fit(df)
        taken = True
    except ValueError as e:
        assert "takes the link" in str(e), str(e)
        taken = False
    if not offered_by_sm or not (safe or guarded):
        assert not taken, (family, link)
    offered = {
        ("binomial", "logit"),
        ("binomial", "probit"),
        ("binomial", "cloglog"),
        ("poisson", "log"),
        ("gamma", "log"),
        ("gamma", "inverse"),
        ("negative_binomial", "log"),
        ("inverse_gaussian", "log"),
    }
    assert taken == ((family, link) in offered), (family, link, taken)


@pytest.mark.parametrize(
    ("kw", "what"),
    [
        (dict(family="negative_binomial"), "the negative binomial family needs alpha"),
        (dict(family="poisson", alpha=0.5), "alpha is the negative binomial family's"),
        (dict(family="negative_binomial", alpha=0.0), "alpha must be above 0"),
        (dict(family="negative_binomial", alpha=-1.0), "alpha must be above 0"),
        (dict(family="inverse_gaussian", var_power=3.0), "var_power is the Tweedie"),
    ],
)
def test_each_bad_setting_is_refused_by_name(kw, what):
    with pytest.raises(ValueError) as e:
        rp.ModelBank([rp.spec.glm("m", targets=["y"], features=["x1"], half_life=100.0, **kw)])
    assert what in str(e.value), str(e.value)


def test_an_offset_under_the_new_pairs_is_statsmodels_fit():
    """An offset under the probit and the negative binomial: each starts at
    once (no single level holds rows of different offsets there), and a
    refit of every row is statsmodels' fit with the offset."""
    n = 1500
    for case in ("probit", "negative_binomial"):
        X, y = stream(case, n, seed=3)
        o = np.random.default_rng(1).uniform(-0.5, 0.5, n)
        words, fam = CASES[case]
        s = rp.spec.glm(
            "m",
            targets=["y"],
            features=["x1", "x2"],
            standardize=None,
            ridge=1e-10,
            refit_rows=n,
            half_life=float("inf"),
            offset="o",
            **words,
        )
        bank = rp.ModelBank([s])
        bank.fit(pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y, "o": o}))
        got = np.array([r["coef"] for r in bank.coef().iter_rows(named=True)], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = sm.GLM(y, X, family=fam, offset=o).fit(tol=1e-13, maxiter=500)
        gap = float(np.max(np.abs(got - f.params) / f.bse))
        assert gap < 1e-7, (case, gap)
