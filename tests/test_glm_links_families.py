"""`glm`'s non-default links and families (docs/PLAN.md tasks 805 and 814):
probit, complementary log-log, identity and square-root links, and the
negative binomial and inverse Gaussian families.

The oracle is statsmodels' ``GLM`` with the family and link of the same
name, the rows at their decayed weights ``0.5 ** (age / half_life)`` as
``var_weights``: a refit of every row lands on its fit at no decay and under
decay, and the one-pass fit after the default refit lands within the 0.25
standard errors the canonical links are held to. Each pair the model refuses
is checked against statsmodels: every pair statsmodels does not offer, or
warns is not valid for its family (outside its ``safe_links``), is refused,
except the domain-restricted links guarded by exact per-row proximal steps
(Gamma ``inverse``, Tweedie ``power``, ``identity`` on Poisson/Gamma/binomial/
negative binomial/inverse Gaussian, and ``sqrt`` on Poisson).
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
    elif case == "inverse_gaussian_power":
        # The inverse Gaussian at its canonical link, `mu = eta^(-1/2)`.
        y = rng.wald((X @ np.array([1.0, 0.05, -0.05])) ** -0.5, 4.0)
    elif case == "poisson_identity":
        X[:, 1:] = rng.uniform(-1.0, 1.0, size=(n, 2))
        mu = X @ np.array([5.0, 1.2, -0.9])
        y = rng.poisson(mu).astype(float)
    elif case == "poisson_sqrt":
        X[:, 1:] = rng.uniform(-1.0, 1.0, size=(n, 2))
        eta = X @ np.array([3.0, 0.4, -0.3])
        y = rng.poisson(eta * eta).astype(float)
    elif case == "gamma_identity":
        X[:, 1:] = rng.uniform(-1.0, 1.0, size=(n, 2))
        mu = X @ np.array([4.0, 0.8, -0.6])
        y = rng.gamma(shape=4.0, scale=mu / 4.0)
    elif case == "binomial_identity":
        X[:, 1:] = rng.uniform(-1.0, 1.0, size=(n, 2))
        mu = X @ np.array([0.5, 0.15, -0.12])
        y = (rng.uniform(size=n) < mu).astype(float)
    elif case == "negative_binomial_identity":
        X[:, 1:] = rng.uniform(-1.0, 1.0, size=(n, 2))
        mu = X @ np.array([6.0, 1.2, -0.8])
        y = rng.negative_binomial(1.0 / ALPHA, 1.0 / (1.0 + ALPHA * mu)).astype(float)
    elif case == "inverse_gaussian_identity":
        X[:, 1:] = rng.uniform(-1.0, 1.0, size=(n, 2))
        mu = X @ np.array([3.0, 0.5, -0.4])
        y = rng.wald(mu, 12.0)
    else:
        raise ValueError(case)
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
    "poisson_identity": (
        dict(family="poisson", link="identity"),
        sm.families.Poisson(L.Identity()),
    ),
    "poisson_sqrt": (
        dict(family="poisson", link="sqrt"),
        sm.families.Poisson(L.Sqrt()),
    ),
    "gamma_identity": (
        dict(family="gamma", link="identity"),
        sm.families.Gamma(L.Identity()),
    ),
    "binomial_identity": (
        dict(family="binomial", link="identity"),
        sm.families.Binomial(L.Identity()),
    ),
    "negative_binomial_identity": (
        dict(family="negative_binomial", link="identity", alpha=ALPHA),
        sm.families.NegativeBinomial(link=L.Identity(), alpha=ALPHA),
    ),
    "inverse_gaussian_identity": (
        dict(family="inverse_gaussian", link="identity"),
        sm.families.InverseGaussian(L.Identity()),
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


@pytest.mark.parametrize("level", [-1.3, 0.0, 1.3])
@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
def test_the_gates_standard_error_is_each_links_own(link, level):
    """`se_eta` of a default spec against statsmodels' ``sqrt(x' V x)``, ``V``
    the inverse expected information of the refit through the rows before.

    The gate also holds the intercept's information to what the counts of the
    two outcomes can carry, ``e1 e0 / (e1 + e0)``, which is the logit's own
    information and no other link's. Read under the probit and the
    complementary log-log it made the standard error here 1.2 to 1.9 times
    too large, and withheld rows for it.
    """
    n = 1500
    rng = np.random.default_rng([915, round(10 * level) + 20])
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    smlink = {"logit": L.Logit(), "probit": L.Probit(), "cloglog": L.CLogLog()}[link]
    y = (rng.uniform(size=n) < smlink.inverse(X @ np.array([level, 0.3, -0.2]))).astype(float)
    spec = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x1", "x2"],
        family="binomial",
        link=link,
        half_life=np.inf,
        emit_se_eta=True,
    )
    df = pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y})
    got = rp.ModelBank([spec]).fit_predict(df).unnest("m")["se_eta_y"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for at in (300, 700, 1499):
            v = sm.GLM(y[:at], X[:at], sm.families.Binomial(smlink)).fit().cov_params()
            want = np.sqrt(X[at] @ v @ X[at])
            assert got[at] == pytest.approx(want, rel=0.1), (link, level, at)


@pytest.mark.parametrize("n_features", [3, 8])
@pytest.mark.parametrize(
    ("weighted", "offset", "solve_every"),
    [(False, False, None), (True, False, None), (False, True, None), (True, True, 10.0)],
)
def test_a_far_target_does_not_throw_the_negative_binomial(
    n_features: int, weighted: bool, offset: bool, solve_every: float | None
) -> None:
    """One target 300 times its mean, 100 rows from the end at a half-life of
    100: the one-pass fit ends within 5 of the standard errors of
    statsmodels' decayed fit of the same rows, on each of 4 seeds, and within
    0.3 with no such target (measured: at most 4.1 and 0.25). Under
    log-normal weights, an offset and a solve every 10 rows too. An upward
    row takes the exact step of its own deviance; at the Fisher step, which
    grows with the target, the 32 fits ended up to 51 off, 19 in the mean."""
    n, hl = 2000, 100.0
    names = [f"x{i}" for i in range(n_features)]
    for seed in range(4):
        rng = np.random.default_rng([916, n_features, seed])
        X = rng.standard_normal((n, n_features))
        beta = np.where(np.arange(n_features) % 2 == 0, 0.7, -0.7) / np.sqrt(n_features)
        o = rng.uniform(-1.0, 1.0, n) if offset else np.zeros(n)
        mu = np.exp(1.0 + X @ beta + o)
        y0 = rng.poisson(rng.gamma(1.0 / ALPHA, mu * ALPHA)).astype(float)
        w = np.exp(0.7 * rng.standard_normal(n)) if weighted else np.ones(n)
        for far in (False, True):
            y = y0.copy()
            if far:
                y[n - 100] = np.ceil(300.0 * mu[n - 100])
            spec = rp.spec.glm(
                "m",
                targets=["y"],
                features=names,
                family="negative_binomial",
                alpha=ALPHA,
                half_life=hl,
                weight="w" if weighted else None,
                offset="o" if offset else None,
                solve_every=solve_every,
            )
            bank = rp.ModelBank([spec])
            cols = {name: X[:, i] for i, name in enumerate(names)}
            bank.fit(pl.DataFrame({**cols, "y": y, "w": w, "o": o}))
            f = sm.GLM(
                y,
                sm.add_constant(X),
                family=sm.families.NegativeBinomial(alpha=ALPHA),
                freq_weights=w * 0.5 ** ((n - 1 - np.arange(n)) / hl),
                offset=o,
            ).fit()
            gap = float(np.max(np.abs(bank.coef()["coef"].to_numpy() - f.params) / f.bse))
            assert gap <= (5.0 if far else 0.3), (seed, far, gap)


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
    "identity": L.Identity,
    "sqrt": L.Sqrt,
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
    the family (not in its ``safe_links``), is refused by name, except the
    domain-restricted links guarded by exact per-row proximal steps: Gamma
    ``inverse``, ``identity`` on all five named families, and ``sqrt`` on
    Poisson."""
    sm_family = SM_FAMILIES[family]
    offered_by_sm = any(issubclass(SM_LINKS[link], s) for s in sm_family.links)
    safe = any(issubclass(SM_LINKS[link], s) for s in sm_family.safe_links)
    guarded = (family, link) in {
        ("gamma", "inverse"),
        ("poisson", "identity"),
        ("poisson", "sqrt"),
        ("gamma", "identity"),
        ("binomial", "identity"),
        ("negative_binomial", "identity"),
        ("inverse_gaussian", "identity"),
    }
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
        ("binomial", "identity"),
        ("poisson", "log"),
        ("poisson", "identity"),
        ("poisson", "sqrt"),
        ("gamma", "log"),
        ("gamma", "inverse"),
        ("gamma", "identity"),
        ("negative_binomial", "log"),
        ("negative_binomial", "identity"),
        ("inverse_gaussian", "log"),
        ("inverse_gaussian", "identity"),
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
        (dict(family="tweedie", link="identity", var_power=1.5), "var_power = 3"),
        (dict(family="tweedie", link="identity", var_power=2.5), "var_power = 3"),
        (dict(family="poisson", link="identity", refit_rows=0), "needs a refit"),
        (dict(family="poisson", link="sqrt", fit_intercept=False), "fit_intercept"),
        (dict(family="binomial", link="identity", solve_every=5.0), "solve_every"),
    ],
)
def test_each_bad_setting_is_refused_by_name(kw, what):
    with pytest.raises(ValueError) as e:
        rp.ModelBank([rp.spec.glm("m", targets=["y"], features=["x1"], half_life=100.0, **kw)])
    assert what in str(e.value), str(e.value)


def test_tweedie_identity_at_power_3_is_inverse_gaussian_identity():
    """`tweedie(var_power=3.0, link="identity")` matches `inverse_gaussian(link="identity")`
    to the bit."""
    X, y = stream("inverse_gaussian_identity", 600)
    df = pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y})
    kw: dict = dict(targets=["y"], features=["x1", "x2"], link="identity", half_life=200.0)
    a = rp.ModelBank([rp.spec.glm("m", family="inverse_gaussian", **kw)]).fit_predict(df)
    b = rp.ModelBank([rp.spec.glm("m", family="tweedie", var_power=3.0, **kw)]).fit_predict(df)
    assert a.equals(b, null_equal=True)


def test_identity_and_sqrt_withhold_outside_link_range():
    """Rows whose linear index leaves the link's open domain (`<= 0`, or `>= 1`
    for binomial identity) withhold with `outside_link_range`."""
    for case, bad_x in [
        ("poisson_identity", -100.0),
        ("poisson_sqrt", -100.0),
        ("binomial_identity", 100.0),
        ("binomial_identity", -100.0),
    ]:
        X, y = stream(case, 300, seed=7)
        words, _ = CASES[case]
        s = rp.spec.glm(
            "m",
            targets=["y"],
            features=["x1", "x2"],
            half_life=float("inf"),
            refit_rows=100,
            **words,
        )
        bank = rp.ModelBank([s])
        bank.fit(pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y}))
        out = bank.predict(pl.DataFrame({"x1": [bad_x], "x2": [0.0]}))
        col = out["m"]
        assert col.struct.field("pred_y")[0] is None, case
        assert col.struct.field("withheld_reason")[0] == "outside_link_range", case


def test_an_offset_under_the_new_pairs_is_statsmodels_fit():
    """An offset under probit, negative binomial, binomial identity and poisson
    sqrt: a refit of every row matches statsmodels' fit with the offset."""
    n = 1500
    for case, scale in [
        ("probit", 0.5),
        ("negative_binomial", 0.5),
        ("binomial_identity", 0.1),
        ("poisson_sqrt", 0.4),
    ]:
        X, y = stream(case, n, seed=3)
        o = np.random.default_rng(1).uniform(-scale, scale, n)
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
