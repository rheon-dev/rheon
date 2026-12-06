"""``hmm``'s online learning (``learn=True``, the default) against hmmlearn
and scipy, under a finite half-life and at none.

The rule the model states is an online EM on the *filtered* posterior. Each
state ``l``'s moments take row ``s`` at weight ``w_s p_l(s)``, ``p(s)`` the
filtered posterior after the row, and the given pair (``means=``,
``covs=``) at weight 1, every weight decaying by ``lam`` a clock step, so
after ``t`` rows

    W_l = lam^T + sum_s lam^(T - T_s) w_s p_l(s)
    mu_l = (lam^T mu0_l + sum_s lam^(T - T_s) w_s p_l(s) x_s) / W_l
    C_l = (lam^T (Sigma0_l + (mu0_l - mu_l)(mu0_l - mu_l)') +
           sum_s lam^(T - T_s) w_s p_l(s) (x_s - mu_l)(x_s - mu_l)') / W_l

(``T`` the decayed clock, no decay before the first row). Under ``"tied"``
the density reads ``C_l + r_l I`` with the ridge ``r_l = precision_prior
lam^T / W_l``, the given pair's share of the state's weight. Under
``"full"`` and ``"diag"`` it reads the stabilized prior instead,
``(W C_l + P0 diag(psi)) / (W + P0)`` with ``W = lam W_l`` the state's
weight after the row's own decay, ``P0`` the number of features, and
``psi`` the pooled within-state variance: it starts at the given
covariances' diagonals pooled by weight (each given pair at weight 1) with
``V`` their total weight, and each learned row ``s`` moves it as
``e_i = sum_l p_l(s) (x_si - mu_li)^2`` (the means before the row),
``V <- lam^(1/10) V + w_s``, ``psi <- psi + (w_s / V) (e - psi)``, ``V``
decaying alone on a row of weight 0. Where the given covariances
``Sigma0_l`` are not the same multiple of the identity for every state,
each state's prior is its own given matrix rescaled, ``(W C_l + P0
diag(sqrt(psi)) Sigma0_l diag(sqrt(psi))) / (W + P0)``, with ``psi``
started at 1 and moved by ``e_i = sum_l p_l(s) (x_si - mu_li)^2 /
Sigma0_l,ii``. The transition counts are the decayed sum of the filtered
joint of consecutive states,

    A_kl = sum_s lam^(T - T_s) w_s xi_kl(s)
    xi_kl(s) = p_k(s-1) Pi_kl f_l(x_s) / sum_k'l' p_k'(s-1) Pi_k'l' f_l'(x_s)

decayed over a row's clock before the row reads ``Pi = (A + tau) /
rowsum``. A past row's share is fixed when it is read and never revised.

That is not Cappé's (2011) online EM for hidden Markov models, nor Mongillo
and Denève's (2008), which run EM on *smoothed* functionals: they carry an
auxiliary statistic ``rho_t(k)`` through the backward kernel ``r_t(j | k) =
phi_{t-1}(j) q(j, k) / sum_j' phi_{t-1}(j') q(j', k)`` (``rho_t(k) =
gamma_t s(k, x_t) + (1 - gamma_t) sum_j rho_{t-1}(j) r_t(j | k)``, read as
``sum_k rho_t(k) phi_t(k)``), so a past row's attribution to a state is
revised as each later row arrives. With ``gamma_t = 1 - lam`` the forgetting
is the same; the attribution is not. Neither paper's recursion is this
library's, so neither can hold it exactly.

So the first test rebuilds the stated rule from scratch, row by row, with
none of the model's arithmetic: each state's moments from numpy over the
rows' decayed responsibilities, each row's filtered posterior from
hmmlearn's ``GaussianHMM.predict_proba`` (started at that row's predicted
state) and each joint from scipy's Gaussian densities. Its responsibilities
are its own, never read back from the model. It holds the forgetting form,
the learned covariances and the learned transitions to round-off: each
error against a bound derived from the rule's own quantities at that
row, not measured on one platform (:func:`rule_error_bound`). Two correct
evaluations of the rule in doubles differ by more than a few units of
rounding where the rule itself amplifies them: a state whose weight has
decayed far below a row's weight hands that row most of its moments, so
the *relative* error of a posterior as small as ``1e-5`` -- the two
sides' rounding in that row's density, read through ``Sigma^-1 delta`` --
becomes the moments' error, and the next row on that state reads it
again through ``Sigma^-1 delta``. The sides' last bits differ in
different places on each platform (libm, BLAS, fused multiply-add,
numpy's SIMD kernels), and the chain multiplies whichever bits differ by
``1e5`` or more, so the same stream measures ``1e-11`` on one platform
and ``4e-10`` on another; the bound covers every pattern.

The second holds the rule's limit at ``half_life = inf`` against hmmlearn's
batch EM (Baum-Welch) on long streams, for the means, covariances and
transitions: statistical, since the two are different estimators of the
same parameters, with the tolerance derived below.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

import ledger
from rheon import polars as rp

TIER = "mixed"

SEEDS = range(50)

#: The ridge on every state's covariance (``precision_prior``), and the
#: default Dirichlet pseudo-count per cell (``transition_prior``).
RIDGE = 1e-2
TAU = 1.0

#: The winsorizing point of a row's squared deviation on the prior's scale,
#: in units of ``psi``: ``a^2``, ``a = 2.376131682770361`` the clip at which
#: a winsorized normal variance keeps 95% Gaussian efficiency.
CAP = 5.646001773865108

#: ``kappa = E[min(Z^2, CAP)]`` for a standard normal ``Z``, which makes the
#: winsorized step consistent for a normal variance.
KAPPA = 0.9686157802477136


def test_the_winsorizing_constants_are_a_95_percent_efficient_clip():
    """``CAP`` and ``KAPPA``, recomputed with scipy: ``KAPPA`` is ``E[min(Z^2,
    CAP)]`` and the M-estimator of scale with ``rho(z) = min(z^2, CAP)`` has
    Gaussian efficiency 0.95 there (its asymptotic variance ``E[(rho -
    kappa)^2] / E[z rho'(z)]^2`` against the mean square's ``1/2``)."""
    from scipy import integrate, stats

    a = math.sqrt(CAP)
    inner = 2.0 * stats.norm.cdf(a) - 1.0 - 2.0 * a * stats.norm.pdf(a)
    kappa = inner + CAP * 2.0 * stats.norm.sf(a)
    assert abs(kappa - KAPPA) <= 1e-14
    m4 = integrate.quad(lambda z: z**4 * stats.norm.pdf(z), -a, a, epsabs=1e-15)[0]
    variance = (m4 + CAP**2 * 2.0 * stats.norm.sf(a) - kappa**2) / (2.0 * inner) ** 2
    assert abs(0.5 / variance - 0.95) <= 1e-9


def pooled_target(cov: str, c0: np.ndarray) -> bool:
    """Whether the prior's target is the pooled within-state covariance:
    under ``"full"`` where no shape is given."""
    return cov == "full" and given_shape(c0, cov) is None


def prior_shapes(cov: str) -> bool:
    """Whether a learning model under ``cov`` reads the stabilized prior
    (``"full"`` and ``"diag"``) rather than the ridge (``"tied"``)."""
    return cov in ("full", "diag")


#: The unit roundoff of a double, ``u = 2^-53``: every basic operation
#: returns its exact result times ``1 + delta``, ``|delta| <= u`` (Higham,
#: *Accuracy and Stability of Numerical Algorithms*, 2nd ed., (2.4)).
U = 2.0**-53

#: The units of ``u`` a platform's ``ln``, ``exp`` or ``exp2`` may be off,
#: relative: four ulps. Apple's and glibc's are within one, Windows'
#: ``ucrtbase`` within 3 (its ``expm1``, measured against a correctly
#: rounded one; ``exp2`` within 2); numpy's own AVX512 kernels for
#: ``exp`` and ``log`` on doubles, which the rebuild's ages and densities
#: go through on such a CPU, state no bound (its float32 ones state 2.52
#: and 3.83 ulps), so the bound leaves four.
LIBM = 8.0

#: scipy's ``multivariate_normal.logpdf`` reads the covariance through its
#: eigendecomposition. LAPACK states that backward error as ``p(d) u
#: ||Sigma||`` with ``p`` a modest polynomial it does not fix; ``10 d`` is
#: taken here, the one constant in the bound that is not an operation count.
C_EIG = 10.0


def gamma(m: int) -> float:
    """``gamma_m = m u / (1 - m u)``: ``m`` roundings in a row move a result
    by at most ``gamma_m`` of itself (Higham, Lemma 3.1), and a sum of ``m
    + 1`` terms, in any order, by at most ``gamma_m`` of the sum of their
    magnitudes (Higham, (3.5) and section 3.1)."""
    return m * U / (1.0 - m * U)


#: (covariance, states, half-life): a memory of a few rows to one of most of
#: the stream, at every covariance shape.
EM_CASES = [
    ("full", 2, 30.0),
    ("full", 3, 10.0),
    ("full", 3, 300.0),
    ("full", 2, 5.0),
    ("diag", 3, 30.0),
    ("tied", 3, 30.0),
    ("diag", 2, 300.0),
    ("tied", 2, 10.0),
]


def hmm_stream(seed: int, k: int, n: int = 300, d: int = 2, own: bool = False) -> dict[str, Any]:
    """A sticky chain over ``k`` states with random means and covariances,
    its rows, their weights (0.2 to 3, about one row in seven at 0, the
    second row among them) and a given start: the true means moved by about
    half a unit, identity covariances; with ``own``, each state's true
    covariance times a factor between 0.7 and 1.4 of its own, drawn apart
    from the stream, which is the same rows either way."""
    rng = np.random.default_rng(seed)
    pi = np.full((k, k), 0.1 / (k - 1))
    np.fill_diagonal(pi, 0.9)
    pi *= rng.uniform(0.5, 1.5, (k, k))
    pi /= pi.sum(axis=1, keepdims=True)
    means = rng.normal(0.0, 1.5, (k, d))
    a = rng.normal(size=(k, d, d)) * 0.6
    covs = a @ a.transpose(0, 2, 1) + 0.3 * np.eye(d)
    state = np.zeros(n, dtype=int)
    state[0] = rng.integers(k)
    for t in range(1, n):
        state[t] = rng.choice(k, p=pi[state[t - 1]])
    noise = np.einsum("tij,tj->ti", np.linalg.cholesky(covs)[state], rng.normal(size=(n, d)))
    w = rng.uniform(0.2, 3.0, n)
    w[rng.random(n) < 1 / 7] = 0.0
    w[1] = 0.0
    m0 = means + rng.normal(0.0, 0.5, (k, d))
    c0 = np.array([np.eye(d)] * k)
    if own:
        c0 = covs * np.random.default_rng(10_000 + seed).uniform(0.7, 1.4, (k, 1, 1))
    return {"x": means[state] + noise, "w": w, "m0": m0, "c0": c0}


def given_shape(c0: np.ndarray, cov: str) -> np.ndarray | None:
    """Each state's prior where the given covariances are not the same
    multiple of the identity for every state: the given matrices, their
    diagonals alone under ``"diag"``. ``None`` where they are that multiple,
    whose prior is the pooled variance on the diagonal, and under
    ``"tied"``."""
    if not prior_shapes(cov):
        return None
    d = c0.shape[1]
    g = c0 * np.eye(d) if cov == "diag" else c0
    return None if np.array_equal(g, np.broadcast_to(g[0, 0, 0] * np.eye(d), g.shape)) else g


def model_run(
    s: dict[str, Any], half_life: float, cov: str = "full"
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """The model's rows, and its learned means, co-moments and transition
    counts after the last row, read from the state the bank writes. Under
    ``"diag"`` a state keeps its variances alone (``diag_states``, each
    ``v``), read here as a diagonal matrix."""
    k, d = s["m0"].shape
    features = [f"x{i}" for i in range(d)]
    spec = rp.spec.hmm(
        "h",
        features=features,
        n_components=k,
        precision_prior=RIDGE,
        covariance_type=cov,
        half_life=half_life,
        means=s["m0"].ravel().tolist(),
        covs=s["c0"].ravel().tolist(),
        weight="w",
    )
    frame = pl.DataFrame({f: s["x"][:, i] for i, f in enumerate(features)}).with_columns(w=s["w"])
    bank = rp.ModelBank([spec])
    out = bank.fit_predict(frame)["h"].struct.unnest()
    model = json.loads(bank.write_json())["states"][0][0][1]["models"][0]["model"]["Hmm"]
    states = model["diag_states"] if cov == "diag" else model["states"]
    assert len(states) == k and not model["states" if cov == "diag" else "diag_states"]
    learned = {
        "means": np.array([st["m"] for st in states]),
        "covs": np.array(
            [np.diag(st["v"]) if cov == "diag" else np.reshape(st["c"], (d, d)) for st in states]
        ),
        "counts": np.reshape(model["a"], (k, k)),
    }
    return out, learned


def moments(
    u: np.ndarray, x: np.ndarray, m0: np.ndarray, c0: np.ndarray, w0: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """A state's mean and biased covariance over the given pair at weight
    ``w0`` and the rows at weights ``u``, numpy's weighted average and
    ``cov(aweights=, bias=True)``, with the given covariance's share."""
    weights = np.concatenate([[w0], u])
    points = np.vstack([m0, x])
    total = weights.sum()
    mean = np.average(points, axis=0, weights=weights)
    cov = np.atleast_2d(np.cov(points, rowvar=False, aweights=weights, bias=True))
    return mean, cov + w0 * c0 / total, total


def rule_from_scratch(
    s: dict[str, Any], half_life: float, cov: str, prior_rows: float | None = None
) -> dict[str, Any]:
    """The stated rule, rebuilt from the rows: every row's ``filtered_state``,
    ``predicted_state`` and ``loglik`` as the model reads them before the
    row, and the learned means, covariances and counts after the last.

    Each state's moments are the same whatever the shape; the shape is how
    the density reads them: ``"full"`` each state's ``C_l + r_l I``,
    ``"diag"`` its diagonal, and ``"tied"`` one matrix, ``sum_l W_l (C_l +
    r_l I) / sum_l W_l``, the states pooled by their weights. The rule
    rebuilds them whole; under ``"diag"`` the model keeps the diagonal
    alone, which is all it compares there (:func:`em_errors`).

    Under ``"rows"``, what each row read and learned, which the error bound
    (:func:`rule_error_bound`) walks: the states' means, moment matrices
    ``C_l``, weights ``W_l``, ridges ``r_l`` and the covariances as the
    density read them, before every row and after the last; the counts and
    ``Pi`` as each row read them; each row's responsibilities and joint."""
    x, w, m0, c0 = s["x"], s["w"], s["m0"], s["c0"]
    n, d = x.shape
    k = m0.shape[0]
    # ln of the decay through each row: none before the first, lam a row after.
    log_lam = np.log(0.5) / half_life
    clock = np.concatenate([[0.0], np.arange(n) * log_lam])  # after t rows: (t - 1) steps
    rows: dict[str, np.ndarray] = {
        "means": np.zeros((n + 1, k, d)),
        "moments": np.zeros((n + 1, k, d, d)),
        "totals": np.zeros((n + 1, k)),
        "ridges": np.zeros((n + 1, k)),
        "psi": np.zeros((n + 1, d)),
        "pooled": np.zeros((n + 1, d, d)),
        "keep": np.zeros(n + 1),
        "shrink": np.zeros((n + 1, k)),
        "slow": np.zeros(n + 1),
        "sigma": np.zeros((n + 1, k, d, d)),
        "ordered": np.zeros((n + 1, k, d)),
        "ordered_w": np.zeros((n + 1, k)),
        "abs1": np.zeros((n + 1, k, d)),
        "dev1": np.zeros((n + 1, k, d)),
        "dev2": np.zeros((n + 1, k, d, d)),
        "counts": np.zeros((n, k, k)),
        "pi": np.zeros((n, k, k)),
        "resp": np.zeros((n, k)),
        "joints": np.zeros((n, k, k)),
    }

    # The stabilized prior's scale and its weight, and the row's own decay
    # and the slow one at ten half-lives, as the model computes them.
    shape = given_shape(c0, cov)
    given_var = None if shape is None else np.diagonal(shape, axis1=1, axis2=2)
    psi = np.mean(np.diagonal(c0, axis1=1, axis2=2), axis=0) if shape is None else np.ones(d)
    # Under the pooled target its whole matrix, `psi` on the diagonal; and
    # `V` as the last learned row left it, which its correlation is read at.
    pooled = pooled_target(cov, c0)
    big_s = np.mean(c0, axis=0) if pooled else np.diag(psi)
    v_slow = float(k)
    v_read = float(k)
    p0 = d if prior_rows is None else prior_rows
    lam_row = math.exp2(-1.0 / half_life)
    lam_slow = math.exp2(-1.0 / (10.0 * half_life))

    def state_params(t: int) -> tuple[np.ndarray, np.ndarray]:
        ages = np.exp(clock[t] - clock[1 : t + 1])
        means, covs, totals = np.zeros((k, d)), np.zeros((k, d, d)), np.zeros(k)
        # Each point's number of partial sums in numpy's row-ordered sum,
        # the pair first: t + 1 for the pair, 1 for the newest row.
        remaining = np.arange(t + 1, 0, -1, dtype=float)
        points = np.vstack([np.zeros((1, d)), x[:t]])
        for st in range(k):
            weights = ages * w[:t] * resp[:t, st]
            mean, c, total = moments(weights, x[:t], m0[st], c0[st], np.exp(clock[t]))
            ridge = RIDGE * np.exp(clock[t]) / total
            means[st], covs[st] = mean, c + ridge * np.eye(d)
            totals[st] = total
            rows["moments"][t, st], rows["ridges"][t, st] = c, ridge
            points[0] = m0[st]
            share = np.concatenate([[np.exp(clock[t])], weights]) / total
            dev = np.abs(points - mean)
            rows["ordered"][t, st] = remaining @ (share[:, None] * np.abs(points))
            rows["ordered_w"][t, st] = remaining @ share
            rows["abs1"][t, st] = share @ np.abs(points)
            rows["dev1"][t, st] = share @ dev
            rows["dev2"][t, st] = np.einsum("s,si,sj->ij", share, dev, dev)
        rows["means"][t], rows["totals"][t] = means, totals
        rows["psi"][t] = psi
        # The pooled target: `Psi = diag(psi)` off which `keep S` sits,
        # `keep = V / (V + P0)` the pooled matrix's own shrink.
        keep = v_read / (v_read + p0)
        target = np.diag(psi) + (keep * (big_s - np.diag(np.diagonal(big_s))) if pooled else 0.0)
        rows["pooled"][t], rows["keep"][t] = big_s, keep
        if prior_shapes(cov):
            # The row's own decay before its read; none on the first row.
            w_read = totals * (lam_row if t else 1.0)
            # The prior's weight: `prior_rows`, `d` by default.
            share = w_read / (w_read + p0)
            rows["shrink"][t] = share
            root = np.sqrt(psi)
            for st in range(k):
                c = rows["moments"][t, st]
                prior = target if shape is None else np.outer(root, root) * shape[st]
                covs[st] = share[st] * c + (1.0 - share[st]) * prior
        if cov == "diag":
            covs = covs * np.eye(d)
        elif cov == "tied":
            covs = np.broadcast_to(np.einsum("s,sij->ij", totals / totals.sum(), covs), covs.shape)
        rows["sigma"][t] = covs
        return means, covs

    resp = rows["resp"]
    joints = rows["joints"]
    p = np.full(k, 1.0 / k)
    filtered, predicted, loglik = np.zeros((n, k)), np.zeros((n, k)), np.zeros(n)
    for t in range(n):
        means, covs = state_params(t)
        slow = lam_slow if t else 1.0
        # The counts decayed over the row's own clock before it reads them.
        counts = np.einsum(
            "s,skl->kl", np.exp(clock[t + 1] - clock[1 : t + 1]), w[:t, None, None] * joints[:t]
        )
        pi = (counts + TAU) / (counts + TAU).sum(axis=1, keepdims=True)
        rows["counts"][t], rows["pi"][t] = counts, pi
        hmm = GaussianHMM(n_components=k, covariance_type=cov, init_params="", params="")
        hmm.startprob_, hmm.transmat_, hmm.means_ = p @ pi, pi, means
        hmm.covars_ = {"full": covs, "diag": np.diagonal(covs, axis1=1, axis2=2), "tied": covs[0]}[
            cov
        ]
        filtered[t], predicted[t], loglik[t] = p, p @ pi, hmm.score(x[t : t + 1])
        if w[t] > 0:
            logf = np.array(
                [multivariate_normal(means[st], covs[st]).logpdf(x[t]) for st in range(k)]
            )
            joint = p[:, None] * pi * np.exp(logf - logf.max())[None, :]
            joints[t] = joint / joint.sum()
            resp[t] = hmm.predict_proba(x[t : t + 1])[0]
            p = resp[t]
            if prior_shapes(cov):
                dev = (x[t] - means) / (1.0 if given_var is None else np.sqrt(given_var))
                e = resp[t] @ dev**2
                # Each coordinate winsorized at `CAP psi`, and the cross
                # products with it: the deviations clipped at `sqrt(CAP psi)`.
                r = np.sqrt(np.minimum(1.0, CAP * psi / e, where=e > 0, out=np.ones(d)))
                v_slow = slow * v_slow + w[t]
                b = w[t] / v_slow
                psi = psi + b * (np.minimum(e, CAP * psi) / KAPPA - psi)
                if pooled:
                    big_e = np.einsum("s,si,sj->ij", resp[t], dev, dev) * np.outer(r, r)
                    big_s = big_s + b * (big_e / KAPPA - big_s)
                    v_read = v_slow
                big_s[np.diag_indices(d)] = psi
        elif prior_shapes(cov):
            v_slow = slow * v_slow
        rows["slow"][t + 1] = v_slow
    state_params(n)
    ages = np.exp(clock[n] - clock[1 : n + 1])
    learned = [
        moments(ages * w * resp[:, st], x, m0[st], c0[st], np.exp(clock[n])) for st in range(k)
    ]
    return {
        "filtered": filtered,
        "predicted": predicted,
        "loglik": loglik,
        "means": np.array([m for m, _, _ in learned]),
        "covs": np.array([c for _, c, _ in learned]),
        "counts": np.einsum("s,skl->kl", ages, w[:, None, None] * joints),
        "rows": rows,
    }


def density_rounding(sigma: np.ndarray, y: np.ndarray, delta: np.ndarray, eigen: bool) -> float:
    """The most one side's own rounding moves ``ln f = -(d ln 2 pi + ln det
    Sigma + delta' Sigma^-1 delta) / 2``, ``y = Sigma^-1 delta``.

    Through a Cholesky factor (the model's ``faer``, hmmlearn's LAPACK): the
    solve's backward error is ``|dSigma| <= gamma_{3d+1} (1 + gamma_{d+1})
    S``, ``S_ij = sqrt(Sigma_ii Sigma_jj)`` (Higham, Theorems 10.3, 10.4 and
    Cauchy-Schwarz), which moves the quadratic form by ``|y|' dSigma |y|``
    and ``ln det`` by ``tr(|Sigma^-1| dSigma)``; the form's sum rounds
    ``gamma_d`` of ``|delta|' |y|``; each ``ln l_ii`` is the platform's and
    their sum rounds ``gamma_d``, on terms between ``ln Sigma_ii`` and ``-ln
    (Sigma^-1)_ii``. Through an eigendecomposition (scipy's ``logpdf``): a
    dense backward error ``C_EIG u ||Sigma||_F`` in place of ``S``. Then the
    combination: the platform's ``ln 2 pi`` and ``gamma_2`` of the three
    terms."""
    d = len(y)
    inv = np.linalg.inv(sigma)
    q = float(abs(delta @ y))
    log_det = float(np.linalg.slogdet(sigma)[1])
    if eigen:
        backward = np.full((d, d), C_EIG * U * np.linalg.norm(sigma))
        factor = backward
    else:
        s = np.sqrt(np.outer(np.diagonal(sigma), np.diagonal(sigma)))
        backward = gamma(3 * d + 1) * (1.0 + gamma(d + 1)) * s
        factor = gamma(d + 1) * (1.0 + gamma(d + 1)) * s
    ay = np.abs(y)
    d_form = float(ay @ backward @ ay) + gamma(d) * float(np.abs(delta) @ ay)
    logs = float(np.sum(np.abs(np.log(np.diagonal(sigma))) + np.abs(np.log(np.diagonal(inv)))))
    d_log_det = float(np.sum(np.abs(inv) * factor)) + (LIBM * U + gamma(d)) * logs
    c = d * np.log(2.0 * np.pi)
    return 0.5 * (d_form + d_log_det) + (LIBM + 1.0) * U * c + gamma(2) * (c + abs(log_det) + q)


def rule_error_bound(
    s: dict[str, Any],
    half_life: float,
    cov: str,
    want: dict[str, Any],
    detail: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """How far two correct evaluations of the rule in doubles may differ --
    the model's recursion against the rebuild's batch sums -- derived to
    first order from the rule's own quantities, not measured.

    Each place either side rounds is a *symbol* ``e_i`` of known magnitude
    ``m_i``, a few units of ``u`` from its operation count; every quantity
    the rule carries is written as its exact value plus ``sum_i J_i e_i``
    and the sensitivities ``J_i`` are propagated, with their signs, through
    the rule's own linearization. A bound is then ``sum_i |J_i| m_i``, the
    worst case over every pattern of rounding. Taking absolute values at
    each row instead compounds the loop posterior -> moments -> density ->
    posterior, whose gain in the worst alignment is the row's Mahalanobis
    distance, to ``1e100`` over the stream; the signed sum is what the rule
    itself does with its rounding. The quantities are the rebuild's
    (``want["rows"]``): either side's are within the error itself of the
    exact ones, which moves a first-order bound by a second-order amount.

    *Where a density reads the moments.* ``ln f_l`` has gradient ``y_l =
    Sigma_l^-1 delta_l`` in the mean and ``-(Sigma_l^-1 - y_l y_l') / 2``
    in the covariance. ``|y_l|^2 <= q_l / lambda_min(Sigma_l)``: a row far
    from a thin state reads its moments' error magnified, in the row's
    Mahalanobis distance over the covariance's least eigenvalue. Each
    side's own rounding of the density is :func:`density_rounding`; the
    filter's, ``gamma_k`` for ``p Pi`` and the platform's ``ln`` and
    ``exp`` on ``ln p~_l + ln f_l``, ``(LIBM + 2) u`` of each.

    *The filter.* ``post_l = p~_l f_l / Z``, ``p~ = p Pi``: ``dln post_l =
    a_l - sum_m post_m a_m`` with ``a_l = dln p~_l + dln f_l`` and ``dln
    p~_l = sum_k c_kl (dln p_k + dln Pi_kl)``, ``c_kl = p_k Pi_kl / p~_l``.
    A state whose posterior has underflowed carries any error at no
    weight: ``c_kl`` and its share are 0. ``dp_l = p_l dln p_l``.

    *Where the moments read a posterior.* The model's step is ``mu_l' =
    mu_l + s delta``, ``C_l' = (1 - s) (C_l + s delta delta')``, ``W_l' =
    lam W_l + w post_l``, ``s = w post_l / W_l'``; the rebuild's weighted
    sums are the same numbers. So ``dln s = (1 - s) (dln post_l - dln
    W_l)`` and ``dmu' = (1 - s) dmu + s delta dln s``, ``dC' = (1 - s) dC +
    s ((1 - 2s) delta delta' - C) dln s - s (1 - s) (delta dmu' + dmu
    delta')``. ``s = w post_l / W_l'`` is what amplifies: a state whose
    weight has decayed far below a row's weight hands that row most of its
    moments, however small the row's posterior, so the *relative* error of
    a posterior as small as ``1e-5`` becomes the moments' error, and the
    next row on that state reads it through ``y_l``. The counts ``A' =
    lam A + w xi`` take ``xi``'s relative error the same way, and ``Pi =
    (A + tau) / rowsum`` reads ``A``'s against the pseudo-count. The ridge
    ``r_l = precision_prior lam^T / W_l`` follows ``W_l``.

    *Under the prior* (``"full"`` and ``"diag"``). The density reads
    ``m C_l + a diag(psi)``, ``m = W / (W + P0)``, ``a = 1 - m``, with ``W``
    the weight after the row's decay, so ``dSigma = m dC + m a (C - diag(psi))
    dln W + a diag(dpsi)``. ``psi`` is carried in the state: a learned row
    takes ``psi' = (1 - b) psi + b e``, ``b = w / V'``, ``e_i = sum_l post_l
    (x_i - mu_li)^2``, so ``dpsi' = (1 - b) dpsi + b de + b (e - psi) dln b``
    with ``de_i = sum_l post_l (x_i - mu_li)^2 dln post_l - 2 post_l (x_i -
    mu_li) dmu_li``. ``V`` is each side's own recursion over the weights and
    the slow decay's ``exp2``, ``t + 1`` steps of a few roundings: one symbol
    a row on ``ln b``. The read's shrinkage rounds ``4 u`` of ``Sigma``, and
    the row's own decay ``LIBM u`` of ``W``.

    *The ages.* The model decays by ``lam = exp2(-1 / h)`` once a row and
    the rebuild by ``exp((t - s) ln lam)``: one symbol for each platform
    call, ``LIBM u`` on ``lam`` and ``(LIBM + 1) u |ln lam|`` on ``ln
    lam``, enters every row's weight once per row of age, so the oldest
    rows are tilted most against the newest; the model's product and the
    rebuild's clock arithmetic and ``exp`` round once more per row.

    *Each side's own moment arithmetic.* The model's step: ``s`` from four
    operations, the product ``s delta``, a compensated add that is exact
    while the step is below the mean, ``7 u`` of ``s |delta|``; the
    covariance's ``a C + a b d_i d_j``, ``7 u`` of ``s |delta_i delta_j|``
    and ``2 u`` of ``|C|`` where the step is not absorbed (``s > u / 4``).
    The rebuild's ``average`` and ``cov`` over ``t + 1`` terms are fresh
    at every row: ``gamma_{t+4}`` of ``sum share |x_s|`` and
    ``gamma_{t+6}`` of ``sum share |x_s - mu| |x_s - mu|'`` (any order of
    summation, Higham section 3.1), the latter bounded through ``|x_s| +
    |mu|``, and they reach the chain only through that row's posterior.

    Returns, per quantity the test compares, the bound in the test's own
    measure: ``filtered`` and ``predicted`` absolute per row and state,
    ``loglik`` relative to ``1 + |loglik|`` per row, the learned ``means``
    and ``covs`` relative to ``1 + |x|``, ``counts`` relative to the largest
    count. ``detail``, when given, receives the final sensitivities
    (``jac``), the symbols' magnitudes (``mag``), the row each symbol
    belongs to (``row``) and the state's layout, for inspection."""
    x, w, m0 = s["x"], s["w"], s["m0"]
    n, d = x.shape
    k = m0.shape[0]
    rows = want["rows"]
    log_lam = np.log(0.5) / half_life
    eye = np.eye(d)
    gauss = d * np.log(2.0 * np.pi)
    # The state's error vector: each state's mean, moment matrix, ln W and
    # ln ridge, the counts, ln p.
    o_mu, o_c = 0, k * d
    o_w = o_c + k * d * d
    o_r = o_w + k
    o_a = o_r + k
    o_p = o_a + k * k
    # The stabilized prior's pooled matrix, under "full" and "diag": `psi` on
    # its diagonal, and under the pooled target `S` off it.
    o_s = o_p + k
    z = o_s + d * d
    prior = prior_shapes(cov)
    pooled = pooled_target(cov, s["c0"])

    def i_s(i: int, j: int) -> int:
        return o_s + i * d + j

    def i_mu(st: int, i: int) -> int:
        return o_mu + st * d + i

    def i_c(st: int, i: int, j: int) -> int:
        return o_c + (st * d + i) * d + j

    # The symbols: the two platform decay factors, then per row k each of
    # psi (the row's fresh density and filter error), chi (the joint's own),
    # zeta (the stored posterior's own rounding, uncentred), e1..e4 (the
    # weight's product, the weight's add, the share's product and division,
    # the ridge's division), d of the mean's step, d^2 of the covariance's,
    # and k^2 of the counts'; then d^2 of the prior's pooled matrix's step
    # (its diagonal, `psi`, alone off the pooled target) and one for its
    # weight's.
    per_row = k * (7 + d + d * d) + k * k + d * d + 1
    psi_parts = np.zeros((n, k, 4))
    big = 2 + n * per_row
    jac = np.zeros((z, big))
    mag = np.zeros(big)
    mag[0] = LIBM * U
    mag[1] = (LIBM + 1.0) * U * abs(log_lam)
    symbol_row = np.full(big, -1)
    used = 2
    out = {
        "filtered": np.zeros((n, k)),
        "predicted": np.zeros((n, k)),
        "loglik": np.zeros(n),
    }

    def fresh(t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The rebuild's own errors as row ``t`` reads the moments: numpy's
        ``average`` sums the ``t + 1`` weighted points in row order, so its
        error is ``u`` of each partial sum (Higham, (4.3)), the recent heavy
        rows in few of them; ``cov``'s BLAS dot sums in an order of its own,
        so ``gamma_t`` of its terms' magnitudes (Higham, section 3.1); the
        clock arithmetic and ``exp`` of each age; the weights' and the
        ridges' (relative)."""
        clock = (t - 1) * abs(log_lam) if t else 0.0
        flat = (2.0 * clock + LIBM) * U
        mu = np.abs(rows["means"][t])
        c = np.abs(rows["moments"][t])
        ordered = U * (1.0 + gamma(t + 3))
        f_w = flat + ordered * rows["ordered_w"][t]
        f_mu = ordered * rows["ordered"][t] + gamma(3) * rows["abs1"][t]
        f_mu = f_mu + (f_w + U)[:, None] * mu + flat * rows["dev1"][t]
        f_c = (gamma(t + 3) + flat) * rows["dev2"][t] + (3.0 * U + f_w[:, None, None] + flat) * c
        f_r = rows["ridges"][t] * ((2.0 * clock + LIBM + 1.0) * U + f_w)
        return f_mu, f_c, f_w, f_r

    for t in range(n):
        mu, c, totals = rows["means"][t], rows["moments"][t], rows["totals"][t]
        ridge, sigma = rows["ridges"][t], rows["sigma"][t]
        counts, pi = rows["counts"][t], rows["pi"][t]
        p, pred = want["filtered"][t], want["predicted"][t]
        # This row's symbols, appended as unit rows of an augmented Jacobian.
        new = used + np.arange(per_row)
        symbol_row[new] = t
        s_psi, s_chi, s_zeta = new[:k], new[k : 2 * k], new[2 * k : 3 * k]
        s_e = new[3 * k : 7 * k].reshape(k, 4)
        s_mu = new[7 * k : 7 * k + k * d].reshape(k, d)
        s_c = new[7 * k + k * d : 7 * k + k * d + k * d * d].reshape(k, d, d)
        s_a = new[7 * k + k * d + k * d * d : 7 * k + k * d + k * d * d + k * k].reshape(k, k)
        s_s = new[7 * k + k * d + k * d * d + k * k : per_row - 1].reshape(d, d)
        s_v = new[per_row - 1]
        width = used + per_row
        aug = np.zeros((z + per_row, width))
        aug[:z, :used] = jac[:, :used]
        aug[z:, used:width] = np.eye(per_row)
        unit = np.eye(z + per_row)

        fresh_rows = unit[z:]

        # Ageing: the states from the second row on, the counts from the
        # first, each by the model's factor against the rebuild's ages.
        tilt = np.zeros(width)
        tilt[0], tilt[1] = 1.0, -1.0
        if t >= 2:
            for st in range(k):
                aug[o_w + st] += tilt + aug[z + s_e[st, 0] - used]
                mag[s_e[st, 0]] = U
        if t >= 1:
            for kk in range(k):
                for ll in range(k):
                    aug[o_a + kk * k + ll] += counts[kk, ll] * (tilt + aug[z + s_a[kk, ll] - used])
                    mag[s_a[kk, ll]] = 2.0 * U * counts[kk, ll]
        # The covariances as read, as functionals of the state, and their
        # fresh errors; the densities' functionals and the rows' symbols.
        f_mu, f_c, f_w, f_r = fresh(t)
        share = totals / totals.sum()
        sig_fun = np.zeros((k, d, d, z + per_row))
        sig_fresh = np.zeros((k, d, d))
        psi = rows["psi"][t]
        keep = rows["keep"][t]
        big_s = rows["pooled"][t]
        for st in range(k):
            if prior:
                # `m C + a Psi`, `m = W / (W + P0)`, `a = 1 - m`, `W` the
                # weight after the row's decay: `dm = m a dln W`, `da = -dm`.
                # `Psi` is `diag(psi)`, and under the pooled target `keep S`
                # off its diagonal, `keep = V / (V + P0)` with `V` each
                # side's own recursion (its error a fresh one of the read,
                # `(t + 1) (LIBM + 3) u` of `ln V` and `1 - keep` of that on
                # `keep`), and `R`'s products and roots another `8 u`. The
                # row's own decay is a platform's `exp2`, which either side
                # may round off by `LIBM u` of it, as a fresh error of the
                # row's read.
                m_st = rows["shrink"][t, st]
                a_st = 1.0 - m_st
                for i in range(d):
                    for j in range(d):
                        if cov == "diag" and i != j:
                            continue
                        off = pooled and i != j
                        target = psi[i] if i == j else (keep * big_s[i, j] if off else 0.0)
                        lean = m_st * a_st * (c[st, i, j] - target)
                        sig_fun[st, i, j, i_c(st, i, j)] = m_st
                        sig_fun[st, i, j, o_w + st] += lean
                        sig_fresh[st, i, j] = (
                            m_st * f_c[st, i, j]
                            + 4.0 * U * abs(sigma[st, i, j])
                            + (LIBM * U if t else 0.0) * abs(lean)
                        )
                        if off:
                            sig_fun[st, i, j, i_s(i, j)] += a_st * keep
                            v_err = (t + 1.0) * (LIBM + 3.0) * U * (1.0 - keep)
                            sig_fresh[st, i, j] += a_st * abs(target) * (v_err + 8.0 * U)
                    sig_fun[st, i, i, i_s(i, i)] += a_st
                    sig_fresh[st, i, i] += a_st * psi[i] * (f_w[st] + 3.0 * U)
                continue
            for i in range(d):
                for j in range(d):
                    if cov == "diag" and i != j:
                        continue
                    sig_fun[st, i, j, i_c(st, i, j)] = 1.0
                    sig_fresh[st, i, j] = f_c[st, i, j]
                sig_fun[st, i, i, o_r + st] += ridge[st]
                sig_fresh[st, i, i] += f_r[st]
        if cov == "tied":
            each = np.abs(c + ridge[:, None, None] * eye)
            pooled = np.einsum("s,sijz->ijz", share, sig_fun)
            pooled_fresh = np.einsum("s,sij->ij", share, sig_fresh)
            for st in range(k):
                d_share = np.zeros(z + per_row)
                d_share[o_w + st] += share[st]
                d_share[o_w : o_w + k] -= share[st] * share
                pooled = pooled + each[st][:, :, None] * d_share
                pooled_fresh = pooled_fresh + each[st] * share[st] * (f_w[st] + f_w.max())
            pooled_fresh = pooled_fresh + 2.0 * gamma(k + 2) * np.abs(sigma[0])
            sig_fun = np.broadcast_to(pooled, sig_fun.shape)
            sig_fresh = np.broadcast_to(pooled_fresh, sig_fresh.shape)
        logf = np.zeros(k)
        f_fun = np.zeros((k, z + per_row))
        for st in range(k):
            delta = x[t] - mu[st]
            y = np.linalg.solve(sigma[st], delta)
            inv = np.linalg.inv(sigma[st])
            q = float(delta @ y)
            logf[st] = -0.5 * (gauss + np.linalg.slogdet(sigma[st])[1] + q)
            grad_sigma = -0.5 * (inv - np.outer(y, y))
            f_fun[st, i_mu(st, 0) : i_mu(st, 0) + d] = y
            f_fun[st] += np.einsum("ij,ijz->z", grad_sigma, sig_fun[st])
            read = float(np.abs(y) @ f_mu[st]) + float(np.sum(np.abs(grad_sigma) * sig_fresh[st]))
            cholesky = density_rounding(sigma[st], y, delta, eigen=False)
            eigen = density_rounding(sigma[st], y, delta, eigen=True)
            filter_round = gamma(k) + (LIBM + 2.0) * U * (abs(np.log(pred[st])) + abs(logf[st]))
            mag[s_psi[st]] = read + 2.0 * (cholesky + filter_round + gamma(k + 2))
            psi_parts[t, st] = (
                float(np.abs(y) @ f_mu[st]),
                float(np.sum(np.abs(grad_sigma) * sig_fresh[st])),
                2.0 * cholesky,
                2.0 * filter_round,
            )
            mag[s_chi[st]] = eigen + 2.0 * gamma(k * k + 2)
        mag[s_chi] += 2.0 * (LIBM + 2.0) * U * (np.abs(logf) + abs(logf.max()))
        # ln Pi and ln p~ as functionals; a_l = ln p~_l + ln f_l + psi_l.
        row_sum = counts.sum(axis=1) + k * TAU
        ln_pi = np.zeros((k, k, z + per_row))
        for kk in range(k):
            for ll in range(k):
                ln_pi[kk, ll, o_a + kk * k + ll] += 1.0 / (counts[kk, ll] + TAU)
                ln_pi[kk, ll, o_a + kk * k : o_a + kk * k + k] -= 1.0 / row_sum[kk]
        weight = p[:, None] * pi / pred[None, :]
        ln_pred = np.einsum("kl,kz->lz", weight, unit[o_p : o_p + k]) + np.einsum(
            "kl,klz->lz", weight, ln_pi
        )
        a_fun = ln_pred + f_fun + unit[z + s_psi - used]
        scaled = np.exp(logf - logf.max())
        post = pred * scaled / float(pred @ scaled)
        # The outputs the row reports, each in the test's own measure.
        filt = p[:, None] * aug[o_p : o_p + k]
        out["filtered"][t] = np.abs(filt) @ mag[:width]
        out["predicted"][t] = np.abs(pred[:, None] * (ln_pred @ aug)) @ mag[:width]
        out["predicted"][t] += 2.0 * gamma(k) * pred
        loglik = float(np.abs((post @ a_fun) @ aug) @ mag[:width])
        loglik += 2.0 * gamma(k + 1) + 2.0 * LIBM * U * abs(want["loglik"][t])
        out["loglik"][t] = loglik / (1.0 + abs(want["loglik"][t]))
        if w[t] <= 0.0:
            jac[:, :width] = aug[:z]
            used = width
            continue
        # The learning step as a linear map of the augmented state.
        # The posterior's log error, centred, plus each stored component's
        # own rounding, which a centred error gives the dominant component
        # at no weight: each side normalizes at the magnitude of ``ln p~_l
        # f_l`` and ``ln Z`` (hmmlearn's ``a_l - (max + ln sum exp(a -
        # max))``, the model's ``exp(v_l - top)``), then its exp, sum and
        # division.
        ln_post = a_fun - post @ a_fun + unit[z + s_zeta - used]
        mag[s_zeta] = 2.0 * (
            (LIBM + 2.0) * U * (np.abs(np.log(pred) + logf) + abs(want["loglik"][t]))
            + gamma(k + 1)
            + LIBM * U
        )
        step = np.zeros((z, z + per_row))
        step[o_p : o_p + k] = ln_post
        shares = w[t] * post / rows["totals"][t + 1]
        for st in range(k):
            sh = shares[st]
            w_aged = unit[o_w + st]
            e1, e2, e3, e4 = (fresh_rows[s_e[st, i] - used] for i in range(4))
            mag[s_e[st, 1]], mag[s_e[st, 2]], mag[s_e[st, 3]] = U, 2.0 * U, U
            ln_share = (1.0 - sh) * (ln_post[st] - w_aged) - e2 + e3
            step[o_w + st] = (1.0 - sh) * w_aged + sh * ln_post[st] + e2
            step[o_r + st] = unit[o_r + st] + sh * (w_aged - ln_post[st]) - e2 - e4
            delta = x[t] - mu[st]
            for i in range(d):
                step[i_mu(st, i)] = (1.0 - sh) * unit[i_mu(st, i)] + sh * delta[i] * ln_share
                step[i_mu(st, i)] += fresh_rows[s_mu[st, i] - used]
                mag[s_mu[st, i]] = 7.0 * U * sh * abs(delta[i])
                for j in range(d):
                    coef = sh * ((1.0 - 2.0 * sh) * delta[i] * delta[j] - c[st, i, j])
                    step[i_c(st, i, j)] = (1.0 - sh) * unit[i_c(st, i, j)] + coef * ln_share
                    step[i_c(st, i, j)] -= sh * (1.0 - sh) * delta[i] * unit[i_mu(st, j)]
                    step[i_c(st, i, j)] -= sh * (1.0 - sh) * delta[j] * unit[i_mu(st, i)]
                    step[i_c(st, i, j)] += fresh_rows[s_c[st, i, j] - used]
                    mag[s_c[st, i, j]] = 7.0 * U * sh * abs(delta[i] * delta[j]) + 2.0 * U * min(
                        1.0, 4.0 * sh / U
                    ) * abs(c[st, i, j] + sh * delta[i] * delta[j])
        if prior:
            # The prior's scale takes the row: `e_i = sum_l post_l
            # (x_i - mu_li)^2`, winsorized, `e'_i = min(e_i, CAP psi_i) /
            # KAPPA`, and `psi' = (1 - b) psi + b e'`, `b = w / V'`; under the
            # pooled target `S' = (1 - b) S + b E'`, `E'_ij = r_i r_j E_ij /
            # KAPPA` with `E_ij = sum_l post_l (x_i - mu_li)(x_j - mu_lj)` and
            # `r_i = min(1, sqrt(CAP psi_i / e_i))`, so `dE'_ij = E'_ij (dln
            # r_i + dln r_j) + r_i r_j dE_ij / KAPPA`, `dln r_i = (dpsi_i /
            # psi_i - de_i / e_i) / 2` where it clips and 0 where it does not.
            # `min` is continuous, so either side of a clip bounds to first
            # order. Its weight `V` is each side's own recursion over the
            # rows' weights and the slow decay's `exp2`, `t + 1` steps of a
            # few roundings each: one symbol a row on `ln b`.
            b = w[t] / rows["slow"][t + 1]
            dev = x[t] - mu
            e = post @ dev**2
            clipped = e > CAP * psi
            r = np.where(clipped, np.sqrt(CAP * psi / np.where(clipped, e, 1.0)), 1.0)
            big_e = np.einsum("s,si,sj->ij", post, dev, dev)
            mag[s_v] = (t + 1.0) * (LIBM + 3.0) * U

            # `dE_ij` for every pair the step reads.
            d_moment: dict[tuple[int, int], np.ndarray] = {}
            for i in range(d):
                for j in range(d):
                    if i != j and not pooled:
                        continue
                    acc = np.zeros(z + per_row)
                    for st in range(k):
                        acc += post[st] * dev[st, i] * dev[st, j] * ln_post[st]
                        acc -= post[st] * dev[st, i] * unit[i_mu(st, j)]
                        acc -= post[st] * dev[st, j] * unit[i_mu(st, i)]
                    d_moment[i, j] = acc

            d_ln_r = [
                0.5 * (unit[i_s(i, i)] / psi[i] - d_moment[i, i] / e[i])
                if clipped[i]
                else np.zeros(z + per_row)
                for i in range(d)
            ]
            for i in range(d):
                for j in range(d):
                    if i != j and not pooled:
                        continue
                    if i == j:
                        e_w = min(e[i], CAP * psi[i]) / KAPPA
                        d_e = (CAP * unit[i_s(i, i)] if clipped[i] else d_moment[i, i]) / KAPPA
                        held = psi[i]
                    else:
                        e_w = r[i] * r[j] * big_e[i, j] / KAPPA
                        d_e = e_w * (d_ln_r[i] + d_ln_r[j]) + r[i] * r[j] * d_moment[i, j] / KAPPA
                        held = rows["pooled"][t][i, j]
                    step[i_s(i, j)] = (1.0 - b) * unit[i_s(i, j)] + b * d_e
                    step[i_s(i, j)] += b * (e_w - held) * fresh_rows[s_v - used]
                    step[i_s(i, j)] += fresh_rows[s_s[i, j] - used]
                    mag[s_s[i, j]] = 4.0 * U * (abs(held) + b * abs(e_w)) + (
                        gamma(k + 2) + 4.0 * U
                    ) * b * abs(e_w)
        xi = rows["joints"][t]
        ln_xi = np.zeros((k, k, z + per_row))
        for kk in range(k):
            for ll in range(k):
                ln_xi[kk, ll] = unit[o_p + kk] + ln_pi[kk, ll] + f_fun[ll]
                ln_xi[kk, ll] += fresh_rows[s_psi[ll] - used] + fresh_rows[s_chi[ll] - used]
        ln_xi = ln_xi - np.einsum("kl,klz->z", xi, ln_xi)
        for kk in range(k):
            for ll in range(k):
                step[o_a + kk * k + ll] = (
                    unit[o_a + kk * k + ll] + w[t] * xi[kk, ll] * ln_xi[kk, ll]
                )
        jac[:, :width] = step @ aug
        used = width
    f_mu, f_c, _, _ = fresh(n)
    d_mean = np.abs(jac[o_mu:o_c, :used]) @ mag[:used] + f_mu.ravel()
    d_cov = np.abs(jac[o_c:o_w, :used]) @ mag[:used] + f_c.ravel()
    out["means"] = d_mean.reshape(k, d) / (1.0 + np.abs(want["means"]))
    out["covs"] = d_cov.reshape(k, d, d) / (1.0 + np.abs(want["covs"]))
    final = want["counts"]
    clock = (n - 1) * abs(log_lam)
    d_counts = np.abs(jac[o_a:o_p, :used]) @ mag[:used]
    d_counts += ((2.0 * clock + LIBM + 3.0) * U + gamma(n + 3)) * final.ravel()
    out["counts"] = d_counts.reshape(k, k) / final.max()
    if detail is not None:
        detail.update(
            jac=jac[:, :used],
            mag=mag[:used],
            row=symbol_row[:used],
            layout=(o_mu, o_c, o_w, o_r, o_a, o_p, o_s),
            psi_parts=psi_parts,
        )
    return out


def test_numpy_sums_rows_in_order():
    """The premise of the bound's ``average`` term: numpy reduces a
    two-dimensional array over its rows one row after another, first to
    last (its pairwise summation serves a contiguous inner reduce only), so
    the rounding of each partial sum is the error, and the oldest, lightest
    rows come first. ``1e16`` then 298 ones then ``-1e16`` sum to 0 in that
    order; a pairwise or reordered sum keeps some of the ones."""
    a = np.ones((300, 2))
    a[0], a[-1] = 1e16, -1e16
    assert a.sum(axis=0).tolist() == [0.0, 0.0]
    assert (np.average(a, axis=0, weights=np.ones(300)) == 0.0).all()
    a[0], a[-2], a[-1] = 1.0, 1e16, -1e16
    assert a.sum(axis=0).tolist() == [298.0, 298.0]


ledger.guard(
    "hmm_online_em",
    lambda: [
        model_run(hmm_stream(seed, k), hl, cov) for seed in range(10) for cov, k, hl in EM_CASES
    ],
    oracles=["hmmlearn", "scipy", "numpy"],
    bits=52,
)


def em_errors(seed: int, cov: str, k: int, half_life: float) -> dict[str, float]:
    """Each quantity's worst error against the rule rebuilt, over its derived
    bound (:func:`rule_error_bound`; at most 1 passes), the bound floored at
    one rounding ``u`` where the two sides agree to the bit; and two numbers
    that show the paths ran: how far the learned means moved from the given
    ones, and the largest count."""
    s = hmm_stream(seed, k)
    out, learned = model_run(s, half_life, cov)
    # A row of weight 0 counts in no clock (hard rule 9): the rule, whose
    # clock steps a row at a time, is rebuilt on the rows that count, and
    # the model's rows of positive weight are held to it.
    kept = s["w"] > 0.0
    counted = {**s, "x": s["x"][kept], "w": s["w"][kept]}
    out = out.filter(pl.Series(kept))
    want = rule_from_scratch(counted, half_life, cov)
    bound = rule_error_bound(counted, half_life, cov, want)

    def over(error: np.ndarray, key: str) -> float:
        return float((error / np.maximum(bound[key], U)).max())

    def rel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.abs(a - b) / (1.0 + np.abs(b))

    # Under "diag" a state keeps its variances alone: the diagonal is compared.
    covs = want["covs"] * np.eye(s["m0"].shape[1]) if cov == "diag" else want["covs"]

    filtered = out.select(f"filtered_state{j}" for j in range(k)).to_numpy()
    predicted = out.select(f"predicted_state{j}" for j in range(k)).to_numpy()
    return {
        "filtered": over(np.abs(filtered - want["filtered"]), "filtered"),
        "predicted": over(np.abs(predicted - want["predicted"]), "predicted"),
        "loglik": over(rel(out["loglik"].to_numpy(), want["loglik"]), "loglik"),
        "means": over(rel(learned["means"], want["means"]), "means"),
        "covs": over(rel(learned["covs"], covs), "covs"),
        "counts": over(np.abs(learned["counts"] - want["counts"]) / want["counts"].max(), "counts"),
        "moved": float(np.abs(learned["means"] - s["m0"]).max()),
        "largest_count": float(want["counts"].max()),
    }


ERRORS = ("filtered", "predicted", "loglik", "means", "covs", "counts")


class TestOnlineEmIsItsRuleRebuilt:
    """Under a finite half-life, the learned states and transitions and the
    filter that reads them are the rule rebuilt with hmmlearn, scipy and
    numpy, on uneven and zero row weights, each quantity within the error
    bound derived from the rule's own conditioning at each row."""

    @pytest.mark.parametrize(("cov", "k", "half_life"), EM_CASES)
    def test_one_seed(self, cov, k, half_life):
        e = em_errors(0, cov, k, half_life)
        print({key: f"{v:.3g}" for key, v in e.items()})
        assert e["moved"] > 0.3 and e["largest_count"] > 1.0
        assert max(e[key] for key in ERRORS) <= 1.0, e

    @pytest.mark.oracle_grid(reason="50 seeds x 8 cases, the rule rebuilt from scratch per row")
    def test_fifty_seeds(self):
        rows = [em_errors(seed, *case) for seed in SEEDS for case in EM_CASES]
        worst = np.array([max(r[key] for key in ERRORS) for r in rows])
        p95 = np.quantile(worst, 0.95)
        print(f"worst over its bound {worst.max():.3g}, 95th percentile {p95:.3g}")
        print(f"least move {min(r['moved'] for r in rows):.3g}")
        ledger.record("hmm_online_em", "error_over_tolerance", worst, floor=0.05)
        assert min(r["moved"] for r in rows) > 0.1
        assert worst.max() <= 1.0


#: (covariance, states, half-life) with the states given at covariances of
#: their own: both shapes that take the prior, a short memory and a long one.
GIVEN_CASES = [("full", 2, 30.0), ("full", 3, 300.0), ("diag", 3, 30.0), ("diag", 2, 300.0)]

#: Every row's filtered and predicted probabilities, absolute; its
#: log-likelihood and the learned means and covariances, relative to ``1 +
#: |value|``; the learned counts, relative to the largest. Measured
#: 2026-11-20 over five seeds of ``GIVEN_CASES`` (aarch64, macOS): the
#: worst 7.4e-15 (the counts of ``"diag"`` at two states and a half-life of
#: 300). The rule amplifies the two sides' rounding where a state's weight
#: has decayed far below a row's (the module's docstring: the diagonal
#: prior's rule measured 1e-11 on one platform and 4e-10 on another), so
#: the bound leaves that for another platform's last bits.
GIVEN_TOL = 2e-9


def given_errors(seed: int, cov: str, k: int, half_life: float) -> dict[str, float]:
    """:func:`em_errors` with the states given at covariances of their own
    (``hmm_stream(own=True)``), each error as it is, not over a bound."""
    s = hmm_stream(seed, k, own=True)
    assert given_shape(s["c0"], cov) is not None
    out, learned = model_run(s, half_life, cov)
    # The rule rebuilt on the rows that count (hard rule 9), as em_errors.
    kept = s["w"] > 0.0
    s = {**s, "x": s["x"][kept], "w": s["w"][kept]}
    out = out.filter(pl.Series(kept))
    want = rule_from_scratch(s, half_life, cov)

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float((np.abs(a - b) / (1.0 + np.abs(b))).max())

    covs = want["covs"] * np.eye(s["m0"].shape[1]) if cov == "diag" else want["covs"]
    filtered = out.select(f"filtered_state{j}" for j in range(k)).to_numpy()
    predicted = out.select(f"predicted_state{j}" for j in range(k)).to_numpy()
    return {
        "filtered": float(np.abs(filtered - want["filtered"]).max()),
        "predicted": float(np.abs(predicted - want["predicted"]).max()),
        "loglik": rel(out["loglik"].to_numpy(), want["loglik"]),
        "means": rel(learned["means"], want["means"]),
        "covs": rel(learned["covs"], covs),
        "counts": float(np.abs(learned["counts"] - want["counts"]).max() / want["counts"].max()),
        "moved": float(np.abs(learned["means"] - s["m0"]).max()),
    }


class TestGivenCovariancesAreEachStatesPrior:
    """With the states given at covariances of their own, each state's
    prior is the matrix it was given, rescaled by the tracked ``psi``: the
    filter and what it learns are that rule rebuilt with hmmlearn, scipy
    and numpy, row by row, as :class:`TestOnlineEmIsItsRuleRebuilt` rebuilds
    the diagonal prior's."""

    @pytest.mark.parametrize(("cov", "k", "half_life"), GIVEN_CASES)
    def test_five_seeds(self, cov, k, half_life):
        rows = [given_errors(seed, cov, k, half_life) for seed in range(5)]
        worst = {key: max(r[key] for r in rows) for key in ERRORS}
        print({key: f"{v:.3g}" for key, v in worst.items()})
        assert min(r["moved"] for r in rows) > 0.1
        assert max(worst.values()) <= GIVEN_TOL, worst

    def test_the_diagonal_prior_is_another_rule(self):
        """The check has teeth: the same rows against the rule with the
        pooled variance on the diagonal for every state, the prior of a
        model seeded from its rows, part by far more than the tolerance."""
        s = hmm_stream(0, 2, own=True)
        out, _ = model_run(s, 30.0, "full")
        plain = dict(s, c0=np.array([np.eye(2)] * 2))
        other = rule_from_scratch(plain, 30.0, "full")
        filtered = out.select(f"filtered_state{j}" for j in range(2)).to_numpy()
        assert np.abs(filtered - other["filtered"]).max() > 1e-3


# --- the limit at half_life = inf against Baum-Welch ------------------------------


def long_stream(seed: int, n: int, k: int = 3, d: int = 2) -> dict[str, Any]:
    """A sticky chain over ``k`` states whose means sit on a circle of radius
    3 (5.2 apart), with random covariances of standard deviation 0.63 to
    about 1: its rows, the true parameters, and a start ``0.7`` off the
    true means."""
    rng = np.random.default_rng(seed)
    pi = np.full((k, k), 0.05 / (k - 1))
    np.fill_diagonal(pi, 0.95)
    pi *= rng.uniform(0.7, 1.3, (k, k))
    pi /= pi.sum(axis=1, keepdims=True)
    angle = np.arange(k) * 2.0 * np.pi / k
    means = 3.0 * np.c_[np.cos(angle), np.sin(angle)]
    a = rng.normal(size=(k, d, d)) * SPREAD
    covs = a @ a.transpose(0, 2, 1) + 0.4 * np.eye(d)
    state = np.zeros(n, dtype=int)
    state[0] = rng.integers(k)
    for t in range(1, n):
        state[t] = rng.choice(k, p=pi[state[t - 1]])
    noise = np.einsum("tij,tj->ti", np.linalg.cholesky(covs)[state], rng.normal(size=(n, d)))
    return {
        "x": means[state] + noise,
        "w": np.ones(n),
        "pi": pi,
        "means": means,
        "covs": covs,
        "m0": means + rng.normal(0.0, 0.7, (k, d)),
        "c0": np.array([np.eye(d)] * k),
    }


#: The scale of each state's random covariance beyond its floor of 0.4.
SPREAD = 0.2

#: Rows of each long stream.
LONG_ROWS = 20_000

ledger.guard(
    "hmm_batch_limit",
    lambda: [model_run(long_stream(seed, LONG_ROWS), np.inf)[1] for seed in range(10)],
    oracles=["hmmlearn"],
)


def batch_limit(seed: int) -> dict[str, float]:
    """The learned parameters at ``half_life = inf`` against hmmlearn's
    Baum-Welch on the same rows, each over its tolerance (at most 1 passes).

    The two estimators read the same rows, so their difference is not a
    sampling error; it is two terms, each bounded here.

    1. *The rule's definition.* Batch EM attributes each row by its smoothed
       posterior, the rule by its filtered one. At hmmlearn's fit, one
       M-step on the filtered posteriors (a forward pass over scipy's
       densities) against the fit itself is that gap, computed, not assumed.
    2. *The online transient.* The rule reads row ``s`` under the parameters
       of ``s - 1`` rows, which miss the fixed point by about their standard
       error ``sigma / sqrt(s)``; a responsibility moves by at most its
       parameters' error over the states' separation, under 1 here, so the
       average over ``n`` rows is at most ``sum_s sigma / sqrt(s) / n = 2
       sigma / sqrt(n)``: twice each parameter's standard error at ``n``
       rows. The given pair, one row's weight among ``n``, and the
       pseudo-count ``tau`` per cell move the parameters by ``O(1/n)``,
       inside that.

    The second term needs the rule to settle at ``1/sqrt(n)``. At
    ``half_life = inf`` it is a stochastic approximation with step ``w /
    W``, about ``1/n``, which settles as ``n^-lambda`` when ``lambda``, the
    least share of the information the states' attribution leaves observed
    (one minus the batch EM's rate), is below 1/2. States that overlap
    lower it: at ``SPREAD = 0.5`` one stream in fifty (seed 13, a state of
    variance 1.9 reaching toward another) still held a covariance 0.09 off
    Baum-Welch's after 200,000 rows, at neither fixed point, and one batch
    step of the filtered rule from where the model stood landed on
    Baum-Welch's fit to 4 digits: rows attributed while the states were
    young are never revisited at an infinite half-life, and with steps of
    ``1/n`` their weight fades slowly. The states here are separated (5.2
    apart at standard deviations up to about 1), where the attribution is
    nearly certain and the rule settles fast.

    The standard errors are each state's at its smoothed weight ``n_l``:
    ``sqrt(Sigma_ii / n_l)`` for a mean, ``sqrt((Sigma_ii Sigma_jj +
    Sigma_ij^2) / n_l)`` for a covariance entry, and ``sqrt(Pi_kl (1 -
    Pi_kl) / n_k)`` for a transition."""
    s = long_stream(seed, LONG_ROWS)
    x = s["x"]
    k, d = s["means"].shape
    _, learned = model_run(s, np.inf)
    counts = learned["counts"]
    learned_pi = (counts + TAU) / (counts + TAU).sum(axis=1, keepdims=True)
    batch = GaussianHMM(
        n_components=k, covariance_type="full", init_params="", n_iter=500, tol=1e-10
    )
    batch.startprob_ = np.full(k, 1.0 / k)
    batch.transmat_, batch.means_, batch.covars_ = s["pi"], s["means"], s["covs"]
    batch.fit(x)
    assert batch.monitor_.converged
    smoothed = batch.predict_proba(x)
    logf = np.column_stack(
        [multivariate_normal(batch.means_[st], batch.covars_[st]).logpdf(x) for st in range(k)]
    )
    filtered = np.zeros_like(smoothed)
    xi = np.zeros((k, k))
    p = batch.startprob_
    for t in range(len(x)):
        prior = p @ batch.transmat_ if t else p
        if t:
            joint = p[:, None] * batch.transmat_ * np.exp(logf[t] - logf[t].max())[None, :]
            xi += joint / joint.sum()
        post = np.log(prior) + logf[t]
        filtered[t] = p = np.exp(post - logsumexp(post))

    def m_step(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        means = np.array([np.average(x, axis=0, weights=r[:, st]) for st in range(k)])
        covs = np.array([np.cov(x, rowvar=False, aweights=r[:, st], bias=True) for st in range(k)])
        return means, covs

    means_f, covs_f = m_step(filtered)
    pi_f = xi / xi.sum(axis=1, keepdims=True)
    n_l = smoothed.sum(axis=0)
    var = np.diagonal(batch.covars_, axis1=1, axis2=2)
    se_mean = np.sqrt(var / n_l[:, None])
    se_cov = np.sqrt((var[:, :, None] * var[:, None, :] + batch.covars_**2) / n_l[:, None, None])
    se_pi = np.sqrt(batch.transmat_ * (1.0 - batch.transmat_) / n_l[:, None])

    def over(got: np.ndarray, fit: np.ndarray, gap_at: np.ndarray, se: np.ndarray) -> float:
        return float((np.abs(got - fit) / (np.abs(gap_at - fit) + 2.0 * se)).max())

    return {
        "means": over(learned["means"], batch.means_, means_f, se_mean),
        "covs": over(learned["covs"], batch.covars_, covs_f, se_cov),
        "transitions": over(learned_pi, batch.transmat_, pi_f, se_pi),
        "moved": float(np.abs(learned["means"] - s["m0"]).max()),
    }


LIMITS = ("means", "covs", "transitions")


class TestTheLimitIsBaumWelch:
    """At ``half_life = inf``, on 20,000 rows, the learned means,
    covariances and transitions are hmmlearn's Baum-Welch fit within the
    filtered-versus-smoothed gap and twice their standard errors."""

    def test_one_seed(self):
        r = batch_limit(0)
        print({key: f"{v:.3g}" for key, v in r.items()})
        assert r["moved"] > 0.3
        assert max(r[key] for key in LIMITS) <= 1.0, r

    @pytest.mark.oracle_grid(reason="50 streams of 20,000 rows against Baum-Welch")
    def test_fifty_seeds(self):
        rows = [batch_limit(seed) for seed in SEEDS]
        for key in LIMITS:
            values = [r[key] for r in rows]
            print(
                f"{key}: worst {max(values):.3g}, 95th percentile {np.quantile(values, 0.95):.3g}"
            )
            ledger.record("hmm_batch_limit", f"{key}_over_tolerance", values)
        assert max(max(r[key] for key in LIMITS) for r in rows) <= 1.0


def factor_errors(
    seed: int, d: int, prior_rows: float | None, bound: bool = True
) -> dict[str, float]:
    """`em_errors`' filter quantities, and the learned means, where the model
    keeps each state's covariance as a Cholesky factor (13 features and
    more) or weighs its prior as ``prior_rows`` rows: every row's
    ``filtered_state``, ``predicted_state`` and ``loglik`` and the means
    after the last, against the rule rebuilt with hmmlearn, scipy and numpy,
    each over its derived bound; with ``bound`` false, the gaps alone.

    The bound's sensitivities are dense, one row per state coordinate and
    one column per rounding symbol of every row, so they grow as ``d^4``
    times the rows: at 20 features a 2 GiB matrix beside its augmented copy
    and their product, a peak of 14 to 22 GB at 13 to 20 features (macOS,
    one process), which exhausted a Windows CI runner's memory beside the
    other workers. The bound is of the exact rule's rounding, which the
    factor form departs from by design (its gaps stood at 1e9 to 1e11 of
    it), so a caller that asserts only the gaps asks for none: 0.26 GB."""
    s = hmm_stream(seed, 2, n=200, d=d)
    features = [f"x{i}" for i in range(d)]
    spec = rp.spec.hmm(
        "h",
        features=features,
        n_components=2,
        precision_prior=RIDGE,
        covariance_type="full",
        half_life=30.0,
        means=s["m0"].ravel().tolist(),
        covs=s["c0"].ravel().tolist(),
        weight="w",
        **({} if prior_rows is None else {"prior_rows": prior_rows}),
    )
    frame = pl.DataFrame({f: s["x"][:, i] for i, f in enumerate(features)}).with_columns(w=s["w"])
    bank = rp.ModelBank([spec])
    out = bank.fit_predict(frame)["h"].struct.unnest()
    model = json.loads(bank.write_json())["states"][0][0][1]["models"][0]["model"]["Hmm"]
    states = model["factor_states"] if d >= 13 else model["states"]
    assert len(states) == 2, sorted(k for k in model if model[k])
    kept = s["w"] > 0.0
    counted = {**s, "x": s["x"][kept], "w": s["w"][kept]}
    out = out.filter(pl.Series(kept))
    want = rule_from_scratch(counted, 30.0, "full", prior_rows)
    means = np.array([st["m"] for st in states])
    filtered = out.select(f"filtered_state{j}" for j in range(2)).to_numpy()
    predicted = out.select(f"predicted_state{j}" for j in range(2)).to_numpy()
    rel = np.abs(out["loglik"].to_numpy() - want["loglik"]) / (1.0 + np.abs(want["loglik"]))
    gaps = {
        "moved": float(np.abs(means - s["m0"]).max()),
        "filtered_gap": float(np.abs(filtered - want["filtered"]).max()),
        "loglik_gap": float(rel.max()),
        "means_gap": float((np.abs(means - want["means"]) / (1.0 + np.abs(want["means"]))).max()),
    }
    if not bound:
        return gaps
    limit = rule_error_bound(counted, 30.0, "full", want)

    def over(error: np.ndarray, key: str) -> float:
        return float((error / np.maximum(limit[key], U)).max())

    return {
        "filtered": over(np.abs(filtered - want["filtered"]), "filtered"),
        "predicted": over(np.abs(predicted - want["predicted"]), "predicted"),
        "loglik": over(rel, "loglik"),
        "means": over(np.abs(means - want["means"]) / (1.0 + np.abs(want["means"])), "means"),
        **gaps,
    }


@pytest.mark.parametrize("prior_rows", [0.5, 25.0])
def test_a_prior_of_its_own_weight_is_the_rule_rebuilt(prior_rows):
    """Every oracle test above weighs the prior as ``d`` rows, its default:
    a ``prior_rows`` of its own had none (PLAN 578j, TEST-6). Each quantity
    within the bound the rule's own conditioning gives."""
    e = factor_errors(0, 2, prior_rows)
    print({key: f"{v:.3g}" for key, v in e.items()})
    assert e["moved"] > 0.1
    assert max(e[k] for k in ("filtered", "predicted", "loglik", "means")) <= 1.0, e


@pytest.mark.extended(reason="the rule rebuilt with its error bound at 13 to 20 features")
@pytest.mark.parametrize(("d", "prior_rows"), [(13, None), (16, None), (20, None), (13, 40.0)])
def test_the_factor_form_is_near_the_rule_rebuilt(d, prior_rows):
    """From 13 features a state keeps a Cholesky factor and moves the prior's
    share of ``Sigma_l`` back only when a coordinate leaves 1/16 of its
    target, so it is not the exact rule but near it (the builder's account),
    and no oracle reached it (PLAN 578j, TEST-6). Against the rule rebuilt
    with hmmlearn, scipy and numpy, over 200 rows at a half-life of 30, two
    states: measured on seed 0 at 13, 16 and 20 features (and 13 at 40
    prior rows), a filtered posterior parted by at most 0.146, a
    log-likelihood by 0.020 of ``1 + |loglik|`` and a mean by 0.014 of ``1 +
    |mean|``; held at 0.2, 0.03 and 0.02. Under the pooled target (review
    584, M2-2) each feature's scale within ``sqrt(1 +/- 1/16)`` of its
    target bounds no quadratic form where the states' features are strongly
    correlated, as these are, and the posterior parted by up to 0.27; the
    prior now also moves where the coordinates' ratios spread past
    ``2 tau / sqrt(kappa(R))`` (M2b), which bounds the quadratic form's
    move by ``tau``. Under ``diag(psi)`` the same rows parted by at most
    0.050, 0.021 and 0.011. The builder's 0.009 was measured over 2,000
    rows, where the data outweighs the prior. Held to the gaps against the
    rebuilt rule, which is the whole assertion, so the rounding bound,
    whose memory grows as ``d^4`` times the rows, is not formed."""
    e = factor_errors(0, d, prior_rows, bound=False)
    print({key: f"{v:.3g}" for key, v in e.items()})
    assert e["moved"] > 0.1
    assert e["filtered_gap"] <= 0.2, e
    assert e["loglik_gap"] <= 0.03, e
    assert e["means_gap"] <= 0.02, e


# --- PLAN 522 extensions: smoothing, spherical, conjugate priors, params -----


def _smooth_oracle_error(seed: int) -> float:
    """Fixed-lag smoothing at lags 1, 3, and 8 under ``full`` and ``spherical``
    (with zero-weight rows) vs ``hmmlearn.GaussianHMM.predict_proba(X[:t+1])[t-L]``."""
    worst = 0.0
    for cov_type in ("full", "spherical"):
        s = hmm_stream(seed, k=3, n=45, d=2)
        x, w, m0 = s["x"], s["w"], s["m0"]
        k, d = m0.shape
        rng = np.random.default_rng(9000 + seed)
        pi = np.full((k, k), 0.15 / (k - 1))
        np.fill_diagonal(pi, 0.85)
        pi *= rng.uniform(0.8, 1.2, (k, k))
        pi /= pi.sum(axis=1, keepdims=True)
        if cov_type == "spherical":
            sph_c = np.array([0.7, 1.1, 1.5])
            covs_arg = sph_c.tolist()
            hm_cov = sph_c + RIDGE
        else:
            covs_arg = s["c0"].ravel().tolist()
            hm_cov = s["c0"] + RIDGE * np.eye(d)[None, :, :]

        gh = GaussianHMM(n_components=k, covariance_type=cov_type, init_params="")
        gh.startprob_ = np.full(k, 1.0 / k) @ pi
        gh.transmat_ = pi
        gh.means_ = m0
        gh.covars_ = hm_cov

        kept = w > 0.0
        x_kept = x[kept]
        frame = pl.DataFrame({f"x{i}": x[:, i] for i in range(d)}).with_columns(w=w)
        for lag in (1, 3, 8):
            sp = rp.spec.hmm(
                "h",
                features=[f"x{i}" for i in range(d)],
                n_components=k,
                covariance_type=cov_type,
                precision_prior=RIDGE,
                half_life=1e9,
                learn=False,
                means=m0.ravel().tolist(),
                covs=covs_arg,
                transition=pi.ravel().tolist(),
                weight="w",
                smooth_lag=lag,
            )
            out = rp.ModelBank([sp]).fit_predict(frame)["h"].struct.unnest()
            # Zero-weight rows must stay null.
            assert out.filter(pl.Series(~kept))["smoothed_state0"].null_count() == int(
                (~kept).sum()
            )
            kept_out = out.filter(pl.Series(kept))
            sm = kept_out.select([f"smoothed_state{j}" for j in range(k)]).to_numpy()
            for t in range(lag, len(x_kept)):
                want = gh.predict_proba(x_kept[: t + 1])[t - lag]
                worst = max(worst, float(np.abs(sm[t] - want).max()))
    return worst


def _spherical_em_error(seed: int) -> float:
    """Online EM under ``covariance_type="spherical"`` vs the stated spherical
    rule rebuilt from scratch with ``hmmlearn`` for each row's filtered
    posterior and ``scipy`` for each joint."""
    s = hmm_stream(seed, k=3, n=120, d=3)
    x_all, w_all, m0 = s["x"], s["w"], s["m0"]
    k, d = m0.shape
    half_life = 30.0
    prior_rows = 2.5
    c0_sph = np.array([0.8, 1.2, 1.6])
    sp = rp.spec.hmm(
        "h",
        features=[f"x{i}" for i in range(d)],
        n_components=k,
        covariance_type="spherical",
        precision_prior=RIDGE,
        half_life=half_life,
        means=m0.ravel().tolist(),
        covs=c0_sph.tolist(),
        prior_rows=prior_rows,
        weight="w",
    )
    frame = pl.DataFrame({f"x{i}": x_all[:, i] for i in range(d)}).with_columns(w=w_all)
    bank = rp.ModelBank([sp])
    out_all = bank.fit_predict(frame)["h"].struct.unnest()

    kept = w_all > 0.0
    x, w = x_all[kept], w_all[kept]
    out = out_all.filter(pl.Series(kept))
    n = len(x)
    lam_row = math.exp2(-1.0 / half_life)
    lam_slow = math.exp2(-1.0 / (10.0 * half_life))
    # Shaped prior since c0_sph differs across states.
    shaped = not np.allclose(c0_sph, c0_sph[0])
    psi = 1.0 if shaped else float(c0_sph.mean())
    v_slow = float(k)

    # Track per-state spherical moments from scratch over decayed weights.
    w_s = np.ones(k)
    means = m0.copy()
    vars_s = c0_sph.copy()
    counts = np.zeros((k, k))
    p = np.full(k, 1.0 / k)

    worst = 0.0
    for t in range(n):
        lam = lam_row if t else 1.0
        slow = lam_slow if t else 1.0
        w_aged = w_s * lam
        c_aged = counts * lam
        pi = (c_aged + TAU) / (c_aged + TAU).sum(axis=1, keepdims=True)
        # Stabilized spherical variance per state.
        g_shape = c0_sph if shaped else np.ones(k)
        sigma = (w_aged * vars_s + prior_rows * psi * g_shape) / (w_aged + prior_rows)

        pred = p @ pi
        gh = GaussianHMM(n_components=k, covariance_type="spherical", init_params="")
        gh.startprob_ = pred
        gh.transmat_ = np.eye(k)
        gh.means_ = means
        gh.covars_ = sigma
        post = gh.predict_proba(x[t : t + 1])[0]
        logf = np.array(
            [multivariate_normal(means[st], sigma[st] * np.eye(d)).logpdf(x[t]) for st in range(k)]
        )
        ll = float(logsumexp(np.log(pred) + logf))

        got_f = np.array([out[f"filtered_state{j}"][t] for j in range(k)])
        got_p = np.array([out[f"predicted_state{j}"][t] for j in range(k)])
        worst = max(worst, float(np.abs(got_f - p).max()), float(np.abs(got_p - pred).max()))
        worst = max(worst, abs(float(out["loglik"][t]) - ll) / (1.0 + abs(ll)))

        # Joint & transition counts update (every learned row, row 0 included).
        log_j = np.log(p)[:, None] + np.log(pi) + logf[None, :]
        joint = np.exp(log_j - logsumexp(log_j))
        counts = c_aged + w[t] * joint

        # Update stabilized psi using pre-row means: each feature's squared
        # deviation, in units of the state's given variance, winsorized at
        # `CAP psi` and then averaged, made consistent by `KAPPA`.
        per_feature = post @ ((x[t] - means) ** 2 / g_shape[:, None])
        e_val = float(np.minimum(per_feature, CAP * psi).mean())
        v_slow = slow * v_slow + w[t]
        psi = psi + (w[t] / v_slow) * (e_val / KAPPA - psi)

        # Update spherical moments.
        for st in range(k):
            wt = w[t] * post[st]
            w_new = w_aged[st] + wt
            if wt > 0.0:
                a = w_aged[st] / w_new
                b = wt / w_new
                diff = x[t] - means[st]
                vars_s[st] = a * vars_s[st] + a * b * float((diff @ diff) / d)
                means[st] = means[st] + b * diff
            w_s[st] = w_new
        p = post
    return worst


def _conjugate_priors_error(seed: int) -> float:
    """Conjugate priors (``means_weight``, ``covariance_prior``, ``covariance_weight``)
    at ``half_life=inf`` against ``hmmlearn.GaussianHMM._do_mstep`` on every
    covariance shape."""
    s = hmm_stream(seed, k=2, n=60, d=2)
    x = s["x"]
    k, d = s["m0"].shape
    m0 = s["m0"]
    mw, cp, cw = 2.5, 0.4, 4.0
    frame = pl.DataFrame({f"x{i}": x[:, i] for i in range(d)})

    worst = 0.0
    for cov_type in ("full", "diag", "spherical", "tied"):
        c0_arg = [1.0, 1.0] if cov_type == "spherical" else s["c0"].ravel().tolist()
        sp = rp.spec.hmm(
            "h",
            features=[f"x{i}" for i in range(d)],
            n_components=k,
            covariance_type=cov_type,
            precision_prior=RIDGE,
            half_life=float("inf"),
            means=m0.ravel().tolist(),
            covs=c0_arg,
            means_weight=mw,
            covariance_prior=cp,
            covariance_weight=cw,
        )
        out = rp.ModelBank([sp]).fit_predict(frame)["h"].struct.unnest()

        # Rebuild step-by-step calling hmmlearn's own `_do_mstep` after each row.
        hm = GaussianHMM(
            n_components=k,
            covariance_type=cov_type,
            params="mc",
            init_params="",
            means_prior=m0.copy(),
            means_weight=mw,
            covars_prior=cp if cov_type in ("diag", "spherical") else cp * np.eye(d),
            covars_weight=cw,
        )
        hm.startprob_ = np.full(k, 1.0 / k)
        hm.means_ = m0.copy()
        if cov_type == "spherical":
            hm.covars_ = np.ones(k)
        elif cov_type == "diag":
            hm.covars_ = np.ones((k, d))
        elif cov_type == "tied":
            hm.covars_ = np.eye(d)
        else:
            hm.covars_ = s["c0"].copy()

        stats = {
            "post": np.zeros(k),
            "obs": np.zeros((k, d)),
            "obs**2": np.zeros((k, d)),
            "obs*obs.T": np.zeros((k, d, d)),
        }
        counts = np.zeros((k, k))
        p = np.full(k, 1.0 / k)
        for t in range(len(x)):
            pi = (counts + TAU) / (counts + TAU).sum(axis=1, keepdims=True)
            pred = p @ pi
            hm.startprob_ = pred
            hm.transmat_ = np.eye(k)
            post = hm.predict_proba(x[t : t + 1])[0]
            ll = float(hm.score(x[t : t + 1]))

            got_f = np.array([out[f"filtered_state{j}"][t] for j in range(k)])
            worst = max(worst, float(np.abs(got_f - p).max()))
            worst = max(worst, abs(float(out["loglik"][t]) - ll) / (1.0 + abs(ll)))

            covs_full = hm.covars_
            logf = np.array(
                [multivariate_normal(hm.means_[st], covs_full[st]).logpdf(x[t]) for st in range(k)]
            )
            log_j = np.log(p)[:, None] + np.log(pi) + logf[None, :]
            counts += np.exp(log_j - logsumexp(log_j))

            stats["post"] += post
            stats["obs"] += post[:, None] * x[t][None, :]
            stats["obs**2"] += post[:, None] * (x[t] ** 2)[None, :]
            stats["obs*obs.T"] += post[:, None, None] * np.outer(x[t], x[t])[None, :, :]
            hm._do_mstep(stats)
            if cov_type == "spherical" and hm._covars_.ndim == 2:
                # hmmlearn 0.3.3 writes (k, d) into `_covars_` during spherical
                # `_do_mstep`, which its `.covars_` getter expects as 1D `(k,)`.
                hm._covars_ = hm._covars_[:, 0].copy()
            p = post
    return worst


def _partial_params_error(seed: int) -> float:
    """Partial learning ``params`` (``"t"``, ``"m"``, ``"mc"`` vs ``hmmlearn._do_mstep``;
    ``"c"`` alone vs exact closed-form frozen-mean M-step, since ``hmmlearn 0.3.3``
    has a bug in ``_do_mstep`` when ``'m'`` is absent and ``means_ != means_prior``)."""
    s = hmm_stream(seed, k=2, n=60, d=2)
    x, m0 = s["x"], s["m0"]
    k, d = m0.shape
    c0_diag = np.ones((k, d))
    c0_flat = np.array([np.eye(d)] * k).ravel().tolist()
    pi0 = np.array([[0.9, 0.1], [0.15, 0.85]])
    frame = pl.DataFrame({f"x{i}": x[:, i] for i in range(d)})
    mw, cp, cw = 2.0, 0.5, 3.0

    worst = 0.0
    # 1. params="m" and params="mc" with conjugate priors against hmmlearn._do_mstep.
    for params_str in ("m", "mc"):
        sp = rp.spec.hmm(
            "h",
            features=[f"x{i}" for i in range(d)],
            n_components=k,
            covariance_type="diag",
            precision_prior=RIDGE,
            half_life=float("inf"),
            means=m0.ravel().tolist(),
            covs=c0_flat,
            transition=pi0.ravel().tolist(),
            params=params_str,
            means_weight=mw,
            **({"covariance_prior": cp, "covariance_weight": cw} if "c" in params_str else {}),
        )
        out = rp.ModelBank([sp]).fit_predict(frame)["h"].struct.unnest()
        hm = GaussianHMM(
            n_components=k,
            covariance_type="diag",
            params=params_str,
            init_params="",
            means_prior=m0.copy(),
            means_weight=mw,
            covars_prior=cp,
            covars_weight=cw,
        )
        hm.means_ = m0.copy()
        hm.covars_ = c0_diag + (0.0 if "c" in params_str else RIDGE)
        stats = {
            "post": np.zeros(k),
            "obs": np.zeros((k, d)),
            "obs**2": np.zeros((k, d)),
            "obs*obs.T": np.zeros((k, d, d)),
        }
        p = np.full(k, 1.0 / k)
        for t in range(len(x)):
            pred = p @ pi0
            hm.startprob_ = pred
            hm.transmat_ = np.eye(k)
            post = hm.predict_proba(x[t : t + 1])[0]
            ll = float(hm.score(x[t : t + 1]))
            got_f = np.array([out[f"filtered_state{j}"][t] for j in range(k)])
            worst = max(worst, float(np.abs(got_f - p).max()))
            worst = max(worst, abs(float(out["loglik"][t]) - ll) / (1.0 + abs(ll)))
            stats["post"] += post
            stats["obs"] += post[:, None] * x[t][None, :]
            stats["obs**2"] += post[:, None] * (x[t] ** 2)[None, :]
            hm._do_mstep(stats)
            p = post

    # 2. params="c" alone (frozen means): exact closed-form frozen-mean M-step.
    sp_c = rp.spec.hmm(
        "h",
        features=[f"x{i}" for i in range(d)],
        n_components=k,
        covariance_type="diag",
        precision_prior=RIDGE,
        half_life=float("inf"),
        means=m0.ravel().tolist(),
        covs=c0_flat,
        transition=pi0.ravel().tolist(),
        params="c",
        covariance_prior=cp,
        covariance_weight=cw,
    )
    out_c = rp.ModelBank([sp_c]).fit_predict(frame)["h"].struct.unnest()
    g_w = np.zeros(k)
    sq_sum = np.zeros((k, d))
    p = np.full(k, 1.0 / k)
    for t in range(len(x)):
        pred = p @ pi0
        var = c0_diag if t == 0 else (cp + sq_sum) / np.maximum((cw - 1.0) + g_w[:, None], 1e-5)
        logf = np.array(
            [multivariate_normal(m0[st], np.diag(var[st])).logpdf(x[t]) for st in range(k)]
        )
        log_post = np.log(pred) + logf
        ll = float(logsumexp(log_post))
        post = np.exp(log_post - ll)
        got_f = np.array([out_c[f"filtered_state{j}"][t] for j in range(k)])
        worst = max(worst, float(np.abs(got_f - p).max()))
        worst = max(worst, abs(float(out_c["loglik"][t]) - ll) / (1.0 + abs(ll)))
        g_w += post
        sq_sum += post[:, None] * (x[t][None, :] - m0) ** 2
        p = post
    return worst


def _hmm_ext_guard_outputs() -> list[pl.DataFrame]:
    out = []
    for seed in range(5):
        s = hmm_stream(seed, k=2, n=50, d=2)
        frame = pl.DataFrame({f"x{i}": s["x"][:, i] for i in range(2)}).with_columns(w=s["w"])
        sp1 = rp.spec.hmm(
            "h1",
            features=["x0", "x1"],
            n_components=2,
            covariance_type="spherical",
            precision_prior=RIDGE,
            half_life=30.0,
            means=s["m0"].ravel().tolist(),
            covs=[0.8, 1.2],
            prior_rows=2.5,
            smooth_lag=3,
            weight="w",
        )
        sp2 = rp.spec.hmm(
            "h2",
            features=["x0", "x1"],
            n_components=2,
            covariance_type="diag",
            precision_prior=RIDGE,
            half_life=float("inf"),
            means=s["m0"].ravel().tolist(),
            covs=s["c0"].ravel().tolist(),
            params="mc",
            means_weight=2.0,
            covariance_prior=0.5,
            covariance_weight=3.0,
        )
        out.append(rp.ModelBank([sp1, sp2]).fit_predict(frame))
    return out


ledger.guard(
    "hmm_extensions",
    _hmm_ext_guard_outputs,
    oracles=["hmmlearn", "scipy"],
    bits=52,
)

EXT_TOL = 1e-9


class TestHmmExtensionsOracle:
    """Fixed-lag smoothing, spherical covariance, conjugate priors, and partial
    learning ``params`` against ``hmmlearn`` and closed-form M-steps."""

    def test_one_seed(self):
        errs = {
            "smooth": _smooth_oracle_error(0),
            "spherical": _spherical_em_error(0),
            "priors": _conjugate_priors_error(0),
            "partial": _partial_params_error(0),
        }
        print({k: f"{v:.3g}" for k, v in errs.items()})
        assert max(errs.values()) <= EXT_TOL, errs

    @pytest.mark.oracle_grid(
        reason=(
            "50 seeds covering fixed-lag smoothing, spherical covariance, conjugate priors, "
            "and partial learning against hmmlearn"
        )
    )
    def test_fifty_seeds(self):
        smooth = [_smooth_oracle_error(seed) for seed in SEEDS]
        spherical = [_spherical_em_error(seed) for seed in SEEDS]
        priors = [_conjugate_priors_error(seed) for seed in SEEDS]
        partial = [_partial_params_error(seed) for seed in SEEDS]
        for name, vals, fl in (
            ("smooth_error", smooth, 1e-12),
            ("spherical_error", spherical, 1e-10),
            ("priors_error", priors, 1e-11),
            ("partial_error", partial, 1e-11),
        ):
            print(f"{name}: worst {max(vals):.3g}, p95 {np.quantile(vals, 0.95):.3g}")
            ledger.record("hmm_extensions", name, vals, floor=fl)
        assert max(max(smooth), max(spherical), max(priors), max(partial)) <= EXT_TOL
