"""Second opinions for the calibration of a tree ensemble's pooled forecast
(``rheon_core::PoolCalibrator``): a Bayes mixture over 105 maps ``q_k = (1 -
g) p_k^b / sum_c p_c^b + g / K`` of the pool ``p``, each map weighted by the
likelihood it gave the labels so far (each row's raised to ``eta = min(1, w
W1 / W2)``), with a share ``eta / (1 + N)`` of the weight returned to the
uniform prior after each labelled row.

No library fits an online temperature, so the oracle is split the way the
rule is, each piece a library computes taken from the library:

- each map's forecast is scipy's ``softmax(b * log p)`` and the ceiling, which
  shares no arithmetic with the square-root chains the calibration forms
  ``p^b`` by;
- with the share off the posterior is Bayes' closed form, each map's
  ``exp(-L)`` over their sum, ``L`` scikit-learn's ``log_loss`` of the map's
  forecasts (``sample_weight`` the row exponents) and the sum scipy's
  ``logsumexp``;
- with the share on, the forward filter written from its definition in the
  log domain (``logsumexp`` at every step) against the calibration's
  renormalised linear form: two forms of one definition;
- on a stationary stream whose labels are drawn from a known power of the
  pool, the posterior mean temperature brackets the hindsight maximum
  likelihood temperature, statsmodels' ``ConditionalLogit`` on ``log p_k``
  (in two classes scikit-learn's ``LogisticRegression`` without an
  intercept on ``log p_1 - log p_0``, the same number), within a step of the
  grid.

The ensembles live in ``rheon-core`` alone, so two examples run them:
``pool_calibrator`` (the calibration over pools read from stdin) and
``ensemble_stream`` (an ensemble over a stream read from stdin, calibrated
and not). The last tests run the ensembles on two real streams river ships,
Phishing (two classes) and ImageSegments (seven), where the calibrated
forecast's log loss must be within the regret bound ``ln 105 + ln T`` of
the pool's as it is (the identity is one of the maps: a theorem, so a
breach is a bug).
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
from river import datasets
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from statsmodels.discrete.conditional_models import ConditionalLogit

from cargo_build import built_executable

TIER = "mixed"

TEMPERATURES = np.array([1 / 4, 3 / 8, 1 / 2, 3 / 4, 1, 3 / 2, 2, 3, 4, 6, 8, 12, 16, 24, 32])
CEILINGS = np.array([0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2])
NB, NG = len(TEMPERATURES), len(CEILINGS)


@pytest.fixture(scope="module")
def calibrator(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The example ``pool_calibrator``, built once a module."""
    return built_executable(tmp_path_factory, "rheon-core", "pool_calibrator", example=True)


@pytest.fixture(scope="module")
def ensemble_stream(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The example ``ensemble_stream``, built once a module."""
    return built_executable(tmp_path_factory, "rheon-core", "ensemble_stream", example=True)


def run_calibrator(
    exe: Path, p: np.ndarray, y: np.ndarray, w: np.ndarray, *, share: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Each row's calibrated forecast ``q`` (``n x K``) and tempered pools
    ``s`` (``n x 15 x K``), the final posterior (``15 x 7``) and its means."""
    n, k = p.shape
    lines = [f"{k} {int(share)}"]
    lines += [
        f"{int(yi)} {float(wi)!r} " + " ".join(repr(float(v)) for v in pi)
        for yi, wi, pi in zip(y, w, p, strict=True)
    ]
    res = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    rows = res.stdout.splitlines()
    assert len(rows) == n + 1
    q = np.array([[float(v) for v in r.split("\t")[0].split()] for r in rows[:n]])
    s = np.array([[float(v) for v in r.split("\t")[1].split()] for r in rows[:n]])
    tag, tail = rows[n].split("\t")
    assert tag == "posterior"
    vals = [float(v) for v in tail.split()]
    return q, s.reshape(n, NB, k), np.array(vals[:-2]).reshape(NB, NG), (vals[-2], vals[-1])


def pools(
    seed: int, n: int, k: int, power: float, lo: float = 0.4
) -> tuple[np.ndarray, np.ndarray]:
    """Pools bounded away from 0 (by default no class below 0.4 of the top
    one, so even the coldest map, ``b = 32``, gives every class at least
    ``0.4^32 / K``, far above the ``2.2e-16`` scikit-learn's log loss clips
    at) and labels drawn from the pool raised to ``power``."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(lo, 1.0, size=(n, k))
    p = a / a.sum(axis=1, keepdims=True)
    t = p**power / (p**power).sum(axis=1, keepdims=True)
    u = rng.uniform(size=n)
    y = (u[:, None] > np.cumsum(t, axis=1)).sum(axis=1)
    return p, np.minimum(y, k - 1)


def maps_forecasts(p: np.ndarray) -> np.ndarray:
    """Every map's forecast of every row, ``n x 15 x 7 x K``, by scipy."""
    k = p.shape[1]
    s = softmax(TEMPERATURES[None, :, None] * np.log(p)[:, None, :], axis=2)
    return (1 - CEILINGS)[None, None, :, None] * s[:, :, None, :] + (CEILINGS / k)[
        None, None, :, None
    ]


def row_exponents(w: np.ndarray, labelled: np.ndarray) -> np.ndarray:
    """``eta_t = min(1, w_t W1_t / W2_t)`` over the labelled rows of weight
    above 0, from numpy's cumulative sums; 0 on the others."""
    on = labelled & (w > 0)
    w1 = np.cumsum(np.where(on, w, 0.0))
    w2 = np.cumsum(np.where(on, w * w, 0.0))
    eta = np.zeros_like(w)
    eta[on] = np.minimum(1.0, w[on] * w1[on] / w2[on])
    return eta


@pytest.mark.parametrize("k", [2, 4])
def test_each_maps_forecast_is_scipys_softmax(calibrator: Path, k: int) -> None:
    """The tempered pools ``s_j = p^b_j / sum p^b_j`` are scipy's softmax of
    ``b_j log p`` to a few ulps, and the prior's read (the first row) is the
    uniform mixture of the 105 maps."""
    p, y = pools(1, 200, k, 1.0)
    q, s, _, _ = run_calibrator(calibrator, p, y, np.ones(len(y)), share=True)
    want = softmax(TEMPERATURES[None, :, None] * np.log(p)[:, None, :], axis=2)
    np.testing.assert_allclose(s, want, rtol=1e-13, atol=1e-300)
    np.testing.assert_allclose(q[0], maps_forecasts(p[:1])[0].mean(axis=(0, 1)), rtol=1e-13)


@pytest.mark.parametrize("k", [2, 3])
def test_without_the_share_the_posterior_is_bayes_closed_form(calibrator: Path, k: int) -> None:
    """``pi_m`` is ``exp(-L_m - logsumexp(-L))``, ``L_m`` scikit-learn's
    weighted log loss of map ``m``'s forecasts at the row exponents, over a
    stream with unequal weights, rows of weight 0 and rows without a label
    (both of which teach nothing)."""
    n = 600
    p, y = pools(2, n, k, 2.0)
    rng = np.random.default_rng(3)
    w = rng.uniform(0.2, 3.0, size=n)
    w[::7] = 0.0
    labelled = np.ones(n, dtype=bool)
    labelled[3::11] = False
    yy = np.where(labelled, y, -1)
    _, _, pi, _ = run_calibrator(calibrator, p, yy, w, share=False)
    eta = row_exponents(w, labelled)
    f = maps_forecasts(p)
    keep = eta > 0
    loss = np.array(
        [
            [
                log_loss(
                    y[keep],
                    f[keep, j, i, :],
                    sample_weight=eta[keep],
                    normalize=False,
                    labels=list(range(k)),
                )
                for i in range(NG)
            ]
            for j in range(NB)
        ]
    )
    log_pi = -loss - logsumexp(-loss)
    big = log_pi > -600
    np.testing.assert_allclose(np.log(pi[big]), log_pi[big], rtol=0, atol=1e-9)
    assert np.all(pi[~big] < 1e-250)


def forward_filter(p: np.ndarray, y: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The forward filter in the log domain, from the definition: each row's
    forecast ``q = sum_m pi_m f_m``, then for a row with ``eta > 0``
    ``log pi <- log pi + eta log l - logsumexp(...)``, ``N += eta``, and the
    share ``alpha = eta / (1 + N)`` mixed back with ``logaddexp``."""
    n, k = p.shape
    f = maps_forecasts(p).reshape(n, NB * NG, k)
    log_pi = np.full(NB * NG, -math.log(NB * NG))
    big_n = 0.0
    qs = np.empty((n, k))
    for t in range(n):
        qs[t] = np.exp(logsumexp(log_pi[:, None] + np.log(f[t]), axis=0))
        if eta[t] > 0:
            post = log_pi + eta[t] * np.log(f[t, :, y[t]])
            post -= logsumexp(post)
            big_n += eta[t]
            alpha = eta[t] / (1 + big_n)
            log_pi = np.logaddexp(math.log1p(-alpha) + post, math.log(alpha / (NB * NG)))
    return qs, log_pi.reshape(NB, NG)


@pytest.mark.parametrize("k", [2, 3])
def test_with_the_share_the_posterior_is_the_log_domain_forward_filter(
    calibrator: Path, k: int
) -> None:
    """The calibration's forecasts and final posterior are the log-domain
    forward filter's, on a weighted stream with rows that teach nothing."""
    n = 500
    p, y = pools(4, n, k, 3.0)
    rng = np.random.default_rng(5)
    w = rng.choice([0.0, 0.25, 1.0, 4.0], p=[0.1, 0.3, 0.4, 0.2], size=n)
    labelled = rng.uniform(size=n) > 0.1
    q, _, pi, _ = run_calibrator(calibrator, p, np.where(labelled, y, -1), w, share=True)
    want_q, want_log_pi = forward_filter(p, y, row_exponents(w, labelled))
    np.testing.assert_allclose(q, want_q, rtol=1e-10)
    np.testing.assert_allclose(np.log(pi), want_log_pi, rtol=0, atol=1e-9)


def grid_bracket(b: float) -> tuple[float, float]:
    """The grid's nodes one step either side of ``b``."""
    lo = TEMPERATURES[max(0, np.searchsorted(TEMPERATURES, b) - 2)]
    hi = TEMPERATURES[min(NB - 1, np.searchsorted(TEMPERATURES, b) + 1)]
    return float(lo), float(hi)


def test_the_temperature_brackets_statsmodels_conditional_logit(calibrator: Path) -> None:
    """Labels drawn from the pool cubed: the hindsight temperature is the
    conditional logit's one coefficient on ``log p_k`` (each row a group of
    three alternatives), near 3, and the posterior mean temperature lies
    within a step of the grid of it, with the ceiling's mean near 0."""
    n, k = 3000, 3
    p, y = pools(6, n, k, 3.0, lo=0.05)
    _, _, _, (b, g) = run_calibrator(calibrator, p, y, np.ones(n), share=True)
    endog = (np.arange(k)[None, :] == y[:, None]).astype(float).ravel()
    exog = np.log(p).reshape(-1, 1)
    groups = np.repeat(np.arange(n), k)
    fit = ConditionalLogit(endog, exog, groups=groups).fit(disp=0)
    b_hat = float(fit.params[0])
    lo, hi = grid_bracket(b_hat)
    assert 2.5 < b_hat < 3.5, b_hat
    assert lo <= b <= hi, (b, b_hat)
    assert g < 1 / 32, g


def test_in_two_classes_the_temperature_brackets_logistic_regression(calibrator: Path) -> None:
    """The same in two classes, where the conditional logit is scikit-learn's
    logistic regression without an intercept on the pool's log-odds."""
    n = 3000
    p, y = pools(7, n, 2, 3.0, lo=0.05)
    _, _, _, (b, _) = run_calibrator(calibrator, p, y, np.ones(n), share=True)
    x = (np.log(p[:, 1]) - np.log(p[:, 0])).reshape(-1, 1)
    b_hat = float(LogisticRegression(C=np.inf, fit_intercept=False).fit(x, y).coef_[0, 0])
    lo, hi = grid_bracket(b_hat)
    assert 2.5 < b_hat < 3.5, b_hat
    assert lo <= b <= hi, (b, b_hat)


def real_stream(name: str) -> tuple[np.ndarray, np.ndarray, int]:
    """A stream river ships with the package, in its own order: features
    and integer classes."""
    ds = datasets.Phishing() if name == "phishing" else datasets.ImageSegments()
    rows = list(ds)
    keys = list(rows[0][0])
    x = np.array([[float(r[0][c]) for c in keys] for r in rows])
    labels = sorted({str(r[1]) for r in rows})
    y = np.array([labels.index(str(r[1])) for r in rows])
    return x, y, len(labels)


def run_ensemble(
    exe: Path, wrapper: str, x: np.ndarray, y: np.ndarray, k: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ensemble's pool as it is, calibrated, and its first member's read,
    each ``n x K``, each row read before it is learned."""
    lines = [f"{wrapper} {x.shape[1]} {k} {seed}"]
    lines += [f"{yi} " + " ".join(repr(float(v)) for v in xi) for xi, yi in zip(x, y, strict=True)]
    res = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out = np.array([[float(v) for v in r.split()] for r in res.stdout.splitlines()])
    return out[:, :k], out[:, k : 2 * k], out[:, 2 * k :]


def account(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Summed log loss (a withheld read as uniform; an exact 0 on the class
    that occurs is an infinite loss, which the regret bound allows), the
    clipped mean log loss, accuracy, mean confidence and the confidence's
    distance from the accuracy in its own standard errors."""
    n, k = p.shape
    ok = np.isfinite(p).all(axis=1)
    pp = np.where(ok[:, None], p, 1.0 / k)
    py = pp[np.arange(n), y]
    with np.errstate(divide="ignore"):
        total = float(-np.log(py).sum())
    conf = pp.max(axis=1)
    hit = (pp.argmax(axis=1) == y).astype(float)
    return {
        "total": total,
        "ll": float(-np.log(np.clip(py, 1e-15, 1.0)).mean()),
        "acc": float(hit.mean()),
        "conf": float(conf.mean()),
        "z": float((hit - conf).sum() / math.sqrt((conf * (1 - conf)).sum())),
    }


@pytest.mark.extended(reason="ten-tree ensembles over two real streams, five wrappers, three seeds")
@pytest.mark.parametrize("stream", ["phishing", "image_segments"])
@pytest.mark.parametrize("wrapper", ["oza_bag", "lev_bag", "oza_boost", "adwin_boost", "bole"])
def test_on_a_real_stream_the_calibration_is_within_its_regret_bound(
    ensemble_stream: Path, stream: str, wrapper: str
) -> None:
    """On each seed the calibrated forecast's summed log loss is at most the
    pool's as it is plus ``ln 105 + ln T`` (``T`` the rows the pool reads),
    since the pool as it is is one of the 105 maps; the class never moves."""
    x, y, k = real_stream(stream)
    for seed in range(3):
        raw, cal, first = run_ensemble(ensemble_stream, wrapper, x, y, k, seed)
        read = np.isfinite(raw).all(axis=1)
        assert np.array_equal(read, np.isfinite(cal).all(axis=1))
        np.testing.assert_array_equal(raw[read].argmax(axis=1), cal[read].argmax(axis=1))
        a, b, f = account(raw[read], y[read]), account(cal[read], y[read]), account(first, y)
        bound = a["total"] + math.log(105) + math.log(read.sum())
        print(
            f"{stream} {wrapper} seed {seed}: log loss {a['ll']:.4f} -> {b['ll']:.4f} "
            f"(first member {f['ll']:.4f}); conf/acc {a['conf']:.3f}/{a['acc']:.3f} -> "
            f"{b['conf']:.3f}/{b['acc']:.3f}; z {a['z']:.1f} -> {b['z']:.1f}"
        )
        assert b["total"] <= bound, (b["total"], bound)
