"""What `sarima`'s start holds to ``max_se`` for its features (PLAN 1133),
against statsmodels.

Two quantities: the level the features carry at their means, as a prediction
one slot ahead reads it, and each feature's coefficient, as the error on a row
where the feature alone moves by its own size, less the level's own error,
counted once, and what the feature's own rows leave of it past one over the
root of the rows. The covariance here is ``SARIMAX``'s, from the exact
likelihood of the same rows, whose information shares no code with the
start's; the moments are numpy's. The start is tried each time the rows have
grown by half, so it opens at the first try whose readings pass: they pass
there, and did not at the try before.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
import pytest
from scipy.signal import lfilter
from statsmodels.tsa.statespace.sarimax import SARIMAX

from rheon import polars as rp

TIER = "essential"

MAX_SE = 0.1
#: How far `SARIMAX`'s standard errors, of the exact likelihood, may lie from
#: the conditional likelihood's over a few hundred rows.
APART = 0.05
ROWS = 5_000

Features = Callable[[np.random.Generator], np.ndarray]


def one(mean: float, spread: float) -> Features:
    return lambda rng: mean + spread * rng.standard_normal((ROWS, 1))


def three(rng: np.random.Generator) -> np.ndarray:
    return np.array([1.0, -2.0, 0.1]) * (1.0 + 0.5 * rng.standard_normal((ROWS, 3)))


def indicators(k: int) -> Features:
    """``k`` of them, each row in one: they sum to 1."""
    return lambda rng: np.eye(k)[rng.integers(k, size=ROWS)]


def beside_a_constant(rng: np.random.Generator) -> np.ndarray:
    return np.column_stack([np.full(ROWS, 2.0), 0.5 + rng.standard_normal(ROWS)])


def far_beside_a_constant(rng: np.random.Generator) -> np.ndarray:
    return np.column_stack([np.ones(ROWS), 5.0 + rng.standard_normal(ROWS)])


def correlated(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(ROWS)
    return np.column_stack([v, 0.9 * v + 0.19**0.5 * rng.standard_normal(ROWS)])


def drifting(rng: np.random.Generator) -> np.ndarray:
    """An AR(1) of 0.99 about 0, its variance 1."""
    return lfilter([(1.0 - 0.99**2) ** 0.5], [1.0, -0.99], rng.standard_normal((ROWS, 1)), axis=0)


Order = tuple[int, int, int]
Seasonal = tuple[int, int, int, int]
NONE: Seasonal = (0, 0, 0, 0)
AR: tuple[Order, Seasonal] = ((1, 0, 0), NONE)

#: The features; the orders; the errors' autoregression and moving average.
CASES: dict[str, tuple[Features, tuple[Order, Seasonal], list[float], list[float]]] = {
    "a constant": (one(1.0, 0.0), AR, [1, -0.5], [1]),
    "a constant at 0.8": (one(1.0, 0.0), AR, [1, -0.8], [1]),
    "a constant at -0.8": (one(1.0, 0.0), AR, [1, 0.8], [1]),
    "a spread of one part in 10,000": (one(1.0, 1e-4), AR, [1, -0.5], [1]),
    "a spread of a half": (one(1.0, 0.5), AR, [1, -0.5], [1]),
    "a mean of 0": (one(0.0, 1.0), AR, [1, -0.5], [1]),
    "three means and spreads": (three, AR, [1, -0.5], [1]),
    "two indicators": (indicators(2), AR, [1, -0.5], [1]),
    "seven indicators": (indicators(7), AR, [1, -0.5], [1]),
    "beside a constant": (beside_a_constant, AR, [1, -0.5], [1]),
    "far beside a constant": (far_beside_a_constant, AR, [1, -0.5], [1]),
    "two correlated 0.9": (correlated, AR, [1, -0.5], [1]),
    "a slow feature": (drifting, AR, [1, -0.8], [1]),
    "a moving average": (one(1.0, 0.1), ((0, 0, 1), NONE), [1], [1, 0.5]),
    "a seasonal autoregression": (
        beside_a_constant,
        ((1, 0, 0), (1, 0, 0, 4)),
        [1, -0.4, 0, 0, -0.5, 0.2],
        [1],
    ),
}


def stream(case: str, seed: int, rows: int = ROWS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The target, half of each feature's sum and errors; the features; and
    the innovations."""
    features, _, ar, ma = CASES[case]
    rng = np.random.default_rng(seed)
    x = features(rng)[:rows]
    e = rng.standard_normal(rows)
    return lfilter(ma, ar, e) + 0.5 * x.sum(axis=1), x, e


def predictions(case: str, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    order, seasonal = CASES[case][1]
    names = [f"x{i}" for i in range(x.shape[1])]
    df = pl.DataFrame({"y": y, **{n: x[:, i] for i, n in enumerate(names)}})
    spec = rp.spec.sarima(
        "s",
        targets=["y"],
        features=names,
        order=order,
        seasonal_order=seasonal if any(seasonal) else None,
        max_se=MAX_SE,
        min_weight=0.0,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["s"].struct.field("pred_y")
    return out.cast(pl.Float64).fill_null(np.nan).to_numpy()


def largest(case: str, y: np.ndarray, x: np.ndarray) -> float:
    """The largest reading the rule holds, in innovations."""
    order, seasonal = CASES[case][1]
    n, k = x.shape
    fit = SARIMAX(y, exog=x, order=order, seasonal_order=seasonal).fit(disp=0, cov_type="oim")
    # The coefficients' covariance over `sigma2`, `sigma2` itself left out.
    cov = np.asarray(fit.cov_params())[:-1, :-1] / fit.params[-1]
    m, r = x.mean(axis=0), np.sqrt((x**2).mean(axis=0))
    with_level = cov[:k, :k] @ m
    level = np.sqrt(m @ with_level)
    # The least deviation of a move's error less a multiple of the level's,
    # of one level at most.
    share = np.clip(r * with_level / level**2, -1.0, 1.0) if level > 0.0 else np.zeros_like(r)
    move = r**2 * np.diag(cov)[:k]
    left = move - 2 * share * r * with_level + share**2 * level**2
    own = r**2 / np.diag(np.linalg.inv(cov))[:k]
    held = np.sqrt(np.maximum(left - own, 0.0) + np.minimum(own, 1.0 / n))
    gain = abs(fit.polynomial_reduced_ar.sum() / fit.polynomial_reduced_ma.sum())
    return float(max(held.max(), min(gain * level, n**-0.5), fit.bse[k:-1].max()))


@pytest.mark.parametrize("case", CASES)
def test_a_start_opens_where_sarimax_knows_what_a_prediction_reads(case: str) -> None:
    y, x, _ = stream(case, 3)
    served = np.isfinite(predictions(case, y, x))
    n = int(served.argmax())
    assert served[n], "never opened"
    at = largest(case, y[:n], x[:n])
    before = int(n / 1.5)
    last = largest(case, y[:before], x[:before])
    assert at <= MAX_SE * (1.0 + APART), f"opened at {n}, {at}"
    assert last > MAX_SE * (1.0 - APART), f"opened at {n}, {last} at {before}"


def test_the_first_predictions_are_near_the_best() -> None:
    """The squared error of the first 100 predictions, on eight streams a
    case, against the innovations' own on the same rows, 1 being the best any
    prediction can do: a fit of ``k`` coefficients on ``n`` rows is expected
    to add about ``k / n``, 9% at the most here (eight at 100 rows)."""
    for case in ("a constant at 0.8", "a mean of 0", "two indicators", "seven indicators"):
        missed = best = 0.0
        for seed in range(8):
            y, x, e = stream(case, seed, 1_500)
            pred = predictions(case, y, x)
            n = int(np.isfinite(pred).argmax())
            missed += float(((y - pred)[n : n + 100] ** 2).sum())
            best += float((e[n : n + 100] ** 2).sum())
        assert missed < 1.09 * best, f"{case}: {missed / best}"
