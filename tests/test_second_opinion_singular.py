"""`huber`, `quantile` and `expectile` where the features are dependent or
nearly so, against the batch fits of the independent columns alone:
statsmodels' `RLM` and `QuantReg`, and scipy's minimum of the expectile loss.

A pair of copies makes the system singular. The fit is then the one of the
column alone, beside a column of any scale; and a pair so close that the
running sums cannot hold a difference the target needs is withheld by name.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from numpy.typing import NDArray
from scipy.optimize import minimize

from rheon import polars as rp

Floats = NDArray[np.float64]

TIER = "essential"

TAU = {"quantile": 0.7, "expectile": 0.8}


def design(
    n: int, k: int, gap: float, load: float, small: float, seed: int
) -> tuple[Floats, Floats]:
    """`k` features: the second is the first plus `gap` of its own noise `z`,
    the last at the scale `small`; the target takes `load z`."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    z = x[:, 1].copy()
    x[:, 1] = x[:, 0] + gap * z
    y = 1.0 + x[:, 0] + load * z + 0.3 * rng.standard_t(5, n)
    if k > 2:
        y += 0.5 * x[:, -1]
        x[:, -1] *= small
    return x, y


def fit(
    model: str,
    x: Floats,
    y: Floats,
    chunk: int | None = None,
    weight: Floats | None = None,
    save_at: int | None = None,
    **options: Any,
) -> tuple[pl.DataFrame, rp.ModelBank]:
    names = [f"x{i}" for i in range(x.shape[1])]
    data = pl.DataFrame({**{c: x[:, i] for i, c in enumerate(names)}, "y": y})
    common: dict[str, Any] = {"targets": ["y"], "features": names, "min_weight": 0.0, "ridge": 0.0}
    common |= options
    common.setdefault("half_life", float("inf"))
    if weight is not None:
        data = data.with_columns(w=pl.Series(weight))
        common["weight"] = "w"
    if model in TAU:
        common[model] = TAU[model]
    bank = rp.ModelBank([getattr(rp.spec, model)("m", **common)])
    step = chunk or len(y)
    out = []
    for i in range(0, len(y), step):
        if save_at is not None and i >= save_at:
            bank, save_at = rp.ModelBank.load_bytes(bank.save_bytes()), None
        out.append(bank.fit_predict(data[i : i + step]))
    frame = pl.concat(out)
    return (frame.unnest("m") if "m" in frame.columns else frame), bank


def batch(model: str, x: Floats, y: Floats, w: Floats) -> Floats:
    """The loss's fitted values on the independent columns, by its library."""
    a = sm.add_constant(x)
    if model == "huber":
        # A row of weight 2 is two rows.
        rows = np.repeat(np.arange(len(y)), w.astype(int))
        fitted = sm.RLM(y[rows], a[rows], M=sm.robust.norms.HuberT(1.345)).fit()
        return np.asarray(a @ fitted.params)
    if model == "quantile":
        rows = np.repeat(np.arange(len(y)), w.astype(int))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(a @ sm.QuantReg(y[rows], a[rows]).fit(q=TAU[model]).params)
    tau = TAU[model]

    def loss(b: Floats) -> tuple[float, Floats]:
        r = y - a @ b
        c = w * np.where(r > 0, tau, 1 - tau)
        return float(np.sum(c * r * r)), -2.0 * a.T @ (c * r)

    start = np.linalg.lstsq(a, y, rcond=None)[0]
    found = minimize(loss, start, jac=True, method="BFGS", options={"gtol": 1e-6})
    return np.asarray(a @ found.x)


@pytest.mark.parametrize("model", ["huber", "quantile", "expectile"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("k", [2, 3, 12])
def test_a_copied_pair_is_the_batch_fit_of_the_one_column(
    model: str, weighted: bool, k: int
) -> None:
    n = 1500
    x, y = design(n, k, 0.0, 0.0, 1e-7, 3)
    w = np.random.default_rng(4).integers(1, 4, n).astype(float) if weighted else np.ones(n)
    out, bank = fit(model, x, y, weight=w if weighted else None)
    assert bank.solve_failures()["solve_failures"].sum() > 0
    late = out["pred_y"][300:]
    assert late.null_count() == 0
    one = np.delete(x, 1, axis=1)
    one[:, -1] *= 1e7 if k > 2 else 1.0  # the library's own conditioning
    want = batch(model, one, y, w)
    # The last tenth of the rows: a fit of nearly all of them, so within a
    # few times the noise a tenth of the rows can move it by.
    tail = slice(n - n // 10, n)
    gap = np.sqrt(np.mean((out["pred_y"].to_numpy()[tail] - want[tail]) ** 2))
    noise = np.sqrt(np.mean((y - want) ** 2))
    assert gap < noise * np.sqrt((k + 1) / n), (gap, noise)


@pytest.mark.parametrize("tau", [0.02, 0.98])
def test_a_copied_pair_at_an_extreme_expectile_waits_for_a_refit(
    tau: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At `ridge=0` the adaptive refit does not finish on a copied pair, so
    the one pass stands: its first rows, learned by least squares, weigh up to
    `1 / (2 min(tau, 1 - tau))`, here 25, times the later ones, and leave it
    about a fifth of the noise from the batch fit after 1,500 rows. A refit of
    a given size, or a ridge, gives what the one column has."""
    monkeypatch.setitem(TAU, "expectile", tau)
    n = 1500
    tail = slice(n - n // 10, n)
    for seed in (0, 5, 9):
        x, y = design(n, 3, 0.0, 0.0, 1e-7, seed)
        one = np.delete(x, 1, axis=1)
        one[:, -1] *= 1e7
        want = batch("expectile", one, y, np.ones(n))
        level = np.linalg.lstsq(sm.add_constant(one), y, rcond=None)[0]
        noise = np.std(y - sm.add_constant(one) @ level)

        def gap(x: Floats, want: Floats = want, y: Floats = y, **options: Any) -> float:
            pred = fit("expectile", x, y, **options)[0]["pred_y"].to_numpy()[tail]
            return float(np.sqrt(np.mean((pred - want[tail]) ** 2)))

        assert gap(x) < 0.35 * noise
        for options in ({"refit_rows": 200}, {"ridge": 1e-6}):
            assert gap(x, **options) < 0.12 * noise, options
            assert gap(x, **options) == pytest.approx(gap(one, **options), abs=0.01 * noise)


@pytest.mark.parametrize("model", ["huber", "quantile", "expectile"])
@pytest.mark.parametrize(
    "options",
    [{}, {"half_life": 150.0}, {"fit_intercept": False}, {"standardize": True}],
    ids=["plain", "decay", "origin", "standardize"],
)
def test_a_needed_difference_the_sums_cannot_hold_is_withheld(
    model: str, options: dict[str, Any]
) -> None:
    if model == "expectile":
        options = {k: v for k, v in options.items() if k != "standardize"}
    x, y = design(900, 3, 8e-8, 1.0, 1.0, 5)
    out, _ = fit(model, x, y - 1.0, **options)
    late = out[200:]
    assert late["pred_y"].null_count() == len(late)
    assert set(late["withheld_reason"].cast(pl.String)) == {"ill_conditioned"}
    # Handed the difference itself, the fit is served and right.
    x[:, 1] = np.random.default_rng(5).standard_normal((900, 3))[:, 1]
    out, _ = fit(model, x, y - 1.0, **options)
    assert np.std(y[200:] - 1.0 - out["pred_y"].to_numpy()[200:]) < 0.5


@pytest.mark.parametrize("window", [{"window_rows": 80}, {"window_size": 80.0}])
def test_an_expectile_windows_copy_is_its_rows_batch_fit(window: dict[str, Any]) -> None:
    x, y = design(300, 3, 0.0, 0.0, 1e-7, 8)
    out, _ = fit("expectile", x, y, **window)
    pred = out["pred_y"].to_numpy()
    one = np.delete(x, 1, axis=1)
    one[:, -1] *= 1e7
    for i in (150, 220, 299):
        # `window_size` holds the rows of age under 80.
        rows = slice(i - 80 + ("window_size" in window), i + 1)
        w = np.r_[np.ones(i - rows.start), 0.0]
        assert pred[i] == pytest.approx(batch("expectile", one[rows], y[rows], w)[-1], abs=1e-4)


@pytest.mark.parametrize("model", ["huber", "quantile", "expectile"])
def test_a_pair_that_becomes_a_copy_follows_the_target(model: str) -> None:
    """The features merge at row 300 and the slope doubles at row 900."""
    n = 1500
    x, y = design(n, 3, 0.0, 0.0, 1.0, 9)
    x[:300, 1] = np.random.default_rng(10).standard_normal(300)
    y[900:] += x[900:, 0]
    out, _ = fit(model, x, y, half_life=10.0)
    miss = y[1100:] - out["pred_y"].to_numpy()[1100:]
    assert np.sqrt(np.mean(miss**2)) < 0.55


@pytest.mark.parametrize("model", ["huber", "quantile", "expectile"])
@pytest.mark.parametrize("gap", [0.0, 8e-8, 1e-6])
def test_chunks_a_save_and_rows_of_no_weight_change_nothing(model: str, gap: float) -> None:
    n = 500
    x, y = design(n, 3, gap, 1.0 if gap else 0.0, 1e-4, 11)
    whole, _ = fit(model, x, y)
    for chunk, save_at in ((1, None), (37, 222), (1, 250)):
        got, _ = fit(model, x, y, chunk=chunk, save_at=save_at)
        for c in ("pred_y", "withheld_reason", "weight_sum"):
            assert got[c].equals(whole[c], null_equal=True), (chunk, save_at, c)
    # A row of weight 0 beside every seventh, wild in both.
    at = np.repeat(np.arange(n), np.where(np.arange(n) % 7 == 3, 2, 1))
    idle = np.r_[False, at[1:] == at[:-1]]
    wild_y = np.where(idle, 1e3, y[at])
    got, _ = fit(model, x[at], wild_y, weight=np.where(idle, 0.0, 1.0))
    assert got.filter(~pl.Series(idle))["pred_y"].equals(whole["pred_y"], null_equal=True)
