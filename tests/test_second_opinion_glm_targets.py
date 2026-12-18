"""A multi-target ``glm`` fits each target from its own rows (PLAN 635;
review 2026-12-05, THY-08).

Each target's penalty is ``R`` times its features' mean squares over the
rows that carry that target, so a row with the target null moves nothing of
it, and each target of the model fits as a model of that target alone. With
one mean square shared by the targets, a target's fit was re-solved on rows
where it was null, at a penalty the other targets' rows set: after a stretch
where they saw a feature 100 times as large, its slope moved by 2% a null
row, past the truth.

Two oracles:

- each target's predictions and coefficients equal, to the bit, those of a
  bank of that target alone over the same rows, on streams with stretches
  where a target is null and the features' scale moves;
- each target's refit is statsmodels' fit of that target's own rows: at a
  negligible ridge statsmodels' ``GLM(...).fit()`` within ``1e-4`` of its
  standard errors, and at ``ridge = 1`` statsmodels' penalized score,
  ``GLM.score(b) - P b``, vanishes at the bank's coefficients after the
  refit and after the null rows that follow it.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "essential"

M = 3
FEATURES = ["x1", "x2"]


def stream(n: int, seed: int) -> pl.DataFrame:
    """Two standard normal features scaled by stretches (100 on rows 0-59,
    10 on 120-149, 1 elsewhere) and three Poisson targets at log-linear
    means of the unscaled features. Target 1 is null on rows 0-59, 120-149
    and 240-279; target 2 on 80-179; every target on each row ``i % 17 ==
    9``. Weights 1, with 0 on every ninth row and 2.5 or 0.4 on others."""
    rng = np.random.default_rng([635, seed])
    i = np.arange(n)
    scale = np.where(i < 60, 100.0, np.where((i >= 120) & (i < 150), 10.0, 1.0))
    z = rng.standard_normal((n, 2))
    cols: dict[str, object] = {"x1": z[:, 0] * scale, "x2": z[:, 1] * scale}
    gap = {
        1: (i < 60) | ((i >= 120) & (i < 150)) | ((i >= 240) & (i < 280)),
        2: (i >= 80) & (i < 180),
    }
    for j in range(M):
        mu = np.exp(0.3 + 0.1 * j + 0.5 * z[:, 0] - (0.2 + 0.1 * j) * z[:, 1])
        y = rng.poisson(mu).astype(float)
        null = (i % 17 == 9) | gap.get(j, np.zeros(n, bool))
        cols[f"y{j}"] = [None if k else float(v) for v, k in zip(y, null, strict=True)]
    cols["w"] = np.select([i % 9 == 4, i % 9 == 2, i % 9 == 6], [0.0, 2.5, 0.4], 1.0)
    return pl.DataFrame(cols)


def fit(df: pl.DataFrame, targets: list[str], **kw: object) -> pl.DataFrame:
    s = rp.spec.glm(
        "m",
        # The penalty these oracles write longhand: each feature's mean
        # square, the first release's form (`standardize=None`).
        standardize=None,
        targets=targets,
        features=FEATURES,
        family="poisson",
        weight="w",
        coef_every=1,
        min_weight=0.0,
        **{"half_life": float("inf"), **kw},
    )
    return rp.ModelBank([s]).fit_predict(df).unnest("m")


def coefs(s: pl.Series, width: int) -> np.ndarray:
    """The coefficients a row, NaN on a row that emits none (weight 0)."""
    return np.array([[np.nan] * width if c is None else c for c in s.to_list()], dtype=float)


def bits(s: pl.Series) -> np.ndarray:
    """Each float's bits, every NaN and null one value."""
    a = s.cast(pl.Float64).fill_null(float("nan")).to_numpy().copy()
    a[np.isnan(a)] = np.nan
    return a.view(np.int64)


SETTINGS = {
    "refit 25": {"refit_rows": 25},
    "adaptive, decay": {"half_life": 60.0},
    "no refit": {"refit_rows": 0},
}


@pytest.mark.parametrize("setting", list(SETTINGS))
@pytest.mark.parametrize("seed", [1, 2])
def test_each_target_is_its_single_target_twin_to_the_bit(setting, seed):
    df = stream(400, seed)
    kw = SETTINGS[setting]
    multi = fit(df, [f"y{j}" for j in range(M)], **kw)
    k = len(FEATURES) + 1
    coef = coefs(multi["coef"], M * k)
    for j in range(M):
        twin = fit(df, [f"y{j}"], **kw)
        assert np.array_equal(bits(multi[f"pred_y{j}"]), bits(twin[f"pred_y{j}"])), (setting, j)
        own = coefs(twin["coef"], k)
        got = coef[:, j * k : (j + 1) * k]
        assert np.array_equal(got.view(np.int64), own.view(np.int64)), (setting, j)


def own_rows(df: pl.DataFrame, j: int, upto: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Target ``j``'s rows of weight above 0 among the first ``upto``: the
    design with its intercept, the target and the weight."""
    d = df.head(upto).filter(pl.col(f"y{j}").is_not_null() & (pl.col("w") > 0))
    X = np.column_stack([np.ones(d.height), d["x1"].to_numpy(), d["x2"].to_numpy()])
    return X, d[f"y{j}"].to_numpy(), d["w"].to_numpy()


def penalty(X: np.ndarray, ridge: float, w: np.ndarray) -> np.ndarray:
    """``R u`` times each feature's weighted mean square over the rows, ``u =
    Σw²/Σw`` the weights' own size (``R`` pseudo-rows of it), the intercept
    unpenalized: the refit's penalty, written from its definition."""
    msq = (w[:, None] * X[:, 1:] ** 2).sum(axis=0) / w.sum()
    u = (w * w).sum() / w.sum()
    return np.concatenate([[0.0], ridge * u * msq])


def teaching(df: pl.DataFrame, j: int) -> np.ndarray:
    """Whether each row teaches target ``j``: present, of weight above 0."""
    return (df[f"y{j}"].is_not_null() & (df["w"] > 0)).to_numpy()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_each_targets_refit_is_statsmodels_fit_of_its_own_rows(seed):
    """The refit's count is target 1's rows before row 120, so its refit
    runs on its last row before the 30 rows where it is null and the others
    see the features at 10 times their scale; each target's coefficients
    are checked from its refit's row through the rows after it that do not
    carry it."""
    df = stream(400, seed)
    targets = [f"y{j}" for j in range(M)]
    k = len(FEATURES) + 1
    refit = int(teaching(df, 1)[:120].sum())
    near = coefs(fit(df, targets, refit_rows=refit, ridge=1e-10)["coef"], M * k)
    coef = coefs(fit(df, targets, refit_rows=refit, ridge=1.0)["coef"], M * k)
    fam = sm.families.Poisson()
    for j in range(M):
        at = int(np.flatnonzero(teaching(df, j))[refit - 1])
        X, y, w = own_rows(df, j, at + 1)
        assert len(y) == refit
        present = df[f"y{j}"].is_not_null().to_numpy()
        nxt = at + 1
        while nxt < df.height and not present[nxt]:
            nxt += 1
        if j == 1:
            assert nxt - at > 25, (at, nxt)
        model = sm.GLM(y, X, family=fam, freq_weights=w)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = model.fit(method="IRLS", tol=1e-12, maxiter=200)
        gap = np.abs(near[at, j * k : (j + 1) * k] - f.params) / f.bse
        assert gap.max() < 1e-4, (j, gap)
        pen = penalty(X, 1.0, w)
        rows = [r for r in range(at, nxt) if not np.isnan(coef[r, 0])]
        assert rows and rows[0] == at
        for row in rows:
            b = coef[row, j * k : (j + 1) * k]
            score = model.score(b, scale=1.0) - pen * b
            info = -model.hessian(b, scale=1.0, observed=False) + np.diag(pen)
            # The score in the fit's own units: its Newton step's size.
            step = np.abs(np.linalg.solve(info, score))
            assert step.max() < 1e-8, (j, row - at, step)
