"""Streams with a known truth, and the few calls the ``outlier_threshold``
behaviour tests share.

The line is ``y = 1 + 2 x0 - x1 + 0.5 e`` with standard normal features and
noise, so the truth of a fit is ``BETA`` and its noise spread ``NOISE``. Every
stream is made from the seed it is given.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from rheon import polars as rp

BETA = np.array([1.0, 2.0, -1.0])
NOISE = 0.5


def line(
    seed: int,
    n: int = 4000,
    *,
    far: float = 100.0,
    targets: float = 0.0,
    features: float = 0.0,
    sided: bool = False,
    nu: float | None = None,
    after: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``x`` (n by 2), ``y`` and the noiseless ``mu``.

    ``targets`` and ``features`` are the shares of rows with a target, or
    ``x0``, ``far`` of its spread away (noise for ``y``, 1 for a feature), from
    row ``after`` on: a wild value among the first rows is a limit of the rule,
    tested in ``test_outliers_limits.py``. ``sided`` puts every far target on
    the same side. ``nu`` makes the noise Student's t of unit variance.
    """
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 2))
    e = r.normal(size=n) if nu is None else r.standard_t(nu, size=n) / math.sqrt(nu / (nu - 2))
    mu = BETA[0] + x @ BETA[1:]
    y = mu + NOISE * e
    late = np.arange(n) >= after
    wild = (r.random(n) < targets) & late
    sign = np.ones(n) if sided else r.choice([-1.0, 1.0], n)
    y = y + np.where(wild, far * NOISE * sign, 0.0)
    x = x.copy()
    gone = (r.random(n) < features) & late
    x[gone, 0] += far * r.choice([-1.0, 1.0], gone.sum())
    return x, y, mu


def frame(x: np.ndarray, y: np.ndarray, **cols: Any) -> pl.DataFrame:
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, **cols})


def spec(c: float | None = None, half_life: float = math.inf, **kw: Any) -> dict:
    """An ``ewridge`` of the line, every prediction written."""
    args: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"], "half_life": half_life}
    args |= {"ridge": 1e-9, "min_weight": 0.0, **kw}
    if c is not None:
        args["outlier_threshold"] = c
    return rp.spec.ewridge("m", **args)


def run(s: dict, df: pl.DataFrame) -> tuple[pl.DataFrame, rp.ModelBank]:
    """The fields of ``s`` over ``df``, and the bank."""
    bank = rp.ModelBank([s], threads=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = bank.fit_predict(df)
    return out.unnest("m"), bank


def preds(s: dict, df: pl.DataFrame, name: str = "pred_y") -> np.ndarray:
    return run(s, df)[0][name].to_numpy()


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(np.square(a))))


def coefficients(s: dict, df: pl.DataFrame) -> np.ndarray:
    """``[intercept, b0, b1]`` after the last row."""
    out, _ = run({**s, "coef_every": 0.0}, df)
    return np.array(next(c for c in reversed(out["coef"].to_list()) if c is not None))


def capped(bank: rp.ModelBank, part: str = "target") -> int:
    """Rows the ``target`` or ``feature`` part has given less weight."""
    return int(bank.summary()[f"outlier_rows_{part}"].sum())


def saved(bank: rp.ModelBank) -> dict[str, Any]:
    """The first instance's ranges, from the saved state."""

    def found(at: Any) -> Any:
        if isinstance(at, dict) and at.get("outliers"):
            return at["outliers"][0]
        inner: Sequence[Any] = (
            list(at.values()) if isinstance(at, dict) else at if isinstance(at, list) else ()
        )
        return next((f for f in map(found, inner) if f), None)

    return found(json.loads(bank.write_json()))


def target_limit(bank: rp.ModelBank, c: float) -> float:
    """The distance the next residual is capped past: ``q(c, n) sqrt(S)``."""
    t = saved(bank)["targets"][0]
    if not t["weight_sq"] or t["majority_net"] > t["weight"] / 2:
        return math.inf
    n = t["weight"] ** 2 / t["weight_sq"]
    a = (c * (8 * n + 3) / (8 * n + 1)) ** 2 / n
    q2 = n * math.expm1(a) if a < 700 else math.inf
    return math.sqrt(q2 * t["scale_sq"])
