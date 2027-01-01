"""A hard window over columns whose means are many of their spreads from 0:
each windowed model against the moments of the rows inside, formed exactly.

The oracle is exact: the columns less their level are exact differences of
doubles, their weighted moments are sums of rationals, and only the closed
form at the end is rounded, on moments about the mean. Errors are
root-mean-squares over the reads, in the statistic's own standard errors.

An output at the level itself, a mean or a prediction, is a double there, so
it has an error of about ``1e-16`` of the level however it is formed.
``FORMER`` is what 2.3.0 read on the same rows at its most accurate, a
half-life well under the window; its window subtracted one running sum from
another. A spread has no such error, and the window's sums, which keep each
mean with what its double leaves out, give it none at any level: 2.3.0 read up
to ``6e-7`` of a standard error there at a level of ``1e9``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest

from rheon import polars as rp

TIER = "mixed"

WINDOW = 100
N = 460
LEVELS = (0.0, 1e3, 1e6, 1e9)
SEEDS = range(4)
HALF_LIVES = (math.inf, 30.0)
#: The reads checked, each of a full window.
AT = tuple(range(150, N, 9))

KINDS = (
    "ewridge",
    "ewridge_pairwise",
    "ewridge_own_rows",
    "lasso",
    "ar",
    "vector_ar",
    "marginal",
    "marginal_lags",
    "ew_cov",
    "ew_class",
    "ew_class_diag",
)

F = ["x0", "x1"]


def spec(kind: str, **kw: Any) -> dict[str, Any]:
    fit = {"ridge": 0.0, "max_error_inflation": math.inf, "emit_sigma": True}
    if kind.startswith(("ewridge", "lasso", "vector_ar")):
        kw["max_rows_between_solves"] = 1
    match kind:
        case "ewridge":
            return rp.spec.ewridge("m", targets=["y"], features=F, **fit, **kw)
        case "ewridge_pairwise" | "ewridge_own_rows":
            gaps = kind.removeprefix("ewridge_")
            return rp.spec.ewridge(
                "m", targets=["y", "gappy"], features=F, target_gaps=gaps, **fit, **kw
            )
        case "lasso":
            return rp.spec.lasso("m", targets=["y"], features=F, penalties=[1e-12], **kw)
        case "ar":
            return rp.spec.ar("m", targets=["y"], lags=2, **fit, **kw)
        case "vector_ar":
            return rp.spec.vector_ar("m", targets=["y", "z"], lags=1, **fit, **kw)
        case "marginal":
            return rp.spec.marginal("m", targets=["y"], features=F, **kw)
        case "marginal_lags":
            return rp.spec.marginal(
                "m", targets=["y"], features=F, lags=[1], window_lags=True, **kw
            )
        case "ew_cov":
            return rp.spec.ew_cov("m", features=F, stats=["mean", "var", "cov"], bias=True, **kw)
    if kind.endswith("diag"):
        kw["covariance_type"] = "diag"
    return rp.spec.ew_class(
        "m",
        features=F,
        label="lab",
        classes=["a", "b"],
        precision_prior=1e-12,
        reg_param=0.0,
        **kw,
    )


class Rows:
    """Columns of spread about 1 at ``level``, and what each is less it: the
    difference of two doubles that close is exact."""

    def __init__(self, level: float, seed: int, half_life: float) -> None:
        self.half_life = half_life
        g = np.random.default_rng(seed)
        e = g.normal(size=(N, 4))
        y = np.zeros(N)
        z = np.zeros(N)
        for i in range(1, N):
            y[i] = 0.4 * y[i - 1] + 0.3 * z[i - 1] + 0.6 * e[i, 0] - 0.4 * e[i, 1] + 0.5 * e[i, 2]
            z[i] = 0.5 * z[i - 1] + e[i, 3]
        self.level = level
        self.w = g.uniform(0.5, 2.0, N)
        self.lab = e[:, 0] + g.normal(0.0, 0.7, N) > 0.0
        # A target absent on one row in five.
        self.seen = g.uniform(size=N) > 0.2
        self.far = {"x0": level + e[:, 0], "x1": level + e[:, 1], "y": level + y, "z": level + z}
        self.near = {k: v - level for k, v in self.far.items()}

    def frame(self, near: bool = False) -> pl.DataFrame:
        cols = self.near if near else self.far
        gappy = pl.when(pl.Series(self.seen)).then(pl.Series(cols["y"]))
        lab = np.where(self.lab, "a", "b")
        return pl.DataFrame({**cols, "w": self.w, "lab": lab}).with_columns(gappy=gappy)

    def moments(self, cols: list[np.ndarray], rows: np.ndarray) -> Moments:
        age = 0.5 ** ((N - rows) / self.half_life)
        return Moments([c[rows] for c in cols], self.w[rows] * age)


class Moments:
    """The weight, means and covariances of some rows, each a rational formed
    exactly and rounded once."""

    def __init__(self, cols: list[np.ndarray], w: np.ndarray) -> None:
        k = len(cols)
        weights = [Fraction(float(v)) for v in w]
        z = [[Fraction(float(v)) for v in c] for c in cols]
        total = sum(weights)
        m = [sum(a * b for a, b in zip(weights, c, strict=True)) / total for c in z]
        cov = np.empty((k, k))
        for i in range(k):
            for j in range(i + 1):
                raw = sum(a * b * c for a, b, c in zip(weights, z[i], z[j], strict=True))
                cov[i, j] = cov[j, i] = float(raw / total - m[i] * m[j])
        self.w, self.m, self.cov = float(total), np.array([float(v) for v in m]), cov
        self.n = float(total * total / sum(a * a for a in weights))

    def fit(self, at: np.ndarray) -> tuple[float, float]:
        """The last column on the rest, predicted at ``at``, and its standard
        error."""
        s, c = self.cov[:-1, :-1], self.cov[:-1, -1]
        beta, d = np.linalg.solve(s, c), at - self.m[:-1]
        left = self.cov[-1, -1] - c @ beta
        return self.m[-1] + d @ beta, math.sqrt(left * (1.0 + d @ np.linalg.solve(s, d)) / self.n)


def want(kind: str, s: Rows, i: int) -> dict[str, tuple[float, float]]:
    """Each output of the read at row ``i``, its level taken out, with its
    standard error."""
    c = s.near
    out: dict[str, tuple[float, float]] = {}
    if kind.startswith("marginal"):
        # Its table is read once the row is learned.
        rows = np.arange(i + 1 - WINDOW, i + 1)
        for f in F:
            m = s.moments([c[f], c["y"]], rows)
            (vx, cxy), vy = m.cov[0], m.cov[1, 1]
            root = math.sqrt(m.n)
            beta = cxy / vx
            out |= {
                f"{f} mean_x": (m.m[0], math.sqrt(vx) / root),
                f"{f} mean_y": (m.m[1], math.sqrt(vy) / root),
                f"{f} var_x": (vx, vx * math.sqrt(2) / root),
                f"{f} var_y": (vy, vy * math.sqrt(2) / root),
                f"{f} cov": (cxy, math.sqrt(vx * vy + cxy * cxy) / root),
                f"{f} beta": (beta, math.sqrt(vy / vx - beta * beta) / root),
            }
        return out
    rows = np.arange(i + 1 - WINDOW, i)
    x = [c[f] for f in F]
    at = np.array([v[i] for v in x])
    if kind == "ew_cov":
        m = s.moments(x, rows)
        sd, root = np.sqrt(np.diag(m.cov)), math.sqrt(m.n)
        for j, f in enumerate(F):
            out[f"mean_{f}"] = (m.m[j], sd[j] / root)
            out[f"var_{f}"] = (sd[j] ** 2, sd[j] ** 2 * math.sqrt(2) / root)
        both = math.hypot(sd[0] * sd[1], m.cov[0, 1]) / root
        return out | {"cov_x0_x1": (m.cov[0, 1], both)}
    if kind.startswith("ew_class"):
        score, var = [], 0.0
        for of in (s.lab, ~s.lab):
            m = s.moments(x, rows[of[rows]])
            cov = np.diag(np.diag(m.cov)) if kind.endswith("diag") else m.cov
            d = at - m.m
            far = d @ np.linalg.solve(cov, d)
            score.append(math.log(m.w) - 0.5 * (far + np.linalg.slogdet(cov)[1]))
            # The score's own error: of the mean, `far`, and of the two
            # variances it is read at.
            var += (far + 0.5 * far * far + 2.0) / m.n
        p = 1.0 / (1.0 + math.exp(score[1] - score[0]))
        return {"p_a": (p, max(p * (1.0 - p), 1e-3) * math.sqrt(var))}
    if kind == "ar":
        x, targets = [np.roll(c["y"], 1), np.roll(c["y"], 2)], {"y": c["y"]}
    elif kind == "vector_ar":
        x, targets = [np.roll(c["y"], 1), np.roll(c["z"], 1)], {"y": c["y"], "z": c["z"]}
    else:
        targets = {"y": c["y"]}
    at = np.array([v[i] for v in x])
    for name, y in targets.items():
        out[f"pred_{name}"] = s.moments([*x, y], rows).fit(at)
    if kind == "ewridge_own_rows":
        out["pred_gappy"] = s.moments([*x, c["y"]], rows[s.seen[rows]]).fit(at)
    if kind == "ewridge_pairwise":
        # The features' covariance over every row, the rest over the target's.
        every, own = s.moments([*x, c["y"]], rows), s.moments([*x, c["y"]], rows[s.seen[rows]])
        beta = np.linalg.solve(every.cov[:2, :2], own.cov[:2, 2])
        out["pred_gappy"] = (own.m[2] + (at - own.m[:2]) @ beta, own.fit(at)[1])
    return out


def located(name: str) -> bool:
    """Whether an output moves with the level."""
    return name.startswith(("pred_", "mean_")) or " mean_" in name


def reads(kind: str, one: dict[str, Any], df: pl.DataFrame) -> dict[int, dict[str, float]]:
    """The model's outputs at each row of ``AT``, ``marginal``'s from its
    table once the row is learned."""
    bank = rp.ModelBank([one])
    if not kind.startswith("marginal"):
        out = bank.fit_predict(df)["m"].struct.unnest()
        return {i: out.row(i, named=True) for i in AT}
    got: dict[int, dict[str, float]] = {}
    start = 0
    for i in AT:
        bank.fit_predict(df[start : i + 1])
        start, table = i + 1, bank.marginal("m").drop("group", strict=False)
        got[i] = {
            f"{r['feature']} {k}": v
            for r in table.iter_rows(named=True)
            for k, v in r.items()
            if isinstance(v, float)
        }
    return got


#: 2.3.0's error in the outputs at the level, over the level.
FORMER = {
    "ewridge": 9.5e-16,
    "ewridge_pairwise": 9.0e-16,
    "ewridge_own_rows": 9.0e-16,
    "lasso": 9.4e-16,
    "ar": 6.0e-16,
    "vector_ar": 5.7e-16,
    "marginal": 4.0e-16,
    "marginal_lags": 4.0e-16,
    "ew_cov": 4.1e-16,
}
#: Room over it for which way four streams' roundings fall, here and on
#: another platform.
ROOM = 1.25


def errors(kind: str, level: float, half_life: float) -> dict[bool, float]:
    """The error of the outputs at the level (``True``) and of the rest."""
    squares: dict[bool, list[float]] = {True: [], False: []}
    for seed in SEEDS:
        s = Rows(level, seed, half_life)
        one = spec(kind, half_life=half_life, window_size=WINDOW, min_weight=1e-9, weight="w")
        got = reads(kind, one, s.frame())
        for i in AT:
            for name, (v, se) in want(kind, s, i).items():
                at_level = located(name)
                g = got[i][name]
                assert g is not None, f"{name} withheld at row {i}"
                squares[at_level].append(((g - level * at_level - v) / se) ** 2)
    return {k: math.sqrt(float(np.mean(v))) for k, v in squares.items() if v}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("level", "half_life"),
    [
        pytest.param(
            level,
            half_life,
            marks=()
            if (level, half_life) == (1e9, 30.0)
            else pytest.mark.extended(reason="the same models at each other level and decay"),
        )
        for level in LEVELS
        for half_life in HALF_LIVES
    ],
)
def test_a_window_is_as_accurate_far_from_zero(kind: str, level: float, half_life: float) -> None:
    got = errors(kind, level, half_life)
    # The penalty of 1e-12 moves `lasso` by 1e-11, and a logit's rounding
    # `ew_class`'s probabilities by 1e-13, at any level.
    floor = {"lasso": 1.2e-11, "ew_class": 3e-13, "ew_class_diag": 3e-13}.get(kind, 1e-14)
    assert got.get(False, 0.0) <= floor
    if True in got:
        assert got[True] <= floor + ROOM * FORMER[kind] * level


def table(kind: str, one: dict[str, Any], df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Every number the model gives at the rows of ``AT``."""
    if kind.startswith("marginal"):
        bank, parts, start = rp.ModelBank([one]), [], 0
        for i in AT:
            bank.fit_predict(df[start : i + 1])
            start = i + 1
            parts.append(bank.marginal("m").with_columns(cs.list().list.first()))
        out = pl.concat(parts)
    else:
        out = rp.ModelBank([one]).fit_predict(df)["m"].struct.unnest()[list(AT)]
    return {c.name: c.to_numpy() for c in out.select(cs.float()) if not c.is_null().all()}


@pytest.mark.parametrize(
    ("kind", "how"),
    [(k, "each row") for k in KINDS]
    + [(k, "each tenth row") for k in KINDS]
    + [(k, "late labels") for k in KINDS if "ar" not in k.split("_") and k != "marginal_lags"],
)
def test_a_window_reads_the_same_at_any_level(kind: str, how: str) -> None:
    """The columns at ``1e9`` and the same less it, an exact difference, give
    one fit: under blocks of ten rows, under labels that come up to 29 rows
    late, into blocks already pooled, and in what is read beside the fit, the
    residual's spread and the lag correlations."""
    level = 1e9
    s = Rows(level, 7, 30.0)
    kw: dict[str, Any] = {"each tenth row": {"max_rows_between_snapshots": 10}}.get(how, {})
    far, near = s.frame(), s.frame(near=True)
    if how == "late labels":
        g = np.random.default_rng(8)
        t = np.arange(float(N))
        known = t + np.where(g.uniform(size=N) < 0.3, g.integers(1, 30, N), 0)
        far, near = (f.with_columns(t=pl.Series(t), known=pl.Series(known)) for f in (far, near))
        kw = {"clock": "t", "label_clock": "known", "gap_cap": 1e9}
    one = spec(kind, half_life=30.0, window_size=WINDOW, min_weight=1e-9, weight="w", **kw)
    a, b = table(kind, one, far), table(kind, one, near)
    assert a.keys() == b.keys()
    for name, v in a.items():
        at_level = located(name)
        # A residual has the prediction's rounding, and its spread has it.
        rounds = at_level or name.startswith(("resid_", "sigma_"))
        scale = max(float(np.nanstd(b[name])), 1e-3 * float(np.nanmax(np.abs(b[name]))))
        bound = 2e-15 * level if rounds else 3e-14
        np.testing.assert_allclose(
            v - level * at_level, b[name], rtol=0.0, atol=bound * scale, err_msg=name
        )
