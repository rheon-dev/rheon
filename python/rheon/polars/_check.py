"""Implementation of :meth:`~rheon.polars.ModelBank.check` over persisted bank state.

Every check reads existing state tables (``summary``, ``describe``,
``solve_failures``, ``last_row``, ``gram``, ``marginal``, and ``audit``),
adding no work during streaming and returning identical findings on loaded
banks. Thresholds and severity rules are documented in
:meth:`~rheon.polars.ModelBank.check`.
"""

from __future__ import annotations

import math
import sys
import typing
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    from rheon.gram import Gram
    from rheon.polars._bank import ModelBank

#: The page that explains each finding, with a recipe for it: a message ends
#: with this address and ``#<code>``, the anchor of that code's section
#: (docs/PLAN.md task 224).
DATA_QUALITY = "https://github.com/rheon-dev/rheon/blob/main/docs/DATA-QUALITY.md"

#: Every code a finding can carry. ``tests/test_data_quality.py`` holds it to
#: the docstring's tables and to the anchors of ``docs/DATA-QUALITY.md``.
CODES = frozenset(
    [
        # read from what every bank keeps (task 223 (a))
        "nothing_learned",
        "missing",
        "few_learned",
        "constant",
        "level_over_spread",
        "scales_apart",
        "ridge_shrinks",
        "collinear",
        "leakage",
        "step_back",
        "resets",
        "few_rows",
        "group_sizes",
        "never_settled",
        "below_min_weight",
        "withheld",
        "low_support",
        "solve_failures",
        "conformal_delay",
        "not_checked",
        "past_limit",
        "crossed_bracket",
        "row_kinds",
        "dominant_value",
        # read from an audit (task 223 (b))
        "sentinel",
        "frozen",
        "few_values",
        "random_walk",
        "heavy_tails",
        "duplicate",
        "duplicate_stamps",
        "gaps",
        "irregular_clock",
    ]
)

#: The severities, worst first: the dtype of the ``severity`` column.
SEVERITY = pl.Enum(["error", "warning", "info"])

#: The columns of the findings frame, in order.
SCHEMA = pl.Schema(
    [
        ("severity", SEVERITY),
        ("code", pl.String()),
        ("spec", pl.String()),
        ("group", pl.String()),
        ("column", pl.String()),
        ("value", pl.Float64()),
        ("threshold", pl.Float64()),
        ("message", pl.String()),
    ]
)

#: A feature or weight column null on this share of rows or more (``missing``).
MISSING_SHARE = 0.1
#: A target null on this share of rows or more (``missing``, info).
MISSING_TARGET_SHARE = 0.5
#: Fewer than this share of the rows fed processed: the rest skipped for a
#: missing feature or weight (``few_learned``).
PROCESSED_SHARE = 0.5
#: ``lasso``'s coordinate descent runs out of sweeps on occasional solves of
#: correlated features past its warm-up (a cap hit while the rows are too few
#: for the features is not counted). It is told where its share of the
#: descents run is past this rate by more than chance: the exact binomial
#: tail of the failures counted, at this rate, is below ``LASSO_FAIL_LEVEL``
#: (``solve_failures``). The descents are the model's own count, so the rate
#: is failures over the solves they were drawn from, whatever the solve
#: schedule; 2 of 2 is told, 2 of 20 is not, with no floor of rows.
LASSO_FAIL_RATE = 0.05
LASSO_FAIL_LEVEL = 0.05
#: ``|mean| / std`` past which a model that centres its features is told its
#: input keeps few digits of its variation (``level_over_spread``, info).
LEVEL_INFO = 1e6
#: A level or a spread ratio counts only when it is this many standard errors
#: from what a column with no level, or of equal spread, would show by chance.
SIGMAS = 5.0
#: The largest variance inflation factor, and Belsley's condition index, past
#: which a design is collinear (``collinear``).
COLLINEAR = 30.0
#: ``|corr(feature, target)|`` at or past which a feature is the target, or
#: nearly (``leakage``).
LEAKAGE = 0.9999
#: The chance by which a Gram's finding may be noise: a variance inflation
#: factor's or a correlation's exact test against no relation at the Kish
#: size, at the one-sided normal tail ``SIGMAS`` standard errors out, so a
#: young Gram is read by its own uncertainty and no count of rows.
GRAM_LEVEL = 0.5 * math.erfc(SIGMAS / math.sqrt(2.0))
#: ``ridge / var`` at or past which the ridge takes a fifth of a coefficient
#: (``ridge_shrinks``).
RIDGE_OVER_VAR = 0.25
#: ``settled_frac`` below one half-life of clock (``never_settled``).
SETTLED = 0.5
#: The smallest coefficient's data share below which the ridge, not the data,
#: set it (``low_support``): the command line's readiness line uses the same.
SUPPORT = 0.5
#: The largest group's learned rows over the smallest's (``group_sizes``).
GROUP_SIZES = 100.0
#: Delayed conformal loop gain ``rate * g(alpha) * n`` at or past which a fixed
#: ``conformal_rate`` overshoots and widens intervals under a label delay
#: (``conformal_delay``): twice the 0.5 bound ``conformal_rate="auto"`` holds
#: the loop under, and below the linear stability edge ``pi / 2``.
CONFORMAL_DELAY_GAIN = 1.0
#: The loop-gain ceiling ``conformal_rate="auto"`` holds the tracker under,
#: used to compute the suggested fixed rate in ``conformal_delay``.
_CONFORMAL_AUTO_BOUND = 0.5

# -- ``dominant_value``: one value that holds most of a column's spread -------

#: ``R``, the share of a column's squared deviation from its mean that goes
#: when its farthest value is taken out, past which ``dominant_value`` is
#: reported: one row then holds more than all the others together. Two rows
#: at opposite ends can each reach ``n / (2 (n - 1))``, just over one half,
#: so it is not always one row alone; the Bonferroni ``p`` is a bound either way.
DOMINANT_SHARE = 0.5
#: ``R`` at or past which it is a ``warning``: the row holds nine times what
#: all the others hold together.
DOMINANT_WARNING = 0.9
#: The kinds whose fit forgets a row as their ``half_life`` (or ``lam``) says,
#: so ``dominant_value`` may offer one; ``kalman``'s coefficients forget by
#: ``coef_half_life``. Each was measured on a stream with a wild value 100
#: half-lives before its end; a kind not listed is not told it forgets.
_FORGETS = frozenset(
    [
        "ewridge",
        "lasso",
        "huber",
        "quantile",
        "expectile",
        "rls",
        "sgd",
        "pa",
        "ftrl",
        "glm",
        "ew_cov",
        "marginal",
    ]
)

# -- the thresholds of the checks that read an ``audit`` (task 223 (b)) -------

#: The most repeated value's share of a column's usable values at or past
#: which it may be a sentinel (``sentinel``) ...
SENTINEL_SHARE = 0.01
#: ... when its count is at least this many times the next value's upper
#: bound, the next count plus the counters' error.
SENTINEL_RATIO = 5.0
#: ``frozen`` weighs the rows equal to the row before, ``repeats``, against
#: the changes at the column's smallest nonzero step, ``at_step`` (review 6,
#: C-1). A column that moves smoothly at that resolution repeats about half
#: as often as it takes the step either way; a stale feed adds repeats it
#: has no step for. Less the repeats its values' frequencies give by chance,
#: ``chance = adjacent * equal_by_chance``, a column is frozen when
#: ``(repeats - chance - at_step) / sqrt(repeats + at_step)``, a standard
#: score of the repeats against the step's count, is this many or more ...
FROZEN_SIGMAS = 5.0
#: ... and its smallest step is less than this share of its moves. A column
#: whose smallest step is half its moves or more moves on a coarse grid (an
#: hour, a regime, a price in ticks, a count), where a repeat is one of its
#: steps and an atom cannot be told.
FROZEN_GRID = 0.5
#: At most this many distinct values, the set of them complete: a category or
#: a flag stored as numbers (``few_values``). The set is complete where the
#: chance the next row brings a value not yet seen is small: Good and
#: Turing's estimate of that chance is the share of rows whose value was seen
#: once, at most the distinct values over the rows, held under
#: ``FEW_VALUES_UNSEEN`` (a flag's two values over 40 rows, ten over 200).
FEW_VALUES = 10
FEW_VALUES_UNSEEN = 0.05
#: The random-walk check (``random_walk``) tells a column that persists and
#: cannot be told from a unit root: its lag-1 slope is told from 0 at its own
#: standard error, ``r sqrt(n - 2) / sqrt(1 - r^2)`` past this ``t`` (the
#: slope's ``t`` in a regression with a constant, from the lag-1
#: correlation ``r`` of ``n`` adjacent pairs) ...
RANDOM_WALK_PERSISTS_T = 1.96


def _f_sf(f: float, d1: float, d2: float) -> float:
    """``P(F > f)`` for ``F ~ F(d1, d2)``: ``I_x(d2/2, d1/2)`` at ``x = d2 /
    (d2 + d1 f)``; NaN where a degree of freedom is not positive."""
    if not (d1 > 0.0 and d2 > 0.0) or math.isnan(f):
        return math.nan
    if f <= 0.0:
        return 1.0
    if math.isinf(f):
        return 0.0
    from rheon import _rheon as _native

    return float(_native.special_betainc(0.5 * d2, 0.5 * d1, d2 / (d2 + d1 * f)))


def vif_is_signal(vif: float, n: float, p: int) -> bool:
    """Whether a variance inflation factor is told from sampling noise: a
    feature's ``R_j² = 1 − 1/VIF`` on the other ``p − 1`` of ``p`` features
    has ``(R²/(p − 1)) / ((1 − R²)/(n − p))`` distributed as ``F(p − 1, n −
    p)`` where it has no relation to them, ``n`` the Kish size, so the factor
    is signal where that tail is under ``GRAM_LEVEL``. This replaced a wait
    for ten Kish rows a coefficient, the events-per-variable rule of thumb:
    a VIF of 30 among five features at ``n = 7`` has a tail of 0.066 and is
    not flagged, and at ``n = 40`` one of 2.5e-25 is."""
    if not (vif > 1.0 and n > p and p >= 2):
        return False
    r2 = 1.0 - 1.0 / vif
    if r2 >= 1.0:
        return True
    f = (r2 / (p - 1)) / ((1.0 - r2) / (n - p))
    return _f_sf(f, p - 1.0, n - p) < GRAM_LEVEL


def corr_is_signal(r: float, n: float) -> bool:
    """Whether a correlation is told from none at Kish size ``n``: ``t = r
    sqrt((n − 2)/(1 − r²))`` is Student's ``t`` with ``n − 2`` degrees of
    freedom under none, its two-sided tail under ``GRAM_LEVEL``."""
    if not n > 2.0:
        return False
    if abs(r) >= 1.0:
        return True
    from rheon import _rheon as _native

    t = abs(r) * math.sqrt((n - 2.0) / (1.0 - r * r))
    return 2.0 * float(_native.special_student_t_sf(t, n - 2.0)) < GRAM_LEVEL


def mackinnon_tau_c(n: int) -> float:
    """MacKinnon (2010) 5% finite-sample response-surface critical value for
    the constant-only Dickey-Fuller unit-root test at ``n`` regression
    observations (matching ``statsmodels.tsa.stattools.adfuller``)."""
    inv = 1.0 / float(n)
    return -2.86154 - 2.8903 * inv - 4.234 * inv * inv - 40.04 * inv * inv * inv


def _binomial_tail(f: int, n: int, p: float) -> float:
    """``P(X >= f)`` for ``X ~ Binomial(n, p)``: exact below 10,000 trials,
    summed in logs, and the normal approximation with continuity
    correction above."""
    if f <= 0:
        return 1.0
    if f > n:
        return 0.0
    if n > 10_000:
        z = (f - 0.5 - n * p) / math.sqrt(n * p * (1.0 - p))
        return 0.5 * math.erfc(z / math.sqrt(2.0))
    lp, lq = math.log(p), math.log1p(-p)
    below = 0.0
    for k in range(f):
        below += math.exp(
            math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq
        )
    return max(0.0, 1.0 - below)


def mackinnon_tau_c_1pct(n: int) -> float:
    """... and its Dickey-Fuller statistic is above MacKinnon's (2010) 1%
    finite-sample critical value at ``n`` regression observations, constant
    only (statsmodels' ``adfuller`` row). The check's alarm is a failure to
    reject, so its miss rate on a true random walk is the level: 1 in 100.
    With no row count: white noise is flagged at most about 1% of the time at
    any ``n``, and a random walk from about a dozen pairs."""
    inv = 1.0 / float(n)
    return -3.43035 - 6.5393 * inv - 16.786 * inv * inv - 79.433 * inv * inv * inv


#: The excess kurtosis, or the largest robust z, at or past which a column's
#: tails are heavy (``heavy_tails``).
HEAVY_KURTOSIS = 5.0
HEAVY_ROBUST_Z = 10.0
#: ``|corr|`` of two columns at or past which they are one (``duplicate``).
DUPLICATE = 0.999
#: The regular steps' coefficient of variation at or past which the clock
#: is irregular (``irregular_clock``).
IRREGULAR_CV = 0.5

#: The regressions: the models that fit coefficients to targets. A new one
#: joins here (``tests/test_check.py`` holds the list to the registry's), and
#: is measured for ``_UNCENTRED_LIMITS`` if it does not centre its features.
_REGRESSIONS = frozenset(
    [
        "ewridge",
        "lasso",
        "kalman",
        "huber",
        "quantile",
        "expectile",
        "ftrl",
        "sgd",
        "fm",
        "pa",
        "rls",
        "glm",
        "tobit",
    ]
)
#: The models whose fit reads a ridge on the mean scale in the features'
#: squared units unless ``standardize``. ``glm`` stays out because its ridge
#: sits on the sum scale (``G + R I``) rather than the mean scale, so
#: ``ridge / var`` is not a shrinkage fraction; ``scales_apart`` catches raw
#: feature-scale mismatch on ``glm`` with ``standardize=False``.
_RIDGED = frozenset(["ewridge", "huber", "quantile", "expectile"])
#: The models that keep a co-moment matrix ``gram()`` reports.
_GRAMMED = frozenset(["ewridge", "lasso", "ew_cov"])

#: Per model that can run uncentred: the ``|mean| / std`` and the ratio of
#: feature spreads at which its out-of-sample R^2 (or expectile skill) had lost
#: no more than 0.05 at half-lives 20, 200 and infinite (docs/PLAN.md task
#: 223's measurement). ``kalman``, ``sgd``, ``pa`` and ``ftrl`` centre unless
#: ``standardize = False`` or ``fit_intercept = False``; ``expectile`` centres
#: whenever ``fit_intercept = True`` (its default); ``glm`` centres its slope
#: penalty under ``standardize = True`` with an intercept (scale-free, keeping
#: an uncentred Gram up to L = 1e6), penalizes raw slopes under
#: ``standardize = False``, and penalizes raw mean squares under legacy
#: ``standardize = None`` or ``fit_intercept = False``; ``rls`` never centres,
#: and its limits are those of a prior ``delta`` above 0.
_UNCENTRED_LIMITS: dict[str, tuple[float, float]] = {
    "ftrl": (0.5, 1.5),
    "kalman": (2.0, 2.0),
    "sgd": (3.0, 3.0),
    "pa": (3.0, 2.0),
    "rls": (math.inf, 30.0),
    # Uncentred `[1, x]` Gram with unpenalized intercept (`P_0 = 0`) and raw
    # slope penalty `R = 1.0` (`standardize = False`) over 2,000 rows (last
    # half, 5-10 seeds) at half-lives 20, 200 and infinite across Poisson,
    # Gamma (log and inverse), binomial and Tweedie (log and power, p = 1.5).
    # Because the intercept is unpenalized, a level costs only the uncentred
    # Gram's conditioning (same as `standardize = True` beside an intercept):
    # at L = 1e6 all 6 family/link pairs hold within 0.05 (k = 2 log/logit
    # <= 0.0002, k = 5 <= 0.027, 0 nulls), while L = 3e6 breaks (k = 5
    # Poisson max +0.096; Gamma/inverse and Tweedie/power 100% nulls) and
    # L = 1e7-3e7 blows up every link. On a narrow second feature (10 seeds),
    # binomial is tightest because Fisher weight W <= 0.25: spread-ratio mean
    # loss at S = 15 is +0.012 / +0.048 / +0.027 (all <= 0.05; S = 16 crosses
    # 0.05 mean at +0.053; S = 20 is +0.070), Gamma/log crosses at S = 20
    # (+0.059), Tweedie/log at S = 20-30, Poisson at S = 30 (2026-12-10).
    "glm": (1e6, 15.0),
    # `tobit` fits raw `[1, x]` by Newton with no penalty, so a feature's
    # scale moves no fit (spread ratios to 1e8 lose 0.000) and a level costs
    # only the information's conditioning: out-of-sample R^2 of
    # `pred` (the censored mean) on one feature censored at 0 (2,000 rows, last half, 5
    # seeds, half-lives 20, 200 and infinite) loses at most 0.0001 up to
    # L = 5e5, and at L = 1e6 every row is withheld `not_identified`
    # (2026-12-20, PLAN 812).
    "tobit": (5e5, math.inf),
    # With `fit_intercept = True` (default), `expectile` centres its moments
    # via Welford's recursion (and `centred_wls` in exact refits/windows) with
    # per-diagonal pivot floors, losing 0.000 up to L = 1e12 and S = 1e8
    # (raw-unit ridge shrinkage under `standardize = False` is caught by
    # `ridge_shrinks`). Without an intercept (`fit_intercept = False`), it
    # solves uncentred `G = E[x x']` with a largest-diagonal 1e-12 pivot
    # floor: under `standardize = False` (or `ridge = 0`) both level and
    # spread ratio hold through 1e6 (max loss <= 0.007, 0 nulls) and fail the
    # pivot floor at 1.5e6 (100% nulls) (2026-12-10).
    "expectile": (1e6, 1e6),
}
#: Models with ``standardize = True`` and ``fit_intercept = False`` scale or
#: penalize by raw second moments without subtracting the mean:
#:
#: - ``kalman``, ``sgd``, ``pa`` and ``ftrl`` scale by raw RMS: spreads apart cost them
#:   nothing (0.000 loss to ratio 100), while two elevated features on
#:   ``y = x0 - x1 + eps`` (N = 2,000, last half, 5 seeds, half-lives 20, 200
#:   and infinite) stay within 0.05 R^2 loss up to L = 2 for ``sgd`` (+0.004
#:   at 2, +0.058 at 3), L = 1 for ``ftrl`` (+0.0007 squared / +0.017 logistic
#:   at 1; +0.095 / +0.076 at 2, 2026-12-13), and L = 15 for ``kalman`` (+0.018,
#:   max +0.021 at 15; max +0.052 at 20) and ``pa`` (-0.023 at 15; +0.051 mean,
#:   +0.070 max at 20) (2026-11-27).
#: - ``glm`` with ``standardize = True`` (or legacy ``None``) and
#:   ``fit_intercept = False`` penalizes slope ``i`` by ``R E[x_i^2]``:
#:   spreads apart cost nothing (0.000 loss to ratio 1e8), while two elevated
#:   features on ``eta = b (x0 - x1)`` (N = 2,000, last half, 5 seeds,
#:   half-lives 20, 200 and infinite, default ``ridge = 1.0``) stay within
#:   0.05 up to L = 8 on binomial (tightest: +0.002 / +0.036 / +0.017, max
#:   +0.049; L = 9 max +0.062; L = 10 mean +0.059) (2026-12-10).
#: - ``expectile`` with ``standardize = True`` (default), ``fit_intercept =
#:   False`` and nonzero ``ridge`` (default ``1e-6``) penalizes slope ``i``
#:   by ``ridge (W / S) E[x_i^2]``: over 10 seeds at tau = 0.1, 0.5 and 0.9
#:   (well-specified through the origin), skill loss stays within 0.05 up to
#:   L = 250 (tau = 0.9: +0.040 / +0.036 / +0.035, max +0.048; L = 300:
#:   +0.069 mean, +0.076 max; tau = 0.5 crosses at L = 400). Spreads apart
#:   still hit its uncentred Cholesky pivot floor at S = 1.5e6 (limit 1e6)
#:   (2026-12-10).
_NO_INTERCEPT_STANDARDIZED_LEVEL: dict[str, float] = {
    "kalman": 15.0,
    "sgd": 2.0,
    "pa": 15.0,
    "ftrl": 1.0,
    "glm": 8.0,
    "expectile": 250.0,
}
#: Legacy ``glm`` with ``standardize = None`` (key omitted in JSON/TOML or
#: saved from the first release) and ``fit_intercept = True`` penalizes each
#: slope by ``R E[x_i^2]`` (raw mean square about 0): spreads apart cost
#: nothing (0.000 loss to ratio 1e8), while elevated features cross 0.05 on
#: binomial past L = 10 (-0.005 / +0.029 / +0.012, max +0.039; L = 15:
#: +0.065 mean, +0.078 max) (2026-12-10).
_GLM_LEGACY_LEVEL = 10.0
#: ``rls``'s level limit is this times ``sqrt(W / delta_left)``, ``W`` the
#: weight its fit holds and ``delta_left`` the part of its prior ``delta I``
#: that has not decayed: ``delta (1 - settled_frac)``, all of ``delta``
#: without decay, and none at the default, which has no such limit. A level
#: costs ``rls`` only through that prior, which pulls the slope and the
#: intercept in raw units; the R^2 it lost over a stream's
#: last tenth was one curve in ``(|mean| / std) sqrt(delta_left / W)`` at
#: half-lives of 200, 2,000 and infinite, over 2,000 and 20,000 rows, and at
#: most 0.05 at 0.9 (review 6, G-8).
RLS_LEVEL = 0.9


@dataclass(frozen=True)
class _Finding:
    severity: str
    code: str
    spec: str
    group: str | None
    column: str | None
    value: float | None
    threshold: float | None
    message: str
    #: The group's place in :meth:`ModelBank.groups`' order.
    rank: int


def _uncentred(spec: dict[str, Any]) -> tuple[float, float] | None:
    """Return level and spread-ratio limits for an uncentered model, or ``None``."""
    model = spec["model"]
    kind = model["type"]
    if kind not in _UNCENTRED_LIMITS:
        return None
    no_int = spec.get("fit_intercept", True) is False
    if kind in ("kalman", "sgd", "pa", "ftrl") and model.get("standardize", True) is not False:
        if no_int:
            return (_NO_INTERCEPT_STANDARDIZED_LEVEL[kind], math.inf)
        return None
    if kind == "glm":
        std = model.get("standardize")
        if std is False:
            return _UNCENTRED_LIMITS["glm"]
        if no_int:
            return (_NO_INTERCEPT_STANDARDIZED_LEVEL["glm"], math.inf)
        if std is True:
            return (_UNCENTRED_LIMITS["glm"][0], math.inf)
        # Legacy `standardize = None` (key absent): raw mean-square penalty.
        return (_GLM_LEGACY_LEVEL, math.inf)
    if kind == "tobit" and no_int:
        # With no intercept no column stands for the level, so a level
        # costs the information no conditioning.
        return None
    if kind == "expectile":
        if not no_int:
            return None
        if model.get("standardize", True) is not False and model.get("ridge") != 0.0:
            return (
                _NO_INTERCEPT_STANDARDIZED_LEVEL["expectile"],
                _UNCENTRED_LIMITS["expectile"][1],
            )
        return _UNCENTRED_LIMITS["expectile"]
    return _UNCENTRED_LIMITS[kind]


def _past_limit(spec: dict[str, Any], g: str | None, r: dict[str, Any], add: Any) -> None:
    """A ``tobit`` target seen strictly past a fixed limit: the model reads each
    such row as censored at the limit, so the value it carries is lost. A
    bracket's upper end below the lower limit, or its lower end above the
    upper limit, puts the whole bracket past it, read the same way."""
    model = spec["model"]
    col, role = r["column"], r["role"]
    sides = {
        "target": (("left", r["min"]), ("right", r["max"])),
        "upper_bound": (("left", r["min"]),),
        "lower_bound": (("right", r["max"]),),
    }[role]
    for side, seen in sides:
        lim = model.get(side)
        if lim is None or seen is None or not (seen < lim if side == "left" else seen > lim):
            continue
        word = "below" if side == "left" else "above"
        what = (
            f"target {col!r} is"
            if role == "target"
            else f"the {role} column {col!r} puts brackets wholly"
        )
        add(
            "warning",
            "past_limit",
            g,
            col,
            seen,
            lim,
            f"{what} {word} the {side} limit {_fmt(lim)} on rows of {_who(g)} "
            f"(as far as {_fmt(seen)}), and each such row is read as censored at "
            f"{_fmt(lim)}, its own value lost: give the limit the target is "
            f"censored at in {side}, or use ewridge for a target that is not censored",
        )


#: ``tobit``'s row kinds in the order its counts give them.
_ROW_KINDS = ("exact", "at the lower limit", "at the upper limit", "between a bracket's ends")
# A bracket open on one side says the value is at or below its upper end
# (or above its lower end), where a limit may also be the end: the
# plain target's "at the limit" would misname it.
_BRACKET_KINDS = (
    "exact",
    "at or below its upper end or the lower limit",
    "at or above its lower end or the upper limit",
    "between its two ends",
)


def _tobit_rows(
    spec: dict[str, Any], g: str | None, kinds: list[list[int]] | None, add: Any
) -> None:
    """``tobit``'s rows by kind, per target: crossed brackets and the share of
    each kind."""
    if not kinds:
        return
    from rheon._spec import target_name

    targets = spec.get("targets") or []
    names = [target_name(t) for t in targets]
    said = [
        _BRACKET_KINDS if isinstance(t, dict) and "lower_bound" in t else _ROW_KINDS
        for t in targets
    ]
    for name, k, words in zip(names, kinds, said, strict=False):
        read = sum(k[:4])
        if k[4]:
            share = k[4] / (read + k[4])
            add(
                "warning",
                "crossed_bracket",
                g,
                name,
                share,
                0.0,
                f"target {name!r} has its lower_bound above its upper_bound on {k[4]} rows "
                f"({share:.1%}) of {_who(g)}, and each such row teaches nothing: check the "
                "two columns are not swapped",
            )
        if read == 0:
            continue
        shares = ", ".join(
            f"{n / read:.1%} {what}" for n, what in zip(k[:4], words, strict=True) if n
        )
        add(
            "info",
            "row_kinds",
            g,
            name,
            k[0] / read,
            None,
            f"target {name!r} was read from {read} rows of {_who(g)}: {shares}",
        )


def _fmt(v: float) -> str:
    if v == 0 or 1e-3 <= abs(v) < 1e5:
        return f"{v:.4g}"
    return f"{v:.3g}"


def _who(group: str | None) -> str:
    if group is None:
        return "the null group"
    if group == "":
        return "the stream"
    return f"group {group!r}"


@dataclass(frozen=True)
class _Dominant:
    #: The farthest value from the mean, and the extreme at the other end.
    value: float
    other: float
    #: ``R``.
    share: float
    #: The farthest value's distance from the mean of the others in their
    #: standard deviations; where the moments cannot resolve it, a bound it is
    #: over (``resolved`` false).
    distance: float
    resolved: bool
    #: Every other value is ``other``.
    lone: bool


def _dominant(n: int, mean: float, std: float, lo: float, hi: float) -> _Dominant | None:
    """Whether one value of a column holds most of its spread, from the count,
    mean, standard deviation and range a bank keeps of it, or ``None``.

    With ``x`` the end of the range farther from the mean, ``d = |x - mean|``
    and ``m2 = std^2 (n - 1)`` the squared deviations,

        R   = d^2 n / ((n - 1) m2)   the share of m2 that goes with x
        t^2 = (n - 2) R / (1 - R)    x's externally studentized residual
        p   = min(1, n P(|T_{n-2}| > t))

    reported where ``R > 1/2`` and ``p < GRAM_LEVEL``. This is Grubbs' test
    in full: the greatest term is already kept beside the sum. ``p`` is read
    at the lowest ``R`` the rounding allows, below, so no figure that is
    rounding decides it.

    **Rounding.** The moments are Welford's in doubles. An error of one unit
    in the mean, at a level ``X = max(|lo|, |hi|)`` above a range ``D = hi -
    lo``, moves ``R`` by about ``u X / D``, and the sums gather ``n`` units,
    so ``R`` is known to ``r = eps (n + 8) (1 + X / D)``. ``R`` must pass one
    half by more than ``r``: a column of two values, the rarer on two rows,
    has ``R = (n - 2) / (2 (n - 1))``, just under one half, and is never
    reported. The distance is given where ``1 - R`` is at least ten times
    ``r`` (within a few percent), and as a bound it is over where not.

    **Every other value the same** (an indicator seen once, or a constant with
    one glitch): then ``R = 1`` and ``mean - other = (x - other) / n``. Both
    are asked, each to its rounding. Welford's mean of ``n - 1`` values ``c``
    and one ``v``, in any order, is within ``u (|c| (n + 1) / 2 + 6 |v - c|)``
    of the true one, ``u = eps / 2``; past that, some other value differs.
    It is said only where ``D >= sqrt(eps) X``, the range keeping half a
    double's digits at its level, and where no value reaches ``2^53``, past
    which a double no longer holds every integer and a placeholder for a
    missing value often lies (the largest 64-bit integer, the largest
    float32): a value there hides any spread of the others, which the
    finding's other message is true of either way. Such a column has no spread
    of others to test against, so no ``p``."""
    # Below three values there are no degrees of freedom, and no majority.
    if n < 3 or not std > 0.0 or not hi > lo:
        return None
    far, near = (hi, lo) if hi - mean >= mean - lo else (lo, hi)
    span = abs(far - near)
    ratio = abs(far - mean) / std
    share = min(1.0, ratio * ratio * n / (n - 1) ** 2)
    eps = sys.float_info.epsilon
    rounding = eps * (n + 8) * (1.0 + max(abs(lo), abs(hi)) / span)
    if not share - DOMINANT_SHARE > rounding:
        return None
    others = abs(mean - near) - span / n
    mean_rounding = 0.5 * eps * (abs(near) * (n + 1) / 2 + 6.0 * span)
    # Every other value the same is said only where the range keeps half a
    # double's digits at its level, or a spread of the others could hide.
    level = max(abs(lo), abs(hi))
    lone = (
        level < 2.0**53
        and math.sqrt(eps) * level <= span
        and 1.0 - share <= rounding
        and abs(others) <= mean_rounding
    )
    # t sqrt(n / (n - 1)) is the distance from the others' mean in their sd.
    scale = (n - 2) * n / (n - 1)
    resolved = 1.0 - share >= 10.0 * rounding
    if resolved:
        distance = math.sqrt(scale * share / (1.0 - share))
    else:
        distance = math.sqrt(scale / (11.0 * rounding))
    if not lone:
        from rheon import _rheon as _native

        rest = max(1.0 - share, rounding)
        t = math.sqrt((n - 2) * (1.0 - rest) / rest)
        if not n * 2.0 * float(_native.special_student_t_sf(t, n - 2.0)) < GRAM_LEVEL:
            return None
    return _Dominant(far, near, share, distance, resolved, lone)


def _rounded_down(v: float) -> str:
    """``v`` to one significant digit, never above it."""
    unit = 10.0 ** math.floor(math.log10(v))
    return f"{math.floor(v / unit) * unit:g}"


def _finite(v: Any) -> bool:
    """Whether a half-life as a spec holds it (a number, ``"inf"``, a
    duration's text, or a grid of them) forgets in every slot."""
    values = v if isinstance(v, list) else [v]
    return all(x is not None and x not in ("inf", math.inf) for x in values)


def _kept_advice(spec: dict[str, Any]) -> str:
    """What to do with a value that is real."""
    kind = spec["model"]["type"]
    transform = "transform the column before the bank (a log or a clip) and fit again"
    if kind == "audit":
        return transform
    stays = "(this finding reads every row ever fed, so it stays)"
    if spec["model"].get("window_size") is not None:
        return f"the spec's window_size already drops its row once it is that old {stays}"
    lam = spec.get("lam")
    half = lam < 1.0 if lam is not None else _finite(spec.get("half_life"))
    if kind == "kalman":
        # The scaler and the noise estimate forget by half_life, the
        # coefficients by coef_half_life, and a wild value can sit in either.
        # A drift given as `q` is per coefficient, so nothing is said of it.
        if spec["model"].get("q") is not None:
            return transform
        forgets = half and _finite(spec["model"].get("coef_half_life"))
        names, verb = "half_life and coef_half_life", "fade"
    elif kind in _FORGETS:
        forgets, names, verb = half, "half_life", "fades"
    else:
        return transform
    if forgets:
        return f"the spec's {names} already {verb} it {stays}, or {transform}"
    if kind == "kalman":
        names = "half_life and a finite coef_half_life"
    return f"give the spec a finite {names}, so that it fades as rows arrive, or {transform}"


def _learned_clause(spec: dict[str, Any], row: dict[str, Any]) -> str:
    """Whether the model learned the value's row, as far as the counts tell:
    the bank keeps no row number."""
    if spec["model"]["type"] == "audit":
        return "an audit fits nothing, but a model that reads this column learns from such a row"
    fed, learned = row["rows_fed"], row["rows_learned"]
    formula = any(isinstance(t, dict) and "formula" in t for t in spec.get("targets") or [])
    delayed = formula or spec.get("embargo") is not None or spec.get("label_clock") is not None
    late = " (or will, once its label is known)" if delayed else ""
    if learned == 0:
        return "the model has learned from no row yet"
    if learned == fed:
        said = f"the model has learned from it{late}"
    else:
        why = "skipped, of weight 0 or with no target"
        if delayed:
            why += ", or still waiting for its label"
        said = (
            f"{fed - learned} of the {fed} rows fed taught nothing ({why}), and unless its "
            f"row is one of those, the model has learned from it{late}"
        )
    if row["resets"]:
        said += (
            f"; the state has restarted {row['resets']} times, and each restart forgot "
            "the rows before it"
        )
    return said


def _find_clause(spec: dict[str, Any], g: str | None, column: str, role: str, value: float) -> str:
    """How to find the value's row with Polars, in the columns the bank was
    fed: a renamed target by its own column, a formula target by the
    formula's."""
    from rheon._spec import target_columns, target_name

    source = column
    if role == "target":
        for t in spec.get("targets") or []:
            if target_name(t) != column:
                continue
            if isinstance(t, dict) and "formula" in t:
                cols = ", ".join(repr(c) for c in target_columns(typing.cast(Any, t)))
                return f"look in {cols}, from which the spec's formula builds it"
            source = target_columns(typing.cast(Any, t))[0]
    found = f"pl.col({source!r}) == {value!r}"
    by = spec.get("group")
    if by is not None:
        key = (
            f"pl.col({by!r}).is_null()" if g is None else f"pl.col({by!r}).cast(pl.String) == {g!r}"
        )
        found = f"({found}) & ({key})"
    return f"filter the input on {found}"


def _ordinary_ranges(describe: pl.DataFrame) -> dict[tuple[str, str], tuple[float, float]]:
    """Per ``(role, column)``, the range the column takes over the groups that
    show what is ordinary for it: those of :meth:`~rheon.polars.ModelBank.describe`
    where it varies and no one value holds it.

    Left out are a group where it is constant, one with fewer than three values
    (two that differ are one value but one), and one ``dominant_value`` has
    something to say of: a single value once in an otherwise constant group, or
    a wild value that would stretch the range over every other group's."""
    varying = describe.filter(pl.col("count") >= 3, pl.col("max") > pl.col("min"))
    # `_dominant` can only name a group whose farthest value holds over half
    # the spread: ask that of them all at once, and it of those alone, since a
    # bank may hold thousands of groups.
    n = pl.col("count").cast(pl.Float64)
    far = pl.max_horizontal(pl.col("max") - pl.col("mean"), pl.col("mean") - pl.col("min"))
    over = (far / pl.col("std")) ** 2 * n / (n - 1) ** 2 > DOMINANT_SHARE
    asked = varying.filter(over)
    free = [
        _dominant(*r) is None
        for r in asked.select("count", "mean", "std", "min", "max").iter_rows()
    ]
    spans = (
        pl.concat([varying.filter(~over), asked.filter(pl.Series(free, dtype=pl.Boolean))])
        .group_by("role", "column")
        .agg(pl.col("min").min(), pl.col("max").max())
    )
    return {(role, column): (lo, hi) for role, column, lo, hi in spans.iter_rows()}


def _dominant_finding(
    spec: dict[str, Any],
    column: dict[str, Any],
    row: dict[str, Any],
    ordinary: Callable[[str, str, float], bool],
    add: Any,
) -> None:
    """``dominant_value`` for one feature or target of one group, from its
    :meth:`~rheon.polars.ModelBank.describe` row and the group's
    :meth:`~rheon.polars.ModelBank.summary` row. ``ordinary(role, column,
    value)``: whether the spec's groups show the value is one the column takes,
    which holds back the "one value but one" line, never the other."""
    n, mean, std = column["count"], column["mean"], column["std"]
    found = _dominant(n, mean, std, column["min"], column["max"])
    if found is None:
        return
    g, name, role = column["group"], column["column"], column["role"]
    # Small groups of discrete data are one value but one by chance.
    if found.lone and ordinary(role, name, found.value):
        return
    learned = _learned_clause(spec, row)
    find = _find_clause(spec, g, name, role, found.value)
    bad = "correct or null it where the column is built, and fit a new bank"
    if found.lone:
        add(
            "info",
            "dominant_value",
            g,
            name,
            found.share,
            DOMINANT_SHARE,
            f"{role} {name!r} took one value ({found.other!r}) on every one of its {n} "
            f"usable values in {_who(g)} but one, as near as its running moments tell. "
            f"That one is {found.value!r}; {learned}. "
            "An indicator seen once reads the same, and needs nothing. If "
            f"{found.value!r} is a bad value, {find} to find the row, {bad}",
        )
        return
    warns = found.share >= DOMINANT_WARNING
    share = "over 99.99%" if found.share > 0.9999 else f"{found.share:.1%}"
    far = (
        f"about {_fmt(found.distance)}"
        if found.resolved
        else f"over {_rounded_down(found.distance)}"
    )
    add(
        "warning" if warns else "info",
        "dominant_value",
        g,
        name,
        found.share,
        DOMINANT_WARNING if warns else DOMINANT_SHARE,
        f"{role} {name!r} took the value {found.value!r} once in {_who(g)}, {far} of "
        "the other values' standard deviations from their mean. That one value holds "
        f"{share} of the column's squared deviation from its mean, so a fit that squares "
        f"these values is mostly a fit of its row; {learned}. To find the row, {find}. "
        f"If it is a bad value, {bad}; if it is real, {_kept_advice(spec)}. Only the one "
        "farthest value is read here: several far values on one side, a level shift or "
        "a sentinel on many rows go unreported, and an rp.spec.audit spec looks for "
        "those",
    )


def check(
    bank: ModelBank, spec: str | int | None, group: str | Iterable[str | None] | None
) -> pl.DataFrame:
    """Build the findings ``DataFrame`` returned by :meth:`~rheon.polars.ModelBank.check`."""
    from rheon.polars._bank import _group_keys

    names = bank._native.spec_names()
    picked = range(len(names)) if spec is None else [bank._spec_index(spec, "ModelBank.check")]
    keys = _group_keys(group, "ModelBank.check")
    np: Any
    try:
        import numpy

        np = numpy
    except ModuleNotFoundError:
        np = None
    failures = {(s, g): n for s, g, n in bank.solve_failures().iter_rows()}
    # The solves each count is drawn from, where the model keeps them.
    solves = {
        (names[i], key): n
        for i, per_spec in enumerate(bank._native.solve_attempts())
        for key, n in per_spec
    }
    held = {
        (names[i], key): n
        for i, per_spec in enumerate(bank._native.held_counts())
        for key, n in per_spec
    }
    found: list[_Finding] = []
    for i in picked:
        found.extend(_spec_findings(bank, i, keys, failures, solves, np, held))
    order = {"error": 0, "warning": 1, "info": 2}
    rank = {n: j for j, n in enumerate(names)}
    found.sort(
        key=lambda f: (
            order[f.severity],
            rank[f.spec],
            f.rank,
            f.code,
            f.column or "",
        )
    )
    return pl.DataFrame(
        [
            (f.severity, f.code, f.spec, f.group, f.column, f.value, f.threshold, f.message)
            for f in found
        ],
        schema=SCHEMA,
        orient="row",
    )


def _spec_findings(
    bank: ModelBank,
    i: int,
    keys: list[str | None] | None,
    failures: dict[tuple[str, str | None], int],
    solves: dict[tuple[str, str | None], int | None],
    np: Any,
    held: dict[tuple[str, str | None], int] | None = None,
) -> list[_Finding]:
    spec = bank._specs[i]
    name = spec["name"]
    kind = spec["model"]["type"]
    out: list[_Finding] = []

    def add(
        severity: str,
        code: str,
        group: str | None,
        column: str | None,
        value: float | None,
        threshold: float | None,
        message: str,
    ) -> None:
        out.append(
            _Finding(
                severity,
                code,
                name,
                group,
                column,
                value,
                threshold,
                f"{message}. See {DATA_QUALITY}#{code}",
                place.get(group, -1),
            )
        )

    summary = bank._native.summary([i], keys)
    describe = bank._native.describe(i, keys)
    groups = summary["group"].to_list()
    wanted = set(groups)
    place = {g: j for j, g in enumerate(groups)}
    flagged: set[tuple[str | None, str]] = set()
    rows_by_group = {row["group"]: row for row in summary.iter_rows(named=True)}
    ranges: dict[tuple[str, str], tuple[float, float]] | None = None

    def ordinary(role: str, column: str, value: float) -> bool:
        nonlocal ranges
        if spec.get("group") is None:
            return False
        if ranges is None:
            # Every group of the spec, whatever `group` asked for: the answer
            # for one group does not depend on the filter.
            every = describe if keys is None else bank._native.describe(i, None)
            ranges = _ordinary_ranges(every)
        span = ranges.get((role, column))
        return span is not None and span[0] <= value <= span[1]

    if kind == "audit":
        _audit_findings(bank, i, spec, keys, add)
        # The summary's clock counts, as a model's spec reads them (review
        # 6, F-6: an audit-only bank said nothing of a step back).
        for row in summary.iter_rows(named=True):
            _clock_findings(spec, row, add)
        # ``heavy_tails`` already says a column holds a far value.
        heavy = {(f.group, f.column) for f in out if f.code == "heavy_tails"}
        for r in describe.iter_rows(named=True):
            told = (r["group"], r["column"]) in heavy
            if r["role"] == "feature" and r["std"] is not None and not told:
                _dominant_finding(spec, r, rows_by_group[r["group"]], ordinary, add)
        return out

    # (1), (3), (6), (7): per input column, from describe.
    cols_by_group: dict[str | None, list[dict[str, Any]]] = {}
    for row in describe.iter_rows(named=True):
        cols_by_group.setdefault(row["group"], []).append(row)
    uncentred = _uncentred(spec)
    resolved = _resolved(bank, i)
    # Without a prior ``rls`` is least squares in whatever units it is given.
    rls_prior = kind == "rls" and float(resolved["model"]["delta"]) > 0.0
    if kind == "rls" and not rls_prior:
        uncentred = None
    brackets = {
        t["name"] for t in spec.get("targets") or [] if isinstance(t, dict) and "lower_bound" in t
    }
    if kind == "tobit":
        for key, k in bank._native.row_kinds()[i]:
            if key in wanted:
                _tobit_rows(spec, key, k, add)
    prior_limit = _rls_level_limits(summary, resolved) if rls_prior else {}
    for g, rows in cols_by_group.items():
        feats = []
        for r in rows:
            fed = r["count"] + r["unusable_count"]
            role, col = r["role"], r["column"]
            if fed == 0:
                continue
            share = r["unusable_count"] / fed
            if role in ("feature", "weight") and share >= MISSING_SHARE:
                sev = "error" if share == 1.0 else "warning"
                add(
                    sev,
                    "missing",
                    g,
                    col,
                    share,
                    MISSING_SHARE,
                    f"{role} {col!r} is null, NaN, infinite or past 1e100 on "
                    f"{share:.1%} of the rows fed to {_who(g)}, and each such row "
                    "is skipped: fill it upstream, or drop the column from the spec",
                )
            elif role == "target" and share >= MISSING_TARGET_SHARE and col not in brackets:
                add(
                    "info",
                    "missing",
                    g,
                    col,
                    share,
                    MISSING_TARGET_SHARE,
                    f"target {col!r} is missing on {share:.1%} of the rows fed to "
                    f"{_who(g)}; those rows are predicted but not learned from, "
                    "which is right for sparse labels and a sign of a join gone "
                    "wrong otherwise",
                )
            if role in ("target", "lower_bound", "upper_bound") and kind == "tobit":
                _past_limit(spec, g, r, add)
            std, mean = r["std"], r["mean"]
            # A bracket's ends are null on every row open on their side, and
            # its own slot holds a value only where they meet.
            if std is None or mean is None or role in ("weight", "lower_bound", "upper_bound"):
                continue
            if role == "target" and col in brackets:
                continue
            if std == 0.0:
                if role == "target":
                    add(
                        "error",
                        "constant",
                        g,
                        col,
                        0.0,
                        0.0,
                        f"target {col!r} took one value ({_fmt(mean)}) on every "
                        f"row of {_who(g)}: there is nothing to learn; check the "
                        "column the target is built from",
                    )
                else:
                    flagged.add((g, col))
                    add(
                        "warning",
                        "constant",
                        g,
                        col,
                        0.0,
                        0.0,
                        f"feature {col!r} took one value ({_fmt(mean)}) on every "
                        f"row of {_who(g)}, "
                        + (
                            "so it is collinear with the intercept and the fit "
                            "is not identified, so it withholds"
                            if kind == "tobit"
                            else "so it is collinear with the intercept and its "
                            "coefficient is held at 0, not read from the data"
                            if kind == "rls" and not rls_prior
                            else "so it is collinear with the intercept and its "
                            "coefficient is set by the prior, not the data"
                            if kind in _REGRESSIONS
                            else "so it has no spread to correlate or cluster on"
                        )
                        + ": drop it, or check the feed it comes from",
                    )
                continue
            # ``seqtest`` reads only a value's sign, so none can dominate it,
            # and a comparison's target is no column of the input.
            if kind != "seqtest":
                _dominant_finding(spec, r, rows_by_group[g], ordinary, add)
            if role != "feature":
                continue
            feats.append(r)
            ratio = abs(mean) / std
            limit = uncentred[0] if uncentred else LEVEL_INFO
            if rls_prior:
                limit = prior_limit.get(g, math.inf)
            if ratio > limit and ratio * math.sqrt(r["count"]) >= SIGMAS:
                if rls_prior:
                    add(
                        "warning",
                        "level_over_spread",
                        g,
                        col,
                        ratio,
                        limit,
                        f"feature {col!r} sits {_fmt(ratio)} standard deviations "
                        f"from zero in {_who(g)}, and rls does not centre it, so "
                        "the part of its prior delta that has not decayed holds "
                        f"its slope in raw units; past {_fmt(limit)} here, 0.9 "
                        "sqrt(weight / prior left), that costs it accuracy: "
                        "subtract its mean or difference it upstream, lower "
                        "delta, or set a half_life so the prior fades",
                    )
                elif uncentred:
                    no_int = spec.get("fit_intercept", True) is False
                    std = spec["model"].get("standardize")
                    can_standardize = (
                        kind in ("kalman", "sgd", "pa", "ftrl") and std is False and not no_int
                    ) or (kind == "glm" and std is None and not no_int)
                    if kind in ("kalman", "sgd", "pa", "ftrl") and std is not False:
                        reason = (
                            f"and {kind} without an intercept scales by raw RMS rather than "
                            "centring it"
                        )
                    elif kind == "glm":
                        if std is not False and no_int:
                            reason = (
                                "and glm without an intercept penalizes by raw mean square "
                                "rather than centring it"
                            )
                        elif std is None:
                            reason = (
                                "and glm with standardize=None penalizes by raw mean square "
                                "rather than spread about the mean"
                            )
                        else:
                            reason = "and glm keeps an uncentred Gram matrix"
                    elif (
                        kind == "expectile"
                        and std is not False
                        and spec["model"].get("ridge") != 0.0
                    ):
                        reason = (
                            "and expectile without an intercept penalizes by raw mean square "
                            "rather than centring it"
                        )
                    else:
                        reason = f"and {kind} does not centre it"
                    add(
                        "warning",
                        "level_over_spread",
                        g,
                        col,
                        ratio,
                        limit,
                        f"feature {col!r} sits {_fmt(ratio)} standard deviations "
                        f"from zero in {_who(g)}, {reason}, "
                        "which costs it accuracy past "
                        f"{_fmt(limit)}: subtract its mean or difference it "
                        "upstream" + (", or set standardize=True" if can_standardize else ""),
                    )
                else:
                    no_int = spec.get("fit_intercept", True) is False
                    why = (
                        f"{kind} fits without an intercept and does not centre it, so "
                        "arithmetic on its raw values may lose precision"
                        if no_int
                        else "rls does not centre it, and keeps as few in telling its "
                        "slope from the intercept"
                        if kind == "rls"
                        else f"{kind} centres it and loses nothing, but arithmetic on its "
                        "raw values elsewhere may"
                    )
                    add(
                        "info",
                        "level_over_spread",
                        g,
                        col,
                        ratio,
                        limit,
                        f"feature {col!r} sits {_fmt(ratio)} standard deviations "
                        f"from zero in {_who(g)}, so a double keeps about "
                        f"{max(0, 16 - round(math.log10(ratio)))} digits of its "
                        f"variation; {why}: subtract an origin upstream",
                    )
        # (7) scales apart: only where the fit is not scale-free.
        if uncentred and len(feats) >= 2:
            big = max(feats, key=lambda r: r["std"])
            small = min(feats, key=lambda r: r["std"])
            ratio = big["std"] / small["std"]
            n = min(big["count"], small["count"])
            limit = uncentred[1]
            if ratio > limit and n > 1 and math.log(ratio) * math.sqrt(n - 1) >= SIGMAS:
                can_standardize = kind in ("kalman", "sgd", "pa", "ftrl", "glm")
                why = (
                    "and glm without standardize penalizes every slope in raw units"
                    if kind == "glm"
                    else "and expectile without an intercept solves an uncentred system "
                    "whose pivot floor is relative to the largest column"
                    if kind == "expectile"
                    else f"and {kind} takes one step for every column"
                )
                add(
                    "warning",
                    "scales_apart",
                    g,
                    small["column"],
                    ratio,
                    limit,
                    f"feature {big['column']!r} spreads {_fmt(ratio)} times as "
                    f"wide as {small['column']!r} in {_who(g)}, {why}, which costs it "
                    f"accuracy past {_fmt(limit)}: divide each feature by its spread "
                    "upstream" + (", or set standardize=True" if can_standardize else ""),
                )
        # (7) a shared ridge as large as a feature's variance.
        model = resolved["model"]
        # `ridge_scale` resolves to whether the ridge sits on the decaying sum
        # scale ("sum", where it fades), so `false` is "mean". Under
        # `ridge_relative` (default unset ridge on `ewridge`, `huber`,
        # `quantile`), each feature's penalty scales with its own variance.
        if (
            kind in _RIDGED
            and not model.get("standardize")
            and not model.get("ridge_scale")
            and not resolved.get("derived", {}).get("ridge_relative")
        ):
            ridges = model.get("ridge")
            ridge = min(ridges) if isinstance(ridges, list) else float(ridges)
            for r in feats:
                var = r["std"] ** 2
                if ridge > 0 and ridge / var >= RIDGE_OVER_VAR:
                    flagged.add((g, r["column"]))
                    add(
                        "warning",
                        "ridge_shrinks",
                        g,
                        r["column"],
                        ridge / var,
                        RIDGE_OVER_VAR,
                        f"the ridge {_fmt(ridge)} is {_fmt(ridge / var)} times the "
                        f"variance of feature {r['column']!r} in {_who(g)}, so it "
                        f"takes {ridge / (ridge + var):.0%} of that coefficient: "
                        "set standardize=True, or rescale the feature upstream",
                    )

    # (10), (11) from the Gram, and (11) from a marginal. Without numpy the
    # Gram's checks are said not to have run only where there was a group
    # to run them on: a bank that has seen no rows has nothing to say.
    if kind in _GRAMMED:
        if np is None and groups:
            add(
                "info",
                "not_checked",
                None,
                None,
                None,
                None,
                "numpy is not installed, so collinearity and leakage were not "
                "checked: pip install rheon[numpy]",
            )
        elif np is not None:
            _gram_findings(bank, i, spec, keys, flagged, np, add)
    if kind == "marginal":
        pairs = bank._native.marginal(i, keys)
        worst: dict[tuple[str | None, str, str], float] = {}
        for pg, feat, tgt, corr in pairs.select("group", "feature", "target", "corr").iter_rows():
            if corr is not None and abs(corr) >= LEAKAGE:
                worst[(pg, feat, tgt)] = max(worst.get((pg, feat, tgt), 0.0), abs(corr))
        for (pg, feat, tgt), top in worst.items():
            add(*_leak(pg, feat, tgt, top))

    # (1) the rows learned, (12) the clock, (13) groups, (14) the fit: per group.
    learned_by_group = {}
    need = float(max(resolved["stream"].get("min_weight") or [0.0]))
    worst_missing = _worst_missing(cols_by_group, ("feature", "weight", "target"))
    worst_skipping = _worst_missing(cols_by_group, ("feature", "weight"))
    for row in summary.iter_rows(named=True):
        g = row["group"]
        fed, learned = row["rows_fed"], row["rows_learned"]
        learned_by_group[g] = learned
        if fed > 0 and learned == 0:
            add(
                "error",
                "nothing_learned",
                g,
                worst_missing.get(g),
                0.0,
                0.0,
                f"{_who(g).capitalize()} was fed {fed} rows and learned from none"
                + (
                    f"; {worst_missing[g]!r} is the column null most often"
                    if worst_missing.get(g)
                    else ""
                )
                + ": check that a target and every feature are present on the "
                "same rows, and that the weights are not all zero",
            )
        elif fed > 0 and row["rows_processed"] / fed < PROCESSED_SHARE:
            share = row["rows_processed"] / fed
            skipper = worst_skipping.get(g)
            add(
                "warning",
                "few_learned",
                g,
                skipper,
                share,
                PROCESSED_SHARE,
                f"{_who(g).capitalize()} skipped {1 - share:.1%} of the {fed} rows it "
                "was fed for a missing feature or weight"
                + (f", {skipper!r} most often" if skipper else "")
                + ": fill the gaps upstream, or drop the column that causes most",
            )
        _clock_findings(spec, row, add)
        n_coef = row["n_coef"]
        if kind in _REGRESSIONS and n_coef and 0 < learned < n_coef:
            add(
                "warning",
                "few_rows",
                g,
                None,
                float(learned),
                float(n_coef),
                f"{_who(g).capitalize()} learned from {learned} rows for {n_coef} "
                "coefficients a target, too few to determine them: merge small "
                "groups, or use fewer features",
            )
        settled = row["settled_frac"]
        if settled is not None and learned > 0 and settled < SETTLED:
            add(
                "warning",
                "never_settled",
                g,
                None,
                settled,
                SETTLED,
                f"{_who(g).capitalize()} has seen less than one half-life of clock "
                f"(settled_frac {settled:.2f}), so its fit rests on a window that "
                "has not filled: feed more history, or shorten the half-life",
            )
        settled_w = row["weight_sum_settled"]
        if settled_w is not None and need > 0 and settled_w < need:
            add(
                "warning",
                "below_min_weight",
                g,
                None,
                settled_w,
                need,
                f"{_who(g).capitalize()} settles at a weight of {_fmt(settled_w)}, "
                f"below min_weight {_fmt(need)}, so its predictions will stay "
                "null: lengthen the half-life, or lower min_weight",
            )
        support = row["support_coef_min"]
        feature = row["support_coef_min_feature"]
        if support is not None and support < SUPPORT and (g, feature) not in flagged:
            add(
                "warning",
                "low_support",
                g,
                feature,
                support,
                SUPPORT,
                f"the coefficient of {feature!r} in {_who(g)} is {support:.0%} data "
                "and the rest ridge: a duplicated or constant column, or a ridge "
                "as large as the feature's variance",
            )
        n_fail = failures.get((name, g), 0)
        if kind == "lasso":
            n_solves = solves.get((name, g)) or 0
            if n_solves > 0 and n_fail > 0:
                fail_rate = n_fail / float(n_solves)
                tail = _binomial_tail(n_fail, n_solves, LASSO_FAIL_RATE)
                if fail_rate > LASSO_FAIL_RATE and tail < LASSO_FAIL_LEVEL:
                    add(
                        "info",
                        "solve_failures",
                        g,
                        None,
                        fail_rate,
                        LASSO_FAIL_RATE,
                        f"{_who(g).capitalize()}'s coordinate descent ran out of max_iter "
                        f"sweeps on {fail_rate:.1%} of solves ({n_fail} of {n_solves}), common "
                        "on correlated features: raise max_iter or loosen tol if the path's "
                        "coefficients matter",
                    )
        elif kind == "sgd" and n_fail:
            add(
                "warning",
                "solve_failures",
                g,
                None,
                float(n_fail),
                0.0,
                f"{_who(g).capitalize()}'s refit of its first rows took every IRLS "
                f"pass for {n_fail} targets: past about 20% of outliers on one side "
                "the refit converges slowly, and its last pass's fit stands",
            )
        elif kind != "lasso" and n_fail:
            what = (
                "needed jitter, kept the previous fit or ran its refit of the first rows to "
                "its pass cap"
                if kind in ("huber", "quantile")
                else "ran an exact refit, of its first rows or of its window, to its pass "
                "cap or found the rows determined no fit"
                if kind == "expectile"
                else "needed jitter or kept the previous fit"
            )
            add(
                "warning",
                "solve_failures",
                g,
                None,
                float(n_fail),
                0.0,
                f"{_who(g).capitalize()} {what} {n_fail} times: the features are "
                "constant, collinear or too few rows for their number",
            )
        if learned > 0:
            _conformal_delay_finding(spec, resolved, row, (held or {}).get((name, g), 0), add)

    # (13) group sizes far apart.
    sizes = [v for v in learned_by_group.values() if v > 0]
    if len(sizes) >= 2 and max(sizes) / min(sizes) >= GROUP_SIZES:
        smallest = min(
            (g for g in learned_by_group if learned_by_group[g] > 0),
            key=lambda g: learned_by_group[g],
        )
        add(
            "info",
            "group_sizes",
            smallest,
            None,
            max(sizes) / min(sizes),
            GROUP_SIZES,
            f"the largest group learned from {max(sizes) / min(sizes):.0f} times "
            f"as many rows as the smallest, {_who(smallest)}: a small group's fit "
            "is noisy beside the others'",
        )

    # (14) a prediction withheld on the last row.
    last = bank._last_row_fields(i, keys)
    reason_cols = [c for c in last.columns if c.startswith("withheld_reason")]
    for row in last.select("group", *reason_cols).iter_rows(named=True):
        reasons = sorted({str(row[c]) for c in reason_cols if row[c] is not None})
        if reasons and row["group"] in wanted:
            add(
                "warning",
                "withheld",
                row["group"],
                None,
                None,
                None,
                f"the last row of {_who(row['group'])} had its predictions "
                f"withheld ({', '.join(reasons)}): the stream is not ready for "
                "use yet" + _too_few_rows(kind, reasons),
            )

    return out


def _too_few_rows(kind: str, reasons: list[str]) -> str:
    """What opens ``quantile``'s own gate: rows, which a short half-life does
    not keep."""
    if kind != "quantile" or reasons != ["not_identified"]:
        return ""
    return (
        ", and will be at about two effective rows (Kish's size) for each "
        "coefficient: feed it more, and where the half-life holds fewer, "
        "lengthen it or use fewer features"
    )


def _conformal_gain(coverage: float, symmetric: bool) -> float:
    """Gaussian density gain ``g(alpha) = 2 * phi(Phi^{-1}(1 - alpha / 2))``
    for symmetric conformal intervals, or half that for asymmetric ones."""
    from statistics import NormalDist

    alpha = 1.0 - coverage
    p = 1.0 - 0.5 * alpha
    z = NormalDist().inv_cdf(p) if p < 1.0 else -NormalDist().inv_cdf(0.5 * alpha)
    g = 2.0 * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return g if symmetric else 0.5 * g


def _embargo_rows(spec: dict[str, Any], row: dict[str, Any]) -> float:
    """Estimated rows waiting in flight from a fixed ``embargo`` and the group's
    summary span, or 0 when the spec has no fixed embargo."""
    embargo = spec.get("embargo")
    if embargo is None:
        return 0.0
    weighted = int(row["rows_processed"] or 0) - int(row["rows_zero_weight"] or 0)
    if weighted <= 0:
        return 0.0
    if spec.get("clock") is None:
        return min(float(embargo), float(weighted))
    if row["resets"] or spec.get("session") is not None or weighted <= 1:
        return 0.0
    cmin, cmax = row["clock_min"], row["clock_max"]
    if cmin is None or cmax is None:
        return 0.0
    if isinstance(embargo, str):
        from datetime import timedelta

        from rheon._rheon import parse_duration

        emb_ns = float(parse_duration(embargo))
        span = cmax - cmin
        if not isinstance(span, timedelta):
            return 0.0
        span_ns = span.total_seconds() * 1e9
        if span_ns <= 0.0:
            return 0.0
        return min(emb_ns * (weighted - 1) / span_ns, float(weighted))
    span_num = float(cmax - cmin)
    if span_num <= 0.0:
        return 0.0
    return min(float(embargo) * (weighted - 1) / span_num, float(weighted))


def _conformal_delay_finding(
    spec: dict[str, Any],
    resolved: dict[str, Any],
    row: dict[str, Any],
    pending: int,
    add: Any,
) -> None:
    """Warn when a fixed ``conformal_rate`` meets a label delay large enough to
    drive the delayed feedback loop into overshoot or oscillation."""
    conformal = spec.get("conformal")
    if conformal is None:
        return
    rate_val = resolved["stream"].get("conformal_rate")
    if rate_val == "auto" or rate_val is None:
        return
    rate = float(rate_val)
    levels = [float(v) for v in conformal] if isinstance(conformal, list) else [float(conformal)]
    if not levels:
        return
    symmetric = bool(spec.get("conformal_symmetric", True))
    g_max = max(_conformal_gain(cov, symmetric) for cov in levels)
    n_held = max(float(pending), _embargo_rows(spec, row))
    if n_held <= 0.0:
        return
    loop_gain = rate * g_max * n_held
    if loop_gain >= CONFORMAL_DELAY_GAIN:
        suggested = rate / (1.0 + rate * g_max * n_held / _CONFORMAL_AUTO_BOUND)
        g = row["group"]
        col = spec.get("label_clock") or spec.get("clock")
        add(
            "warning",
            "conformal_delay",
            g,
            col,
            loop_gain,
            CONFORMAL_DELAY_GAIN,
            f"fixed conformal_rate {_fmt(rate)} with about {round(n_held)} rows waiting "
            f"in {_who(g)} gives a delayed loop gain of {_fmt(loop_gain)} (at or above "
            f"{_fmt(CONFORMAL_DELAY_GAIN)}), so the conformal interval overshoots and "
            f'widens: set conformal_rate="auto", or lower conformal_rate to about '
            f"{_fmt(suggested)}",
        )


def _rls_level_limits(summary: pl.DataFrame, resolved: dict[str, Any]) -> dict[str | None, float]:
    """Per group, an ``rls`` spec's level limit, ``RLS_LEVEL sqrt(W /
    delta_left)`` (review 6, G-8): ``W`` the weight its fit holds and
    ``delta_left`` its prior that has not decayed. Without decay
    ``settled_frac`` is null, the prior is all there and ``W`` is
    ``weight_sum``; with it, ``W`` is ``settled_frac`` of the weight it
    settles at and ``delta_left`` the rest of ``delta``. ``inf`` where no
    prior is left or no weight is held."""
    delta = float(resolved["model"]["delta"])
    out: dict[str | None, float] = {}
    for row in summary.iter_rows(named=True):
        settled = row["settled_frac"]
        if settled is None:
            held, left = row["weight_sum"], delta
        else:
            held, left = settled * (row["weight_sum_settled"] or 0.0), delta * (1.0 - settled)
        ok = held is not None and held > 0.0 and left > 0.0
        out[row["group"]] = RLS_LEVEL * math.sqrt(held / left) if ok else math.inf
    return out


def _leak(
    g: str | None, feat: str, tgt: str, corr: float
) -> tuple[str, str, str | None, str, float, float, str]:
    # A warning, not an error (review 6, G-7): a long random walk against
    # its own previous row passes the line, and so does a relation measured
    # with little noise, and neither stops a model learning.
    return (
        "warning",
        "leakage",
        g,
        feat,
        corr,
        LEAKAGE,
        f"feature {feat!r} correlates with target {tgt!r} at {corr:.6f} in "
        f"{_who(g)}: it contains the target, both are the same random walk, or "
        "the relation is nearly exact; build the feature from rows before the "
        "target's, or difference both",
    )


def _gram_findings(
    bank: ModelBank,
    i: int,
    spec: dict[str, Any],
    keys: list[str | None] | None,
    flagged: set[tuple[str | None, str]],
    np: Any,
    add: Any,
) -> None:
    from rheon import gram as pg

    kind = spec["model"]["type"]
    features = list(spec["features"])
    # The condition index of the design the model solves (review 6, G-2): a
    # model that centres its features solves their correlation matrix, so
    # its index is Belsley's of the centred design, and a level two columns
    # share is no collinearity; one with no intercept solves the raw
    # design, Belsley's uncentred index.
    centres = kind == "ew_cov" or spec.get("fit_intercept", True)
    worst_vif: dict[str | None, tuple[float, str, str]] = {}
    worst_leak: dict[tuple[str | None, str, str], float] = {}
    for g in bank.gram(i, keys):
        group = g["group"]
        live = [f for f in features if (group, f) not in flagged and _variance(g, f) > 0.0]
        n_kish = g["n_kish"]
        if n_kish is None:
            continue
        if len(live) >= 2:
            vif = np.asarray(pg.vif(g, features=live), dtype=float)
            if centres:
                d = np.linalg.eigvalsh(pg.correlation(pg.subset(g, live)))
                kappa = math.sqrt(d[-1] / d[0]) if d[0] > 0.0 else math.inf
            else:
                kappa = pg.condition(g, features=live)["kappa"]
            j = int(np.argmax(vif))
            stat = max(float(vif[j]), float(kappa))
            # Belsley's index and the largest VIF read one direction of the
            # design; that direction is told from noise by the F of the
            # larger of the two read as an inflation factor.
            if stat > COLLINEAR and vif_is_signal(stat, n_kish, len(live)):
                corr = pg.correlation(pg.subset(g, live))
                np.fill_diagonal(corr, 0.0)
                a, b = np.unravel_index(int(np.nanargmax(np.abs(corr))), corr.shape)
                pair = (live[a], live[b])
                if stat > worst_vif.get(group, (0.0, "", ""))[0]:
                    worst_vif[group] = (stat, pair[0], pair[1])
        cols = list(g["columns"])
        for t, target in enumerate(g["targets"]):
            vy = float(g["target_vars"][t])
            if not vy > 0.0:
                continue
            for f in live:
                j = cols.index(f)
                vx = float(g["comoments"][j][j])
                corr = float(g["cross_centered"][t][j]) / math.sqrt(vx * vy)
                if abs(corr) >= LEAKAGE and corr_is_signal(corr, n_kish):
                    key = (group, f, target)
                    worst_leak[key] = max(worst_leak.get(key, 0.0), min(abs(corr), 1.0))
    sev = "info" if kind == "ew_cov" else "warning"
    for group, (stat, a, b) in worst_vif.items():
        flagged.update([(group, a), (group, b)])
        add(
            sev,
            "collinear",
            group,
            a,
            stat,
            COLLINEAR,
            f"features {a!r} and {b!r} are nearly linear combinations of the others "
            f"in {_who(group)} (largest VIF or condition index {_fmt(stat)}), so "
            + (
                "the covariance matrix is near singular: drop one before inverting it"
                if kind == "ew_cov"
                else "their coefficients split one effect arbitrarily: drop one, or raise the ridge"
            ),
        )
    for (group, f, target), corr in worst_leak.items():
        add(*_leak(group, f, target, corr))


def _variance(g: Gram, col: str) -> float:
    cols = list(g["columns"])
    j = cols.index(col)
    return float(g["comoments"][j][j])


def _worst_missing(
    cols_by_group: dict[str | None, list[dict[str, Any]]], roles: tuple[str, ...]
) -> dict[str | None, str]:
    """Per group, the input column of these roles null on the most rows, when
    any is."""
    out = {}
    for g, rows in cols_by_group.items():
        mine = [r for r in rows if r["role"] in roles]
        best = max(mine, key=lambda r: r["unusable_count"], default=None)
        if best is not None and best["unusable_count"] > 0:
            out[g] = best["column"]
    return out


def _resolved(bank: ModelBank, i: int) -> dict[str, Any]:
    """A spec's parameters as the bank resolved them, its defaults included."""
    import json

    from rheon import _rheon as native
    from rheon._spec import _json

    out: dict[str, Any] = json.loads(native.resolved_defaults(_json(bank._specs[i])))
    return out


def _clock_findings(spec: dict[str, Any], row: dict[str, Any], add: Any) -> None:
    """``step_back`` and ``resets`` from one summary row, for any spec."""
    g = row["group"]
    back = row["clock_backwards"]
    if back:
        add(
            "warning",
            "step_back",
            g,
            spec.get("clock"),
            float(back),
            0.0,
            f"the clock stepped back {back} times in {_who(g)}, each a reset "
            "under restart_after_step_back or a stale row skipped under "
            'on_step_back="skip": sort the input by '
            "its clock within each group if that was not meant",
        )
    resets = row["resets"]
    if resets:
        forgets = (
            "each start begins its runs and its clock steps afresh, and an audit keeps its counts"
            if spec["model"]["type"] == "audit"
            else "each start forgets what came before"
        )
        add(
            "info",
            "resets",
            g,
            spec.get("clock"),
            float(resets),
            0.0,
            f"{_who(g).capitalize()} started over {resets} times, at a "
            f"session_gap or a step back: {forgets}",
        )


def _audit_findings(
    bank: ModelBank,
    i: int,
    spec: dict[str, Any],
    keys: list[str | None] | None,
    add: Any,
) -> None:
    """An ``audit`` spec's findings: what its columns and its clock hold, for
    any model that would read them (task 223 (b)). An audit knows no roles,
    so a column's missing share is information unless it is every row."""
    for r in bank._native.audit(i, keys, "columns", False).iter_rows(named=True):
        _audit_column(r, add)
    if spec["model"].get("pairs"):
        for r in bank._native.audit(i, keys, "pairs", False).iter_rows(named=True):
            corr = r["corr"]
            if corr is None or abs(corr) < DUPLICATE:
                continue
            same = r["equal"] / r["count"] if r["count"] else 0.0
            add(
                "warning",
                "duplicate",
                r["group"],
                r["column_b"],
                abs(corr),
                DUPLICATE,
                f"columns {r['column_a']!r} and {r['column_b']!r} correlate at "
                f"{corr:.6f} in {_who(r['group'])}"
                + (f" and are equal on {same:.1%} of the rows" if same else "")
                + ": one is the other, rescaled; a model reading both splits one "
                "effect between them, so drop one",
            )
    clock = spec.get("clock")
    for r in bank._native.audit(i, keys, "clock", False).iter_rows(named=True):
        g, steps = r["group"], r["steps"]
        if not steps:
            continue
        if r["duplicates"]:
            add(
                "info",
                "duplicate_stamps",
                g,
                clock,
                r["duplicates"] / steps,
                0.0,
                f"{r['duplicates']} rows of {_who(g)} share the clock of the row "
                "before: no decay passes between them, and a window holds them "
                "together; if a row was fed twice, deduplicate it upstream",
            )
        if r["gaps"]:
            add(
                "info",
                "gaps",
                g,
                clock,
                float(r["gaps"]),
                0.0,
                f"{r['gaps']} steps of {_who(g)} reach gap_cap: each is a break, "
                "across which a model forgets only gap_cap of clock and drops its "
                "lags",
            )
        cv = r["step_cv"]
        if cv is not None and cv >= IRREGULAR_CV:
            add(
                "info",
                "irregular_clock",
                g,
                clock,
                cv,
                IRREGULAR_CV,
                f"the clock's steps in {_who(g)} vary by {cv:.2f} of their mean: a "
                "half-life in clock units weighs rows by time, as it should, but a "
                "lag or a window counted in rows means a different time on each row",
            )


def _audit_column(r: dict[str, Any], add: Any) -> None:
    """One column's findings, from its row of ``ModelBank.audit``."""
    g, col, rows, n = r["group"], r["column"], r["rows_fed"], r["count"]
    if rows == 0:
        return
    who = _who(g)
    share = (rows - n) / rows
    if share >= MISSING_SHARE:
        add(
            "error" if share == 1.0 else "info",
            "missing",
            g,
            col,
            share,
            MISSING_SHARE,
            f"column {col!r} is null, NaN, infinite or past 1e100 on {share:.1%} of "
            f"the rows of {who}: a model reading it as a feature skips each such "
            "row, and as a target predicts it without learning",
        )
    odd = r["pos_inf_count"] + r["neg_inf_count"] + r["beyond_bound_count"]
    if odd:
        add(
            "warning",
            "sentinel",
            g,
            col,
            float(odd),
            0.0,
            f"column {col!r} holds +inf on {r['pos_inf_count']}, -inf on {r['neg_inf_count']} "
            f"and a value past 1e100 on {r['beyond_bound_count']} rows of {who}, which a "
            "model skips as it skips a null: a division by zero, or a sentinel "
            "such as 1e308, upstream; make them null, or fix the arithmetic",
        )
    if r["nan_count"]:
        add(
            "info",
            "sentinel",
            g,
            col,
            float(r["nan_count"]),
            0.0,
            f"column {col!r} is NaN, not null, on {r['nan_count']} rows of {who}: the "
            "models read it as missing, and Polars' fill_null, drop_nulls and "
            "null_count do not; fill_nan(None) makes them null",
        )
    if n < 2:
        return
    if r["std"] == 0.0:
        add(
            "warning",
            "constant",
            g,
            col,
            0.0,
            0.0,
            f"column {col!r} took one value ({_fmt(r['mean'])}) on every usable row "
            f"of {who}: as a feature it is collinear with the intercept, and as a "
            "target there is nothing to learn",
        )
        return
    distinct = r["n_unique"]
    few = distinct is not None and distinct <= FEW_VALUES
    adjacent = r["adjacent"]
    # The zero-change atom (review 6, C-1): the repeats against the changes
    # at the smallest step, where the column moves finely enough to tell.
    # A value the column holds often repeats by chance too, ``sum p_v^2`` of
    # the rows (a sentinel on a fifth of them, 4%), and is no atom of time.
    repeats, at_step = r["equal_prev"], r["min_change_count"]
    chance = adjacent * (r["equal_by_chance"] or 0.0)
    moves = adjacent - repeats
    frozen = False
    if moves > 0 and at_step < FROZEN_GRID * moves:
        z = (repeats - chance - at_step) / math.sqrt(repeats + at_step)
        frozen = z >= FROZEN_SIGMAS
    if frozen:
        add(
            "warning",
            "frozen",
            g,
            col,
            z,
            FROZEN_SIGMAS,
            f"column {col!r} repeats the row before on {repeats} rows of {who} "
            f"({repeats / adjacent:.1%}, {chance:.0f} of them by chance) and moves "
            f"by its smallest step ({_fmt(r['min_change'])}) on {at_step}, where a "
            "column that moves smoothly repeats about half as often as it takes "
            f"that step; it holds one value for {r['longest_run']} rows at most: a "
            "feed that stopped, or a forward fill; null the stale rows, or join on "
            "the time each value was observed",
        )
    top = r["top_count"] / n
    bound = max(r["second_count"] + r["count_error"], 1)
    if not (few or frozen) and top >= SENTINEL_SHARE and r["top_count"] >= SENTINEL_RATIO * bound:
        add(
            "warning",
            "sentinel",
            g,
            col,
            top,
            SENTINEL_SHARE,
            f"column {col!r} is {_fmt(r['top_value'])} on {top:.1%} of the usable "
            f"rows of {who}, at least {SENTINEL_RATIO:g} times as often as any "
            "other value: if it stands for missing, make it null; if it is real, a "
            "model may want an indicator for it",
        )
    if few and n > 0 and distinct / n <= FEW_VALUES_UNSEEN:
        add(
            "info",
            "few_values",
            g,
            col,
            float(distinct),
            float(FEW_VALUES),
            f"column {col!r} takes {distinct} distinct values over {n} rows of {who}: "
            "a category or a flag stored as numbers, which a linear model reads as "
            "a quantity; one-hot encode a category",
        )
    tau = r["unit_root_t"]
    ac = r["autocorr"]
    # The condition a row count stood for: the column persists (its slope is
    # told from 0, above it: a column alternating at a lag-1 correlation of
    # -1 divided by 0 here) and is not told from a unit root.
    persists = (
        ac is not None
        and math.isfinite(ac)
        and adjacent > 2
        and ac > 0.0
        and (
            ac >= 1.0
            or ac * math.sqrt(adjacent - 2) / math.sqrt(1.0 - ac * ac) > RANDOM_WALK_PERSISTS_T
        )
    )
    if tau is not None and persists:
        crit = mackinnon_tau_c_1pct(adjacent)
        if tau > crit:
            add(
                "warning",
                "random_walk",
                g,
                col,
                tau,
                crit,
                f"column {col!r} cannot be told from a random walk in {who} (lag-1 "
                f"autocorrelation {_fmt(r['autocorr'])}, Dickey-Fuller {_fmt(tau)} "
                f"vs 1% critical value {_fmt(crit)} at n={adjacent}): a "
                "regression of one level on another is spurious; difference it, or "
                "take its deviation from a moving mean",
            )
    kurt, rz = r["kurtosis"], r["robust_z"]
    far = rz is not None and rz >= HEAVY_ROBUST_Z
    if far or (kurt is not None and kurt >= HEAVY_KURTOSIS):
        # The statistic that fired, beside its own threshold: the robust z
        # where it passed, the kurtosis otherwise (review 6, G-11: the robust
        # z was reported whichever fired).
        add(
            "info",
            "heavy_tails",
            g,
            col,
            rz if far else kurt,
            HEAVY_ROBUST_Z if far else HEAVY_KURTOSIS,
            f"column {col!r} has heavy tails in {who}: excess kurtosis "
            f"{'undefined' if kurt is None else _fmt(kurt)}, and a value "
            f"{'undefined' if rz is None else _fmt(rz)} robust standard deviations "
            "from the median; a squared loss follows the largest rows, so huber or "
            "quantile resist them, or winsorize upstream",
        )
