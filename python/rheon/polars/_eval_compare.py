"""Prediction comparison tests for :mod:`rheon.polars.eval`.

Implements loss builders for :func:`~rheon.polars.eval.diebold_mariano`,
Giacomini-White conditional predictive ability (:func:`giacomini_white`), and
anytime-valid bounded mean sequential tests (:func:`mean_seqtest`). Public
functions are re-exported from :mod:`rheon.polars.eval`.
"""

from __future__ import annotations

import bisect
import math
import numbers
import operator
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

import polars as pl

from rheon import _rheon as _native
from rheon._errors import RefusedValueError, WrongTypeError
from rheon._renamed import renamed_keywords
from rheon._warnings import RheonWarning, _user_stacklevel

LossSpec = Literal["squared", "absolute", "pinball", "linex"] | Callable[[pl.Expr], pl.Expr]

#: Per-group, per-target byte cap for Giacomini-White HAC state (256 KiB):
#: the default's bound, which a written ``max_state_bytes`` replaces.
_GW_CAP_BYTES = 256 * 1024


def _check_gw_cap(who: str, max_state_bytes: object) -> int | None:
    """``max_state_bytes`` as given: ``None``, or a whole number above 0."""
    if max_state_bytes is None:
        return None
    if isinstance(max_state_bytes, bool) or not isinstance(max_state_bytes, int):
        msg = (
            f"{who}: max_state_bytes must be a whole number of bytes or None, but it is "
            f"{max_state_bytes!r}. Give the bytes one target's state per group may hold, or None."
        )
        raise TypeError(msg)
    if not 1 <= max_state_bytes <= 2**64 - 1:
        msg = (
            f"{who}: max_state_bytes must be above 0, but it is {max_state_bytes}. Give the "
            "bytes one target's state per group may hold, or None for 262,144."
        )
        raise ValueError(msg)
    return max_state_bytes


_VALID_LOSSES = ("squared", "absolute", "pinball", "linex")
_VALID_REFERENCES = ("fixed-b", "normal", "t")
_VALID_CW_REFERENCES = ("fixed-b", "normal")
_VALID_ALTERNATIVES = ("two-sided", "greater", "less")
_VALID_MEAN_METHODS = ("cm_eb", "betting")
_GROUP = {"by": "group"}

# Kiefer-Vogelsang (2005) fixed-b Bartlett limit law quantiles for scalar t:
#   T(b) = W(1) / sqrt(Q(b)),   W(1) ~ N(0, 1) independent of B(r) = W(r) - r W(1),
#   Q(b) = (2 / b) * (int_0^1 B(r)^2 dr - int_0^{1-b} B(r) B(r + b) dr),
# with bandwidth ratio b = (lags + 1) / n in (0, 1].
#
# Each entry t(b_i, z_j) is the exact quantile satisfying
#   P(|T(b_i)| >= t(b_i, z_j)) = erfc(z_j / sqrt(2)),
# computed via the Karhunen-Loeve eigendecomposition of Q(b) (K = 800 modes
# plus exact trace remainder delta = (1 - b + b^2 / 3) - sum(lambda_m)) and
# Imhof (1961) characteristic-function inversion of P(Z^2 - x^2 Q(b) >= 0)
# (verified to <= 2.4e-5 between K = 600 and K = 1000, matching Abadir &
# Paruolo (2002) / Kiefer & Vogelsang (2002b) b = 1 value 4.771 to 5 digits,
# Kiefer & Vogelsang (2005, Econometric Theory 21:1130-1164) Table 1 cubic
# response-surface curves across 90%/95%/97.5%/99%, and Brownian-bridge MC).
_FIXED_B_B_GRID: tuple[float, ...] = (
    0.0,
    0.005,
    0.01,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.125,
    0.15,
    0.175,
    0.2,
    0.25,
    0.35,
    0.5,
    0.65,
    0.8,
    1.0,
)
_FIXED_B_Z_GRID: tuple[float, ...] = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
    3.25,
    3.5,
    3.75,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0,
)
_FIXED_B_QUANTILES: tuple[tuple[float, ...], ...] = (
    (
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        1.75,
        2.0,
        2.25,
        2.5,
        2.75,
        3.0,
        3.25,
        3.5,
        3.75,
        4.0,
        4.5,
        5.0,
        5.5,
        6.0,
    ),
    (
        0.0,
        0.2508,
        0.5018,
        0.7529,
        1.0042,
        1.2558,
        1.5078,
        1.7603,
        2.0134,
        2.2671,
        2.5214,
        2.7766,
        3.0327,
        3.2896,
        3.5476,
        3.8068,
        4.0671,
        4.5915,
        5.1217,
        5.6583,
        6.2018,
    ),
    (
        0.0,
        0.2517,
        0.5036,
        0.7557,
        1.0084,
        1.2617,
        1.5157,
        1.7707,
        2.0269,
        2.2843,
        2.5431,
        2.8035,
        3.0657,
        3.3297,
        3.5959,
        3.8642,
        4.135,
        4.6844,
        5.2454,
        5.8193,
        6.4074,
    ),
    (
        0.0,
        0.2534,
        0.5072,
        0.7615,
        1.0169,
        1.2735,
        1.5317,
        1.7918,
        2.0542,
        2.3191,
        2.5869,
        2.858,
        3.1326,
        3.4111,
        3.6938,
        3.981,
        4.2732,
        4.8736,
        5.4976,
        6.148,
        6.8276,
    ),
    (
        0.0,
        0.2569,
        0.5144,
        0.7733,
        1.0341,
        1.2975,
        1.5641,
        1.8347,
        2.1099,
        2.3903,
        2.6767,
        2.9697,
        3.27,
        3.5782,
        3.8951,
        4.2214,
        4.5578,
        5.2633,
        6.0173,
        6.825,
        7.6914,
    ),
    (
        0.0,
        0.2604,
        0.5218,
        0.7853,
        1.0516,
        1.322,
        1.5974,
        1.8787,
        2.1671,
        2.4636,
        2.7691,
        3.0847,
        3.4115,
        3.7505,
        4.1027,
        4.4692,
        4.8509,
        5.6639,
        6.5494,
        7.5141,
        8.5639,
    ),
    (
        0.0,
        0.264,
        0.5294,
        0.7974,
        1.0696,
        1.3471,
        1.6314,
        1.9238,
        2.2258,
        2.5387,
        2.8638,
        3.2027,
        3.5567,
        3.927,
        4.3151,
        4.7222,
        5.1497,
        6.07,
        7.0846,
        8.2006,
        9.4234,
    ),
    (
        0.0,
        0.2677,
        0.5371,
        0.8099,
        1.0878,
        1.3726,
        1.6661,
        1.9699,
        2.2857,
        2.6154,
        2.9607,
        3.3232,
        3.7046,
        4.1067,
        4.5308,
        4.9786,
        5.4514,
        6.4768,
        7.6155,
        8.8737,
        10.2555,
    ),
    (
        0.0,
        0.2723,
        0.5468,
        0.8257,
        1.1111,
        1.4053,
        1.7104,
        2.0287,
        2.3623,
        2.7134,
        3.0841,
        3.4765,
        3.8926,
        4.3342,
        4.8031,
        5.3008,
        5.8288,
        6.9801,
        8.2643,
        9.6859,
        11.2469,
    ),
    (
        0.0,
        0.277,
        0.5568,
        0.8418,
        1.1349,
        1.4386,
        1.7557,
        2.0888,
        2.4405,
        2.8133,
        3.2097,
        3.6321,
        4.0826,
        4.5633,
        5.0759,
        5.622,
        6.2028,
        7.4725,
        8.8906,
        10.4597,
        12.1804,
    ),
    (
        0.0,
        0.2819,
        0.5669,
        0.8582,
        1.1591,
        1.4726,
        1.8019,
        2.15,
        2.52,
        2.9147,
        3.3368,
        3.789,
        4.2735,
        4.7923,
        5.3471,
        5.9394,
        6.5701,
        7.9501,
        9.4909,
        11.1935,
        13.0577,
    ),
    (
        0.0,
        0.2867,
        0.5772,
        0.875,
        1.1838,
        1.5072,
        1.8489,
        2.2122,
        2.6006,
        3.0172,
        3.4649,
        3.9464,
        4.4641,
        5.0197,
        5.6149,
        6.251,
        6.9286,
        8.411,
        10.0641,
        11.8883,
        13.8828,
    ),
    (
        0.0,
        0.2968,
        0.5983,
        0.9093,
        1.2343,
        1.5781,
        1.9448,
        2.3389,
        2.7641,
        3.224,
        3.7217,
        4.2599,
        4.8406,
        5.4654,
        6.1356,
        6.8517,
        7.6143,
        9.2797,
        11.132,
        13.1706,
        15.3948,
    ),
    (
        0.0,
        0.3177,
        0.6423,
        0.9807,
        1.3393,
        1.7245,
        2.142,
        2.5969,
        3.0935,
        3.6356,
        4.2258,
        4.8661,
        5.558,
        6.3022,
        7.0992,
        7.9491,
        8.8521,
        10.8174,
        12.9951,
        15.3858,
        17.9901,
    ),
    (
        0.0,
        0.351,
        0.712,
        1.0929,
        1.5027,
        1.9495,
        2.44,
        2.9797,
        3.5725,
        4.2212,
        4.9276,
        5.6927,
        6.5172,
        7.4016,
        8.3463,
        9.3517,
        10.4181,
        12.735,
        15.2994,
        18.1132,
        21.1778,
    ),
    (
        0.0,
        0.3859,
        0.7845,
        1.2079,
        1.6667,
        2.1701,
        2.7252,
        3.3373,
        4.0101,
        4.7458,
        5.5461,
        6.4118,
        7.3439,
        8.3429,
        9.4095,
        10.5442,
        11.7475,
        14.3617,
        17.255,
        20.4296,
        23.8872,
    ),
    (
        0.0,
        0.422,
        0.8587,
        1.3236,
        1.8286,
        2.383,
        2.9941,
        3.667,
        4.4055,
        5.2123,
        6.0894,
        7.0382,
        8.06,
        9.1556,
        10.3256,
        11.5708,
        12.8915,
        15.7612,
        18.9377,
        22.4231,
        26.2192,
    ),
    (
        0.0,
        0.4703,
        0.9571,
        1.4758,
        2.0392,
        2.6576,
        3.3385,
        4.0871,
        4.9074,
        5.802,
        6.7733,
        7.8228,
        8.9519,
        10.1617,
        11.4532,
        12.827,
        14.2839,
        17.4491,
        20.9521,
        24.7958,
        28.9822,
    ),
)


def fixed_b_two_sided_pvalue(abs_t: float, b: float) -> float:
    """Two-sided p-value ``P(|T(b)| >= abs_t)`` under Kiefer and Vogelsang's
    (2005) fixed-b Bartlett asymptotic law at bandwidth ratio ``b = (lags + 1) / n``."""
    if math.isnan(abs_t) or math.isnan(b):
        return math.nan
    if abs_t <= 0.0:
        return 1.0
    if not math.isfinite(abs_t):
        return 0.0
    inv_sqrt2 = math.sqrt(0.5)
    if b <= 0.0:
        return math.erfc(abs_t * inv_sqrt2)
    if b >= 1.0:
        row: Sequence[float] = _FIXED_B_QUANTILES[-1]
    else:
        hi = bisect.bisect_left(_FIXED_B_B_GRID, b)
        if _FIXED_B_B_GRID[hi] == b:
            row = _FIXED_B_QUANTILES[hi]
        else:
            lo = hi - 1
            w = (b - _FIXED_B_B_GRID[lo]) / (_FIXED_B_B_GRID[hi] - _FIXED_B_B_GRID[lo])
            r0, r1 = _FIXED_B_QUANTILES[lo], _FIXED_B_QUANTILES[hi]
            row = [a + w * (c - a) for a, c in zip(r0, r1, strict=True)]
    if abs_t >= row[-1]:
        # Laplace tail: log(1 / p) ~ c * |t|, so z_eq^2 grows linearly in |t|.
        t0, t1 = row[-2], row[-1]
        z0, z1 = _FIXED_B_Z_GRID[-2], _FIXED_B_Z_GRID[-1]
        slope = (z1 * z1 - z0 * z0) / (t1 - t0)
        z_eq = math.sqrt(z1 * z1 + slope * (abs_t - t1))
        return math.erfc(z_eq * inv_sqrt2)
    j = bisect.bisect_left(row, abs_t)
    if j <= 0:
        return 1.0
    t0, t1 = row[j - 1], row[j]
    z0, z1 = _FIXED_B_Z_GRID[j - 1], _FIXED_B_Z_GRID[j]
    z_eq = z0 + ((abs_t - t0) / (t1 - t0)) * (z1 - z0)
    return math.erfc(z_eq * inv_sqrt2)


def _check_bool(who: str, param: str, val: object) -> bool:
    if not isinstance(val, bool):
        msg = f"{who}: {param} must be a bool, but it is {val!r}. Pass True or False."
        raise WrongTypeError(msg)
    return val


def _check_positive_finite(who: str, param: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        msg = (
            f"{who}: {param} must be a finite number above 0, but it is {val!r}. "
            f"Pass a positive finite number for {param}."
        )
        raise WrongTypeError(msg)
    f = float(val)
    if not (math.isfinite(f) and f > 0.0):
        msg = (
            f"{who}: {param} must be finite and above 0, but it is {val!r}. "
            f"Pass a positive finite number for {param}."
        )
        raise ValueError(msg)
    return f


def _check_alpha(who: str, alpha: object) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        msg = (
            f"{who}: alpha must be a number in (0, 1), but it is {alpha!r}. "
            "Pass a number between 0 and 1, such as 0.05."
        )
        raise WrongTypeError(msg)
    f = float(alpha)
    if not (math.isfinite(f) and 0.0 < f < 1.0):
        msg = (
            f"{who}: alpha must be strictly between 0 and 1, but it is {alpha!r}. "
            "Pass a number between 0 and 1, such as 0.05."
        )
        raise ValueError(msg)
    return f


def _check_nonneg_int(who: str, param: str, val: object) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        msg = (
            f"{who}: {param} must be a whole number of at least 0, but it is {val!r}. "
            f"Pass a non-negative integer for {param}."
        )
        raise WrongTypeError(msg)
    n = operator.index(val)
    if n < 0:
        msg = (
            f"{who}: {param} must be at least 0, but it is {n}. "
            f"Pass a non-negative integer for {param}."
        )
        raise ValueError(msg)
    return n


def build_loss_diffs(
    who: str,
    pairs: dict[str, tuple[pl.Expr, pl.Expr]],
    loss: LossSpec,
    quantile: float | None,
    linex_a: float | None,
) -> dict[str, pl.Expr]:
    """Validate ``loss`` / ``quantile`` / ``linex_a`` and build ``L(rb) - L(ra)``
    per target.

    When ``loss == "squared"``, returns the exact expression ``rb * rb - ra * ra``
    so default :func:`diebold_mariano` is bit-identical to prior releases.
    """
    if isinstance(loss, str):
        if loss not in _VALID_LOSSES:
            msg = (
                f"{who}: loss must be one of {_VALID_LOSSES} or a callable, but it is {loss!r}. "
                "Choose one of those names, or pass a callable mapping a residual expression to "
                "a loss expression."
            )
            raise ValueError(msg)
    elif not callable(loss):
        msg = (
            f"{who}: loss must be one of {_VALID_LOSSES} or a callable, but it is of type "
            f"{type(loss).__name__}. Choose one of those names, or pass a callable."
        )
        raise WrongTypeError(msg)

    if quantile is not None and loss != "pinball":
        msg = (
            f"{who}: quantile applies only when loss='pinball', but loss is {loss!r}. "
            "Leave out quantile, or set loss='pinball'."
        )
        raise ValueError(msg)
    if linex_a is not None and loss != "linex":
        msg = (
            f"{who}: linex_a applies only when loss='linex', but loss is {loss!r}. "
            "Leave out linex_a, or set loss='linex'."
        )
        raise ValueError(msg)

    q_val: float | None = None
    if loss == "pinball":
        if quantile is None:
            msg = (
                f"{who}: loss='pinball' requires quantile in (0, 1), but quantile is None. "
                "Pass quantile, such as quantile=0.5 or quantile=0.9."
            )
            raise ValueError(msg)
        if isinstance(quantile, bool) or not isinstance(quantile, numbers.Real):
            msg = (
                f"{who}: quantile must be a number in (0, 1), but it is {quantile!r}. "
                "Pass a number between 0 and 1, such as 0.5."
            )
            raise WrongTypeError(msg)
        q_val = float(quantile)
        if not (math.isfinite(q_val) and 0.0 < q_val < 1.0):
            msg = (
                f"{who}: quantile must be strictly between 0 and 1, but it is {quantile!r}. "
                "Pass a number between 0 and 1, such as 0.5."
            )
            raise ValueError(msg)

    a_val: float | None = None
    if loss == "linex":
        if linex_a is None:
            msg = (
                f"{who}: loss='linex' requires a non-zero finite linex_a, but linex_a is None. "
                "Pass linex_a, such as linex_a=0.5."
            )
            raise ValueError(msg)
        if isinstance(linex_a, bool) or not isinstance(linex_a, numbers.Real):
            msg = (
                f"{who}: linex_a must be a non-zero finite number, but it is {linex_a!r}. "
                "Pass a non-zero finite number, such as 0.5."
            )
            raise WrongTypeError(msg)
        a_val = float(linex_a)
        if not (math.isfinite(a_val) and a_val != 0.0):
            msg = (
                f"{who}: linex_a must be finite and non-zero, but it is {linex_a!r}. "
                "Pass a non-zero finite number, such as 0.5."
            )
            raise ValueError(msg)

    if loss == "squared":
        return {t: rb * rb - ra * ra for t, (ra, rb) in pairs.items()}

    def _apply(e: pl.Expr) -> pl.Expr:
        if loss == "absolute":
            return e.abs()
        if loss == "pinball":
            assert q_val is not None
            return pl.when(e >= 0.0).then(q_val * e).otherwise((q_val - 1.0) * e)
        if loss == "linex":
            assert a_val is not None
            ae = a_val * e
            val = ae.exp() - ae - 1.0
            return pl.when(val.is_finite()).then(val)
        assert callable(loss)
        out = loss(e)
        if not isinstance(out, pl.Expr):
            msg = (
                f"{who}: callable loss must return a Polars Expr, but it returned "
                f"{type(out).__name__}. Return a Polars expression from the loss callable."
            )
            raise WrongTypeError(msg)
        return pl.when(out.is_finite()).then(out)

    out_diffs: dict[str, pl.Expr] = {}
    for t, (ra, rb) in pairs.items():
        d = _apply(rb) - _apply(ra)
        out_diffs[t] = pl.when(d.is_finite()).then(d)
    return out_diffs


def check_dm_options(
    who: str,
    *,
    lags: int,
    harvey_correction: object,
    reference: object,
    alternative: object,
    half_life: float | None,
) -> tuple[bool, Literal["fixed-b", "normal", "t"], Literal["two-sided", "greater", "less"]]:
    """Validate and resolve Diebold-Mariano inference options."""
    hln_b = _check_bool(who, "harvey_correction", harvey_correction)
    if reference is not None:
        if not isinstance(reference, str):
            msg = (
                f"{who}: reference must be one of {_VALID_REFERENCES} or None, but it is "
                f"{reference!r}. Pass 'fixed-b', 'normal', 't', or None."
            )
            raise WrongTypeError(msg)
        if reference not in _VALID_REFERENCES:
            msg = (
                f"{who}: reference must be one of {_VALID_REFERENCES} or None, but it is "
                f"{reference!r}. Pass 'fixed-b', 'normal', 't', or None."
            )
            raise ValueError(msg)
    if not isinstance(alternative, str) or alternative not in _VALID_ALTERNATIVES:
        msg = (
            f"{who}: alternative must be one of {_VALID_ALTERNATIVES}, but it is {alternative!r}. "
            "Use 'two-sided', 'greater', or 'less'."
        )
        raise ValueError(msg)
    if half_life is not None:
        if reference is not None and reference != "normal":
            msg = (
                f"{who}: reference={reference!r} cannot be combined with half_life, because the "
                "per-row form emits only the statistic without a p-value. Leave reference unset "
                "or set reference='normal' beside half_life."
            )
            raise ValueError(msg)
        if alternative != "two-sided":
            msg = (
                f"{who}: alternative={alternative!r} cannot be combined with half_life, because "
                "the per-row form emits only the statistic without a p-value. Leave "
                "alternative='two-sided' beside half_life."
            )
            raise ValueError(msg)
        return (hln_b, "normal", "two-sided")

    if reference is None:
        ref_lit: Literal["fixed-b", "normal", "t"] = "fixed-b" if lags > 0 else "normal"
    elif reference == "fixed-b":
        ref_lit = "fixed-b"
    elif reference == "normal":
        ref_lit = "normal"
    else:
        ref_lit = "t"

    if hln_b and ref_lit == "fixed-b":
        why = (
            "the default reference at positive lags is 'fixed-b'"
            if reference is None
            else "reference='fixed-b'"
        )
        msg = (
            f"{who}: harvey_correction=True cannot be combined with {why}, because fixed-b "
            "already accounts for Bartlett finite-sample bias and stacking both double-corrects. "
            "Set reference='t' or reference='normal' with harvey_correction=True, or leave "
            "harvey_correction=False."
        )
        raise ValueError(msg)

    alt_lit: Literal["two-sided", "greater", "less"] = (
        "two-sided"
        if alternative == "two-sided"
        else ("greater" if alternative == "greater" else "less")
    )
    return (hln_b, ref_lit, alt_lit)


def check_cw_options(
    who: str,
    *,
    lags: int,
    reference: object,
    half_life: float | None,
) -> Literal["fixed-b", "normal"]:
    """Validate and resolve Clark-West's ``reference`` option."""
    if reference is not None:
        if not isinstance(reference, str):
            msg = (
                f"{who}: reference must be one of {_VALID_CW_REFERENCES} or None, but it is "
                f"{reference!r}. Pass 'fixed-b', 'normal', or None."
            )
            raise WrongTypeError(msg)
        if reference not in _VALID_CW_REFERENCES:
            msg = (
                f"{who}: reference must be one of {_VALID_CW_REFERENCES} or None, but it is "
                f"{reference!r}. Pass 'fixed-b', 'normal', or None."
            )
            raise ValueError(msg)
    if half_life is not None:
        if reference is not None and reference != "normal":
            msg = (
                f"{who}: reference={reference!r} cannot be combined with half_life, because the "
                "per-row form emits only the statistic without a p-value. Leave reference unset "
                "or set reference='normal' beside half_life."
            )
            raise ValueError(msg)
        return "normal"
    if reference is None:
        return "fixed-b" if lags > 0 else "normal"
    return "fixed-b" if reference == "fixed-b" else "normal"


def apply_hln_and_pvalue(
    out: pl.DataFrame,
    *,
    lags: int,
    harvey_correction: bool,
    reference: Literal["fixed-b", "normal", "t"],
    alternative: Literal["two-sided", "greater", "less"],
) -> pl.DataFrame:
    """Apply optional Harvey-Leybourne-Newbold finite-sample scaling and
    compute ``p_value`` using the requested reference distribution and tail."""
    if not harvey_correction and reference == "normal" and alternative == "two-sided":
        # Exact 2.0.0 path (0 ulp change).
        p = [
            None if z is None or math.isnan(z) else math.erfc(abs(z) / math.sqrt(2.0))
            for z in out["dm"].to_list()
        ]
        return out.with_columns(pl.Series("p_value", p, dtype=pl.Float64))

    ns = out["n"].to_list()
    dms = out["dm"].to_list()
    h = float(lags + 1)
    adj_dms: list[float | None] = []
    pvals: list[float | None] = []
    inv_sqrt2 = math.sqrt(0.5)

    for n_val, z_val in zip(ns, dms, strict=True):
        if z_val is None or math.isnan(z_val) or n_val is None or n_val <= 0:
            adj_dms.append(None)
            pvals.append(None)
            continue
        z = float(z_val)
        n = float(n_val)
        if harvey_correction:
            rad = (n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n
            if not (math.isfinite(rad) and rad > 0.0):
                adj_dms.append(None)
                pvals.append(None)
                continue
            z = z * math.sqrt(rad)
        adj_dms.append(z)
        if reference == "fixed-b":
            b = h / n
            p2 = fixed_b_two_sided_pvalue(abs(z), b)
            if alternative == "greater":
                pval = 0.5 * p2 if z >= 0.0 else 1.0 - 0.5 * p2
            elif alternative == "less":
                pval = 0.5 * p2 if z <= 0.0 else 1.0 - 0.5 * p2
            else:
                pval = p2
        elif reference == "t":
            if n <= 1.0:
                pvals.append(None)
                continue
            df_t = n - 1.0
            if alternative == "greater":
                pval = _native.special_student_t_sf(z, df_t)
            elif alternative == "less":
                pval = _native.special_student_t_sf(-z, df_t)
            else:
                pval = min(1.0, 2.0 * _native.special_student_t_sf(abs(z), df_t))
        else:
            if alternative == "greater":
                pval = 0.5 * math.erfc(z * inv_sqrt2)
            elif alternative == "less":
                pval = 0.5 * math.erfc(-z * inv_sqrt2)
            else:
                pval = math.erfc(abs(z) * inv_sqrt2)
        pvals.append(None if math.isnan(pval) else pval)

    return out.with_columns(
        pl.Series("dm", adj_dms, dtype=pl.Float64),
        pl.Series("p_value", pvals, dtype=pl.Float64),
    )


def apply_cw_pvalue(
    out: pl.DataFrame,
    *,
    lags: int,
    reference: Literal["fixed-b", "normal"],
) -> pl.DataFrame:
    """Compute one-sided ``p_value`` for Clark-West under ``reference``."""
    if reference == "normal":
        # Exact prior path (0 ulp change at lags == 0 or reference="normal").
        inv_sqrt2 = math.sqrt(0.5)
        p = [
            None if z is None or math.isnan(z) else 0.5 * math.erfc(z * inv_sqrt2)
            for z in out["cw"].to_list()
        ]
        return out.with_columns(pl.Series("p_value", p, dtype=pl.Float64))

    h = float(lags + 1)
    pvals: list[float | None] = []
    for n_val, z_val in zip(out["n"].to_list(), out["cw"].to_list(), strict=True):
        if z_val is None or math.isnan(z_val) or n_val is None or n_val <= 0:
            pvals.append(None)
            continue
        z = float(z_val)
        p2 = fixed_b_two_sided_pvalue(abs(z), h / float(n_val))
        pval = 0.5 * p2 if z >= 0.0 else 1.0 - 0.5 * p2
        pvals.append(None if math.isnan(pval) else pval)
    return out.with_columns(pl.Series("p_value", pvals, dtype=pl.Float64))


def hln_ew_factor_expr(w2: pl.Expr, w4: pl.Expr, lags: int) -> pl.Expr:
    """Polars expression for the HLN multiplier using Kish n of the squared
    weights, ``W₂² / W₄``, and horizon ``h = lags + 1``, null when the
    radicand is non-positive.

    The caller passes ``w2 = Σ ω²`` and ``w4 = Σ ω⁴`` of the rows' weights
    ``ω``, so ``n`` is the Kish size of the *squared* weights, ``(Σ ω²)² /
    Σ ω⁴``, not the Kish size ``(Σ ω)² / Σ ω²`` of the weights. The two agree
    where every weight is 1."""
    n = (w2 * w2) / w4
    h = float(lags + 1)
    rad = (n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n
    return pl.when(rad > 0.0).then(rad.sqrt())


# ---------------------------------------------------------------------------
# Giacomini-White (2006) conditional predictive ability test
# ---------------------------------------------------------------------------


def _gw_state_bytes(q: int, lags: int, instrument_lags: int, horizon: int = 1) -> int:
    ring = instrument_lags + horizon - 1 if instrument_lags > 0 else 0
    ends = q if lags > 0 else 0
    return 8 * ((lags + 1) * q * q + q * lags + q + ends + ring + 3)


def _bartlett_share(horizon: int, lags: int) -> float:
    """The share of an ``horizon``-row overlapping sum's long-run variance that
    Bartlett weights to ``lags`` keep: its autocorrelations are ``1 - l / horizon``."""
    rho = [1.0 - lag / horizon for lag in range(1, horizon)]
    kept = sum((1.0 - lag / (lags + 1.0)) * r for lag, r in enumerate(rho[:lags], start=1))
    return (1.0 + 2.0 * kept) / (1.0 + 2.0 * sum(rho))


def _gw_pvalue(stat: float, q: int, n: int, lags: int, horizon: int) -> float:
    """``P(W >= stat)`` under equal conditional accuracy: ``χ²(q)`` at ``lags=0``;
    above it Sun's (2014) scaled ``F`` for the fixed-b Bartlett limit of the
    centred Wald form at ``b = (lags + 1) / n``, the statistic first multiplied
    by :func:`_bartlett_share`."""
    if lags == 0:
        return _native.special_chi2_sf(stat, float(q))
    b = (lags + 1) / n
    a = b * (1.0 + (q - 1) * 2.0 / 3.0)
    scale = 0.5 * (math.exp(a) + 1.0 + a)
    df2 = max(math.ceil(1.5 / b), q) - q + 1
    f = stat * _bartlett_share(horizon, lags) / (q * scale)
    return _native.special_betainc(0.5 * df2, 0.5 * q, df2 / (df2 + q * f))


def _key(vals: Iterable[Any]) -> tuple[Any, ...]:
    """Normalize a group key tuple so every NaN maps to ``math.nan``."""
    return tuple(math.nan if isinstance(v, float) and v != v else v for v in vals)


class _KeyRegistry:
    """Assign dense ``UInt32`` group IDs to Polars key columns across streaming
    chunks without per-row Python loops.

    Keeps exact Polars dtypes (including ``Datetime("ns")``, ``Categorical``,
    ``Enum``, ``null``, and ``NaN`` coalescing via ``unique`` and
    ``join(..., nulls_equal=True, maintain_order="left")``).
    """

    def __init__(self, keys: list[str], gid_col: str) -> None:
        self.keys = keys
        self.gid_col = gid_col
        self.table: pl.DataFrame | None = None

    def map_chunk(self, chunk: pl.DataFrame) -> pl.Series:
        key_frame = chunk.select(self.keys)
        if self.table is None:
            self.table = key_frame.unique(maintain_order=True).with_columns(
                pl.int_range(0, pl.len(), dtype=pl.UInt32).alias(self.gid_col)
            )
            return key_frame.join(
                self.table,
                on=self.keys,
                how="left",
                nulls_equal=True,
                maintain_order="left",
            )[self.gid_col]

        joined = key_frame.join(
            self.table,
            on=self.keys,
            how="left",
            nulls_equal=True,
            maintain_order="left",
        )
        gids = joined[self.gid_col]
        if gids.null_count() == 0:
            return gids
        new_keys = (
            joined.filter(pl.col(self.gid_col).is_null())
            .select(self.keys)
            .unique(maintain_order=True)
        )
        base = self.table.height
        add = new_keys.with_columns(
            pl.int_range(base, base + pl.len(), dtype=pl.UInt32).alias(self.gid_col)
        )
        self.table = pl.concat([self.table, add], how="vertical")
        return key_frame.join(
            self.table,
            on=self.keys,
            how="left",
            nulls_equal=True,
            maintain_order="left",
        )[self.gid_col]


def _validate_instruments(
    who: str, probe: pl.DataFrame, instruments: Sequence[str] | None
) -> list[str]:
    if instruments is None:
        return []
    if isinstance(instruments, str):
        msg = (
            f"{who}: instruments must be a sequence of column names, not the string "
            f"{instruments!r}. Give the names in a list, such as [{instruments!r}]."
        )
        raise WrongTypeError(msg)
    cols = list(instruments)
    seen: set[str] = set()
    for c in cols:
        if not isinstance(c, str):
            msg = (
                f"{who}: instrument column names must be strings, but got {c!r}. "
                "Give each instrument column name as a string."
            )
            raise WrongTypeError(msg)
        if c in seen:
            msg = f"{who}: instruments lists {c!r} twice. List each instrument column once."
            raise ValueError(msg)
        if c not in probe.columns:
            from rheon.polars._errors import ColumnNotFoundError

            msg = (
                f"{who}: instrument column {c!r} is not in the frame. "
                "Check the column name or add the column before calling."
            )
            raise ColumnNotFoundError(msg)
        if not probe.schema[c].is_numeric():
            msg = (
                f"{who}: instrument column {c!r} must be numeric, but it has dtype "
                f"{probe.schema[c]}. Cast the column to float or drop it from instruments."
            )
            raise WrongTypeError(msg)
        seen.add(c)
    return cols


def _gw_chunk_rows(
    chunk: pl.DataFrame,
    values: dict[str, pl.Expr],
    inst_cols: list[str],
    min_samples: int,
    name: str,
    runners: dict[str, _native.GwRunner],
    registry: _KeyRegistry | None,
) -> pl.DataFrame:
    if chunk.is_empty():
        out_series = [pl.Series(f"gw_{t}", [], dtype=pl.Float64) for t in values]
        struct_col = pl.DataFrame(out_series).select(pl.struct(pl.all()).alias(name)).to_series()
        return chunk.with_columns(struct_col)

    from rheon.polars import eval as _eval

    taken = {*chunk.columns, name}
    d_cols = {t: _eval._free(taken, f"gw_d_{i}") for i, t in enumerate(values)}
    work = chunk.select(
        *(pl.col(c).cast(pl.Float64) for c in inst_cols),
        *(expr.alias(d_cols[t]) for t, expr in values.items()),
    )
    gids = registry.map_chunk(chunk) if registry is not None else None
    exog_series = [work[c] for c in inst_cols]
    out_series = [
        runners[t].step_per_row(work[d_cols[t]], exog_series, min_samples, f"gw_{t}", gids)
        for t in values
    ]
    struct_col = pl.DataFrame(out_series).select(pl.struct(pl.all()).alias(name)).to_series()
    return chunk.with_columns(struct_col)


@overload
def giacomini_white(
    df: pl.DataFrame,
    *,
    a: str,
    b: str,
    targets: Sequence[str] | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    lags: int | None = None,
    instrument_lags: int = 1,
    horizon: int = 1,
    instruments: Sequence[str] | None = None,
    group: str | Iterable[str] | None = None,
    half_life: float | None = None,
    min_samples: int = 30,
    name: str = "giacomini_white",
    max_state_bytes: int | None = None,
) -> pl.DataFrame: ...


@overload
def giacomini_white(
    df: pl.LazyFrame,
    *,
    a: str,
    b: str,
    targets: Sequence[str] | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    lags: int | None = None,
    instrument_lags: int = 1,
    horizon: int = 1,
    instruments: Sequence[str] | None = None,
    group: str | Iterable[str] | None = None,
    half_life: None = None,
    min_samples: int = 30,
    name: str = "giacomini_white",
    max_state_bytes: int | None = None,
) -> pl.DataFrame: ...


@overload
def giacomini_white(
    df: pl.LazyFrame,
    *,
    a: str,
    b: str,
    targets: Sequence[str] | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    lags: int | None = None,
    instrument_lags: int = 1,
    horizon: int = 1,
    instruments: Sequence[str] | None = None,
    group: str | Iterable[str] | None = None,
    half_life: float,
    min_samples: int = 30,
    name: str = "giacomini_white",
    max_state_bytes: int | None = None,
) -> pl.LazyFrame: ...


@renamed_keywords("rp.eval.giacomini_white", _GROUP)
def giacomini_white(
    df: pl.DataFrame | pl.LazyFrame,
    *,
    a: str,
    b: str,
    targets: Sequence[str] | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    lags: int | None = None,
    instrument_lags: int = 1,
    horizon: int = 1,
    instruments: Sequence[str] | None = None,
    group: str | Iterable[str] | None = None,
    half_life: float | None = None,
    min_samples: int = 30,
    name: str = "giacomini_white",
    max_state_bytes: int | None = None,
) -> pl.DataFrame | pl.LazyFrame:
    """Test conditional equal predictive ability between two specs.

    Use it to ask whether one spec's loss differential is predictable from
    information known at prediction time. Unlike
    :func:`~rheon.polars.eval.diebold_mariano`, which tests whether the
    unconditional mean loss differential is zero, this test projects the loss
    differential onto an instrument vector (a constant, lagged differentials,
    and optional instrument columns) and computes a HAC Wald statistic. For
    unconditional tests use :func:`~rheon.polars.eval.diebold_mariano` or
    :func:`~rheon.polars.eval.clark_west`; for sequential row-by-row testing
    use :func:`~rheon.polars.eval.seqtest` or :func:`mean_seqtest`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` holding both specs' output columns.
    ``a``, ``b``
        Names of the two specs' output columns.
    ``targets``, ``a_suffix``, ``b_suffix``
        As in :func:`~rheon.polars.eval.diebold_mariano`.
    ``loss``, ``quantile``, ``linex_a``
        Loss function applied to each residual: ``"squared"`` (default),
        ``"absolute"``, ``"pinball"`` (requires ``quantile`` in ``(0, 1)``),
        ``"linex"`` (requires non-zero ``linex_a``), or a callable mapping a
        residual Polars expression to a loss expression.
    ``lags``
        Newey-West Bartlett lag truncation order ``L >= 0`` for the long-run
        variance, or ``None`` (default) for ``0`` when ``horizon=1`` and
        ``2 * horizon`` when ``horizon > 1``. Raising ``lags`` reduces
        truncation bias from overlapping residuals, increases variance
        estimation noise, and requires at least
        ``max(q + 1, 4) * (lags + 1)`` effective rows before reporting a
        statistic (shorter groups return null). An explicit ``lags`` below
        ``horizon - 1`` emits :class:`~rheon.RheonWarning`, because
        overlapping shocks understate the variance and inflate false
        rejections.
    ``instrument_lags``
        Number of lagged loss differentials included in the instrument vector
        beside the constant (default 1; 0 gives the unconditional test):
        ``d_{t-horizon}, ..., d_{t-horizon-instrument_lags+1}``.
    ``horizon``
        Rows the target looks ahead (default 1 for a single-step target).
        Instruments must be known at prediction time, so the newest lagged
        differential used is ``d_{t-horizon}``.
    ``instruments``
        Optional sequence of numeric column names in ``df`` appended to the
        instrument vector. Each column must be known when the row is
        predicted.
    ``group``
        Optional group column or list of columns to test each group
        separately.
    ``half_life``
        ``None`` (default) returns one summary row per ``(group, target)``.
        A finite positive number of rows adds an output column ``name`` with
        the exponentially weighted per-row statistic ``gw_<target>`` (see
        Notes).
    ``min_samples``
        Minimum effective sample size required before reporting a statistic
        (default 30): complete observations without ``half_life``, or the
        variance sum's effective sample size ``(Σ w²)² / Σ w⁴`` with
        ``half_life``. The statistic also requires at least ``q`` observations
        and Bartlett effective degrees of freedom (that size over
        ``lags + 1``) of at least ``max(q + 1, 4)``.
    ``name``
        Output column name when ``half_life`` is set (default
        ``"giacomini_white"``).
    ``max_state_bytes``
        The bytes one target's state may hold per group, or ``None`` (default)
        for 262,144 (256 KiB). Each target keeps its own state per group —
        instrument sums, ``lags + 1`` cross-moment matrices of ``q`` by ``q``,
        ring buffers of ``instrument_lags + horizon - 1`` differentials
        and ``lags`` instrument vectors, and one vector for the first
        ``lags`` rows — so the cap applies per target (not
        summed across targets). Calls past the cap are refused before reading
        a row, naming the required byte count.

    .. rubric:: Returns

    Without ``half_life``, a ``DataFrame`` with columns
    ``[*group, "target", "n", "df", "gw", "p_value"]``. ``gw`` and ``p_value``
    are null on too few rows (see ``min_samples``), and where the loss
    differential never varies, at any ``lags``: its variance about its mean is
    0 to rounding, which is no evidence for or against. With ``half_life``,
    ``df`` (or a streaming ``LazyFrame``) with an added output column ``name``
    holding ``gw_<target>`` per target.

    .. rubric:: Raises

    ``ValueError``
        Invalid ``loss``, ``horizon``, ``lags``, ``instrument_lags``,
        ``min_samples``, or ``max_state_bytes``; duplicate instrument names; a
        group column colliding with summary output columns (``target``, ``n``,
        ``df``, ``gw``, ``p_value``); per-target state exceeding
        ``max_state_bytes``; or a ``half_life`` whose variance size
        ``(Σ w²)² / Σ w⁴`` can never reach the threshold required by
        ``min_samples``, ``q``, and ``lags``.
    ``TypeError``, :class:`~rheon.WrongTypeError`
        ``df`` is neither a ``DataFrame`` nor a ``LazyFrame``, an argument has
        the wrong type, or an instrument column is non-numeric.
    :class:`~rheon.OutputColumnNotFoundError`, :class:`~rheon.ColumnNotFoundError`
        ``a``, ``b``, a ``group`` column, or an instrument column is missing
        from ``df``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        a = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        b = rp.spec.rls("rls", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.ModelBank([a, b]).fit_predict(df)
        res = rp.eval.giacomini_white(out, a="ridge", b="rls", instrument_lags=1, lags=2)

    .. rubric:: See also

    - :func:`~rheon.polars.eval.diebold_mariano`, unconditional loss-differential test.
    - :func:`~rheon.polars.eval.clark_west`, nested-spec comparison test.
    - :func:`mean_seqtest`, anytime-valid sequential test of bounded means.

    .. rubric:: Notes

    Implements Giacomini and White's (2006) Wald test. For
    ``d_t = L(resid_b) - L(resid_a)`` and instrument vector ``h_t`` of length
    ``q = 1 + instrument_lags + len(instruments)``, let ``Z_t = h_t d_t``. The
    unweighted statistic is ``gw = n Z̄' Ω⁻¹ Z̄``.

    At ``lags=0``, ``Ω`` is the mean of ``Z_t Z_t'`` and ``p_value`` is the
    upper tail of ``χ²(q)``. At ``lags > 0``, ``Ω`` is the Bartlett sum of the
    autocovariances of ``Z_t`` about its mean ``Z̄``. Taken about zero, it holds
    ``(lags + 1) Z̄ Z̄'`` of the mean itself, and ``gw`` stops near
    ``n / (lags + 1)`` whatever the gap between the specs: at ``horizon=20``
    and 250 rows that is 5.6, below the 5% value of ``χ²(2)``, 5.99.

    At ``lags > 0``, ``p_value`` allows for two errors of ``Ω`` on short
    samples. Its noise makes ``gw`` spread wider than ``χ²(q)``: with
    ``b = (lags + 1) / n``, ``gw / (q κ)`` is read against ``F(q, K)``, Sun's
    (2014) approximation to the limit at a fixed ``b``, where
    ``a = b (1 + 2 (q - 1) / 3)``, ``κ = (exp(a) + 1 + a) / 2`` and
    ``K = max(ceil(1.5 / b), q) - q + 1``. And the Bartlett weights drop part of
    the variance that overlapping targets add: ``gw`` is first multiplied by
    the share they keep of the variance of a sum over ``horizon`` rows, whose
    autocorrelations are ``ρ_l = 1 - l / horizon``,
    ``(1 + 2 Σ_{l<=lags} k_l ρ_l) / (1 + 2 Σ ρ_l)`` with
    ``k_l = 1 - l / (lags + 1)``. Of all moving averages over ``horizon`` rows that
    sum has the largest long-run variance, so for a differential that overlaps
    less, as squared losses do, the test leans conservative. Over 2,000 streams
    a case (100 to 1,000 rows, ``horizon`` 5 to 20, the default ``lags``), a
    true null at 5% was rejected on 2% to 4% of streams under squared losses,
    and on 6% to 11% where the differential is itself such a sum. The
    correction for overlap is this library's own and is in no paper; Sun's
    approximation is for the limit without it.

    More instruments make the test more conservative under squared losses. At
    the default ``lags``, over 2,000 streams each of 250 rows at
    ``horizon=12`` and 500 rows at ``horizon=20``, a true null at 5% was
    rejected on 3.8% to 3.9% of streams with the constant alone
    (``instrument_lags=0``), 2.8% to 3.4% at the default 1, 1.1% to 1.5% at 2
    and 0.5% to 0.7% at 3. On the same streams
    :func:`~rheon.polars.eval.diebold_mariano` rejected 5.5% to 6.1%. To test
    equal average loss alone, use it.

    Under a target summed over the next ``h`` rows, ``d_{t-1}`` shares
    ``h - 1`` shocks with ``d_t``; starting lagged instruments at lag 1
    rejected an exact null on every stream of 500 rows at ``h = 5``, while
    starting at lag ``h`` held 5% (measured over 400 streams).

    With ``half_life``, each earlier row carries weight ``w = lam^age`` where
    ``lam = 0.5 ** (1 / half_life)``, and the statistic is ``S' V⁻¹ S`` with
    ``S = Σ w_t Z_t`` and
    ``V = Σ_l k_l Σ_t w_t w_{t-l} (Z_t Z_{t-l}' + Z_{t-l} Z_t')``
    (``k_0 = 1/2``, Bartlett ``k_l = 1 - l / (L + 1)``). Weighting ``V`` by
    ``w²`` matches the variance of ``S``: when residual spread tripled over
    the final half half-life (``half_life=20``), weighting by ``w`` rejected a
    true 5% null on 10.7% of 20,000 streams, whereas ``w²`` rejected on 4.4%.
    These products are about zero at every ``lags``, so ``gw_<target>`` stops
    near ``(Σ w)² / Σ w² / (lags + 1)``: compare that with the critical value
    you read it against. The summary without ``half_life`` has no such limit.
    """
    from rheon.polars import eval as _eval

    who = "rp.eval.giacomini_white"
    _eval._frame(who, df, lazy=True)
    _eval._check_min_samples(who, min_samples)
    probe = _eval._probe(df)
    # The summary's own columns; with `half_life` the result is the frame and
    # one record column, which `_check_name` holds.
    produced = ("target", "n", "df", "gw", "p_value") if half_life is None else ()
    _eval._check_columns(probe, who, group=group, produced=produced)
    keys = _eval._group_keys(group)
    pairs = _eval._paired_residuals(probe, a, b, targets, a_suffix, b_suffix, who)
    values = build_loss_diffs(who, pairs, loss, quantile, linex_a)
    inst_lags_i = _check_nonneg_int(who, "instrument_lags", instrument_lags)
    horizon_i = _check_nonneg_int(who, "horizon", horizon)
    if horizon_i < 1:
        msg = (
            f"{who}: horizon must be at least 1, but it is {horizon_i}: it is the rows the "
            "target looks ahead, 1 for a target of the row itself. Set horizon to 1 or more."
        )
        raise ValueError(msg)
    if lags is None:
        lags_i = 0 if horizon_i == 1 else 2 * horizon_i
    else:
        lags_i = _eval._lags(who, lags)
        if lags_i < horizon_i - 1:
            warnings.warn(
                RheonWarning(
                    f"{who}: lags={lags_i} is below {horizon_i - 1} for horizon={horizon_i}, "
                    "so overlapping forecast errors understate the HAC variance and inflate "
                    f"false rejections. Raise lags to at least {horizon_i - 1}, or leave lags "
                    f"out to use {2 * horizon_i}."
                ),
                stacklevel=_user_stacklevel(),
            )
    inst_cols = _validate_instruments(who, probe, instruments)
    q = 1 + inst_lags_i + len(inst_cols)
    cap = _check_gw_cap(who, max_state_bytes)
    state_bytes = _gw_state_bytes(q, lags_i, inst_lags_i, horizon_i)
    if state_bytes > (_GW_CAP_BYTES if cap is None else cap):
        verb = "set" if cap is None else "raise"
        msg = (
            f"{who}: state per group and target at q={q} instruments and lags={lags_i} would hold "
            f"{state_bytes} bytes, past max_state_bytes of "
            f"{_GW_CAP_BYTES if cap is None else cap}. Lower lags, instrument_lags, or the "
            f"number of instruments, or {verb} max_state_bytes to at least {state_bytes}."
        )
        raise ValueError(msg)

    def _make_runner(lam_val: float) -> _native.GwRunner:
        if cap is None:
            return _native.GwRunner(len(inst_cols), lags_i, inst_lags_i, horizon_i, lam_val)
        return _native.GwRunner(len(inst_cols), lags_i, inst_lags_i, horizon_i, lam_val, cap)

    if half_life is not None:
        _eval._check_half_life(who, half_life)
        _eval._check_ew_gate_reachable("gw", half_life, min_samples, lags_i, q)
        _eval._check_name(who, probe, name)
        lam = 0.5 ** (1.0 / half_life)
        gid_col = _eval._free({*probe.columns, name}, "gw_gid")

        def _new_runners() -> dict[str, _native.GwRunner]:
            return {t: _make_runner(lam) for t in values}

        if isinstance(df, pl.LazyFrame):
            schema = _gw_chunk_rows(
                probe,
                values,
                inst_cols,
                min_samples,
                name,
                _new_runners(),
                None,
            ).schema
            needed = (
                set(keys)
                | set(inst_cols)
                | set().union(*(e.meta.root_names() for e in values.values()))
            )

            def _step() -> Callable[[pl.DataFrame], pl.DataFrame]:
                runners = _new_runners()
                reg = _KeyRegistry(keys, gid_col) if keys else None

                def _one(chunk: pl.DataFrame) -> pl.DataFrame:
                    return _gw_chunk_rows(
                        chunk,
                        values,
                        inst_cols,
                        min_samples,
                        name,
                        runners,
                        reg,
                    )

                return _one

            return _eval._row_query(df, needed, schema, _step)
        runners = _new_runners()
        reg = _KeyRegistry(keys, gid_col) if keys else None
        return _gw_chunk_rows(
            df,
            values,
            inst_cols,
            min_samples,
            name,
            runners,
            reg,
        )

    # Summary mode (DataFrame or streaming LazyFrame).
    needed = (
        set(keys) | set(inst_cols) | set().union(*(e.meta.root_names() for e in values.values()))
    )
    runners_sum = {t: _make_runner(1.0) for t in values}
    taken = {*probe.columns, "target", "n", "df", "gw", "p_value"}
    gid_col_sum = _eval._free(taken, "gw_gid")
    registry_sum = _KeyRegistry(keys, gid_col_sum) if keys else None
    d_cols = {t: _eval._free(taken, f"gw_s_{i}") for i, t in enumerate(values)}

    def _consume(chunk: pl.DataFrame) -> None:
        if chunk.is_empty():
            return
        work = chunk.select(
            *(pl.col(c).cast(pl.Float64) for c in inst_cols),
            *(expr.alias(d_cols[t]) for t, expr in values.items()),
        )
        gids = registry_sum.map_chunk(chunk) if registry_sum is not None else None
        exog_series = [work[c] for c in inst_cols]
        for t in values:
            runners_sum[t].step_summary(work[d_cols[t]], exog_series, gids)

    if isinstance(df, pl.LazyFrame):
        schema_all = df.collect_schema()
        plan = df.select([c for c in schema_all if c in needed])
        for batch in plan.collect_batches(chunk_size=_eval._chunk_rows(), maintain_order=True):
            _consume(batch)
    else:
        _consume(df)

    out_schema: dict[str, Any] = {
        **{k: probe.schema[k] for k in keys},
        "target": pl.String,
        "n": pl.Int64,
        "df": pl.Int64,
        "gw": pl.Float64,
        "p_value": pl.Float64,
    }
    gids_out: list[int] = []
    targets_out: list[str] = []
    ns_out: list[int] = []
    dfs_out: list[int] = []
    gws_out: list[float | None] = []
    pvals_out: list[float | None] = []
    for t in values:
        rows = runners_sum[t].summary(min_samples)
        if not rows and not keys:
            targets_out.append(t)
            ns_out.append(0)
            dfs_out.append(q)
            gws_out.append(None)
            pvals_out.append(None)
            continue
        for gid, cnt, stat in rows:
            pval = None if stat is None else _gw_pvalue(stat, q, cnt, lags_i, horizon_i)
            if pval is not None and math.isnan(pval):
                pval = None
            if keys:
                gids_out.append(gid)
            targets_out.append(t)
            ns_out.append(cnt)
            dfs_out.append(q)
            gws_out.append(stat)
            pvals_out.append(pval)

    if not targets_out:
        return pl.DataFrame(schema=out_schema)

    if not keys:
        return pl.DataFrame(
            {
                "target": targets_out,
                "n": ns_out,
                "df": dfs_out,
                "gw": gws_out,
                "p_value": pvals_out,
            },
            schema=out_schema,
        )

    assert registry_sum is not None and registry_sum.table is not None
    summary_df = pl.DataFrame(
        {
            gid_col_sum: gids_out,
            "target": targets_out,
            "n": ns_out,
            "df": dfs_out,
            "gw": gws_out,
            "p_value": pvals_out,
        },
        schema={
            gid_col_sum: pl.UInt32,
            "target": pl.String,
            "n": pl.Int64,
            "df": pl.Int64,
            "gw": pl.Float64,
            "p_value": pl.Float64,
        },
    )
    return summary_df.join(
        registry_sum.table,
        on=gid_col_sum,
        how="left",
        maintain_order="left",
    ).select(*keys, "target", "n", "df", "gw", "p_value")


# ---------------------------------------------------------------------------
# Anytime-valid bounded mean sequential test (CM-EB and betting e-process)
# ---------------------------------------------------------------------------


@dataclass
class _CmEbGroup:
    t: int = 0
    s: float = 0.0
    v: float = 0.0
    mu_prev: float = 0.5
    lower: float = 0.0
    upper: float = 1.0


@dataclass
class _BettingGroup:
    t: int = 0
    s: float = 0.0
    ss: float = 0.0
    log_e_pos: float = 0.0
    log_e_neg: float = 0.0


def _mean_seqtest_chunk(
    chunk: pl.DataFrame,
    *,
    who: str,
    values: dict[str, pl.Expr],
    keys: list[str],
    bound: float,
    method: Literal["cm_eb", "betting"],
    alpha: float,
    v_opt: float,
    running_intersection: bool,
    clip: bool,
    min_samples: int,
    compare: bool,
    name: str,
    states: dict[str, dict[tuple[Any, ...], Any]],
) -> pl.DataFrame:
    from rheon.polars import eval as _eval

    taken = {*chunk.columns, name}
    d_cols = {t: _eval._free(taken, f"ms_d_{i}") for i, t in enumerate(values)}
    work = chunk.select(
        *_eval._exact_key_exprs(chunk.schema, keys),
        *(expr.alias(d_cols[t]) for t, expr in values.items()),
    )
    n_rows = work.height
    key_cols = [work[k].to_list() for k in keys]
    struct_cols: list[pl.Series] = []
    thresh = math.log(2.0 / alpha)

    for t in values:
        d_list = work[d_cols[t]].to_list()
        by_key = states[t]

        if method == "cm_eb":
            means: list[float | None] = [None] * n_rows
            lowers: list[float | None] = [None] * n_rows
            uppers: list[float | None] = [None] * n_rows
            rejects: list[bool | None] = [None] * n_rows
            counts: list[int | None] = [None] * n_rows
            # Batch per group into the compiled Rust CM-EB kernel.
            grouped_idx: dict[tuple[Any, ...], list[int]] = {}
            grouped_r: dict[tuple[Any, ...], list[float]] = {}
            for i in range(n_rows):
                d_val = d_list[i]
                if d_val is None or not math.isfinite(d_val):
                    continue
                dv = float(d_val)
                if abs(dv) > bound:
                    if clip:
                        dv = max(-bound, min(bound, dv))
                    else:
                        msg = (
                            f"{who}: value {dv:.3g} for target {t!r} exceeds bound={bound:.3g} in "
                            "magnitude. Raise bound to cover the range of the observations, or "
                            "pass clip=True."
                        )
                        raise RefusedValueError(msg)
                r = (dv / bound + 1.0) * 0.5
                key = _key(kc[i] for kc in key_cols) if keys else ()
                grouped_idx.setdefault(key, []).append(i)
                grouped_r.setdefault(key, []).append(r)

            for key, idxs in grouped_idx.items():
                st = by_key.get(key)
                if st is None:
                    st = _CmEbGroup()
                    by_key[key] = st
                rs = grouped_r[key]
                t0, s0 = st.t, st.s
                lo_r, hi_r, t1, s1, v1, mp1, lo1, hi1 = _native.special_cm_eb_chunk(
                    rs,
                    v_opt,
                    alpha,
                    running_intersection,
                    st.t,
                    st.s,
                    st.v,
                    st.mu_prev,
                    st.lower,
                    st.upper,
                )
                st.t, st.s, st.v, st.mu_prev, st.lower, st.upper = t1, s1, v1, mp1, lo1, hi1
                cur_t = t0
                cur_s = s0
                for pos, row_i in enumerate(idxs):
                    cur_t += 1
                    cur_s += rs[pos]
                    counts[row_i] = cur_t
                    if cur_t < min_samples:
                        continue
                    mu_d = bound * (2.0 * (cur_s / cur_t) - 1.0)
                    lo_d = bound * (2.0 * lo_r[pos] - 1.0)
                    hi_d = bound * (2.0 * hi_r[pos] - 1.0)
                    means[row_i] = mu_d
                    lowers[row_i] = lo_d
                    uppers[row_i] = hi_d
                    rejects[row_i] = (lo_d > 0.0) or (hi_d < 0.0)
            struct_cols.extend(
                [
                    pl.Series(f"mean_{t}", means, dtype=pl.Float64),
                    pl.Series(f"lower_{t}", lowers, dtype=pl.Float64),
                    pl.Series(f"upper_{t}", uppers, dtype=pl.Float64),
                    pl.Series(f"reject_{t}", rejects, dtype=pl.Boolean),
                    pl.Series(f"n_{t}", counts, dtype=pl.Int64),
                ]
            )
        else:
            e_pos_name = f"log_e_a_{t}" if compare else f"log_e_pos_{t}"
            e_neg_name = f"log_e_b_{t}" if compare else f"log_e_neg_{t}"
            log_pos: list[float | None] = [None] * n_rows
            log_neg: list[float | None] = [None] * n_rows
            means_b: list[float | None] = [None] * n_rows
            rejects_b: list[bool | None] = [None] * n_rows
            counts_b: list[int | None] = [None] * n_rows
            for i in range(n_rows):
                d_val = d_list[i]
                if d_val is None or not math.isfinite(d_val):
                    continue
                dv = float(d_val)
                if abs(dv) > bound:
                    if clip:
                        dv = max(-bound, min(bound, dv))
                    else:
                        msg = (
                            f"{who}: value {dv:.3g} for target {t!r} exceeds bound={bound:.3g} in "
                            "magnitude. Raise bound to cover the range of the observations, or "
                            "pass clip=True."
                        )
                        raise RefusedValueError(msg)
                u = dv / bound
                key = _key(kc[i] for kc in key_cols) if keys else ()
                st_b: _BettingGroup | None = by_key.get(key)
                if st_b is None:
                    st_b = _BettingGroup()
                    by_key[key] = st_b
                mu_prev = st_b.s / st_b.t if st_b.t > 0 else 0.0
                var_prev = (st_b.ss / st_b.t - mu_prev * mu_prev) if st_b.t > 1 else 0.25
                denom = var_prev + mu_prev * mu_prev + 1e-12
                lam_pos = min(max(mu_prev / denom, 0.0), 0.5)
                lam_neg = min(max(-mu_prev / denom, 0.0), 0.5)
                st_b.log_e_pos += math.log1p(lam_pos * u)
                st_b.log_e_neg += math.log1p(-lam_neg * u)
                st_b.t += 1
                st_b.s += u
                st_b.ss += u * u
                counts_b[i] = st_b.t
                if st_b.t < min_samples:
                    continue
                log_pos[i] = st_b.log_e_pos
                log_neg[i] = st_b.log_e_neg
                means_b[i] = bound * (st_b.s / st_b.t)
                rejects_b[i] = (st_b.log_e_pos >= thresh) or (st_b.log_e_neg >= thresh)
            struct_cols.extend(
                [
                    pl.Series(e_pos_name, log_pos, dtype=pl.Float64),
                    pl.Series(e_neg_name, log_neg, dtype=pl.Float64),
                    pl.Series(f"mean_{t}", means_b, dtype=pl.Float64),
                    pl.Series(f"reject_{t}", rejects_b, dtype=pl.Boolean),
                    pl.Series(f"n_{t}", counts_b, dtype=pl.Int64),
                ]
            )

    struct_col = pl.DataFrame(struct_cols).select(pl.struct(pl.all()).alias(name)).to_series()
    return chunk.with_columns(struct_col)


@overload
def mean_seqtest(
    df: pl.DataFrame,
    *,
    bound: float,
    targets: Sequence[str] | None = None,
    a: str | None = None,
    b: str | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    method: Literal["cm_eb", "betting"] = "cm_eb",
    alpha: float = 0.05,
    v_opt: float = 1.0,
    running_intersection: bool = False,
    clip: bool = False,
    group: str | Iterable[str] | None = None,
    min_samples: int = 1,
    name: str = "mean_seqtest",
) -> pl.DataFrame: ...


@overload
def mean_seqtest(
    df: pl.LazyFrame,
    *,
    bound: float,
    targets: Sequence[str] | None = None,
    a: str | None = None,
    b: str | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    method: Literal["cm_eb", "betting"] = "cm_eb",
    alpha: float = 0.05,
    v_opt: float = 1.0,
    running_intersection: bool = False,
    clip: bool = False,
    group: str | Iterable[str] | None = None,
    min_samples: int = 1,
    name: str = "mean_seqtest",
) -> pl.LazyFrame: ...


@renamed_keywords("rp.eval.mean_seqtest", _GROUP)
def mean_seqtest(
    df: pl.DataFrame | pl.LazyFrame,
    *,
    bound: float,
    targets: Sequence[str] | None = None,
    a: str | None = None,
    b: str | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    method: Literal["cm_eb", "betting"] = "cm_eb",
    alpha: float = 0.05,
    v_opt: float = 1.0,
    running_intersection: bool = False,
    clip: bool = False,
    group: str | Iterable[str] | None = None,
    min_samples: int = 1,
    name: str = "mean_seqtest",
) -> pl.DataFrame | pl.LazyFrame:
    """Test the mean of bounded observations or loss differentials sequentially.

    Use it for anytime-valid testing of ``E[d_t] = 0`` on observations
    bounded in ``[-bound, bound]``, either directly on numeric columns or on
    loss differentials between two specs. Unlike
    :func:`~rheon.polars.eval.seqtest`, which tests whether the sign leans
    one way, this tests the mean directly and stays valid under optional
    stopping at every row when each observation has mean zero given prior
    rows. For a fixed-sample test with HAC autocorrelation adjustment, use
    :func:`~rheon.polars.eval.diebold_mariano` or :func:`giacomini_white`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` holding either the numeric columns in
        ``targets`` (column mode) or two specs' output columns ``a`` and ``b``
        (compare mode).
    ``bound``
        Known positive finite bound ``B`` such that ``|d_t| <= B``. Values
        outside ``[-B, B]`` raise :class:`~rheon.RefusedValueError` unless
        ``clip=True``.
    ``targets``, ``a``, ``b``, ``a_suffix``, ``b_suffix``
        As in :func:`~rheon.polars.eval.seqtest`.
    ``loss``, ``quantile``, ``linex_a``
        Loss function for compare mode (as in
        :func:`~rheon.polars.eval.diebold_mariano`); refused if customized in
        column mode.
    ``method``
        ``"cm_eb"`` (default) computes a conjugate-mixture empirical-Bernstein
        confidence sequence; ``"betting"`` computes a predictable betting
        e-process.
    ``alpha``
        Two-sided significance level in ``(0, 1)`` (default 0.05).
    ``v_opt``
        Intrinsic-time variance target for ``method="cm_eb"`` in scaled
        ``[0, 1]`` units squared (default 1.0).
    ``running_intersection``
        If ``True`` under ``method="cm_eb"``, tighten ``lower`` and ``upper``
        monotonically by running intersection (default ``False``).
    ``clip``
        If ``True``, clip out-of-range values to ``[-bound, bound]`` (testing
        the clipped mean); ``False`` (default) refuses values past ``bound``.
    ``group``
        Optional group column or list of columns to run one test per group.
    ``min_samples``
        Minimum observations folded before emitting test fields (default 1).
    ``name``
        Name of the added output column (default ``"mean_seqtest"``).

    .. rubric:: Returns

    ``df`` (or a streaming ``LazyFrame``) with an added output column ``name``
    containing per-target fields: ``mean_<t>``, ``lower_<t>``, ``upper_<t>``,
    ``reject_<t>``, and ``n_<t>`` under ``method="cm_eb"``; or
    ``log_e_a_<t>`` / ``log_e_b_<t>`` (``log_e_pos_<t>`` / ``log_e_neg_<t>``
    in column mode), ``mean_<t>``, ``reject_<t>``, and ``n_<t>`` under
    ``method="betting"``.

    .. rubric:: Raises

    :class:`~rheon.RefusedValueError`
        An observation exceeds ``bound`` in magnitude when ``clip=False``.
    ``ValueError``
        Invalid ``bound``, ``alpha``, ``v_opt``, ``method``, ``min_samples``,
        or mode combination, or ``name`` already exists in ``df``.
    ``TypeError``, :class:`~rheon.WrongTypeError`
        ``df`` is neither a ``DataFrame`` nor a ``LazyFrame``, an argument has
        the wrong type, or a column-mode target is non-numeric.
    :class:`~rheon.OutputColumnNotFoundError`, :class:`~rheon.ColumnNotFoundError`
        ``a``, ``b``, a ``group`` column, or a column-mode target is missing.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        a = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        b = rp.spec.rls("rls", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.ModelBank([a, b]).fit_predict(df)
        res = rp.eval.mean_seqtest(out, a="ridge", b="rls", bound=5.0, clip=True)

    .. rubric:: See also

    - :func:`~rheon.polars.eval.seqtest`, sequential sign test by betting.
    - :func:`~rheon.polars.eval.diebold_mariano`, fixed-sample HAC loss test.
    - :func:`giacomini_white`, conditional predictive ability test.

    .. rubric:: Notes

    Each row is rescaled to ``r = (d / bound + 1) / 2`` in ``[0, 1]``. Under
    ``method="cm_eb"`` (Howard et al., 2021), the running mean is
    ``μ_t = Σ r / t``, intrinsic time is ``v_t = Σ (r_s - μ_{s-1})²``
    (``μ_0 = 1/2``), and bounds are ``μ_t ± b(v_t) / t`` clipped to ``[0, 1]``
    using the gamma-exponential mixture boundary tuned to ``v_opt`` at
    ``alpha / 2`` per side, then mapped back to ``d``'s units. Under
    ``method="betting"`` with ``u = d / bound``, predictable aGRAPA bets
    ``lam⁺ = clip(μ / (σ² + μ²), 0, 1/2)`` and
    ``lam⁻ = clip(-μ / (σ² + μ²), 0, 1/2)`` from prior rows update
    ``log e⁺ += ln(1 + lam⁺ u)`` and ``log e⁻ += ln(1 - lam⁻ u)``, rejecting
    once either reaches ``ln(2 / alpha)``.

    ``reject_<t>`` reflects the current row and can return to ``False``; the
    sequential rejection time is the first row where it is ``True``. Under
    ``clip=True``, the test applies to the clipped differential.

    Anytime validity requires that each ``d_t`` has mean zero given prior
    rows. Serial correlation breaks that condition: over 400 mean-zero streams
    of 5,000 rows at ``alpha=0.05``, ``reject_<t>`` triggered on 2.5% of
    independent streams, 99.8% of AR(1) (0.9) streams, and 75.2% of 5-step
    overlapping streams. Thin autocorrelated streams to blocks longer than
    their memory before testing, as in :func:`~rheon.polars.eval.seqtest`.
    """
    from rheon.polars import eval as _eval

    who = "rp.eval.mean_seqtest"
    _eval._frame(who, df, lazy=True)
    bound_f = _check_positive_finite(who, "bound", bound)
    alpha_f = _check_alpha(who, alpha)
    v_opt_f = _check_positive_finite(who, "v_opt", v_opt)
    ri_b = _check_bool(who, "running_intersection", running_intersection)
    clip_b = _check_bool(who, "clip", clip)
    if not isinstance(method, str) or method not in _VALID_MEAN_METHODS:
        msg = (
            f"{who}: method must be one of {_VALID_MEAN_METHODS}, but it is {method!r}. "
            "Use 'cm_eb' or 'betting'."
        )
        raise ValueError(msg)
    if isinstance(targets, str):
        msg = (
            f"{who}: targets must be a list of column names, but it is the string {targets!r}. "
            f"Give the names in a list, such as [{targets!r}]."
        )
        raise WrongTypeError(msg)
    _eval._check_min_samples(who, min_samples)
    probe = _eval._probe(df)
    _eval._check_name(who, probe, name)
    _eval._check_columns(probe, who, group=group)
    keys = _eval._group_keys(group)

    if (a is None) != (b is None):
        msg = (
            f"{who}: a and b go together, but only one is given. Name both specs to compare "
            "them, or neither."
        )
        raise ValueError(msg)

    compare = a is not None and b is not None
    if compare:
        assert a is not None and b is not None
        pairs = _eval._paired_residuals(probe, a, b, targets, a_suffix, b_suffix, who)
        values = build_loss_diffs(who, pairs, loss, quantile, linex_a)
    else:
        if loss != "squared" or quantile is not None or linex_a is not None:
            msg = (
                f"{who}: loss, quantile and linex_a apply only in compare mode (with a and b). "
                "Leave them out when testing columns directly."
            )
            raise ValueError(msg)
        if targets is None or len(targets) == 0:
            msg = (
                f"{who}: targets is required without a and b, but it is empty or None. "
                "Name the columns to test in targets, or name two specs as a and b."
            )
            raise ValueError(msg)
        for t in targets:
            if t not in probe.columns:
                from rheon.polars._errors import ColumnNotFoundError

                msg = (
                    f"{who}: column {t!r} is not in the frame. "
                    "Check the column name or add the column before calling."
                )
                raise ColumnNotFoundError(msg)
            if not probe.schema[t].is_numeric():
                msg = (
                    f"{who}: column {t!r} must be numeric, but it has dtype {probe.schema[t]}. "
                    "Cast the column to float or drop it from targets."
                )
                raise WrongTypeError(msg)
        values = {t: pl.col(t).cast(pl.Float64) for t in targets}

    if isinstance(df, pl.LazyFrame):
        schema = _mean_seqtest_chunk(
            probe,
            who=who,
            values=values,
            keys=keys,
            bound=bound_f,
            method=method,
            alpha=alpha_f,
            v_opt=v_opt_f,
            running_intersection=ri_b,
            clip=clip_b,
            min_samples=min_samples,
            compare=compare,
            name=name,
            states={t: {} for t in values},
        ).schema
        needed = set(keys).union(*(e.meta.root_names() for e in values.values()))

        def _step() -> Callable[[pl.DataFrame], pl.DataFrame]:
            st: dict[str, dict[tuple[Any, ...], Any]] = {t: {} for t in values}

            def _one(chunk: pl.DataFrame) -> pl.DataFrame:
                return _mean_seqtest_chunk(
                    chunk,
                    who=who,
                    values=values,
                    keys=keys,
                    bound=bound_f,
                    method=method,
                    alpha=alpha_f,
                    v_opt=v_opt_f,
                    running_intersection=ri_b,
                    clip=clip_b,
                    min_samples=min_samples,
                    compare=compare,
                    name=name,
                    states=st,
                )

            return _one

        return _eval._row_query(df, needed, schema, _step)

    states: dict[str, dict[tuple[Any, ...], Any]] = {t: {} for t in values}
    return _mean_seqtest_chunk(
        df,
        who=who,
        values=values,
        keys=keys,
        bound=bound_f,
        method=method,
        alpha=alpha_f,
        v_opt=v_opt_f,
        running_intersection=ri_b,
        clip=clip_b,
        min_samples=min_samples,
        compare=compare,
        name=name,
        states=states,
    )
