"""The moments' builder, :func:`ewm_moments`: a part of :mod:`rheon._spec`
in a file of its own, keeping that one under ``tests/test_repo_hygiene.py``'s
250 KB cap for a source file. :mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, _checked, _common, _mirror_target

# The keys the builder writes only when given, as the Rust spec skips them
# when absent; entered here, since `_spec.py` stands at the source cap.
_SKIPPED_WHEN_ABSENT["ewm_moments"] = frozenset(
    {"kind", "bias", "emit_se", "lag_tolerance", "window_rows", "window_size", "max_state_bytes"}
)


def _leg_column(features: list[str], key: str) -> str:
    """The column a leg reads: the key itself where it is a feature's name,
    so a column whose name holds ``@`` is read whole; otherwise the text
    before the last ``@``, as the Rust side reads it."""
    if key in features:
        return key
    return key.rsplit("@", 1)[0]


def _term_columns(terms: dict[str, dict[str, int]]) -> list[str]:
    """Every column the terms read, in the order they first name them, lags
    taken off: the features a spec that names none reads."""
    out: list[str] = []
    for legs in terms.values():
        for key in legs:
            col = _leg_column([], key)
            if col not in out:
                out.append(col)
    return out


@_checked
def ewm_moments(
    name: str,
    *,
    terms: dict[str, dict[str, int]],
    features: list[str] | None = None,
    kind: Literal["central", "raw", "standardized", "cumulant"] | dict[str, str] | None = None,
    bias: bool | dict[str, bool] | None = None,
    emit_se: bool = False,
    lag_tolerance: float | Duration | None = None,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Exponentially weighted or hard-window moments and cross-moments of columns to any order.

    Use it to track running distribution shape before each row: skewness, kurtosis,
    cumulants, co-skewness, or lagged autocovariances and autocorrelations. State size
    depends only on the terms, lags, and window rather than the stream length. Use
    :func:`ew_cov` for full covariance matrices and :func:`marginal` for feature moments
    against a target.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. This model takes
    no ``targets``, refuses residual diagnostics and coefficient switches
    (``coef_every``, ``max_rows_between_coefs``), and treats ``weight`` as a frequency
    weight. A row of weight 0 is still read, but enters no sum, lag buffer, or window.
    This model's own parameters:

    ``terms``
        Mapping from each output field name to a mapping of leg names to integer powers
        at least 1. Output fields keep this order. A leg is a column name or a lagged
        column ``"x@k"``, where ``k`` counts learned rows without a clock, numeric clock
        steps with a numeric clock, or a duration such as ``"x@5m"`` on a temporal clock.
        For example, ``{"m3": {"x": 3}}`` computes the third moment,
        ``{"xy2": {"x": 1, "y": 2}}`` computes a cross-moment, and
        ``{"ac1": {"x": 1, "x@1": 1}}`` computes lag-1 autocovariance (or autocorrelation
        under ``kind="standardized"``). Total term order is at most 1,000, or 500 when
        ``emit_se=True``. Required.
    ``features``
        Columns referenced by ``terms``. Default ``None``, which collects every unique
        column named by ``terms`` in order with lags stripped. A leg matching an entry
        in ``features`` verbatim reads that whole column, supporting names containing
        ``@``.
    ``kind``
        Moment family: ``"central"`` (default, about weighted means), ``"raw"`` (about
        zero), ``"standardized"`` (central moment divided by each leg's standard
        deviation to its power), or ``"cumulant"`` (single-leg cumulant). Accepts one
        string for every term or a dict mapping term names to kinds, defaulting omitted
        terms to ``"central"``.
    ``bias``
        Whether to report plug-in moments (``True``) or finite-sample unbiased forms
        for independent rows of orders 2 to 4 (``False``). Accepts one bool or a dict
        per term name, such as ``{"skew": False, "m6": True}``. Default ``None`` matches
        Polars defaults: unbiased for order-2 variance (like ``ewm_var``) and plug-in
        for every other order (like ``skew`` and ``kurtosis``).
    ``emit_se``
        Emit each term's delta-method standard error as ``se_<term>``. Doubles the
        internal moment order kept per term and assumes independent rows; see Notes for
        serial dependence. Default ``False``.
    ``lag_tolerance``
        Maximum distance before ``t - k`` that a lagged clock lookup may match, in clock
        units (or a duration on a temporal clock). Default ``None`` uses each lag's own
        length ``k``. Requires ``clock``.
    ``window_rows``
        Compute moments over the latest this many learned rows instead of all prior rows.
        Must be at least 1. Refused alongside ``window_size``. Default ``None``.
    ``window_size``
        Compute moments over rows whose clock lies in ``(t - window_size, t]``, in clock
        units (or a duration on a temporal clock), evaluated on raw clock stamps like
        Polars' ``rolling_*_by``. Requires ``clock`` and is refused alongside
        ``window_rows``. Default ``None``.
    ``max_state_bytes``
        Maximum state size per group in bytes, including lag buffers and windows. Fixed
        state (terms, row lags, and ``window_rows``) is checked when building the spec;
        clock lag buffers and ``window_size`` rings are checked live, issuing a readiness
        warning past half and failing before exceeding the cap. Default ``262144``
        (256 KB).

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields on each row,
    all computed before learning that row so they stay out-of-sample.
    `docs/OUTPUTS.md#ewm_moments
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ewm_moments>`_ lists
    every field's type and null conditions:

    ``var``, ``m3``, ``skew``, ``ac1``, ...
        One field per entry in ``terms``, using your chosen names in order. Null when
        weight is zero or below ``min_weight``, no lagged pair exists yet, a standardized
        leg has zero spread, an unbiased denominator loses precision, or a moment
        overflows float64.
    ``se_<term>``
        Emitted when ``emit_se=True``: each term's standard error, in ``terms`` order.
    ``weight_sum``
        Decayed accumulated weight before the current row, or total weight inside the
        hard window when one is active.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`).

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` is passed or if any leg power is not an integer.
    - ``ValueError`` for empty ``terms``, an empty or duplicate leg, a column missing
      from ``features``, a negative or invalid lag, a fractional row lag or duration lag
      without a clock, a power below 1, a multi-leg cumulant, ``bias=False`` above
      order 4, an unknown ``kind`` or term name in ``kind``/``bias``, ``lag_tolerance``
      or ``window_size`` without a clock, ``window_rows < 1``, both ``window_rows`` and
      ``window_size`` set, or a state exceeding ``max_state_bytes`` (or
      ``max_state_bytes == 0``).

    .. rubric:: Update equation

    Each learned row ``z_t`` (where every column in ``features`` is usable) carries
    decayed weight ``omega_t = w_t * prod_{s > t} lam_s`` with total weight
    ``W = sum omega_t`` and ``r_k = sum omega_t**k / W**k``:

    .. code-block:: text

        mean          m    = sum omega_t * z_t / W
        central       mu_a = sum omega_t * (z_t - m)^a / W          (a: power vector over legs)
        raw           m'_a = sum omega_t * z_t^a / W
        standardized  s_a  = mu_a / prod_j mu_{2 e_j}^(a_j / 2)
        cumulant      k_p  = mu_p - sum_{j=2..p-2} C(p-1, j-1) k_j mu_{p-j}   (one leg)

    With row weight ``w`` and step decay ``λ``, the running central moments ``c_a = mu_a``
    and weight-power ratios ``r_k`` advance by Pébay's pairwise rule (skipped on a first
    row with ``w = 0`` so ``0/0`` never occurs):

    .. code-block:: text

        W'   = λ * W + w      a = λ * W / W'      b = w / W'      d = z - m
        c'_a = sum_{beta <= a} C(a, beta) * a * c_{a - beta} * (-b * d)^beta + b * (a * d)^a
        r'_k = a^k * r_k + b^k
        m'   = m + b * d                                          (c_0 = 1, c_1 = 0)

    .. rubric:: Examples

    This example draws a gamma column (true skewness 1, kurtosis 4.5) and an AR(1)
    column (true lag-1 autocorrelation 0.6), then prints the final out-of-sample
    estimates under a 10,000-row half-life:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        n = 50_000
        e, ar = rng.standard_normal(n), np.zeros(n)
        for t in range(1, n):
            ar[t] = 0.6 * ar[t - 1] + e[t]
        frame = pl.DataFrame({"g": rng.gamma(4.0, size=n), "ar": ar})

        model = rp.spec.ewm_moments(
            "shape",
            terms={"skew": {"g": 3}, "kurt": {"g": 4}, "ac1": {"ar": 1, "ar@1": 1}},
            kind="standardized",
            half_life=10_000.0,
        )
        last = rp.ModelBank([model]).fit_predict(frame)["shape"][-1]
        print(f"skew: true 1.00, found {last['skew']:.2f}")
        print(f"kurtosis: true 4.50, found {last['kurt']:.2f}")
        print(f"lag-1 autocorrelation: true 0.60, found {last['ac1']:.2f}")

    .. code-block:: text

        skew: true 1.00, found 0.99
        kurtosis: true 4.50, found 4.43
        lag-1 autocorrelation: true 0.60, found 0.60

    .. rubric:: See also

    - :func:`ew_cov`, for means, full covariances, correlations, and precision matrices.
    - :func:`marginal`, for per-feature moments and slopes against a target.

    .. rubric:: Notes

    **Numerical stability and order cap.** Because Pébay's rule operates on deviations
    ``d = z - m``, a column centered around ``1e6`` with unit spread preserves its fourth
    moment where raw power sums lose all precision. Decay scales ``W`` alone, so long
    clock gaps never distort central moments. Orders are capped at 1,000 (500 with
    ``emit_se=True``) because binomial coefficients overflow float64 above roughly 1,030.

    **Nulls and row alignment.** A row is learned only when every column in ``features``
    is non-null and finite. A null in one column skips the row for every term, and row
    lags count learned rows across skipped gaps. Put columns in separate specs if you
    need independent null handling.

    **Unbiased forms.** At unit weights with no decay, plug-in moments match
    ``scipy.stats.moment``, ``skew(bias=True)``, and ``kurtosis(bias=True, fisher=False)``,
    and a lag-(1, 1) cross-moment matches ``numpy.cov(x[k:], x[:-k], bias=True)``.
    Unbiased forms (``bias=False``) invert the reliability-weight expectations
    ``E[c_2] = (1 - r_2) mu_2``, ``E[c_3] = (1 - 3 r_2 + 2 r_3) mu_3``, and the order-4
    Rimoldini (2014) identity, matching ``scipy.stats.kstat``, ``skew(bias=False)``, and
    ``kurtosis(bias=False)`` at unit weights. Terms read null whenever the unbiased
    denominator loses precision (for example, when one row holds nearly all the weight).

    **Lags.** Without a clock, lag ``k`` pairs each learned row with the ``k``-th prior
    learned row. With a clock, lag ``k`` finds the latest learned row at or before
    ``t - k`` (like Polars' backward ``join_asof``) and skips pairing if that row lies
    more than ``lag_tolerance`` before ``t - k``. Each pair carries the closing row's
    weight; rows with no lag match still decay that term and still count toward unlagged
    terms. Session changes and gaps exceeding ``gap_cap`` clear lag buffers while keeping
    accumulated moments. Lagged pairs center on their own weighted means, so standardized
    autocorrelations are the pairs' Pearson correlation (differing slightly from
    ``statsmodels`` ``acf``, which uses the full-series mean and variance).

    **Hard windows and standard errors.** Under ``window_rows`` or ``window_size``, rows
    stay in a ring and moments are merged across sub-blocks via Pébay's rule without
    subtraction, preventing floating-point drift when old rows exit. Under ``emit_se``,
    standard errors use the delta method at Kish's effective count ``1 / r_2``,
    computing ``sqrt(r_2 * E[IF**2])`` from the term's influence function ``IF``. Because
    this assumes independent rows, serial dependence understates standard errors (by a
    factor of ``sqrt((1 + phi) / (1 - phi))`` for an AR(1) mean, or 2 at ``phi = 0.6``).
    """
    model: dict[str, Any] = {
        "type": "ewm_moments",
        "terms": {t: dict(legs) for t, legs in terms.items()},
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if kind is not None:
        model["kind"] = dict(kind) if isinstance(kind, dict) else kind
    if bias is not None:
        model["bias"] = dict(bias) if isinstance(bias, dict) else bias
    if emit_se:
        model["emit_se"] = True
    if lag_tolerance is not None:
        model["lag_tolerance"] = lag_tolerance
    if window_rows is not None:
        model["window_rows"] = window_rows
    if window_size is not None:
        model["window_size"] = window_size
    if features is None:
        features = _term_columns(terms)
        if not features and "targets" not in common:
            # Terms that name no column: the Rust side's refusal names the
            # terms, where an empty `features` would be blamed otherwise.
            return _common(name, model, targets=[], features=[], **common)
    targets = _mirror_target(name, "ewm_moments", features, common, "its moments are over")
    return _common(name, model, targets=targets, features=features, **common)
