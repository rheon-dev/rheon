"""The power-variation builder, :func:`power_variation`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common

#: The keys a term may hold, beside its name.
_TERM_KEYS = frozenset(
    {"powers", "normalize", "kernel", "bandwidth", "flat_top", "center", "scale"}
)


def _term(name: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """One term in the spec's words: its name, then each option given, the
    false flags left out as the Rust spec leaves them out."""
    if not isinstance(options, Mapping):
        raise TypeError(
            f"power_variation: term {name!r} must be a dict of its options, such as "
            f'{{"powers": [1, 1]}}, but it is {type(options).__name__}. Give each term a '
            "dict of its options."
        )
    unknown = sorted(set(options) - _TERM_KEYS)
    if unknown:
        raise ValueError(
            f"power_variation: term {name!r} has {', '.join(map(repr, unknown))}, which no "
            f"term takes. A term takes {', '.join(sorted(_TERM_KEYS))}. Leave the others out."
        )
    term: dict[str, Any] = {"name": name}
    for key in ("powers", "normalize", "kernel", "bandwidth", "flat_top", "center", "scale"):
        value = options.get(key)
        if value is None or value is False:
            continue
        term[key] = [float(p) for p in value] if key == "powers" else value
    return term


@_checked
def power_variation(
    name: str,
    *,
    targets: TargetList,
    terms: Mapping[str, Mapping[str, Any]],
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Power variation and kernel-weighted autocovariance sums computed in one pass per target.

    Use it on returns to build custom multipower variations, realized kernels, HAC
    long-run variances, or multi-scale subsampled sums that you combine downstream in
    Polars. Use :func:`realized` for ready-made bipower variation and jump tests, or
    :func:`rcov` for multivariate noise-robust realized covariance.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, ``session``, and ``group``) are documented in :mod:`rheon.spec`. Set
    ``half_life=float("inf")`` alongside a hard window, or ``session_gap="reset"`` to
    sum each session independently. Row ``weight`` scales the sums; weight-0 rows enter
    no sum, window, or clock. Null targets bridge across the missing row, while gaps
    past ``gap_cap`` and session boundaries decay sums and flush lag buffers so no term
    straddles a clock break. This model's own parameters:

    ``targets``
        One or more return columns (or formula targets) evaluated independently.
        Required. Returns are taken about zero except in a ``kernel`` term with
        ``center=True``, so elsewhere a constant mean enters every term: subtract it
        first, taken from past rows, where it is not negligible.
    ``terms``
        Mapping from term names to option dicts, writing ``<name>_<target>``. Each term
        specifies either ``powers`` or ``kernel`` (never both):

        ``powers``
            List of positive finite exponents on consecutive absolute returns, oldest
            first (for example, ``[2]`` for realized variance or ``[1, 1]`` for bipower
            products).
        ``normalize``
            With ``powers``: multiply by ``W**(sum(p) / 2 - 1) / prod(mu_p)`` using
            total return weight ``W`` and standard-normal absolute moments ``mu_p``.
            Default ``False``. Refused when ``scale > 1``.
        ``kernel``
            Autocovariance kernel name: ``"bartlett"``, ``"parzen"``,
            ``"tukey_hanning"``, or ``"rectangular"``. Requires ``bandwidth``.
        ``bandwidth``
            Maximum return lag ``H`` for ``kernel`` terms, counted in returns.
        ``flat_top``
            With ``kernel``: apply flat-top weights ``c_h = k((h - 1) / H)`` giving lag
            1 full weight. Default ``False``.
        ``center``
            With ``kernel``: center products about the running return mean for weighted
            HAC long-run variance sums (divide by ``weight_sum_<t>`` with
            ``emit_target_weight=True``, not ``n_kish_<t>``). Default ``False``.
        ``scale``
            Subsampling step ``K`` (at least 1): evaluate the term on overlapping
            ``K``-step return sums and divide by ``K``. Default ``1``.
    ``window_rows``
        Hard window of the latest this many positive-weight rows, replacing decay (at
        least 1). Checked against ``max_state_bytes`` when building the spec. Refused
        alongside ``window_size`` or finite decay. Default ``None``.
    ``window_size``
        Hard window spanning this duration, in clock units (or a duration such as
        ``"30m"`` on a temporal clock; finite and positive). Checked live against
        ``max_state_bytes``. Refused alongside ``window_rows`` or finite decay. Default
        ``None``.
    ``closed``
        Boundary inclusion for ``window_size``: ``"right"`` (default, excludes rows at
        exact age ``window_size``) or ``"both"`` (includes them). Refused without
        ``window_size``.
    ``max_state_bytes``
        Maximum state size per group in bytes, including window rings (default
        ``262144``, 256 KB; at most the bank's ``max_total_bytes``). ``window_size``
        issues a readiness warning past half and stops before exceeding the cap.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row,
    computed before learning that row and null below ``min_weight``.
    `docs/OUTPUTS.md#power_variation
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#power_variation>`_
    lists every field's type and null conditions:

    ``rv_<t>``, ``lrv_<t>``, ``<name>_<t>``
        Per term and target: the term's sum under your chosen term name (for example,
        ``rv_<t>`` for ``"rv"`` or ``lrv_<t>`` for ``"lrv"``).
    ``n_kish_<t>``
        Per target: Kish's effective count ``(sum w)**2 / sum(w**2)`` of active return
        weights (equal to the return count at unit weights without decay).
    ``weight_sum``
        Decayed accumulated weight before the current row, or total weight inside the
        hard window.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`).

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``features`` is passed, ``terms`` is not a mapping, or any term
      value is not a dict.
    - ``ValueError`` for an empty ``terms``, duplicate term names, a term named
      ``"n_kish"``, a term missing or setting both ``powers`` and ``kernel``, options
      belonging to the other term kind, ``kernel`` without ``bandwidth``, non-positive
      powers, ``scale < 1``, ``normalize=True`` with ``scale > 1``, a hard window
      alongside finite decay, or state exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    For target returns ``r_j`` and ``K``-step return sums
    ``R_j = r_{j - K + 1} + ... + r_j`` (with ``R_j = r_j`` when ``K = 1``), kernel
    weights ``c_h = k(h / (H + 1))`` (or ``k((h - 1) / H)`` when ``flat_top=True``):

    .. code-block:: text

        powers p_1..p_m:   (1 / K) * sum_j w_j * prod_i |R_{j - (m - i) * K}|**(p_i)
        kernel k, H:       (1 / K) * sum_j w_j * [
                               R_j**2 + 2 * sum_{h=1..H} c_h * R_j * R_{j - h * K}
                           ]

    Each sum includes only indices ``j`` where every return in the term sits inside the
    active sample (a window of ``W`` returns holds ``W - m + 1`` products of ``m``
    powers). Online, every sum decays by ``0.5 ** (Δclock / half_life)`` before adding
    the current row's contribution in compensated double-double arithmetic.

    .. rubric:: Examples

    This example adds bid-ask bounce noise to a day of returns (true variance
    ``9.4e-05``) and compares raw realized variance against a flat-top Parzen realized
    kernel at bandwidth 10:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        noise = 0.0004 * rng.standard_normal(2_341)
        r = 0.0002 * rng.standard_normal(2_340) + np.diff(noise)
        pl.from_dict({"r": r}).write_parquet("returns.parquet")

        model = rp.spec.power_variation(
            "pv",
            targets=["r"],
            terms={
                "rv": {"powers": [2]},
                "rk": {"kernel": "parzen", "bandwidth": 10, "flat_top": True},
            },
            half_life=float("inf"),
        )
        bank = rp.ModelBank([model])
        out = bank.fit_predict(pl.read_parquet("returns.parquet")).unnest("pv")
        print(f"rv {out['rv_r'][-1]:.2e}, kernel {out['rk_r'][-1]:.2e}")

    .. code-block:: text

        rv 8.05e-04, kernel 9.20e-05

    .. rubric:: See also

    - :func:`realized`, for standard realized volatility and jump tests.
    - :func:`rcov`, for noise-robust multivariate realized covariance.

    .. rubric:: Notes

    **Weight-ratio parity with ``realized`` and HAC scaling.** ``power_variation``
    applies no small-sample factor such as ``n / (n - h)`` or ``W / PW``. As a result, a
    normalized ``{"powers": [1, 1], "normalize": True}`` term differs from
    :func:`realized`'s ``bv_<t>`` by :func:`realized`'s finite-sample weight ratio
    ``W / PW`` (``W / (W - 1)`` in an equal-weight window of ``W`` returns). For
    centered HAC long-run variance, divide the emitted sum by ``weight_sum_<t>``
    (enabled with ``emit_target_weight=True``) rather than ``n_kish_<t>``: under decay,
    ``W = 1 / (1 - λ)`` while ``n_kish = (1 + λ) / (1 - λ)`` is roughly twice as large.

    **Zero returns and numerical centering.** Like :func:`realized`, literal ``0.0``
    returns zero out adjacent multipower products while leaving squared-return sums
    unchanged; represent stale or non-trading intervals as ``null`` instead. Centered
    kernel terms evaluate ``S - m * (A + B) + m**2 * C`` in double-double arithmetic from
    raw return products, so relative rounding scales near ``eps * (m / sigma)**2``
    (negligible for zero-mean returns, roughly ``5e-9`` at mean ``10**4 * sigma``, and
    ``2e-5`` at ``10**6 * sigma``). ``K``-step returns are summed compensated and rounded
    once.
    """
    if not isinstance(terms, Mapping):
        raise TypeError(
            "power_variation: terms must be a dict of each term's name and its options, "
            f'such as {{"rv": {{"powers": [2]}}}}, but it is {type(terms).__name__}. Pass '
            "terms as a dict."
        )
    model: dict[str, Any] = {
        "type": "power_variation",
        "terms": [_term(str(k), v) for k, v in terms.items()],
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if window_rows is not None:
        model["window_rows"] = window_rows
    if window_size is not None:
        model["window_size"] = window_size
    if closed != "right":
        model["closed"] = closed
    return _common(name, model, targets=targets, features=[], **common)
