"""The realized-volatility builder, :func:`realized`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def realized(
    name: str,
    *,
    targets: TargetList,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    lm_window_rows: int | None = None,
    lm_alpha: float = 0.01,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Realized volatility measures and jump tests computed in one pass per target.

    Use it on sampled log returns to separate continuous diffusion from price jumps,
    computing realized variance, bipower variation, tripower variation, and both
    Barndorff-Nielsen-Shephard and Lee-Mykland jump tests before learning each row. Each
    target runs as its own series. Use :func:`power_variation` for custom multipower or
    kernel-weighted sums, :func:`rcov` for noise-robust covariance, or :func:`garch` for
    parametric conditional variance.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, ``session``, and ``group``) are documented in :mod:`rheon.spec`. Set
    ``half_life=float("inf")`` alongside a hard window, or ``session_gap="reset"`` to
    measure each session on its own. Row ``weight`` scales the sums while jump-test
    counts stay scale-invariant; weight-0 rows never enter sums, products, or clocks. A
    null target bridges consecutive products across that row, while a gap past
    ``gap_cap`` or a session boundary decays sums and flushes lag buffers (including the
    Lee-Mykland window). This model's own parameters:

    ``targets``
        One or more return columns (or formula targets) evaluated independently.
        Required. Returns are taken about zero, so a constant mean enters every square
        and product: subtract it first, taken from past rows, where it is not
        negligible.
    ``window_rows``
        Hard window of the latest this many positive-weight rows, replacing decay (at
        least 1). A window of ``W`` returns holds ``W - 1`` adjacent pairs and ``W - 2``
        triples. Fixed size ``16 + 56 * m`` bytes per row for ``m`` targets is checked
        against ``max_state_bytes`` when building the spec. Refused alongside
        ``window_size`` or finite decay. Default ``None``.
    ``window_size``
        Hard window spanning this duration on exact stamps, in clock units (or a
        duration such as ``"30m"`` on a temporal clock; finite and positive). Checked
        live against ``max_state_bytes``. Refused alongside ``window_rows`` or finite
        decay. Default ``None``.
    ``closed``
        Boundary inclusion for ``window_size``: ``"right"`` (default, excludes rows at
        exact age ``window_size``) or ``"both"`` (includes them). Refused without
        ``window_size``.
    ``lm_window_rows``
        Local return count ``K`` (at least 3) for Lee and Mykland's spot volatility
        estimate, averaging the target's prior ``K - 2`` adjacent return products
        regardless of the main window or decay. Counts returns, not clock units, and
        uses ``16 * (K - 2) + 48`` bytes per target. Default ``None`` reads spot
        volatility from the main window or decay.
    ``lm_alpha``
        Family-wise significance level for Lee and Mykland's jump flag, strictly between
        0 and 1. Default ``0.01``.
    ``max_state_bytes``
        Maximum state size per group in bytes, including windows (default ``262144``,
        256 KB; at most the bank's ``max_total_bytes``). Fixed sizes (``8 + 160 * m``
        bytes without a window, plus ``window_rows`` and ``lm_window_rows``) are checked
        at spec creation; ``window_size`` checks live, issuing a readiness warning past
        half and failing before exceeding the cap.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row.
    `docs/OUTPUTS.md#realized
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#realized>`_ lists every
    field's type and null conditions. Every field except ``lm_<t>`` and ``lm_jump_<t>``
    reads strictly prior returns; all fields are null below ``min_weight``:

    ``rv_<t>``
        Per target: realized variance (sum of squared returns).
    ``bv_<t>``
        Per target: bipower variation, robust to jumps and scaled by the finite-sample
        weight ratio.
    ``tv_<t>``
        Per target: tripower variation, robust to jumps.
    ``tq_<t>``
        Per target: tripower quarticity, estimating integrated quarticity.
    ``bns_<t>``
        Per target: Barndorff-Nielsen and Shephard adjusted ratio statistic (standard
        normal without jumps, large and positive with jumps). Null when ``rv`` or ``bv``
        is 0.
    ``lm_<t>``
        Per target: Lee and Mykland statistic for the current return against prior spot
        volatility. Null when the target or spot volatility is 0 or null.
    ``lm_jump_<t>``
        Per target: boolean jump flag at level ``lm_alpha`` using a finite-sample
        Student's t threshold. Null where ``lm_<t>`` is null or ``n <= 1``.
    ``weight_sum``
        Decayed accumulated weight before the current row, or total weight inside the
        hard window.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`).

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``features`` is passed.
    - ``ValueError`` for a hard window alongside finite decay, ``window_rows < 1`` or
      exceeding ``max_state_bytes``, non-positive or non-finite ``window_size``, both
      windows set together, ``closed="both"`` without ``window_size``,
      ``lm_window_rows < 3``, ``lm_alpha`` outside ``(0, 1)``, or ``max_state_bytes`` of
      0 (or dynamic ``window_size`` exceeding ``max_state_bytes`` during ``fit_predict``).

    .. rubric:: Update equation

    For returns ``r_j`` with ``a_j = |r_j|``, normal absolute moments
    ``mu_p = E|Z|^p``, total weight ``W = sum w_j``, pair weight ``PW = sum_{j>=2} w_j``,
    and Kish effective count ``n = (sum w_j)**2 / sum(w_j**2)`` (Barndorff-Nielsen and
    Shephard 2004, 2006; Lee and Mykland 2008):

    .. code-block:: text

        RV  = sum w_j * r_j**2
        BV  = (pi / 2) * (W / PW) * sum_{j>=2} w_j * a_j * a_{j-1}
        TV  = mu_{2/3}**(-3) * sum_{j>=3} w_j * (a_j * a_{j-1} * a_{j-2})**(2/3)
        TQ  = W * mu_{4/3}**(-3) * sum_{j>=3} w_j * (a_j * a_{j-1} * a_{j-2})**(4/3)
        bns = sqrt(n) * (1 - BV / RV) / sqrt(theta * max(1, TQ / BV**2))
              where theta = pi**2 / 4 + pi - 5
        lm  = r_i / sigma_i      (sigma_i**2 = weighted mean of prior a_j * a_{j-1})

    Lee and Mykland's jump flag uses ``c = sqrt(2 / pi)``, ``m`` the Kish count of spot
    volatility products, and Satterthwaite Student's t degrees of freedom ``nu``:

    .. code-block:: text

        C_n     = sqrt(2 * ln n) / c - (ln pi + ln ln n) / (2 * c * sqrt(2 * ln n))
        S_n     = 1 / (c * sqrt(2 * ln n))
        p_n     = 2 * Phi_bar(c * (C_n + S_n * beta*)),   beta* = -ln(-ln(1 - lm_alpha))
        lm_jump = 2 * P(t_nu > c * |lm|) < p_n,           nu = 2 * m / (pi**2 / 4 + pi - 3)

    Online, each sum decays by ``0.5 ** (Δclock / half_life)`` before adding the new
    row's terms in compensated double-double arithmetic.

    .. rubric:: Examples

    This example simulates 2,340 returns with one 12-sigma jump at row 1,000 and prints
    the end-of-day ``bns`` test and flagged row:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        r = 0.0005 * rng.standard_normal(2_340)
        r[1_000] += 0.006
        pl.DataFrame({"r": r}).write_parquet("returns.parquet")

        model = rp.spec.realized("v", targets=["r"], half_life=float("inf"), lm_window_rows=200)
        bank = rp.ModelBank([model])
        out = bank.fit_predict(pl.read_parquet("returns.parquet")).unnest("v")
        print(f"bns over the day: {out['bns_r'][-1]:.1f}")
        print(f"flags: {out['lm_jump_r'].sum()}, at row {out['lm_jump_r'].arg_max()}")

    .. code-block:: text

        bns over the day: 2.0
        flags: 1, at row 1000

    .. rubric:: See also

    - :func:`power_variation`, for composable multipower variations and realized kernels.
    - :func:`rcov`, for noise-robust block realized covariance.
    - :func:`garch`, for parametric conditional variance.

    .. rubric:: Notes

    **Bipower weight-ratio parity.** Because ``BV`` sums one product fewer than there are
    returns, both ``bv_<t>`` and ``bns_<t>`` multiply bipower variation by ``W / PW``
    (``W / (W - 1)`` in an equal-weight window of ``W`` returns, Huang and Tauchen 2005),
    removing the ``+1.28 / sqrt(W)`` upward bias in short windows and early rows while
    approaching 1 after many half-lives. Tripower sums (``tv_<t>``, ``tq_<t>``) carry no
    finite-sample factor, and :func:`power_variation` applies no ``W / PW`` factor to its
    multipower terms (adjust in Polars when comparing directly).

    **Zero returns and irregular gaps.** Every zero return zeroes out two adjacent
    bipower products while leaving realized variance unchanged, biasing ``bv`` downward
    and pushing ``bns`` toward false jump rejections. Represent stale or non-trading
    intervals as ``null`` (or omit unchanged rows) rather than ``0.0``. Uneven sampling
    spans also slightly depress ``bv`` relative to ``rv`` by the geometric-to-arithmetic
    mean ratio of adjacent step lengths.

    **Finite-sample Lee-Mykland calibration.** Replacing the asymptotic normal threshold
    with Student's t of ``nu`` degrees of freedom accounts for estimation error in
    ``sigma_i**2``. Without this adjustment, jump-free 400-return streams triggered false
    flags on 20–25% of runs; with it, false flags match the nominal ``lm_alpha`` rate and
    converge to the asymptotic test as ``m`` grows.

    **Window convention and precision.** A window of ``W`` returns retains a product only
    while all contributing returns remain inside (``W - 1`` pairs and ``W - 2`` triples).
    Compensated sums preserve precision over 23,400-return sessions and subtract exiting
    window terms cleanly.
    """
    model: dict[str, Any] = {"type": "realized"}
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if window_rows is not None:
        model["window_rows"] = window_rows
    if window_size is not None:
        model["window_size"] = window_size
    if closed != "right":
        model["closed"] = closed
    if lm_window_rows is not None:
        model["lm_window_rows"] = lm_window_rows
    if lm_alpha != 0.01:
        model["lm_alpha"] = lm_alpha
    return _common(name, model, targets=targets, features=[], **common)
