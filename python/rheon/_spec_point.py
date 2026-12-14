"""The point process's builder, :func:`hawkes`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common
from rheon._spec_words import quoted
from rheon._warnings import RheonWarning, _user_stacklevel

#: A group's state may hold this many bytes unless ``max_state_bytes`` says
#: otherwise: 256 KB.
MAX_STATE_BYTES = 256 * 1024


def _state_bytes(d: int, u: int, window_events: int | None) -> int:
    """The bytes a group's state holds at most, as the model counts them:
    its running sums, plus ``q2`` (one float per node) when unwindowed, or a
    full window's rows with its sum, two clocks and weight."""
    k = d * u
    sums = k + d * (1 + k) + d * (d + 1) // 2 + 2
    extra = d if window_events is None else window_events * (2 + d + k) + k + 3
    return 8 * (sums + extra)


@_checked
def hawkes(
    name: str,
    *,
    targets: TargetList,
    kernel_decays: list[float] | None = None,
    kernel_half_lives: list[float | Duration] | None = None,
    window_events: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Estimate base rates and cross-excitation weights for a self-exciting Hawkes process.

    Use this model on bursty event streams such as trades, alerts, or failures
    where each event temporarily boosts subsequent arrival rates. Each column in
    ``targets`` is a node, and positive values record event marks (``1`` for one
    event, or a count). Use :func:`seqtest` to test whether one stream arrives
    faster than another, or :func:`ew_cov` for correlations of fixed-bin counts.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group`` are documented in :mod:`rheon.spec`. This model
    reads ``targets`` and refuses ``features``. Row ``weight`` acts only as an
    inclusion switch: ``0`` skips learning without advancing clocks, entering
    windows, or adding to ``weight_sum`` (while still reading intensity), and any
    positive weight learns the row's marks unscaled. Set ``gap_cap`` large enough
    not to truncate genuine quiet stretches, because base rates and kernel decays
    run on the capped step.

    ``kernel_decays``
        Positive exponential decay rates ``beta`` in events per clock unit
        (distinct finite values above ``0``). Each kernel
        ``alpha * beta * exp(-beta * t)`` integrates to branching ratio ``alpha``
        with mean memory ``1 / beta``; two or three rates a decade apart cover
        short and long memory. Provide either ``kernel_decays`` or
        ``kernel_half_lives`` (required; refused on temporal clocks where rates
        have no duration form).
    ``kernel_half_lives``
        Kernel half-lives ``ln 2 / beta`` in clock units (numbers, or durations
        such as ``"500ms"`` on a temporal clock; distinct finite values above
        ``0``). Converts to ``beta = ln 2 / half_life`` (per second on temporal
        clocks). Provide either ``kernel_half_lives`` or ``kernel_decays``
        (required).
    ``window_events``
        Optional hard window keeping only the most recent ``window_events`` rows
        that carried an event (integer ``>= 1``, default ``None``). Requires
        ``half_life=float("inf")`` and is refused beside ``window_size``.
    ``window_size``
        Optional hard window in clock units (rows without a clock, or a duration
        such as ``"5m"`` on a temporal clock; finite and above ``0``, default
        ``None``). Fits events inside the trailing ``window_size`` span (or from
        the first row until that span elapses), decided on exact timestamps
        (integer nanoseconds on temporal clocks) and checked dynamically against
        ``max_state_bytes``. Requires ``half_life=float("inf")`` and is refused
        beside ``window_events``.
    ``closed``
        Window boundary rule for ``window_size``, matching Polars'
        ``rolling_sum_by(closed=)``: ``"right"`` (default, ``(T - window_size, T]``)
        or ``"both"`` (``[T - window_size, T]``). Refused without ``window_size``
        when set to ``"both"``, and ``"left"`` / ``"none"`` are always refused.
    ``max_state_bytes``
        Maximum state bytes per group including any window ring (default
        ``262_144``, at most ``max_total_bytes``; must exceed ``0``). Under
        ``window_events``, validated upfront with a :class:`rheon.RheonWarning`
        past half the cap; under ``window_size``, checked dynamically as rows
        arrive, warning once past half and raising before exceeding the cap.

    .. rubric:: Output

    One output column, named after the spec, holding a record of these fields.
    Non-positive or null target values carry no event, so rows can serve as plain
    clock ticks. Intensities are read before the row's own events from prior
    history, in events per clock unit (per second on temporal clocks, while
    branching ratios ``alpha`` are dimensionless). See `docs/OUTPUTS.md#hawkes
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hawkes>`_ for
    types and null rules:

    ``intensity_<t>``
        Pre-row expected intensity ``max(theta' * phi, 0)`` for each target node.
        Null for nodes with zero events in scope (struck from the linear system),
        while below ``min_weight``, when the system is unidentified, or while the
        noise gate withholds the fit.
    ``weight_sum``
        Accumulated weight before this row and before its decay; under a window,
        the weight of event rows inside the window before this row's eviction.
    ``settled_frac``
        Progress toward steady state under decay before this row; null when
        nothing decays.
    ``withheld_reason``
        Null when active; shared gate reasons (:mod:`rheon.spec`) including
        ``below_min_weight``, ``above_max_error_inflation``, or
        ``not_identified``.
    ``coef``
        Post-row parameters per target ``i`` (:func:`coef_index`): base rate
        ``mu`` followed by ``alpha_<j>_beta<beta>`` (or ``alpha_<j>_h<hl>`` under
        ``kernel_half_lives``) for each source node ``j`` and kernel. Negative
        ``alpha`` values represent inhibition; struck nodes report null
        cross-terms.

    .. rubric:: Raises

    Raises ``TypeError`` if ``features`` is passed, and ``ValueError`` for:

    - neither or both of ``kernel_decays`` and ``kernel_half_lives`` provided;
    - empty, non-positive, non-finite, or duplicate kernels, or ``kernel_decays``
      on a temporal clock;
    - ``half_life`` whose forgetting rate ``ln 2 / half_life`` lies within 0.1%
      of any decay or pairwise sum of decays, or overflows floating-point bounds
      alongside kernel sums or products;
    - ``window_events < 1``, non-positive ``window_size``, both windows set, or
      either window beside a finite ``half_life``;
    - ``closed`` other than ``"right"`` or ``"both"``, or ``closed="both"``
      without ``window_size``;
    - ``max_state_bytes == 0``, or upfront state exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    With intensity ``lambda_i(t) = mu_i + sum_j sum_u alpha_iju * R_ju(t)``,
    excitation ``R_ju(t) = sum beta_u * m_k * exp(-beta_u * (t - t_k))``, feature
    vector ``phi = (1, R)``, and forgetting rate ``gamma = ln 2 / half_life``,
    the fit minimizes the decayed least-squares contrast
    ``sum_i integral w * lambda_i^2 dt - 2 * integral w * lambda_i dN_i`` via
    ``theta_i = G^-1 * b_i``. Over clock step ``d`` with ``f = exp(-gamma * d)``:

    .. code-block:: text

        R_ju <- exp(-beta_u * d) * R_ju     b <- f * b     Q <- f * Q
        G_00 <- f * G_00 + (1 - f) / gamma                 (+ d when gamma = 0)

        for each node j with event mark m_j (using pre-event R):
        b_j  <- b_j + m_j * phi     Q_jl <- Q_jl + m_j * m_l     R_ju <- R_ju + m_j * beta_u

    At each read, with ``j(a)`` the source node of kernel term ``a``:

    .. code-block:: text

        G_0a = (beta_a * b_{j(a)}[0] - R_a) / (beta_a - gamma)
        G_ab = (
            beta_a * b_{j(a)}[b] + beta_b * b_{j(b)}[a]
            + beta_a * beta_b * Q_{j(a),j(b)} - R_a * R_b
        ) / (beta_a + beta_b - gamma)

    .. rubric:: Examples

    Simulate a single-node Hawkes process (``mu = 0.5``, ``alpha = 0.6``,
    ``beta = 2.0``) by Ogata thinning and recover the parameters online:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        t, excite, times = 0.0, 0.0, []
        while t < 5_000.0:
            bound = 0.5 + excite
            step = rng.exponential(1 / bound)
            excite *= np.exp(-2.0 * step)
            t += step
            if rng.uniform() * bound <= 0.5 + excite:
                times.append(t)
                excite += 0.6 * 2.0
        events = pl.DataFrame({"t": times, "event": 1.0})
        events.write_parquet("events.parquet")

        model = rp.spec.hawkes(
            "h", targets=["event"], kernel_decays=[2.0], clock="t", half_life=float("inf"),
            gap_cap=1e9,
        )
        bank = rp.ModelBank([model])
        bank.fit(pl.scan_parquet("events.parquet"))
        coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        print(f"mu: true 0.50, found {coef['mu']:.2f}")
        print(f"alpha: true 0.60, found {coef['alpha_event_beta2']:.2f}")

    .. code-block:: text

        mu: true 0.50, found 0.51
        alpha: true 0.60, found 0.59

    .. rubric:: See also

    - :func:`seqtest`, anytime-valid test comparing event streams or signs.
    - :func:`ew_cov`, correlations of counts across fixed time bins.
    - `docs/REGIMES.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/REGIMES.md>`_,
      regime and point-process documentation.

    .. rubric:: Notes

    **Noise gate and Q_2-tracked effective event count.** Under the default
    ``error_inflation_form="bound"``, each node checks
    ``sqrt(1 + p / (n - p - 1))`` (infinite until ``n > p + 1``) against
    ``max_error_inflation`` (default ``sqrt(2)``), where ``p = 1 + D' * U`` is
    the node's active parameter count and ``n`` is its effective event count.
    Without decay or under a hard window, ``n = (sum m)^2 / sum m^2`` is Kish's
    mark-weighted effective event count (equal to event count at unit marks).
    Under exponential decay (``gamma = ln 2 / half_life``), the model tracks
    ``Q_2 = sum w^2 m^2`` alongside ``b_0 = sum w m`` and ``Q = sum w m^2`` and
    sets ``n = min(b_0^2 / Q_2, (2 / (2 - gamma * G_00)) * b_0^2 / Q)``. That
    matches Kish's effective count in steady state, never overstates bursts
    following quiet stretches, and decays toward zero during silence. Setting
    ``error_inflation_form="in_sample"`` checks ``sqrt(1 + p / n)`` with
    ``n = b_0^2 / Q``.

    **Why the solve is exact and compact.** Because intensity is linear in
    ``theta``, the contrast is quadratic, and integrating ``R_a * R_b`` by parts
    reconstructs ``G`` from ``R``, ``b``, and ``Q`` without storing ``G``. This
    minimizes the same contrast as ``tick``'s ``ModelHawkesSumExpKernLeastSq``
    (up to dividing by event count), matching its minimizer within ``~1e-12``.
    Unwindowed state uses ``8 * (k + D * (1 + k) + D * (D + 1) / 2 + 2)`` bytes
    plus ``8 * D`` bytes for ``Q_2`` when decaying under the bound gate
    (``k = D * U``).

    **Simultaneous events and gap_cap distortion.** Events on one row excite
    later rows (even at the same timestamp) but never each other (matching
    ``t_k < t``). Truncating genuine quiet gaps with a small ``gap_cap`` biases
    base rates upward (for a Poisson stream, ``mu`` reads
    ``mu / (1 - exp(-mu * cap))``; on the example process, ``gap_cap=2`` lifted
    ``mu`` from ``0.50`` to ``0.85``).

    **Exact window eviction.** Hard windows store ``8 * (2 + D + k)`` bytes per
    event row (plus 32 bytes for exact stamps under ``window_size``). Dropping
    an old row reverses its exact contribution using two-block excitation sums
    that rebuild cleanly on block turnover (or after huge exiting marks) to avoid
    exponential rescaling and cancellation drift.
    """
    # `kernel_decays` is always written, null beside `kernel_half_lives`, as
    # the Rust spec writes it.
    model: dict[str, Any] = {"type": "hawkes", "kernel_decays": kernel_decays}
    if kernel_half_lives is not None:
        model["kernel_half_lives"] = kernel_half_lives
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if window_events is not None:
        model["window_events"] = window_events
    if window_size is not None:
        model["window_size"] = window_size
    if closed != "right":
        model["closed"] = closed
    # The spec's own checks first, so a spec refused for another reason is
    # not warned of first (review 2026-11-23, PY-4).
    spec = _common(name, model, targets=targets, features=[], **common)
    _msb = common.get("max_state_bytes")
    cap = MAX_STATE_BYTES if _msb is None else _msb
    kernels = kernel_decays if kernel_decays is not None else kernel_half_lives
    if isinstance(kernels, list) and isinstance(window_events, int) and cap > 0:
        need = _state_bytes(len(targets), len(kernels), window_events)
        if cap // 2 < need <= cap:
            warnings.warn(
                RheonWarning(
                    f"spec {quoted(name)}: hawkes will hold {need} bytes in each group, past "
                    f"half of max_state_bytes ({cap}): its window keeps {window_events} rows. "
                    "Lower window_events, or raise max_state_bytes to keep this warning quiet."
                ),
                stacklevel=_user_stacklevel(),
            )
    return spec
