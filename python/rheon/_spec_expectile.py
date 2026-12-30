"""The expectile regression's builder, :func:`expectile`: a part of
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
def expectile(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    expectile: float,
    ridge: float | None = None,
    refit_rows: int | None = None,
    refit_span: float | Duration | None = None,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    refit_budget: float | None = None,
    solve_every: float | Duration | None = None,
    max_rows_between_solves: int | None = None,
    standardize: bool = True,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Expectile regression fitted online by iteratively reweighted least squares.

    Use it to model a tail of a target where the magnitude of extreme values
    matters, not only their frequency (for example, the 0.9 expectile of loss or
    latency). Rows above the fit receive squared-error weight ``tau`` and rows
    at or below receive ``1 - tau``, so ``expectile=0.5`` recovers least
    squares. Use :func:`quantile` for an outlier-resistant quantile level, or
    :func:`ewridge` for mean regression with full diagnostics.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``lam``, ``gap_cap``,
    ``min_weight``, ``group``, ``weight``, and diagnostics) are documented in
    :mod:`rheon.spec`. Weight-``0`` rows are predicted without learning,
    advancing the clock, or entering any hard window.

    ``targets``
        Target columns to fit independently.
    ``features``
        Feature columns used for prediction.
    ``expectile``
        Asymmetry level ``tau`` strictly between ``0`` and ``1`` (required). Fit
        multiple levels as separate specs because each level partitions rows
        differently.
    ``ridge``
        Non-negative finite slope penalty ``ridge * W * sum(s_i * beta_i^2)``
        (with intercept unpenalized). Defaults to ``1e-6`` so solves are defined
        from the first row, even with duplicated or constant features; ``0``
        waits for one row per coefficient, and fits exact duplicates as one.
    ``refit_rows``
        Positive-weight learned rows per target buffered for a one-time exact
        IRLS refit before continuing one-pass learning. When both ``refit_rows``
        and ``refit_span`` are omitted (and no hard window is set), an adaptive
        doubling refit runs whenever ``max_state_bytes`` holds at least
        ``2 * k`` rows per target (skipped at ``expectile=0.5``). Set ``0`` to
        disable refitting. Explicit counts are checked against
        ``max_state_bytes`` upfront. Refused beside ``refit_span`` or a hard
        window.
    ``refit_span``
        Clock-span counterpart to ``refit_rows``, in clock units (rows without a
        ``clock``, or a duration on a temporal clock; finite and positive).
        Buffers rows from the first learned row through the first row at least
        ``refit_span`` later (once at least one row per coefficient is seen) and
        checks memory live against ``max_state_bytes``. Refused beside
        ``refit_rows`` or a hard window. Defaults to ``None``.
    ``window_rows``
        Hard window keeping the last ``window_rows`` positive-weight rows and
        refitting exactly on each solve (requires ``half_life=float("inf")`` and
        at least one row per coefficient). Memory is checked upfront against
        ``max_state_bytes``. Refused beside ``window_size``. Defaults to
        ``None``.
    ``window_size``
        Hard window keeping rows within this age in clock units (rows without a
        ``clock``, or a duration on a temporal clock; finite and positive) and
        refitting exactly on each solve (requires ``half_life=float("inf")``).
        Memory is checked live against ``max_state_bytes``. Refused beside
        ``window_rows``. Defaults to ``None``.
    ``closed``
        Boundary inclusion for ``window_size``, matching Polars
        ``rolling_sum_by(closed=)``: ``"right"`` (the default, excluding rows
        at exact age ``window_size``) or ``"both"`` (including them; refused
        without ``window_size``).
    ``refit_budget``
        Total memory cap in MiB across all groups' refit buffers (positive, or
        ``float("inf")`` for unlimited). Defaults to ``320``. Groups whose
        reservation would exceed the cap skip refitting and keep one-pass
        learning (counted in ``bank.summary()``'s ``refit_given_up``).
    ``solve_every``
        Clock interval between solves, in clock units (non-negative; ``0``
        solves every row, ``inf`` never triggers on the clock). Defaults to
        solving on every row. Under a hard window, exact refits run only on
        scheduled solves.
    ``max_rows_between_solves``
        Maximum positive-weight rows between solves (at least ``1``). When both
        ``solve_every`` and ``max_rows_between_solves`` are set, whichever comes
        first triggers a solve. Defaults to ``None``.
    ``standardize``
        Whether ``ridge`` scales by each feature's weighted variance (mean
        square when ``fit_intercept=False``) so shifting or rescaling features
        leaves predictions invariant. Defaults to ``True``. Set ``False`` to
        penalize raw squared slopes ``ridge * W``; at ``expectile=0.5``,
        ``expectile(..., ridge=r)`` matches ``ewridge(..., ridge=2 * r)``.
    ``max_state_bytes``
        Maximum state size per group in bytes (default ``262_144``, 256 KB;
        bounded by the bank's ``max_total_bytes``). Fixed-size buffers are
        checked upfront; ``window_size`` and ``refit_span`` emit a readiness
        warning past half the cap and raise an error past the cap.

    .. rubric:: Output

    One output column named after the spec, containing these fields per row
    (see `docs/OUTPUTS.md#expectile
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#expectile>`_
    for full dtypes and null conditions):

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample expectile prediction and ``y - pred_<t>``. Null
        before the first fit (after row 1 when ``ridge > 0``, or after one row
        per coefficient when ``ridge=0``).
    ``weight_sum``
        Accumulated weight before the row and before its decay (or window weight
        under a hard window).
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`).
    ``coef``
        Flat ``List(Float64)`` of coefficients per target (intercept first when
        ``fit_intercept=True``); null before the first fit.

    Additional fields appear when diagnostic switches are enabled
    (:mod:`rheon.spec`).

    .. rubric:: Raises

    Raises standard spec validation errors (:mod:`rheon.spec`), plus
    ``ValueError`` for ``expectile`` outside ``(0, 1)``, negative or non-finite
    ``ridge``, invalid ``window_rows``/``window_size``/``closed`` combinations
    (including any hard window beside finite ``half_life``, positive
    ``refit_rows``, or ``refit_span``), invalid or conflicting ``refit_rows``
    and ``refit_span``, non-positive ``max_state_bytes`` or ``refit_budget``,
    negative ``solve_every``, ``max_rows_between_solves < 1``, or buffers
    exceeding ``max_state_bytes`` upfront or live.

    .. rubric:: Update equation

    For each row and target, let ``x_tilde = [1, x]`` (or ``x`` without an
    intercept), ``w`` be the row weight, and
    ``lam = 0.5 ** (delta / half_life)``:

    .. code-block:: text

        pred = x_tilde' * beta
        a    = tau if y > pred else 1 - tau     (0.5 before the first fit)
        S    = lam * S + w * a
        G    = G + (w * a / S) * (x_tilde * x_tilde' - G)
        c    = c + (w * a / S) * (x_tilde * y - c)
        W    = lam * W + w
        s    = (1 - w / W) * (s + (w / W) * (x - mu)^2)
        mu   = mu + (w / W) * (x - mu)
        beta = (G + ridge * (W / S) * D)^(-1) * c

    Here ``G`` and ``c`` are per target, and ``D`` places ``s`` on the slope
    diagonals when ``standardize=True`` (or ``1`` when ``standardize=False``)
    and ``0`` on the intercept. At refits and under hard windows, ``beta``
    minimizes ``sum(v * a(r) * r^2) + ridge * V * ||D^(1/2) beta_slopes||^2``
    exactly by iterating weighted least squares until no row changes side.

    .. rubric:: Examples

    Fit the 0.9 expectile on skewed exponential noise without decay:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        x = rng.standard_normal(20_000)
        y = 1.0 + 0.5 * x + rng.exponential(1.0, 20_000)
        pl.DataFrame({"x": x, "y": y}).write_parquet("skewed.parquet")

        fit = rp.spec.expectile(
            "upper", targets=["y"], features=["x"], expectile=0.9, half_life=float("inf")
        )
        bank = rp.ModelBank([fit])
        bank.fit(pl.scan_parquet("skewed.parquet"))
        coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        print(f"intercept {coef['intercept']:.2f}, x {coef['x']:.2f}")

    .. code-block:: text

        intercept 3.03, x 0.51

    .. rubric:: See also

    - :func:`quantile` for an outlier-resistant conditional quantile.
    - :func:`ewridge` for mean regression (equivalent to ``expectile=0.5``).
    - :func:`huber` for an outlier-resistant conditional mean.
    - `docs/how-to/predict-an-expectile.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/predict-an-expectile.md>`_

    .. rubric:: Notes

    **Loss and batch reference.** The asymmetric squared loss
    ``sum(v * a(r) * r^2)`` is strictly convex with curvature bounded between
    ``min(tau, 1 - tau)`` and ``max(tau, 1 - tau)`` times least squares, so
    every step is a weighted least-squares solve needing no smoothing band or
    residual scale. Without decay, the exact fit matches statsmodels
    ``RLM(..., M=MQuantileNorm(tau, LeastSquares()))`` and, for an
    intercept-only fit, ``scipy.stats.expectile``.

    **One-pass approximation and adaptive refit.** One-pass learning classifies
    each row against the preceding fit and never revisits earlier rows' sides.
    At ``tau = 0.5`` it matches decayed least squares to rounding; at
    ``tau = 0.9`` with decay, the gap to the exact decayed fit averaged 0.02 to
    0.4 standard errors over 10 seeds. Without decay, the adaptive doubling
    refit checks at ``max(16, 2 * k)`` rows and doubles until the weighted fit
    satisfies ``n_kish >= 16 * edf`` and ``max_i h_i <= 1/16`` (or at least 95%
    of rows have ``h_i <= 1/32``), or until decay cuts earlier rows below 7.5%
    weight, a fade spread over the rows since the last check rather than one gap
    in the clock, or until ``max_state_bytes`` fills, then rebuilds the running
    sums and frees the buffer. This cuts the 500-row no-decay gap fivefold.

    **Dependent features.** A system whose diagonally scaled condition estimate
    reaches ``3 * k * gamma_{3k+1} * ||H^-1||_1 >= 1`` (``gamma_m = m u / (1 -
    m u)``, ``u = 2^-53``) keeps no digit. It is solved as ``A + eps *
    diag(A)`` for the first ``eps`` of ``1e-12, 1e-9, 1e-6, 1e-3`` inside that
    limit, so an exact duplicate is fitted as one feature. The one pass counts
    each refused system in :meth:`rheon.polars.ModelBank.solve_failures`, a
    window or a refit each fit it withholds. A window or a refit holds its
    rows, and withholds the fit with ``withheld_reason = "ill_conditioned"``
    where the raise costs more than a tenth of a standard error, as
    :func:`ewridge` does. The one-pass sums hold no residual scale, so there a
    raised fit is served only where the sums show no cost at all, as for an
    exact duplicate, and features that are nearly but not exactly dependent
    are withheld whether or not the target needs their difference.

    At ``ridge=0`` the adaptive refit reads the rows' leverages, which
    dependent features do not have, so it never finishes and the one pass
    stands. Its first rows are learned by least squares and weigh up to ``1 /
    (2 * min(tau, 1 - tau))`` times the later ones. Without decay that is slow
    to wash out at a level near 0 or 1: at ``expectile=0.02``, 1,500 rows and
    errors of standard deviation 0.3, a design with an exact duplicate ends
    0.058 from the batch fit where the same design without it ends 0.014 from
    it (root mean square). An explicit ``refit_rows``, or the default
    ``ridge``, gives both designs the same fit.

    **State size, refit budget, and solve cadence.** Per-target running sums
    hold ``k(k + 1) / 2 + 2k + 4`` floats (about 0.4 KB at 5 features), centered
    around running feature means to preserve precision. Each buffered refit row
    takes ``8 * (features + 2)`` bytes per target, reserved from
    ``refit_budget`` on first group arrival and released after refitting or
    group closure (retained while the group stays live if reset rules are
    active). Hard windows store ``8 * (features + targets + 1) + targets`` bytes
    per row (plus 32 bytes for clock stamps under ``window_size``) and
    warm-start exact IRLS in 1 to 2 passes typically (capped at 10). Spacing
    solves with ``solve_every`` reduced 20-feature runtime from 1,814 to 283 ns
    per row (every 25 clock units) and 500-row 5-feature window runtime from
    25,843 to 5,270 ns per row (every 10 units) on an M4 Pro with two threads.
    """
    model: dict[str, Any] = {
        "type": "expectile",
        "expectile": expectile,
        "ridge": ridge,
        "refit_rows": refit_rows,
        "refit_span": refit_span,
        "window_rows": window_rows,
        "window_size": window_size,
        "closed": None if closed == "right" else closed,
        "refit_budget": refit_budget,
        "solve_every": solve_every,
        "max_rows_between_solves": max_rows_between_solves,
        # Written only where it is not the default, as `closed` is.
        "standardize": None if standardize else False,
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=features, **common)
