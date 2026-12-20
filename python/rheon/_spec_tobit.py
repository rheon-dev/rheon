"""The censored regression builder, :func:`tobit`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the
repository's file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common

_SKIPPED_WHEN_ABSENT["tobit"] = frozenset(
    {"left", "right", "left_column", "right_column", "offset", "max_state_bytes"}
)


@_checked
def tobit(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    left: float | None = None,
    right: float | None = None,
    left_column: str | None = None,
    right_column: str | None = None,
    offset: str | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Censored (Tobit) regression: a linear fit to a target seen through limits.

    Use it when a target is recorded only up to a limit: spending that is
    zero for those who buy nothing, a measurement below a detection limit, a
    demand capped by the stock on hand, a test score at its ceiling. Each
    target is a normal latent value ``x'beta + sigma * eps``; a value at or
    below the lower limit is known only to be there, and one at or above the
    upper limit likewise. A least-squares fit (:func:`ewridge`) of such a
    target is pulled towards the limit; this fit is not. The likelihood is
    maximised by Newton's method, one step a row, in Olsen's
    parametrisation, where it is concave.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``half_life``, ``min_weight`` and residual diagnostics live in
    :mod:`rheon.spec`. Without ``half_life`` or ``lam`` every learned row
    counts equally, as in a batch Tobit fit; with one, a row's weight decays
    with its age on the clock, so the fit follows a relation that changes.
    Zero-weight rows predict without learning, and a null target skips
    learning for that target alone.

    ``targets``
        One or more numeric target columns, each fitted on its own.
    ``features``
        One or more numeric feature columns.
    ``left``
        The lower limit, a finite number. With no limit of either kind
        given, ``0``, the limit of R's ``AER::tobit``; otherwise ``None``,
        no lower limit unless ``left_column`` gives one.
    ``right``
        The upper limit, a finite number above ``left``. Default ``None``.
    ``left_column``
        A column of each row's lower limit, in place of ``left``, read as a
        feature is: a null skips the row. Default ``None``.
    ``right_column``
        A column of each row's upper limit, in place of ``right``, read as
        a feature is. Default ``None``. A row whose limits are not ordered
        (lower at or above upper) is predicted and teaches nothing.
    ``offset``
        A column added to each row's latent mean with its coefficient held
        at ``1``, read as a feature is. The limits stay on the target's
        scale. Default ``None``.
    ``max_state_bytes``
        Maximum state bytes per group, the start's buffer included, at most
        the bank's ``max_total_bytes``. Default ``262144`` (256 KiB).

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#tobit
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#tobit>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: the latent mean ``x'beta + o`` and ``y - pred_<t>`` when
        the target is present.
    ``censored_mean_<t>``
        The mean of the target as it is recorded, ``E[y | x]``, the latent
        value clamped to the limits.
    ``p_censored_<t>``
        The chance the target is recorded at a limit.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason predictions were withheld, or null when served:
        ``"below_warm_rows"`` before the start's first try, ``"not_identified"``
        while its rows do not determine the fit, ``"not_converged"`` while
        its likelihood has no maximum the passes reach, and
        ``"above_max_state_bytes"`` once its buffer dropped rows with no
        fit taken.
    ``coef``
        Per target, after the row: the intercept first when enabled, one
        slope a feature, then ``sigma``, the latent noise's standard
        deviation (see :func:`coef_index`). Null until the start takes a
        fit.

    Optional residual diagnostics add their fields as documented in
    :mod:`rheon.spec`.

    .. rubric:: Raises

    ``ValueError``
        For ``left`` beside ``left_column`` or ``right`` beside
        ``right_column``; a limit that is not finite; ``left`` at or above
        ``right``; or a ``max_state_bytes`` with no room for the start's
        first fit.

    .. rubric:: Update equation

    With ``z = [1, x]``, ``o`` the row's offset (``0`` without one),
    ``gamma = beta / sigma``, ``theta = 1 / sigma``, ``psi = (gamma, theta)``,
    ``t`` the target (between the limits) or the limit it is at (censored)
    less ``o``, ``e = theta * t - z' gamma``, ``w_t = (z, -t)``,
    ``lambda(a) = phi(a) / Phi(a)`` and ``lam = 0.5 ** (delta / half_life)``:

    .. code-block:: text

        exact:  l = ln theta - e^2 / 2       s = e w_t + (0, 1/theta)
                                             I = w_t w_t' + diag(0, 1/theta^2)
        left:   l = ln Phi(e)                s = -lambda(e) w_t
                                             I = lambda(e) (e + lambda(e)) w_t w_t'
        right:  l = ln Phi(-e)               s = lambda(-e) w_t
                                             I = lambda(-e) (lambda(-e) - e) w_t w_t'
        G   = lam * G + w * I(psi)
        psi = psi + G^(-1) * w * s(psi)        (theta held above theta / 2)

        pred          = mu = z' gamma / theta + o,   sigma = 1 / theta
        censored_mean = mu + sigma * g((L - mu) / sigma) - sigma * g((mu - U) / sigma)
        p_censored    = Phi((L - mu) / sigma) + Phi((mu - U) / sigma)
        g(a) = a Phi(a) + phi(a)

    A side without a limit adds nothing. Each row's log-likelihood is
    concave in ``psi``, so the likelihood of any rows has at most one
    maximum.

    .. rubric:: Examples

    Spending of zero for most, recovered without the pull towards the limit
    a least-squares fit has:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        n = 20_000
        x = rng.standard_normal(n)
        y = np.maximum(0.0, -0.5 + 1.0 * x + 1.0 * rng.standard_normal(n))
        pl.DataFrame({"x": x, "y": y}).write_parquet("spend.parquet")

        fit = rp.spec.tobit("spend", targets=["y"], features=["x"], half_life=float("inf"))
        bank = rp.ModelBank([fit])
        bank.fit(pl.scan_parquet("spend.parquet"))
        coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        print("true: intercept -0.50, x 1.00, sigma 1.00")
        print(
            f"found: intercept {coef['intercept']:.2f}, x {coef['x']:.2f},"
            f" sigma {coef['sigma']:.2f}"
        )

    .. code-block:: text

        true: intercept -0.50, x 1.00, sigma 1.00
        found: intercept -0.50, x 1.00, sigma 1.00

    .. rubric:: See also

    - :func:`ewridge` for a target recorded without limits.
    - :func:`glm` for counts, amounts and probabilities.
    - :func:`quantile` for a quantile, which a limit below it does not move.

    .. rubric:: Notes

    **The start.** A target predicts nothing until its rows identify and fit
    the likelihood: they are buffered and fitted to convergence by Newton's
    method, the fit taken where the information has a Cholesky factor and the
    Newton decrement is at the rounding floor. No count of rows gates it. The
    buffer is then refitted at each doubling of its rows until the rows
    determine the fit (every row's leverage at most ``1/16``, sixteen rows a
    parameter) and the one-row-at-a-time fit run since the last refit is
    within a quarter of a standard error of the refit, or, under a decay,
    until the rows of the last refit have faded. A buffer that fills its
    room freezes its oldest quarter into the sums that stand for those rows'
    likelihood at the fit, and goes on.

    **Approximate.** The one-pass fit follows the maximum of the decayed
    likelihood, each row's curvature read at the fit before it; it is not
    the batch maximum to the bit.

    **State size.** With ``q`` the coefficients (the intercept included)
    and ``sigma``, each target keeps ``psi`` (``q`` numbers), the packed
    information (``q (q + 1) / 2``), the frozen sums of the same sizes and 16
    counts: ``8 * (q (q + 1) + 2 q + 16)`` bytes. While its start buffers it
    holds ``8 * (p + 3)`` bytes a row, ``p`` the features, at most
    ``max_state_bytes`` in all.
    """
    if left is None and right is None and left_column is None and right_column is None:
        left = 0.0
    model: dict[str, Any] = {
        "type": "tobit",
        "left": left,
        "right": right,
        "left_column": left_column,
        "right_column": right_column,
        "offset": offset,
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
