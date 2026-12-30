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
    """Censored regression: a linear fit to a target seen through limits.

    Use it when a target is recorded only up to a limit (spending that is
    zero for those who buy nothing, a measurement below a detection limit, a
    demand capped by the stock on hand, a test score at its ceiling), or
    only as a band holding it: interval regression, Stata's ``intreg``, R's
    ``survreg`` on ``Surv(lo, hi, type = "interval2")``. Each
    target is a normal latent value ``x'beta + sigma * eps``, known only to
    lie at or past a limit where it reaches one, so a least-squares fit
    (:func:`ewridge`) is pulled toward the limit, and this fit, Tobin's, is
    not. Its likelihood is maximized in one pass, in Olsen's
    parametrization, where it is concave. ``pred`` is the target's own mean
    as recorded, so it compares like for like with any regression's.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``half_life``, ``min_weight`` and residual diagnostics live in
    :mod:`rheon.spec`. Without ``half_life`` or ``lam`` every learned row
    counts equally, as in a batch Tobit fit; with one, a row's weight decays
    with its age on the clock, so the fit follows a relation that changes.
    Zero-weight rows predict without learning, and a null target skips
    learning for that target alone. ``min_weight`` defaults to ``0`` and
    ``max_error_inflation`` to ``sqrt(2)``: a fit is served while its own
    estimation error inflates the row's by less than that (see the notes).

    ``targets``
        One or more numeric target columns, each fitted on its own, or
        brackets, ``rp.target(lower_bound="lo", upper_bound="hi",
        name="income")``: a value known only to lie between the two columns'
        values, a null, NaN or infinite end open on its side, equal ends the
        value itself (see the notes).
    ``features``
        One or more numeric feature columns.
    ``left``
        The lower limit, a finite number. With no limit of either kind
        given and every target a plain column, ``0``, the limit of R's
        ``AER::tobit``; otherwise ``None``, no lower limit unless
        ``left_column`` gives one.
    ``right``
        The upper limit, a finite number above ``left``. Default ``None``.
    ``left_column``
        A column of each row's lower limit, in place of ``left``, read as a
        feature is: a null skips the row. Default ``None``.
    ``right_column``
        A column of each row's upper limit, in place of ``right``, read as
        a feature is. Default ``None``. A row whose limits are not ordered
        (lower at or above upper) has no censored mean, so its prediction is
        withheld (``"outside_link_range"``), and it teaches nothing.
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
        Per target: the mean of the target as it is recorded, ``E[y | x]``,
        the latent value clamped to the limits, and ``y - pred_<t>`` when the
        target is present (for a bracket, where its ends, held to the
        limits, meet).
    ``latent_mean_<t>``
        The latent value's mean, ``x'beta + o``, before the limits.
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
        its likelihood has no maximum the passes reach,
        ``"above_max_error_inflation"`` while the fit's error
        inflates the row's past ``max_error_inflation``, and
        ``"outside_link_range"`` on a row whose limits cross.
    ``coef``
        Per target, after the row: the intercept first when enabled, one
        slope a feature, then ``sigma``, the latent noise's standard
        deviation (see :func:`coef_index`). Null until the start takes a
        fit.

    Optional residual diagnostics add their fields as documented in
    :mod:`rheon.spec`. ``sigma_<t>`` is the fit's own ``sigma`` before the
    row, and ``zscore_<t>`` is ``(y - latent_mean_<t>) / sigma`` on a row
    whose target is between its limits, under the model a standard normal
    cut at the limits' own z-scores, and null on a row at a limit. The
    checks of a constant, normal residual (``emit_calibration``,
    ``emit_breaks``, ``emit_specification``, ``emit_tails``, ``emit_white``,
    ``emit_arch_lm``) are refused: about the censored mean the residual is a
    point mass at the limit beside a cut normal, whose variance and shape
    move with the chance of censoring.

    .. rubric:: Raises

    ``ValueError``
        For ``left`` beside ``left_column`` or ``right`` beside
        ``right_column``; a limit that is not finite; ``left`` at or above
        ``right``; a plain target beside a bracket with no limit given; or a
        ``max_state_bytes`` with no room for the start's first fit.

    .. rubric:: Update equation

    With ``z = [1, x]``, ``o`` the row's offset (``0`` without one),
    ``gamma = beta / sigma``, ``theta = 1 / sigma``, ``psi = (gamma, theta)``,
    ``t`` the target (between the limits) or the limit it is at (censored)
    less ``o``, ``e = theta * t - z' gamma``, ``w_t = (z, -t)``,
    ``lambda(a) = phi(a) / Phi(a)`` and ``lam = 0.5 ** (delta / half_life)``:

    .. code-block:: text

        exact:  l = ln theta - (w_t' psi)^2 / 2                 c = 1
        left:   l = ln Phi(e)     s = -lambda(e) w_t            c = lambda(e) (e + lambda(e))
        right:  l = ln Phi(-e)    s = lambda(-e) w_t            c = lambda(-e) (lambda(-e) - e)

        G   = lam * G   + w * c * w_t w_t'                      every row
        h   = lam * h   + w * (s + c * w_t w_t' psi)            censored rows, s, c at psi
        n_e = lam * n_e + w                                     exact rows
        a = G^(-1) h,  b = G^(-1) e_theta
        theta = (a_theta + sqrt(a_theta^2 + 4 n_e b_theta)) / 2,  psi = a + (n_e / theta) b

        latent_mean = mu = z' gamma / theta + o,   sigma = 1 / theta
        pred        = mu + sigma * g((L - mu) / sigma) - sigma * g((mu - U) / sigma)
        p_censored  = Phi((L - mu) / sigma) + Phi((mu - U) / sigma)
        g(a) = a Phi(a) + phi(a)

    A side without a limit adds nothing. Each row's log-likelihood is
    concave in ``psi``, so the likelihood of any rows has at most one
    maximum. An exact row's is held exactly by the sums; a censored row's is
    its second-order expansion at the fit before it, and ``psi`` is the
    maximum of ``h' psi - psi' G psi / 2 + n_e ln theta``, the root above.
    With no censored row it is the decayed least-squares fit.

    .. rubric:: Examples

    Spending of zero for most, recovered without the pull toward the limit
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

    **Start buffer and identification gate.** Each target buffers initial rows
    and fits the concave Olsen likelihood by Newton's method until the
    information matrix is positive definite and the Newton decrement reaches
    machine precision, then refits at each doubling of rows until every row's
    leverage is at most ``1/16``, Kish's count reaches at least ``16`` rows per
    parameter, and the one-pass replay agrees within ``0.25`` SE (or prior
    refit rows fade under decay). If ``max_state_bytes`` fills first, the
    oldest quarter is frozen into quadratic sums and counted in
    :meth:`ModelBank.summary <rheon.polars.ModelBank.summary>`'s
    ``refit_at_room``.

    Predictions are served when
    ``sqrt(1 + max(q / (n_g - q - 1), 2 R_Tobit)) <= max_error_inflation``
    (pass ``max_error_inflation=float("inf")`` to disable). Here
    ``n_g = min(W^2 / Q, theta^2 piv_p^2 / (2 u))`` is the Fisher-equivalent
    sample count for ``sigma`` (``W = sum v``, ``Q = sum v^2``, ``u = Q / W``,
    ``piv_p^2`` the Schur complement of ``theta`` in
    ``I = G + (n_e / theta^2) e_theta e_theta'``, infinite when
    ``n_g <= q + 1``), and ``2 R_Tobit`` is twice the expected predictive Tobit
    KL divergence under the exact ``2 x 2`` covariance of
    ``(z' gamma, ln theta)`` (reported as ``sqrt(1 + 2 R_Tobit)`` when
    ``emit_error_inflation=True``). On all-exact streams this reduces to
    :func:`ewridge`'s ``sqrt(2)`` rule. Under fixed limits, rows sitting at a
    limit carry no scale information, so all-censored streams stay
    ``not_identified`` (or close under decay once prior exact rows fade); under
    varying ``left_column`` / ``right_column`` or brackets, limit spread
    identifies ``sigma`` directly in ``piv_p``. A ``half_life`` too short for
    ``n_g`` to clear ``2 q + 1`` stays withheld unless ``max_error_inflation``
    is raised.

    **A target or a feature far from 0.** Each target keeps its sums about
    references near its own rows: a level ``r_x`` a feature, one for the
    target, ``r_t``, and a line ``b`` the target is read about,

    ::

        x_c = x - r_x          t_c = (t - r_t) - b' x_c
        beta = b + gamma_c / theta
        beta_0 = r_t + gamma_0c / theta - beta' r_x

    which changes no likelihood, only the size of the numbers summed. All are
    0 until a test passes: a column whose mean in the sums is more than 16 of
    its spreads from its reference moves the reference there, and a target
    whose features leave under ``1/257`` of its sum of squares moves its line
    to its least squares on them. Without an intercept only the line is kept.
    So neither a level nor a tick costs ``sigma`` its digits: a million rows
    on a tick of 0.25 at a level of 50,000, with a ``sigma`` of 5, give the
    fit of the same rows at 0 within 1e-10 of a standard error. ``coef`` is
    in the columns' own units, so its intercept is as large as the level and
    keeps a double's 16 digits of that; ``latent_mean`` and ``pred`` do not
    go through it.

    The start still refuses, as ``not_identified``, rows that its features
    explain almost wholly, since it cannot tell them from rows exactly on a
    line, which have no fit. What it takes falls with the share censored. With
    one feature, ten streams of 3,000 rows each all started where the target
    ran along it by 10,000 times ``sigma`` a spread of the feature with no row
    censored, by 6,000 with half, 3,000 with 90%, 1,000 with 97% and 500 with
    99%. Close to that limit a start also comes later: with 90% censored, after
    80 rows at 3,000 and after 11 with no such line, at the median. Without an
    intercept a level far from 0 is such a line. Subtract the known part of the
    target and its limits, or give it as ``offset``.

    **Conformal intervals and marginal coverage.** Conformal interval bounds
    (``lo``, ``hi``), realized ``coverage``, and interval scores (``width``,
    ``winkler``) are clamped or scored against the row's finite censoring
    limits ``[L, U]`` so an interval never extends past a limit where no
    recorded target can lie. Because every recorded target lies in ``[L, U]``,
    clamping preserves marginal coverage while tightening width near the
    limits; ``conformal`` covers its target share over the stream as a whole
    rather than conditional on each row's censoring chance.

    **Brackets.** A bracket's row in ``[a, b]``, both ends finite and
    apart, has ``l = ln(Phi(e_b) - Phi(e_a))``, ``e_a = theta * a - z'
    gamma`` and ``e_b`` likewise, concave in ``psi``; its score ``g_a w_a +
    g_b w_b`` and information ``c_a w_a w_a' + c_b w_b w_b' + c_ab (w_a w_b'
    + w_b w_a')``, ``w_a = (z, -a)``, join the sums as a censored row's do.
    One end open is a row at a limit, at its own end. The limits describe
    how a value is recorded and the bracket what is known of it, so each
    end is clamped into the limits and an end that lands on one is open
    there; ``[y, y]`` is the plain target ``y`` to the bit. A bracket whose
    lower end is above its upper teaches nothing (``check()`` counts it).
    ``pred`` and ``p_censored`` are of the spec's limits, since a bracket is
    known only with the target: with no limit ``pred`` is ``latent_mean``
    and ``p_censored`` is 0. ``zscore`` is written on a row whose ends meet
    strictly between the limits. Because the gate reads ``sigma``'s scale
    information directly through ``n_g``, bracket-only streams open and
    serve under the default gate once the brackets identify the fit.

    **Approximate.** The one-pass fit follows the maximum of the decayed
    likelihood, each censored row's expansion read at the fit before it; it
    is not the batch maximum to the bit.

    **State size.** With ``q`` the coefficients (the intercept included)
    and ``sigma``, each target keeps ``psi`` and the censored rows' score
    sums (``q`` numbers each), the packed sums ``G`` (``q (q + 1) / 2``),
    the frozen sums of the same sizes and 27 counts: ``8 * (q (q + 1) + 3 q
    + 27)`` bytes, and 32 bytes beside the targets. While its start
    buffers, it holds ``8 * (p + 3)`` bytes a row and target, ``p`` the
    features (``8 * (p + 4)`` where a target is a bracket), at most
    ``max_state_bytes`` in all.
    """
    # A bracket carries its own censoring, so no limit is implied beside one.
    plain = not any(isinstance(t, dict) and "lower_bound" in t for t in targets)
    no_limit = left is None and right is None and left_column is None and right_column is None
    if no_limit and plain:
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
