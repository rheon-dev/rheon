"""The factorization machine builder, :func:`fm`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the
repository's file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common

_SKIPPED_WHEN_ABSENT["fm"] = frozenset(
    {
        "loss",
        "n_factors",
        "learning_rate",
        "schedule",
        "power",
        "latent_rate",
        "l2",
        "l2_latent",
        "init_scale",
        "seed",
        "fields",
        "max_state_bytes",
    }
)


@_checked
def fm(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    loss: Literal["squared", "logistic"] = "squared",
    n_factors: int = 10,
    learning_rate: float = 1.0,
    schedule: Literal["inv_scaling", "constant"] = "inv_scaling",
    power: float | None = None,
    latent_rate: float = 8.0,
    l2: float = 0.0,
    l2_latent: float = 0.0,
    init_scale: float = 0.01,
    seed: int = 0,
    fields: list[str] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Factorization machine: a linear fit plus a weight for every pair of features.

    Use it when a target depends on products of features, as a rating
    depends on a user and an item, and the pairs are too many to fit a weight
    each: a pair's weight is ``<v_i, v_j>``, so ``p`` features cost
    ``p * n_factors`` latents for all ``p (p - 1) / 2`` pairs, and a pair seen
    rarely borrows strength from the others each of its features joins.
    ``fields`` gives the field-aware form, one latent vector a feature for
    each field it meets. The model standardizes the features itself and sizes
    each step to the target's spread, so the settings below mean the same in
    any units. :func:`sgd` fits a linear model by the same kind of step,
    :func:`krls` a smooth function.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``half_life``, ``min_weight`` and residual diagnostics live in
    :mod:`rheon.spec`. Zero-weight rows predict without learning, and a null
    target skips learning for that target alone; the features' means and
    spreads learn its row.

    ``targets``
        One or more numeric target columns, each fitted with its own machine;
        0/1 labels under ``loss = "logistic"``.
    ``features``
        One or more numeric feature columns.
    ``loss``
        ``"squared"`` (default) fits the target; ``"logistic"`` fits a
        probability to a 0/1 target, a value outside ``[0, 1]`` taken as the
        nearer of the two.
    ``n_factors``
        The latent vectors' length ``k``, an integer at least ``1``. Default
        ``10``.
    ``learning_rate``
        The rate's numerator, finite and above ``0``. Default ``1``: with
        ``power`` at ``1`` the rate is then the weight a decayed mean gives a
        new row, so the linear part's memory is ``half_life``'s. Lower it
        (``0.5``) for a smoother fit of a noisy target.
    ``schedule``
        ``"inv_scaling"`` (default) lowers the rate as weight accumulates;
        ``"constant"`` holds it at ``learning_rate``, which then wants a value
        such as ``0.01``.
    ``power``
        ``"inv_scaling"``'s power, finite and at least ``0``. Default ``1``;
        refused under ``"constant"``.
    ``latent_rate``
        Step-size multiplier for the latent vectors relative to the linear
        weights, finite and above ``0`` (default ``8.0``). Gives pairwise
        latents roughly ``latent_rate`` times shorter memory than ``half_life``
        so they ramp up quickly from ``init_scale`` and track drifting
        interactions. Lower it toward ``1.0`` when interactions are stationary
        under a short ``half_life`` to reduce variance.
    ``l2``
        Ridge on each linear weight times its feature's standard deviation,
        at least ``0``; the intercept takes none. Default ``0``.
    ``l2_latent``
        Ridge on the latents in the target's standard deviations, at least
        ``0``. Default ``0``.
    ``init_scale``
        The pairs' share of the score at the start, in the target's standard
        deviations; finite and above ``0``, since at ``0`` every latent's
        gradient would be ``0`` for ever. Default ``0.01``.
    ``seed``
        The seed of the initial latents' draws. Each group draws its own from
        the seed, the spec's name and the group's key, so a run is the same
        whatever its chunks. A feature's draws go by its place in
        ``features``: another order is another start. Default ``0``.
    ``fields``
        ``None`` (default) for the plain machine, or one field label for each
        feature, in the features' order, for the field-aware machine. Every
        label names a field; a field may hold one feature or many.
    ``max_state_bytes``
        Maximum state bytes per group, at most the bank's
        ``max_total_bytes``. Default ``262144`` (256 KiB). The state's size is
        fixed by the settings (see Notes), so a machine larger than the cap
        is refused when it is built.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#fm
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#fm>`_ for
    types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: the pre-row prediction (a probability under
        ``"logistic"``) and ``y - pred_<t>`` when the target is present.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason predictions were withheld, or null when served.
    ``coef``
        Per target, the linear part after the row in the features' own units:
        the intercept first when enabled, then one weight a feature, its
        effect where every other feature is ``0`` (see :func:`coef_index`).
        The pairs' weights are in the latents, which ``coef`` does not carry.

    Optional residual diagnostics add their fields as documented in
    :mod:`rheon.spec`.

    .. rubric:: Raises

    ``ValueError``
        For an unknown ``loss`` or ``schedule``; ``n_factors`` below ``1``;
        ``learning_rate``, ``latent_rate`` or ``init_scale`` not above ``0``;
        ``l2``, ``l2_latent`` or ``power`` below ``0``; ``power`` beside a
        schedule other than ``"inv_scaling"``; ``fields`` of a length other
        than the features'; a state larger than ``max_state_bytes``; or a
        formula target under ``"logistic"``.

    .. rubric:: Update equation

    For row ``x`` (``p`` features) of weight ``w`` with target ``y``, each
    target's machine has the intercept ``w_0``, the weights ``w_i`` and the
    latents ``v_{i,f}`` of length ``k``, one for each field ``f`` (the plain
    machine is the one of a single field), with ``f_i`` the field of feature
    ``i``:

    .. code-block:: text

        a_i  = x_i - c_i                      c_i a center near the mean m_i
        eta  = w_0 + sum_i w_i a_i + s_0 sum_{i<j} <v_{i,f_j}, v_{j,f_i}> a_i a_j
        pred = eta (squared), sigmoid(eta) (logistic)
        e    = pred - y                       y as bounded below (squared)

        z_i     = (x_i - m_i) / s_i           m_i, s_i with the row in them
        C_{i,f} = sum of v_{j,f_i} a_j            over j != i in field f
        T_{i,f} = sum of |v_{j,f_i}|^2 s_j^2      over j != i in field f
        g       = learning_rate / (1 + lam W / u) ** power        ("constant": learning_rate)
        h       = g (squared), 4 g (logistic)
        r_{i,f} = latent_rate / (s_y + s_0 T_{i,f})

        w_i     -= cap h (e z_i / s_i w/u + l2 w_i)       call the change d_i
        w_0     -= cap b e + sum_i (m_i - c_i) d_i        b = max(h w/u, w / sum of w)
        v_{i,f} -= cap h r_{i,f} (e z_i / s_i C_{i,f} w/u + l2_latent s_y v_{i,f})

        cap = min(1, 1/q),  B = 1 (squared), 1/4 (logistic)
        q   = B b + B h w/u sum_i z_i^2 (1 + s_0 sum_f r_{i,f} |C_{i,f}|^2)
              + h max(l2, latent_rate l2_latent)

    ``m_i`` and ``s_i`` are the feature's decayed mean and standard deviation,
    ``s_y`` the target's (``1`` under ``"logistic"``), ``s_0`` the value of
    ``s_y`` on the row that makes it known, ``W`` the target's decayed
    weight and ``u`` the rows' mean weight. ``s_y`` is known once enough rows
    bear on it, by the test ``s_i`` takes below with the target's rows
    counted without decay; no pair is read before. Every parameter steps from
    its value before the row. The intercept steps at the features' means and
    is held at their centers, which is the sum in its line. ``q`` is the share
    of the row's own error the step would take away, so ``cap`` keeps one row
    from overshooting its own target. ``b`` falls no faster than a running
    mean's weight, and a target's first row is its intercept, so a target far
    from ``0`` is met at once; under ``"logistic"``, ``b = h w/u``. The score
    and the step cost ``O(p F k)``, by Rendle's identity for a sum over pairs.

    ``c_i`` shifts to ``m_i`` whenever ``|c_i - m_i| > s_i / 10``, adjusting
    ``w_0`` and ``w`` so predictions do not jump. While ``s_i`` has relative
    standard error above ``0.3``, ``a_i`` uses ``z_i`` and converts to raw units
    once ``s_i`` is identified (reverting if a column becomes sparse again).
    Without an intercept, ``c_i`` and ``m_i`` are ``0``.

    To prevent isolated spikes from blowing up bilinear latents, once a spread
    is identified (``s_y >= sqrt(eps) |m_y|`` under ``"squared"``, or ``s_i``
    for any feature), rows that would more than double variance are guarded:

    .. code-block:: text

        target  (squared):  if nu (y - m_y)^2 > s_y^2, clamp y to m_y +/- s_y / sqrt(nu)
        feature (all):      if nu (x_i - m_i)^2 > s_i^2, skip coefficient step
        consecutive run r:  accept as new level once nu (x_i - m_i)^2 <= 2^(r-1) s_i^2

    where ``nu`` is the incoming row's weight share (at weight ``<= u``) and
    ``s_i`` / ``s_y`` are the pre-run spreads. ``pred`` and ``resid`` always
    use the raw ``x`` and ``y``.

    .. rubric:: Examples

    Learn a user-by-item interaction that no linear fit can see:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        n = 20_000
        u = rng.integers(0, 4, n)
        i = rng.integers(0, 4, n)
        taste = np.array([1.0, -1.0, 0.5, -0.5])
        y = taste[u] * taste[i] + 0.1 * rng.standard_normal(n)
        cols = {f"u{k}": (u == k).astype(float) for k in range(4)}
        cols |= {f"i{k}": (i == k).astype(float) for k in range(4)}
        pl.DataFrame({**cols, "y": y}).write_parquet("ratings.parquet")

        machine = rp.spec.fm(
            "fm", targets=["y"], features=list(cols), n_factors=4,
            half_life=float("inf"), seed=1,
        )
        out = rp.fit_predict(pl.scan_parquet("ratings.parquet"), [machine]).collect()
        mae = out.unnest("fm")["resid_y"].tail(2_000).abs().mean()
        print(f"tail MAE: {mae:.2f}")  # sgd on the same columns: 0.56

    .. code-block:: text

        tail MAE: 0.08

    .. rubric:: See also

    - :func:`sgd`, the linear fit by the same step.
    - :func:`krls`, a kernel fit of a smooth function of a few features.
    - :func:`sgt_regressor`, a tree of gradient steps.

    .. rubric:: Notes

    **Non-convexity and decay.** Because pairwise weights are products of
    latents, the objective is non-convex: different seeds can converge to
    different local optima, and non-zero ``init_scale`` breaks zero-gradient
    symmetry. ``half_life`` decays ``weight_sum``, ``min_weight``, feature and
    target moments, and the effective step size through ``W``; like :func:`sgd`,
    weights and latents themselves do not decay directly.

    **Outlier guard, heavy tails, and level shifts.** The variance-doubling
    guard sits near ``1.2 * sqrt(half_life)`` standard deviations (or
    ``sqrt(n)`` without decay) and accepts a sustained ``L``-SD level shift
    after roughly ``1 + log2(nu L^2)`` consecutive rows; shorter spikes leave
    the fit intact, and any known bad values are still best nulled or
    zero-weighted upstream. Rows skipped by the guard are counted in
    :meth:`rheon.polars.ModelBank.summary`'s ``n_passed_over``; on strongly
    heavy-tailed features under a short ``half_life``, lengthen ``half_life``
    or log-transform the feature if ``n_passed_over`` is large. Because
    interactions depend on raw feature levels, subtract a running baseline
    upstream if only deviations interact, or reset at structural breaks via
    ``emit_drift=True, drift_action="reset"`` or ``session_gap="reset"``.

    **Numerical resets.** A target re-initializes from its initial random draws
    (keeping its intercept at the decayed mean) if a step would become
    non-finite or if latent norms grow so large that pairwise products risk
    catastrophic cancellation (``s_0 * sum |v_{i,f}|^2 s_i^2 > s_y / 1.5e-8``,
    using ``max(s_y, s_0)`` when ``s_y`` is unknown or below ``1.5e-8 |m_y|``).

    **Cost and memory.** Each row costs ``O(p F k)`` via Rendle's identity
    (``F`` distinct fields; ``F = 1`` without ``fields``). Each target stores
    ``8 * (8 + p + p F k)`` bytes plus ``8 * (5 + 5 p)`` bytes per group for
    feature moments, checked against ``max_state_bytes`` at build time.
    """
    model: dict[str, Any] = {
        "type": "fm",
        "loss": loss,
        "n_factors": n_factors,
        "learning_rate": learning_rate,
        "schedule": schedule,
        "power": power,
        "latent_rate": latent_rate,
        "l2": l2,
        "l2_latent": l2_latent,
        "init_scale": init_scale,
        "seed": seed,
        "fields": None if fields is None else list(fields),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
