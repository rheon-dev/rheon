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
        "l2",
        "l2_latent",
        "clip_gradient",
        "init_std",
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
    learning_rate: float = 0.01,
    schedule: Literal["constant", "inv_scaling", "adagrad"] = "constant",
    power: float | None = None,
    l2: float = 0.0,
    l2_latent: float = 0.0,
    clip_gradient: float = 1e3,
    init_std: float = 0.1,
    seed: int = 0,
    fields: list[str] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Factorization machine: a linear fit plus every pair of features, each pair's weight a dot product of latent vectors.

    Use it when a target depends on products of features, as a rating
    depends on a user and an item, and the pairs are too many to fit a weight
    each: a pair's weight is ``<v_i, v_j>``, so ``p`` features cost
    ``p * n_factors`` latents for all ``p (p - 1) / 2`` pairs, and a pair seen
    rarely borrows strength from the others each of its features joins. Give
    ``fields`` for the field-aware form, in which a feature keeps one latent
    vector for each field it meets. Fitted by one gradient step a row, as
    :func:`sgd` is. Use :func:`sgd` for a linear fit, or :func:`krls` for a
    smooth function of a few features.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``half_life``, ``min_weight`` and residual diagnostics live in
    :mod:`rheon.spec`. Zero-weight rows predict without learning, and a null
    target skips learning for that target alone.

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
        The step's base rate, finite and above ``0``. Default ``0.01``.
    ``schedule``
        ``"constant"`` (default), ``"inv_scaling"`` or ``"adagrad"``, as
        :func:`sgd`'s.
    ``power``
        ``"inv_scaling"``'s power, finite and at least ``0``. Default ``0.5``;
        refused under any other schedule.
    ``l2``
        Ridge on the linear weights, at least ``0``; the intercept takes
        none. Default ``0``.
    ``l2_latent``
        Ridge on the latents, at least ``0``. Default ``0``.
    ``clip_gradient``
        Cap on each coordinate's gradient, above ``0``; ``float("inf")``
        caps nothing. Default ``1e3``.
    ``init_std``
        The initial latents' standard deviation, finite and above ``0``: at
        ``0`` every latent's gradient would be ``0`` for ever. Default ``0.1``.
    ``seed``
        The seed of the initial latents' draws. Each group draws its own from
        the seed, the spec's name and the group's key, so a run is the same
        whatever its chunks. Default ``0``.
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
        Per target, the linear part after the row: the intercept first when
        enabled, then one weight a feature (see :func:`coef_index`). The
        pairs' weights are in the latents, which ``coef`` does not carry.

    Optional residual diagnostics add their fields as documented in
    :mod:`rheon.spec`.

    .. rubric:: Raises

    ``ValueError``
        For an unknown ``loss`` or ``schedule``; ``n_factors`` below ``1``;
        ``learning_rate``, ``init_std`` or ``clip_gradient`` not above ``0``;
        ``l2``, ``l2_latent`` or ``power`` below ``0``; ``power`` beside a
        schedule other than ``"inv_scaling"``; ``fields`` of a length other
        than the features'; a state larger than ``max_state_bytes``; or a
        formula target under ``"logistic"``.

    .. rubric:: Update equation

    For row ``x`` (``p`` features) of weight ``w`` with target ``y``, each
    target's machine has the intercept ``w_0``, the weights ``w_i`` and the
    latents ``v_i`` of length ``k`` (``v_{i,f}`` for field ``f`` in the
    field-aware form, ``f_i`` the field of feature ``i``):

    .. code-block:: text

        plain:        eta = w_0 + sum_i w_i x_i
                            + 1/2 sum_q [ (sum_i v_iq x_i)^2 - sum_i v_iq^2 x_i^2 ]
        field-aware:  eta = w_0 + sum_i w_i x_i
                            + sum_{i<j} <v_{i,f_j}, v_{j,f_i}> x_i x_j
        pred = eta (squared), sigmoid(eta) (logistic)
        d    = pred - y

        g_0    = clamp(d, +/- clip) * w / u
        g_i    = clamp(d x_i * w / u + l2 w_i, +/- clip)
        plain:        g_iq = clamp(d x_i (s_q - v_iq x_i) * w / u + l2_latent v_iq, +/- clip)
                      with s_q = sum_j v_jq x_j
        field-aware:  g_{i,f_j} = clamp(d x_i x_j v_{j,f_i} * w / u + l2_latent v_{i,f_j}, +/- clip)
                      summed over each j != i, for each latent a pair reads
        theta -= lr_theta * g_theta     every parameter, from the pre-row values

    The plain form's sum is Rendle's ``O(k p)`` identity for the sum over
    pairs. ``u`` is the rows' mean weight, decayed as ``weight_sum`` is, so
    the fit is the same at weights times any constant. The rate
    ``lr_theta`` is ``learning_rate`` under ``"constant"``,
    ``learning_rate / (1 + lam * weight_sum / u) ** power`` under
    ``"inv_scaling"``, and ``learning_rate / (sqrt(G_theta) + 1e-8)`` under
    ``"adagrad"``, where ``G_theta`` is the decayed sum of the parameter's
    squared gradients, this row's included. A row whose step would not be
    finite moves no parameter.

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
            learning_rate=0.05, half_life=float("inf"), seed=1,
        )
        out = rp.fit_predict(pl.scan_parquet("ratings.parquet"), [machine])
        mae = out.unnest("fm")["resid_y"].tail(2_000).abs().mean()
        print(f"tail MAE: {mae:.2f}")

    .. code-block:: text

        tail MAE: 0.08

    .. rubric:: See also

    - :func:`sgd`, the linear fit by the same step.
    - :func:`krls`, a kernel fit of a smooth function of a few features.
    - :func:`sgt_regressor`, a tree of gradient steps.

    .. rubric:: Notes

    **Approximate, and not convex.** A pair's weight is a product of
    parameters, so the loss is not convex in them: two runs from different
    seeds settle on different latents, and the fit is the one gradient steps
    from the seed's draws reach, not a unique optimum. The latents start at
    small random draws because at ``0`` every latent's gradient is ``0``.

    **Decay.** ``half_life`` decays ``weight_sum``, the ``min_weight`` gate
    and AdaGrad's sums ``G_theta``; the weights and latents themselves do not
    decay, as :func:`sgd`'s coefficients do not.

    **State size.** Each target keeps ``1 + p`` weights (``p`` without an
    intercept) and ``p * F * k`` latents, ``F`` the fields' count (``1`` for
    the plain machine): ``8 * (1 + p + p F k)`` bytes a target, twice that
    under ``"adagrad"``, which keeps a sum for each parameter.
    """
    model: dict[str, Any] = {
        "type": "fm",
        "loss": loss,
        "n_factors": n_factors,
        "learning_rate": learning_rate,
        "schedule": schedule,
        "power": power,
        "l2": l2,
        "l2_latent": l2_latent,
        "clip_gradient": clip_gradient,
        "init_std": init_std,
        "seed": seed,
        "fields": None if fields is None else list(fields),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
