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
        The latents' rate as a multiple of the weights', finite and above
        ``0``. Default ``8``, which makes the pairs' memory about 8 times
        shorter than ``half_life``: they follow a truth that drifts, and fit
        noise where it stands still. On simulated streams of 20,000 rows at a
        ``half_life`` of 100, the error at ``8`` was 1.6 to 2 times the error
        at ``1`` under a still truth, and 15% to 50% lower under one that
        turned over 5,000 rows. Lower it where the pairs' weights are steady
        and ``half_life`` is a small part of the stream. Latents start near
        ``0``, where they grow slowest, so a low rate finds the pairs late:
        under a still truth ``1`` was worse than ``8`` at a ``half_life`` of
        1,000, and at an infinite one ``8`` was the best of ``1``, ``2``, ``4``
        and ``8``.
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

    ``c_i`` moves to ``m_i`` once they are more than ``s_i / 10`` apart, and
    ``w_0`` and ``w`` move with it so that no prediction does. While ``s_i``
    rests on too few rows (a relative standard error above ``0.3``), ``a_i``
    is ``z_i`` instead and the coefficients are per standard deviation; they
    are divided by ``s_i`` when it is known. A column whose varying rows are
    rarer than the memory goes back to that form. Without an intercept
    ``c_i`` and ``m_i`` are ``0``.

    Under ``"squared"``, a target so far off that its row alone would more
    than double the target's variance is read at the distance where the
    variance at most doubles: once ``nu (y - m_y)^2 > s_y^2``, at ``m_y +
    sign(y - m_y) s_y / sqrt(nu)``, with ``m_y`` and ``s_y`` the target's mean
    and spread before the row and ``nu`` the share of the row in them, taken
    at a weight of at most ``u`` in the test. This holds once ``s_y`` is
    known, by the test above with the rows counted under their decay, and is
    at least ``sqrt(eps) |m_y|``, ``eps`` being ``2^-52``: a target that
    stands still leaves a spread under that, the rounding of its level, and
    the rows after it are taken whole. A lone outlier then moves the intercept
    by about one standard error. Rows past the bound that follow each other
    are held to twice the square each time, by the rule for features below,
    and until one is within it the run's later rows teach that target nothing.
    A real change of level is so followed some rows later: 8 rows for a change
    of 100 standard deviations at a ``half_life`` of 30. ``resid`` is against
    ``y`` itself. Below a ``half_life`` of about 6 rows a normal target's
    spread is never known, so an outlier is taken whole.

    A row with a feature so far off that its value alone would more than
    double that feature's variance teaches no target's coefficients: ``nu (x_i
    - m_i)^2 > s_i^2``, with ``m_i``, ``s_i`` and ``nu`` as for the target
    above, the feature's in place of the target's, once ``s_i`` is known. That
    is about ``1.2 sqrt(half_life)`` standard deviations, 6.6 at a
    ``half_life`` of 30 and 12 at 100, and without decay the square root of
    the rows so far. ``pred`` reads the value as given. The feature's mean and
    variance take it at the distance where the variance at most doubles. One
    wild value then leaves the fit where it was. Learned, it would stretch
    some latents far past what their pairs need, and those pairs would then
    fit noise: at a ``half_life`` of 100, a value 1e6 standard deviations off
    more than doubled the later error on 8 streams of 12.

    When rows past the bound follow each other, only the length of the run
    tells bad values from a new level. Its ``r``-th row, from the second on, is
    learned as the new level once ``nu (x_i - m_i)^2 <= 2^(r-1) s_i^2``, with
    ``s_i`` from before the run: the variance ``r - 1`` doublings give. Until
    then the run's later rows are left out of that feature's mean and variance.
    A run ``L`` standard deviations off is passed over for about ``1 +
    log2(nu L^2)`` rows, which at a ``half_life`` of 30 is 8 rows at ``L`` of
    100 and 35 at 1e6. A shorter run leaves the fit where it was; a longer one
    is learned. A row within the bound ends a run, and so does a gap in the
    clock that leaves all earlier rows less weight than one row has.

    Far values that recur among ordinary rows each start a run of their own,
    as do those of one run whose labels come late, with other rows learned
    between them. Nothing tells them from a rare category, which has to be
    learned: the variance grows with each until one is let in, and the fit
    pays for it. With one ordinary row between them, the error over the
    untouched stream's, in blocks of 10 half-lives after the last far value
    (of 1,000 rows without decay; medians of 8 streams):

    .. code-block:: text

        far values, standard deviations off     half_life    error, times
        5 feature values, 1e6                   30           1, 1, 1, 1
        20 feature values, 1e6                  30           3, 96, 22, 1
        10 feature values, 100                  100          17, 2.6, 2.4, 2.5
        5 feature values, 100                   none         36, 19, 21, 27
        5 target values, 1e6                    30           5.8, 1, 1, 1
        20 target values, 1e6                   30           968, 1.6, 1, 1
        20 target values, 1e6                   none         3100, 2600, 2000, 1900

    With no bound on the features and no rule for runs, the same streams were
    mostly no better off. Only 10 feature values 100 standard deviations off
    at a ``half_life`` of 30 were clearly worse with them: 1.5 in the last
    block against 1. Null such values, or give their rows weight 0, where they are known to
    be wrong.

    Heavy-tailed features pass the bound with nothing wrong in them, mostly at
    a short ``half_life``. Of the rows of 10 independent features, this share
    taught no coefficient:

    .. code-block:: text

        half_life             8      10      20      30     100
        normal             2.6%    0.7%      0%      0%      0%
        Student t, 3 df     16%     13%    4.2%    2.1%    0.3%
        lognormal           31%     25%    9.7%    5.2%    0.7%

    :meth:`rheon.polars.ModelBank.summary` counts them in ``n_passed_over``,
    with the rows held back in a run of far targets.
    With 5 lognormal features the median error was 9% to 13% larger than with
    no bound at a ``half_life`` of 10, 6% to 8% at 20, and 3% to 6% at 30. If
    the count is a large share of the rows, lengthen ``half_life``, or pass
    the feature through a transform that shortens its tail, such as a
    logarithm. A feature that is mostly ``0``, with rare values of varying
    size, loses some rows of its largest values.

    The machine learns a function of the features as given, so its pairs carry
    over when features change level: ``x_1 x_2`` is ``100 x_2`` larger once
    ``x_1`` is ``100`` higher. If the target depends on each feature's distance
    from its recent level, pass that distance as the feature. For one break in
    level, reset at it with ``emit_drift=True, drift_action="reset"``, or end
    the session there: at a ``half_life`` much longer than the wait since the
    break, the fit does not recover by itself.

    A target starts again from its first draws, with its intercept at its
    decayed mean, on either of two conditions. One is a row whose prediction or
    step would not be finite. The other is latents so long that their products
    cancel past half a double's digits, ``s_0`` times the sum of ``|v_{i,f}|^2
    s_i^2`` over the latents a pair reads above ``s_y / 1.5e-8``: no later step
    shortens them. Both take values many orders of magnitude past the stream's
    own, or a target whose spread falls that far. A target that stands still
    meets neither: where ``s_y`` is not known, or is below ``1.5e-8 |m_y|``,
    the rounding of the target's own level, ``max(s_y, s_0)`` is read in its
    place. A target about ``0`` whose spread falls by about 1e12 for a spell
    does start again, and is a few percent less accurate for some time after
    the spell (3% at a ``half_life`` of 30).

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

    **Approximate, and not convex.** A pair's weight is a product of
    parameters, so the loss is not convex in them: two runs from different
    seeds settle on different latents, and the fit is the one gradient steps
    from the seed's draws reach, not a unique optimum. The latents start at
    small random draws because at ``0`` every latent's gradient is ``0``.

    **Decay.** ``half_life`` decays ``weight_sum``, the ``min_weight`` gate,
    the means and standard deviations, and through ``W`` the rate; the weights
    and latents themselves do not decay, as :func:`sgd`'s coefficients do not.

    **State size.** Each target keeps ``1 + p`` weights (``p`` without an
    intercept) and ``p * F * k`` latents, ``F`` the fields' count (``1`` for
    the plain machine): ``8 * (8 + p + p F k)`` bytes a target, and
    ``8 * (5 + 5 p)`` a group for the features' means and spreads.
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
