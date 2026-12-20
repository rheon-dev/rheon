"""The cumulative-link builder, :func:`ordinal`: a part of :mod:`rheon.spec`,
split from ``_spec.py`` to keep it under the repository's file-size cap.
Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, _checked, _common
from rheon._spec_words import quoted

_SKIPPED_WHEN_ABSENT["ordinal"] = frozenset({"link", "ridge", "offset", "max_state_bytes"})


@_checked
def ordinal(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    link: Literal["logit", "probit", "cloglog"] = "logit",
    ridge: float | None = None,
    offset: str | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Ordered classes from the features by a cumulative-link model.

    Use it for a label whose classes have an order but no distance between
    them: ratings, grades, a size band, a credit tier. One set of slopes
    moves the row along a latent scale, and ordered thresholds cut that
    scale into the classes, so each class's probability is read from the
    same fit, as statsmodels' ``OrderedModel`` reads it. Use
    :func:`ew_class` or :func:`knn_classifier` for classes with no order,
    and :func:`glm` with ``family="binomial"`` for two classes with an
    intercept of their own.

    .. rubric:: Parameters

    Shared stream parameters are documented in :mod:`rheon.spec`; ``label``
    takes the place of ``targets``. ``fit_intercept`` is not read: the
    thresholds are the model's levels, so it has no intercept of its own.
    A row with a null label is predicted and teaches nothing.

    ``features``
        Feature columns, at least one.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names, lowest first: their
        order is the model's, and the ``p_<class>`` fields are written in
        it. A value outside them is refused, naming the row.
    ``link``
        The latent distribution ``F``: ``"logit"`` (the logistic, the
        default, so the slopes are cumulative log-odds ratios), ``"probit"``
        (the standard normal) or ``"cloglog"`` (``1 - exp(-exp(u))``, the
        proportional-hazards model of grouped survival times).
    ``ridge``
        The prior's strength ``R``, above ``0`` (default ``1``): ``R * m``
        pseudo-rows spread evenly over the classes at the features' mean,
        and a ridge on the slopes in units of each feature's spread, where
        ``m`` is the number of slopes and thresholds. It keeps the fit finite
        where a class is empty or the classes separate, and it fades beside
        the rows' weight.
    ``offset``
        Column added to each row's linear index, ``eta = x' beta +
        offset``, with its coefficient held at ``1``: a known shift of the
        row along the latent scale. Read as a feature is: a null skips the
        row. Defaults to ``None``.
    ``max_state_bytes``
        Per-group cap in bytes on the buffer of first rows the start holds
        (default ``262_144``, 256 KB; at most the bank's
        ``max_total_bytes``). Refused when it holds fewer rows than the
        start's first try reads.

    .. rubric:: Output

    One output column named after the spec, holding these fields per row,
    read before the row is learned (see `docs/OUTPUTS.md#ordinal
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ordinal>`_):

    ``class``
        The class of the largest probability (the earliest in ``classes`` on
        a tie), an ``Enum`` of ``classes``.
    ``p_<class>``
        Each class's probability, summing to ``1``.
    ``coef``
        The slopes, one per feature, then the thresholds, named
        ``<lower>/<upper>`` after the two classes each lies between
        (:meth:`ModelBank.coef <rheon.polars.ModelBank.coef>`'s ``term``),
        statsmodels' order. Written as ``coef_every`` sets; null while the
        fit is withheld.
    ``weight_sum``
        The rows' weight before the row, decayed to it.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). Every field but
        ``weight_sum`` is withheld as ``not_identified`` until the rows
        identify every threshold's level.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead) or invalid shared parameter
        types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``classes``, duplicate or empty class names, an
        unknown ``link``, a ``ridge`` not above ``0``, or a
        ``max_state_bytes`` too small for the start's first try.

    .. rubric:: Update equation

    With ``C`` classes, thresholds ``theta_1 < ... < theta_{C-1}``
    (``theta_0 = -inf``, ``theta_C = inf``), slopes ``beta`` and the row's
    linear index ``eta = x' beta + offset``:

    .. code-block:: text

        P(y <= c) = F(theta_c - eta)
        p_c       = F(theta_c - eta) - F(theta_{c-1} - eta)
        class     = argmax_c p_c, the first in classes on a tie

    Each ``p_c`` is formed in logarithms from the tail it lies in, so a
    class far in a tail keeps its digits. The thresholds are kept as
    ``a_1 = theta_1`` and ``a_j = ln(theta_j - theta_{j-1})``, so every step
    keeps them ordered.

    The fit maximizes the decayed, weighted log-likelihood with the prior,

    .. code-block:: text

        l(phi) = sum_r lambda^{age_r} w_r ln p_{y_r}(x_r; phi) + ln pi(phi)

    one row at a time by a Fisher-scoring step: with ``G`` the decayed sum
    of the rows' expected information, ``P`` the prior's, ``g`` the row's
    weighted score plus the prior's gradient,

    .. code-block:: text

        G     <- lambda G + w I_r(phi)
        phi   <- phi + (G + P)^{-1} g

    The start holds its first rows and fits them in a batch (Fisher scoring
    with step halving) at each doubling of their count. It ends once the
    rows determine the fit: every threshold's level is placed to a quarter
    of a standard error, no row decides the fit (each row's leverage, and
    the prior's share of the information, at most ``1/16``), and the
    one-row-at-a-time fit replayed over the same rows lies within a quarter
    of a standard error of the batch fit. Until a batch fit's rows place
    every threshold's level, every field but ``weight_sum`` is withheld as
    ``not_identified``; from then the one-row-at-a-time fit is reported
    while the start runs on. At ``max_state_bytes``
    the start ends with the batch fit of the rows it holds, counted in
    ``ModelBank.summary()``'s ``refit_at_room``.

    .. rubric:: Examples

    A five-point rating cut from a latent score:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        n = 20_000
        x0 = rng.normal(size=n)
        x1 = rng.normal(size=n)
        latent = 1.2 * x0 - 0.7 * x1 + rng.logistic(size=n)
        cuts = np.array([-2.0, -0.5, 0.5, 2.0])
        stars = np.searchsorted(cuts, latent).astype(str)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "stars": stars})

        spec = rp.spec.ordinal(
            "rating", features=["x0", "x1"], label="stars",
            classes=["0", "1", "2", "3", "4"], half_life=float("inf"),
        )
        bank = rp.ModelBank([spec])
        bank.fit(frame)
        print(bank.coef().select("term", pl.col("coef").round(2)).rows())

    .. code-block:: text

        [('x0', 1.19), ('x1', -0.7), ('0/1', -2.02), ('1/2', -0.49), ('2/3', 0.5), ('3/4', 1.99)]

    The slopes 1.2 and -0.7 and the cuts -2, -0.5, 0.5 and 2 the rows were
    drawn with, recovered.

    .. rubric:: See also

    - :func:`ew_class` and :func:`knn_classifier` for classes with no order.
    - :func:`glm` for two classes, or a count, with an intercept.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: ordinal() takes no targets, since label names the "
            "column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {"type": "ordinal", "classes": classes}
    # Written only away from their defaults, as the Rust spec leaves them
    # out when absent.
    if link != "logit":
        model["link"] = link
    if ridge is not None:
        model["ridge"] = ridge
    if offset is not None:
        model["offset"] = offset
    return _common(name, model, targets=[label], features=list(features), **common)
