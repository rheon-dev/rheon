"""The cumulative-link builder, :func:`ordinal`: a part of :mod:`rheon.spec`,
split from ``_spec.py`` to keep it under the repository's file-size cap.
Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, _checked, _common
from rheon._spec_words import quoted

_SKIPPED_WHEN_ABSENT["ordinal"] = frozenset(
    {"link", "ridge", "offset", "max_state_bytes", "max_se"}
)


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
    max_se: float = 1.0,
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
        The prior's strength ``R``, above ``0`` (default ``1``), in rows of
        the weights' own size (``1`` at unit weights). It keeps the fit
        finite where a class is empty or the classes separate, in two parts.
        Each class is topped up to ``R/C`` rows of its own at the features'
        mean (``C`` the classes), so a class the rows hold at that weight
        gets none, and one no row has taken gets ``R/C`` of a row, its share
        that rather than a threshold at infinity. A ridge of ``R`` rows holds
        the slopes in units of each feature's spread; it ages with the rows
        once the start has ended, as a row learned then does. Without a
        half-life the ridge fades beside the rows' weight; under one both
        parts fade where the classes are all present, and the fit is the
        decayed likelihood's own maximum.
    ``offset``
        Column added to each row's linear index, ``eta = x' beta +
        offset``, with its coefficient held at ``1``: a known shift of the
        row along the latent scale. Read as a feature is: a null skips the
        row. Defaults to ``None``.
    ``max_state_bytes``
        Per-group cap in bytes on the buffer of first rows the start holds
        (default ``262_144``, 256 KB; at most the bank's
        ``max_total_bytes``). Refused when it holds fewer rows than the
        start's first try reads beside the sums that stand for the rows it
        frees. A start that fills it keeps it, freeing its oldest rows, for
        as long as it runs: with no half-life, on a stream where the
        one-pass fit never comes within a quarter of a standard error of
        the batch fit, for the stream's life.
    ``max_se``
        The largest standard error at which a row is served, as
        :func:`glm`'s (default ``1``): of each cut value ``theta_j - eta`` at
        the row, on the latent scale, and of each class's share and each
        threshold's level, on the log-odds scale. ``float("inf")`` for no
        limit, though a class or threshold with no row on one side is never
        placed. Above ``0``.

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
        ``weight_sum`` is withheld as ``not_identified`` until the start's
        first batch fit, and then on each row the gate withholds (see the
        update equation): a class listed that no row takes withholds every
        row until one does, and a warning names it once the start ends.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead) or invalid shared parameter
        types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``classes``, duplicate or empty class names, an
        unknown ``link``, a ``ridge`` or ``max_se`` not above ``0``, or a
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

    one row at a time by a Fisher-scoring step with a second-order bias
    correction: with ``G`` the decayed sum of the rows' expected information,
    ``P`` the prior's, ``g`` the row's weighted score plus the prior's
    gradient less the second-order debiasing shift read from the pre-row cut
    variances ``Var(theta_j - eta)``,

    .. code-block:: text

        G     <- lambda G + w I_r(phi)
        phi   <- phi + t (G + P)^{-1} g

    A gap between thresholds that the step opens moves by the step itself,
    and one it closes shrinks by ``exp(step / gap)``, so the thresholds stay
    ordered. ``t`` in ``(0, 1]`` is the scale along the step that maximizes
    the row's own log-likelihood and the prior, each read exactly, beside
    the past rows' quadratic: ``1`` wherever the full step does not
    overshoot. A row's score grows without bound as its class lies further
    in a tail under ``"probit"`` and ``"cloglog"``.

    The start holds its first rows and fits them in a batch (Newton's method
    with step halving) at each doubling of their count. It ends once the
    rows determine the fit: every threshold's level is placed to a quarter
    of a standard error, no row decides the fit (each row's leverage, and
    the prior's share of the information, at most ``1/16``), and the
    one-row-at-a-time fit replayed over the same rows lies within a quarter
    of a standard error of the batch fit. Under a half-life it ends too
    where the rows of its last try have faded to 7.5% of their weight, as
    more rows then add nothing. These rules end the start; they do not
    decide what is served. Every field but ``weight_sum`` is withheld as
    ``not_identified`` until the first batch fit; from then the fit is
    served on each row that :func:`glm`'s gate passes: the learned rows,
    decayed, place every class's share and every threshold's level to
    ``max_se`` (``1/(m - 1/2) + 1/(M - m - 1/2) <= max_se**2``, ``m`` the
    effective count of rows in the class, or at or below the threshold,
    and ``M`` all of them), and every cut value ``theta_j - eta`` at the
    row has a standard error at most ``max_se``, read from ``(G + P)^{-1}``
    as :func:`glm` reads its index's, ``x'beta + o``. Where the learned rows,
    decayed by a clock gap or a stretch of null labels, weigh less than one
    row of their own and less than the row about to be learned, the fit
    starts again as a new stream does; that row's prediction is the held
    fit's. So does a fit that gives a listed class no probability at the
    features' mean in floating point, which no row can move (the
    ``"cloglog"`` upper tail at half-lives of a few rows). A start
    that fills ``max_state_bytes`` before its replay passes keeps the room:
    its oldest rows are frozen as the quadratic their log-likelihood has at
    the batch fit of their time, and freed, until a later try's replay
    passes; it is counted in ``ModelBank.summary()``'s ``refit_at_room``.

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
    - :func:`glm` for two classes, or a count, with an intercept. With two
      classes, ``ordinal(link="logit")`` is ``glm(family="binomial")`` of
      the upper class with the intercept negated as the threshold, but
      ``ordinal(link="cloglog")`` gives ``P(upper) = exp(-exp(theta -
      eta))``: ``glm``'s binomial ``cloglog`` of the *lower* class with
      ``eta`` negated (R's ``polr`` and ``clm`` convention, and scipy's
      ``gumbel_l``).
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
    if max_se != 1.0:
        model["max_se"] = max_se
    return _common(name, model, targets=[label], features=list(features), **common)
