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
    {"link", "ridge", "offset", "max_state_bytes", "max_se", "se_gate"}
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
    se_gate: Literal["log_odds", "probability"] = "log_odds",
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
        once the start has ended, as a row learned then does. Beside a class
        no row has taken, a ridge of about ``1e-9`` or less can leave the
        start's batch fit unable to converge, and under ``"cloglog"`` one of
        about ``0.01`` or less withholds most rows where that class is the
        top one. Without a
        half-life the ridge fades beside the rows' weight; under one both
        parts fade where the classes are all present.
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
        The gate's limit (default ``1``): a row is served where its
        probabilities' expected excess log loss is at most ``max_se**2 / 8``
        nats, what two classes at even odds have when their log-odds'
        standard error is ``max_se`` (see the update equation). Above ``0``;
        ``float("inf")`` serves every row of a fit. It is one tolerance
        whatever the number of classes, and the loss adds over them, so with
        more classes each must be surer, and a larger ``max_se`` serves more
        rows. ``coef`` has a stricter test of its own.
    ``se_gate``
        What the gate holds to ``max_se**2 / 8``, by :func:`glm`'s two words:
        ``"log_odds"`` (the default) the row's expected excess log loss and
        the same with each class at its share of the stream, so a row the
        features place sharply is withheld while its log-odds are unsure;
        ``"probability"`` the row's alone, which serves it. ``"probability"``
        serves many such rows wrongly for about one half-life after a signal
        dies: at 4 classes, 2 features and a half-life of 20 rows, with steep
        slopes that dropped to 0, 3 in 10 of the next 20 rows, at 2.2 nats. It
        also serves some rows far out along a direction the learned rows
        barely place, confidently and wrongly: at 3 classes and the same
        half-life, 0.5% of rows 10 standard deviations out across the slope,
        at 4.1 nats, and 7.1% at 40, at 14.0, where the default serves none.
        The probabilities emitted are the same under both.
        ``"log_odds"`` holds the error on the link's own scale, so under
        ``"probit"`` and ``"cloglog"`` a class deep in a tail has log-odds
        less sure than the gate reads: under ``"cloglog"``, where a cut value
        is known to 0.03, a class at a probability of ``1e-16`` is known to a
        factor of 3.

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
        statsmodels' order. Written as ``coef_every`` sets. A threshold is the
        level of the classes below it, which rows that do not place them do
        not give, so
        it is null until the learned rows, decayed, place every class's share
        and every threshold's level to ``max_se`` on the log-odds scale
        (``1/(n - 1/2) + 1/(N - n - 1/2) <= max_se**2``, ``n`` the effective
        count of rows in the class, or at or below the threshold, and ``N``
        all of them): a row can carry probabilities and no ``coef``. It reads no
        feature, so a row whose probabilities are withheld can carry it.
    ``weight_sum``
        The rows' weight before the row, decayed to it.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). ``class`` and every
        ``p_<class>`` are withheld together, as ``not_identified``, until the
        start's first batch fit and then on each row the gate withholds (see
        the update equation). A class listed that no row has taken yet is
        served at the share the prior gives it, so its first rows are badly
        predicted, as after any change the rows have not shown yet; a warning
        names it once the start ends.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead) or invalid shared parameter
        types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``classes``, duplicate or empty class names, an
        unknown ``link`` or ``se_gate``, a ``ridge`` or ``max_se`` not above ``0``, or a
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

    The fit follows the maximum of the decayed, weighted log-likelihood with
    the prior,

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
    in a tail under ``"probit"`` and ``"cloglog"``. It is one pass, so under
    a short half-life it is near that maximum and not at it: at 4 classes and
    10 features its excess log loss was 0.31 nats against a batch fit's 0.23
    at a half-life of 5 rows, and 0.091 against 0.098 at 20.

    The start holds its first rows and fits them in a batch (Newton's method
    with step halving) at each doubling of their count. It ends once the
    rows determine the fit: every threshold's level is placed to a quarter
    of a standard error, no row decides the fit (each row's leverage, and
    the prior's share of the information, at most ``1/16``), and the
    one-row-at-a-time fit replayed over the same rows lies within a quarter
    of a standard error of the batch fit. Under a half-life it ends too
    where the rows of its last try have faded to 7.5% of their weight, as
    more rows then add nothing. These rules end the start; they do not
    decide what is served. Where the learned rows,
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

    **What is served.** From the first batch fit a row's probabilities are
    served where the log loss they are expected to add, in nats, over the
    true ones' is at most ``max_se**2 / 8``: what two classes at even odds
    lose when their log-odds have a standard error of ``max_se``. The cut values
    ``theta_j - eta`` have at the row the covariance ``V``, read from
    ``(G + P)^{-1}`` as :func:`glm` reads its index's variance, and each
    pair of classes' log-odds the variance ``s_ab^2 = (g_a - g_b)' V (g_a -
    g_b)``, ``g_c`` the gradient of ``ln p_c`` over the cut values.
    ``u_ab^2`` is ``s_ab^2`` under ``"logit"``. The other links' factor ``f /
    (F (1 - F))`` in ``g_c`` grows without bound in a tail, so ``u_ab^2``
    reads it at the stream's cumulative shares, ``F = pi_1 + ... + pi_j``,
    and not at the row.
    With ``pi_c`` the class's
    share of the learned weight, each class held to the prior's ``R m / C``
    at least:

    .. code-block:: text

        m = p_a + p_b,   d = |ln p_a - ln p_b|,   t = max(d - s_ab, 0)
        r = m^2 e^-t / (1 + e^-t)^2
        c = max(p_a p_b, min(pi_a, pi_b) m)
        E_row   = sum_{a<b} (min(r, c) v_ab + r (s_ab^2 - v_ab)) / 2
        E_share = sum_{a<b} pi_a pi_b u_ab^2 / 2
        serve  iff  E_row <= max_se^2 / 8   (and E_share too, under "log_odds")

    ``p_a p_b`` alone would be the pair's weight if the fitted probabilities
    were right. A thin fit's are overconfident exactly where its error is
    largest, so ``r`` reads the weight one standard error nearer to even
    odds. A class known from its count to be rare would then read as a likely
    one. A count places a class's level, so ``c`` holds the weight of
    ``v_ab``, the part of ``s_ab^2`` the thresholds have were the slopes
    known, to the class's share. It says nothing of the slopes, along which a
    rare class can be the likely one, so their part keeps ``r``. A row that
    departs from a feature that has not moved over the learned rows is
    withheld.

    **Where the reading is low.** The expected loss is read from the fit, so
    it can be under the true one, and then a row past the limit is served. At
    two classes a rare class alone places the slope, and a fit that has not
    yet seen it admits too little error: with one class 1% of the rows, a
    slope of 1.5 on one of 2 features and a half-life of 100 rows, 48% of
    rows are served where that class's true probability is 0.18, at 0.27
    nats against the limit's 0.125 (on 10 features 44%, at 0.31), and 1.2%
    where it is 0.50, at 2.2 nats. With more classes the common ones place
    the slope: at 4, the top one 0.5% of the rows, the same rows are served
    within the limit. A larger ``max_se`` serves more of the rows a short
    half-life withholds.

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
    if se_gate != "log_odds":
        model["se_gate"] = se_gate
    return _common(name, model, targets=[label], features=list(features), **common)
