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
    se_gate: Literal["link", "probability"] = "link",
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
        Prior strength ``R > 0`` (default ``1.0``), measured in rows of the
        weights' own scale (``1`` at unit weights). Each class is topped up to
        ``R / C`` pseudo-rows at the feature mean (preventing infinite
        thresholds on unseen classes), and a slope ridge of ``R`` rows in each
        feature's spread units ages with the stream once the start ends. Very
        small values (``<= 1e-9`` with an unseen class, or ``<= 0.01`` under
        ``"cloglog"`` when the top class is unseen) can stall batch convergence
        or withhold most rows. Without decay the ridge fades beside the
        accumulated weight; under decay both parts fade where every class is
        present.
    ``offset``
        Column added to each row's linear index ``eta = x' beta + offset`` with
        coefficient fixed at ``1``. Read as a feature: a null skips the row.
        Defaults to ``None``.
    ``max_state_bytes``
        Per-group byte cap on the start buffer (default ``262_144``, 256 KB;
        at most the bank's ``max_total_bytes``). Refused when too small for the
        start's first batch fit beside the frozen-row summary. If the start
        fills it, older rows are frozen into a quadratic summary and freed to
        stay within the cap.
    ``max_se``
        Serving-gate limit ``> 0`` (default ``1.0``): a row is served when its
        probabilities' expected excess log loss is at most ``max_se**2 / 8``
        nats, matching two even-odds classes whose log-odds standard error is
        ``max_se`` (see *Update equation*). Pass ``float("inf")`` to serve
        every row once a fit exists. Because excess log loss sums across
        classes, more classes or a short ``half_life`` require a larger
        ``max_se`` to serve the same share of rows. ``coef`` uses its own
        share-level check.
    ``se_gate``
        Which variance criterion the gate holds to ``max_se**2 / 8``, using
        :func:`glm`'s two modes: ``"link"`` (default) enforces both the
        row's expected excess log loss and the stream-share criterion on the
        link's scale, withholding sharp rows while their log-odds are
        uncertain; ``"probability"`` checks the row criterion alone, serving
        sharp rows earlier at the risk of overconfident errors after a signal
        drops or far along poorly identified feature directions. Emitted
        probabilities are identical under both modes; under ``"probit"`` and
        ``"cloglog"``, extreme-tail probabilities remain more sensitive to cut
        uncertainty than the link-scale gate alone reflects.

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

    A threshold gap that the step widens moves directly, while one it narrows
    shrinks by ``exp(step / gap)``, preserving strict ordering. ``t`` in
    ``(0, 1]`` maximizes the row's exact log-likelihood and prior beside the
    past rows' quadratic (``1`` whenever the full step does not overshoot).

    From the first batch fit onward, the cut values ``theta_j - eta`` have
    covariance ``V`` from ``(G + P)^{-1}``, giving pairwise log-odds variance
    ``s_ab^2 = (g_a - g_b)' V (g_a - g_b)`` where ``g_c`` is the gradient of
    ``ln p_c`` with respect to the cuts (with threshold-only part ``v_ab``).
    For ``"logit"``, ``u_ab^2 = s_ab^2``; for ``"probit"`` and ``"cloglog"``,
    ``u_ab^2`` evaluates ``f / (F (1 - F))`` at the cumulative stream shares
    ``pi_1 + ... + pi_j`` (each class floored at ``R m / C``):

    .. code-block:: text

        m = p_a + p_b,   d = |ln p_a - ln p_b|,   t = max(d - s_ab, 0)
        r = m^2 e^-t / (1 + e^-t)^2
        c = max(p_a p_b, min(pi_a, pi_b) m)
        E_row   = sum_{a<b} (min(r, c) v_ab + r (s_ab^2 - v_ab)) / 2
        E_share = sum_{a<b} pi_a pi_b u_ab^2 / 2
        serve  iff  E_row <= max_se^2 / 8   (and E_share too, under "link")

    Evaluating ``r`` one standard error closer to even odds guards thin,
    overconfident fits while ``c`` caps the threshold-only part at the stream's
    class shares. A row departing from a feature that has not varied over the
    learned rows is withheld.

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

    - :func:`multinomial` for unordered classes.
    - :func:`ew_class` and :func:`knn_classifier` for other classifiers.
    - :func:`glm` for two classes, or a count, with an intercept. With two
      classes, ``ordinal(link="logit")`` is ``glm(family="binomial")`` of
      the upper class with the intercept negated as the threshold, but
      ``ordinal(link="cloglog")`` gives ``P(upper) = exp(-exp(theta -
      eta))``: ``glm``'s binomial ``cloglog`` of the *lower* class with
      ``eta`` negated (R's ``polr`` and ``clm`` convention, and scipy's
      ``gumbel_l``).

    .. rubric:: Notes

    **Start buffer and state cap.** The start buffers initial rows and runs
    batch Newton fits with step halving at each doubling of their count until
    every threshold is identified to ``0.25`` SE, each row's leverage and the
    prior's information share are at most ``1/16``, and replaying the one-pass
    fit over the buffer agrees with the batch fit within ``0.25`` SE (or, under
    decay, the previous try's rows have faded to 7.5% of their weight). If
    ``max_state_bytes`` fills first, older rows are frozen as a quadratic
    summary at the current batch fit and freed, incremented in
    :meth:`ModelBank.summary <rheon.polars.ModelBank.summary>`'s
    ``refit_at_room``. If a clock gap or run of null labels decays accumulated
    weight below both one typical row and the incoming row's weight—or if a
    listed class underflows to zero probability at the feature mean (possible
    in ``"cloglog"``'s upper tail at very short half-lives)—the start
    re-initializes after predicting that row from the held fit.

    **One-pass approximation and rare classes.** Under short half-lives the
    one-pass update tracks close to, rather than exactly at, a weighted batch
    refit, and under ``"probit"`` and ``"cloglog"`` a row's score grows without
    bound deep in a tail. Because the gate reads variance from the current fit,
    a two-class stream with a very rare class can underestimate excess loss
    until enough rare-class rows identify the slope; with three or more
    classes, the common classes identify the shared slopes earlier.

    **A feature far from 0.** The fit does not depend on where a feature lies:
    once a feature's mean is more than 16 of its spreads from 0, the model
    reads it less a level near its rows, and moves the level when the mean has
    gone as far again. Probabilities at 1e9 spreads from 0 are some 1e-8 from
    the same rows' near 0. The reported thresholds are those of the features as
    given, so at such a level they are large numbers and carry the slopes'
    errors times the level. A feature that holds one value for the whole
    stream counts as a column of zeros, for nothing.

    **Cost and memory.** With ``k`` features and ``C`` classes, the parameter
    dimension is ``d = k + C - 1``: steady state stores the ``d x d``
    information matrix and its Cholesky factor (``O(d^2)`` bytes), ``8 k``
    bytes once a feature is read less a level, and the start buffer while
    active, and each learned row takes ``O(d^3)`` work.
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
    if se_gate != "link":
        model["se_gate"] = se_gate
    return _common(name, model, targets=[label], features=list(features), **common)
