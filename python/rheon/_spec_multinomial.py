"""The softmax logistic regression builder, :func:`multinomial`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, _checked, _common
from rheon._spec_words import quoted

_SKIPPED_WHEN_ABSENT["multinomial"] = frozenset(
    {"ridge", "max_state_bytes", "max_se", "se_gate", "offset"}
)


@_checked
def multinomial(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    ridge: float | None = None,
    offset: list[str] | None = None,
    max_se: float = 1.0,
    se_gate: Literal["log_odds", "probability"] = "log_odds",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Unordered classes from the features by softmax logistic regression.

    Use it for a label of two or more classes with no order between them: a
    product category, a market regime, the side of the next trade. Each class
    has its own intercept and slopes, and a row's probabilities are their
    softmax, the model statsmodels' ``MNLogit`` and scikit-learn's
    ``LogisticRegression`` fit in a batch. Use :func:`ew_class` for a linear
    discriminant of the same rows, and :func:`knn_classifier` or a tree for
    boundaries that are not linear in the features.

    .. rubric:: Parameters

    Shared stream parameters are documented in :mod:`rheon.spec`; ``label``
    takes the place of ``targets``. A row with a null label, or a label
    outside ``classes``, is predicted and teaches nothing.

    ``features``
        Feature columns; none with ``fit_intercept=True`` fits the classes'
        shares alone.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names: the ``p_<class>`` fields
        and the coefficients are written in their order.
    ``ridge``
        The prior's strength ``R``, above ``0`` (default ``1``), in rows of
        the weights' own size (``1`` at unit weights). It keeps the fit
        finite where a class is empty or the classes separate, in two parts.
        Each class is topped up to ``R/C`` rows of its own at the features'
        mean (``C`` the classes), so a class the rows hold at that weight
        gets none, and one no row has taken gets ``R/C`` of a row, its share
        that rather than zero. A ridge of ``R`` rows holds the slopes in
        units of each feature's spread; it ages with the rows once the start
        has ended, as a row learned then does. Without a half-life the ridge
        fades beside the rows' weight; under one both parts fade where the
        classes are all present.
    ``offset``
        One column a class, in the order of ``classes``, added to that
        class's score, ``z_c = x' beta_c + o_c``, with its coefficient held
        at ``1``: a known utility of the class at the row. An offset the
        same for every class cancels. Read as a feature is: a null skips the
        row. Defaults to ``None``.
    ``fit_intercept``
        Give each class an intercept (default ``True``).
    ``max_state_bytes``
        Per-group cap in bytes on the buffer of first rows the start holds
        (default ``262_144``, 256 KB; at most the bank's
        ``max_total_bytes``). Refused when it holds fewer rows than the
        start's first try reads, or the information alone takes more. A
        start that fills it keeps it, freeing its oldest rows, for as long
        as it runs.
    ``max_se``
        The gate's limit (default ``1``): a row is served where its
        probabilities' expected excess log loss is at most ``max_se**2 / 8``
        nats, what two classes at even odds have when their log-odds'
        standard error is ``max_se`` (see the update equation). Above ``0``;
        ``float("inf")`` serves every row of a fit. It is one tolerance
        whatever the number of classes, and the loss adds over them, so with
        more classes each contrast must be surer: at 8 even classes a
        squared standard error of at most ``4/7``. A half-life of ``h`` rows
        holds about ``1.44 h`` rows' weight, so a short one serves few rows:
        at 3 even classes and 3 features, about 1% at ``h = 5``, 22% at 10,
        62% at 20, 97% at 50 and all but 0.1% at 100, withholding first the
        rows whose probabilities are worst (at ``h = 20`` an excess log loss
        of 0.094 nats, against 0.052 on the rows served). A larger ``max_se``
        serves more. ``coef`` has a stricter test of its
        own.
    ``se_gate``
        What the gate holds to ``max_se**2 / 8``, by :func:`glm`'s two words:
        ``"log_odds"`` (the default) the row's expected excess log loss and
        the same with each class at its share of the stream, so a row the
        features place sharply is withheld while its log-odds are unsure;
        ``"probability"`` the row's alone, which serves it. ``"probability"``
        serves many such rows wrongly for about one half-life after a signal
        dies: at 2 classes, 2 features and a half-life of 20 rows, with steep
        slopes that dropped to 0, a quarter of the next 20 rows, at 2.7 nats. It
        also serves some rows far out along a direction the learned rows
        barely place, confidently and wrongly: at 2 even classes and the same
        half-life, 1.8% of rows 10 standard deviations out across the slope,
        at 3.3 nats, and 10.5% at 40, at 11.4, where the default serves none.
        The probabilities emitted are the same under both.

    .. rubric:: Output

    One output column named after the spec, holding these fields per row,
    read before the row is learned (see `docs/OUTPUTS.md#multinomial
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#multinomial>`_):

    ``class``
        The class of the largest probability (the earliest in ``classes`` on
        a tie), an ``Enum`` of ``classes``.
    ``p_<class>``
        Each class's probability, summing to ``1``.
    ``coef``
        Each class's intercept and slopes in turn, named
        ``<class>.intercept`` and ``<class>.<feature>``
        (:meth:`ModelBank.coef <rheon.polars.ModelBank.coef>`'s ``term``),
        centered so each term sums to ``0`` over the classes, as scikit-learn
        states them; statsmodels' ``MNLogit`` reports each class's less the
        first class's. Written as ``coef_every`` sets. A coefficient is a
        log-odds, and a class the rows do not place has none, so it is null
        until the learned rows, decayed, place every class's share to
        ``max_se`` on the log-odds scale (``1/(n - 1/2) + 1/(N - n - 1/2) <=
        max_se**2``, ``n`` the effective count of rows in the class and ``N``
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
        predicted, as after any change the rows have not shown yet.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead) or invalid shared parameter
        types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``classes``, duplicate or empty class names, no
        features and no intercept, a ``ridge`` or ``max_se`` not above
        ``0``, an unknown ``se_gate``, an ``offset`` that does not name one column a class apart
        from the features, or a ``max_state_bytes`` too small for the
        information or the start's first try.

    .. rubric:: Update equation

    With ``C`` classes, ``x~ = [1, x]`` (``x`` without an intercept), each
    class's coefficients ``beta_c``, kept so that ``sum_c beta_c = 0``, and
    its offset ``o_c`` (``0`` without one):

    .. code-block:: text

        z_c   = beta_c' x~ + o_c
        p_c   = exp(z_c) / sum_d exp(z_d)
        class = argmax_c p_c, the first in classes on a tie

    The fit follows the maximum of the decayed, weighted log-likelihood with
    the prior,

    .. code-block:: text

        l(beta) = sum_r lambda^{age_r} w_r ln p_{y_r}(x_r; beta) + ln pi(beta)
        ln pi   = sum_c kappa_c ln p_c(x_bar) - a sum_c sum_i R m s_i beta_ci^2 / 2
        kappa_c = max(R m / C - m_c, 0)

    ``x_bar`` the learned rows' mean, ``s_i`` feature ``i``'s spread,
    ``m_c`` the class's decayed weight and ``a`` the ridge's age (``1`` at
    each batch fit, times ``lambda`` on each row after the start). It is
    fitted in one pass, one row at a time, by a Newton step on the decayed
    information, so under a short half-life it is near that maximum and not
    at it: at 4 even classes and 10 features its excess log loss was 0.065
    nats against a batch fit's 0.063 at a half-life of 100 rows, 0.30 against
    0.24 at 20 and 0.72 against 0.41 at 5, and 0.0034 for both without one.
    Where the features nearly separate the classes (slopes five times those,
    a half-life of 20) it was the better of the two, 0.14 against 0.29.
    In the first class's frame, ``theta_c = beta_c - beta_0`` for the
    classes after the first (statsmodels' ``MNLogit``'s coordinates), with
    ``q`` those classes' probabilities, ``P`` the prior's information there
    and ``g`` the row's weighted score plus the prior's gradient's move less
    the second-order debiasing shift ``w mu''[V_pre] x~ / 2`` read from the
    pre-row contrast covariance ``V_pre``,

    .. code-block:: text

        G     <- lambda G + w (diag q - q q') kron x~ x~'
        theta <- theta + t (G + P)^{-1} g
        beta  <- theta with beta_0 = 0, centered over the classes

    ``t`` in ``(0, 1]`` is the scale along the step that maximizes the row's
    own log-likelihood and the prior's pseudo-rows, each read exactly,
    beside the past rows' quadratic: ``1`` wherever the full step does not
    overshoot. The full information is what lets the one-row fit follow the
    batch fit of the same rows ever closer as rows come. A cheaper
    information, one Gram shared by every class (Böhning's bound) or each
    class's diagonal block alone, leaves a gap of a fixed share of a
    standard error, or more, however long the stream.

    The start holds its first rows and fits them in a batch (Newton's method
    with step halving) at each doubling of their count. It ends once the
    rows determine the fit: every class's level is placed to a quarter of a
    standard error on the log-odds scale, no row decides the fit (each
    row's leverage, and the prior's share of the information, at most
    ``1/16``), and the one-row-at-a-time fit replayed over the same rows
    lies within a quarter of a standard error of the batch fit. Under a
    half-life it ends too where the rows of its last try have faded to 7.5%
    of their weight, as more rows then add nothing. These rules end the
    start; they do not decide what is served. Where the learned rows,
    decayed by a clock gap or a stretch of null labels, weigh less than one
    row of their own and less than the row
    about to be learned, the fit starts again as a new stream does; that
    row's prediction is the held fit's. A start that fills
    ``max_state_bytes`` before its replay passes keeps the room: its oldest
    rows are frozen at a Firth bias-reduced expansion center as the quadratic
    their log-likelihood has there, leaving a quarter of the usable
    post-freeze room free, until a later try's replay passes; it is
    counted in ``ModelBank.summary()``'s ``refit_at_room``.

    **What is served.** From the first batch fit a row's probabilities are
    served where the log loss they are expected to add, in nats, over the
    true ones' is at most ``max_se**2 / 8``: what two classes at even odds
    lose when their log-odds have a standard error of ``max_se``. Each contrast ``z_a - z_b``
    has at the row the variance ``s_ab^2``, read from ``(G + P)^{-1}`` as
    :func:`glm` reads its index's.
    With ``pi_c`` the class's
    share of the learned weight, each class held to the prior's ``R m / C``
    at least:

    .. code-block:: text

        m = p_a + p_b,   d = |z_a - z_b|,   t = max(d - s_ab, 0)
        r = m^2 e^-t / (1 + e^-t)^2
        c = max(p_a p_b, min(pi_a, pi_b) m)
        E_row   = sum_{a<b} (min(r, c) v_ab + r (s_ab^2 - v_ab)) / 2
        E_share = sum_{a<b} pi_a pi_b s_ab^2 / 2
        serve  iff  E_row <= max_se^2 / 8   (and E_share too, under "log_odds")

    ``p_a p_b`` alone would be the pair's weight if the fitted probabilities
    were right. A thin fit's are overconfident exactly where its error is
    largest, so ``r`` reads the weight one standard error nearer to even
    odds. A class known from its count to be rare would then read as a likely
    one. A count places a class's level, so ``c`` holds the weight of
    ``v_ab``, the part of ``s_ab^2`` the intercepts have were the slopes
    known, to the class's share. It says nothing of the slopes, along which a
    rare class can be the likely one, so their part keeps ``r``. A row that
    departs from a feature that has not moved over the learned rows is
    withheld.

    **Where the reading is low.** The expected loss is read from the fit, so
    it can be under the true one, and then a row past the limit is served. A
    fit that has not yet seen a rare class's slope admits too little error
    along it: at 2 classes, one 1% of the rows with a slope of 1.5 on one of
    2 features, and a half-life of 100 rows, 30% of rows are served where
    that class's true probability is 0.25, at 0.20 nats against the limit's
    0.125 (on 10 features 19%, at 0.27), and 1% where it is 0.60, at 1.6
    nats. Weighing the slopes' part whole costs served rows under a short
    half-life: at 4 classes, one 1% of the rows, 2 features and a half-life
    of 20 rows, 67% are served, 91% at ``max_se=1.5`` and 98% at ``2``;
    ``se_gate="probability"`` serves the 67% too.

    State: ``8 (f (f + 1) / 2 + 2 C k + 2 n + C)`` bytes (``C`` more with
    offsets), ``k`` the number of coefficients a class has, ``n`` the
    features and ``f = (C - 1) k``, plus the factor the gate reads and its
    solves, ``8 f (f + 1) / 2 + 24 (C - 1) f`` bytes, and the start's buffer until it ends: on 20
    features, 2.9 KB at two classes, 8.6 KB at three and 147 KB at ten,
    each beside its factor. A row costs
    ``f^3 / 6`` multiply-adds, the information's Cholesky factor, and the
    gate ``C - 1`` triangular solves (twice that under a half-life).

    .. rubric:: Examples

    Three classes drawn from a softmax of two features:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        n = 20_000
        x0 = rng.normal(size=n)
        x1 = rng.normal(size=n)
        z = np.stack([0 * x0, 0.5 + 1.0 * x0 - 0.5 * x1, -0.5 - 0.8 * x0 + 1.2 * x1], axis=1)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        kind = np.array(["a", "b", "c"])[(rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)]
        frame = pl.DataFrame({"x0": x0, "x1": x1, "kind": kind})

        spec = rp.spec.multinomial(
            "softmax", features=["x0", "x1"], label="kind",
            classes=["a", "b", "c"], half_life=float("inf"),
        )
        bank = rp.ModelBank([spec])
        bank.fit(frame)
        coef = dict(bank.coef().select("term", "coef").rows())
        print([round(coef[f"{c}.{t}"] - coef[f"a.{t}"], 2)
               for c in ("b", "c") for t in ("intercept", "x0", "x1")])

    .. code-block:: text

        [0.53, 0.98, -0.47, -0.45, -0.77, 1.2]

    Each class's coefficients less the first class's, statsmodels' form:
    the 0.5, 1.0 and -0.5, and the -0.5, -0.8 and 1.2 the rows were drawn
    with, each within about two of the fit's standard errors (0.02 to 0.03
    at 20,000 rows).

    .. rubric:: See also

    - :func:`glm` with ``family="binomial"`` for two classes.
    - :func:`ew_class` and :func:`knn_classifier` for other classifiers.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: multinomial() takes no targets, since label names the "
            "column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {"type": "multinomial", "classes": classes}
    # Written only away from its default, as the Rust spec leaves it out
    # when absent.
    if ridge is not None:
        model["ridge"] = ridge
    if offset is not None:
        model["offset"] = list(offset)
    if max_se != 1.0:
        model["max_se"] = max_se
    if se_gate != "log_odds":
        model["se_gate"] = se_gate
    return _common(name, model, targets=[label], features=list(features), **common)
