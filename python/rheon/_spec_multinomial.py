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
    se_gate: Literal["link", "probability"] = "link",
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
    takes the place of ``targets``. A row with a null label is predicted and
    teaches nothing; a non-null label outside ``classes`` is refused with a
    ``ValueError`` naming the row.

    ``features``
        Feature columns, at least one.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names: ``p_<class>`` fields and
        coefficients are written in their order. A non-null label outside
        ``classes`` is refused at fit time, naming the row.
    ``ridge``
        Prior strength ``R > 0`` (default ``1.0``), measured in rows of the
        weights' own scale (``1`` at unit weights). It keeps the fit finite
        when a class is unseen or classes separate: each class is topped up to
        ``R / C`` pseudo-rows at the feature mean (``C`` the number of
        classes), and a slope ridge of ``R`` rows in each feature's spread
        units ages with the stream once the start ends. Without decay the ridge
        fades beside the accumulated weight; under decay both parts fade where
        every class is present.
    ``offset``
        One column per class, in ``classes`` order, added to that class's score
        ``z_c = x' beta_c + o_c`` with coefficient fixed at ``1``. An offset
        shared identically across all classes cancels. Read as a feature: a
        null skips the row. Defaults to ``None``.
    ``fit_intercept``
        Give each class an intercept (default ``True``).
    ``max_state_bytes``
        Per-group byte cap on the start buffer (default ``262_144``, 256 KB;
        at most the bank's ``max_total_bytes``). Refused when too small for the
        information matrix or the start's first batch fit. If the start fills
        it, older rows are frozen into a quadratic summary and freed to stay
        within the cap.
    ``max_se``
        Serving-gate limit ``> 0`` (default ``1.0``): a row is served when its
        probabilities' expected excess log loss is at most ``max_se**2 / 8``
        nats, matching two even-odds classes whose log-odds standard error is
        ``max_se`` (see *Update equation*). Pass ``float("inf")`` to serve
        every row once a fit exists. Because excess log loss sums across
        classes, more classes or a short ``half_life`` (holding roughly
        ``1.44 * half_life`` rows of weight) require a larger ``max_se`` to
        serve the same share of rows. ``coef`` uses its own share-level check.
    ``se_gate``
        Which variance criterion the gate holds to ``max_se**2 / 8``, using
        :func:`glm`'s two modes: ``"link"`` (default) enforces both the
        row's expected excess log loss and the stream-share criterion, so rows
        with sharp fitted probabilities are still withheld while their log-odds
        are uncertain; ``"probability"`` checks the row criterion alone,
        serving sharp rows earlier at the risk of overconfident errors after a
        signal drops or far along poorly identified feature directions. Emitted
        probabilities are identical under both modes.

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

    ``x_bar`` is the learned feature mean, ``s_i`` is feature ``i``'s spread,
    ``m_c`` is class ``c``'s decayed weight, and ``a`` is the ridge's age
    (``1`` at each batch fit, multiplied by ``lambda`` on each row after the
    start). In the first class's reference frame ``theta_c = beta_c - beta_0``
    for ``c >= 1``, with ``q`` those classes' probabilities, ``P`` the prior
    information, and ``g`` the weighted score plus the prior gradient shift
    minus the second-order debiasing term ``w mu''[V_pre] x~ / 2`` from the
    pre-row contrast covariance ``V_pre``, each row takes one damped Newton
    step on the full decayed information:

    .. code-block:: text

        G     <- lambda G + w (diag q - q q') kron x~ x~'
        theta <- theta + t (G + P)^{-1} g
        beta  <- theta with beta_0 = 0, centered over the classes

    ``t`` in ``(0, 1]`` maximizes the row's exact log-likelihood and prior
    pseudo-rows beside the past rows' quadratic (``1`` whenever the full step
    does not overshoot).

    From the first batch fit onward, each contrast ``z_a - z_b`` has variance
    ``s_ab^2`` from ``(G + P)^{-1}`` (with intercept-only part ``v_ab``) and
    stream class share ``pi_c`` floored at ``R m / C``:

    .. code-block:: text

        m = p_a + p_b,   d = |z_a - z_b|,   t = max(d - s_ab, 0)
        r = m^2 e^-t / (1 + e^-t)^2
        c = max(p_a p_b, min(pi_a, pi_b) m)
        E_row   = sum_{a<b} (min(r, c) v_ab + r (s_ab^2 - v_ab)) / 2
        E_share = sum_{a<b} pi_a pi_b s_ab^2 / 2
        serve  iff  E_row <= max_se^2 / 8   (and E_share too, under "link")

    Evaluating ``r`` one standard error closer to even odds guards thin,
    overconfident fits while ``c`` caps the intercept-only contribution at the
    empirical class shares. A row departing from a feature that has not varied
    over the learned rows is withheld.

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
    - :func:`ordinal` for ordered classes.
    - :func:`ew_class` and :func:`knn_classifier` for other classifiers.

    .. rubric:: Notes

    **Start buffer and state cap.** The start buffers initial rows and runs
    batch Newton fits with step halving at each doubling of their count until
    every class level is identified to ``0.25`` log-odds SE, each row's
    leverage and the prior's information share are at most ``1/16``, and
    replaying the one-pass fit over the buffer agrees with the batch fit within
    ``0.25`` SE (or, under decay, the previous try's rows have faded to 7.5% of
    their weight). If ``max_state_bytes`` fills first, the oldest rows are
    frozen at a Firth bias-reduced expansion center as a quadratic summary,
    leaving a quarter of the post-freeze room free, and incremented in
    :meth:`ModelBank.summary <rheon.polars.ModelBank.summary>`'s
    ``refit_at_room``. If a clock gap or run of null labels decays accumulated
    weight below both one typical row and the incoming row's weight, the start
    re-initializes after predicting that row from the held fit.

    **One-pass approximation and rare classes.** Keeping the full block
    information ``G`` lets the one-pass update converge toward the batch
    maximum without the fixed bias of Böhning or block-diagonal bounds; under
    very short half-lives it stays close to, rather than identical to, an exact
    weighted batch refit. Because the serving gate estimates variance from the
    current fit, it can underestimate excess loss along a rare class's slope
    until enough observations of that class arrive.

    **A feature far from 0.** With an intercept, the fit does not depend on
    where a feature lies: once a feature's mean is more than 16 of its spreads
    from 0, the model reads it less a level near its rows, and moves the level
    when the mean has gone as far again. Probabilities at 1e9 spreads from 0
    are some 1e-8 from the same rows' near 0. The reported intercepts are those
    of the features as given, so at such a level they are large numbers and
    carry the slopes' errors times the level. A feature that holds one value
    for the whole stream counts as a column of zeros. With ``fit_intercept=False`` a
    feature's level is part of the model and is kept as given. The slope's
    ridge then grows with a feature's distance from 0 past 1,000 spreads and
    pulls the slope toward 0.

    **Cost and memory.** With ``n`` features, ``k`` coefficients per class, and
    ``f = (C - 1) k``, steady state takes
    ``8 (f (f + 1) / 2 + 2 C k + 2 n + C)`` bytes (plus ``8 C`` with offsets,
    and ``8 n`` once a feature is read less a level),
    alongside ``8 f (f + 1) / 2 + 24 (C - 1) f`` bytes for the gate's Cholesky
    factor and solves (plus the start buffer until it finishes). Each learned
    row performs an ``f^3 / 6`` multiply-add Cholesky factorization and
    ``C - 1`` triangular solves for the gate (twice that under decay).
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
    if se_gate != "link":
        model["se_gate"] = se_gate
    return _common(name, model, targets=[label], features=list(features), **common)
