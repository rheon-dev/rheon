"""The softmax logistic regression builder, :func:`multinomial`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, _checked, _common
from rheon._spec_words import quoted

_SKIPPED_WHEN_ABSENT["multinomial"] = frozenset({"ridge", "max_state_bytes"})


@_checked
def multinomial(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    ridge: float | None = None,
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
        The prior's strength ``R``, above ``0`` (default ``1``): ``R * m``
        pseudo-rows spread evenly over the classes at the features' mean,
        and a ridge on each class's slopes in units of each feature's spread,
        where ``m`` is the weights' own size. It keeps the fit finite where a
        class is empty or the classes separate, and it fades beside the rows'
        weight.
    ``fit_intercept``
        Give each class an intercept (default ``True``).
    ``max_state_bytes``
        Per-group cap in bytes on the buffer of first rows the start holds
        (default ``262_144``, 256 KB; at most the bank's
        ``max_total_bytes``). Refused when it holds fewer rows than the
        start's first try reads.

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
        first class's. Written as ``coef_every`` sets; null while the fit is
        withheld.
    ``weight_sum``
        The rows' weight before the row, decayed to it.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). Every field but
        ``weight_sum`` is withheld as ``not_identified`` until the rows
        identify every class's level.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead) or invalid shared parameter
        types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``classes``, duplicate or empty class names, no
        features and no intercept, a ``ridge`` not above ``0``, or a
        ``max_state_bytes`` too small for the start's first try.

    .. rubric:: Update equation

    With ``C`` classes, ``x~ = [1, x]`` (``x`` without an intercept) and each
    class's coefficients ``beta_c``, kept so that ``sum_c beta_c = 0``:

    .. code-block:: text

        z_c   = beta_c' x~
        p_c   = exp(z_c) / sum_d exp(z_d)
        class = argmax_c p_c, the first in classes on a tie

    The fit maximizes the decayed, weighted log-likelihood with the prior,

    .. code-block:: text

        l(beta) = sum_r lambda^{age_r} w_r ln p_{y_r}(x_r; beta) + ln pi(beta)

    one row at a time by a Newton step on the decayed information. In the
    first class's frame, ``theta_c = beta_c - beta_0`` for the classes after
    the first (statsmodels' ``MNLogit``'s coordinates), with ``q`` those
    classes' probabilities, ``P`` the prior's information there and ``g`` the
    row's weighted score plus the prior's gradient for those classes,

    .. code-block:: text

        G     <- lambda G + w (diag q - q q') kron x~ x~'
        theta <- theta + (G + P)^{-1} g
        beta  <- theta with beta_0 = 0, centered over the classes

    The full information is what lets the one-row fit follow the batch fit
    of the same rows ever closer as rows come. A cheaper information, one
    Gram shared by every class (Böhning's bound) or each class's diagonal
    block alone, leaves a gap of a fixed share of a standard error, or more,
    however long the stream.

    The start holds its first rows and fits them in a batch (Newton's method
    with step halving) at each doubling of their count. It ends once the
    rows determine the fit: every class's level is placed to a quarter of a
    standard error on the log-odds scale, no row decides the fit (each
    row's leverage, and the prior's share of the information, at most
    ``1/16``), and the one-row-at-a-time fit replayed over the same rows
    lies within a quarter of a standard error of the batch fit. Until a
    batch fit's rows place every class's level, every field but
    ``weight_sum`` is withheld as ``not_identified``; from then the
    one-row-at-a-time fit is reported while the start runs on. At
    ``max_state_bytes`` the start ends with the batch fit of the rows it
    holds, counted in ``ModelBank.summary()``'s ``refit_at_room``.

    State: ``8 (f (f + 1) / 2 + C k)`` bytes for the information and the
    coefficients, ``k`` the number of coefficients a class has and ``f = (C -
    1) k``, plus the start's buffer until it ends: on 20 features, 2.5 KB at
    two classes, 8 KB at three and 146 KB at ten. A row costs ``f^3 / 6``
    multiply-adds, the information's Cholesky factor.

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

    - :func:`glm` with ``family="binomial"`` for two classes, with an
      offset.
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
    return _common(name, model, targets=[label], features=list(features), **common)
