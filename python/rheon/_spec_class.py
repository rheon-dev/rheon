"""The classifier's builder, :func:`ew_class`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common
from rheon._spec_words import quoted


@_checked
def ew_class(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    covariance_type: Literal["full", "tied", "diag"] = "full",
    precision_prior: float | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    snapshot_every: float | Duration | None = None,
    max_rows_between_snapshots: int | None = None,
    window_budget: dict[Literal["thin", "refuse"], float] | None = None,
    priors: dict[str, float] | list[float] | None = None,
    reg_param: float | None = None,
    var_smoothing: float | None = None,
    shrinkage: Literal["ledoit_wolf", "oas"] | float | None = None,
    shrinkage_target: Literal["diagonal", "identity"] | list[list[float]] | None = None,
    likelihood: Literal[
        "gaussian", "multinomial", "bernoulli", "complement", "categorical"
    ] = "gaussian",
    alpha: float | None = None,
    binarize: float | None = None,
    norm: bool | None = None,
    n_categories: list[int] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Classifier built on per-class exponentially weighted moments or counts.

    Use it to predict a class from ``label`` using posterior predictive
    Student-t discriminant analysis (``covariance_type="full"`` for QDA,
    ``"tied"`` for LDA, or ``"diag"`` for Gaussian naive Bayes) or one of four
    discrete naive Bayes ``likelihood`` modes on counts, indicators, or
    category codes (``"multinomial"``, ``"bernoulli"``, ``"complement"``,
    ``"categorical"``). Use :func:`multinomial` or :func:`ordinal` for
    discriminative logistic models, :func:`hoeffding_tree_classifier` for
    nonlinear boundaries, or :func:`hmm` for unlabeled regimes.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. This
    model takes ``label`` instead of ``targets``, ignores ``fit_intercept``,
    and refuses residual diagnostics and ``emit_feature_health``. A row with a
    null ``label`` still emits predictions and advances the clock without
    learning into any class.

    ``features``
        Numeric feature columns modeled per class (continuous features under
        ``likelihood="gaussian"``, non-negative counts under ``"multinomial"``
        or ``"complement"``, thresholded values under ``"bernoulli"``, or
        integer category codes under ``"categorical"``). Required and
        non-empty.
    ``label``
        Column holding each row's class, read as text (so integer columns use
        strings such as ``["0", "1"]`` and booleans use ``["true", "false"]``).
        Required and must not appear in ``features``.
    ``classes``
        Every valid class value in the order ``p_<class>`` fields are emitted.
        Required, at least two unique non-empty strings; unseen non-null values
        during learning raise a ``ValueError`` naming the row.
    ``covariance_type``
        Covariance structure across ``k`` features under
        ``likelihood="gaussian"``: ``"full"`` (default, per-class covariance
        for QDA, ``O(C k^3)`` per row), ``"tied"`` (prior-weighted pooled
        covariance for LDA, ``O(k^3)`` per row), or ``"diag"`` (diagonal
        variances only for Gaussian naive Bayes, ``O(C k)`` per row). Ignored
        by discrete likelihoods (``"tied"`` is refused there).
    ``precision_prior``
        Fading ridge added to every class covariance (in squared feature units)
        so a newly seen class is invertible immediately and the ridge washes
        out as weight grows. Required (finite and positive) under default
        Gaussian Student-t scoring; defaults to ``0.0`` (accepting ``>= 0``)
        when ``reg_param`` or ``var_smoothing`` is set. Refused under a
        discrete ``likelihood``, which uses ``alpha``.
    ``window_size``
        Hard window dropping rows at or beyond this age from every class's
        moments, in clock units (or a duration on a temporal clock).
        ``weight_sum`` and ``min_weight`` read the weight inside the hard
        window. Default ``None``.
    ``closed``
        Boundary inclusion for ``window_size``: ``"right"`` (default, excludes
        rows at exact age ``window_size``) or ``"both"`` (includes them).
        Refused without ``window_size``.
    ``snapshot_every``
        Clock spacing between hard-window snapshots, in clock units (or a
        duration on a temporal clock), matching :func:`ewridge`. Refused
        without ``window_size``. Default ``None``.
    ``max_rows_between_snapshots``
        Maximum learned rows between hard-window snapshots (at least 1),
        matching :func:`ewridge`. Refused without ``window_size``. Default
        ``None``.
    ``window_budget``
        Single-key dict ``{"thin": mib}`` or ``{"refuse": mib}`` bounding
        hard-window snapshot memory in MiB, matching :func:`ewridge`. Refused
        without ``window_size``. Default ``None``.
    ``priors``
        Fixed class prior probabilities replacing empirical weights
        ``n_c / sum n``: a list aligned with ``classes`` or a dict keyed by
        class names, positive and summing to 1. Default ``None`` uses empirical
        class shares.
    ``reg_param``
        Non-fading covariance regularizer in ``[0, 1]`` blending
        ``(1 - reg_param) * C_c + reg_param * I``, matching scikit-learn's
        ``QuadraticDiscriminantAnalysis(reg_param=...)``. Setting ``reg_param``
        switches scoring from the default posterior predictive Student-t to
        scikit-learn's plug-in Gaussian at the running moments (faster, but
        overconfident while a class has few rows). Refused alongside
        ``var_smoothing``, ``shrinkage``, or a discrete ``likelihood``. Default
        ``None``.
    ``var_smoothing``
        Non-fading variance floor for ``covariance_type="diag"`` (finite and
        non-negative), adding ``var_smoothing * max_i total_var_i`` (pooled via
        the law of total variance) to each class variance, matching
        scikit-learn's ``GaussianNB(var_smoothing=...)``. Setting
        ``var_smoothing`` switches scoring from the default Student-t to
        scikit-learn's plug-in Gaussian (faster, but overconfident on young
        classes). Refused on ``"full"`` or ``"tied"``, alongside ``reg_param``,
        or under a discrete ``likelihood``. Default ``None``.
    ``shrinkage``
        Covariance shrinkage applied before ``precision_prior`` under Gaussian
        Student-t scoring: ``"ledoit_wolf"`` or ``"oas"`` (estimated from
        running moments), or a fixed intensity in ``[0, 1]``. Under ``"tied"``,
        pools class covariances first and shrinks once at the pooled Kish
        effective size. Refused under ``covariance_type="diag"``, alongside
        ``reg_param``, under a discrete ``likelihood``, or (for
        ``"ledoit_wolf"``) alongside ``window_size``. Default ``None``.
    ``shrinkage_target``
        Target matrix when ``shrinkage`` is set: ``"diagonal"`` (default,
        ``diag(C_c)`` with correlation-matrix intensity excluding diagonal
        self-variance, keeping discriminants equivariant to per-feature
        rescaling), ``"identity"`` (``(tr(C_c) / p) * I``), or a fixed
        symmetric positive-semidefinite ``k x k`` matrix (allowed only with a
        float ``shrinkage``). Refused without ``shrinkage``.
    ``likelihood``
        Class likelihood family: ``"gaussian"`` (default, Student-t or plug-in
        Gaussian with shape ``covariance_type``), or one of four discrete naive
        Bayes estimators on decayed weighted counts matching scikit-learn's
        namesakes with ``sample_weight`` equal to decayed row weight:
        ``"multinomial"`` (non-negative counts), ``"bernoulli"`` (indicators
        ``x > binarize``), ``"complement"`` (non-negative counts scored against
        complement classes, without a class prior), or ``"categorical"``
        (integer codes below ``n_categories``). Discrete likelihoods run in
        ``O(C k)`` time and refuse ``precision_prior``, ``reg_param``,
        ``var_smoothing``, ``shrinkage``, and ``covariance_type="tied"``. Rows
        with negative counts or out-of-range category codes emit null
        predictions with ``withheld_reason`` ``"feature_negative"`` or
        ``"feature_not_a_category"`` and learn with weight 0.
    ``alpha``
        Additive smoothing count of a discrete ``likelihood`` (finite and positive),
        scikit-learn's ``alpha``; it does not decay. Default ``1.0``.
    ``binarize``
        Threshold of ``likelihood="bernoulli"``: a feature above it reads as 1, else 0.
        Default ``0.0``.
    ``norm``
        ``likelihood="complement"``'s second normalization of the weights (scikit-learn's
        ``norm``). Default ``False``.
    ``n_categories``
        One count of categories per feature, required under
        ``likelihood="categorical"``: a feature's value is its code, an integer from 0 to
        its count less one. Each class keeps one count per category, so its state is
        ``24 * sum(n_categories)`` bytes (plus about 100) where the other discrete
        likelihoods keep ``24 * k``; the classes together are held to
        ``max_state_bytes``, by default the larger of 256 KiB and the multinomial
        state at the same width.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row, all
    except ``coef`` read before learning the row. `docs/OUTPUTS.md#ew_class
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ew_class>`_ lists
    every field's type and null conditions:

    ``class``
        Most probable class as an ``Enum`` in ``classes`` order (first on ties). Null
        before ``min_weight`` or before any labeled row is seen.
    ``p_<class>``
        Posterior probability for each class in ``classes`` order, summing to 1. A class
        not yet seen has its ``priors`` entry, or else ``1 / C`` of one row's share; 0.0
        under ``reg_param``, ``var_smoothing`` or a discrete ``likelihood``.
    ``weight_sum``
        Decayed accumulated weight before the current row across all accepted rows
        (whether ``label`` is null or not), or inside the hard window.
    ``settled_frac``
        Progress toward steady state under decay before the row, or null without decay.
    ``withheld_reason``
        Standard readiness field (:mod:`rheon.spec`), reporting ``"below_min_weight"``
        until the labeled rows meet ``min_weight`` (by their Kish size under
        the default) and null thereafter.
    ``coef``
        Post-row class means in ``classes`` order, one entry per feature (null for
        unseen classes). Named by :func:`coef_index` as ``(class, feature)``. Under a
        discrete ``likelihood``, each class's mean of what it counts: the mean count
        (multinomial, complement), the share of rows above ``binarize`` (Bernoulli), or
        the share of rows in each category, one entry per category named
        ``"<feature>=<code>"`` (categorical).

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` is passed instead of ``label``.
    - ``ValueError`` for fewer than two, duplicate, or empty ``classes``; ``label`` in
      ``features``; invalid ``covariance_type``, ``precision_prior``, ``priors``,
      ``reg_param``, ``var_smoothing``, hard-window options, or ``shrinkage`` /
      ``shrinkage_target`` combinations; refused residual switches; or (during learning)
      a row whose ``label`` is not in ``classes``.

    .. rubric:: Update equation

    With row features ``x``, weight ``w``, step decay
    ``λ = 0.5 ** (Δclock / half_life)``, and per-class weight ``n_c``, mean ``mu_c``,
    centered covariance ``C_c``, and prior scale ``s_c``:

    .. code-block:: text

        pi_c    = n_c / sum_c' n_c'
        k_c     = n_c**2 / (sum of the class's squared decayed weights)    (rows, by Kish)
        N       = (sum_c n_c)**2 / (sum of every class's)
        omega_c = precision_prior * s_c
        M_c     = C_c + omega_c * I                            (its diagonal under "diag")
        d_eff   = max(N - sum_c pi_c * N / k_c, 1)
        M_pool  = sum_c pi_c * ((N / d_eff) * C_c + omega_c * I)   ("full"/"diag" unbiased prior)
        P       = (N * M_pool + (k + 2) * diag(M_pool)) / (N + k + 2)
        M_tied  = sum_c pi_c * M_c
        P_tied  = (N * M_tied + (k + 2) * diag(M_tied)) / (N + k + 2)
        t_c     = mean_i C_c[i, i] / sum_c' pi_c' C_c'[i, i]
        tau_c   = exp(u) at the root of k_c * t_c * exp(-u) - (k_c - 1) - 3 * u
        "full"  nu = k_c + k + 1,   S_c = (k_c * M_c + (k + 2) * tau_c * P) / nu * (1 + 1 / k_c)
        "tied"  nu = max(N - sum_c pi_c * N / k_c, 0) + 3
                S_c = (N + k + 2) * P_tied / nu * (1 + 1 / k_c)
        "diag"  "full" at k = 1 (nu = k_c + 2, prior weight 3), one feature at a time
        q_c     = (N * pi_c + 1 / C) / (N + 1)                             (or the fixed priors)
        l_c     = ln q_c + ln t_nu(x; mu_c, S_c)                           (multivariate Student t)
        p_c     = q_c if class c is not yet seen, else its part of the rest by exp(l_c)

    ``k`` is the number of features and ``C`` of classes. Under ``reg_param`` or
    ``var_smoothing`` the score is scikit-learn's,
    ``l_c = ln pi_c - 0.5 * ln det M_c - 0.5 * (x - mu_c)' M_c**(-1) (x - mu_c)``.
    Under ``shrinkage``, ``C_c`` is replaced by ``(1 - s) * C_c + s * T`` before adding
    ``omega_c * I``. Under a discrete ``likelihood``, with ``N_c = λ * n_c`` and
    ``S_cj = λ * n_c * mu_cj`` the class's weight and count of slot ``j`` decayed to the
    row (``mu_cj`` the class's mean of what slot ``j`` counts), ``p`` features and
    ``m_j`` categories of feature ``j``:

    .. code-block:: text

        multinomial  l_c = ln pi_c + sum_j x_j * (ln(S_cj + alpha) - ln(sum_i S_ci + alpha * p))
        bernoulli    l_c = ln pi_c + sum_j [b_j * ln(S_cj + alpha)
                           + (1 - b_j) * ln(N_c - S_cj + alpha)] - p * ln(N_c + 2 * alpha),
                     b_j = 1 if x_j > binarize else 0
        complement   r_cj = sum_c' S_c'j - S_cj + alpha,   L_cj = ln(r_cj / sum_i r_ci)
                     l_c = -sum_j x_j * L_cj      (norm: sum_j x_j * L_cj / sum_i L_ci)
        categorical  l_c = ln pi_c + sum_j [ln(S_c,j,x_j + alpha) - ln(N_c + alpha * m_j)]

    The slots are the features (multinomial, complement), their indicators
    ``b_j`` (Bernoulli), or one indicator per category (categorical). Then the row's
    class ``c`` learns ``x`` while every other class ``c'`` decays:

    .. code-block:: text

        n_c        <- λ * n_c + w
        mu_c       <- mu_c + (w / n_c) * (x - mu_c)
        C_c        <- weighted Welford on (x - mu_c_old)(x - mu_c_new)'
        s_c        <- s_c * λ * n_c_old / (λ * n_c_old + w)     (1 on first row of c)
        n_c'       <- λ * n_c'                                  (every other class c')
        weight_sum <- λ * weight_sum + w

    .. rubric:: Examples

    This example fits a two-class linear discriminant classifier (``"tied"``) and
    predicts class probabilities at both planted means:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        lab = rng.choice(["a", "b"], 4_000)
        x0 = np.where(lab == "a", 0.0, 2.0) + rng.standard_normal(4_000)
        x1 = np.where(lab == "a", 0.0, 1.0) + rng.standard_normal(4_000)
        pl.DataFrame({"x0": x0, "x1": x1, "lab": lab}).write_parquet("classes.parquet")

        cl = rp.spec.ew_class(
            "cl", features=["x0", "x1"], half_life=float("inf"),
            label="lab", classes=["a", "b"],
            covariance_type="tied",               # one shared covariance: a linear boundary
            precision_prior=0.1,                  # lets a class be predicted from its first row
        )
        bank = rp.ModelBank([cl])
        bank.fit(pl.scan_parquet("classes.parquet"))          # learn every row, keep no output
        means = bank.coef().pivot(on="term", index="class", values="coef")
        for r in means.iter_rows(named=True):
            print(f"class {r['class']}: mean ({r['x0']:.2f}, {r['x1']:.2f})")
        new = pl.DataFrame({"x0": [0.0, 2.0], "x1": [0.0, 1.0], "lab": [None, None]})
        for r in bank.predict(new).unnest("cl").iter_rows(named=True):
            print(f"at ({r['x0']:g}, {r['x1']:g}): class {r['class']}, p_b {r['p_b']:.2f}")

    .. code-block:: text

        class a: mean (0.01, -0.01)
        class b: mean (1.98, 1.00)
        at (0, 0): class a, p_b 0.08
        at (2, 1): class b, p_b 0.92

    .. rubric:: See also

    - :func:`ew_cov`, for single-population exponentially weighted moments and shrinkage.
    - :func:`hoeffding_tree_classifier`, for nonlinear incremental decision trees.
    - :func:`hmm`, for hidden regimes with no label column.
    - :func:`kmeans`, for unsupervised clustering.

    .. rubric:: Notes

    **Student-t calibration vs. plug-in speed.** A plug-in Gaussian treats
    running moments as exact, producing extreme log-loss penalties while a
    class has few rows. By default, ``ew_class`` scores each Gaussian class by
    its posterior predictive multivariate Student-t density under a conjugate
    Normal-Inverse-Wishart prior (Murphy, 2007) with ``nu_0 = 2k + 1`` degrees
    of freedom and scale matrix ``(k + 2) * tau_c * P``, where ``tau_c`` carries
    3 prior rows on its log. For a class spread like the pool the scale matrix
    ``S_c`` then averages the true covariance times ``1 + 1 / k_c`` at any number
    of rows and features. Its tails narrow toward a Gaussian as class
    counts grow; while counts are small, the class with the fewest rows has the
    heaviest tails and attracts far outliers. Setting ``reg_param`` or
    ``var_smoothing`` switches to scikit-learn's plug-in Gaussian (faster when
    classes are already well-populated, or when strict scikit-learn parity is
    required), and switching ``covariance_type`` from ``"full"`` to ``"tied"``
    or ``"diag"`` drops per-row work from ``O(C k^3)`` to ``O(k^3)`` or
    ``O(C k)``.

    **Shrinkage and memory.** Under ``shrinkage`` with default
    ``shrinkage_target="diagonal"``, intensity is estimated from off-diagonal
    correlation entries (excluding diagonal self-variance), keeping
    discriminants equivariant to feature rescaling. Under
    ``covariance_type="tied"``, class covariances are pooled before shrinking
    once at the pooled Kish effective size rather than over-shrinking per
    class. ``precision_prior`` is always added after shrinkage so single-row
    classes remain nonsingular. Shrinkage adds 8 bytes per class, plus
    ``4 * p * (3 * p + 1)`` bytes for ``"ledoit_wolf"`` with ``"diagonal"``
    (``8 * (p + 1)`` with ``"identity"``).

    **Prior scale and weight invariance.** ``s_c`` starts at 1 on a class's
    first row and shrinks as ``λ * n_c / (λ * n_c + w)``, washing out
    ``precision_prior`` as weight grows (matching :func:`ew_cov`). Under a hard
    window, ``s_c`` equals the decayed weight of the class's oldest row inside
    the window divided by the class's window weight, preserving uniform
    weight-rescaling invariance. Rows with null features are skipped; weight-0
    rows are predicted without learning or advancing the clock.
    """
    discrete = likelihood != "gaussian"
    if discrete and covariance_type == "full":
        # A discrete likelihood keeps each class's counts as the "diag" shape
        # keeps its means; the default shape is not read.
        covariance_type = "diag"
    if precision_prior is None:
        if discrete or reg_param is not None or var_smoothing is not None:
            precision_prior = 0.0
        else:
            msg = (
                f"spec {quoted(name)}: precision_prior is required unless reg_param or "
                "var_smoothing is set. Set precision_prior to the positive ridge each class's "
                "covariance starts with, or set reg_param or var_smoothing."
            )
            raise ValueError(msg)
    priors_list: list[float] | None
    if isinstance(priors, dict):
        expected = set(classes)
        given_keys = set(priors)
        missing = [c for c in classes if c not in priors]
        extra = sorted(given_keys - expected)
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing {', '.join(quoted(c) for c in missing)}")
            if extra:
                parts.append(f"unknown {', '.join(quoted(c) for c in extra)}")
            msg = (
                f"spec {quoted(name)}: priors keys must match classes ({'; '.join(parts)}). "
                "Pass one positive prior per class in classes."
            )
            raise ValueError(msg)
        priors_list = [priors[c] for c in classes]
    else:
        priors_list = priors
    model: dict[str, Any] = {
        "type": "ew_class",
        "classes": classes,
        "covariance_type": covariance_type,
        "precision_prior": precision_prior,
        "window_size": window_size,
        "closed": closed,
        "snapshot_every": snapshot_every,
        "max_rows_between_snapshots": max_rows_between_snapshots,
        "window_budget": window_budget,
    }
    if discrete:
        model["likelihood"] = likelihood
    for key, value in (
        ("priors", priors_list),
        ("reg_param", reg_param),
        ("var_smoothing", var_smoothing),
        ("alpha", alpha),
        ("binarize", binarize),
        ("norm", norm),
        ("n_categories", n_categories),
    ):
        if value is not None:
            model[key] = value
    # Written only when given, as the Rust spec skips them when absent.
    if shrinkage is not None:
        model["shrinkage"] = shrinkage
    if shrinkage_target is not None:
        model["shrinkage_target"] = shrinkage_target
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: ew_class() takes no targets, since label names the "
            "column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    return _common(name, model, targets=[label], features=features, **common)
