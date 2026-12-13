"""The distribution fit's builder, :func:`dist_fit`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def dist_fit(
    name: str,
    *,
    targets: TargetList,
    family: Literal[
        "normal",
        "t",
        "skewt",
        "ged",
        "johnsonsu",
        "nig",
        "lognormal",
        "gamma",
        "weibull",
    ] = "normal",
    quantiles: list[float] | None = None,
    es_levels: list[float] | None = None,
    floc: float | None = None,
    resolution: float | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """A distribution fitted to each target, exponentially weighted on the
    clock, and the quantiles, shortfalls and scores it gives.

    Use it where the question is what values a series is likely to take,
    not what its mean will be: a band to hold a reading to, a value at risk
    and the expected shortfall past it, or a score of how surprising each
    row was. Each target is fitted on its own, by weighted maximum
    likelihood over its rows (or interval likelihood over grid bins when
    ``resolution`` is set), the older rows weighing less by the decay:
    the normal; Student's t where the tails are heavier than the normal's;
    Hansen's skewed t, Johnson's SU or the normal inverse Gaussian where
    they are heavier and unequal too; the generalized error distribution,
    whose tails may be lighter; or the positive-support families
    ``"lognormal"``, ``"gamma"`` and ``"weibull"`` for durations, sizes,
    spreads and other values bounded below by ``floc`` (0 by default).
    Every value a row reports is read from the fit before the row is
    learned, so each is a forecast of that row.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight`` and ``group``, are in
    :mod:`rheon.spec`. A row's ``weight`` scales its term in the
    likelihood, as a weighted fit's weights do; scaling every weight changes
    nothing but ``weight_sum``. A row of weight 0 counts in no clock: the
    next row decays as if it were not there, and it is in no
    ``weight_sum``; it is still read, and its ``pit`` and ``log_score`` are
    reported. A target null on a row learns nothing from it, and its own
    weight ages by the row's decay. ``min_weight`` is each target's floor
    on its own weight, the rows it was present on; default 0, since a
    target with no weight, or one whose values have all been the same,
    reports nothing anyway.

    This model's own parameters:

    ``family``
        The distribution: ``"normal"``, the default, with ``loc`` its mean
        and ``scale`` its standard deviation, as ``scipy.stats.norm`` names
        them; or ``"t"``, Student's t, with ``loc``, ``scale`` and ``df``
        (its degrees of freedom) as ``scipy.stats.t`` names them, so its
        ``scale`` is not the standard deviation, which is ``scale √(df/(df
        - 2))`` where ``df > 2``; or ``"skewt"``, Hansen's skewed t as
        ``arch``'s ``SkewStudent`` has it, with ``loc`` its mean, ``scale``
        its standard deviation, ``df`` above 2 and ``lambda`` its skew,
        between -0.99 and 0.99, 0 the t and above 0 a longer right tail;
        or ``"ged"``, the generalized error distribution (``scipy.stats.gennorm``)
        with ``loc`` the mean, ``scale`` scipy's ``scale`` (the density's, not
        the standard deviation, which at ``nu = 2`` is ``scale / √2``) and
        ``nu_<t>`` its shape (``nu = 2`` the normal, ``nu = 1`` the Laplace);
        or ``"johnsonsu"``, Johnson's SU as ``scipy.stats.johnsonsu``
        has it, with ``loc`` and ``scale`` scipy's (not the mean and standard
        deviation), ``gamma_<t>`` its skew (scipy's ``a``; 0 symmetric, above 0
        a longer left tail) and ``delta_<t>`` its tail (scipy's ``b``, between
        0.25 and 100; the larger, the nearer the normal); or ``"nig"``, the
        normal inverse Gaussian as ``scipy.stats.norminvgauss`` has it, with
        ``loc`` and ``scale`` scipy's, ``a_<t>`` its tail (the larger, the
        nearer the normal) and ``b_<t>`` its skew (``|b| < a``; above 0 a
        longer right tail); or the three positive-support families with fixed
        lower bound ``loc = floc`` (default 0): ``"lognormal"`` as
        ``scipy.stats.lognorm`` has it (``scale = exp(μ)``, shape ``s_<t>`` the
        standard deviation of ``ln(y - floc)``), ``"gamma"`` as
        ``scipy.stats.gamma`` has it (``scale = mean(y - floc) / a``, shape
        ``a_<t>``), or ``"weibull"`` as ``scipy.stats.weibull_min`` has it
        (``scale`` and shape ``c_<t>``).
    ``quantiles``
        The levels of the quantiles to report, each above 0 and below 1,
        such as ``[0.05, 0.95]`` for a 90% band. Default none.
    ``es_levels``
        The levels ``α`` of the lower-tail expected shortfalls to report,
        each above 0 and below 1: the mean of the values below the
        ``α`` quantile. ``0.05`` is the mean of the worst 5%. Default none.
    ``floc``
        A fixed location in place of a fitted one, as ``scipy.stats``'
        ``fit(floc=...)``: under ``"normal"``, ``loc`` is then ``floc`` and
        ``scale`` is the root of the weighted mean square about it. Under
        ``"lognormal"``, ``"gamma"`` and ``"weibull"``, ``floc`` is the fixed
        lower bound of the support and defaults to ``0.0`` when omitted; a
        positive-weight learning row with ``y <= floc`` (or ``y < floc`` when
        ``resolution`` is set) is refused naming the row — set ``floc`` below
        the data, or give the row weight 0 to score it without learning.
        Finite. Default none (fits ``loc`` on real-line families; ``0.0`` on
        positive families).
    ``resolution``
        Positive finite lattice step ``h`` for quantized or rounded targets
        (such as prices on a tick grid or rounded durations). Fits the
        interval log-likelihood ``Σ ω_i ln(F(y_i + h/2) - F(y_i - h/2))``
        (clamping the lower endpoint at ``floc`` for positive families, so
        ``y == floc`` is legal and carries mass ``F(floc + h/2)``). Reports
        mid-PIT ``½(F(y - h/2) + F(y + h/2))`` in ``pit_<t>`` and interval
        log-probability ``ln(F(y + h/2) - F(y - h/2))`` in ``log_score_<t>``;
        ``quantiles`` and ``es_levels`` remain on the latent continuous scale.
        Interval ``log_score_<t>`` is a discrete log-probability and is not
        comparable with continuous log-density ``log_score_<t>`` from a fit
        without ``resolution``. Default none (continuous density).

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields. `docs/OUTPUTS.md#dist_fit
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#dist_fit>`_
    gives each field's type and when it is null:

    ``loc_<t>``, ``scale_<t>``
        Per target: the fit's location and scale, from the rows before this
        one.
    ``df_<t>``
        Under ``family="t"`` or ``"skewt"``, per target: the fit's degrees
        of freedom, between 1 (2.05 under ``"skewt"``) and infinity (the
        normal's tail); null while the shape cannot be told from the
        normal's.
    ``lambda_<t>``
        Under ``family="skewt"`` only, per target, after ``df_<t>``: the
        fit's skew, between -0.99 and 0.99; null where ``df_<t>`` is.
    ``nu_<t>``
        Under ``family="ged"`` only, per target: the fit's shape, between
        0.55 and 200; null while the shape cannot be told from the normal's.
    ``gamma_<t>``, ``delta_<t>``
        Under ``family="johnsonsu"`` only, per target: the fit's skew and
        tail; null while the shape cannot be told from the normal's.
    ``a_<t>``, ``b_<t>``
        Under ``family="nig"`` only, per target: the fit's tail and skew, as
        scipy's ``a`` and ``b``; null while the shape cannot be told from
        the normal's. Under ``family="gamma"``, ``a_<t>`` alone is the gamma
        shape parameter (``scipy.stats.gamma``'s ``a``).
    ``s_<t>``
        Under ``family="lognormal"`` only, per target: the standard deviation
        of ``ln(y - floc)``, as ``scipy.stats.lognorm``'s ``s``.
    ``c_<t>``
        Under ``family="weibull"`` only, per target: the Weibull shape
        parameter, as ``scipy.stats.weibull_min``'s ``c``.
    ``q<level>_<t>``
        Per target and level of ``quantiles``, the quantile at that level,
        as ``q0.05_y``. Always on the latent continuous scale, even when
        ``resolution`` is set.
    ``es<level>_<t>``
        Per target and level of ``es_levels``, the lower-tail expected
        shortfall at that level, as ``es0.05_y``. Always on the latent
        continuous scale, even when ``resolution`` is set.
    ``pit_<t>``, ``log_score_<t>``
        Per target: the fit's distribution function at the row's own value
        and the log of its density there, or, when ``resolution`` is set, the
        mid-PIT ``½(F(y - h/2) + F(y + h/2))`` and the interval
        log-probability ``ln(F(y + h/2) - F(y - h/2))`` (which is not
        comparable with continuous density ``log_score_<t>``). Null where the
        target is.
    ``withheld_reason_<t>``
        Per target, why the target's fields above are null, a ``Categorical``:
        ``no_weight`` (nothing learned yet, or a weight the decay has aged
        to nothing), ``min_weight`` (under the floor) or
        ``degenerate_variance`` (every value learned was the same, or equal
        to ``floc``, so the scale is 0), each of which nulls every field.
        Under every iterative likelihood family (``"t"``, ``"skewt"``,
        ``"ged"``, ``"johnsonsu"``, ``"nig"``, ``"weibull"``, or any family
        with ``resolution`` set), ``not_converged``
        (the fit has not started, or is further from the maximum of its
        likelihood than noise alone would put it), which nulls every field,
        and under the tail/skew families ``shape_unidentified`` (the tail, and under ``"skewt"``,
        ``"johnsonsu"`` and ``"nig"`` the skew with it, cannot yet be told
        from the normal's), which nulls every field but ``loc_<t>`` and
        ``scale_<t>``, and those two are then the normal's fit, the weighted
        mean (``floc`` under it) and standard deviation: a family's own
        ``loc`` and ``scale`` cannot be read without the shape the row does
        not report. Under every family,
        ``infinite`` where the fit reports but a value of it is past the
        float range, which nulls that value alone: the t's shortfall at
        ``df_<t>`` 1, where its tail has no mean; a quantile at a level so
        near 0 or 1 that it overflows; a log score so far out on a thin tail
        that it is below the most negative double. Under ``"nig"``, whose
        quantile has no closed form and is solved for,
        ``level_not_converged`` where a level's solve did not meet its
        tolerance within its steps, which nulls that level's quantile and
        shortfall alone. The null fields tell
        which. Null where the target reports every value, and on a row the
        shared gates withhold (``withheld_reason``).
    ``weight_sum``
        The weight the model has learned before the row and before the
        row's own decay, every row's whatever its targets.
    ``settled_frac``, ``withheld_reason``
        As every model reports them (:mod:`rheon.spec`).

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`); ``TypeError`` for
    ``features``, which this model does not take; and ``ValueError`` naming
    the problem for a ``family`` other than ``"normal"``, ``"t"``, ``"skewt"``,
    ``"ged"``, ``"johnsonsu"``, ``"nig"``, ``"lognormal"``, ``"gamma"`` or
    ``"weibull"``, a level of ``quantiles`` or ``es_levels`` not above 0 and
    below 1, a ``floc`` that is not finite, or a ``resolution`` that is not
    finite and above 0. On learning calls, positive-weight rows outside a
    positive family's support (``y <= floc`` continuously, ``y < floc`` with
    ``resolution``) raise ``ValueError`` (``ComputeError`` in Polars lazy
    queries) naming the offending row and both remedies (set ``floc``, or
    give the row weight 0).

    .. rubric:: The update

    Per target, with ``w`` the row's weight and ``λ = 0.5 ** (Δ /
    half_life)`` the decay over the clock ``Δ`` since the last row that
    counted, the weighted moments step as Welford's:

    .. code-block:: text

        W' = λ W + w,   a = λ W / W',   b = w / W'
        d  = y - m
        m' = m + b d
        c' = a c + a b d²

    so that, with ``ω_i`` each learned row's weight times the decay since
    it, ``m = Σ ω_i y_i / Σ ω_i`` and ``c = Σ ω_i (y_i - m)² / Σ ω_i``:

    .. code-block:: text

        loc   = m                       (floc where it is given)
        scale = √c                      (√(c + m²), the moments of y - floc, under floc)

    the normal's weighted maximum-likelihood fit, whose variance has no
    degrees-of-freedom correction, as ``scipy.stats.norm.fit`` gives it.
    From that fit, before the row is learned, with ``Φ`` the standard
    normal's distribution function and ``φ`` its density:

    .. code-block:: text

        q_p    = loc + scale Φ⁻¹(p)
        es_α   = E[y | y ≤ q_α] = loc - scale φ(Φ⁻¹(α)) / α
        z      = (y - loc) / scale
        pit    = Φ(z)
        log_score = -ln scale - ½ ln 2π - ½ z²

    Under ``family="t"``, with ``η = 1/df`` (``η = 0`` is the normal),
    ``z = (y - loc) / scale`` and ``u = η z²``, the log density is

    .. code-block:: text

        log f(y) = -ln B(df/2, ½) - ½ ln df - ln scale - ((1 + η) / (2η)) ln(1 + u)

    and the fit is the maximum of ``Σ ω_i log f(y_i)`` over ``θ = (loc, ln
    scale, η)``, ``η`` between 0 and 1, taken one row at a time. Until it
    starts, each row's value and weight are kept, 16 bytes a row. Its start
    is the maximum of the weighted likelihood of those rows, by Fisher
    scoring from their weighted median and median absolute deviation with
    the normal's tail, taken on the first row at which two precisions of
    that maximum hold: its information pins ``ln scale`` to a standard error
    of 1/4, and its 95% region, ``χ²_p(0.95) Σω²/W²`` in its information's
    metric over its ``p`` free coordinates, lies inside 0.2, the radius over
    which the convergence check below trusts a quadratic. That is 30 to 40
    rows of equal weight, more under a heavy tail, a short memory or
    unequal weights, and the rows are then let go. A start from moments
    would read a kurtosis a heavy tail does not have, or one wild row owns:
    a value of 1,000 among the first rows of a t(4) stream left every later
    row ``not_converged``, where from the maximum none was. Each row
    after it, of weight ``w``, with ``W`` the weight before it at the row's
    decay and ``I(θ)`` the t's expected information per unit weight (which
    depends on ``scale`` and ``η`` alone), moves the fit to

    .. code-block:: text

        θ' = argmax  w log f(y; θ) - ½ W (θ - θ_prev)ᵀ I(θ_prev) (θ - θ_prev)

    the maximum of the rows before it, as the quadratic their information
    gives, with the row's own log density, found by Newton's method on the
    row's observed information and stopped when the gain another step
    promises is below ``10⁻¹⁵ w``. A row far out moves the tail as far as
    its own density says, not as far as one step along its score, which
    grows as ``z⁴`` in ``η``. From the fit, before the row is learned, with
    ``F`` and ``F⁻¹`` the t's distribution function and quantile at ``df``
    (by the regularized incomplete beta function):

    .. code-block:: text

        q_p    = loc + scale F⁻¹(p)
        es_α   = loc - scale (df + F⁻¹(α)²) / (df - 1) f(F⁻¹(α)) / α
        pit    = F((y - loc) / scale)
        log_score = log f(y)

    where ``f`` is the standard t's density; ``es_α`` is ``-inf`` at ``df =
    1``, where the mean does not exist.

    Under ``family="skewt"``, Hansen's skewed t, with ``z = (y - loc) /
    scale``, the log density is

    .. code-block:: text

        c = Γ((df + 1)/2) / (√(π (df - 2)) Γ(df/2))
        a = 4 λ c (df - 2) / (df - 1),    b = √(1 + 3λ² - a²)
        x = b z + a,    q = 1 - λ where x < 0, else 1 + λ
        log f(y) = ln b + ln c - ln scale - ((df + 1)/2) ln(1 + (x/q)² / (df - 2))

    ``x`` is a t of variance 1 whose left half is scaled by ``1 - λ`` and
    right half by ``1 + λ``, and ``a`` and ``b`` are its mean and standard
    deviation. The fit is the maximum of ``Σ ω_i log f(y_i)`` over ``θ =
    (loc, ln s, η, λ)``, ``η = 1/df`` between 0 and 1/2.05 and ``λ``
    between -0.99 and 0.99, taken one row at a time as the t's. ``s = scale
    √(1 - 2η)`` is the scale of the t inside the density, as
    ``scipy.stats.t`` has it: near ``df = 2`` the standard deviation and
    the tail are nearly one direction of the likelihood, and a step on ``ln
    scale`` there could move it far for almost nothing, where a step on
    ``ln s`` is the t's. It starts as the t does, from the maximum of its
    buffered rows, the normal (``η = λ = 0``) its first guess, once that
    maximum pins both ``ln scale`` and ``λ`` to a standard error of 1/4 and
    its 95% region lies inside the trust radius: 40 to 50 rows of equal
    weight. Where that maximum holds the skew on its edge, ``|λ| = 0.99``,
    the skew's precision is read from its profile likelihood, not from the
    information there, which grows as ``1/(1 - |λ|)`` toward the edge. Its
    one-sided 95% interval must lie within ``1.96 / 4`` of the edge and
    within the trust radius along it. Each row after the start
    moves the fit to the same ``θ'`` as the
    t's, with ``I(θ)`` the skewed t's expected information, which is
    closed, found as the t's is, by Newton's method on the row's observed
    information, also closed. From the fit, with ``G`` the distribution function
    of the t of variance 1 at ``df`` and ``P(m) = ∫ u g(u) du`` over ``u ≤
    m`` its lower partial moment:

    .. code-block:: text

        q_p    = loc + scale (x_p - a) / b
        x_p    = (1 - λ) G⁻¹(p / (1 - λ))        where p < (1 - λ)/2
               = -(1 + λ) G⁻¹((1 - p) / (1 + λ)) otherwise
        pit    = (1 - λ) G(x / (1 - λ))          where x < 0
               = 1 - (1 + λ) G(-x / (1 + λ))     otherwise
        es_α   = loc + scale (L_α / α - a) / b
        L_α    = (1 - λ)² P(x_α / (1 - λ))       where x_α < 0
               = a + (1 + λ)² P(-x_α / (1 + λ))  otherwise
        log_score = log f(y)

    ``L_α`` is the mean of ``x`` times the indicator of ``x ≤ x_α``. With
    ``κ = √(1 - 2η)`` and ``t_df`` the standard t's density, ``P(m) = -κ
    (1 + η τ²) / (1 - η) t_df(τ)`` at ``τ = m / κ``.

    Under ``family="ged"``, with ``z = (y - loc) / scale``, ``ν`` the shape
    and ``g = 1/ν``, the log density is

    .. code-block:: text

        log f(y) = ln ν - ln 2 - ln scale - ln Γ(g) - |z|^ν

    whose ``|z|^ν`` is a gamma variable of shape ``g``, so its scores and
    expected information are closed (in digamma and trigamma functions of
    ``g``). The fit is the maximum of ``Σ ω_i log f(y_i)`` over ``θ = (loc,
    ln scale, ν)``, ``ν`` between 0.55 and 200 (the location's information
    diverges at ``ν = ½``), taken one row at a time by Fisher scoring in the
    metric of the expected information. It starts as the t does, from the
    normal's shape ``ν = 2`` at the buffered rows' median and median
    absolute deviation, and not while the rows' maximum runs to ``ν = 200``,
    which stands for the uniform the family nears there. For ``ν`` at most
    1 the density has a cusp at ``z = 0``, where the location's score takes
    every value: a row whose update stops on its own cusp adds the score the
    first-order condition picks, the prior's pull, to the convergence
    check's sum. From the fit, with
    ``P`` and ``Q`` the regularized lower and upper incomplete gamma
    functions:

    .. code-block:: text

        q_p    = loc - scale (Q⁻¹(g, 2p))^g          where p < ½
               = loc + scale (Q⁻¹(g, 2(1 - p)))^g    otherwise
        pit    = ½ Q(g, |z|^ν)                       where z < 0
               = 1 - ½ Q(g, |z|^ν)                   otherwise
        es_α   = loc - scale Γ(2g) Q(2g, t_c) / (2α Γ(g))
        t_c    : Q(g, t_c) = 2α where α ≤ ½, 2(1 - α) otherwise
        log_score = log f(y)

    Its shape is identified while the Wald statistic ``(ν - 2)² / Var(ν)``,
    ``Var(ν) = [(W I(θ))⁻¹]_νν Σω²/W``, is above 3.8415: ``ν = 2`` is inside
    the parameters, so the law is ``χ²₁``, whose 95% quantile that is.

    Under ``family="johnsonsu"``, with ``z = (y - loc) / scale`` and ``u = γ
    + δ asinh(z)``, a standard normal under the model, the log density is

    .. code-block:: text

        log f(y) = ln δ - ln scale - ½ ln(1 + z²) - ½ u² - ½ ln 2π

    and the fit is the maximum of ``Σ ω_i log f(y_i)``, ``δ`` between 0.25
    and 100, taken one row at a time by Fisher scoring in the metric of the
    expected information at the fit before the row. It steps in ``φ =
    (mean, ln sd, Ω, ln δ)``, ``Ω = γ/δ`` between -10 and 10 (past which the
    family is all but its one-sided log-normal limit; the mean is ``loc``
    itself under ``floc``), with ``ε = 1/δ²`` and ``E = e^ε``:

    .. code-block:: text

        v = ½ (E - 1)(E cosh 2Ω + 1),    μ₀ = -√E sinh Ω
        scale = sd / √v,    γ = Ω δ,    loc = mean - scale μ₀

    In scipy's ``(loc, ln scale, γ, ln δ)`` the location and the skew, and
    the scale and the tail, move the mean and the standard deviation
    together, and toward the normal the information is all but singular
    along a curved ridge: one ordinary row of a normal stream once threw the
    fit down it for good. The information has no closed form; it is the mean
    outer product of the scores over ``u``, each node's scores taken to
    ``φ`` before the product, by the trapezoidal rule on ``[-9, 9]`` at a
    step of ``min(½, δ/2)``, whose error falls as ``exp(-π² δ / step)``. It
    starts as the t does, from the maximum of its buffered rows (``Ω = 0``,
    ``δ = 2`` its first guess's shape), and only once the score test below
    rejects the normal (before that its likelihood has no interior maximum
    to start at) and the maximum is off the edges of ``Ω`` and ``δ``, each a
    limit of the family (the normal at ``δ = 100``, an excess kurtosis of
    about ``e⁶⁴`` at 0.25) rather than a fit of it. From the fit, with ``Φ`` the standard normal's
    distribution function, all closed:

    .. code-block:: text

        q_p    = loc + scale sinh((Φ⁻¹(p) - γ) / δ)
        pit    = Φ(γ + δ asinh(z))
        es_α   = loc + scale e^{1/(2δ²)} [e^{-γ/δ} Φ(a - 1/δ) - e^{γ/δ} Φ(a + 1/δ)] / (2α)
        a      = Φ⁻¹(α)
        log_score = log f(y)

    Under ``family="nig"``, with ``x = (y - loc) / scale``, ``q = √(1 + x²)``
    and ``ζ = √(a² - b²)``, the log density is

    .. code-block:: text

        log f(y) = ln a - ln π - ln scale + ln K₁(a q) - ln q + ζ + b x

    with ``K₁`` the modified Bessel function of the second kind of order 1.
    The fit steps in ``φ = (mean, ln sd, τ₀, ln ζ)``, ``τ₀ = asinh(b/ζ)``
    between -10 and 10 (``b/a = tanh τ₀``; past 10 the family is all but its
    inverse Gaussian limit) and ``ζ`` between 0.01 and 10,000 (the mean is
    ``loc`` itself under ``floc``), as Johnson's SU's. In scipy's ``(loc, scale, b, ζ)`` the
    location and the skew, and the scale and the tail, move the mean and the
    standard deviation together, and the information is all but singular
    as ``ζ`` grows toward the normal: a row's step there ran ``b`` and
    ``loc`` off along that ridge. It starts as Johnson's SU does, ``b = 0``
    and ``ζ = 2`` its first guess's shape. No closed form exists for its
    distribution function, quantile, shortfall or expected information:
    each is an integral of the density in ``τ = asinh x``, where it falls
    doubly exponentially from its mode, by ten-point Gauss-Legendre on
    panels of width ``min(1, 2/√ζ)``; the quantile is Newton's method on the
    log of the tail's integral, solved once a row for a level both a
    quantile and a shortfall ask. Its checks are Johnson's SU's.

    Under ``family="lognormal"`` (without ``resolution``), ``x = y - floc``
    is transformed to ``ln x`` and stepped by exact one-pass Welford moments:
    ``loc = floc``, ``scale = exp(μ)`` and ``s = √c`` (matching
    ``scipy.stats.lognorm(s, loc=floc, scale=exp(μ))``), with closed-form
    quantiles ``floc + exp(μ + s Φ⁻¹(p))`` and lower shortfall
    ``floc + exp(μ + ½ s²) Φ(Φ⁻¹(α) - s) / α`` (evaluated via the normal
    Mills ratio in the deep left tail to avoid underflow).

    Under ``family="gamma"`` (without ``resolution``), two exact one-pass
    Welford states track ``x = y - floc`` and ``ln x``. The strictly
    concave 1D maximum-likelihood equation ``ln a - ψ(a) = ln(mean(x)) -
    mean(ln x)`` is solved to machine precision via safeguarded Newton steps
    in ``1/a``, giving ``loc = floc``, ``a`` and ``scale = mean(x) / a``
    (matching ``scipy.stats.gamma(a, loc=floc, scale=scale)``), with
    quantiles via the inverse regularized incomplete gamma function and
    lower shortfall ``floc + a · scale · P(a + 1, q_α / scale) / α``.

    Under ``family="weibull"``, the fit maximizes the weighted Weibull
    minimum likelihood in ``θ = (ln scale, ln c)`` (matching
    ``scipy.stats.weibull_min(c, loc=floc, scale=scale)``) using the shared
    start buffer and recursive Newton updates with closed-form expected
    Fisher information ``[c², -c(1 - γ_E), π²/6 + (1 - γ_E)²]`` and the
    trusted-share convergence check.

    When ``resolution`` (``h > 0``) is set, every family maximizes the
    weighted interval log-likelihood ``Σ ω_i ln(F(y_i + h/2) - F(y_i - h/2))``
    (clamping the lower endpoint at ``floc`` for positive families) using
    the shared start buffer, recursive Fisher/Newton updates and the
    trusted-share convergence check. ``pit_<t>`` is mid-PIT
    ``½(F(y - h/2) + F(y + h/2))`` and ``log_score_<t>`` is the interval
    log-probability ``ln(F(y + h/2) - F(y - h/2))`` (not comparable with
    continuous density ``log_score_<t>``); ``quantiles`` and ``es_levels``
    stay on the latent continuous scale.

    .. rubric:: Example

    This code fits a normal to a series of mean 5 and standard deviation 2,
    and prints the fit and the 5% quantile the last row was given:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        y = 5.0 + 2.0 * rng.standard_normal(20_000)
        pl.DataFrame({"y": y}).write_parquet("levels.parquet")

        fit = rp.spec.dist_fit("d", targets=["y"], quantiles=[0.05], half_life=5_000.0)
        out = rp.ModelBank([fit]).fit_predict(pl.read_parquet("levels.parquet")).unnest("d")
        last = out.row(-1, named=True)
        print(f"loc {last['loc_y']:.2f}, scale {last['scale_y']:.2f}, q0.05 {last['q0.05_y']:.2f}")

    .. code-block:: text

        loc 4.99, scale 1.98, q0.05 1.74

    .. rubric:: See also

    - :func:`ew_cov`, for the weighted moments of several columns together,
      their covariances included.
    - :func:`garch`, for a variance that is forecast from the rows' own
      clustering, rather than averaged over a fixed decay.
    - :func:`quantile`, for a quantile that depends on features.

    .. rubric:: Notes

    **The estimate.** The recursion is exact: ``loc`` and ``scale`` are the
    weighted mean and standard deviation of every learned row at its
    decayed weight, to rounding, which statsmodels' ``DescrStatsW`` with
    ``ddof=0`` computes in two passes from the same weights. The update is
    the mean form, so a series far from 0 loses no digits to a sum of
    squares.

    **The tail.** The expected shortfall is the normal's closed form, the
    mean of the fitted distribution below its ``α`` quantile, so it moves
    with the fit's ``loc`` and ``scale`` alone. A series with heavier tails
    than the normal's has a shortfall past it; ``pit`` near 0 or 1 more
    often than its level says is how that shows.

    **The state** is four numbers a target, its weight, its mean, the part
    of the mean that rounding leaves out and its second moment, and the
    shared weight and clock: 32 bytes a target under ``"normal"`` and
    ``"lognormal"`` (without ``resolution``), whatever the stream's
    length or the levels asked for; 64 bytes a target under ``"gamma"``
    (without ``resolution``, adding the second moment state on
    ``ln(y - floc)``), with no start buffer for either. Under
    ``family="weibull"`` or any two-parameter family (``"normal"``,
    ``"lognormal"``, ``"gamma"``) with ``resolution`` set, each target keeps
    14 more numbers (the weights' ratio, ``θ`` (2), the expected information
    at it (3), and the convergence check's anchor (2), trusted gradient (2),
    curvature (3) and weight), 112 bytes steady-state (128 bytes cap
    accounting with the start's 2-number last try). Under ``family="t"`` each target keeps
    17 more: the ratio ``Σω²/W²`` of its weights, ``θ`` (3), and the
    convergence check's anchor (3), trusted gradient (3), curvature (6) and
    weight, another 136 bytes; ``family="ged"`` the same 136. Under
    ``family="skewt"``, 24 more, the same with ``θ``, the anchor and the
    gradient of 4 and the curvature of 10: another 192 bytes. Under
    ``family="johnsonsu"`` or ``"nig"``, 36 more: the weights' ratio, the
    standardized skewness and kurtosis, ``θ`` (4), the expected information
    at it (10), and the convergence check's anchor (4), trusted gradient
    (4), curvature (10) and weight: another 288 bytes. Before its start,
    each target of a family fitted by likelihood also keeps its buffered
    rows, 16 bytes a row, and the last try's maximum (3 or 4 numbers): at
    most its share of the spec's ``max_state_bytes`` (256 KB a group unless
    set), the oldest row leaving as each new one comes once it is reached.
    A row whose weight the decay has taken under ``2⁻⁵³`` of the buffer's
    is let go, so under a decay the buffer holds no more than about 53
    half-lives of rows; Johnson's SU and the normal inverse Gaussian, which
    wait on the score test, can hold that bound on a stream the normal
    fits.

    **The t's checks.** Its fit reports once it is near the maximum of the
    whole weighted likelihood: the trusted-share decrement. The Newton
    decrement ``Gᵀ (W I(θ))⁻¹ G`` of the whole sample's score ``G`` is twice
    the log likelihood a step to that maximum would gain (a step that would
    cross a parameter's bound is held there and the rest solved again), and the
    fit is ``not_converged`` while it is above ``χ²_p(0.95) Σω²/W``, what
    sampling noise alone puts between the truth and the maximum at 95%
    (``p`` the parameters fitted and not held at a bound, ``Σω²/W`` the
    correction for unequal weights). A bounded state cannot keep every row's score at the
    current fit, so it keeps it for the rows learned since the fit last
    moved far by its information's measure (twice the Kullback-Leibler
    divergence per row between the two fits above 0.2), carried to the
    current fit by their curvature, which moves with the fit; the fit is
    converged while those rows hold at least half the weight and their mean
    score, scaled to the whole weight, passes the test. Its start trusts no
    row, so the fit reports once the rows learned since it hold half the
    weight; after a far move on a stream whose law has not changed, once the
    rows learned since hold half the weight again, one half-life under decay.
    After the law changes it waits longer. Those rows are then all of the
    new law, and at the whole sample's maximum their mean score is not 0
    but pulls against the older rows', so it passes only once the older rows
    have decayed out of the pull. On t(4) returns whose scale doubled, at a
    half-life of 1,000 rows, that took 3.5 half-lives (1.6 for a scale that
    rose by half, 4.8 for one that quadrupled), while scipy's maximum of the
    same decayed likelihood stayed within 4% of the bound of the fit
    throughout the doubling. Its tail is identified while the Wald statistic
    ``η² / Var(η)``, ``Var(η) = [(W I(θ))⁻¹]_ηη Σω²/W``, is above 2.7055:
    ``η = 0`` is the normal, on the boundary of the parameters, where the
    statistic's law is ``½χ²₀ + ½χ²₁`` (Self and Liang, 1987), whose 95%
    quantile that is. On a stream that is normal, the tail stays
    ``shape_unidentified`` on most rows (18 streams of 20 at their end, in
    a test of 3,000 rows each), and ``family="normal"`` is the fit to
    read.

    **The skewed t's checks** are the t's, ``p`` counting up to 4, but for
    the shape. Its shape is identified while the joint Wald statistic ``sᵀ
    V⁻¹ s``, ``s = (η, λ)`` and ``V`` the ``(η, λ)`` block of ``(W
    I(θ))⁻¹ Σω²/W``, is above 5.1384. ``(η, λ) = (0, 0)`` is the normal:
    ``η = 0`` is on the boundary of the parameters, and Hansen's skew is
    regular at ``λ = 0``, inside them, where the information is positive
    definite. With one parameter on the boundary and one inside, the
    statistic's law is ``½χ²₁ + ½χ²₂`` (Self and Liang, 1987), whose 95%
    quantile that is. A skew the test finds with a normal tail reports
    ``df`` as infinity.

    **Johnson's SU's and the normal inverse Gaussian's checks** are the
    t's trusted-share decrement, each row's curvature its expected
    information and moving with the fit as the t's does, read only once the
    shape is identified. Its shape is identified first, by the score test
    of the normal: the normal is the family's
    limit at ``δ → ∞`` (the normal inverse Gaussian's at ``ζ → ∞``), not a
    point of its parameters, so no Wald test on
    ``θ`` has it for its null. With ``S`` the weighted skewness and ``K`` the
    weighted excess kurtosis of the target, and ``n = W² / Σω²``, the
    statistic ``n (S²/6 + max(K, 0)²/24)`` (Jarque and Bera, 1980, one-sided
    in the kurtosis, which the family does not take below the normal's) has
    the law ``½χ²₁ + ½χ²₂`` under the normal, whose 95% quantile, 5.1384, it
    must pass. While it does not, the row is ``shape_unidentified`` whatever
    the four-parameter fit's standing: on data the normal fits, that fit has
    no interior maximum to converge to, and the normal's own fit, exact from
    the moments, is what the row reports. The moments are kept as the
    standardized skewness and kurtosis, updated in their ratios to the new
    variance, so a value past ``10⁷⁷``, whose fourth power is past the float
    range, leaves them finite and decays out of them as any row does.

    **A short memory.** At a half-life of about 20 rows, the weight's
    ``W²/Σω²`` stays near 58 rows, and sampling noise alone moves a fit by
    about the trust radius: on t(4) streams at that half-life the t withheld
    8% to 14% of its rows as ``not_converged``, the skewed t 22% to 28%,
    the GED 58% to 65%, Johnson's SU 70% to 74% and the normal inverse
    Gaussian 14% to 26% (four streams each; a start's four coordinates need
    about 47 rows of weight for their region to fit the trust radius). At a
    half-life of 200 rows it was 0% to 4% for the t, the skewed t and
    Johnson's SU and the GED 12% to 45%; the normal inverse Gaussian 0% to
    4% on three streams and nearly every row on the fourth, whose start,
    from rows that happened to look skewed, was a fit near the family's
    inverse Gaussian limit that the rows after it did not move it from.
    """
    model: dict[str, Any] = {
        "type": "dist_fit",
        "family": None if family == "normal" else family,
        "quantiles": quantiles,
        "es_levels": es_levels,
        "floc": floc,
        "resolution": resolution,
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=[], **common)
