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
    """Exponentially weighted parametric distribution fit emitting quantiles, tails, and scores.

    Use it when you need a full out-of-sample distribution for each target — value at
    risk, expected shortfall, probability integral transforms, and log scores — under a
    parametric density (or lattice interval likelihood via ``resolution``). Use
    :func:`tdigest` or :func:`ddsketch` for nonparametric quantiles, :func:`ew_cov` for
    joint moments across columns, or :func:`garch` for volatility clustering.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. Row ``weight``
    scales likelihood terms; weight-0 rows emit pre-row fields without learning or
    advancing the clock. Null targets skip learning while decaying that target's own
    weight, and ``min_weight`` (default 0) gates each target on its own weight. This
    model's own parameters:

    ``targets``
        One or more target columns fitted independently. Required.
    ``family``
        Distribution family: ``"normal"`` (default), ``"t"`` (Student's t), ``"skewt"``
        (Hansen's skewed t), ``"ged"`` (generalized error distribution), ``"johnsonsu"``
        (Johnson's SU), ``"nig"`` (normal inverse Gaussian), or the positive-support
        families ``"lognormal"``, ``"gamma"``, and ``"weibull"`` (bounded below by
        ``floc``). Parameterizations follow ``scipy.stats`` (and ``arch``'s
        ``SkewStudent`` for ``"skewt"``); see Notes for each family's fields.
    ``quantiles``
        Quantile levels in ``(0, 1)`` to emit as ``q<level>_<t>``, such as
        ``[0.05, 0.95]``. Always evaluated on the latent continuous scale even when
        ``resolution`` is set. Default ``None``.
    ``es_levels``
        Lower-tail expected shortfall levels in ``(0, 1)`` to emit as ``es<level>_<t>``
        (the conditional mean below that quantile). Always evaluated on the latent
        continuous scale. Default ``None``.
    ``floc``
        Fixed finite location replacing fitted ``loc`` (matching ``scipy.stats``
        ``fit(floc=...)``). On ``"lognormal"``, ``"gamma"``, and ``"weibull"``, ``floc``
        is the fixed lower support bound and defaults to ``0.0``; positive-weight
        learning rows with ``y <= floc`` (or ``y < floc`` under ``resolution``) raise an
        error. Default ``None`` fits ``loc`` on real-line families.
    ``resolution``
        Positive finite lattice step ``h`` for quantized or rounded targets. Fits the
        interval log-likelihood over ``[y - h/2, y + h/2]`` (clamped at ``floc`` on
        positive families) and emits mid-PIT in ``pit_<t>`` and discrete interval
        log-probability in ``log_score_<t>`` (not comparable with continuous
        ``log_score_<t>``). Default ``None`` fits the continuous density.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row,
    read before learning that row. `docs/OUTPUTS.md#dist_fit
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#dist_fit>`_ lists every
    field's type and null conditions:

    ``loc_<t>``, ``scale_<t>``
        Per target: fitted location and scale from prior rows.
    ``df_<t>``, ``lambda_<t>``, ``nu_<t>``, ``gamma_<t>``, ``delta_<t>``
        Shape fields for ``"t"``, ``"skewt"``, ``"ged"``, and ``"johnsonsu"``
        (``df_<t>`` for ``"t"``/``"skewt"``, ``lambda_<t>`` for ``"skewt"``,
        ``nu_<t>`` for ``"ged"``, ``gamma_<t>`` and ``delta_<t>`` for
        ``"johnsonsu"``). Emitted only when that family is selected; null when
        shape is not yet separated from normal.
    ``a_<t>``, ``b_<t>``, ``s_<t>``, ``c_<t>``
        Shape fields for ``"nig"`` (``a_<t>``, ``b_<t>``), ``"gamma"``
        (``a_<t>``), ``"lognormal"`` (``s_<t>``), and ``"weibull"`` (``c_<t>``).
        Emitted only when that family is selected.
    ``q<level>_<t>``
        Per target and level in ``quantiles``: pre-row quantile (for example,
        ``q0.05_y``).
    ``es<level>_<t>``
        Per target and level in ``es_levels``: pre-row lower-tail expected shortfall.
    ``pit_<t>``, ``log_score_<t>``
        Per target: pre-row CDF and log-density at ``y`` (or mid-PIT and interval
        log-probability under ``resolution``). Null when the target is null.
    ``withheld_reason_<t>``
        Per target ``Categorical`` explaining null fields: ``"no_weight"``,
        ``"min_weight"``, ``"degenerate_variance"``, ``"not_converged"``,
        ``"shape_unidentified"`` (emits normal ``loc_<t>``/``scale_<t>`` while tail
        fields stay null), ``"infinite"`` (nulls only overflowing fields such as ``es``
        at ``df = 1``), or ``"level_not_converged"`` (``"nig"`` quantile solve). Null
        when every target field emits or when shared gates withhold the row.
    ``weight_sum``
        Decayed accumulated weight across all rows before this row and before its decay.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`).

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``features`` is passed.
    - ``ValueError`` for an unknown ``family``, any level in ``quantiles`` or
      ``es_levels`` outside ``(0, 1)``, a non-finite ``floc``, or a non-positive or
      non-finite ``resolution``. During learning calls, positive-weight rows outside a
      positive family's support (``y <= floc``, or ``y < floc`` under ``resolution``)
      raise ``ValueError`` (``ComputeError`` in Polars queries).

    .. rubric:: Update equation

    For ``"normal"`` (and ``"lognormal"`` on ``ln(y - floc)``, or ``"gamma"`` on
    ``x = y - floc`` and ``ln x``) without ``resolution``, weighted Welford moments
    step exactly with row weight ``w`` and decay ``λ = 0.5 ** (Δclock / half_life)``:

    .. code-block:: text

        W' = λ * W + w,   a = λ * W / W',   b = w / W'
        d  = y - m,       m' = m + b * d,   c' = a * c + a * b * d**2
        normal:     loc = m (or floc),  scale = sqrt(c) (or sqrt(c + m**2))
                    q_p = loc + scale * Phi_inv(p),  es_a = loc - scale * phi(Phi_inv(a)) / a
                    pit = Phi((y - loc) / scale),    log_score = -ln scale - 0.5*ln(2*pi) - 0.5*z**2

    All iterative likelihood families (``"t"``, ``"skewt"``, ``"ged"``, ``"johnsonsu"``,
    ``"nig"``, ``"weibull"``, and any family with ``resolution``) initialize from
    buffered MLE and take one proximal Fisher/Newton step per learned row using prior
    expected information ``I(theta_prev)``:

    .. code-block:: text

        theta' = argmax [
            w * log f(y; theta)
            - 0.5 * W * (theta - theta_prev)' I(theta_prev) (theta - theta_prev)
        ]

    Under ``resolution = h``, ``log f(y; theta)`` is replaced by the interval
    log-probability ``ln(F(y + h/2) - F(y - h/2))`` (lower bound clamped at ``floc`` for
    positive families).

    .. rubric:: Examples

    This example fits a normal distribution to 20,000 draws from ``N(5, 2**2)`` and
    prints the final pre-row parameters and 5% quantile:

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

    - :func:`tdigest`, for nonparametric rank-uniform quantiles on signed series.
    - :func:`ddsketch`, for relative-accuracy quantiles with decay or hard windows.
    - :func:`ew_cov`, for joint weighted moments and covariances.
    - :func:`garch`, for conditional variance driven by volatility clustering.
    - :func:`quantile`, for regression quantiles conditioned on features.

    .. rubric:: Notes

    **Family parameterizations.** Every continuous family matches ``scipy.stats`` except
    ``"skewt"``, which matches ``arch``'s ``SkewStudent``:

    - ``"normal"`` (``scipy.stats.norm``): mean ``loc``, population SD ``scale``
      (``ddof=0``, exact against statsmodels ``DescrStatsW``).
    - ``"t"`` (``scipy.stats.t``): ``loc``, ``scale`` (SD is ``scale * sqrt(df / (df - 2))``
      for ``df > 2``), and ``df`` in ``[1, inf]`` stepped via ``eta = 1 / df``.
    - ``"skewt"`` (``arch`` ``SkewStudent``): mean ``loc``, SD ``scale``, ``df >= 2.05``,
      and skew ``lambda`` in ``[-0.99, 0.99]``; stepped via inner t scale
      ``s = scale * sqrt(1 - 2 * eta)`` to avoid ridge coupling near ``df = 2``.
    - ``"ged"`` (``scipy.stats.gennorm``): mean ``loc``, density ``scale`` (SD is
      ``scale * sqrt(Gamma(3/nu) / Gamma(1/nu))``), and ``nu`` in ``[0.55, 200]``
      (``2`` normal, ``1`` Laplace).
    - ``"johnsonsu"`` (``scipy.stats.johnsonsu``): ``loc``, ``scale``, skew ``gamma``
      (scipy ``a``), and tail ``delta`` (scipy ``b`` in ``[0.25, 100]``); stepped in
      orthogonalized ``(mean, ln sd, gamma / delta, ln delta)`` with trapezoidal
      quadrature for expected information.
    - ``"nig"`` (``scipy.stats.norminvgauss``): ``loc``, ``scale``, tail ``a``, and skew
      ``b`` (``|b| < a``); stepped in ``(mean, ln sd, asinh(b / zeta), ln zeta)`` with
      Gauss-Legendre quadrature for information, CDF, quantiles, and shortfall.
    - ``"lognormal"`` (``scipy.stats.lognorm``): ``loc = floc``, ``scale = exp(mu)``,
      ``s = sd(ln(y - floc))``; exact one-pass Welford without ``resolution``.
    - ``"gamma"`` (``scipy.stats.gamma``): ``loc = floc``, shape ``a`` from 1D Newton on
      ``ln a - psi(a) = ln(mean x) - mean(ln x)``, ``scale = mean(x) / a``; exact
      one-pass Welford without ``resolution``.
    - ``"weibull"`` (``scipy.stats.weibull_min``): ``loc = floc``, ``scale``, and shape
      ``c`` via proximal Newton with closed-form expected information.

    **Startup, convergence, and shape identification.** Iterative families buffer
    startup rows (16 bytes/row up to the target's share of ``max_state_bytes``, dropping
    rows aged past ``2**-53`` of buffer weight) until the MLE pins ``ln scale`` (and
    ``lambda`` for ``"skewt"``, using profile likelihood on the boundary) to SE
    ``<= 1/4`` with 95% confidence ellipsoid inside trust radius ``0.2`` (typically
    30–50 equal-weight rows). Online, ``"not_converged"`` withholds output whenever
    rows learned since the last large parameter move (``2 * KL > 0.2``) hold under half
    the total weight or carry a Newton decrement exceeding ``chi2_p(0.95) * sum(w**2) / W``.
    Heavy-tail and skew families also test separability from normal before reporting
    shape fields (``"shape_unidentified"`` otherwise): boundary Wald ``> 2.7055``
    (``0.5 * chi2_0 + 0.5 * chi2_1``) for ``"t"``, joint boundary Wald ``> 5.1384``
    (``0.5 * chi2_1 + 0.5 * chi2_2``) for ``"skewt"``, Wald ``> 3.8415`` (``chi2_1``)
    for ``"ged"``, and one-sided Jarque-Bera score test ``> 5.1384`` for ``"johnsonsu"``
    and ``"nig"``. Very short half-lives (near 20 rows) frequently trigger
    ``"not_converged"`` on four-parameter families because sampling noise approaches the
    trust radius.

    **Memory footprint.** Steady-state memory per target is 32 bytes for ``"normal"``
    and ``"lognormal"`` (without ``resolution``), 64 bytes for ``"gamma"`` (without
    ``resolution``), 144 bytes for ``"weibull"`` or two-parameter families under
    ``resolution``, 168 bytes for ``"t"`` and ``"ged"``, 224 bytes for ``"skewt"``, and
    320 bytes for ``"johnsonsu"`` and ``"nig"``, plus temporary startup buffers capped
    by ``max_state_bytes`` (default 256 KB per group).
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
