"""The changepoint detectors' builders, :func:`bocpd` and :func:`corrchange`:
a part of :mod:`rheon._spec` moved to a file of its own, keeping
that one under ``tests/test_repo_hygiene.py``'s 250 KB cap for a source
file. :mod:`rheon.spec` documents them with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common, _mirror_target


@_checked
def bocpd(
    name: str,
    *,
    features: list[str],
    hazard_rows: float | None = None,
    hazard: float | Duration | None = None,
    hazard_col: str | None = None,
    hazard_kind: Literal["constant", "neg_binomial"] = "constant",
    hazard_k: int | None = None,
    hazard_p: float | None = None,
    covariance_type: Literal["full", "diag"] = "diag",
    mean_prior: list[float] | None = None,
    mean_precision_prior: float | None = None,
    prior_level: Literal["birth", "fixed"] | None = None,
    degrees_of_freedom_prior: float | None = None,
    covariance_prior: list[float] | None = None,
    obs_var: float | list[float] | None = None,
    robust_beta: float | None = None,
    prune_below: float | None = None,
    max_break_date_error: float | None = None,
    max_run: int | None = None,
    warm_rows: int | None = None,
    warm_span: float | Duration | None = None,
    warm_outlier_threshold: float | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Track a posterior distribution over how many rows the current regime has lasted.

    Use this model when regime age matters, such as dating abrupt level or spread
    breaks without fixing a finite set of states. Use :func:`corrchange` for formal
    tests of correlation breaks, :func:`hmm` for recurring latent regimes, or a
    regression model's ``emit_breaks`` for breaks in linear coefficients.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``gap_cap``, ``min_weight``, and
    ``group`` are documented in :mod:`rheon.spec`. This model reads ``features``
    and takes no ``targets``. It refuses ``half_life`` and ``lam`` because the
    run-length posterior forgets at each break at the rate the hazard sets. It
    also refuses residual diagnostics, while ``fit_intercept`` has no effect and
    ``min_weight`` withholds output without halting learning.

    ``hazard_rows``
        Expected number of rows between breaks under a constant per-row hazard
        ``H = 1 / hazard_rows`` (default ``250.0``, finite and above ``1``).
        Choose ``hazard_rows`` when breaks occur per observation regardless of
        inter-row gaps. Refused beside ``hazard`` or ``hazard_kind="neg_binomial"``.
    ``hazard``
        Expected clock time ``tau`` between breaks in clock units (rows when the
        spec has no clock, or a duration such as ``"1h"`` on a temporal clock;
        finite and above ``0``). Each step ``dt`` applies break probability
        ``h = 1 - exp(-dt / tau)`` before reading the row, so long gaps make a
        break near certain and duplicate timestamps cannot start a new run.
        Refused beside ``hazard_rows``, ``hazard_col``, or
        ``hazard_kind="neg_binomial"``.
    ``hazard_col``
        Optional column naming a per-row expected run length, giving break
        probability ``1 / value`` after that row (default ``None``). Null, NaN,
        infinite, or extreme (``> 1e100``) entries fall back to ``hazard_rows``;
        finite values at or below ``1`` are refused during fitting and
        prediction. Refused beside ``hazard`` or ``hazard_kind="neg_binomial"``.
    ``hazard_kind``
        Run-length distribution family: ``"constant"`` (default, geometric run
        length via ``hazard_rows``, ``hazard``, or ``hazard_col``) or
        ``"neg_binomial"`` (negative-binomial run length via ``hazard_k`` and
        ``hazard_p``).
    ``hazard_k``, ``hazard_p``
        Shape (integer ``>= 1``) and per-row probability (``0 < hazard_p <= 1``)
        for ``hazard_kind="neg_binomial"``. A regime lasts at least ``hazard_k``
        rows with mean length ``hazard_k / hazard_p``; ``hazard_k=1`` matches a
        constant hazard of ``hazard_rows = 1 / hazard_p``. Refused unless
        ``hazard_kind="neg_binomial"``.
    ``covariance_type``
        Conjugate covariance model for each run: ``"diag"`` (default, per-feature
        normal-inverse-gamma) or ``"full"`` (joint normal-inverse-Wishart). Only
        ``"full"`` detects correlation breaks when marginal levels and variances
        stay fixed.
    ``mean_prior``
        Optional prior mean vector ``mu_0`` of length ``d`` (in feature units).
        Defaults to the first ``warm_rows`` learned rows' mean. Passing
        ``mean_prior`` implies ``prior_level="fixed"`` and is refused beside
        ``prior_level="birth"``.
    ``mean_precision_prior``
        Prior mean weight ``kappa_0`` in rows of mean stream weight (default
        ``0.01``, finite and above ``0``). Smaller values let newly born runs
        absorb larger level jumps with a slight Occam penalty; larger values pull
        new runs tightly toward their prior mean. Refused beside
        ``covariance_prior`` when ``obs_var`` is set.
    ``prior_level``
        How each newborn run ``r = 0`` sets its prior mean: ``"birth"`` (default
        when ``mean_prior`` is omitted) centers each new run at the stream's
        current posterior predictive mean so a drifting level never blinds future
        breaks; ``"fixed"`` (default when ``mean_prior`` is supplied) shares one
        global prior mean across all runs. Refused when ``"birth"`` is given
        beside ``mean_prior``.
    ``degrees_of_freedom_prior``
        Prior degrees of freedom in rows of mean stream weight. Defaults to ``3``
        under ``"diag"`` (must exceed ``1``). Under ``"full"`` it must exceed
        ``d + 1``, and what it exceeds that by is how many rows the prior counts
        as. The default there is ``d + 1 + (d + 1) / 2``: a covariance has
        ``d * (d + 1) / 2`` free values and a row brings ``d``, so
        ``(d + 1) / 2`` rows are as many values as it has. Past about 50
        features raise it toward ``2 * (d + 1)``, or the likeliest run starts
        over on rows with no break. 2.4.0 counted one row, ``d + 2``. Set that
        where a stream's first rows are much louder than the rest: a heavier
        prior takes longer to outweigh, and hides breaks there. Refused beside
        ``obs_var``.
    ``covariance_prior``
        Optional prior variance scale list in feature squared units: either
        ``[s]`` for ``s * I`` or ``d * d`` row-major entries of a symmetric
        positive-definite matrix. Defaults to the warm-up's covariance (diagonal
        under ``"diag"``, its correlations shrunk under ``"full"``; *The prior
        from the first rows* below). Under ``"full"``, given without
        ``degrees_of_freedom_prior``, it is the prior's mean. Given with it, it
        is the scale matrix ``Psi_0``, whose mean is
        ``Psi_0 / (degrees_of_freedom_prior - d - 1)``. When ``obs_var`` is set,
        gives the regime mean's prior variance directly and is refused beside
        ``mean_precision_prior``.
    ``obs_var``
        Optional known observation variance per feature (one positive number or a
        list of length ``d``). Selects the exact per-feature normal-normal
        conjugate emission with prior ``N(mean_prior, obs_var / kappa_0)`` (or
        prior variance ``covariance_prior``). Refused beside
        ``covariance_type="full"``, ``degrees_of_freedom_prior``, and
        ``robust_beta``.
    ``robust_beta``
        Optional positive tempering exponent for ``covariance_type="diag"``
        (default ``None``, untempered). Weights each row by
        ``(pi(x) / pi(mode)) ** robust_beta`` so isolated outliers do not force
        breaks; larger values delay true shift detection and values above ``0.2``
        often miss shifts. Refused beside ``"full"`` or ``obs_var``. Because
        tempering depends on feature units, standardize features beforehand.
    ``prune_below``, ``max_run``
        Approximation bounds on active runs. ``prune_below`` (default ``1e-6``,
        in ``[0, 1)``) is the posterior mass under which a run may be dropped,
        where ``max_break_date_error`` lets it go. ``max_run``
        (default ``10_000``, at least ``2``) caps run length by folding runs
        reaching ``max_run - 1`` into the heaviest tail run.
    ``max_break_date_error``
        The most a break's date may be off by, as a share of how long ago the
        break was: at least ``0`` and below ``1``, or ``inf`` for no limit. Its
        main use is not to miss breaks: a run that could date one that closely
        is kept, though ``prune_below`` alone would drop it. At the default
        ``0.5``, a break ``100`` rows ago has a run that began on it or fewer
        than ``50`` rows after it. Smaller is more exact and holds more runs,
        about in proportion to its inverse. ``0`` keeps every run of any
        mass, up to ``max_run`` and ``max_state_bytes``. ``inf`` drops a run
        by ``prune_below`` alone, as 2.4.0 did, which misses many breaks from
        five features up, and at fewer once the spread has moved far from the
        first rows' (*Runs kept for a break* below). The limit is on what
        dropping runs adds to a date. What the rows themselves leave uncertain
        comes on top, and ``max_state_bytes`` comes first: under a cap too
        small for the runs this asks for, a date may be off by more.
    ``warm_rows``
        Learned rows held to estimate omitted priors (at least ``2``; refused
        when both ``mean_prior`` and ``covariance_prior`` are given, or beside
        ``warm_span``). Defaults to holding rows until Kish's effective count
        reaches ``9`` (plus at least ``d + 2`` rows under ``"full"``) when
        estimating covariance, with each feature's values past
        ``warm_outlier_threshold`` not counted and at most twice as many rows
        held for them, or ``d + 2`` rows (``2`` under ``obs_var``) when
        estimating only the mean.
    ``warm_span``
        Clock-based warm-up span in clock units (rows without a clock, or a
        duration such as ``"1h"`` on a temporal clock; finite and above ``0``)
        used in place of ``warm_rows``. Holds learned rows from the first through
        the first row at least ``warm_span`` later (requiring at least two
        learned rows), bounded by ``max_state_bytes``. Refused beside
        ``warm_rows`` or when both priors are supplied.
    ``warm_outlier_threshold``
        How many standard deviations a value of the first rows may lie from the
        rest and still count in the spread they give the prior (default ``4.0``,
        above ``1``, or ``inf`` to count them all, as 2.4.0 did). Without it one
        wild value at the start makes every later break look small, for the
        stream's life. The limit is widened for how few rows there are to judge
        by: at the nine rows of the default warm-up, ``4`` leaves out half of
        the values ``8.5`` standard deviations away and nearly all at ``15``.
        Under ``3`` it also leaves out ordinary values, in 5% of normal starts
        at ``3`` and half of them at ``2.15``. With a long ``warm_rows`` and
        one value in close to half of the first rows, it can leave out ordinary
        values and report breaks that are not there, on 9 streams of 40 against
        3 at 30 rows and 45%: give ``inf`` there. A row with a value left out is
        still learned. Refused beside ``covariance_prior`` and ``obs_var``,
        which give the spread.
    ``max_state_bytes``
        Maximum bytes per group for live runs and any ``warm_span`` buffer
        (default ``262_144``, at most the bank's ``max_total_bytes``). Converted
        to a run-count ceiling; after pruning and folding, the lowest-mass runs
        ``max_break_date_error`` can spare are dropped first, while keeping run
        ``0`` and the heaviest run. Refused if too small to hold two runs.

    .. rubric:: Output

    One output column, named after the spec, holding a record of these fields.
    Every field except ``p_change`` is computed before learning the row, while
    ``p_change`` reflects the posterior including the row's evidence. See
    `docs/OUTPUTS.md#bocpd
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#bocpd>`_ for
    types and null rules:

    ``p_change``
        Posterior break probability ``P(r_t <= 1)`` given this row. Withheld on a
        group's first row under the default ``min_weight=1``; reads ``1.0`` there
        if both priors are given and ``min_weight=0``.
    ``run_mode``
        Most probable run length before the row, so ``t - run_mode`` dates the
        start of the current regime. Dates breaks more reliably than ``p_change``.
        It is the length of a run kept, so it can date a break late by up to
        ``max_break_date_error`` of the rows since it, as well as by what the
        rows leave uncertain.
    ``run_mean``
        Posterior mean run length before the row.
    ``pred_<f>``
        Pre-row posterior predictive mean for each feature, accumulated around
        the mode run's mean to preserve precision at large levels.
    ``loglik``
        Row log predictive density under the run-length mixture.
    ``weight_sum``
        Accumulated weight before this row.
    ``settled_frac``
        Always null because nothing decays exponentially.
    ``withheld_reason``
        Null when active; ``below_min_weight`` (takes precedence) or
        ``below_warm_rows`` while rows are held to estimate omitted priors.

    Rows whose predictive density cannot be evaluated output nulls, increment
    :meth:`rheon.polars.ModelBank.solve_failures`, and leave the posterior
    unchanged aside from any elapsed ``hazard`` step.

    .. rubric:: Raises

    Raises ``TypeError`` if ``targets`` is passed, and ``ValueError`` for:

    - empty ``features``, any ``half_life`` or ``lam``, or an unknown
      ``covariance_type`` or ``hazard_kind``;
    - ``hazard_rows <= 1``, non-positive ``hazard``, mismatched clock-parameter
      units, or incompatible hazard combinations (``hazard`` with ``hazard_rows``
      or ``hazard_col``, or ``hazard_kind="neg_binomial"`` with constant-hazard
      arguments);
    - invalid ``hazard_k`` (``< 1``) or ``hazard_p`` (outside ``(0, 1]``), or
      either passed without ``hazard_kind="neg_binomial"``;
    - invalid ``prior_level``, ``prior_level="birth"`` beside ``mean_prior``,
      wrong-length or non-finite ``mean_prior``, non-positive
      ``mean_precision_prior``, ``degrees_of_freedom_prior`` at or below its
      floor, or non-positive-definite ``covariance_prior``;
    - invalid ``obs_var``, or ``obs_var`` beside ``"full"``,
      ``degrees_of_freedom_prior``, ``robust_beta``, or both
      ``covariance_prior`` and ``mean_precision_prior``;
    - ``robust_beta <= 0`` or beside ``covariance_type="full"``;
    - ``prune_below`` outside ``[0, 1)``, ``max_break_date_error`` outside
      ``[0, 1)`` and not ``inf``, ``max_run < 2``, ``warm_rows < 2``,
      ``warm_span <= 0``, both ``warm_rows`` and ``warm_span``, warm-up arguments
      when both priors are supplied, ``warm_outlier_threshold <= 1`` or beside
      ``covariance_prior`` or ``obs_var``, or ``max_state_bytes`` too small for two
      runs;
    - any residual diagnostic switch;
    - at fit or predict time, a finite ``hazard_col`` entry at or below ``1``.

    .. rubric:: Update equation

    Adams and MacKay's Algorithm 1 runs in log space over run lengths ``r`` with
    predictive density ``pi_r`` and per-row break probability
    ``H = 1 / hazard_rows`` (or ``H(r)`` under ``"neg_binomial"``):

    .. code-block:: text

        growth:      P(r_t = r + 1, x_1:t) = P(r_t-1 = r, x_1:t-1) * pi_r * (1 - H)
        changepoint: P(r_t = 0,     x_1:t) = sum_r P(r_t-1 = r, x_1:t-1) * pi_r * H

    Under clock-based ``hazard`` with step ``dt``, break chance
    ``h = 1 - exp(-dt / tau)`` shifts mass to run ``0`` before reading the row,
    and the recursion then runs with ``H = 0``:

    .. code-block:: text

        before row:  P(r = 0) += h * sum_{r >= 1} P(r),   P(r) *= 1 - h   (r >= 1)

    Run ``0`` holds no observations and evaluates the prior predictive. A row of
    weight ``w`` enters at normalized weight ``w / w_bar`` (where ``w_bar`` is
    the running mean learned weight) in both conjugate statistics and log
    likelihood, making results invariant to constant weight scaling.

    After each learned row, with ``tol = max_break_date_error``, the runs are
    gone through from the youngest to the oldest. A run of length ``a`` and
    posterior mass under ``prune_below`` is dropped only if the runs beside it
    are close together for its age:

    .. code-block:: text

        drop a  if  P(r = a) / sum_r P(r) < prune_below  and  o - y <= tol * a
                then  P(r = y) += P(r = a)

    Here ``y`` is the length of the last run kept and ``o`` that of the next
    older run. A kept run so stands for every break from its own first row back
    to the next older run's. The likeliest run and the oldest are always kept.

    With ``c = warm_outlier_threshold``, a feature's warm-up values are ordered
    by their distance from their weighted median. The nearest are kept until
    they hold more than half the weight. Then, going outward, ``x`` and every
    value beyond it is left out at the first

    .. code-block:: text

        (x - m)^2 > q(c, n - 1)^2 * v * (1 + 1 / n)
        q(c, nu)^2 = nu * (exp(c^2 * ((8 nu + 3) / (8 nu + 1))^2 / nu) - 1)

    where ``m``, ``v`` and ``n`` are the kept values' mean, variance and Kish's
    count: the limit for one more value of the kept sample, ``q`` being the
    Student's t quantile that a normal value passes ``c`` as often as. Nothing is
    left out where one value, to ``2**-26`` of itself, holds over half the
    weight.

    Under ``"full"`` with two features or more, ``nu_0 =
    degrees_of_freedom_prior`` and the warm-up's variances ``v`` and
    correlations ``R`` give the prior

    .. code-block:: text

        Psi_0 = (nu_0 - d - 1) * S,   S_ii = v_i,   S_ij = (1 - a) * R_ij * sqrt(v_i * v_j)

    with ``R`` from the rows none of whose values is left out and ``a`` in
    ``[0, 1]`` Ledoit and Wolf's shrinkage for a diagonal target. The prior
    covariance has the mean ``S`` at any ``nu_0``.

    .. rubric:: Examples

    Detect a four-sigma level step at row 600 and read the inferred regime origin
    from ``run_mode``:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        x = rng.standard_normal(1_000)
        x[600:] += 4.0                                # the level steps up at row 600
        pl.DataFrame({"x": x}).write_parquet("step.parquet")

        b = rp.spec.bocpd("regime", features=["x"], hazard_rows=250.0)
        out = pl.scan_parquet("step.parquet").rheon.fit_predict([b]).collect()
        out = out.unnest("regime")
        for row in [599, 650, 999]:
            began = row - out["run_mode"][row]        # the row the current run began on
            print(f"row {row}: the run began on row {began}")

    .. code-block:: text

        row 599: the run began on row 0
        row 650: the run began on row 600
        row 999: the run began on row 600

    .. rubric:: See also

    - :func:`corrchange`, formal tests for correlation breaks.
    - :func:`hmm`, recurring latent Gaussian regimes with transitions.
    - `docs/REGIMES.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/REGIMES.md>`_,
      regime and changepoint benchmarks side by side.

    .. rubric:: Notes

    **Reading p_change and run_mode.** Under ``hazard_rows``, ``p_change`` reports
    ``P(r <= 1)`` rather than ``P(r = 0)``, because the growth and changepoint
    branches share the same predictive and fix ``P(r = 0) = H`` on every row.
    Under ``hazard``, break mass moves before the row so ``P(r = 0) = 0`` after
    it, and ``p_change`` is the probability that this row started a new run. On
    regular steps ``dt``, the two match at
    ``hazard_rows = 1 / (1 - exp(-dt / tau))`` with
    ``p_rows = H + (1 - H) * p_clock``. Under ``hazard``, a zero clock step
    reports ``p_change = 0`` except on a group's first row or right after a
    reset.

    ``run_mode`` dates breaks more reliably than ``p_change`` flags them. A break
    accepted one or two rows late drops ``run_mode`` sharply even when
    ``p_change`` stays modest. Across six seeds of a 5-sigma step at row 500,
    ``run_mode`` fell to 1 or 2 within two rows on every seed, while peak
    ``p_change`` ranged from ``0.021`` to ``0.749``.

    .. list-table::
       :header-rows: 1
       :widths: 44 30 26

       * - break type
         - ``p_change``
         - ``run_mode``
       * - 10x spread jump under a data-scale prior
         - ``0.83`` on the break row
         - found within a few rows, dated accurately
       * - 4-sigma mean shift under a diffuse prior
         - barely lifts
         - found within a few rows, dated accurately
       * - correlation change alone
         - never moves
         - missed under ``"diag"``; median 121-row delay under ``"full"``

    **Clock hazard at zero steps.** A clock step of ``0`` carries zero break
    probability, so rows sharing a timestamp cannot start a new run. Zero-weight
    rows do not advance the clock, and missing a clock column treats each
    positive-weight row as step ``1``. Under ``prune_below=0``, zero-step rows
    retain zero-mass runs until ``max_run`` folds them.

    **Tempering with robust_beta.** Untempered, a single 20-sigma outlier lifts
    ``p_change`` to ``0.91`` and pollutes a newborn run's mean. Tempering forgives
    isolated outliers because every run sees a tiny density ratio, but genuine
    regime shifts also begin as forgiven rows and take longer to appear. Over 50
    streams with a 4-sigma shift at ``hazard_rows=250`` (counting shifts dated
    within 5 rows inside 150 rows):

    .. list-table::
       :header-rows: 1
       :widths: 20 80

       * - ``robust_beta``
         - shifts detected
       * - ``0.1``
         - 50/50 (worst 6 rows late); 20-sigma outlier kept ``p_change`` at floor
       * - ``0.15``
         - 50/50 (worst 16 rows late)
       * - ``0.2``
         - 38/50 (worst 120 rows late)
       * - ``0.3``
         - 1/50
       * - ``0.5``
         - 0/50

    Because ``pi ** w`` carries unit-scaling factors ``c ** w`` that differ across
    runs, shifting data to level ``1e4`` and spread ``1e-2`` moved tempered
    ``p_change`` by up to ``0.86``. Standardize features beforehand using
    ``lf.rheon.with_windows`` with ``rp.ops.ewm_mean`` and ``rp.ops.ewm_std``.

    **The prior from the first rows.** When ``mean_prior`` or ``covariance_prior``
    is omitted, held warm-up rows report null, initialize omitted priors from
    their weighted mean and variances (matching ``numpy.cov`` with ``aweights``),
    and then replay in order. Values past ``warm_outlier_threshold`` are left out
    of both. Constant warm-up features take variance floor
    ``2**-52 * max(mean**2, 1)``; singular ``"full"`` warm-up covariances fall
    back to their diagonal. Default warm-up waits until Kish's effective count
    hits ``9`` (variance relative standard error ``1/2``, 90% interval ``0.34x``
    to ``1.94x`` truth, versus ``0.05x`` to ``3x`` on 3 rows). A column with
    one value in most rows, such as a count, an indicator or a spread in ticks,
    has nothing left out, so one wild value at its start still widens the prior:
    give such a column a ``covariance_prior``. Avoid letting the
    warm-up straddle a break: a 10-sigma step inside warm-up inflated the prior
    variance to ``37`` versus ``0.53`` inside one regime. In Adams and MacKay's
    gamma parameterization ``(a, b)``, ``degrees_of_freedom_prior = 2 * a`` and
    ``covariance_prior = [2 * b]`` (their finance example ``a=1, b=1e-4`` maps to
    ``degrees_of_freedom_prior=2.0, covariance_prior=[2e-4]``).

    **How much the full covariance's prior weighs.** A new run predicts from its
    prior until it has more rows than the prior counts as. Counted as one row,
    a new run's first rows were predicted so loosely from about 16 features up
    that no new run overtook the run in progress. At ``(d + 1) / 2`` rows breaks
    are found there, and sooner at 5 and 8 features, while a fall in spread at 3
    strongly correlated features is dated about 7 rows later. To have 2.4.0's
    model with a covariance you give, write its default out:
    ``degrees_of_freedom_prior=d + 2`` beside ``covariance_prior``. On
    heavy-tailed data ``"full"`` starts runs where there is no break. Use
    ``"diag"`` with ``robust_beta`` there.

    **Runs kept for a break.** A new run predicts its first rows from the prior,
    which is wide, so after a break it first falls behind the run in progress,
    by more with each feature, and catches up as rows arrive. Dropped by
    ``prune_below`` before that, it cannot come back, and no later run is as old
    as the break. It also falls further behind the further the spread in
    progress is from that of the first rows, which set the prior, at any number
    of features. ``max_break_date_error`` keeps enough of the light runs that one
    of them began on the break or soon after. If a break is found by a run that
    began late, it is found up to ``1 / (1 - tol)`` times as many rows after it
    as the run begun on the break would take, twice as many at ``0.5``.
    :meth:`~rheon.polars.ModelBank.summary` counts in ``n_recovered`` how
    often the likeliest run became one that ``prune_below`` alone would have
    dropped. To see what a setting costs in dates, run a sample of your stream
    at ``max_break_date_error=0`` beside it and compare ``run_mode``.

    ``loglik`` is the log density of each row given the rows before it under
    any setting, so two settings on the same rows can be compared by its sum,
    the larger predicting better. That says which predicts better, not which
    dates breaks better. Where the data are not normal within a regime, a
    coarser setting can have the larger sum. Under ``robust_beta`` the sum is
    not comparable, since the runs are weighted by a tempered density, so
    compare ``run_mode`` alone.

    **Pruning, run folding, and state bytes.** Each row costs ``O(runs * d)``
    under ``"diag"`` and ``O(runs * d**3)`` under ``"full"``. Per-run memory is
    ``8 * (3 + 4 * d)`` bytes under ``"diag"`` and ``8 * (3 + 3 * d + d**2)``
    under ``"full"``, each ``8 * d`` less with ``prior_level="fixed"``. Under
    ``"full"`` the default ``max_state_bytes`` holds fewer runs than the default
    ``max_break_date_error`` asks for from about 34 features, 19 at 40 and 7 at
    64 against 22 to 28. Set it higher there.
    :meth:`~rheon.polars.ModelBank.summary` counts in ``n_capped`` the rows on
    which the cap dropped a run that ``max_break_date_error`` would have kept.
    Runs reaching ``max_run - 1`` fold into the heaviest tail run (oldest on
    ties) and scale statistics by ``(max_run - 1) / max_run`` per row, acting as
    an exponentially weighted tail run with half-life ``~0.69 * (max_run - 1)``
    rows (about ``6,900`` at the default). Held warm-up rows exceeding
    ``max_state_bytes`` (or ``256 MiB`` for fixed ``warm_rows``) either trigger
    early prior initialization (automatic warm-up) or raise an error (explicit
    ``warm_rows`` or ``warm_span``).

    **One feature is the slowest case.** With one feature, individual rows carry
    less run-length information, keeping many runs above ``prune_below``. On
    20,000 to 60,000 standard normal rows (single thread, Apple M4 Pro,
    defaults), per-row time was 25 us for 1 feature, 2.3 us for 2, and 2.2 us
    for 4. Raising ``prune_below`` (2.1 us at ``1e-4``) or lowering ``max_run``
    speeds up one-feature streams at the cost of approximation error. From two
    features up most of the time goes to the runs ``max_break_date_error``
    keeps: at ``inf`` 4 features take 0.5 us.
    """
    model: dict[str, Any] = {
        "type": "bocpd",
        "hazard": hazard,
        "hazard_col": hazard_col,
        "covariance_type": covariance_type,
        "mean_prior": mean_prior,
        "mean_precision_prior": mean_precision_prior,
        "degrees_of_freedom_prior": degrees_of_freedom_prior,
        "covariance_prior": covariance_prior,
        "robust_beta": robust_beta,
        "prune_below": prune_below,
        "max_run": max_run,
        "warm_rows": warm_rows,
    }
    # Written only when given, as the Rust spec leaves them out when absent.
    if hazard_kind != "constant":
        model["hazard_kind"] = hazard_kind
    for key, val in (
        ("prior_level", prior_level),
        ("warm_span", warm_span),
        ("hazard_rows", hazard_rows),
        ("hazard_k", hazard_k),
        ("hazard_p", hazard_p),
        ("obs_var", obs_var),
        ("max_break_date_error", max_break_date_error),
        ("warm_outlier_threshold", warm_outlier_threshold),
    ):
        if val is not None:
            model[key] = val
    mirror = _mirror_target(name, "bocpd", features, common, "its change points are in")
    targets = [hazard_col] if hazard_col is not None else mirror
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def corrchange(
    name: str,
    *,
    features: list[str],
    kind: Literal["monitor", "sequential", "window"] = "monitor",
    window_rows: int | None = None,
    alpha: float = 0.05,
    alpha_adjust: Literal["bonferroni", "holm", "none"] = "bonferroni",
    bandwidth: int | None = None,
    scalar: bool = False,
    crit: float | None = None,
    n_perm: int | None = None,
    permute_every_rows: int | None = None,
    perm_block: int | None = None,
    norm: Literal["l1", "linf"] = "l1",
    seed: int | None = None,
    change_action: Literal["flag", "reset"] = "flag",
    monitor_rows: int | None = None,
    boundary_gamma: float | None = None,
    permute_every: float | Duration | None = None,
    window_size: float | Duration | None = None,
    monitor_span: float | Duration | None = None,
    emit_n_flagged: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Test whether pairwise correlations among feature columns have changed.

    Use ``kind="monitor"`` to test correlation constancy over each span,
    ``kind="sequential"`` to monitor every arriving row against a stable history,
    or ``kind="window"`` to measure the shift between two adjacent windows. Use
    :func:`bocpd` for regime age in levels and spreads, or :func:`deco` to track
    a smoothly moving equicorrelation.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``gap_cap``, ``min_weight``, and
    ``group`` are documented in :mod:`rheon.spec`. This model requires at least
    two ``features`` and takes no ``targets``. It refuses ``half_life`` and
    ``lam`` except under ``scalar=True`` (where they decay the row standardizer
    and ``weight_sum``), treats every positive-weight row unweighted inside each
    span, history, or window, ignores ``fit_intercept``, refuses residual
    diagnostics, and refuses any parameter belonging to another ``kind``.

    ``kind``
        Test design: ``"monitor"`` (default), ``"sequential"``, or ``"window"``.
    ``window_rows``
        Row count for each span (``"monitor"``, at least ``8``), baseline history
        (``"sequential"``, at least ``8``), or half-window (``"window"``, at
        least ``3``). Required unless ``window_size`` is set; refused beside
        ``window_size``.
    ``alpha``, ``alpha_adjust``
        Significance level in ``(0, 1)`` (default ``0.05``) and multiple-testing
        rule across feature pairs under ``"monitor"`` and ``"sequential"``:
        ``"bonferroni"`` (default, ``alpha / npairs``), ``"holm"``
        (Holm-Bonferroni step-down), or ``"none"`` (``alpha`` per pair).
        Under ``"window"``, one joint statistic covers all pairs so non-default
        ``alpha_adjust`` is refused. Under ``"sequential"`` without ``crit``,
        per-pair alpha below ``5e-11`` is refused.
    ``bandwidth``
        Optional Bartlett lag bandwidth for ``"monitor"`` and ``"sequential"``,
        overriding the default ``floor(ln T)`` for ``T`` rows (integer ``>= 1``
        and at most ``window_rows``). Keep it a small fraction of the span so the
        test does not over-reject. Under ``window_size``, spans shorter than
        ``bandwidth`` report null.
    ``scalar``
        Under ``"monitor"`` and ``"sequential"``, test the mean of the single-row
        equicorrelation ``u`` (:func:`deco`) instead of every feature pair
        (default ``False``). Allows ``half_life`` or ``lam`` to parameterize the
        underlying standardizer; without them nothing decays.
    ``crit``
        Optional positive critical value overriding the permutation quantile
        under ``"window"`` or Wied and Galeano's boundary value under
        ``"sequential"`` (default ``None``). Refused under ``"monitor"``.
    ``n_perm``, ``permute_every_rows``, ``perm_block``
        Permutation settings for ``"window"``. ``n_perm`` is the draw count
        (default ``200``, at most ``2**20``, and without ``crit`` at least
        ``max(20, ceil(1 / alpha) - 1)``). ``permute_every_rows`` sets the redraw
        cadence in reports (default ``window_rows``, at least ``1``).
        ``perm_block`` sets the block length in rows (default ``1``, at least
        ``1``, at most ``window_rows`` in row form; keep at or below one tenth of
        a window).
    ``norm``
        Matrix-difference norm under ``"window"``: ``"l1"`` (default) or
        ``"linf"``.
    ``seed``
        Non-negative RNG seed for ``"window"`` permutations (default ``0``;
        ``None`` equals ``0``). Repeatable within a release without reading
        system entropy.
    ``change_action``
        Behavior on a ``"window"`` flag: ``"flag"`` (default, continue) or
        ``"reset"`` (clear both windows and start over). Refused under
        ``"monitor"`` and ``"sequential"``, whose spans and cycles already end
        on a flag.
    ``monitor_rows``
        Monitored rows after each ``"sequential"`` history (default
        ``window_rows``). At least ``4`` for pairwise correlations (whose Fisher
        information is ``k - 3``) and at least ``2`` under ``scalar=True``.
        Refused beside ``monitor_span``.
    ``boundary_gamma``
        Boundary exponent under ``"sequential"`` in ``[0, 0.49]`` (default ``0``,
        straight boundary ``1 + b``). Larger values detect early post-history
        breaks sooner and late breaks later; values above ``0.49`` are refused
        because diffusion solver cost scales as ``1 / (0.5 - boundary_gamma)``.
    ``permute_every``
        Redraw cadence in clock units under ``"window"`` (rows without a clock,
        or a duration such as ``"10m"`` on a temporal clock; finite and
        ``>= 0``, with ``0`` redrawing every report). Triggers alongside
        ``permute_every_rows`` whichever comes first, or alone when
        ``permute_every_rows`` is omitted; defaults to ``window_size`` when
        ``window_size`` is set.
    ``window_size``
        Span, history, or half-window length in clock units (rows without a
        clock, or a duration such as ``"5m"`` on a temporal clock; finite and
        above ``0``), replacing ``window_rows``. Under ``"monitor"`` and
        ``"sequential"``, spans close at the first row at least ``window_size``
        after the span's start; under ``"window"``, the two windows cover
        ``(t - 2 * window_size, t - window_size]`` and
        ``(t - window_size, t]``. Each span is tested at whatever rows arrive.
        Refused beside ``window_rows``.
    ``monitor_span``
        Monitoring period length in clock units under ``"sequential"`` with
        ``window_size`` (default ``window_size``; finite and above ``0``).
        Refused without ``window_size`` or beside ``monitor_rows``.
    ``emit_n_flagged``
        When ``True``, emit ``n_flagged`` counting how many pairs crossed the
        adjusted level (default ``False``).
    ``max_state_bytes``
        Maximum state bytes per group (must exceed ``0``, at most
        ``max_total_bytes``). Under ``window_size``, caps buffered clock-window
        rows (default ``262_144``, warning once past half and refusing to learn
        rows past the cap). Under ``window_rows``, row windows are capped at
        ``64 MiB`` by default, and passing ``max_state_bytes`` above ``64 MiB``
        lifts that ceiling.

    .. rubric:: Output

    One output column, named after the spec, holding a record of these fields.
    ``stat``, ``crit``, ``flag``, and ``since_flag`` are null except when a test
    report is due, and ``since_change`` is null except on a flag. Reports include
    the current row before learning it, so zero-weight rows are evaluated without
    entering state or advancing counters. Clock breaks (gaps capped by
    ``gap_cap`` or session changes) abandon the active span, windows, or cycle.
    See `docs/OUTPUTS.md#corrchange
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#corrchange>`_
    for types and null rules:

    ``stat``
        Test statistic for the span, window pair, or monitored row against its
        boundary.
    ``crit``
        Critical value compared against ``stat``, sized to the active span,
        cycle, or window counts.
    ``flag``
        ``True`` when ``stat`` crosses ``crit``, ``False`` when tested without
        crossing, and null when untested (degenerate columns, unformed windows,
        or no critical value yet) or when ``"monitor"`` withholds a flag as
        ``scale_ratio_moved``.
    ``since_flag``
        Learned rows elapsed since the previous flag.
    ``since_change``
        On a flag, rows from the estimated first changed row through the flag row
        (CUSUM peak under ``"monitor"``, Wied and Galeano Eq. 8 under
        ``"sequential"``, or start of the second window under ``"window"``); null
        otherwise or when a pairwise monitored column is constant.
    ``n_flagged``
        Emitted when ``emit_n_flagged=True``: count of pairs flagged at the
        adjusted level (``0`` or ``1`` under ``scalar=True`` or ``"window"``),
        null when no report is due or withheld.
    ``weight_sum``
        Accumulated weight before this row and before its decay.
    ``settled_frac``
        Progress toward steady state under decay before this row; null when
        nothing decays.
    ``withheld_reason``
        Null when active; ``below_min_weight`` while ``weight_sum < min_weight``,
        or ``scale_ratio_moved`` when ``"monitor"`` withholds a flag after a
        variance-ratio shift.

    .. rubric:: Raises

    Raises ``TypeError`` if ``targets`` is passed, and ``ValueError`` for:

    - fewer than two ``features``, ``alpha`` outside ``(0, 1)``, or unknown
      ``kind``, ``alpha_adjust``, ``norm``, or ``change_action``;
    - missing or simultaneous ``window_rows`` and ``window_size``, ``window_rows``
      below the kind's minimum, non-positive ``window_size`` or ``monitor_span``,
      or ``monitor_span`` without ``window_size`` or beside ``monitor_rows``;
    - ``max_state_bytes == 0``, or row-window buffers exceeding ``64 MiB``
      without a larger ``max_state_bytes``;
    - any parameter belonging to a different ``kind``, or ``half_life`` / ``lam``
      without ``scalar=True``;
    - per-pair ``alpha`` below ``5e-11`` under ``"sequential"`` without ``crit``;
    - ``bandwidth`` of ``0`` or above ``window_rows``, non-positive ``crit``, or
      out-of-range ``n_perm``, ``permute_every_rows``, ``perm_block``,
      ``permute_every``, or ``seed``;
    - ``boundary_gamma`` outside ``[0, 0.49]``, or ``monitor_rows`` below ``4``
      (``2`` under ``scalar=True``);
    - ``change_action="reset"`` under ``"monitor"`` or ``"sequential"``;
    - any residual diagnostic switch.

    .. rubric:: Update equation

    Under ``kind="monitor"`` (linearized Wied, Kramer, and Dehling 2012), each
    span of ``T`` rows standardizes columns to ``x_t``, ``y_t`` with correlation
    ``rho_T`` and Bartlett long-run standard deviation ``D`` of ``xi``:

    .. code-block:: text

        xi_t = x_t * y_t - (rho_T / 2) * (x_t**2 + y_t**2)
        Q    = max_{1 <= j <= T} |sum_{t <= j} xi_t| / (sqrt(T) * D)
        crit = (1 - alpha_pair) finite-sample Gaussian quantile of Q at (T, L)

    A pair flags when ``Q > crit`` and the matching scale-ratio CUSUM of
    ``x_t**2 - y_t**2`` stays at or below ``crit``; otherwise the scale-free
    quadrant CUSUM of ``sign(x_t - med x) * sign(y_t - med y)`` decides (or
    withholds as ``scale_ratio_moved`` if degenerate).

    Under ``kind="sequential"`` (Wied and Galeano 2013 on Fisher's scale), a
    stable history of ``m`` rows (validated by ``"monitor"``) sets ``rho_h``,
    debiased lag-0 variance ``s_{h,0}^2``, and Bartlett autocorrelation ratio
    ``ac_h``. On monitored row ``k >= 4`` with Fisher information
    ``I_h = m - 3`` and ``I_k = k - 3``, correlations clamp symmetrically to
    ``±(1 - 1 / (2k))`` before ``atanh``:

    .. code-block:: text

        s_pool^2(k) = ((I_h * s_{h,0}^2 + I_k * s_{k,0}^2) / (I_h + I_k)) * ac_h
        V_k         = (I_k / sqrt(I_h)) * |atanh(rho_k) - atanh(rho_h)| / s_pool(k)
        w(b)        = (1 + b) * (b / (1 + b)) ** boundary_gamma
        stat        = max over pairs of V_k / (w(I_k / I_h) * infl(nu_pool(k), alpha_pair))

    where ``infl`` is the exact Student-``t`` supremum inflation at pooled
    Satterthwaite degrees of freedom ``nu_pool(k)``. Under ``scalar=True``,
    ``V_k`` compares the running mean of ``u`` against history mean ``mean_h(u)``
    from ``k = 2``.

    Under ``kind="window"``, adjacent windows of ``window_rows`` rows (or
    ``window_size``) report ``norm(vech(R_pre - R_post))`` against ``crit`` or a
    permutation quantile.

    .. rubric:: Examples

    Detect a correlation jump from ``0.0`` to ``0.8`` at row 1,100 over 200-row
    spans and print the dated break row:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(9)
        a, e = rng.standard_normal(2_000), rng.standard_normal(2_000)
        rho = np.where(np.arange(2_000) < 1_100, 0.0, 0.8)   # the jump at row 1,100
        b = rho * a + np.sqrt(1 - rho**2) * e
        pl.DataFrame({"a": a, "b": b}).write_parquet("pair.parquet")

        c = rp.spec.corrchange(
            "brk", features=["a", "b"],
            kind="monitor",                                     # constant in each span?
            window_rows=200,                                    # a verdict on each span's last row
        )
        out = pl.scan_parquet("pair.parquet").rheon.fit_predict([c]).collect()
        due = out.unnest("brk").with_row_index("row").filter(pl.col("stat").is_not_null())
        flags = due.filter("flag")
        print(f"{due.height} spans tested, {flags.height} flagged")
        for r in flags.iter_rows(named=True):
            first = r["row"] - r["since_change"] + 1          # the first changed row, as dated
            print(f"span ending on row {r['row']}: stat {r['stat']:.2f} against {r['crit']:.2f}")
            print(f"the change dated to row {first}")

    .. code-block:: text

        10 spans tested, 1 flagged
        span ending on row 1199: stat 2.51 against 1.28
        the change dated to row 1099

    .. rubric:: See also

    - :func:`bocpd`, posterior distribution over regime age.
    - :func:`deco`, running equicorrelation across many series.
    - `docs/REGIMES.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/REGIMES.md>`_,
      size and power measurements against the published papers.

    .. rubric:: Notes

    **Long-run standard deviation.** ``D`` is the Bartlett long-run standard
    deviation of ``xi`` at lag bandwidth ``L = floor(ln T)`` with weights
    ``1 - l / L`` for ``l < L``. Because ``x_t`` and ``y_t`` are standardized per
    span, column levels cancel. Constant columns and nearly collinear pairs
    (``|rho|`` within rounding of ``1``) have undefined ``D`` and emit null.

    **Monitor test and finite-sample critical values.** The linearized partial
    sum ``Q`` shares the same Brownian-bridge limit as Wied, Kramer, and
    Dehling's raw ``max_j (j / sqrt(T)) * |rho_j - rho_T| / D`` without its
    small-``j`` remainder (where two-row correlations hit ``±1`` and flagged 26%
    of stable 100-row spans at ``rho = 0.9``). Because ``D`` is estimated
    in-sample, ``crit`` interpolates a pre-simulated Gaussian table (36 lengths
    from 3 to 2,048 rows, bandwidths 1 to 8 plus 15 span fractions, 11 levels
    from ``0.2`` to ``0.0001``, 2.5M spans each) linearly in ``1 / sqrt(T)`` and
    ``sqrt(-ln alpha)``. Empirical size holds within ``0.9x`` to ``1.1x`` of
    nominal across Gaussian spans and ``0.5x`` to ``0.7x`` on heavy-tailed
    ``t(5)`` streams; explicit large bandwidths (for example ``L = T / 2``)
    still over-reject.

    .. list-table::
       :header-rows: 1
       :widths: 34 11 11 11 11 11 11

       * - stream (nominal ``0.05``)
         - T = 8
         - 20
         - 50
         - 100
         - 200
         - 1000
       * - Gaussian, ``rho = 0``
         - 0.048
         - 0.052
         - 0.043
         - 0.046
         - 0.049
         - 0.048
       * - Gaussian, ``rho = 0.6``
         - 0.049
         - 0.052
         - 0.043
         - 0.048
         - 0.048
         - 0.047
       * - Gaussian, ``rho = 0.9``
         - 0.049
         - 0.049
         - 0.044
         - 0.050
         - 0.048
         - 0.045
       * - multivariate ``t(5)``, ``rho = 0.9``
         - 0.045
         - 0.036
         - 0.030
         - 0.033
         - 0.030
         - 0.035
       * - both stds double mid-span, ``rho = 0.6``
         - 0.057
         - 0.047
         - 0.044
         - 0.044
         - 0.044
         - 0.048

    Because ``Q`` assumes constant variance ratios, a one-sided scale jump
    triggers the ``d_t = x_t**2 - y_t**2`` guard and falls back to the quadrant
    CUSUM (mean ``(2 / pi) * asin(rho)``). That fallback preserves 5% null size
    under variance jumps at roughly half the power of ``Q``; use ``"window"``
    for full power when variances shift. Because ``"monitor"`` reports only at
    span ends, breaks near a span edge are missed more often than mid-span
    breaks.

    **Sequential test calibration and numerical guards.** With detector horizon
    ``T = (K - 3) / (m - 3)`` (``K / m`` under ``scalar=True``),
    ``crit = (T / (1 + T)) ** (0.5 - boundary_gamma) * q``, where ``q`` is the
    ``1 - alpha_pair`` quantile of
    ``sup_{0 < s <= 1} |W(s)| / s ** boundary_gamma`` (series value ``2.2414`` at
    ``boundary_gamma = 0``, absorbing-boundary PDE solve for ``> 0``, within
    ``0.03`` of Wied and Galeano's Table 1). Histories failing their own
    ``"monitor"`` constancy check start over from the next row.

    To correct finite-sample downward bias in the Bartlett variance
    (factor ``((m - 1) / (m + 1)) * c_0(m, L)`` for pairs and
    ``((m - 1) / m) * c_0(m, L)`` under ``scalar=True``) and avoid small-sample
    scale variance blowups, each monitored row pools the debiased lag-0 variances
    of history and monitored rows by Fisher information (``I_h``, ``I_k``) and
    multiplies by the history's debiased autocorrelation ratio ``ac_h``. The
    detector divides by the exact Student-``t`` supremum inflation
    ``c*(nu_pool) / q_0(1 - alpha_pair)``, where ``c*(nu_pool)`` solves
    ``4 * sum_{j >= 0} (-1)**j * P(T_{nu_pool} > (2j + 1) * c) = alpha_pair`` at
    pooled Satterthwaite degrees of freedom ``nu_pool(k)``. Both ``rho_k`` and
    ``rho_h`` clamp symmetrically to ``±(1 - 1 / (2k))`` before ``atanh`` so
    stable near-collinear pairs do not false-flag from one-sided clamping. When
    ``1 - r_k**2 <= 1e-5``, the monitored variance falls back to the history's
    debiased scale in ``O(1)`` time, preventing fourth-moment cancellation and
    preserving detection of moves into collinearity.

    **Choosing boundary_gamma.** Positive ``boundary_gamma`` lowers the boundary
    early in monitoring and raises it late: for a ``0.5 -> 0.7`` jump at row 12
    (``m = 250``), median delay dropped from 109 rows (``0.89`` power) at ``0``
    to 93 rows (``0.77`` power) at ``0.45``. Use ``0`` for long monitoring with
    few early alarms, ``0.45`` for fastest early detection, or ``0.25`` as a
    compromise.

    **Window permutations and cost.** Without ``crit``, ``"window"`` draws
    ``n_perm`` block permutations (size ``perm_block``) of the pooled
    ``2 * window_rows`` rows every ``permute_every_rows`` reports and flags when
    fewer than ``floor(alpha * (n_perm + 1))`` draws reach ``stat``. Single
    reports hold nominal size ``alpha`` (``0.0498`` at ``alpha=0.05``,
    ``n_perm=200``), but overlapping sliding windows correlate adjacent reports
    so ~33% of quiet window-length stretches contain at least one flag (use
    ``"sequential"`` for family-wise control). Keep ``perm_block <= window_rows / 10``
    so enough distinct block splits exist. Each redraw costs
    ``O(n_perm * window_rows * p**2)`` (amortizing to ``O(n_perm * p**2)`` per
    row at default ``permute_every_rows = window_rows``). The first report after
    filling or after ``change_action="reset"`` has null ``crit`` and cannot flag.

    **Clock spans and memory bounds.** Under ``window_size``, every span is
    tested at its actual row count; ``"sequential"`` sets
    ``K = floor(m * monitor_span / window_size)`` and ends at the first of ``K``
    rows or ``monitor_span``; ``"window"`` rescales held permutation critical
    values by ``sqrt((1/n1 + 1/n2) / (1/n1' + 1/n2'))`` as arrival rates change.
    Under ``window_rows``, row buffers store ``8 * d`` bytes per row (``8`` bytes
    under ``scalar=True``) over ``window_rows`` (``"monitor"``),
    ``2 * window_rows`` (``"window"``), or ``window_rows + monitor_rows``
    (``"sequential"``), capped at ``64 MiB`` unless ``max_state_bytes`` exceeds
    ``64 MiB``.
    """
    model: dict[str, Any] = {
        "type": "corrchange",
        "kind": kind,
        "window_rows": window_rows,
        "alpha": alpha,
        "alpha_adjust": alpha_adjust,
        "bandwidth": bandwidth,
        "scalar": scalar,
        "crit": crit,
        "n_perm": n_perm,
        "permute_every_rows": permute_every_rows,
        "perm_block": perm_block,
        "norm": norm,
        "seed": seed,
        "change_action": change_action,
        "monitor_rows": monitor_rows,
        "boundary_gamma": boundary_gamma,
    }
    # Written only when given, as the Rust spec leaves them out when absent.
    for key, value in (
        ("permute_every", permute_every),
        ("window_size", window_size),
        ("monitor_span", monitor_span),
    ):
        if value is not None:
            model[key] = value
    if emit_n_flagged is not False:
        model["emit_n_flagged"] = emit_n_flagged
    targets = _mirror_target(name, "corrchange", features, common, "its test is of")
    return _common(name, model, targets=targets, features=features, **common)
